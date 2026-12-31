//! Explicit pre-admitted HIP placement for physical comparisons.
use super::{
    ResponseEvent, cancel,
    raw::{ALIAS, complete, submit},
};
use crate::{
    Runtime,
    builtins::text::qwen4::{self, HipPlacement, LoadOptions},
    cache::CacheOptions,
    devices::GpuBackend,
    gpu::ResidentPhysical,
    runtime::TextConfig,
};
use std::sync::atomic::AtomicBool;
use zerogravity_core::{
    provider::ProviderKind,
    resource_arbiter::{PhysicalDeviceKey, ResourceArbiter},
};
use zerogravity_engine::{
    diagnostics::{LayerDevice, LayerPlacement, ModelMemory},
    router::pending::ServingHost,
    scheduler::SchedulerLimits,
};
use zerogravity_model_qwen35::qwen4::TextSnapshotIds;

type Check = Result<(), Box<dyn std::error::Error>>;

fn placed(check: impl FnOnce(&Runtime, &ServingHost, &ResidentPhysical) -> Check) -> Check {
    if cfg!(debug_assertions) {
        return Err("release-only physical comparison".into());
    }
    assert!(matches!(
        std::env::var("ZG_NATIVE_GPU_ISOLATION").as_deref(),
        Ok("unshare-user-network" | "bubblewrap-child-network-namespace")
    ));
    let config = TextConfig {
        workers: 1,
        active_per_worker: 2,
        max_context: 512,
        max_output: 8,
        max_pending: Some(2),
        host_mib: 4096,
    };
    let host = ServingHost::system_ram(config.host_mib)?;
    crate::cpu::runtime::admit_global_rayon(&host.transfer_admission(ALIAS, "global-rayon")?)?;
    let totals = || host.budget_snapshot().unwrap().totals();
    let baseline = totals();
    let runtime = Runtime::builder()
        .limits(SchedulerLimits {
            max_active: config.active_per_worker,
            ..Default::default()
        })
        .build()?;
    let weights = std::env::var("ZEROGRAVITY_QWEN4_WEIGHT_SNAPSHOT")?;
    let root = std::env::var("ZEROGRAVITY_QWEN4_CACHE")?;
    let disk = std::env::var("ZEROGRAVITY_QWEN4_DISK_BYTES")?.parse()?;
    let physical = ResidentPhysical::new(GpuBackend::Hip.device()?, 512 << 20, 2 << 30)?;
    let key = physical.physical_key();
    assert_eq!(key, PhysicalDeviceKey::new("pci", "0000:c6:00.0")?);
    let arbiter = ResourceArbiter::process_shared();
    let cap = physical.available_model_capacity()?;
    let device = arbiter.snapshot(&key)?;
    assert_eq!((device.reserved, device.limit), (512 << 20, 2 << 30));
    assert_eq!(cap, 512 << 20);
    qwen4::load(
        &runtime,
        ALIAS,
        CacheOptions::new(Some(root.into()), disk),
        TextSnapshotIds {
            original: "56e00ea50c18cb0bc3040d9d097bb0813b8a569aadfd22e96480127f91350f69",
            weights: &weights,
        },
        512 << 10,
        LoadOptions {
            text: config,
            hip: Some(HipPlacement::Admitted {
                physical: physical.clone(),
                model_bytes: cap,
            }),
            ..Default::default()
        },
        &AtomicBool::new(false),
    )?;
    let details = runtime.models().resolve(ALIAS)?.prepared().describe()?;
    assert_eq!(
        details.execution.unwrap().selected.provider,
        ProviderKind::Hip
    );
    let placement = details.layer_placement.unwrap();
    let device = LayerDevice::Device {
        device: key.clone(),
    };
    assert_eq!(
        LayerPlacement::single(placement.total_layers, device),
        Some(placement)
    );
    assert_eq!(details.prefix_sharing, Some(false));
    assert!(details.state_policy.is_none());
    let Some(ModelMemory::WindowedText {
        device,
        resident_bytes,
        resident_weight_bytes,
        streamed_weight_bytes,
    }) = details.memory
    else {
        panic!("missing HIP placement");
    };
    assert_eq!(device, key);
    assert!(resident_weight_bytes > 0 && streamed_weight_bytes > 0);
    assert_eq!(resident_bytes, resident_weight_bytes);
    assert_eq!(physical.resident_bytes()?, resident_weight_bytes);
    assert_eq!(physical.available_model_capacity()?, 0);
    eprintln!("HIP {weights} admitted, host={:?}", totals());
    let result = check(&runtime, &host, &physical);
    runtime.shutdown()?;
    assert_eq!(physical.resident_bytes()?, 0);
    assert_eq!(physical.available_model_capacity()?, cap);
    drop(physical);
    let released = arbiter.snapshot(&key)?;
    assert!(!released.fenced && released.reserved == 0);
    assert_eq!(totals(), baseline);
    eprintln!("HIP namespace and provider released, host={baseline:?}");
    result
}

#[test]
#[ignore = "requires a managed Qwen4 snapshot and isolated gfx1151"]
fn interleaved() -> Check {
    placed(|runtime, _, physical| {
        let reference = complete(runtime, "The", 2)?;
        eprintln!("isolated={reference}");
        assert_eq!(reference["prompt"], 1);
        assert_eq!(reference["finish"], "length");
        let before = runtime.scheduler_snapshot()?.unwrap().counters;
        let mut a = submit(runtime, ",", 8)?;
        let mut b = submit(runtime, "The", 2)?;
        let Some(ResponseEvent::TokenText { token: first, text }) = a.next()? else {
            panic!("missing cancellable token");
        };
        let Some(ResponseEvent::TokenText { token: left, .. }) = b.next()? else {
            panic!("missing peer token");
        };
        let live = runtime.scheduler_snapshot()?.unwrap().counters;
        let resident = physical.resident_bytes()?;
        eprintln!(
            "active={} resident={resident} ids={},{}",
            live.active, first.id, left.id
        );
        // A peer may already have finished by the time the observer runs.
        assert_eq!(live.peak, 2);
        assert!(live.committed_roots >= before.committed_roots + 2);
        cancel(a.as_mut())?;
        drop(a);
        let Some(ResponseEvent::TokenText { token: right, .. }) = b.next()? else {
            panic!("missing peer feedback");
        };
        assert_eq!((left.index, right.index), (0, 1));
        assert_eq!(reference["ids"], serde_json::json!([left.id, right.id]));
        let Some(ResponseEvent::Done {
            output,
            prompt_tokens: 1,
            cached_prompt_tokens: 0,
            completion_tokens: 2,
            reasoning_tokens: 0,
            finish_reason: "length",
        }) = b.next()?
        else {
            panic!("missing peer usage")
        };
        assert_eq!(reference["output"], output);
        assert!(b.next()?.is_none());
        drop(b);
        let retry = complete(runtime, ",", 1)?;
        eprintln!("peer={output:?} retry={retry}");
        assert_eq!(retry["ids"], serde_json::json!([first.id]));
        assert_eq!(retry["output"], text);
        let after = runtime.scheduler_snapshot()?.unwrap().counters;
        assert_eq!(after.cancelled - before.cancelled, 1);
        assert_eq!(after.failed, before.failed);
        assert_eq!(after.gpu_forwards, after.model_tokens);
        assert!(after.model_tokens - after.committed_roots <= 1);
        Ok(())
    })
}

#[cfg(feature = "serve")]
#[test]
#[ignore = "requires a managed Qwen4 snapshot, isolated gfx1151 and private loopback"]
fn http() -> Check {
    placed(|runtime, host, physical| {
        let weights = physical.resident_bytes()?;
        let pressure = super::leave_headroom(host, 1 << 20)?;
        let mut refused = submit(runtime, ",", 2)?;
        assert!(matches!(refused.next()?, Some(ResponseEvent::Error(e)) if e.status == 503));
        assert!(refused.next()?.is_none());
        drop((refused, pressure));
        assert_eq!(physical.resident_bytes()?, weights);
        assert_eq!(
            runtime
                .scheduler_snapshot()?
                .unwrap()
                .counters
                .committed_roots,
            0
        );
        let doc = super::raw::http_completion(runtime, "The capital of France is", 2, true)?;
        eprintln!("HTTP choices={} usage={}", doc["choices"], doc["usage"]);
        assert_eq!(doc["model"], ALIAS);
        assert_eq!(doc["usage"], super::uncached_usage(5, 2));
        let choice = &doc["choices"][0];
        assert_eq!(choice["finish_reason"], "length");
        assert_eq!(choice["token_ids"], serde_json::json!([11751, 13]));
        assert_eq!(choice["text"], " Paris.");
        let after = runtime.scheduler_snapshot()?.unwrap().counters;
        assert_eq!(
            (
                after.gpu_forwards,
                after.model_tokens,
                after.committed_roots
            ),
            (2, 6, 2) // One five-row prefill and one feedback turn.
        );
        Ok(())
    })
}
