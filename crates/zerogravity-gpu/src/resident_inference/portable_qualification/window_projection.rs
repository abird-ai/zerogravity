//! Real-source transactional sessions with bounded, synchronous HIP projections.
use super::{Backend, PCI, exact_words};
use crate::{HipWindowProjector, ResidentPhysical};
use std::sync::atomic::{AtomicBool, Ordering};
use zerogravity_artifacts::{
    cache::{CacheOptions, CacheStore},
    source_weights::{WindowOpenLimits, WindowProjector},
};
use zerogravity_core::{
    Error, Result,
    accelerator::WindowTransform,
    numerics::greedy_finite,
    resource_arbiter::{PhysicalDeviceKey, ResourceArbiter, ResourceOwner, TransferAdmission},
};
use zerogravity_model_qwen35::qwen4::{NativeTokenizer, TextSnapshotIds};

#[test]
#[ignore = "release X2 gfx1151; approved Qwen4 weight and text snapshots"]
fn physical_hip_projected_session() -> Result<()> {
    run(None)
}

#[cfg(feature = "hardware-abort-probe")]
#[test]
#[ignore = "release X2 gfx1151; real interrupted dispatch in a fresh isolated process"]
fn physical_hip_projected_unknown() -> Result<()> {
    run(Some(Fault::Projection))
}

#[cfg(feature = "hardware-abort-probe")]
#[test]
#[ignore = "release X2 gfx1151; interrupted recurrent state write in a fresh process"]
fn physical_hip_recurrent_unknown() -> Result<()> {
    run(Some(Fault::Recurrence))
}

#[cfg(feature = "hardware-abort-probe")]
#[test]
#[ignore = "release X2 gfx1151; interrupted causal convolution write in a fresh process"]
fn physical_hip_convolution_unknown() -> Result<()> {
    run(Some(Fault::Convolution))
}

#[derive(Clone, Copy)]
enum Fault {
    #[cfg(feature = "hardware-abort-probe")]
    Convolution,
    #[cfg(feature = "hardware-abort-probe")]
    Projection,
    #[cfg(feature = "hardware-abort-probe")]
    Recurrence,
}

fn run(interrupt: Option<Fault>) -> Result<()> {
    if cfg!(debug_assertions) {
        return Err(Error::Unsupported(
            "release-only physical comparison".into(),
        ));
    }
    assert!(matches!(
        std::env::var("ZG_NATIVE_GPU_ISOLATION").as_deref(),
        Ok("unshare-user-network" | "bubblewrap-child-network-namespace")
    ));
    let device = Backend::Hip.device();
    Backend::Hip.validate(&device)?;
    let admission = TransferAdmission {
        arbiter: ResourceArbiter::process_shared(),
        resource: PhysicalDeviceKey::new("host", "system-ram")?,
        owner: ResourceOwner::new("projected", "reference")?,
    };
    let arbiter = &admission.arbiter;
    arbiter.register_matching(admission.resource.clone(), 4 << 30)?;
    zerogravity_cpu::runtime::admit_global_rayon(&admission)?;
    let host_bytes = || arbiter.snapshot(&admission.resource).map(|s| s.reserved);
    let baseline = host_bytes()?;
    let cancel = AtomicBool::new(false);
    let weights = std::env::var("ZEROGRAVITY_QWEN4_WEIGHT_SNAPSHOT").unwrap();
    let approved = TextSnapshotIds {
        original: "56e00ea50c18cb0bc3040d9d097bb0813b8a569aadfd22e96480127f91350f69",
        weights: &weights,
    };
    let native = {
        let root = std::env::var_os("ZEROGRAVITY_QWEN4_CACHE").unwrap().into();
        let disk = std::env::var("ZEROGRAVITY_QWEN4_DISK_BYTES")
            .unwrap()
            .parse()
            .unwrap();
        let store = CacheStore::open_existing(CacheOptions::new(Some(root), disk))?;
        let lease = store.open_snapshot_descriptors(approved.weights)?;
        let assets = store.open_snapshot(approved.original)?;
        NativeTokenizer::from_snapshots(
            &assets,
            &lease,
            approved,
            WindowOpenLimits {
                max_source_bytes: lease.manifest().total_bytes(),
                scan_chunk_bytes: 512 << 10,
                ..Default::default()
            },
            &admission,
            &cancel,
        )?
    };
    assert_eq!(native.snapshot_ids(), Some(approved));
    let model = native.model();
    let prompt = native.encode("The capital of France is")?;
    assert_eq!(prompt.ids().len(), 5);
    let physical = ResidentPhysical::new(device, 512 << 20, 2 << 30)?;
    let key = physical.physical_key();
    assert_eq!(key, PhysicalDeviceKey::new("pci", PCI)?);
    let capacity = physical.available_model_capacity()?;
    let budget = arbiter.snapshot(&key)?;
    assert_eq!(budget.reserved, capacity as u64);
    assert_eq!(budget.limit, 2 << 30);
    let attach = |bytes| {
        HipWindowProjector::attach(
            &physical,
            model.source(),
            ResourceOwner::new("projected", "hip")?,
            bytes,
        )
    };
    let before = host_bytes()?;
    let config = model.config();
    let layers = config
        .layer_types
        .iter()
        .filter(|&&kind| kind == zerogravity_model_qwen35::qwen4::LayerType::LinearAttention)
        .count();
    let inner = config.linear_num_value_heads * config.linear_value_head_dim;
    let matrix = inner * config.linear_key_head_dim;
    let convolution = (inner + 2 * config.linear_key_head_dim * config.linear_num_key_heads)
        * (config.linear_conv_kernel_dim - 1);
    let ple = config.hidden_size
        * config.hc_count
        * config.ngram_size
        * (config.ple_conv_kernel_size - 1);
    let state_bytes =
        3 * size_of::<f32>() * (layers * (matrix + convolution) as usize + ple as usize);
    // Pressure after the first layer must retire previously admitted banks.
    let partial = attach(state_bytes - 1)?;
    assert!(matches!(
        model.projected_session(512, &partial, &cancel),
        Err(Error::Limit(_) | Error::Resource(_))
    ));
    assert_eq!(physical.resident_bytes()?, 0);
    partial.shutdown()?;
    // A refused first tile must not submit, fence, or advance the logical root.
    let tiny = attach(state_bytes + 4096)?;
    {
        let mut rejected = model.projected_session(512, &tiny, &cancel)?;
        let base = rejected.binding();
        let err = rejected
            .prepare(prompt.ids(), &cancel)
            .err()
            .expect("tile larger than the envelope");
        assert!(matches!(err, Error::Resource(_) | Error::Limit(_)), "{err}");
        assert_eq!(rejected.binding(), base);
    }
    tiny.shutdown()?;
    assert_eq!(physical.available_model_capacity()?, capacity);
    assert_eq!(host_bytes()?, before);
    assert!(!arbiter.snapshot(&key)?.fenced);
    let projector = attach(capacity)?;
    // Refuse unsupported activation inputs before arming a flight. An unpadded
    // tail still uses the same GGML exponential, even on a single row.
    let silu = |values: &mut [f32]| {
        projector.transform(
            WindowTransform::Silu {
                values,
                multiplier: None,
                vector: true,
            },
            &cancel,
        )
    };
    assert!(matches!(silu(&mut [257.]), Err(Error::Unsupported(_))));
    assert!(silu(&mut [f32::NAN]).is_err());
    let mut tail = [-0., -3.5, 1., 5.];
    let expected = tail.map(zerogravity_cpu::ops::ggml_source_silu);
    silu(&mut tail)?;
    exact_words(&expected, &tail, "vector SiLU tail")?;
    assert!(!arbiter.snapshot(&key)?.fenced);
    assert_eq!(physical.resident_bytes()?, 0);
    eprintln!(
        "Prepared {weights}, provider={capacity}, device={}, refused small envelope, host={before}",
        budget.limit
    );
    {
        let mut gpu = model.projected_session(512, &projector, &cancel)?;
        let mut cpu = model.session(512, &cancel)?;
        assert_eq!(physical.resident_bytes()?, state_bytes);
        let peer = model.projected_session(512, &projector, &cancel)?;
        assert!(matches!(
            model.projected_session(512, &projector, &cancel),
            Err(Error::Limit(_) | Error::Resource(_))
        ));
        assert_eq!(physical.resident_bytes()?, 2 * state_bytes);
        drop(peer);
        assert_eq!(physical.resident_bytes()?, state_bytes);
        eprintln!(
            "Live recurrent banks: {state_bytes} device bytes per session; two admitted, third refused"
        );
        let mut feedback = [0];
        for step in 0..2 {
            let ids = if step == 0 { prompt.ids() } else { &feedback };
            let reference = cpu.prepare(ids, &cancel)?;
            let expected = reference.logits().unwrap();
            assert_eq!(expected.len(), 248320);
            assert!(expected.iter().all(|x| x.is_finite()));
            let base = gpu.binding();
            let attempt = gpu.prepare(ids, &cancel)?;
            exact_words(expected, attempt.logits().unwrap(), "projected logits")?;
            assert_eq!(physical.resident_bytes()?, state_bytes);
            #[cfg(feature = "hardware-abort-probe")]
            if let Some(fault) = interrupt {
                let mut sibling = model.projected_session(512, &projector, &cancel)?;
                let initial = sibling.binding();
                let held = host_bytes()?;
                let (hook, expected) = match fault {
                    Fault::Convolution => (
                        &projector.interrupt_convolution,
                        "interrupted convolution dispatch",
                    ),
                    Fault::Recurrence => (
                        &projector.interrupt_recurrence,
                        "interrupted recurrent dispatch",
                    ),
                    Fault::Projection => (
                        &projector.interrupt_after_launch,
                        "interrupted window dispatch",
                    ),
                };
                hook.store(true, Ordering::Release);
                let error = sibling
                    .prepare(ids, &cancel)
                    .err()
                    .expect("injected failure");
                assert!(
                    matches!(error, Error::State(ref s) if s == expected),
                    "{error}"
                );
                assert_eq!(sibling.binding(), initial);
                assert!(attempt.commit().is_err());
                assert_eq!(gpu.binding(), base);
                assert!(sibling.prepare(ids, &cancel).is_err());
                let pinned = physical.resident_bytes()?;
                assert!(pinned > 2 * state_bytes);
                assert!(host_bytes()? > held);
                let device = arbiter.snapshot(&key)?;
                assert!(device.fenced && device.reserved >= capacity as u64);
                eprintln!(
                    "Unknown completion fenced; cancelled publication, retained device={pinned}, host before={held}, after={}",
                    host_bytes()?
                );
                drop(sibling);
                drop(gpu);
                drop(reference);
                drop(cpu);
                assert!(projector.shutdown().is_err());
                drop(physical);
                let retained = arbiter.snapshot(&key)?;
                assert!(retained.fenced && retained.reserved >= capacity as u64);
                let host = host_bytes()?;
                assert!(host > before + (512 << 20));
                eprintln!(
                    "After session and provider drop: fenced, reserved={}, host={host}, source baseline={before}",
                    retained.reserved
                );
                return Ok(());
            }
            let attempt = if step == 1 {
                cancel.store(true, Ordering::Release);
                assert!(attempt.commit().is_err());
                assert_eq!(gpu.binding(), base);
                cancel.store(false, Ordering::Release);
                let retry = gpu.prepare(ids, &cancel)?;
                exact_words(expected, retry.logits().unwrap(), "projected retry")?;
                retry
            } else {
                attempt
            };
            let next = greedy_finite(expected)?.0;
            let frontier = reference.commit()?.frontier();
            assert_eq!(attempt.commit()?.frontier(), frontier);
            assert!(gpu.same_committed_state(&cpu)?);
            if step == 0 {
                let base = gpu.binding();
                #[cfg(feature = "hardware-abort-probe")]
                {
                    projector.cancel_recurrence.store(true, Ordering::Release);
                    let error = gpu
                        .prepare(&[next], &cancel)
                        .err()
                        .expect("post-dispatch cancellation");
                    assert!(
                        matches!(error, Error::State(ref s) if s == "cancelled after window dispatch"),
                        "{error}"
                    );
                    cancel.store(false, Ordering::Release);
                    assert_eq!(gpu.binding(), base);
                    assert!(!arbiter.snapshot(&key)?.fenced);
                    assert_eq!(physical.resident_bytes()?, state_bytes);
                    assert!(gpu.same_committed_state(&cpu)?);
                }
                // Cross the dilation period so a PLE lane is written twice.
                let attempt =
                    gpu.prepare(&[next, prompt.ids()[0], next, prompt.ids()[1]], &cancel)?;
                cancel.store(true, Ordering::Release);
                assert!(attempt.commit().is_err());
                cancel.store(false, Ordering::Release);
                assert_eq!(gpu.binding(), base);
                assert!(gpu.same_committed_state(&cpu)?);
            }
            feedback = [next];
            eprintln!(
                "CPU vs HIP: state and all 248320 logits identical at frontier {frontier}, token {next}"
            );
        }
        // Duplicate token and n-gram rows across a multi-batch gather, state only.
        let p = prompt.ids();
        let tail = [p[0], p[1], p[2], p[3], p[4], p[0], p[1], p[2]];
        let end = cpu.prefill_without_logits(&tail, &cancel)?.frontier();
        assert_eq!(gpu.prefill_without_logits(&tail, &cancel)?.frontier(), end);
        assert!(gpu.same_committed_state(&cpu)?);
        assert_eq!(physical.resident_bytes()?, state_bytes);
        eprintln!("Duplicate-row state-only continuation identical at frontier {end}");
    }
    assert!(interrupt.is_none());
    projector.shutdown()?;
    assert_eq!(host_bytes()?, before);
    assert_eq!(physical.resident_bytes()?, 0);
    assert_eq!(physical.available_model_capacity()?, capacity);
    drop((physical, prompt, native));
    let released = arbiter.snapshot(&key)?;
    assert!(!released.fenced && released.reserved == 0);
    assert_eq!(host_bytes()?, baseline);
    Ok(())
}
