//! Indexed originals on the same admitted CPU worker as dynamic FP8.
use super::{
    PARIS, ResponseEvent, ServingHost, cancel, leave_headroom,
    original_cpu::{self, Source},
    raw::{ALIAS, complete, submit},
};
use crate::{
    Runtime,
    cache::{CacheOptions, CacheStore},
    runtime::TextConfig,
};
use std::sync::atomic::AtomicBool;
use zerogravity_engine::{model_instance::PreparedModel, scheduler::SchedulerLimits};
use zerogravity_model_qwen35::reference::{layer::LayerMath, state::StateBridge};

type Check = Result<(), Box<dyn std::error::Error>>;

#[test]
#[ignore = "managed original 0.8B, isolated release worker"]
fn indexed_bf16_completion() -> Check {
    exercise(
        "d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c",
        3072,
        1,
    )
}

#[test]
#[ignore = "managed original 2B, isolated release worker"]
fn indexed_bf16_interleaved() -> Check {
    exercise(
        "88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52",
        6144,
        2,
    )
}

#[test]
#[ignore = "managed original 27B, isolated release worker"]
fn indexed_bf16_windowed_completion() -> Check {
    const PIN: &str = "98cea13c169310196c4d8a113765f8fe58ab7a7961f0d1be69212c70dba8015e";
    let config = TextConfig {
        workers: 1,
        active_per_worker: 1,
        max_context: 2048,
        max_output: 8,
        host_mib: 4096,
        max_pending: Some(1),
    };
    let host = ServingHost::new(config.host_mib)?;
    let admission = host.transfer_admission(ALIAS, "startup")?;
    crate::cpu::runtime::admit_global_rayon(&admission)?;
    crate::tokenize_admission::approve_arbiter(&admission, "bootstrap")?;
    let totals = || host.budget_snapshot().unwrap().totals();
    let baseline = totals();
    let runtime = Runtime::builder().build()?;
    original_cpu::load(
        &runtime,
        ALIAS,
        cache(),
        Source::IndexedBf16(PIN),
        config,
        &AtomicBool::new(false),
    )?;
    let retained = totals();
    eprintln!("windowed original loaded host={retained:?}");
    let pressure = leave_headroom(&host, 32 << 20)?;
    let mut refused = submit(&runtime, "The capital of France is", 1)?;
    assert!(matches!(refused.next()?, Some(ResponseEvent::Error(e)) if e.status == 503));
    assert!(refused.next()?.is_none());
    assert_eq!(
        runtime
            .scheduler_snapshot()?
            .unwrap()
            .counters
            .committed_roots,
        0
    );
    drop((refused, pressure));
    let reply = complete(&runtime, "The capital of France is", 1)?;
    let committed = runtime
        .scheduler_snapshot()?
        .unwrap()
        .counters
        .committed_roots;
    eprintln!(
        "windowed original reply={:?} ids={} prompt={} committed={committed}",
        reply["output"], reply["ids"], reply["prompt"]
    );
    assert_eq!(reply["prompt"], 5);
    assert_eq!(committed, 5);
    assert_eq!(reply["ids"], serde_json::json!([11751]));
    assert_eq!(reply["output"], " Paris");
    runtime.shutdown()?;
    assert_eq!(totals(), baseline);
    eprintln!("windowed original released host={baseline:?}");
    Ok(())
}

fn cache() -> CacheOptions {
    CacheOptions::new(None, 96 << 30)
}

fn exercise(pin: &str, host_mib: usize, active: usize) -> Check {
    let config = TextConfig {
        workers: 1,
        active_per_worker: active,
        max_context: 2048,
        max_output: 32,
        host_mib,
        max_pending: Some(2),
    };
    let host = ServingHost::new(host_mib)?;
    let admission = host.transfer_admission(ALIAS, "startup")?;
    crate::cpu::runtime::admit_global_rayon(&admission)?;
    crate::tokenize_admission::approve_arbiter(&admission, "bootstrap")?;
    let totals = || host.budget_snapshot().unwrap().totals();
    let baseline = totals();
    let source = Source::IndexedBf16(pin);
    {
        let lease = CacheStore::open_existing(cache())?.open_snapshot(pin)?;
        let prepare = |source| {
            original_cpu::prepare(
                &host,
                ALIAS,
                &lease,
                source,
                config.max_context,
                active,
                &AtomicBool::new(false),
            )
        };
        assert!(prepare(Source::DynamicFp8(pin)).is_err());
        let model = prepare(source)?;
        drop(lease);
        let tokenizer = model.tokenizer();
        assert!(tokenizer.is_stop(248044) && tokenizer.is_stop(248046));
        let mut ids = tokenizer.prompt_tokens(PARIS, false)?.repeat(4);
        ids.extend(tokenizer.prompt_tokens("The capital of France is", false)?);
        let (last, prefix) = ids.split_last().unwrap();
        let math = LayerMath::bf16_cpu_avx2_diagnostic(model.cpu());
        let bridge = StateBridge::new(&math);
        let mut serial = bridge.coordinator_for_model(1)?;
        let mut tiled = bridge.coordinator_for_model(1)?;
        let mut window = Default::default();
        // Nonempty KV across tiles, four-row tail, cancellation while a
        // prepared suffix is live. Only a committed position can survive.
        for (i, &id) in prefix.iter().enumerate() {
            if i == 2 {
                let before = tiled.binding();
                assert!(
                    StateBridge::new(&math)
                        .with_cancellation(&AtomicBool::new(true))
                        .advance_prompt(&mut tiled, &prefix[i..], &mut window)
                        .is_err()
                );
                assert_eq!(tiled.binding(), before);
            }
            bridge.advance_prompt(&mut tiled, &prefix[i..], &mut window)?;
            bridge.prefill_diagnostic_bf16(&mut serial, &[id])?;
            assert_eq!(tiled.root().frontier, i as u64 + 1);
            assert!(serial.root().domains == tiled.root().domains);
        }
        let a = bridge
            .prepare_diagnostic_token_bf16(&serial, *last)?
            .publish(&mut serial)?;
        let b = bridge
            .prepare_diagnostic_token_bf16(&tiled, *last)?
            .publish(&mut tiled)?;
        assert!(a.payload == b.payload && serial.root().domains == tiled.root().domains);
        eprintln!(
            "{} frontiers, {} domains, {} logits exact",
            ids.len(),
            serial.root().domains.len(),
            a.payload.len() / size_of::<f32>()
        );
    }
    assert_eq!(totals(), baseline);
    let runtime = Runtime::builder()
        .limits(SchedulerLimits {
            max_active: active,
            ..Default::default()
        })
        .build()?;
    let load = |cancel| {
        original_cpu::load(
            &runtime,
            ALIAS,
            cache(),
            source,
            config,
            &AtomicBool::new(cancel),
        )
    };
    assert_eq!(load(true).unwrap_err().status, 499);
    let pressure = leave_headroom(&host, 64 << 20)?;
    assert_eq!(load(false).unwrap_err().status, 503);
    drop(pressure);
    assert!(runtime.scheduler_snapshot()?.is_none());
    assert_eq!(totals(), baseline);
    load(false)?;
    let snapshot = runtime.snapshot()?;
    let caps = snapshot.catalog[0].capabilities.as_ref().unwrap();
    assert!(!caps.chat_allowed && !caps.realtime_text);
    assert_eq!(
        caps.details
            .artifact
            .as_ref()
            .unwrap()
            .cache_snapshot
            .as_deref(),
        Some(pin)
    );
    let pressure = leave_headroom(&host, 16 << 20)?;
    let mut refused = submit(&runtime, PARIS, 8)?;
    assert!(matches!(refused.next()?, Some(ResponseEvent::Error(e)) if e.status == 503));
    assert!(refused.next()?.is_none());
    assert_eq!(
        runtime
            .scheduler_snapshot()?
            .unwrap()
            .counters
            .committed_roots,
        0
    );
    drop((refused, pressure));
    let mut interrupted = submit(&runtime, "The capital of France is", 32)?;
    let mut peer = submit(&runtime, PARIS, 8)?;
    assert!(matches!(
        interrupted.next()?,
        Some(ResponseEvent::TokenText { .. })
    ));
    cancel(&mut *interrupted)?;
    drop(interrupted);
    assert!(
        matches!(peer.next()?, Some(ResponseEvent::TokenText { token, .. }) if token.id == 57590)
    );
    assert!(matches!(
        peer.next()?,
        Some(ResponseEvent::Done {
            prompt_tokens: 19,
            completion_tokens: 1,
            finish_reason: "stop",
            ..
        })
    ));
    assert!(peer.next()?.is_none());
    drop(peer);
    let retry = complete(&runtime, PARIS, 8)?;
    assert_eq!(retry["ids"], serde_json::json!([57590]));
    assert_eq!(retry["output"], "Paris");
    assert_eq!(retry["finish"], "stop");
    if active == 1 {
        // Cross many KV slabs through tokenization and the single-slot
        // scheduler. Lookahead must not inflate usage or commit counters.
        let corpus = include_str!("../../../../../../tools/serve-workloads/engineering.md");
        let excerpt = &corpus[..corpus.floor_char_boundary(5_500)];
        let input = PARIS.replacen("Reply", &format!("{excerpt}\n\nReply"), 1);
        let before = runtime.scheduler_snapshot()?.unwrap().counters;
        let response = complete(&runtime, &input, 8)?;
        let after = runtime.scheduler_snapshot()?.unwrap().counters;
        let prompt = response["prompt"].as_u64().unwrap();
        eprintln!(
            "{prompt} prompt, output {}, finish {}",
            response["output"], response["finish"]
        );
        assert!(prompt >= 1_000);
        assert_eq!(response["output"], "Paris");
        assert_eq!(response["finish"], "stop");
        assert_eq!(after.committed_roots - before.committed_roots, prompt + 1);
        assert_eq!(after.model_tokens - before.model_tokens, prompt + 1);
    }
    #[cfg(feature = "serve")]
    super::raw::check_http(&runtime)?;
    runtime.shutdown()?;
    assert_eq!(totals(), baseline);
    eprintln!(
        "active {active}: refusal, cancellation, peer, retry, stop and release to {} B",
        baseline.1
    );
    Ok(())
}
