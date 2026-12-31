//! Indexed originals on the same admitted CPU worker as dynamic FP8.
use super::{
    PARIS, ResponseEvent, ServingHost, cancel, leave_headroom,
    original_cpu::{self, Source},
    raw::{ALIAS, complete, drain, submit},
};
use crate::{
    Runtime,
    cache::{CacheOptions, CacheStore},
    runtime::TextConfig,
};
use std::sync::atomic::AtomicBool;
use zerogravity_engine::{
    model_instance::PreparedModel, router::statistics::Counters, scheduler::SchedulerLimits,
};
use zerogravity_model_qwen35::reference::{layer::LayerMath, state::StateBridge};

#[cfg(feature = "diagnostic-cpu-checkpoint")]
mod numerical;

const PIN: &str = "98cea13c169310196c4d8a113765f8fe58ab7a7961f0d1be69212c70dba8015e";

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
    windowed(Source::IndexedBf16(PIN), |runtime, host| {
        const INPUT: &str = "The capital of France is";
        let pressure = leave_headroom(host, 32 << 20)?;
        let mut refused = submit(runtime, INPUT, 2)?;
        assert!(matches!(refused.next()?, Some(ResponseEvent::Error(e)) if e.status == 503));
        assert!(refused.next()?.is_none());
        let before = runtime.scheduler_snapshot()?.unwrap().counters;
        assert_eq!((before.model_tokens, before.committed_roots), (0, 0));
        drop((refused, pressure));

        let reply = complete(runtime, INPUT, 2)?;
        let after = runtime.scheduler_snapshot()?.unwrap().counters;
        eprintln!("windowed original reply={reply}");
        // Five prompt positions, then consume the first readout on the populated root.
        check_steps(before, after, 6);
        assert_eq!(reply["prompt"], 5);
        assert_eq!(reply["finish"], "length");
        assert_eq!(reply["ids"], serde_json::json!([11751, 13]));
        assert_eq!(reply["output"], " Paris.");
        Ok(())
    })
}

#[test]
#[ignore = "managed original 27B, isolated release worker"]
fn indexed_bf16_windowed_cancel_retry() -> Check {
    cancel_retry(Source::IndexedBf16(PIN))
}

#[test]
#[ignore = "managed original 27B, isolated release worker"]
fn torch_bf16_windowed_prefill() -> Check {
    windowed(Source::TorchBf16(PIN), |runtime, _| {
        let before = runtime.scheduler_snapshot()?.unwrap().counters;
        // Same history as the HTTP request after its first feedback token,
        // but the comma and space now share one prompt publication.
        let reply = complete(runtime, ", ", 1)?;
        let after = runtime.scheduler_snapshot()?.unwrap().counters;
        eprintln!("Torch prompt window reply={reply}");
        assert_eq!(after.model_tokens - before.model_tokens, 2);
        assert_eq!(after.committed_roots - before.committed_roots, 1);
        assert_eq!(reply["prompt"], 2);
        assert_eq!(reply["ids"], serde_json::json!([16]));
        assert_eq!(reply["output"], "1");
        Ok(())
    })
}

#[test]
#[ignore = "managed original 27B, isolated release worker"]
fn torch_bf16_windowed_cancel_retry() -> Check {
    cancel_retry(Source::TorchBf16(PIN))
}

fn cancel_retry(source: Source<'_>) -> Check {
    windowed(source, |runtime, _| {
        let before = runtime.scheduler_snapshot()?.unwrap().counters;
        let mut interrupted = submit(runtime, ",", 2)?;
        let Some(ResponseEvent::TokenText { text, token }) = interrupted.next()? else {
            panic!("expected first token before cancellation");
        };
        cancel(interrupted.as_mut())?;
        drop(interrupted);
        let cancelled = runtime.scheduler_snapshot()?.unwrap().counters;
        eprintln!(
            "windowed original cancelled after id={} text={text:?} committed_roots={}",
            token.id,
            cancelled.committed_roots - before.committed_roots
        );
        assert_eq!((token.index, token.id, text.as_str()), (0, 220, " "));

        let retry = complete(runtime, ",", 1)?;
        let after = runtime.scheduler_snapshot()?.unwrap().counters;
        eprintln!("windowed original retry={retry}");
        assert_eq!(after.cancelled - before.cancelled, 1);
        assert_eq!(after.failed, before.failed);
        check_steps(cancelled, after, 1);
        assert_eq!(retry["prompt"], 1);
        assert_eq!(retry["finish"], "length");
        assert_eq!(retry["ids"], serde_json::json!([token.id]));
        Ok(())
    })
}

#[cfg(feature = "serve")]
#[test]
#[ignore = "managed original 27B, isolated release worker and loopback"]
fn indexed_bf16_windowed_http() -> Check {
    windowed_http(Source::IndexedBf16(PIN), &[220], " ")
}

#[cfg(feature = "serve")]
#[test]
#[ignore = "managed original 27B, isolated release worker and loopback"]
fn torch_bf16_windowed_http() -> Check {
    windowed_http(Source::TorchBf16(PIN), &[220, 16], " 1")
}

#[cfg(feature = "serve")]
fn windowed_http(source: Source<'_>, ids: &[u32], text: &str) -> Check {
    windowed(source, |runtime, host| {
        let before = runtime.scheduler_snapshot()?.unwrap().counters;
        let pressure = leave_headroom(host, 32 << 20)?;
        let mut refused = submit(runtime, ",", 2)?;
        assert!(matches!(refused.next()?, Some(ResponseEvent::Error(e)) if e.status == 503));
        assert!(refused.next()?.is_none());
        drop((refused, pressure));
        let doc = super::raw::http_completion(runtime, ",", ids.len(), true)?;
        let after = runtime.scheduler_snapshot()?.unwrap().counters;
        eprintln!(
            "windowed original HTTP choices={} usage={}",
            doc["choices"], doc["usage"]
        );
        check_steps(before, after, ids.len() as u64);
        assert_eq!(doc["model"], ALIAS);
        assert_eq!(doc["usage"], super::uncached_usage(1, ids.len()));
        let choice = &doc["choices"][0];
        assert_eq!(choice["finish_reason"], "length");
        assert_eq!(choice["token_ids"], serde_json::json!(ids));
        assert_eq!(choice["text"], text);
        Ok(())
    })
}

fn check_steps(before: Counters, after: Counters, expected: u64) {
    let tokens = after.model_tokens - before.model_tokens;
    let roots = after.committed_roots - before.committed_roots;
    eprintln!("windowed original model_tokens={tokens} committed_roots={roots}");
    assert_eq!((tokens, roots), (expected, expected));
}

fn windowed(source: Source<'_>, check: impl FnOnce(&Runtime, &ServingHost) -> Check) -> Check {
    let start = std::time::Instant::now();
    let config = TextConfig {
        workers: 1,
        active_per_worker: 1,
        max_context: if matches!(source, Source::TorchBf16(_)) {
            64
        } else {
            2048
        },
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
        source,
        config,
        &AtomicBool::new(false),
    )?;
    let retained = totals();
    eprintln!(
        "windowed original loaded host={retained:?} in {:?}",
        start.elapsed()
    );
    let result = check(&runtime, &host);
    runtime.shutdown()?;
    assert_eq!(totals(), baseline);
    eprintln!(
        "windowed original released host={baseline:?} in {:?}",
        start.elapsed()
    );
    result
}

fn cache() -> CacheOptions {
    CacheOptions::new(None, 96 << 30)
}

#[cfg(feature = "diagnostic-cpu-checkpoint")]
fn check_pair(model: &original_cpu::Model, host: &ServingHost) -> Check {
    use zerogravity_core::numerics::greedy_finite;
    use zerogravity_model_qwen35::reference::OriginalCpuSession;
    let source = model.cpu();
    let math = LayerMath::bf16_cpu_avx2_diagnostic(source);
    let bridge = StateBridge::new(&math);
    let start = || OriginalCpuSession::for_completion(source, 1, [248044, 248046]);
    let live = AtomicBool::new(false);
    let mut pair = [start()?, start()?];
    let mut controls = [
        bridge.coordinator_for_model(1)?,
        bridge.coordinator_for_model(1)?,
    ];
    let mut next = [0; 2];
    // Mix a short replacement with an append at a backing-growth boundary.
    // The long reader also crosses the grouped vector attention threshold.
    let short = model.tokenizer().prompt_tokens(",", false)?;
    let mut long = model.tokenizer().prompt_tokens(PARIS, false)?.repeat(32);
    let tail = model
        .tokenizer()
        .prompt_tokens("The capital of France is", false)?;
    long.truncate(512 - tail.len());
    long.extend(tail);
    assert_eq!(long.len(), 512);
    for (i, ids) in [short, long].into_iter().enumerate() {
        for _ in &ids {
            pair[i].advance(source, &ids, &live)?;
        }
        let (&last, prefix) = ids.split_last().unwrap();
        if !prefix.is_empty() {
            bridge.prefill_diagnostic_bf16(&mut controls[i], prefix)?;
        }
        let step = bridge.prepare_diagnostic_token_bf16(&controls[i], last)?;
        next[i] = greedy_finite(step.logits())?.0;
        step.publish(&mut controls[i])?;
        assert_eq!(pair[i].selected(), Some(next[i]));
    }
    let before = pair.each_ref().map(OriginalCpuSession::binding);
    assert_ne!(before[0].frontier(), before[1].frontier());
    let prepare = |pair: &[OriginalCpuSession; 2]| {
        OriginalCpuSession::prepare_decode_pair(source, pair.each_ref(), [&live; 2])
    };
    let pressure = leave_headroom(host, 1 << 20)?;
    assert!(prepare(&pair)?.is_none());
    drop(pressure);
    let ready = prepare(&pair)?.expect("admitted pair");
    assert!(!ready.commit(pair.each_mut(), [&live, &AtomicBool::new(true)])?);
    assert_eq!(pair.each_ref().map(OriginalCpuSession::binding), before);
    let ready = prepare(&pair)?.expect("retry");
    assert!(ready.shared_projections() > 0);
    for i in 0..2 {
        let step = bridge.prepare_diagnostic_token_bf16(&controls[i], next[i])?;
        assert!(
            ready.logits()[i]
                .iter()
                .map(|v| v.to_bits())
                .eq(step.logits().iter().map(|v| v.to_bits()))
        );
        next[i] = greedy_finite(step.logits())?.0;
        step.publish(&mut controls[i])?;
    }
    assert!(ready.commit(pair.each_mut(), [&live; 2])?);
    for i in 0..2 {
        assert_eq!(pair[i].selected(), Some(next[i]));
        assert_eq!(pair[i].binding().frontier(), before[i].frontier() + 1);
        assert!(pair[i].root().domains == controls[i].root().domains);
    }
    eprintln!(
        "CPU decode pair at {:?}: refusal, cancelled publication, retry, both full logits and all domains exact",
        before.map(|root| root.frontier())
    );
    Ok(())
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
        #[cfg(feature = "diagnostic-cpu-checkpoint")]
        check_pair(&model, &host)?;
        let tokenizer = model.tokenizer();
        assert!(tokenizer.is_stop(248044) && tokenizer.is_stop(248046));
        let mut ids = tokenizer.prompt_tokens(PARIS, false)?.repeat(4);
        ids.extend(tokenizer.prompt_tokens("The capital of France is", false)?);
        let (last, prefix) = ids.split_last().unwrap();
        let math = LayerMath::bf16_cpu_avx2_diagnostic(model.cpu());
        let bridge = StateBridge::new(&math);
        // One decode row after 16K crosses 64 MiB per KV layer on both sources.
        for positions in [16_385, 32_768] {
            let state = model.cpu().binding().numerical_state_bytes(positions)?;
            assert_eq!(bridge.diagnostic_state_bytes(positions)?, state.total()?);
        }
        assert!(bridge.diagnostic_state_bytes(32_769).is_err());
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
    assert!(caps.chat_allowed && !caps.realtime_text);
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
    if active > 1 {
        let inputs = [" 1 2 3 4 5 6 7 ", " 1 2 3 4 5 6 7 8 9 "];
        let before = runtime.scheduler_snapshot()?.unwrap().counters;
        let start = std::time::Instant::now();
        let pending = inputs.map(|prompt| submit(&runtime, prompt, 16));
        let replies = pending.map(|request| drain(request?, start));
        for (prompt, reply) in inputs.into_iter().zip(replies) {
            let concurrent = reply?;
            let single = complete(&runtime, prompt, 16)?;
            for key in ["prompt", "ids", "output", "finish"] {
                assert_eq!(concurrent[key], single[key]);
            }
        }
        let after = runtime.scheduler_snapshot()?.unwrap().counters;
        let pairs = after.cohort_publications - before.cohort_publications;
        assert!(pairs > 0);
        assert_eq!(after.cohort_rows - before.cohort_rows, 2 * pairs);
        assert_eq!(after.fused_batches - before.fused_batches, pairs);
        assert!(after.fused_projections > before.fused_projections);
        assert_eq!(after.gpu_forwards, before.gpu_forwards);
        assert_eq!(after.fused_sampler, before.fused_sampler);
        assert_eq!(after.failed, before.failed);
        eprintln!("{pairs} paired CPU decodes; unequal histories matched isolation");
    } else {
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
