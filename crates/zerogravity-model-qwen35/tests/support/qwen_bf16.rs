//! Exact CPU execution on approved original indexed Qwen snapshots.
use super::*;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};
use zerogravity_artifacts::cache::{CacheOptions, CacheStore};
use zerogravity_core::numerics::greedy_finite;
use zerogravity_core::resource_arbiter::{AllocationClass, AllocationRequest};
use zerogravity_core::speculation::propose_suffix;
use zerogravity_core::state::TaskCoordinator;
use zerogravity_cpu::source::greedy::Bf16GreedyHead;
use zerogravity_model_qwen35::{
    reference::{layer::LayerMath, source::CpuSource, state::StateBridge},
    tokenize::QwenTokenizer,
};

const SMALL: &str = "d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c";
const LARGE: &str = "88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52";
const SHARD: &str = "model.safetensors-00001-of-00001.safetensors";
const INDEX: &str = "model.safetensors.index.json";

#[test]
#[ignore = "requires approved Qwen3.5-0.8B BF16 snapshot and AVX2/FMA; run in release"]
fn original_bf16_k0_and_ordered_verification_replay_exactly() {
    ordered_replay(SMALL, 2 << 30);
}

#[test]
#[ignore = "requires approved Qwen3.5-2B BF16 snapshot and AVX2/FMA; run in release"]
fn original_bf16_larger_source_replays_exactly() {
    ordered_replay(LARGE, 6 << 30);
}

fn ordered_replay(snapshot: &str, budget: u64) {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    let store = CacheStore::open_existing(CacheOptions::new(None, 96 << 30)).unwrap();
    let lease = store.open_snapshot(snapshot).unwrap();
    let cfg = lease.read_verified("config.json", 1 << 20).unwrap();
    let index = lease.read_verified(INDEX, 1 << 20).unwrap();
    let shard = lease.entry(SHARD).unwrap();
    let arbiter = ResourceArbiter::new();
    let resource = PhysicalDeviceKey::new("host", "bf16-control").unwrap();
    arbiter.register(resource.clone(), budget).unwrap();
    let host = TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("qwen", "bf16-control").unwrap(),
    };
    let ledger = || host.arbiter.snapshot(&host.resource).unwrap();
    let config: Value = serde_json::from_slice(&cfg).unwrap();
    let eos = config["text_config"]["eos_token_id"].as_u64().unwrap() as u32;
    let (ids, chat_end) = {
        let bytes = lease.read_verified("tokenizer.json", 16 << 20).unwrap();
        let tokenizer = QwenTokenizer::from_approved_bytes(&bytes).unwrap();
        (
            tokenizer.encode("The capital of France is").unwrap(),
            tokenizer.eos(),
        )
    };
    // This diagnostic stops on either the text config's EOS or the approved
    // tokenizer's chat end. They are distinct source roles on this snapshot.
    let stops = [eos, chat_end];
    {
        let weights = SourceWeights::prepare_verified_shards(
            &index,
            lease.entry(INDEX).unwrap().digest(),
            vec![
                ExpectedSourceShard::new(
                    SHARD.into(),
                    Artifact::from_file(
                        lease.file(SHARD).unwrap().try_clone().unwrap(),
                        Path::new(SHARD),
                    )
                    .unwrap(),
                    shard.bytes(),
                    shard.digest().into(),
                )
                .unwrap(),
            ],
            SourceOpenLimits {
                max_owned_bytes: budget,
                max_metadata_bytes: 32 << 20,
                max_shards: 1,
                max_tensors: 1024,
            },
            &host,
        )
        .unwrap()
        .materialize()
        .unwrap();
        let cpu = CpuSource::bind(
            &weights,
            &cfg,
            lease.entry("config.json").unwrap().digest(),
            lease.entry(INDEX).unwrap().digest(),
        )
        .unwrap();
        let math = LayerMath::bf16_cpu_avx2_diagnostic(&cpu);
        let bridge = StateBridge::new(&math);
        let source_bytes = ledger().reserved;
        let mut control = bridge.coordinator_for_model(1).unwrap();
        let mut replay = bridge.coordinator_for_model(1).unwrap();
        let prepare = |owner: &TaskCoordinator, token| {
            bridge.prepare_diagnostic_token_bf16(owner, token).unwrap()
        };
        let compare = |control: &TaskCoordinator, replay: &TaskCoordinator| {
            assert_eq!(control.root().frontier, replay.root().frontier);
            assert_eq!(control.root().domains.len(), 42);
            assert_eq!(control.root().domains, replay.root().domains);
        };
        let (&last, prefix) = ids.split_last().unwrap();
        let reserve_peer = |bytes| {
            host.arbiter
                .admit(
                    &host.resource,
                    ResourceOwner::new("peer", "pressure").unwrap(),
                    &[AllocationRequest {
                        kind: AllocationClass::Other,
                        bytes,
                    }],
                )
                .unwrap()
        };
        let initial = replay.binding();
        assert!(matches!(
            bridge.prefill_diagnostic_bf16(&mut replay, &[prefix[0], u32::MAX]),
            Err(zerogravity_core::Error::Malformed(_))
        ));
        assert_eq!(replay.binding(), initial);
        let pressure = reserve_peer(ledger().remaining);
        let first_step = match bridge.prefill_diagnostic_bf16(&mut replay, prefix) {
            Err(zerogravity_core::Error::Resource(limit)) => limit.requested,
            _ => panic!("expected state-only host admission to refuse"),
        };
        assert_eq!(replay.binding(), initial);
        drop(pressure);

        let pressure = reserve_peer(ledger().remaining - first_step);
        let occupied = ledger().reserved;
        assert!(
            matches!(bridge.prefill_diagnostic_bf16(&mut replay, prefix),
            Err(zerogravity_core::Error::Resource(limit)) if limit.available < first_step)
        );
        assert_eq!(replay.root().frontier, 1);
        assert_eq!(
            ledger().reserved,
            occupied + bridge.diagnostic_state_bytes(1).unwrap()
        );
        drop(pressure);
        prepare(&control, prefix[0]).publish(&mut control).unwrap();
        compare(&control, &replay);

        bridge
            .prefill_diagnostic_bf16(&mut replay, &prefix[1..])
            .unwrap();
        assert!(!ledger().per_class.contains_key(&AllocationClass::Output));
        for &token in &prefix[1..] {
            prepare(&control, token).publish(&mut control).unwrap();
        }
        compare(&control, &replay);
        {
            let mut paired = bridge.coordinator_for_model(1).unwrap();
            let initial = paired.binding();
            assert!(matches!(
                bridge
                    .prefill_diagnostic_bf16_paired(&mut paired, &[prefix[0], prefix[1], u32::MAX]),
                Err(zerogravity_core::Error::Malformed(_))
            ));
            assert_eq!(paired.binding(), initial);
            let pressure = reserve_peer(ledger().remaining);
            let Err(zerogravity_core::Error::Resource(limit)) =
                bridge.prefill_diagnostic_bf16_paired(&mut paired, prefix)
            else {
                panic!("paired prefill must admit before computing");
            };
            assert_eq!(paired.binding(), initial);
            drop(pressure);
            let pressure = reserve_peer(ledger().remaining - limit.requested);
            let occupied = ledger().reserved;
            assert!(matches!(
                bridge.prefill_diagnostic_bf16_paired(&mut paired, prefix),
                Err(zerogravity_core::Error::Resource(_))
            ));
            assert_eq!(paired.root().frontier, 2);
            assert_eq!(
                ledger().reserved,
                occupied + bridge.diagnostic_state_bytes(2).unwrap()
            );
            drop(pressure);
            let cancelled = std::sync::atomic::AtomicBool::new(true);
            let held = paired.binding();
            assert!(
                StateBridge::new(&math)
                    .with_cancellation(&cancelled)
                    .prefill_diagnostic_bf16_paired(&mut paired, &prefix[2..])
                    .is_err()
            );
            assert_eq!(paired.binding(), held);
            bridge
                .prefill_diagnostic_bf16_paired(&mut paired, &prefix[2..])
                .unwrap();
            compare(&control, &paired);
            let pending = prepare(&paired, last);
            assert!(
                prepare(&control, last)
                    .logits()
                    .iter()
                    .zip(pending.logits())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let output = pending.publish(&mut paired).unwrap();
            assert_eq!(output.sequence, 1);
        }
        let boundary = replay.snapshot();
        let initial = replay.binding();
        let prior = replay.root().clone();
        let held = ledger().reserved;
        let pressure = reserve_peer(ledger().remaining);
        let one_step = match bridge.prepare_diagnostic_token_bf16(&replay, last) {
            Err(zerogravity_core::Error::Resource(limit)) => limit.requested,
            _ => panic!("expected host resource pressure"),
        };
        drop(pressure);
        assert_eq!(ledger().reserved, held);

        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let cancellable = StateBridge::new(&math).with_cancellation(&cancelled);
        let pending = cancellable
            .prepare_diagnostic_token_bf16(&replay, last)
            .unwrap();
        cancelled.store(true, Ordering::Release);
        assert!(pending.publish(&mut replay).is_err());
        assert!(
            cancellable
                .prefill_diagnostic_bf16(&mut replay, &[last])
                .is_err()
        );
        assert_eq!(ledger().reserved, held);
        assert_eq!(replay.binding(), initial);
        assert_eq!(replay.root(), &prior);
        let stale = prepare(&replay, last);
        // Restoring even the same frontier replaces the epoch.
        replay.restore(&boundary).unwrap();
        assert!(stale.publish(&mut replay).is_err());
        drop(prior);

        let mut token = last;
        let mut selected = Vec::new();
        let mut expected = Vec::new();
        let mut roots = Vec::new();
        let mut off_time = Duration::ZERO;
        let mut off_live = 0;
        for decision in 0..8 {
            let before = ledger().reserved;
            let start = Instant::now();
            let a = prepare(&control, token);
            assert_eq!(a.logits().len(), 248_320);
            let winner = greedy_finite(a.logits()).unwrap();
            off_live = off_live.max(ledger().reserved - before);
            let a = a.publish(&mut control).unwrap();
            off_time += start.elapsed();
            let b = prepare(&replay, token);
            let actual = greedy_finite(b.logits()).unwrap();
            assert_eq!(
                (actual.0, actual.1.to_bits()),
                (winner.0, winner.1.to_bits())
            );
            let b = b.publish(&mut replay).unwrap();
            assert_eq!(a.payload, b.payload);
            assert_eq!(a.sequence, ids.len() as u64 + decision);
            assert_eq!(b.sequence, decision + 1);
            compare(&control, &replay);
            expected.push(a);
            if decision < 4 {
                roots.push(control.root().clone());
            }
            token = winner.0;
            selected.push(token);
            if stops.contains(&token) {
                break;
            }
        }
        let stop = if stops.contains(&token) {
            "eos"
        } else {
            "limit"
        };
        eprintln!(
            "original BF16 {}: prompt {ids:?}, decisions {selected:?}, stops {stops:?}, finish {stop}, frontier {}, retained {} B",
            math.dtype().reference_name(),
            control.root().frontier,
            ledger().reserved,
        );
        let verify = |owner: &TaskCoordinator, proposals: &[u32], limit, stops: &[u32]| {
            bridge.prepare_diagnostic_greedy_bf16(owner, last, proposals, limit, stops)
        };
        let compare_root = |owner: &TaskCoordinator, index: usize| {
            let root = &roots[index];
            assert_eq!(owner.root().frontier, root.frontier);
            assert_eq!(owner.root().domains, root.domains);
        };
        assert!(selected.len() >= 4);
        let guesses = &selected[..2];
        replay.restore(&boundary).unwrap();
        let initial = replay.binding();
        let held = ledger().reserved;
        // Enough for step one, not enough while its private state/readout
        // coexist with step two. A partial match must not publish anything.
        let pressure = reserve_peer(ledger().remaining - one_step);
        let Err(zerogravity_core::Error::Resource(limit)) = verify(&replay, guesses, 3, &stops)
        else {
            panic!("expected host pressure after first private step");
        };
        assert!(limit.available < one_step);
        drop(pressure);
        assert_eq!(replay.binding(), initial);
        assert_eq!(ledger().reserved, held);

        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let cancelled_draft = StateBridge::new(&math)
            .with_cancellation(&cancelled)
            .prepare_diagnostic_greedy_bf16(&replay, last, guesses, 3, &stops)
            .unwrap();
        cancelled.store(true, Ordering::Release);
        assert!(cancelled_draft.publish(&mut replay).is_err());
        assert_eq!(replay.binding(), initial);
        assert_eq!(ledger().reserved, held);

        let foreign = verify(&replay, guesses, 3, &stops).unwrap();
        let sibling = control.binding();
        assert!(foreign.publish(&mut control).is_err());
        assert_eq!(control.binding(), sibling);
        let stale = verify(&replay, guesses, 3, &stops).unwrap();
        replay.restore(&boundary).unwrap();
        assert!(stale.publish(&mut replay).is_err());
        assert_eq!(ledger().reserved, held);

        let mut sequence = selected.len() as u64;
        for accepted in 0..=guesses.len() {
            replay.restore(&boundary).unwrap();
            let base = replay.binding();
            let mut proposals = guesses.to_vec();
            if accepted < proposals.len() {
                proposals[accepted..].fill(u32::MAX); // Never execute a rejected ID.
            }
            let prepared = verify(&replay, &proposals, 3, &stops).unwrap();
            assert_eq!(replay.binding(), base);
            let result = prepared.publish(&mut replay).unwrap();
            assert_eq!(result.matched, accepted);
            assert!(!result.stopped);
            assert_eq!(result.tokens, selected[..=accepted]);
            assert_eq!(replay.binding().root(), base.root() + 1);
            assert_eq!(replay.epoch(), base.session_epoch());
            assert_eq!(result.readouts.len(), result.tokens.len());
            for (actual, target) in result.readouts.iter().zip(&expected) {
                sequence += 1;
                assert_eq!(actual.sequence, sequence);
                assert_eq!(actual.root_id, replay.root().id);
                assert_eq!(actual.epoch, replay.epoch());
                assert_eq!(actual.payload, target.payload);
            }
            compare_root(&replay, accepted);
            // The last delivered ID must be used once by ordinary decode.
            let next = prepare(&replay, selected[accepted])
                .publish(&mut replay)
                .unwrap();
            sequence += 1;
            assert_eq!(next.sequence, sequence);
            assert_eq!(next.payload, expected[accepted + 1].payload);
            compare_root(&replay, accepted + 1);
        }
        for (limit, stop_ids, stopped) in [(1, &stops[..], false), (3, &selected[..1], true)] {
            replay.restore(&boundary).unwrap();
            let result = verify(&replay, guesses, limit, stop_ids)
                .unwrap()
                .publish(&mut replay)
                .unwrap();
            assert_eq!(result.tokens, selected[..1]);
            assert_eq!(result.matched, 1);
            assert_eq!(result.stopped, stopped);
            assert_eq!(result.readouts[0].payload, expected[0].payload);
            sequence += 1;
            compare_root(&replay, 0);
        }

        let paired = |owner: &TaskCoordinator, proposals: &[u32], limit, stops: &[u32]| {
            bridge.prepare_diagnostic_paired_greedy_bf16(owner, last, proposals, limit, stops)
        };
        replay.restore(&boundary).unwrap();
        let initial = replay.binding();
        let held = ledger().reserved;
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let prepared = StateBridge::new(&math)
            .with_cancellation(&cancelled)
            .prepare_diagnostic_paired_greedy_bf16(&replay, last, guesses, 2, &stops)
            .unwrap();
        cancelled.store(true, Ordering::Release);
        assert!(prepared.publish(&mut replay).is_err());
        assert_eq!(replay.binding(), initial);
        assert_eq!(ledger().reserved, held);

        let wrong = (0..)
            .find(|id| !guesses.contains(id) && !stops.contains(id))
            .unwrap();
        let pressure = reserve_peer(ledger().remaining - one_step);
        let prepared = paired(&replay, &[wrong, guesses[1]], 2, &stops).unwrap();
        drop(pressure);
        let correction = prepared.publish(&mut replay).unwrap();
        sequence += 1;
        assert_eq!(correction.tokens, selected[..1]);
        assert_eq!(correction.readouts[0].payload, expected[0].payload);
        compare_root(&replay, 0);
        drop(correction);

        let sibling = control.binding();
        for (proposals, limit, stop_ids, matched, count, stopped) in [
            (&[wrong, guesses[1]][..], 3, &stops[..], 0, 1, false),
            (&[guesses[0], wrong], 3, &stops, 1, 2, false),
            (guesses, 3, &stops, 2, 3, false),
            (guesses, 1, &stops, 1, 1, false),
            (&[wrong, guesses[1]], 3, &selected[..1], 0, 1, true),
            (guesses, 3, &selected[1..2], 2, 2, true),
        ] {
            replay.restore(&boundary).unwrap();
            let base = replay.binding();
            let prepared = paired(&replay, proposals, limit, stop_ids).unwrap();
            assert_eq!(replay.binding(), base);
            let result = prepared.publish(&mut replay).unwrap();
            assert_eq!(result.tokens, selected[..count]);
            assert_eq!(result.matched, matched);
            assert_eq!(result.stopped, stopped);
            assert_eq!(result.readouts.len(), count);
            assert_eq!(replay.root().id, base.root() + 1);
            for (actual, target) in result.readouts.iter().zip(&expected) {
                sequence += 1;
                assert_eq!(actual.sequence, sequence);
                assert_eq!(actual.root_id, replay.root().id);
                assert_eq!(actual.epoch, replay.epoch());
                assert_eq!(actual.payload, target.payload);
            }
            compare_root(&replay, count - 1);
            let held = ledger().reserved;
            if stopped && count == 2 {
                let mut packets = result.readouts.into_iter();
                drop(packets.next());
                assert_eq!(ledger().reserved, held); // Second slice still owns both bytes.
                drop(packets);
                assert_eq!(
                    ledger().reserved,
                    held - 2 * expected[0].payload.len() as u64
                );
            }
            let next = prepare(&replay, selected[count - 1])
                .publish(&mut replay)
                .unwrap();
            sequence += 1;
            assert_eq!(next.sequence, sequence);
            assert_eq!(next.payload, expected[count].payload);
            compare_root(&replay, count);
        }
        assert_eq!(control.binding(), sibling);

        let compare_packet = |payload: &[u8], token: u32, logits: &[u8]| {
            assert_eq!(payload.len(), 8);
            assert_eq!(payload[..4], token.to_le_bytes());
            let offset = token as usize * 4;
            assert_eq!(payload[4..], logits[offset..offset + 4]);
        };
        let suffix = |replay: &mut TaskCoordinator, arm, head: Option<&Bf16GreedyHead<'_>>| {
            replay.restore(&boundary).unwrap();
            let mut journal = ids.clone();
            let mut elapsed = Duration::ZERO;
            let mut live = 0;
            let (mut hits, mut misses, mut matched, mut rejected, mut delivered) = (0, 0, 0, 0, 0);
            while delivered < expected.len() {
                let before = ledger().reserved;
                let start = Instant::now();
                let tail = &journal[journal.len().saturating_sub(64)..];
                let proposal = propose_suffix(tail, NonZeroUsize::new(2).unwrap(), 2);
                let proposal_len = proposal.len();
                let pending_input = *journal.last().unwrap();
                let remaining = expected.len() - delivered;
                let prepared = match head {
                    Some(head) => bridge.prepare_diagnostic_compact_greedy_bf16(
                        replay,
                        pending_input,
                        proposal,
                        remaining,
                        &stops,
                        head,
                    ),
                    None => bridge.prepare_diagnostic_greedy_bf16(
                        replay,
                        pending_input,
                        proposal,
                        remaining,
                        &stops,
                    ),
                }
                .unwrap();
                live = live.max(ledger().reserved - before);
                let result = prepared.publish(replay).unwrap();
                elapsed += start.elapsed();
                hits += usize::from(proposal_len != 0);
                misses += usize::from(proposal_len == 0);
                matched += result.matched;
                rejected += usize::from(
                    result.matched < proposal_len && result.tokens.len() > result.matched,
                );
                delivered += result.tokens.len();
                let first = journal.len() - ids.len();
                assert_eq!(result.tokens, selected[first..delivered]);
                assert_eq!(result.readouts.len(), result.tokens.len());
                for ((actual, target), &token) in result
                    .readouts
                    .iter()
                    .zip(&expected[first..delivered])
                    .zip(&result.tokens)
                {
                    if head.is_some() {
                        compare_packet(&actual.payload, token, &target.payload);
                    } else {
                        assert_eq!(actual.payload, target.payload);
                    }
                }
                journal.extend(result.tokens);
                if result.stopped {
                    break;
                }
            }
            assert_eq!(delivered, selected.len());
            if snapshot == SMALL {
                // Only this continuation repeats a suffix within eight decisions.
                assert!(hits > 0 && misses > 0 && matched > 0);
            }
            compare(&control, replay);
            eprintln!(
                "ordered suffix {arm}: {delivered} decisions, {hits} hits/{misses} misses, {matched} accepted/{rejected} first mismatches; {elapsed:?}/{live} B sampled incremental live drafts (not peak)"
            );
        };
        eprintln!(
            "full-logit Off: {off_time:?}/{off_live} B sampled incremental live drafts (not peak)"
        );
        suffix(&mut replay, "full logits", None);
        let correction_root = roots[1].clone();
        drop(roots);
        let dense = math.bind_diagnostic_greedy_head().unwrap();
        let before_proxy = ledger().reserved;
        let start = Instant::now();
        let proxy = math
            .bind_diagnostic_greedy_head()
            .unwrap()
            .with_proxy()
            .unwrap();
        let cold = start.elapsed();
        let retained = ledger().reserved - before_proxy;
        assert_eq!(
            retained,
            math.geometry().vocab_size * (math.geometry().hidden_size / 32 * 18 + 3 * 4)
        );
        let x = math.embed_token(last).unwrap();
        let reference = dense.project(&x).unwrap();
        let pressure = reserve_peer(ledger().remaining);
        let fallback = proxy.project(&x).unwrap();
        assert_eq!(fallback.evaluated_rows, 248_320);
        assert_eq!(
            (fallback.token, fallback.value.to_bits()),
            (reference.token, reference.value.to_bits())
        );
        drop(pressure);

        replay.restore(&boundary).unwrap();
        let held = ledger().reserved;
        let binding = replay.binding();
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let pending = StateBridge::new(&math)
            .with_cancellation(&cancelled)
            .prepare_diagnostic_compact_greedy_bf16(&replay, last, guesses, 3, &stops, &proxy)
            .unwrap();
        cancelled.store(true, Ordering::Release);
        assert!(pending.publish(&mut replay).is_err());
        assert_eq!(replay.binding(), binding);
        assert_eq!(ledger().reserved, held);

        let pressure = reserve_peer(ledger().remaining - one_step);
        let Err(zerogravity_core::Error::Resource(limit)) = bridge
            .prepare_diagnostic_compact_greedy_bf16(&replay, last, guesses, 3, &stops, &proxy)
        else {
            panic!("expected compact verification pressure after the first private step")
        };
        assert!(limit.available < one_step);
        drop(pressure);
        assert_eq!(replay.binding(), binding);
        assert_eq!(ledger().reserved, held);

        let corrected = bridge
            .prepare_diagnostic_compact_greedy_bf16(
                &replay,
                last,
                &[guesses[0], u32::MAX],
                3,
                &stops,
                &proxy,
            )
            .unwrap()
            .publish(&mut replay)
            .unwrap();
        assert_eq!(corrected.tokens, selected[..2]);
        assert_eq!(corrected.matched, 1);
        assert!(!corrected.stopped);
        assert_eq!(replay.binding().root(), binding.root() + 1);
        assert_eq!(replay.root().frontier, correction_root.frontier);
        assert_eq!(replay.root().domains, correction_root.domains);
        for ((packet, target), &token) in corrected
            .readouts
            .iter()
            .zip(&expected)
            .zip(&corrected.tokens)
        {
            compare_packet(&packet.payload, token, &target.payload);
        }
        drop((corrected, correction_root));

        let mut times = [Duration::ZERO; 2];
        for (arm, head) in [&dense, &proxy].into_iter().enumerate() {
            replay.restore(&boundary).unwrap();
            let mut input = last;
            let mut exact_rows = 0;
            for (&token, target) in selected.iter().zip(&expected) {
                let start = Instant::now();
                let draft = bridge
                    .prepare_diagnostic_greedy_token_bf16(&replay, input, head)
                    .unwrap();
                exact_rows += draft.evaluated_rows();
                let packet = draft.publish(&mut replay).unwrap();
                times[arm] += start.elapsed();
                compare_packet(&packet.payload, token, &target.payload);
                input = token;
            }
            assert_eq!(exact_rows < selected.len() * 248_320, arm == 1);
            compare(&control, &replay);
            eprintln!(
                "compact greedy arm {arm}: {:?} for {} decisions, {exact_rows} exact rows",
                times[arm],
                selected.len()
            );
        }
        suffix(&mut replay, "compact dense", Some(&dense));
        suffix(&mut replay, "compact proxy", Some(&proxy));
        eprintln!("compact greedy proxy: {cold:?} cold preparation, {retained} B retained");
        let before_drop = ledger().reserved;
        drop(proxy);
        assert_eq!(ledger().reserved, before_drop - retained);
        let pending = *selected.last().unwrap();
        let a = prepare(&control, pending).publish(&mut control).unwrap();
        let b = prepare(&replay, pending).publish(&mut replay).unwrap();
        assert_eq!(a.payload, b.payload);
        compare(&control, &replay);
        drop((a, b, control, replay, boundary, expected));
        assert_eq!(ledger().reserved, source_bytes);

        let mtp_source = CpuSource::bind(
            &weights,
            &cfg,
            lease.entry("config.json").unwrap().digest(),
            lease.entry(INDEX).unwrap().digest(),
        )
        .unwrap()
        .with_diagnostic_mtp()
        .unwrap();
        let mtp_math = LayerMath::bf16_cpu_avx2_diagnostic(&mtp_source);
        let mtp = StateBridge::new(&mtp_math);
        let mut target = bridge.coordinator_for_model(1).unwrap();
        let mut ordered = mtp.coordinator_for_model(1).unwrap();
        let mut speculative = mtp.coordinator_for_model(1).unwrap();
        bridge.prefill_diagnostic_bf16(&mut target, prefix).unwrap();
        mtp.prefill_diagnostic_bf16(&mut ordered, prefix).unwrap();
        mtp.prefill_diagnostic_bf16_paired(&mut speculative, prefix)
            .unwrap();
        let compare_mtp =
            |actual: &TaskCoordinator, ordered: &TaskCoordinator, target: &TaskCoordinator| {
                assert_eq!(actual.root().frontier, target.root().frontier);
                assert_eq!(actual.root().frontier, ordered.root().frontier);
                assert_eq!(actual.root().domains, ordered.root().domains);
                assert_eq!(actual.root().domains.len(), target.root().domains.len() + 1);
                for (name, expected) in &target.root().domains {
                    assert_eq!(&actual.root().domains[name], expected);
                }
            };
        compare_mtp(&speculative, &ordered, &target);
        assert!(mtp.diagnostic_mtp_prediction_bf16(&target, last).is_err());
        let binding = speculative.binding();
        let held = ledger().reserved;
        let pressure = reserve_peer(ledger().remaining);
        assert!(matches!(
            mtp.prepare_diagnostic_mtp_greedy_bf16(&speculative, last, 2, &stops),
            Err(zerogravity_core::Error::Resource(_))
        ));
        drop(pressure);
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let private = StateBridge::new(&mtp_math)
            .with_cancellation(&cancelled)
            .prepare_diagnostic_mtp_greedy_bf16(&speculative, last, 2, &stops)
            .unwrap();
        cancelled.store(true, Ordering::Release);
        assert!(private.publish(&mut speculative).is_err());
        assert_eq!(speculative.binding(), binding);
        assert_eq!(ledger().reserved, held);
        let mut pending = last;
        let mut delivered = 0;
        let mut accepted = 0;
        while delivered < selected.len() {
            let result = mtp
                .prepare_diagnostic_mtp_greedy_bf16(
                    &speculative,
                    pending,
                    selected.len() - delivered,
                    &stops,
                )
                .unwrap()
                .publish(&mut speculative)
                .unwrap();
            assert!(!result.tokens.is_empty());
            assert_eq!(result.readouts.len(), result.tokens.len());
            accepted += result.matched;
            for (readout, expected) in result.readouts.iter().zip(&result.tokens) {
                let step = prepare(&target, pending);
                assert_eq!(greedy_finite(step.logits()).unwrap().0, *expected);
                let target_packet = step.publish(&mut target).unwrap();
                let ordered_packet = mtp
                    .prepare_diagnostic_token_bf16(&ordered, pending)
                    .unwrap()
                    .publish(&mut ordered)
                    .unwrap();
                assert_eq!(readout.payload, target_packet.payload);
                assert_eq!(readout.payload, ordered_packet.payload);
                assert_eq!(*expected, selected[delivered]);
                pending = *expected;
                delivered += 1;
            }
            compare_mtp(&speculative, &ordered, &target);
        }
        assert!(accepted > 0 && delivered >= 2 * accepted + 2); // Accept and correct.
        eprintln!("original BF16 private MTP: {accepted} accepted, {delivered} delivered");
        drop((target, ordered, speculative));
        assert_eq!(ledger().reserved, source_bytes);
    }
    assert_eq!(ledger().reserved, 0);
}
