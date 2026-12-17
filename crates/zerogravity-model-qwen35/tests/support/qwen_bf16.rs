//! Exact CPU execution on the approved original indexed 0.8B snapshot.
use super::*;
use zerogravity_artifacts::cache::{CacheOptions, CacheStore};
use zerogravity_core::numerics::greedy_finite;
use zerogravity_core::resource_arbiter::{AllocationClass, AllocationRequest};
use zerogravity_core::state::TaskCoordinator;
use zerogravity_model_qwen35::{
    reference::{layer::LayerMath, source::CpuSource, state::StateBridge},
    tokenize::QwenTokenizer,
};

const SNAPSHOT: &str = "d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c";
const SHARD: &str = "model.safetensors-00001-of-00001.safetensors";
const INDEX: &str = "model.safetensors.index.json";

#[test]
#[ignore = "requires approved Qwen3.5-0.8B BF16 snapshot and AVX2/FMA; run in release"]
fn original_bf16_k0_replays_full_logits_and_state() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    let store = CacheStore::open_existing(CacheOptions::new(None, 96 << 30)).unwrap();
    let lease = store.open_snapshot(SNAPSHOT).unwrap();
    let cfg = lease.read_verified("config.json", 1 << 20).unwrap();
    let index = lease.read_verified(INDEX, 1 << 20).unwrap();
    let shard = lease.entry(SHARD).unwrap();
    let arbiter = ResourceArbiter::new();
    let resource = PhysicalDeviceKey::new("host", "bf16-control").unwrap();
    arbiter.register(resource.clone(), 2 << 30).unwrap();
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
                max_owned_bytes: 2 << 30,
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
        for &token in prefix {
            let a = prepare(&control, token).publish(&mut control).unwrap();
            let b = prepare(&replay, token).publish(&mut replay).unwrap();
            assert_eq!(a.payload, b.payload);
            compare(&control, &replay);
        }
        let boundary = replay.snapshot();
        let initial = replay.binding();
        let prior = replay.root().clone();
        let held = ledger().reserved;
        let pressure = host
            .arbiter
            .admit(
                &host.resource,
                ResourceOwner::new("peer", "pressure").unwrap(),
                &[AllocationRequest {
                    kind: AllocationClass::Other,
                    bytes: ledger().remaining,
                }],
            )
            .unwrap();
        assert!(matches!(
            bridge.prepare_diagnostic_token_bf16(&replay, last),
            Err(zerogravity_core::Error::Resource(_))
        ));
        drop(pressure);
        assert_eq!(ledger().reserved, held);

        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let cancellable = StateBridge::new(&math).with_cancellation(&cancelled);
        let pending = cancellable
            .prepare_diagnostic_token_bf16(&replay, last)
            .unwrap();
        cancelled.store(true, Ordering::Release);
        assert!(pending.publish(&mut replay).is_err());
        assert_eq!(ledger().reserved, held);
        assert_eq!(replay.binding(), initial);
        assert_eq!(replay.root(), &prior);
        let stale = prepare(&replay, last);
        // Restoring even the same frontier replaces the epoch.
        replay.restore(&boundary).unwrap();
        assert!(stale.publish(&mut replay).is_err());
        drop((boundary, prior));

        let mut token = last;
        let mut selected = Vec::new();
        for decision in 0..8 {
            let a = prepare(&control, token);
            let b = prepare(&replay, token);
            assert_eq!(a.logits().len(), 248_320);
            let winner = greedy_finite(a.logits()).unwrap();
            let actual = greedy_finite(b.logits()).unwrap();
            assert_eq!(
                (actual.0, actual.1.to_bits()),
                (winner.0, winner.1.to_bits())
            );
            let a = a.publish(&mut control).unwrap();
            let b = b.publish(&mut replay).unwrap();
            assert_eq!(a.payload, b.payload);
            assert_eq!(a.sequence, ids.len() as u64 + decision);
            assert_eq!(b.sequence, a.sequence);
            compare(&control, &replay);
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
        drop((control, replay));
        assert_eq!(ledger().reserved, source_bytes);
    }
    assert_eq!(ledger().reserved, 0);
}
