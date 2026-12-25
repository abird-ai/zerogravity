//! Original Qwen3.8 dense-text geometry bound to exact owned shard bytes.
#![cfg(all(feature = "cache", target_os = "linux"))]

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use zerogravity_artifacts::SourceWeights;
use zerogravity_artifacts::artifact::Artifact;
use zerogravity_artifacts::cache::TransferAdmission;
use zerogravity_artifacts::source_weights::{ExpectedSourceShard, SourceOpenLimits};
use zerogravity_core::encoding::StoredTensorEncoding;
use zerogravity_core::resource_arbiter::{PhysicalDeviceKey, ResourceArbiter, ResourceOwner};
use zerogravity_model_qwen35::source::owned::QwenOriginalText;
use zerogravity_model_qwen35::source::safetensors::QwenTextConfig;
#[cfg(all(feature = "cpu", feature = "text", target_arch = "x86_64"))]
#[path = "support/qwen_bf16.rs"]
mod qwen_bf16;

const A: &str = "model-00001-of-00002.safetensors";
const B: &str = "model-00002-of-00002.safetensors";

struct Fixture {
    directory: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let directory = std::env::temp_dir().join(format!(
            "zg-qwen-owned-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        Self { directory }
    }
    fn create(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.directory.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.directory);
    }
}
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn config() -> Vec<u8> {
    let layers = [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ];
    serde_json::to_vec(&json!({
        "architectures":["Qwen3_5ForConditionalGeneration"],
        "model_type":"qwen3_5",
        "tie_word_embeddings":false,
        "text_config":{
            "model_type":"qwen3_5_text",
            "num_hidden_layers":4,
            "layer_types":layers,
            "hidden_size":4,
            "num_attention_heads":2,
            "num_key_value_heads":1,
            "head_dim":4,
            "vocab_size":16,
            "max_position_embeddings":1024,
            "full_attention_interval":4,
            "linear_conv_kernel_dim":2,
            "linear_num_key_heads":1,
            "linear_num_value_heads":2,
            "linear_key_head_dim":2,
            "linear_value_head_dim":2,
            "intermediate_size":8,
            "hidden_act":"silu",
            "attention_bias":false,
            "attention_dropout":0.0,
            "attn_output_gate":true,
            "output_gate_type":"swish",
            "rms_norm_eps":0.000001,
            "tie_word_embeddings":false,
            "partial_rotary_factor":0.5,
            "rope_parameters":{
                "rope_type":"default",
                "rope_theta":10000.0,
                "partial_rotary_factor":0.5
            }
        }
    }))
    .unwrap()
}
fn bytes_for(dtype: &str, shape: &[u64]) -> Vec<u8> {
    let count = shape.iter().product::<u64>() as usize;
    let mut out = Vec::new();
    match dtype {
        "F32" => {
            for _ in 0..count {
                out.extend(1.0f32.to_le_bytes())
            }
        }
        "F16" => {
            for _ in 0..count {
                out.extend(0x3c00u16.to_le_bytes())
            }
        }
        "BF16" => {
            for _ in 0..count {
                out.extend(0x3f80u16.to_le_bytes())
            }
        }
        _ => panic!("unregistered fixture dtype"),
    }
    out
}
struct Entry {
    name: String,
    shape: Vec<u64>,
    dtype: &'static str,
}
#[derive(Clone, Copy)]
enum Variation {
    Normal,
    WrongMatrixShape,
    MissingHead,
    ExtraTextTensor,
}
fn build_entries(raw_config: &[u8], variation: Variation) -> Vec<Entry> {
    let cfg = QwenTextConfig::from_json(raw_config).unwrap();
    let mut specs = cfg.tensor_specs().unwrap();
    assert!(specs.len() > 50);
    if matches!(variation, Variation::MissingHead) {
        specs.retain(|s| s.name != "lm_head.weight");
    }
    if matches!(variation, Variation::WrongMatrixShape) {
        let target = specs
            .iter_mut()
            .find(|s| s.name.ends_with(".linear_attn.in_proj_qkv.weight"))
            .unwrap();
        target.shape[1] += 1;
    }
    let mut entries = specs
        .into_iter()
        .map(|spec| {
            let dtype = if spec.name.ends_with("self_attn.q_proj.weight") {
                "BF16"
            } else if spec.name.ends_with("mlp.gate_proj.weight") {
                "F16"
            } else {
                "F32"
            };
            Entry {
                name: spec.name,
                shape: spec.shape,
                dtype,
            }
        })
        .collect::<Vec<_>>();
    if matches!(variation, Variation::ExtraTextTensor) {
        entries.push(Entry {
            name: "model.language_model.layers.0.unregistered_timestep.weight".into(),
            shape: vec![2],
            dtype: "F32",
        });
    }
    // Other components from multimodal/Qwen MTP may coexist in the original
    // index but this ordinary text binder must not promote them.
    entries.push(Entry {
        name: "model.visual.patch_embedding.weight".into(),
        shape: vec![2],
        dtype: "F32",
    });
    entries.push(Entry {
        name: "mtp.unqualified.weight".into(),
        shape: vec![2],
        dtype: "F16",
    });
    entries
}
fn safetensors(entries: &[Entry]) -> (Vec<u8>, u64) {
    assert!(!entries.is_empty());
    let mut names = BTreeMap::new();
    let mut data = Vec::new();
    for entry in entries {
        let bytes = bytes_for(entry.dtype, &entry.shape);
        let start = data.len() as u64;
        data.extend_from_slice(&bytes);
        names.insert(
            entry.name.clone(),
            json!({
                "dtype":entry.dtype,
                "shape":entry.shape,
                "data_offsets":[start,data.len() as u64]
            }),
        );
    }
    let header = serde_json::to_vec(&names).unwrap();
    let payload = data.len() as u64;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend(header);
    bytes.extend(data);
    (bytes, payload)
}
struct SourceFixture {
    _fixture: Fixture,
    config: Vec<u8>,
    index: Vec<u8>,
    original: SourceWeights,
    admission: TransferAdmission,
    key: PhysicalDeviceKey,
}
impl SourceFixture {
    fn new(variation: Variation) -> Self {
        let fixture = Fixture::new();
        let config = config();
        let entries = build_entries(&config, variation);
        let mut first = Vec::new();
        let mut second = Vec::new();
        let mut weight_map = BTreeMap::new();
        for (i, entry) in entries.into_iter().enumerate() {
            if i.is_multiple_of(2) {
                weight_map.insert(entry.name.clone(), A);
                first.push(entry);
            } else {
                weight_map.insert(entry.name.clone(), B);
                second.push(entry);
            }
        }
        let (raw_a, payload_a) = safetensors(&first);
        let (raw_b, payload_b) = safetensors(&second);
        fixture.create(A, &raw_a);
        fixture.create(B, &raw_b);
        let index = serde_json::to_vec(&json!({
            "metadata":{"total_size":payload_a+payload_b},
            "weight_map":weight_map
        }))
        .unwrap();
        let arbiter = ResourceArbiter::new();
        let key = PhysicalDeviceKey::new("test-host", "qwen-owned").unwrap();
        arbiter.register(key.clone(), 64 * 1024 * 1024).unwrap();
        let admission = TransferAdmission {
            arbiter,
            resource: key.clone(),
            owner: ResourceOwner::new("qwen", "original").unwrap(),
        };
        let shards = vec![
            ExpectedSourceShard::new(
                A.into(),
                Artifact::from_file(File::open(fixture.directory.join(A)).unwrap(), Path::new(A))
                    .unwrap(),
                raw_a.len() as u64,
                hash(&raw_a),
            )
            .unwrap(),
            ExpectedSourceShard::new(
                B.into(),
                Artifact::from_file(File::open(fixture.directory.join(B)).unwrap(), Path::new(B))
                    .unwrap(),
                raw_b.len() as u64,
                hash(&raw_b),
            )
            .unwrap(),
        ];
        let original = SourceWeights::prepare_verified_shards(
            &index,
            &hash(&index),
            shards,
            SourceOpenLimits {
                max_owned_bytes: 8 * 1024 * 1024,
                max_metadata_bytes: 32 * 1024 * 1024,
                max_shards: 2,
                max_tensors: 200,
            },
            &admission,
        )
        .unwrap()
        .materialize()
        .unwrap();
        Self {
            _fixture: fixture,
            config,
            index,
            original,
            admission,
            key,
        }
    }
    fn bind(&self) -> zerogravity_artifacts::Result<QwenOriginalText<'_>> {
        QwenOriginalText::bind(
            &self.original,
            &self.config,
            &hash(&self.config),
            &hash(&self.index),
        )
    }
}
#[test]
fn original_small_hybrid_all_text_tensor_headers_bind_to_the_same_owned_index() {
    let fixture = SourceFixture::new(Variation::Normal);
    let bound = fixture.bind().unwrap();
    assert_eq!(
        bound.text_tensor_count(),
        QwenTextConfig::from_json(&fixture.config)
            .unwrap()
            .tensor_specs()
            .unwrap()
            .len()
    );
    assert!(bound.text_tensor_count() > 50);
    assert_eq!(bound.other_tensor_count(), 2);
    assert_eq!(bound.source_identity(), fixture.original.source_identity());
    assert_eq!(
        bound.verified_index_sha256(),
        Some(hash(&fixture.index).as_str())
    );
    assert_eq!(bound.config_sha256(), hash(&fixture.config));
    let geometry = bound.config().geometry();
    assert_eq!(geometry.hidden_size, 4);
    assert_eq!(geometry.layers.len(), 4);
    assert_eq!(
        (geometry.recurrent_key_heads, geometry.recurrent_value_heads),
        (Some(1), Some(2))
    );
    assert!(bound.numerical_state_bytes(16).unwrap().total().unwrap() > 0);
    assert!(bound.numerical_state_bytes(1025).is_err());
    let embedding = bound.embedding_region(0).unwrap();
    assert_eq!(
        embedding.source_identity,
        fixture.original.source_identity()
    );
    assert_eq!(embedding.width, 4);
    assert_eq!(embedding.vocabulary, 16);
    assert_eq!(embedding.packed_weights.len(), 16 * 4 * 4);
    assert!(bound.embedding_region(16).is_err());
    let q = bound
        .text_tensor("model.language_model.layers.3.self_attn.q_proj.weight")
        .unwrap();
    assert_eq!(
        q.kind,
        StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16)
    );
    assert_eq!(q.shape, &[16, 4]);
    let gate = bound
        .text_tensor("model.language_model.layers.0.mlp.gate_proj.weight")
        .unwrap();
    assert_eq!(
        gate.kind,
        StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F16)
    );
    assert_eq!(gate.shape, &[8, 4]);
    assert!(
        bound
            .text_tensor("model.visual.patch_embedding.weight")
            .is_err()
    );
    assert!(bound.text_tensor("mtp.unqualified.weight").is_err());
    assert!(
        fixture
            .admission
            .arbiter
            .snapshot(&fixture.key)
            .unwrap()
            .reserved
            > 0
    );
    drop(bound);
    drop(fixture);
}
#[test]
fn original_qwen_binding_refuses_wrong_missing_extra_shapes_and_source_hashes() {
    for variation in [
        Variation::WrongMatrixShape,
        Variation::MissingHead,
        Variation::ExtraTextTensor,
    ] {
        let fixture = SourceFixture::new(variation);
        assert!(fixture.bind().is_err());
    }
    let fixture = SourceFixture::new(Variation::Normal);
    assert!(
        QwenOriginalText::bind(
            &fixture.original,
            &fixture.config,
            &"0".repeat(64),
            &hash(&fixture.index)
        )
        .is_err()
    );
    assert!(
        QwenOriginalText::bind(
            &fixture.original,
            &fixture.config,
            &hash(&fixture.config),
            &"0".repeat(64)
        )
        .is_err()
    );
    let mut bad = serde_json::from_slice::<Value>(&fixture.config).unwrap();
    bad["text_config"]["hidden_act"] = json!("relu");
    let unsupported = serde_json::to_vec(&bad).unwrap();
    assert!(
        QwenOriginalText::bind(
            &fixture.original,
            &unsupported,
            &hash(&unsupported),
            &hash(&fixture.index)
        )
        .is_err()
    );
    assert!(
        QwenOriginalText::bind(
            &fixture.original,
            &fixture.config,
            "bad digest",
            &hash(&fixture.index)
        )
        .is_err()
    );
}

#[cfg(feature = "cpu")]
#[test]
#[ignore = "requires managed Surogate Qwen3.5-0.8B-FP8 snapshot; run in release"]
fn dynamic_fp8_single_file_proposes_and_commits_all_text_domains() {
    use zerogravity_artifacts::cache::{CacheOptions, CacheStore};
    use zerogravity_model_qwen35::reference::{
        layer::LayerMath, source::CpuSource, state::StateBridge,
    };

    const SNAPSHOT: &str = "aa341154689615b4c9b122dac192a255f6622c0186790e8bd875777742a248d6";
    const CONFIG: &str = "945bd6d8180dc40f42d12de3a052e8e6db8cc4ee52a8913c06dffa162e51d5d0";
    const FILE: &str = "4a9184fa288658548de47389cb049c2655d61647c7efe392d420bbb7e6f17a29";
    let store = CacheStore::open_existing(CacheOptions::new(None, 96 << 30)).unwrap();
    let lease = store.open_snapshot(SNAPSHOT).unwrap();
    let cfg = lease.read_verified("config.json", 1 << 20).unwrap();
    let arbiter = ResourceArbiter::new();
    let resource = PhysicalDeviceKey::new("host", "fp8").unwrap();
    arbiter.register(resource.clone(), 2 << 30).unwrap();
    let host = TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("qwen", "fp8").unwrap(),
    };
    use zerogravity_core::resource_arbiter::{AllocationClass, AllocationRequest};
    let ledger = || host.arbiter.snapshot(&host.resource).unwrap();
    let reserved = || ledger().reserved;
    let (alias, payload, state_bytes, output_bytes) = {
        let weights = lease
            .single_safetensors("model.safetensors", 2 << 30, &host)
            .unwrap();
        drop(lease);
        assert!(reserved() >= 1_209_145_800);
        assert!(CpuSource::bind_dynamic_fp8(&weights, &cfg, CONFIG, SNAPSHOT).is_err());
        assert!(CpuSource::bind_dynamic_fp8(&weights, &cfg, FILE, FILE).is_err());
        assert!(CpuSource::bind(&weights, &cfg, CONFIG, FILE).is_err());
        let mut raw: Value = serde_json::from_slice(&cfg).unwrap();
        let q = &mut raw["quantization_config"];
        q["activation_scheme"] = json!("static");
        let invalid = serde_json::to_vec(&raw).unwrap();
        assert!(CpuSource::bind_dynamic_fp8(&weights, &invalid, &hash(&invalid), FILE).is_err());
        raw["quantization_config"]["activation_scheme"] = json!("dynamic");
        raw["quantization_config"]["modules_to_not_convert"] = json!([]);
        let invalid = serde_json::to_vec(&raw).unwrap();
        assert!(CpuSource::bind_dynamic_fp8(&weights, &invalid, &hash(&invalid), FILE).is_err());

        let cpu = CpuSource::bind_dynamic_fp8(&weights, &cfg, CONFIG, FILE).unwrap();
        assert_eq!(cpu.binding().verified_index_sha256(), None);
        assert_eq!(cpu.binding().source_bundle_sha256(), FILE);
        assert_eq!(cpu.binding().text_tensor_count(), 470);
        let math = LayerMath::dynamic_fp8_diagnostic(&cpu).unwrap();
        let bridge = StateBridge::new(&math);
        // Source state can be sized for 8K plus decode; actual fit still
        // requires charging every draft alongside live reservations.
        assert_eq!(bridge.diagnostic_state_bytes(8_316).unwrap(), 224_575_488);
        assert!(bridge.diagnostic_state_bytes(9_216).is_ok());
        let mut owner = bridge.coordinator_for_model(1).unwrap();
        let mut sibling = bridge.coordinator_for_model(1).unwrap();
        let bf16 = LayerMath::bf16_cpu_avx2_diagnostic(&cpu);
        assert!(
            StateBridge::new(&bf16)
                .prepare_diagnostic_token_bf16(&owner, 760)
                .is_err()
        );
        assert!(
            bridge
                .prepare_diagnostic_token_bf16_with_trace(&owner, 760)
                .is_err()
        );
        let draft = |c: &zerogravity_core::state::TaskCoordinator| {
            bridge.prepare_diagnostic_token_bf16(c, 760).unwrap()
        };
        let source = reserved();
        let state = |n| bridge.diagnostic_state_bytes(n).unwrap();
        let output = 4 * math.geometry().vocab_size;
        let held = |n| state(n) + 2 * output;
        let saved = owner.root().clone();
        drop(draft(&owner));
        assert_eq!(reserved(), source);
        assert!(draft(&owner).publish(&mut sibling).is_err());
        assert_eq!(sibling.root(), &saved);
        assert_eq!(owner.root(), &saved);
        let stale = draft(&owner);
        let winner = draft(&owner);
        assert_eq!(reserved(), source + 2 * held(1));
        assert!(!ledger().per_class.contains_key(&AllocationClass::Scratch));
        winner.publish(&mut owner).unwrap();
        assert_eq!(reserved(), source + held(1) + state(1));
        let first = owner.root().clone();
        assert!(stale.publish(&mut owner).is_err());
        assert_eq!(reserved(), source + state(1));
        assert!(
            bridge
                .prepare_diagnostic_token_bf16(&owner, 248320)
                .is_err()
        );
        assert_eq!(owner.root(), &first);
        draft(&sibling).publish(&mut sibling).unwrap();
        assert_eq!(owner.root().domains, sibling.root().domains);

        let live = source + 2 * state(1);
        let binding = owner.binding();
        // Refuse a suffix that exceeds the position bound before committing
        // any tokens, even with room in the host arbiter.
        assert!(matches!(
            bridge.prefill_dynamic_fp8(&mut owner, &[760; 9_216]),
            Err(zerogravity_core::Error::Limit(_))
        ));
        assert_eq!(owner.root(), &first);
        assert_eq!(owner.binding(), binding);
        assert_eq!(reserved(), live);

        // Leave room for the second draft's persistent bytes but not its
        // workspace. No speculative release of live roots or the losing draft.
        let losing = bridge.prepare_diagnostic_token_bf16(&owner, 6511).unwrap();
        assert_eq!(reserved(), live + held(2));
        let pressure = host
            .arbiter
            .admit(
                &host.resource,
                ResourceOwner::new("peer", "pressure").unwrap(),
                &[AllocationRequest {
                    kind: AllocationClass::Other,
                    bytes: ledger().remaining - held(2),
                }],
            )
            .unwrap();
        let occupied = reserved();
        assert!(matches!(
            bridge.prepare_diagnostic_token_bf16(&owner, 6511),
            Err(zerogravity_core::Error::Resource(r)) if r.available == held(2) && r.requested > r.available
        ));
        assert_eq!(reserved(), occupied);
        assert_eq!(owner.binding(), binding);
        assert_eq!(owner.root(), &first);
        drop(pressure);

        // Cancellation after preparation must still fence the sole publisher.
        use std::sync::atomic::{AtomicBool, Ordering};
        let flag = AtomicBool::new(false);
        let request = StateBridge::new(&math).with_cancellation(&flag);
        let pending = request.prepare_diagnostic_token_bf16(&owner, 6511).unwrap();
        assert_eq!(pending.logits(), losing.logits());
        assert_eq!(reserved(), live + 2 * held(2));
        drop(losing);
        flag.store(true, Ordering::Release);
        assert!(pending.publish(&mut owner).is_err());
        assert!(request.prepare_diagnostic_token_bf16(&owner, 6511).is_err());
        assert!(request.prefill_dynamic_fp8(&mut owner, &[6511]).is_err());
        assert_eq!(owner.root(), &first);
        assert_eq!(owner.binding(), binding);
        assert_eq!(reserved(), live);
        drop(first);

        // Continue "The capital of France is" with and without readouts.
        let prompt = [6511, 314, 9338];
        assert!(
            bridge
                .prefill_dynamic_fp8(&mut sibling, &[6511, 248320])
                .is_err()
        );
        assert_eq!(sibling.root().domains, owner.root().domains);
        assert_eq!(sibling.root().frontier, 1);
        bridge.prefill_dynamic_fp8(&mut sibling, &prompt).unwrap();
        for id in prompt {
            bridge
                .prepare_diagnostic_token_bf16(&owner, id)
                .unwrap()
                .publish(&mut owner)
                .unwrap();
        }
        assert_eq!(owner.root().domains, sibling.root().domains);
        let resume = owner.snapshot();
        assert!(sibling.restore(&resume).is_err());
        assert_eq!(reserved(), source + 2 * state(4));
        let last = |c: &zerogravity_core::state::TaskCoordinator| {
            bridge.prepare_diagnostic_token_bf16(c, 369).unwrap()
        };
        let step = last(&owner);
        assert_eq!(step.required_domains(), 42);
        assert_eq!(step.logits().len(), 248320);
        // Ordered PyTorch ties " the" and " Paris"; argmax takes the first.
        let best = zerogravity_core::numerics::greedy_finite(step.logits()).unwrap();
        assert_eq!(best, (279, 14.6875));
        assert_eq!(step.logits()[11751], best.1);
        let expected = step.publish(&mut owner).unwrap();
        let terminal = last(&sibling).publish(&mut sibling).unwrap();
        assert_eq!(terminal.sequence, 2);
        assert_eq!(terminal.payload, expected.payload);
        drop(terminal);
        assert_eq!(owner.root().domains, sibling.root().domains);
        // Only the sealed snapshot keeps the first four-token root live.
        let both = source + state(4) + 2 * state(5) + output;
        assert_eq!(reserved(), both);
        let stale = draft(&owner);
        assert_eq!(reserved(), both + held(6));
        owner.restore(&resume).unwrap();
        drop(resume);
        assert_eq!(reserved(), both + held(6) - state(5));
        assert!(stale.publish(&mut owner).is_err());
        assert_eq!(reserved(), both - state(5));
        assert_eq!(owner.root().frontier, 4);
        let replay = last(&owner).publish(&mut owner).unwrap();
        assert_eq!(replay.payload, expected.payload);
        assert_eq!((replay.epoch, replay.sequence), (2, 6));
        assert_eq!(owner.root().frontier, 5);
        assert_eq!(owner.root().domains, sibling.root().domains);
        assert_eq!(reserved(), source + 2 * (state(5) + output));

        // A cancelled decode must keep its input available for retry.
        let before = reserved();
        {
            use zerogravity_model_qwen35::reference::DynamicFp8Session;
            let mut session = DynamicFp8Session::new(&cpu, 1, 248044)
                .unwrap()
                .with_prompt_window();
            let running = AtomicBool::new(false);
            let input = [760, 6511, 314, 9338, 369];
            for i in 0..input.len() {
                assert_eq!(session.selected(), None);
                assert_eq!(session.binding().frontier(), i as u64);
                session.advance(&cpu, &input, &running).unwrap();
            }
            assert_eq!(session.selected(), Some(279));
            let binding = session.binding();
            let live = reserved();
            assert!(session.advance(&cpu, &input, &flag).is_err());
            assert_eq!(session.binding(), binding);
            assert_eq!(session.selected(), Some(279));
            assert_eq!(reserved(), live);
            session.advance(&cpu, &input, &running).unwrap();
            assert_eq!(session.binding().frontier(), 6);
            assert_eq!(session.selected(), Some(6511));
        }
        assert_eq!(reserved(), before);

        // Cross a KV growth boundary while the earlier prefix is pinned,
        // then rewind and compare every domain with full-copy readouts.
        {
            let mut task = bridge.coordinator_for_model(1).unwrap();
            bridge.prefill_dynamic_fp8(&mut task, &[760; 318]).unwrap();
            let saved = task.snapshot();
            let suffix = [6511, 314, 9338, 369, 279, 6511, 314, 9338];
            let mut window = Default::default();
            let mut rows = Vec::new();
            for i in 0..suffix.len() {
                bridge
                    .advance_dynamic_prompt(&mut task, &suffix[i..], &mut window)
                    .unwrap();
                assert_eq!(task.root().frontier, 319 + i as u64);
                rows.push(task.root().clone());
            }
            task.restore(&saved).unwrap();
            for (id, appended) in suffix.into_iter().zip(rows) {
                bridge
                    .prepare_diagnostic_token_bf16(&task, id)
                    .unwrap()
                    .publish(&mut task)
                    .unwrap();
                assert_eq!(task.root().domains, appended.domains);
            }
            // Cancellation drops the remaining private rows, never their
            // already committed predecessor.
            task.restore(&saved).unwrap();
            bridge
                .advance_dynamic_prompt(&mut task, &suffix, &mut window)
                .unwrap();
            let committed = task.binding();
            let staged = reserved();
            assert!(
                request
                    .advance_dynamic_prompt(&mut task, &suffix[1..], &mut window)
                    .is_err()
            );
            assert_eq!(task.binding(), committed);
            assert!(reserved() < staged);

            // Only enough headroom for one step, not a tile.
            task.restore(&saved).unwrap();
            let pressure = host
                .arbiter
                .admit(
                    &host.resource,
                    ResourceOwner::new("peer", "pressure").unwrap(),
                    &[AllocationRequest {
                        kind: AllocationClass::Other,
                        bytes: ledger().remaining - (56 << 20),
                    }],
                )
                .unwrap();
            bridge
                .advance_dynamic_prompt(&mut task, &suffix, &mut window)
                .unwrap();
            assert_eq!(task.root().frontier, 319);
            drop(pressure);
        }
        assert_eq!(reserved(), before);

        if let Some(path) = std::env::var_os("ZG_QWEN_FP8_STANDARD_IDS") {
            let ids: Vec<u32> = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
            let eos = serde_json::from_slice::<Value>(&cfg).unwrap()["text_config"]["eos_token_id"]
                .as_u64()
                .unwrap() as u32;
            let before = reserved();
            compare_fp8_standard(&bridge, &host, &ids, eos);
            assert_eq!(reserved(), before);
        }
        // A byte slice alone must keep its original backing charged, even
        // after every root, snapshot, source and output object has dropped.
        let bytes = owner
            .root()
            .domains
            .values()
            .next()
            .unwrap()
            .bytes
            .slice(..4);
        (bytes, replay.payload.slice(..4), state(5), output)
    };
    assert_eq!(reserved(), state_bytes + output_bytes);
    drop(payload);
    assert_eq!(reserved(), state_bytes);
    drop(alias);
    assert_eq!(reserved(), 0);
}

#[cfg(feature = "cpu")]
fn compare_fp8_standard(
    bridge: &zerogravity_model_qwen35::reference::state::StateBridge<'_, '_, '_>,
    host: &TransferAdmission,
    ids: &[u32],
    eos: u32,
) {
    use zerogravity_core::resource_arbiter::{AllocationClass, AllocationRequest};
    let (&terminal, prefix) = ids.split_last().unwrap();
    let mut token = terminal;
    assert!((1984..=2112).contains(&ids.len()));
    let (first, rest) = prefix.split_at(1024);
    let mut prefill = bridge.coordinator_for_model(1).unwrap();
    let mut control = bridge.coordinator_for_model(1).unwrap();
    bridge.prefill_dynamic_fp8(&mut prefill, first).unwrap();

    let ledger = || host.arbiter.snapshot(&host.resource).unwrap();
    let root = prefill.root().clone();
    let binding = prefill.binding();
    let state = bridge.diagnostic_state_bytes(root.frontier + 1).unwrap();
    let pressure = host
        .arbiter
        .admit(
            &host.resource,
            ResourceOwner::new("peer", "standard-pressure").unwrap(),
            &[AllocationRequest {
                kind: AllocationClass::Other,
                bytes: ledger().remaining - state,
            }],
        )
        .unwrap();
    let occupied = ledger().reserved;
    assert!(matches!(bridge.prefill_dynamic_fp8(&mut prefill, rest),
        Err(zerogravity_core::Error::Resource(r)) if r.available == state && r.requested > state));
    assert_eq!(prefill.binding(), binding);
    assert_eq!(prefill.root(), &root);
    assert_eq!(ledger().reserved, occupied);
    drop(pressure);
    drop(root);

    bridge.prefill_dynamic_fp8(&mut prefill, rest).unwrap();
    assert!(
        !ledger()
            .per_class
            .contains_key(&AllocationClass::Activations)
    );
    assert_eq!(
        (
            prefill.root().frontier as usize,
            prefill.root().domains.len()
        ),
        (prefix.len(), 42)
    );
    eprintln!("FP8 Standard state-only prefix: {} IDs", prefix.len());
    for &id in prefix {
        bridge
            .prepare_diagnostic_token_bf16(&control, id)
            .unwrap()
            .publish(&mut control)
            .unwrap();
    }
    assert_eq!(prefill.root().domains, control.root().domains);

    for decision in 1..=256 {
        let step = bridge
            .prepare_diagnostic_token_bf16(&prefill, token)
            .unwrap();
        let expected = bridge
            .prepare_diagnostic_token_bf16(&control, token)
            .unwrap();
        let (next, _) = zerogravity_core::numerics::greedy_finite(step.logits()).unwrap();
        let output = step.publish(&mut prefill).unwrap();
        let expected = expected.publish(&mut control).unwrap();
        assert_eq!(output.sequence, decision);
        assert_eq!(output.payload, expected.payload);
        assert_eq!(prefill.root().domains, control.root().domains);
        token = next;
        if token == eos || decision == 256 {
            eprintln!(
                "FP8 Standard: {} prompt IDs, {decision} decisions, frontier {}, final token {token}",
                ids.len(),
                prefill.root().frontier
            );
            break;
        }
    }
}
