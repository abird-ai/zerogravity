//! Small unscaled two-part family, including merged and separate siblings.
use super::*;
use std::sync::{Arc, atomic::AtomicBool};
use zerogravity_artifacts::{
    cache::{
        CacheOptions, CacheStore, CommitOutcome, FileRole, Manifest, ManifestEntry, ManifestSource,
        TransferAdmission,
    },
    source_weights::WindowOpenLimits,
};
use zerogravity_core::resource_arbiter::{PhysicalDeviceKey, ResourceArbiter, ResourceOwner};

const CONFIG:&[u8]=br#"{
 "architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe",
 "text_config":{
 "model_type":"qwen4_moe_text","attention_bias":false,"tie_word_embeddings":false,
 "hidden_act":"silu","output_gate_type":"sigmoid","hidden_size":64,"vocab_size":16,
 "max_position_embeddings":64,"num_hidden_layers":3,"full_attention_interval":3,
 "layer_types":["linear_attention","linear_attention","full_attention"],
 "num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"rms_norm_eps":0.000001,
 "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.5,"mrope_section":[2,1,1],
 "rope_type":"default","mrope_interleaved":true},
 "linear_conv_kernel_dim":4,"linear_key_head_dim":8,"linear_num_key_heads":1,
 "linear_num_value_heads":2,"linear_value_head_dim":8,"hc_count":2,"hc_lowrank":8,
 "indexer_n_heads":2,"indexer_head_dim":8,"indexer_kv_heads":1,"indexer_budget":8,"indexer_compress_ratio":4,
 "num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":16,"shared_expert_intermediate_size":16,
 "eos_token_id":9,"ple_layer_ids":[2],"ple_embed_dim":64,"ple_conv_kernel_size":4,
 "ngram_size":3,"ngram_vocab_size_base":10,"heads_per_ngram":1,"make_ngram_vocab_size_divisible_by":16
 }}"#;

fn string(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

fn parts() -> [Vec<u8>; 2] {
    let mut directory = Vec::new();
    let mut offset = 0u64;
    let mut total = 1i32;
    let mut tensor = |name: &str, dims: &[u64]| {
        string(&mut directory, name);
        directory.extend((dims.len() as u32).to_le_bytes());
        directory.extend(dims.iter().flat_map(|n| n.to_le_bytes()));
        directory.extend(0u32.to_le_bytes());
        directory.extend(offset.to_le_bytes());
        offset += (dims.iter().product::<u64>() * 4).next_multiple_of(32);
        total += 1;
    };
    for (role, dims) in [
        ("token_embd", &[64, 16][..]),
        ("output", &[64, 16]),
        ("output_hc_norm", &[128]),
        ("output_hc_down", &[128, 8]),
        ("output_hc_up", &[8, 128]),
        ("blk.1.ple_key", &[64, 128]),
        ("blk.1.ple_value", &[64, 64]),
        ("blk.1.ple_conv1d", &[4, 128]),
        ("blk.1.ple_norm_key", &[128]),
        ("blk.1.ple_norm_query", &[128]),
        ("blk.1.ple_norm_conv", &[128]),
        ("blk.2.attn_q", &[64, 64]),
        ("blk.2.attn_k", &[64, 16]),
        ("blk.2.attn_v", &[64, 16]),
        ("blk.2.attn_output", &[32, 64]),
        ("blk.2.attn_q_norm", &[16]),
        ("blk.2.attn_k_norm", &[16]),
        ("blk.2.indexer.q_proj", &[64, 16]),
        ("blk.2.indexer.k_proj", &[64, 8]),
        ("blk.2.indexer.q_norm", &[8]),
        ("blk.2.indexer.k_norm", &[8]),
    ] {
        tensor(&format!("{role}.weight"), dims);
    }
    for i in 0..3 {
        for (role, dims) in [
            ("hc_attn_down_inject", &[128, 10][..]),
            ("hc_attn_up", &[8, 128]),
            ("hc_attn_norm", &[128]),
            ("hc_ffn_down", &[128, 8]),
            ("hc_ffn_inject", &[128, 2]),
            ("hc_ffn_up", &[8, 128]),
            ("hc_ffn_norm", &[64, 2]),
            ("ffn_gate_inp", &[64, 4]),
            ("ffn_gate_up_exps", &[64, 32, 4]),
            ("ffn_down_exps", &[16, 64, 4]),
            ("ffn_gate_inp_shexp", &[64, 1]),
            ("ffn_gate_shexp", &[64, 16]),
            ("ffn_up_shexp", &[64, 16]),
            ("ffn_down_shexp", &[16, 64]),
        ] {
            tensor(&format!("blk.{i}.{role}.weight"), dims);
        }
        if i < 2 {
            for (role, dims) in [
                ("attn_qkv_gate.weight", &[64, 48][..]),
                ("ssm_conv1d.weight", &[4, 32]),
                ("ssm_dt.bias", &[2]),
                ("ssm_a", &[2]),
                ("ssm_beta_alpha.weight", &[64, 4]),
                ("ssm_norm.weight", &[8]),
                ("ssm_out.weight", &[16, 64]),
            ] {
                tensor(&format!("blk.{i}.{role}"), dims);
            }
        }
    }
    let mut kv = Vec::new();
    let mut count = 0u64;
    let mut field = |name: &str, ty: u32, bytes: &[u8]| {
        string(&mut kv, &format!("qwen4exp.{name}"));
        kv.extend(ty.to_le_bytes());
        kv.extend(bytes);
        count += 1;
    };
    for (key, n) in [
        ("block_count", 3u32),
        ("embedding_length", 64),
        ("context_length", 64),
        ("full_attention_interval", 3),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 16),
        ("attention.value_length", 16),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 8),
        ("ssm.inner_size", 16),
        ("ssm.group_count", 1),
        ("ssm.time_step_rank", 2),
        ("hyper_connection.count", 2),
        ("hyper_connection.low_rank", 8),
        ("attention.indexer.head_count", 2),
        ("attention.indexer.key_length", 8),
        ("attention.indexer.top_k", 8),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 16),
        ("expert_shared_feed_forward_length", 16),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 1),
        ("ple.conv_kernel", 4),
        ("ple.eos_token_id", 9),
        ("embedding_length_per_layer_input", 32),
        ("rope.dimension_count", 8),
    ] {
        field(key, 4, &n.to_le_bytes());
    }
    field("rope.freq_base", 6, &1e7f32.to_le_bytes());
    field(
        "attention.layer_norm_rms_epsilon",
        6,
        &1e-6f32.to_le_bytes(),
    );
    for (key, ty, values) in [
        ("ple.layers", 5u32, &[1u64][..]),
        ("attention.compress_ratios", 5, &[0, 0, 4]),
        ("attention.recurrent_layers", 7, &[1, 1, 0]),
        ("rope.dimension_sections", 5, &[2, 1, 1, 0]),
        (
            "ple.layer_multipliers",
            10,
            &[23703573157769, 20109073645365, 8052911324071],
        ),
        ("ple.head_offsets", 10, &[0, 11]),
        ("ple.head_vocab_sizes", 10, &[11, 13]),
    ] {
        let mut v = ty.to_le_bytes().to_vec();
        v.extend((values.len() as u64).to_le_bytes());
        for n in values {
            v.extend(
                &n.to_le_bytes()[..match ty {
                    7 => 1,
                    5 => 4,
                    _ => 8,
                }],
            );
        }
        field(key, 9, &v);
    }
    let header = |i: u16| {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((if i == 0 { total as u64 - 1 } else { 1 }).to_le_bytes());
        b.extend((if i == 0 { 4 + count } else { 3 }).to_le_bytes());
        for (key, value) in [("split.no", i), ("split.count", 2)] {
            string(&mut b, key);
            b.extend(2u32.to_le_bytes());
            b.extend(value.to_le_bytes());
        }
        string(&mut b, "split.tensors.count");
        b.extend(5u32.to_le_bytes());
        b.extend(total.to_le_bytes());
        b
    };
    let mut a = header(0);
    let mut b = header(1);
    string(&mut a, "general.architecture");
    a.extend(8u32.to_le_bytes());
    string(&mut a, "qwen4exp");
    a.extend(kv);
    a.extend(directory);
    a.resize(a.len().next_multiple_of(32) + offset as usize, 0);
    string(&mut b, "per_layer_token_embd.weight");
    b.extend(2u32.to_le_bytes());
    b.extend(32u64.to_le_bytes());
    b.extend(32u64.to_le_bytes());
    b.extend(2u32.to_le_bytes()); // Q4_0
    b.extend(0u64.to_le_bytes());
    b.resize(b.len().next_multiple_of(32), 0);
    for row in 0..32u8 {
        b.extend(0x3c00u16.to_le_bytes());
        b.extend([row; 16]);
    }
    [a, b]
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn open(
    store: &CacheStore,
    host: &TransferAdmission,
    parts: &[Vec<u8>; 2],
) -> VerifiedTensorSource {
    let files = [
        ("text-00001-of-00002.gguf", parts[0].as_slice()),
        ("text-00002-of-00002.gguf", parts[1].as_slice()),
    ];
    let manifest = Manifest::new(
        ManifestSource::new("local", "qwen4-test", "synthetic").unwrap(),
        files
            .iter()
            .map(|(path, b)| {
                ManifestEntry::new(*path, hash(b), b.len() as u64, FileRole::Weights).unwrap()
            })
            .collect(),
        &Default::default(),
    )
    .unwrap();
    let id = manifest.digest().unwrap();
    let mut tx = store
        .begin(manifest, host, Arc::new(AtomicBool::new(false)))
        .unwrap();
    for (path, mut bytes) in files {
        tx.import_object(path, &mut bytes).unwrap();
    }
    assert!(matches!(
        tx.commit(None).unwrap(),
        CommitOutcome::Durable(_)
    ));
    store
        .open_snapshot_descriptors(&id)
        .unwrap()
        .prepare_split_gguf_windows(
            WindowOpenLimits {
                max_metadata_bytes: 16 << 20,
                scan_chunk_bytes: 256, // multiple groups and crossing Q4_0 rows
                ..Default::default()
            },
            host,
        )
        .unwrap()
        .open()
        .unwrap()
}

#[test]
fn authenticated_lookup_is_ordered_and_transactional() {
    let path = std::env::temp_dir().join(format!("zg-qwen4-{}", std::process::id()));
    std::fs::create_dir(&path).unwrap();
    let store = CacheStore::open(CacheOptions::new(Some(path.join("cache")), 8 << 20)).unwrap();
    let resource = PhysicalDeviceKey::new("host", "lookup").unwrap();
    let arbiter = ResourceArbiter::new();
    arbiter.register(resource.clone(), 128 << 20).unwrap();
    let host = TransferAdmission {
        resource,
        arbiter,
        owner: ResourceOwner::new("test", "lookup").unwrap(),
    };
    let reserved = || host.arbiter.snapshot(&host.resource).unwrap().reserved;
    let mut shards = parts();
    let source = open(&store, &host, &shards);
    let digest = hash(CONFIG);
    assert!(TextSource::bind(source.clone(), CONFIG, &hash(b"other")).is_err());
    let wrong = std::str::from_utf8(CONFIG)
        .unwrap()
        .replace("\"ple_layer_ids\":[2]", "\"ple_layer_ids\":[1]");
    assert!(TextSource::bind(source.clone(), wrong.as_bytes(), &hash(wrong.as_bytes())).is_err());
    let model = TextSource::bind(source, CONFIG, &digest).unwrap();
    assert_eq!(model.lookup_layer(), 1);
    let initial = model.initial_history();
    let tokens = [1, 3, 10, 9, 0, 15, 9, 9, 1, 3];
    let cancel = AtomicBool::new(false);
    let full = model.lookup(initial, &tokens, &cancel).unwrap();
    let other = TextSource::bind(open(&store, &host, &shards), CONFIG, &digest).unwrap();
    assert!(other.lookup(full.next_history(), &[3], &cancel).is_err());
    drop(other);
    let rows = [
        5, 20, 5, 17, 7, 17, 1, 16, 9, 18, 7, 18, 2, 23, 6, 21, 5, 20, 5, 17,
    ];
    for (values, row) in full.values().chunks_exact(32).zip(rows) {
        assert_eq!(values[..16], [f32::from(row as u8 & 15) - 8.0; 16]);
        assert_eq!(values[16..], [f32::from(row as u8 >> 4) - 8.0; 16]);
    }
    assert_eq!(full.next_history().position(), 10);
    assert_eq!(full.values().len(), 640);
    for split in 1..tokens.len() {
        let a = model.lookup(initial, &tokens[..split], &cancel).unwrap();
        let history = a.next_history();
        assert!(model.lookup(history, &[0, 16], &cancel).is_err());
        assert!(model.lookup(history, &[1], &AtomicBool::new(true)).is_err());
        drop(model.lookup(history, &[11], &cancel).unwrap()); // discarded branch
        let b = model.lookup(history, &tokens[split..], &cancel).unwrap();
        assert_eq!([a.values(), b.values()].concat(), full.values());
        assert_eq!(b.next_history(), full.next_history());
    }
    drop(model);
    assert!(reserved() > 0);
    drop(full);
    assert_eq!(reserved(), 0);
    for key in [
        "qwen4exp.ple.layer_multipliers",
        "blk.2.indexer.q_proj.weight",
    ] {
        let b = &mut shards[0];
        let pos = b
            .windows(key.len())
            .position(|w| w == key.as_bytes())
            .unwrap()
            + key.len();
        let (at, replacement) = if key.starts_with("qwen4exp") {
            (pos + 4, 11) // U64 -> I64, same bytes
        } else {
            (pos + 4 + 8, 8) // halve projection rows within the same extent
        };
        let prior = std::mem::replace(&mut b[at], replacement);
        let source = open(&store, &host, &shards);
        assert!(TextSource::bind(source, CONFIG, &digest).is_err());
        shards[0][at] = prior;
    }
    assert_eq!(reserved(), 0);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
}
