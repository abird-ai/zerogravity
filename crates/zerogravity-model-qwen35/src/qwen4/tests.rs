//! Small two-part family, including merged and separate siblings.
#[cfg(feature = "text")]
mod generation;
#[cfg(feature = "cpu")]
mod scales;
#[cfg(feature = "cpu")]
mod state;
#[cfg(feature = "cpu")]
mod streams;
#[cfg(feature = "cpu")]
mod traversal;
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
 "linear_conv_kernel_dim":4,"linear_key_head_dim":8,"linear_num_key_heads":2,
 "linear_num_value_heads":4,"linear_value_head_dim":8,"hc_count":2,"hc_lowrank":8,
 "indexer_n_heads":2,"indexer_head_dim":8,"indexer_kv_heads":1,"indexer_budget":8,"indexer_compress_ratio":4,
 "num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":16,"shared_expert_intermediate_size":16,
 "eos_token_id":9,"ple_layer_ids":[2],"ple_embed_dim":64,"ple_conv_kernel_size":4,
 "ngram_size":3,"ngram_vocab_size_base":10,"heads_per_ngram":1,"make_ngram_vocab_size_divisible_by":16
 }}"#;

fn string(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

const SCALE: &str = "per_layer_token_embd.scale";

fn parts(table_type: u32, scale: Option<(&str, f32)>) -> [Vec<u8>; 2] {
    family(table_type, scale, CONFIG)
}

fn family(table_type: u32, scale: Option<(&str, f32)>, config: &[u8]) -> [Vec<u8>; 2] {
    split(table_type, scale, config, &[])
}

fn split(
    table_type: u32,
    scale: Option<(&str, f32)>,
    config: &[u8],
    companions: &[(&str, &[u64], &[f32])],
) -> [Vec<u8>; 2] {
    let mut original: serde_json::Value = serde_json::from_slice(config).unwrap();
    let c: TextConfig = serde_json::from_value(original["text_config"].take()).unwrap();
    let vocab = c.vocab_size;
    let q = c.head_dim * c.num_attention_heads;
    let kv_width = c.head_dim * c.num_key_value_heads;
    let index = c.indexer_head_dim;
    let moe = c.moe_intermediate_size;
    let mut directory = Vec::new();
    let mut payload = Vec::new();
    let mut total = 1i32;
    let mut tensor = |name: &str, dims: &[u64]| {
        string(&mut directory, name);
        directory.extend((dims.len() as u32).to_le_bytes());
        directory.extend(dims.iter().flat_map(|n| n.to_le_bytes()));
        let q8 = matches!(
            name,
            "blk.2.indexer.k_proj.weight" | "blk.2.ffn_gate_up_exps.weight"
        );
        directory.extend((if q8 { 8u32 } else { 0 }).to_le_bytes());
        let offset = payload.len();
        directory.extend((offset as u64).to_le_bytes());
        let elements = dims.iter().product::<u64>() as usize;
        let bytes = if q8 { elements / 32 * 34 } else { elements * 4 };
        payload.resize(offset + bytes.next_multiple_of(32), 0);
        // Query reads hidden[0], raw key reads hidden[1]. GGUF gamma is
        // already shifted, unlike the original zero-centred weights.
        let mut one = |i: usize| {
            payload[offset + i * 4..offset + i * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes())
        };
        match name {
            "blk.2.indexer.q_proj.weight" => one(0),
            "blk.2.indexer.k_proj.weight" => {
                // First Q8_0 block: unit scale and second code = 1.
                payload[offset..offset + 4].copy_from_slice(&[0, 0x3c, 0, 1]);
            }
            "blk.2.indexer.q_norm.weight" | "blk.2.indexer.k_norm.weight" => {
                (0..index as usize).for_each(one)
            }
            _ => {}
        }
        #[cfg(feature = "cpu")]
        {
            let data = &mut payload[offset..offset + bytes];
            streams::fill(name, data);
            traversal::fill(name, data, c.head_dim as usize);
            #[cfg(feature = "text")]
            if vocab > 16 {
                generation::fill(name, data);
            }
        }
        total += 1;
    };
    for (role, dims) in [
        ("token_embd", &[64, vocab][..]),
        ("output", &[64, vocab]),
        ("output_hc_norm", &[128]),
        ("output_hc_down", &[128, 8]),
        ("output_hc_up", &[8, 128]),
        ("blk.1.ple_key", &[64, 128]),
        ("blk.1.ple_value", &[64, 64]),
        ("blk.1.ple_conv1d", &[4, 128]),
        ("blk.1.ple_norm_key", &[128]),
        ("blk.1.ple_norm_query", &[128]),
        ("blk.1.ple_norm_conv", &[128]),
        ("blk.2.attn_q", &[64, q * 2]),
        ("blk.2.attn_k", &[64, kv_width]),
        ("blk.2.attn_v", &[64, kv_width]),
        ("blk.2.attn_output", &[q, 64]),
        ("blk.2.attn_q_norm", &[c.head_dim]),
        ("blk.2.attn_k_norm", &[c.head_dim]),
        ("blk.2.indexer.q_proj", &[64, index * c.indexer_n_heads]),
        ("blk.2.indexer.k_proj", &[64, index]),
        ("blk.2.indexer.q_norm", &[index]),
        ("blk.2.indexer.k_norm", &[index]),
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
            ("ffn_down_exps", &[moe, 64, 4]),
            ("ffn_gate_shexp", &[64, 16]),
            ("ffn_up_shexp", &[64, 16]),
            ("ffn_down_shexp", &[16, 64]),
        ] {
            tensor(&format!("blk.{i}.{role}.weight"), dims);
        }
        if i == 1 {
            tensor("blk.1.ffn_gate_exps.weight", &[64, moe, 4]);
            tensor("blk.1.ffn_up_exps.weight", &[64, moe, 4]);
            tensor("blk.1.ffn_gate_inp_shexp.weight", &[64]);
        } else {
            tensor(
                &format!("blk.{i}.ffn_gate_up_exps.weight"),
                &[64, 2 * moe, 4],
            );
            tensor(&format!("blk.{i}.ffn_gate_inp_shexp.weight"), &[64, 1]);
        }
        if i < 2 {
            if i == 0 {
                tensor("blk.0.attn_qkv_gate.weight", &[64, 96]);
                tensor("blk.0.ssm_beta_alpha.weight", &[64, 8]);
            } else {
                tensor("blk.1.attn_qkv.weight", &[64, 64]);
                tensor("blk.1.attn_gate.weight", &[64, 32]);
                tensor("blk.1.ssm_beta.weight", &[64, 4]);
                tensor("blk.1.ssm_alpha.weight", &[64, 4]);
            }
            for (role, dims) in [
                ("ssm_conv1d.weight", &[4, 64][..]),
                ("ssm_dt.bias", &[4]),
                ("ssm_a", &[4]),
                ("ssm_norm.weight", &[8]),
                ("ssm_out.weight", &[32, 64]),
            ] {
                tensor(&format!("blk.{i}.{role}"), dims);
            }
        }
    }
    if let Some((name, value)) = scale {
        // Keep the scalar on the primary, the whole table on the other shard.
        tensor(name, &[1]);
        let offset = payload.len() - 32;
        payload[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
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
        ("context_length", c.max_position_embeddings as u32),
        ("full_attention_interval", 3),
        ("attention.head_count", c.num_attention_heads as u32),
        ("attention.head_count_kv", c.num_key_value_heads as u32),
        ("attention.key_length", c.head_dim as u32),
        ("attention.value_length", c.head_dim as u32),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 8),
        ("ssm.inner_size", 32),
        ("ssm.group_count", 2),
        ("ssm.time_step_rank", 4),
        ("hyper_connection.count", 2),
        ("hyper_connection.low_rank", 8),
        ("attention.indexer.head_count", c.indexer_n_heads as u32),
        ("attention.indexer.key_length", index as u32),
        ("attention.indexer.top_k", 8),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", moe as u32),
        ("expert_shared_feed_forward_length", 16),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 1),
        ("ple.conv_kernel", 4),
        ("ple.eos_token_id", c.eos_token_id),
        ("embedding_length_per_layer_input", 32),
        ("rope.dimension_count", 8),
    ] {
        field(key, 4, &n.to_le_bytes());
    }
    field("rope.freq_base", 6, &1e7f32.to_le_bytes());
    field("expert_weights_norm", 7, &[1]);
    field("expert_weights_scale", 6, &1.0f32.to_le_bytes());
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
    let secondary = 1 + companions.len() as u64;
    total += companions.len() as i32;
    let header = |i: u16| {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(
            (if i == 0 {
                total as u64 - secondary
            } else {
                secondary
            })
            .to_le_bytes(),
        );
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
    a.resize(a.len().next_multiple_of(32), 0);
    a.extend(payload);
    string(&mut b, "per_layer_token_embd.weight");
    b.extend(2u32.to_le_bytes());
    b.extend(32u64.to_le_bytes());
    b.extend(32u64.to_le_bytes());
    b.extend(table_type.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    let mut table = Vec::new();
    for row in 0..32u8 {
        match table_type {
            2 => {
                let d = if scale.is_some() { 0x3a00u16 } else { 0x3c00 }; // 0.75 or 1
                table.extend(d.to_le_bytes());
                table.extend([row; 16]);
            }
            43 => {
                // Twice the unscaled Q4_0 values in E4M3FN, -16 through +14.
                let codes = [
                    0xd8, 0xd6, 0xd4, 0xd2, 0xd0, 0xcc, 0xc8, 0xc0, 0, 0x40, 0x48, 0x4c, 0x50,
                    0x52, 0x54, 0x56,
                ];
                table.extend([codes[(row & 15) as usize]; 16]);
                table.extend([codes[(row >> 4) as usize]; 16]);
            }
            0 => table.extend([0u8; 32 * 4]),
            _ => unreachable!(),
        }
    }
    // Projection weights live on the primary, companions on the other shard.
    for &(name, shape, factors) in companions {
        table.resize(table.len().next_multiple_of(32), 0);
        string(&mut b, name);
        assert_eq!(shape.iter().product::<u64>(), factors.len() as u64);
        b.extend((shape.len() as u32).to_le_bytes());
        b.extend(shape.iter().flat_map(|n| n.to_le_bytes()));
        b.extend(0u32.to_le_bytes());
        b.extend((table.len() as u64).to_le_bytes());
        table.extend(factors.iter().flat_map(|v| v.to_le_bytes()));
    }
    b.resize(b.len().next_multiple_of(32), 0);
    b.extend(table);
    [a, b]
}

#[cfg(feature = "cpu")]
fn check_indexer(model: &TextSource) {
    use std::sync::atomic::Ordering;
    let cancel = AtomicBool::new(false);
    assert!(model.indexer(1, 14, &cancel).is_err());
    assert!(model.indexer(2, 65, &cancel).is_err());
    let mut index = model.indexer(2, 14, &cancel).unwrap();
    assert!(index.source().same_issuer(model.source()));
    assert_eq!(index.layer(), 2);
    let mut hidden = [0.; 64];
    hidden[..2].fill(1.);
    let mut chunk = index.begin(&cancel);
    for n in 1..=7 {
        assert!(chunk.push(&hidden).unwrap().positions().eq(0..n));
    }
    chunk.commit().unwrap();
    let mut bad = hidden;
    bad[1] = -10.;
    let mut branch = index.begin(&cancel);
    for _ in 7..12 {
        branch.push(&bad).unwrap();
    }
    cancel.store(true, Ordering::Release);
    assert!(branch.commit().is_err());
    cancel.store(false, Ordering::Release);
    assert_eq!(index.position(), 7);
    let mut retry = index.begin(&cancel);
    retry.push(&bad).unwrap();
    assert!(retry.push(&[f32::NAN; 64]).is_err());
    assert!(retry.commit().is_err());
    assert_eq!(index.position(), 7);
    let mut retry = index.begin(&cancel);
    // Three pending +1 keys outweigh this -1. Losing the partial sum
    // across the split makes group 1 negative and ties the cutoff.
    let mut last = hidden;
    last[1] = -1.;
    assert!(retry.push(&last).unwrap().positions().eq(0..8));
    for n in 9..=11 {
        assert!(retry.push(&hidden).unwrap().positions().eq(0..n));
    }
    let mask = retry.push(&hidden).unwrap();
    assert!(mask.positions().eq(0..8));
    assert!(!mask.cutoff_tied());
    retry.commit().unwrap();
    {
        let mut discarded = index.begin(&cancel);
        discarded.push(&bad).unwrap();
    }
    assert_eq!(index.position(), 12);
    let mut suffix = index.begin(&cancel);
    let mask = suffix.push(&hidden).unwrap();
    assert!(mask.positions().eq((0..8).chain(12..13)));
    assert!(mask.cutoff_tied());
    // Group 2 is visible again. Not selected does not mean evicted.
    assert!(
        suffix
            .push(&hidden)
            .unwrap()
            .positions()
            .eq((0..4).chain(8..14))
    );
    suffix.commit().unwrap();
    assert!(index.begin(&cancel).push(&hidden).is_err());
    assert_eq!(index.position(), 14);
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn snapshot(
    store: &CacheStore,
    host: &TransferAdmission,
    files: &[(&str, FileRole, &[u8])],
) -> String {
    let manifest = Manifest::new(
        ManifestSource::new("local", "qwen4-test", "synthetic").unwrap(),
        files
            .iter()
            .map(|&(path, role, b)| {
                ManifestEntry::new(path, hash(b), b.len() as u64, role).unwrap()
            })
            .collect(),
        &Default::default(),
    )
    .unwrap();
    let id = manifest.digest().unwrap();
    let mut tx = store
        .begin(manifest, host, Arc::new(AtomicBool::new(false)))
        .unwrap();
    for &(path, _, mut bytes) in files {
        tx.import_object(path, &mut bytes).unwrap();
    }
    assert!(matches!(
        tx.commit(None).unwrap(),
        CommitOutcome::Durable(_)
    ));
    id
}

fn weight_snapshot(store: &CacheStore, host: &TransferAdmission, parts: &[Vec<u8>; 2]) -> String {
    snapshot(
        store,
        host,
        &[
            ("text-00001-of-00002.gguf", FileRole::Weights, &parts[0]),
            ("text-00002-of-00002.gguf", FileRole::Weights, &parts[1]),
        ],
    )
}

fn limits() -> WindowOpenLimits {
    WindowOpenLimits {
        max_metadata_bytes: 16 << 20,
        scan_chunk_bytes: 256, // multiple groups and crossing Q4_0 rows
        ..Default::default()
    }
}

fn plan(store: &CacheStore, host: &TransferAdmission, parts: &[Vec<u8>; 2]) -> VerifiedWindowPlan {
    store
        .open_snapshot_descriptors(&weight_snapshot(store, host, parts))
        .unwrap()
        .prepare_split_gguf_windows(limits(), host)
        .unwrap()
}

fn fixture(label: &str, limit: u64) -> (std::path::PathBuf, CacheStore, TransferAdmission) {
    let path = std::env::temp_dir().join(format!("zg-qwen4-{label}-{}", std::process::id()));
    std::fs::create_dir(&path).unwrap();
    let store = CacheStore::open(CacheOptions::new(Some(path.join("cache")), 8 << 20)).unwrap();
    let resource = PhysicalDeviceKey::new("host", "lookup").unwrap();
    let arbiter = ResourceArbiter::new();
    arbiter.register(resource.clone(), limit).unwrap();
    let host = TransferAdmission {
        resource,
        arbiter,
        owner: ResourceOwner::new("test", "lookup").unwrap(),
    };
    (path, store, host)
}

#[test]
fn authenticated_text_components_are_ordered_and_transactional() {
    let (path, store, host) = fixture("traversal", 128 << 20);
    let reserved = || host.arbiter.snapshot(&host.resource).unwrap().reserved;
    let mut shards = parts(2, None);
    let open = |shards: &[Vec<u8>; 2]| plan(&store, &host, shards).open().unwrap();
    let source = open(&shards);
    let digest = hash(CONFIG);
    assert!(TextSource::bind(source.clone(), CONFIG, &hash(b"other")).is_err());
    let config = std::str::from_utf8(CONFIG).unwrap();
    for wrong in [
        config.replace("\"ple_layer_ids\":[2]", "\"ple_layer_ids\":[1]"),
        config.replace(
            "\"num_experts\":4",
            "\"num_experts\":4,\"norm_topk_prob\":false",
        ),
        config.replace(
            "\"output_gate_type\":\"sigmoid\"",
            "\"output_gate_type\":\"silu\"",
        ),
    ] {
        let bytes = wrong.as_bytes();
        assert!(TextSource::bind(source.clone(), bytes, &hash(bytes)).is_err());
    }
    let model = TextSource::bind(source, CONFIG, &digest).unwrap();
    assert_eq!(model.lookup_layer(), 1);
    #[cfg(feature = "cpu")]
    let reference = {
        check_indexer(&model);
        let baseline = reserved();
        streams::check(&model);
        assert_eq!(reserved(), baseline);
        let logits = traversal::check(&model);
        {
            // Cross two tiles in one gather, then replay one row per gather.
            let twice = traversal::IDS.repeat(2);
            let stop = AtomicBool::new(false);
            let mut longer = model.session(twice.len(), &stop).unwrap();
            let visits = || {
                let stats = model.source().window_cache_stats().unwrap();
                stats.hits + stats.misses
            };
            let before = visits();
            let full = longer.prepare(&twice, &stop).unwrap();
            let last = full.logits().unwrap().to_vec();
            drop(full);
            let mid = visits();
            longer.limit_gather_span(1);
            let serial = longer.prepare(&twice, &stop).unwrap();
            if cfg!(unix) {
                assert!(mid - before < visits() - mid);
            }
            assert!(
                serial
                    .logits()
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(last.iter().map(|x| x.to_bits()))
            );
            drop(serial);
            drop(longer);
            assert_eq!(reserved(), baseline);
            #[cfg(unix)]
            {
                // A budget one byte short of this stack must not alias its
                // last expert to a resident sibling or charge a partial plane.
                let source = model.source();
                let name = "blk.0.ffn_down_exps.weight";
                let stack = source.gguf_experts(name).unwrap();
                let place = |limit| {
                    let dir = zerogravity_artifacts::source_weights::ProjectionPlacement::default();
                    let bytes = dir
                        .retain(source, limit, &stop, |t| t.name == name)
                        .unwrap();
                    assert_eq!(reserved(), baseline + bytes as u64);
                    (dir, bytes)
                };
                let (full, cost) = place(1 << 20);
                assert!(
                    full.resolve(source, &stack.select(3).unwrap())
                        .unwrap()
                        .is_retained()
                );
                drop(full);
                let (partial, bytes) = place(cost - 1);
                assert!(bytes < cost);
                for id in [0, 2, 3] {
                    let plane = stack.select(id).unwrap();
                    let resolved = partial.resolve(source, &plane).unwrap();
                    assert_eq!(resolved.is_retained(), id < 3);
                    assert!(
                        resolved
                            .unscaled_matrix()
                            .unwrap()
                            .same_binding(plane.unscaled_matrix().unwrap())
                    );
                }
                drop(partial);
                assert_eq!(reserved(), baseline);
                let retain = || {
                    model
                        .retain_cpu_worker_projections(twice.len(), 2, &stop)
                        .unwrap()
                };
                let pressure = || {
                    let remaining = host.arbiter.snapshot(&host.resource).unwrap().remaining;
                    model
                        .source()
                        .reserve_backend_workspace((remaining - 1) as usize)
                        .unwrap()
                };
                let hold = pressure();
                assert_eq!(retain(), 0);
                drop(hold);
                let bytes = retain();
                assert!(bytes > 0);
                let hold = pressure();
                assert_eq!(retain(), bytes);
                drop(hold);
                model.retain_readout(&stop).unwrap();
                assert_eq!(reserved(), baseline + bytes as u64);
                let mut retained = model.session(twice.len(), &stop).unwrap();
                let start = visits();
                let replay = retained.prepare(&twice, &stop).unwrap();
                assert!(visits() - start < mid - before);
                assert!(
                    replay
                        .logits()
                        .unwrap()
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(last.into_iter().map(f32::to_bits))
                );
            }
        }
        logits
    };
    let initial = model.initial_history();
    let tokens = [1, 3, 10, 9, 0, 15, 9, 9, 1, 3];
    let cancel = AtomicBool::new(false);
    let full = model.lookup(initial, &tokens, &cancel).unwrap();
    let other = TextSource::open(plan(&store, &host, &shards), CONFIG, &digest, &cancel).unwrap();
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

    // Haswell GGML get_rows then scale. Folding 0.7 into the Q4_0 block
    // scale changes the F32 result for codes one and fifteen.
    for (tag, factor) in [(2, 0.7), (43, 0.5)] {
        let pair = parts(tag, Some((SCALE, factor)));
        assert!(plan(&store, &host, &pair).open().is_err());
        let model = TextSource::open(plan(&store, &host, &pair), CONFIG, &digest, &cancel).unwrap();
        let source = model.source();
        let axes = zerogravity_core::accelerator::program::MatrixAxes::InputOutput;
        assert!(source.matrix(lookup::WEIGHT, axes).is_err());
        assert!(source.parameter(SCALE).is_err());
        assert!(source.dense_parameter(SCALE, &[1]).is_err());
        assert!(model.lookup(initial, &tokens, &cancel).is_err());
        let lookup = source.gguf_lookup(lookup::WEIGHT).unwrap();
        assert!(
            open(&shards)
                .gather_lookup(&lookup, 1, [5].into_iter(), &cancel)
                .is_err()
        );
        drop(lookup);
        let baseline = reserved();
        let gathered = model
            .lookup(model.initial_history(), &tokens, &cancel)
            .unwrap();
        assert_eq!(gathered.next_history().position(), 10);
        assert_eq!(gathered.values().len(), full.values().len());
        for (&value, &x) in gathered.values().iter().zip(full.values()) {
            let target = if tag == 43 { x } else { (x * 0.75) * factor };
            assert_eq!(value.to_bits(), target.to_bits());
        }
        #[cfg(feature = "cpu")]
        if tag == 43 {
            assert_eq!(traversal::check(&model), reference);
        }
        let binding_bytes = model._metadata.bytes() as u64;
        drop(model);
        assert_eq!(
            reserved(),
            baseline - binding_bytes + size_of_val(gathered.values()) as u64
        );
        assert_eq!(gathered.values().len(), 640);
    }
    assert!(reserved() > 0);
    drop(full);
    assert_eq!(reserved(), 0);
    check_scale_refusals(&store, &host);
    assert_eq!(reserved(), 0);
    for key in [
        "qwen4exp.expert_weights_norm",
        "qwen4exp.expert_weights_scale",
        "qwen4exp.ple.layer_multipliers",
        "blk.2.indexer.q_proj.weight",
    ] {
        let b = &mut shards[0];
        let pos = b
            .windows(key.len())
            .position(|w| w == key.as_bytes())
            .unwrap()
            + key.len();
        let (at, replacement) = match key {
            "qwen4exp.expert_weights_norm" => (pos + 4, 0),
            "qwen4exp.expert_weights_scale" => (pos + 4, 1), // one ULP above unit
            "qwen4exp.ple.layer_multipliers" => (pos + 4, 11), // U64 -> I64, same bytes
            _ => (pos + 4 + 8, 8), // halve projection rows within the same extent
        };
        let prior = std::mem::replace(&mut b[at], replacement);
        let source = open(&shards);
        assert!(TextSource::bind(source, CONFIG, &digest).is_err());
        shards[0][at] = prior;
    }
    assert_eq!(reserved(), 0);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
}

fn check_scale_refusals(store: &CacheStore, host: &TransferAdmission) {
    let digest = hash(CONFIG);
    let stop = AtomicBool::new(false);
    let bind =
        |pair: &[Vec<u8>; 2]| TextSource::open(plan(store, host, pair), CONFIG, &digest, &stop);
    assert!(bind(&parts(43, None)).is_err());
    let dense = split(2, None, CONFIG, &[("output.scale", &[1], &[0.5])]);
    assert!(
        plan(store, host, &dense)
            .open_with_gguf_lookup(lookup::WEIGHT, &stop)
            .is_err()
    );
    assert!(bind(&dense).is_ok());
    for name in [
        "orphan.scale",
        "per_layer_token_embd.input_scale",
        "output.input_scale",
        "token_embd.scale",
        "blk.1.ple_conv1d.scale",
        "blk.0.hc_ffn_norm.scale",
        "blk.1.ffn_gate_inp_shexp.scale",
        "blk.0.ffn_down_exps.input_scale",
    ] {
        assert!(bind(&split(2, None, CONFIG, &[(name, &[1], &[0.5])])).is_err());
    }
    let key = "blk.0.ffn_down_exps.scale";
    let routed = split(2, None, CONFIG, &[(key, &[1], &[0.5])]);
    assert!(plan(store, host, &routed).open().is_err());
    assert!(
        plan(store, host, &routed)
            .open_with_gguf_lookup(lookup::WEIGHT, &stop)
            .is_err()
    );
    assert!(
        plan(store, host, &routed)
            .open_with_gguf_projections(Some(lookup::WEIGHT), &stop)
            .is_err()
    );
    assert!(bind(&routed).is_ok());
    // Not output-only, flattened, transposed, or an extra nontrivial axis.
    for shape in [&[64][..], &[256], &[4, 64], &[64, 2, 2]] {
        let factors = vec![1.; shape.iter().product::<u64>() as usize];
        assert!(bind(&split(2, None, CONFIG, &[(key, shape, &factors)])).is_err());
    }
    assert!(
        bind(&split(
            2,
            None,
            CONFIG,
            &[(key, &[4], &[1., 1., 1., f32::NAN])]
        ))
        .is_err()
    );
    assert!(bind(&parts(43, Some((SCALE, f32::NAN)))).is_err());
    let mut pair = parts(0, Some((SCALE, 1.0)));
    let model = bind(&pair).unwrap();
    // Raw scalar matrices otherwise qualify as complete dense parameters.
    assert!(
        model
            .source()
            .dense_parameter(lookup::WEIGHT, &[32, 32])
            .is_err()
    );
    drop(model);
    let offset = pair[0]
        .windows(SCALE.len())
        .position(|w| w == SCALE.as_bytes())
        .unwrap()
        + SCALE.len();
    for (at, byte) in [(offset + 4, 2), (offset + 12, 1)] {
        // F32[2], F16[1]
        let old = std::mem::replace(&mut pair[0][at], byte);
        assert!(bind(&pair).is_err());
        pair[0][at] = old;
    }

    // Only requested rows are decoded. A failure cannot publish history.
    for factor in [0.5, f32::MAX] {
        let mut pair = parts(43, Some((SCALE, factor)));
        if factor == 0.5 {
            let first = pair[1].len() - 32 * 32;
            pair[1][first + 5 * 32] = 0x7f;
        }
        let model = bind(&pair).unwrap();
        let baseline = model.source().workspace_reserved_bytes().unwrap();
        assert!(model.lookup(model.initial_history(), &[1], &stop).is_err());
        assert_eq!(model.source().workspace_reserved_bytes().unwrap(), baseline);
        #[cfg(feature = "cpu")]
        {
            let mut session = model.session(3, &stop).unwrap();
            let root = session.binding();
            assert!(session.prepare(&[1], &stop).is_err());
            assert_eq!(session.binding(), root);
            if factor == 0.5 {
                // Row 5 is bad. After EOS, token 1 needs it in the second
                // window, after two complete private trunk steps.
                session.limit_gather_span(2);
                let ready = model.source().workspace_reserved_bytes().unwrap();
                // A bad suffix ID must fail before reading even the first row.
                assert!(matches!(
                    session.prepare(&[1, 9, 16], &stop),
                    Err(Error::Malformed(msg)) if msg == "Qwen4 lookup token domain"
                ));
                assert!(matches!(
                    session.prepare(&[2, 9, 1], &stop),
                    Err(Error::Malformed(msg)) if msg == "nonfinite gathered row"
                ));
                assert_eq!(session.binding(), root);
                assert_eq!(model.source().workspace_reserved_bytes().unwrap(), ready);
                let retry = session.prepare(&[2, 9, 2], &stop).unwrap();
                assert_eq!(model.source().workspace_reserved_bytes().unwrap(), ready);
                let binding = retry.commit().unwrap();
                assert_eq!((binding.root(), binding.frontier()), (1, 3));
            }
        }
    }
}
