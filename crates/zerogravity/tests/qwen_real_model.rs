#![cfg(all(feature = "cpu", feature = "model-qwen35"))]

//! Optional real checkpoint cross-check for the source-backed Qwen math layer.
//!
//! Run with:
//! cargo test --locked --offline --test qwen_real_model -- --ignored --nocapture
//!
//! Does not download checkpoints or execute the independent model-server
//! reference. Fixture-generation script has already verified exact model SHA.

mod common;

#[test]
#[ignore = "requires unscaled and scaled Qwen GGUFs with matching geometry"]
fn scaled_gguf_plan_and_cpu_replay() {
    use zerogravity::accelerator::program::PlanOperation;
    use zerogravity::qwen35::LoadedQwenModel;

    let source = std::path::PathBuf::from(std::env::var_os("ZG_UNSCALED_GGUF").unwrap());
    let candidate = std::path::PathBuf::from(std::env::var_os("ZG_SCALED_GGUF").unwrap());
    let config = std::env::var_os("ZG_QWEN_CONFIG")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| common::workspace_path("target/models/qwen35-0.8b/config.json"));
    let tokens = [760, 10708, 513, 760, 10708, 513, 760, 10708, 513];
    let original = LoadedQwenModel::open(&source, &config).unwrap();
    let control = original
        .new_session()
        .unwrap()
        .prefill_transaction(&tokens)
        .unwrap();
    drop(original);

    let scaled = LoadedQwenModel::open(&candidate, &config).unwrap();
    assert!(scaled.require_unscaled_gguf().is_err());
    let plan = scaled.forward_plan(32, true, false).unwrap();
    let mut info = zerogravity::artifact::Artifact::open(&candidate)
        .unwrap()
        .info;
    let mut pairs: std::collections::BTreeSet<_> = info
        .tensors
        .iter()
        .filter_map(|t| t.name.strip_suffix(".scale"))
        .map(|stem| format!("{stem}.weight"))
        .collect();
    assert!(!pairs.is_empty());
    for node in plan.nodes() {
        if let PlanOperation::GgufScaledProject { projection } = &node.operation {
            let operands = projection.bind_source(scaled.as_ref()).unwrap();
            assert!(
                projection
                    .weight()
                    .validate_source(scaled.as_ref())
                    .is_err()
            );
            assert_eq!(projection.scale_count(), operands.scale.len());
            assert!(pairs.remove(&projection.weight().name));
            if projection.weight().name == "output.weight" {
                assert_eq!(node.outputs, [plan.logits().unwrap()]);
            }
        }
    }
    assert!(pairs.is_empty(), "unconsumed scales: {pairs:?}");
    if let Some(head) = info.tensors.iter_mut().find(|t| t.name == "output.weight") {
        head.shape[1] -= 1;
        assert!(LoadedQwenModel::validate_gguf_info(&info, scaled.geometry()).is_err());
    }

    let mut whole = scaled.new_session().unwrap();
    let expected = whole.prefill_transaction(&tokens).unwrap();
    assert_ne!(control, expected);
    check_replay(&scaled, whole, &tokens, expected);
}

fn check_replay(
    model: &std::sync::Arc<zerogravity::qwen35::LoadedQwenModel>,
    mut whole: zerogravity::qwen35::QwenDenseCpu,
    tokens: &[u32],
    expected: Vec<f32>,
) {
    let mut split = model.new_session().unwrap();
    let last = tokens.len() - 1;
    assert!(
        split
            .prefill_prompt_chunk(&tokens[..last], 0, tokens.len())
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        split
            .prefill_prompt_chunk(&tokens[last..], last, tokens.len())
            .unwrap(),
        expected
    );
    assert_eq!(
        split.snapshot().domain_values(),
        whole.snapshot().domain_values()
    );

    let snapshot = split.snapshot();
    assert!(whole.restore(&snapshot).is_err());
    let root = split.root_id();
    let cancelled = std::sync::atomic::AtomicBool::new(true);
    assert!(
        split
            .prefill_prompt_chunk_cancellable(tokens, 0, tokens.len(), Some(&cancelled))
            .is_err()
    );
    assert!(split.forward(u32::MAX).is_err());
    assert_eq!(split.root_id(), root);
    let decoded = split.forward(760).unwrap();
    assert_eq!(decoded, whole.forward(760).unwrap());
    split.restore(&snapshot).unwrap();
    assert_eq!(split.forward(760).unwrap(), decoded);
    assert_eq!(
        split.snapshot().domain_values(),
        whole.snapshot().domain_values()
    );
}

const GGUF_REPLAY_SCRATCH: u64 = 2 << 30;

fn gguf_prompt_and_decode(
    model: &std::sync::Arc<zerogravity::qwen35::LoadedQwenModel>,
    admission: &zerogravity::resource_arbiter::TransferAdmission,
    scratch: &zerogravity::resource_arbiter::GlobalResourceLease,
    replay: impl FnOnce(zerogravity::qwen35::QwenDenseCpu) -> zerogravity::Result<()>,
) -> zerogravity::Result<()> {
    use std::io::Read;
    use zerogravity::{Error, numerics::greedy_finite};

    let (path, ids) = match (
        std::env::var_os("ZG_LLAMA_LOGITS"),
        std::env::var("ZG_LLAMA_PROMPT_IDS"),
    ) {
        (None, Err(std::env::VarError::NotPresent)) => return replay(model.new_session()?),
        (Some(path), Ok(ids)) => (path, ids),
        _ => {
            return Err(Error::InvalidInput(
                "provide both ZG_LLAMA_LOGITS and ZG_LLAMA_PROMPT_IDS".into(),
            ));
        }
    };
    let prompt = ids
        .split(',')
        .map(|id| id.trim().parse::<u32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| Error::InvalidInput("invalid ZG_LLAMA_PROMPT_IDS".into()))?;
    const VOCAB: usize = 248_320;
    const ROW_BYTES: usize = VOCAB * size_of::<f32>();
    let mut file = std::fs::File::open(path)?;
    let bytes = file.metadata()?.len();
    let steps = bytes / ROW_BYTES as u64;
    if !bytes.is_multiple_of(ROW_BYTES as u64) || !(1..=128).contains(&steps) {
        return Err(Error::InvalidInput(format!(
            "ZG_LLAMA_LOGITS: expected 1..=128 rows of {ROW_BYTES} bytes, got {bytes} bytes"
        )));
    }
    // The same append-only session as serving, plus the shared zero template
    // and the independent reference buffers, all within the replay lease.
    let context = prompt.len() + steps as usize - 1;
    let fixed = zerogravity::qwen35::StateSpec::initial_bytes(model.state_specs())
        .saturating_add((2 * ROW_BYTES) as u64);
    if model.cpu_append_bytes(context)? > GGUF_REPLAY_SCRATCH.saturating_sub(fixed) {
        return Err(Error::Limit(
            "llama.cpp comparison exceeds replay scratch".into(),
        ));
    }

    let mut session = model.new_admitted_append(context, admission, scratch)?;
    let rows = model.cpu_prefill_rows();
    let offset = (prompt.len() - 1) / rows * rows;
    for (i, tile) in prompt[..offset].chunks_exact(rows).enumerate() {
        assert!(
            session
                .prefill_prompt_chunk(tile, i * rows, prompt.len(), None)?
                .is_empty()
        );
    }
    eprintln!(
        "{} prompt tokens, {rows} per turn, final {}",
        prompt.len(),
        prompt.len() - offset
    );
    let mut raw = vec![0; ROW_BYTES];
    let mut reference = vec![0.0; VOCAB];
    let mut feedback = None;
    let mut failed = false;
    for step in 0..steps {
        file.read_exact(&mut raw)?;
        for (i, value) in reference.iter_mut().enumerate() {
            *value = float_at(&raw, i * size_of::<f32>());
        }
        let reference_id = greedy_finite(&reference)?.0;
        let actual = match feedback {
            None => session.prefill_prompt_chunk(&prompt[offset..], offset, prompt.len(), None)?,
            Some(id) => session.forward(id, None)?,
        };
        if actual.len() != VOCAB {
            return Err(Error::State(format!(
                "expected {VOCAB} logits, got {}",
                actual.len()
            )));
        }
        let actual_id = greedy_finite(&actual)?.0;
        feedback = Some(actual_id);
        let mut first = None;
        let mut mismatched = 0;
        let mut max_abs_error = 0.0_f64;
        for (i, (&a, &r)) in actual.iter().zip(&reference).enumerate() {
            if a.to_bits() != r.to_bits() {
                first.get_or_insert(i);
                mismatched += 1;
                max_abs_error = max_abs_error.max((f64::from(a) - f64::from(r)).abs());
            }
        }
        eprintln!(
            "llama.cpp step={step} mismatched={mismatched}/{VOCAB} actual_greedy={actual_id} \
             reference_greedy={reference_id} max_abs_error={max_abs_error:e}"
        );
        if let Some(i) = first {
            let (a, r) = (actual[i], reference[i]);
            eprintln!(
                "first difference step={step} logit={i}: actual={a} ({:#010x}) reference={r} ({:#010x})",
                a.to_bits(),
                r.to_bits()
            );
        }
        failed |= mismatched != 0 || actual_id != reference_id;
    }
    if file.read(&mut [0])? != 0 {
        return Err(Error::InvalidInput("trailing ZG_LLAMA_LOGITS bytes".into()));
    }
    if failed {
        return Err(Error::State("llama.cpp logits or greedy IDs differ".into()));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "isolated release, ZG_GGUF_CACHE, ZG_GGUF_SNAPSHOT and ZG_QWEN_CONFIG"]
fn windowed_gguf_prompt_and_decode_replay() -> zerogravity::Result<()> {
    use zerogravity::qwen35::LoadedQwenModel;
    use zerogravity::resource_arbiter::{
        AllocationClass, AllocationRequest, PhysicalDeviceKey, ResourceArbiter, ResourceOwner,
        TransferAdmission,
    };
    use zerogravity_artifacts::{
        SourceWeights,
        cache::{CacheMetadata, CacheOptions, CacheStore},
        source_weights::WindowOpenLimits,
    };
    let root = std::path::PathBuf::from(std::env::var_os("ZG_GGUF_CACHE").unwrap());
    let disk = CacheMetadata::open(&root)?.disk_limit_bytes()?;
    let cache = CacheStore::open_existing(CacheOptions::new(Some(root), disk))?;
    let lease = cache.open_snapshot_descriptors(&std::env::var("ZG_GGUF_SNAPSHOT").unwrap())?;
    let config = std::fs::read(std::env::var_os("ZG_QWEN_CONFIG").unwrap())?;
    let admission = TransferAdmission {
        arbiter: ResourceArbiter::process_shared(),
        resource: PhysicalDeviceKey::new("host", "system-ram")?,
        owner: ResourceOwner::new("gguf", "window-replay")?,
    };
    let host = &admission.arbiter;
    let key = &admission.resource;
    let budget = 4_u64 << 30;
    host.register(key.clone(), budget)?;
    let reserved = || host.snapshot(key).unwrap().reserved;
    let baseline = reserved();
    let reserve = |bytes| {
        host.admit(
            key,
            admission.owner.clone(),
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes,
            }],
        )
    };
    let scratch = reserve(GGUF_REPLAY_SCRATCH)?;
    let limits = WindowOpenLimits {
        max_source_bytes: 32 << 30,
        ..Default::default()
    };
    let plan = lease.prepare_gguf_windows(limits, &admission)?;
    let weights = SourceWeights::from_windowed_gguf(plan, &false.into())?;
    let windows = weights.gguf_windows().unwrap().clone();
    drop(lease);
    assert!(weights.tensor_bytes("token_embd.weight").is_err());
    let model = LoadedQwenModel::from_source(weights, &config)?;
    model.require_unscaled_gguf()?;
    // A serving writer owns one set of KV slots even at a ragged capacity.
    let capacity = 4097;
    let bytes = model.cpu_append_bytes(capacity)?;
    assert!(bytes < model.cpu_session_bytes(capacity)?);
    let short = reserve(bytes - 1)?;
    assert!(matches!(
        model.new_admitted_append(capacity, &admission, &short),
        Err(zerogravity::Error::Resource(_))
    ));
    drop(short);
    let exact = reserve(bytes)?;
    let session = model.new_admitted_append(capacity, &admission, &exact)?;
    drop(session);
    drop(exact);
    let before = reserved();
    let pressure = reserve(budget - before - (8 << 20))?;
    assert_eq!(model.retain_cpu_projections(1 << 30, &false.into())?, 0);
    drop(pressure);
    assert_eq!(reserved(), before);
    let retained = model.retain_cpu_projections(1 << 30, &false.into())? as u64;
    assert!(retained > 0 && retained < windows.source_bytes());
    assert_eq!(reserved(), before + retained);
    eprintln!("windowed retained projection bytes={retained}");
    let result = gguf_prompt_and_decode(&model, &admission, &scratch, |mut whole| {
        let root = whole.root_id();
        let pressure = reserve(budget - reserved())?;
        assert!(matches!(
            whole.forward(760),
            Err(zerogravity::Error::Resource(_))
        ));
        assert_eq!(whole.root_id(), root);
        drop(pressure);
        // The capital of France is
        let tokens = [760, 6511, 314, 9338, 369];
        let expected = whole.prefill_transaction(&tokens)?;
        let winner = expected
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        eprintln!(
            "windowed source={} reserved={} logits={} domains={} winner={winner}",
            windows.source_bytes(),
            reserved(),
            expected.len(),
            whole.snapshot().domain_values().len()
        );
        check_replay(&model, whole, &tokens, expected);

        // Force a ragged reader tail and compare the wide path with fixed
        // session scratch. Leave room for an unaligned authenticated window.
        // More than the maximum 128 fixed-scratch rows, with a one-row tail.
        let prompt: Vec<_> = tokens.into_iter().cycle().take(129).collect();
        assert!(model.cpu_prefill_rows() >= prompt.len());
        let mut expanded = model.new_session()?;
        let mut tight = model.new_session()?;
        let base = reserved();
        let visits = || {
            let stats = windows.window_cache_stats().unwrap();
            stats.hits + stats.misses
        };
        let start = visits();
        let expected = expanded.prefill_transaction(&prompt)?;
        let wide = visits() - start;
        assert_eq!(reserved(), base);
        let pressure = reserve(budget - base - (9 << 20))?;
        assert_eq!(tight.prefill_transaction(&prompt)?, expected);
        let fixed = visits() - start - wide;
        eprintln!("window visits: wide={wide} fixed={fixed}");
        assert!(wide > 0 && wide < fixed);
        assert_eq!(
            tight.snapshot().domain_values(),
            expanded.snapshot().domain_values()
        );
        drop(pressure);
        assert_eq!(reserved(), base);
        Ok(())
    });
    drop((model, windows, scratch));
    assert_eq!(reserved(), baseline);
    result
}

#[test]
#[ignore = "requires ZG_UNSCALED_GGUF and ZG_QWEN_CONFIG, isolated release worker"]
fn admitted_gguf_prompt_and_decode_replay() -> zerogravity::Result<()> {
    use zerogravity::qwen35::LoadedQwenModel;
    use zerogravity::resource_arbiter::{
        AllocationClass, AllocationRequest, PhysicalDeviceKey, ResourceArbiter, ResourceOwner,
        TransferAdmission,
    };
    use zerogravity_artifacts::{SourceWeights, artifact::Artifact};
    let path = std::path::PathBuf::from(std::env::var_os("ZG_UNSCALED_GGUF").unwrap());
    let config = std::fs::read(std::env::var_os("ZG_QWEN_CONFIG").unwrap())?;
    let admission = TransferAdmission {
        arbiter: ResourceArbiter::process_shared(),
        resource: PhysicalDeviceKey::new("host", "system-ram")?,
        owner: ResourceOwner::new("gguf", "replay")?,
    };
    let host = &admission.arbiter;
    let key = &admission.resource;
    host.register(key.clone(), 10 << 30)?;
    let reserved = || host.snapshot(key).unwrap().reserved;
    let baseline = reserved();
    let reserve = |bytes| {
        host.admit(
            key,
            admission.owner.clone(),
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes,
            }],
        )
    };
    let artifact = Artifact::open(&path)?;
    let size = artifact.info.file_len;
    let expected_head = if artifact
        .info
        .tensors
        .iter()
        .any(|t| t.name == "output.weight")
    {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let remaining = (10_u64 << 30)
        .checked_sub(size)
        .ok_or_else(|| zerogravity::Error::Limit("GGUF exceeds replay budget".into()))?;
    let pressure = reserve(remaining + 1)?;
    assert!(matches!(
        SourceWeights::from_admitted_gguf(artifact, &admission),
        Err(zerogravity::Error::Resource(_))
    ));
    drop(pressure);
    assert_eq!(reserved(), baseline);
    // Two independent sessions, snapshots, readouts and full domain comparisons.
    let scratch = reserve(GGUF_REPLAY_SCRATCH)?;
    let weights = SourceWeights::from_admitted_gguf(Artifact::open(&path)?, &admission)?;
    assert_eq!(reserved(), baseline + GGUF_REPLAY_SCRATCH + size);
    let model = LoadedQwenModel::from_source(weights, &config)?;
    model.require_unscaled_gguf()?;
    let head =
        model.matrix_descriptor(zerogravity::qwen35::source::binding::QwenMatrixRole::Output)?;
    assert_eq!(head.name, expected_head);
    let tokens = [760, 10708, 513, 760, 10708, 513, 760, 10708, 513];
    let result = gguf_prompt_and_decode(&model, &admission, &scratch, |mut whole| {
        let expected = whole.prefill_transaction(&tokens)?;
        eprintln!(
            "{} logits, {} domains, {} bytes of state",
            expected.len(),
            whole.snapshot().domain_values().len(),
            whole.state_bytes()
        );
        check_replay(&model, whole, &tokens, expected);
        Ok(())
    });
    drop((model, scratch));
    assert_eq!(reserved(), baseline);
    result
}

#[test]
#[ignore = "requires both locally pinned Qwen models; records the one native schedule"]
fn actual_qwen_symbolic_forward_covers_source_ops_and_private_domains() {
    use zerogravity::accelerator::program::{ParameterSlot, PlanOperation, ValueShape};
    use zerogravity::qwen35::LoadedQwenModel;
    for model in ["qwen35-0.8b", "qwen35-2b"] {
        let dir = common::workspace_path("target/models").join(model);
        let loaded =
            LoadedQwenModel::open(&dir.join("model.gguf"), &dir.join("config.json")).unwrap();
        let embedding_bytes = loaded.tensor_bytes("token_embd.weight").unwrap();
        assert_eq!(
            embedding_bytes.len(),
            loaded.tensor_info("token_embd.weight").unwrap().byte_len as usize
        );
        assert!(std::ptr::eq(
            embedding_bytes.as_ptr(),
            loaded.tensor_bytes("token_embd.weight").unwrap().as_ptr()
        ));
        assert!(loaded.tensor_bytes("missing.tensor").is_err());
        let sibling = loaded.new_session().unwrap();
        assert_eq!(
            sibling.loaded_model().source_identity(),
            loaded.source_identity()
        );
        assert!(std::ptr::eq(
            embedding_bytes.as_ptr(),
            sibling
                .loaded_model()
                .tensor_bytes("token_embd.weight")
                .unwrap()
                .as_ptr()
        ));
        assert!(loaded.forward_plan(0, true, false).is_err());
        assert!(
            loaded
                .forward_plan(
                    loaded.geometry().max_position_embeddings as usize + 1,
                    true,
                    false
                )
                .is_err()
        );
        for need_logits in [false, true] {
            let plan = loaded.forward_plan(257, need_logits, false).unwrap();
            assert_eq!(plan.source(), loaded.source_identity());
            assert_eq!(plan.required_domains().len(), 42);
            assert_eq!(plan.proposed_domains().len(), 42);
            assert!(
                plan.proposed_domains()
                    .iter()
                    .all(|state| state.ordinal == 1)
            );
            assert_eq!(plan.frontier_delta(), 1);
            let mut projects = 0;
            let mut embeddings = 0;
            let mut effects = 0;
            let mut qk = 0;
            let mut softmax = 0;
            let mut values = 0;
            let mut silu = 0;
            for node in plan.nodes() {
                effects += usize::from(node.state.is_some());
                match &node.operation {
                    PlanOperation::Embed { tensor, token } => {
                        embeddings += 1;
                        assert_eq!(token.0, ParameterSlot::Token);
                        assert_eq!(tensor.source, loaded.source_identity());
                    }
                    PlanOperation::Project { tensor } => {
                        projects += 1;
                        assert_eq!(tensor.source, loaded.source_identity());
                    }
                    PlanOperation::AttentionQk {
                        state,
                        valid_tokens,
                        ..
                    } => {
                        qk += 1;
                        assert_eq!(state.ordinal, 1);
                        assert_eq!(valid_tokens.0, ParameterSlot::ValidTokens);
                        assert_eq!(
                            plan.values()[node.outputs[0].0 as usize],
                            ValueShape::CausalRows {
                                heads: 8,
                                capacity: 257
                            }
                        );
                    }
                    PlanOperation::AttentionSoftmax { valid_tokens, .. } => {
                        softmax += 1;
                        assert_eq!(valid_tokens.0, ParameterSlot::ValidTokens);
                    }
                    PlanOperation::AttentionValue {
                        state,
                        valid_tokens,
                        padding,
                        ..
                    } => {
                        values += 1;
                        assert_eq!(state.ordinal, 1);
                        assert_eq!(valid_tokens.0, ParameterSlot::ValidTokens);
                        assert_eq!(*padding, 256);
                    }
                    PlanOperation::Silu { .. } => silu += 1,
                    PlanOperation::Observe { .. } | PlanOperation::ObserveState { .. } => {
                        panic!("capture=false retained diagnostic observations")
                    }
                    _ => {}
                }
            }
            assert_eq!(embeddings, 1);
            assert_eq!(projects, 186 + usize::from(need_logits));
            assert_eq!(effects, 42);
            assert_eq!(qk, 6);
            assert_eq!(softmax, 6);
            assert_eq!(values, 6);
            assert_eq!(silu, 60);
            assert_eq!(plan.logits().is_some(), need_logits);
            let mut session = loaded.new_session().unwrap();
            session.prefill_chunk_without_logits(&[11, 353]).unwrap();
            let again = loaded.forward_plan(257, need_logits, false).unwrap();
            assert_eq!(
                format!("{:?}", plan.nodes()),
                format!("{:?}", again.nodes()),
                "live session/root/position entered compiled source schedule"
            );
        }
        let capture = loaded.forward_plan(1, true, true).unwrap();
        let observations = capture
            .nodes()
            .iter()
            .filter(|node| {
                matches!(
                    node.operation,
                    PlanOperation::Observe { .. } | PlanOperation::ObserveState { .. }
                )
            })
            .count();
        let expected = if cfg!(feature = "diagnostic-gdn-trace") {
            477
        } else {
            146
        };
        assert_eq!(observations, expected);
        for capture in [false, true] {
            let full = loaded.forward_plan(256, true, capture).unwrap();
            let state = loaded.forward_plan(256, false, capture).unwrap();
            assert_eq!(
                format!("{:?}", full.state_nodes()),
                format!("{:?}", state.nodes()),
                "state prefix differs from the same schedule without logits"
            );
            assert_eq!(state.state_nodes().len(), state.nodes().len());
            assert_eq!(full.proposed_domains(), state.proposed_domains());
            assert_eq!(full.required_domains(), state.required_domains());
            assert!(
                full.nodes()[full.state_nodes().len()..]
                    .iter()
                    .all(|n| n.state.is_none())
            );
        }
    }
}

use zerogravity::cpu::source::CpuWeights;

fn float_at(buf: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes(buf[offset..offset + 4].try_into().expect("f32 fixture"))
}

fn verify_projection(root: &str, expected_cols: usize) {
    let dir = common::workspace_path("target/models").join(root);
    let weights = CpuWeights::open(&dir.join("model.gguf")).expect("known Qwen model");
    let embedding = weights
        .embed(0, "token_embd.weight")
        .expect("embedding token0");
    assert_eq!(embedding.len(), expected_cols);
    let projection = weights
        .matvec_fp32_reference("blk.0.attn_gate.weight", &embedding)
        .expect("run exact dequantized F32 mathematical projection");
    let bytes = std::fs::read(dir.join("gpu-q4-fixture.bin")).expect("model Q4 fixture");
    assert_eq!(&bytes[..4], b"ZQ4P");
    let cols = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let rows = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    assert_eq!(cols, expected_cols);
    assert_eq!(rows, 16);
    let oracle_offset = 12 + rows * (cols / 32) * 4 + cols * 4;
    for (i, &actual) in projection.iter().enumerate().take(rows) {
        let expected = float_at(&bytes, oracle_offset + i * 4);
        let error = (actual - expected).abs();
        assert!(
            error < 2.0e-4 + expected.abs() * 1.0e-3,
            "model={root} row={i}: Rust CPU GEMV {actual} != independent fixture {expected} (error {error})"
        );
    }
}

#[test]
#[ignore = "requires local SHA-verified Qwen3.5 0.8B/2B GGUF and source projection fixtures"]
fn both_real_qwen_models_cpu_gemv_match_gpu_source_oracles() {
    verify_projection("qwen35-0.8b", 1024);
    verify_projection("qwen35-2b", 2048);
}

#[test]
#[ignore = "requires local Qwen3.5 0.8B GGUF/config and official tokenizer; exercises true GPU-independent CPU state changes"]
fn real_qwen800m_cpu_snapshot_replay_transaction_and_foreign_rejection() {
    use zerogravity::qwen35::QwenDenseCpu;
    let dir = common::workspace_path("target/models/qwen35-0.8b");
    let mut engine = QwenDenseCpu::open(&dir.join("model.gguf"), &dir.join("config.json")).unwrap();
    let baseline = engine.snapshot();
    let baseline_hash = engine.state_fingerprint();
    let base_root = engine.root_id();
    assert_eq!(engine.position(), 0);
    let (out_a, prepared_a) = engine.next_logits(11).unwrap();
    assert_eq!(engine.position(), 0);
    assert_eq!(engine.root_id(), base_root);
    assert_eq!(engine.state_fingerprint(), baseline_hash);
    assert!(out_a.iter().all(|v| v.is_finite()));
    engine.commit(prepared_a.clone()).unwrap();
    assert_eq!(engine.position(), 1);
    assert_eq!(engine.root_id(), base_root + 1);
    assert!(
        engine.commit(prepared_a).is_err(),
        "stale draft re-committed"
    );
    let published = engine.snapshot();
    let committed_hash = engine.state_fingerprint();
    let (out_b, prepared_b) = engine.next_logits(13).unwrap();
    assert_eq!(prepared_b.position(), 2);
    assert_eq!(engine.state_fingerprint(), committed_hash);
    engine.restore(&published).unwrap();
    assert!(
        engine.commit(prepared_b).is_err(),
        "old timeline draft committed after restore"
    );
    let repeated = engine.forward(13).unwrap();
    assert_eq!(
        out_b, repeated,
        "restore+decode must reproduce identical logits"
    );
    engine.reset().unwrap();
    assert_eq!(engine.state_fingerprint(), baseline_hash);
    assert_eq!(engine.position(), 0);
    assert!(engine.next_logits(u32::MAX).is_err());
    assert_eq!(engine.state_fingerprint(), baseline_hash);
    let foreign = QwenDenseCpu::open(&dir.join("model.gguf"), &dir.join("config.json")).unwrap();
    assert!(engine.restore(&foreign.snapshot()).is_err());
    assert_eq!(engine.state_fingerprint(), baseline_hash);
    // Restore only snapshots produced by the same session/model.
    engine.restore(&baseline).unwrap();
    assert_eq!(engine.position(), 0);
}

#[test]
#[ignore = "requires original SHA-pinned Qwen3.5 0.8B and 2B source checkpoints"]
fn actual_qwen_two_chunk_cpu_prefill_skips_intermediate_logits_without_state_drift() {
    use zerogravity::qwen35::QwenDenseCpu;
    let assert_bits_eq = |left: &[f32], right: &[f32]| {
        assert!(
            left.iter()
                .map(|x| x.to_bits())
                .eq(right.iter().map(|x| x.to_bits()))
        );
    };
    for root in ["qwen35-0.8b", "qwen35-2b"] {
        let dir = common::workspace_path("target/models").join(root);
        let make = || {
            QwenDenseCpu::open(&dir.join("model.gguf"), &dir.join("config.json"))
                .expect("original GGUF and geometry")
        };
        let mut traced = make();
        let mut no_intermediate_logits = make();
        let ids = [11u32, 353, 1044, 264, 220];
        let (expected, _) = traced.prefill_transaction_with_layer_trace(&ids).unwrap();
        assert!(
            no_intermediate_logits
                .prefill_prompt_chunk(&ids[..2], 0, ids.len())
                .unwrap()
                .is_empty()
        );
        assert_eq!(no_intermediate_logits.position(), 2);
        assert_eq!(no_intermediate_logits.root_id(), 1);
        let actual = no_intermediate_logits
            .prefill_prompt_chunk(&ids[2..], 2, ids.len())
            .unwrap();
        assert_bits_eq(&actual, &expected);
        assert_eq!(no_intermediate_logits.position(), traced.position());
        assert_eq!(no_intermediate_logits.root_id(), 2);
        assert_eq!(traced.root_id(), 1);
        let left = no_intermediate_logits.snapshot().domain_values();
        let right = traced.snapshot().domain_values();
        assert_eq!(left.len(), right.len());
        for ((left_slot, left), (right_slot, right)) in left.iter().zip(&right) {
            assert_eq!(left_slot, right_slot);
            assert_bits_eq(left, right);
        }
        let tail = 1044;
        assert_bits_eq(
            &no_intermediate_logits.forward(tail).unwrap(),
            &traced.forward(tail).unwrap(),
        );
    }
}

#[test]
#[ignore = "requires SHA-verified Qwen3.5 0.8B and 2B models, costs real CPU execution"]
fn actual_qwen_prefill_chunking_transaction_parity_both_models() {
    use zerogravity::qwen35::LoadedQwenModel;
    let tokens = [11u32, 353, 1044, 264, 220, 17, 15, 1007];
    for root in ["qwen35-0.8b", "qwen35-2b"] {
        let dir = common::workspace_path("target/models").join(root);
        let model =
            LoadedQwenModel::open(&dir.join("model.gguf"), &dir.join("config.json")).unwrap();
        let make = || model.new_reference_session().unwrap();
        // Serial decode and independent prompt submissions are invariant
        // under the explicit vector contract, not under GGML matrix math.
        let mut sequential = make();
        let mut block = make();
        let mut segmented = make();
        let mut compact = make();
        let original_hash = block.state_fingerprint();
        let mut seq_logits = Vec::new();
        for &token in &tokens {
            seq_logits = sequential.forward(token).unwrap();
        }
        let chunk_logits = block.prefill_transaction(&tokens).unwrap();
        let _ = segmented.prefill_transaction(&tokens[..3]).unwrap();
        let segmented_logits = segmented.prefill_transaction(&tokens[3..]).unwrap();
        // A normal user-facing prefill needs exact state on earlier chunks,
        // not a redundant 248K-vocabulary projection for every boundary.
        compact.prefill_chunk_without_logits(&tokens[..3]).unwrap();
        let compact_logits = compact.prefill_transaction(&tokens[3..]).unwrap();
        assert_eq!(
            seq_logits, chunk_logits,
            "model {root} prefill logits differ"
        );
        assert_eq!(
            chunk_logits, segmented_logits,
            "model {root} chunk layout changes logits"
        );
        assert_eq!(
            chunk_logits, compact_logits,
            "{root} skipped intermediate logits changed output"
        );
        assert_eq!(compact.root_id(), segmented.root_id());
        assert_eq!(compact.position(), tokens.len());
        assert_eq!(compact.state_fingerprint(), segmented.state_fingerprint());
        assert_eq!(sequential.state_fingerprint(), block.state_fingerprint());
        assert_eq!(block.state_fingerprint(), segmented.state_fingerprint());
        assert_eq!(block.position(), tokens.len());
        assert_eq!(block.root_id(), 1);
        assert_eq!(segmented.root_id(), 2);
        assert_eq!(sequential.root_id(), tokens.len() as u64);
        // Nonempty prefix, multiple internal tiles, one publication. The
        // trace forces the ordered one-token schedule over the same suffix.
        let mut suffix = tokens.repeat(4);
        suffix.extend_from_slice(&tokens[..3]);
        let (expected, _) = sequential
            .prefill_transaction_with_layer_trace(&suffix)
            .unwrap();
        let actual = segmented.prefill_transaction(&suffix).unwrap();
        assert_eq!(segmented.root_id(), 3);
        assert!(
            actual
                .iter()
                .map(|x| x.to_bits())
                .eq(expected.iter().map(|x| x.to_bits()))
        );
        assert_eq!(
            sequential.state_fingerprint(),
            segmented.state_fingerprint()
        );
        let before_fail = block.snapshot();
        let (out, stale_draft) = block.next_logits(271).unwrap();
        assert!(block.prefill_transaction(&[11, u32::MAX]).is_err());
        assert_eq!(block.state_fingerprint(), before_fail.fingerprint());
        assert_eq!(block.root_id(), 1);
        let checkpoint = block.snapshot();
        block.commit(stale_draft.clone()).unwrap();
        assert_eq!(block.position(), tokens.len() + 1);
        assert_eq!(block.root_id(), 2);
        assert!(block.commit(stale_draft).is_err());
        block.restore(&checkpoint).unwrap();
        assert_eq!(block.forward(271).unwrap(), out);
        block.reset().unwrap();
        let foreign = make();
        assert!(
            block.restore(&foreign.snapshot()).is_err(),
            "{root}: cross-session state accepted"
        );
        assert_eq!(block.position(), 0);
        assert_eq!(block.state_fingerprint(), original_hash);
        assert!(block.prefill_transaction(&[]).is_err());
        assert!(block.prefill_transaction(&vec![11; 262145]).is_err());
        assert_eq!(block.position(), 0);

        // Same logical GGML prompt, including a single-row physical tail.
        let mut whole = model.new_session().unwrap();
        let mut sliced = model.new_session().unwrap();
        let ids = &suffix[..33];
        let expected = whole.prefill_transaction(ids).unwrap();
        assert!(
            sliced
                .prefill_prompt_chunk(&ids[..3], 0, ids.len())
                .unwrap()
                .is_empty()
        );
        let prefix = sliced.snapshot();
        assert!(
            sliced
                .prefill_prompt_chunk(&[11, u32::MAX], 3, ids.len())
                .is_err()
        );
        assert!(
            sliced
                .prefill_prompt_chunk(&ids[3..], 4, ids.len())
                .is_err()
        );
        assert_eq!(sliced.root_id(), 1);
        assert_eq!(sliced.state_fingerprint(), prefix.fingerprint());
        let (actual, trace) = sliced
            .prefill_prompt_tail_with_layer_trace(&ids[3..], 3)
            .unwrap();
        assert!(trace.iter().all(|r| r.position == 32) && !trace.is_empty());
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(sliced.state_fingerprint(), whole.state_fingerprint());
        assert_eq!(sliced.root_id(), 2);
        sliced.restore(&prefix).unwrap();
        assert_eq!(
            sliced
                .prefill_prompt_chunk(&ids[3..], 3, ids.len())
                .unwrap(),
            expected
        );
        assert_eq!(sliced.state_fingerprint(), whole.state_fingerprint());

        // Exclusive and interleaved turns must agree across GGML's 512-row
        // boundary, including the final vector row and subsequent feedback.
        let mut ids = tokens.repeat(64);
        ids.push(271);
        let serve = |rows| {
            let mut session = model.new_session().unwrap();
            let mut logits = Vec::new();
            for (i, tile) in ids.chunks(rows).enumerate() {
                logits = session
                    .prefill_prompt_chunk(tile, i * rows, ids.len())
                    .unwrap();
                assert_eq!(logits.is_empty(), session.position() != ids.len());
            }
            let next = session.forward(11).unwrap();
            (logits, next, session.state_fingerprint())
        };
        let (prompt, next, state) = serve(model.cpu_prefill_rows());
        let (other_prompt, other_next, other_state) = serve(model.cpu_prefill_quantum());
        assert_eq!(state, other_state);
        for (a, b) in [(prompt, other_prompt), (next, other_next)] {
            assert!(
                a.into_iter()
                    .map(f32::to_bits)
                    .eq(b.into_iter().map(f32::to_bits))
            );
        }
    }
}

#[test]
#[cfg(feature = "text")]
#[ignore = "requires official Qwen tokenizer source JSON files"]
fn qwen_official_tokenizer_multilingual_and_chat_roundtrip() {
    use zerogravity::tokenize::QwenTokenizer;
    for root in ["qwen35-0.8b", "qwen35-2b"] {
        let dir = common::workspace_path("target/models").join(root);
        let tokenizer = QwenTokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
        for text in [
            "Hello, world!",
            "Bonjour! 你好 👋",
            "A <think> guarded token",
            "こんにちは世界\nRust! 👨‍💻",
            "math: 2+2=4\n",
        ] {
            let tokens = tokenizer.encode(text).unwrap();
            let decoded = tokenizer.decode(&tokens, false).unwrap();
            assert_eq!(decoded, text, "{root} tokenizer changed Unicode/content");
        }
        let (start, end) = tokenizer.special_ids();
        let chat = tokenizer.prompt_tokens("Hi 👋", true).unwrap();
        assert_eq!(chat[0], start);
        assert!(chat.contains(&end));
        assert_eq!(
            *chat.last().unwrap(),
            198,
            "Qwen assistant header ends in a newline token"
        );
        let full = tokenizer.decode(&chat, false).unwrap();
        assert!(
            full.ends_with("<|im_start|>assistant\n"),
            "{root} chat template suffix changed"
        );
    }
}

#[test]
#[ignore = "requires local Qwen 0.8B/2B weights; numerical layer observations are not yet an independent llama.cpp per-layer oracle"]
fn trained_source_per_layer_trace_preserves_outputs_and_private_state() {
    use zerogravity::qwen35::QwenDenseCpu;
    for root in ["qwen35-0.8b", "qwen35-2b"] {
        let dir = common::workspace_path("target/models").join(root);
        let model = QwenDenseCpu::open(&dir.join("model.gguf"), &dir.join("config.json")).unwrap();
        let original_state = model.state_fingerprint();
        let (regular, regular_state) = model.next_logits(11).unwrap();
        let (traced, traced_state, records) = model.next_logits_with_layer_trace(11).unwrap();
        assert!(
            records
                .iter()
                .all(|r| r.position == 0 && r.values.iter().all(|v| v.is_finite()))
        );
        // Diagnostic GDN features add raw tensors of different widths. Keep
        // the original six-stage/146-vector public trace gate exact while
        // checking the additional diagnostics separately.
        let observations = records
            .iter()
            .filter(|r| {
                matches!(
                    r.stage,
                    "embedding"
                        | "final_norm"
                        | "attention_input_norm"
                        | "attention_output"
                        | "post_attention_residual"
                        | "ffn_input_norm"
                        | "ffn_output"
                        | "post_ffn_residual"
                )
            })
            .collect::<Vec<_>>();
        #[cfg(feature = "diagnostic-gdn-trace")]
        {
            assert_eq!(
                records
                    .iter()
                    .filter(|r| r.stage == "gdn_core_output")
                    .count(),
                18
            );
            let state = records
                .iter()
                .filter(|r| r.stage == "gdn_state")
                .collect::<Vec<_>>();
            assert_eq!(state.len(), 1);
            assert_eq!(state[0].layer, 0);
            assert_eq!(state[0].values.len(), 16 * 128 * 128);
        }
        assert_eq!(regular, traced, "{root} trace altered final logits");
        assert_eq!(regular_state.fingerprint(), traced_state.fingerprint());
        assert_eq!(
            model.state_fingerprint(),
            original_state,
            "{root} tracing mutated the visible root"
        );
        assert_eq!(model.root_id(), 0);
        assert_eq!(
            observations.len(),
            2 + 24 * 6,
            "each layer needs six stage snapshots"
        );
        assert_eq!(observations[0].stage, "embedding");
        assert_eq!(observations.last().unwrap().stage, "final_norm");
        let hidden = if root == "qwen35-0.8b" { 1024 } else { 2048 };
        assert!(observations.iter().all(|obs| obs.position == 0
            && obs.values.len() == hidden
            && obs.values.iter().all(|x| x.is_finite())));
        for layer in 0..24 {
            let b = &observations[1 + layer * 6..1 + (layer + 1) * 6];
            assert_eq!(
                b.iter().map(|r| r.stage).collect::<Vec<_>>(),
                [
                    "attention_input_norm",
                    "attention_output",
                    "post_attention_residual",
                    "ffn_input_norm",
                    "ffn_output",
                    "post_ffn_residual",
                ]
            );
            assert!(b.iter().all(|r| r.layer == layer));
            let x = if layer == 0 {
                &observations[0].values
            } else {
                &observations[1 + (layer - 1) * 6 + 5].values
            };
            for (j, &xj) in x.iter().enumerate() {
                assert_eq!(
                    xj + b[1].values[j],
                    b[2].values[j],
                    "{root} layer {layer}: attention residual not exact"
                );
                assert_eq!(
                    b[2].values[j] + b[4].values[j],
                    b[5].values[j],
                    "{root} layer {layer}: FFN residual not exact"
                );
            }
        }
        let encoded = serde_json::to_vec(&observations).unwrap();
        assert!(encoded.len() > 100_000);
        assert!(encoded.len() < 6_000_000);
    }
}

#[cfg(feature = "diagnostic-cpu-checkpoint")]
#[test]
#[ignore = "requires local SHA-pinned Qwen3.5 0.8B and 2B GGUF; exercises real CPU checkpoint replay"]
fn cpu_checkpoint_resumed_vs_monolithic_both_real_models_and_rejection() {
    use zerogravity::qwen35::QwenDenseCpu;
    let ids = [11u32, 353, 1044, 264, 220, 17, 15, 1007];
    for model in ["qwen35-0.8b", "qwen35-2b"] {
        let folder = common::workspace_path("target/models").join(model);
        let mk = || {
            QwenDenseCpu::open_reference(&folder.join("model.gguf"), &folder.join("config.json"))
                .expect("pinned Qwen3.5 source model")
        };
        let mut mono = mk();
        let expected = mono.prefill_transaction(&ids).unwrap();
        let expected_digest = mono.state_fingerprint();
        let expected_bytes = mono.state_bytes();

        let checkpoint_dir = common::workspace_path("target/qualification/cpu-checkpoint-tests");
        std::fs::create_dir_all(&checkpoint_dir).unwrap();
        let checkpoint = checkpoint_dir.join(format!("{model}-cpu-state.bin"));
        let corrupt = checkpoint_dir.join(format!("{model}-corrupt.bin"));
        let good_model = [0x32u8; 32];
        let good_input = [0x58u8; 32];
        let mut partial = mk();
        partial.prefill_chunk_without_logits(&ids[..4]).unwrap();
        let partial_fingerprint = partial.state_fingerprint();
        assert_eq!(partial.position(), 4);
        partial
            .save_cpu_checkpoint(&checkpoint, good_model, good_input)
            .unwrap();
        let bytes = std::fs::read(&checkpoint).unwrap();
        assert!(bytes.len() > 500_000);

        let mut resumed = mk();
        let fresh_fingerprint = resumed.state_fingerprint();
        assert!(
            resumed
                .restore_cpu_checkpoint(&checkpoint, [0; 32], good_input)
                .is_err()
        );
        assert!(
            resumed
                .restore_cpu_checkpoint(&checkpoint, good_model, [0; 32])
                .is_err()
        );
        assert_eq!(resumed.position(), 0);
        assert_eq!(resumed.state_fingerprint(), fresh_fingerprint);
        resumed
            .restore_cpu_checkpoint(&checkpoint, good_model, good_input)
            .unwrap();
        assert_eq!(resumed.position(), 4);
        assert_eq!(resumed.state_fingerprint(), partial_fingerprint);
        let actual = resumed.prefill_transaction(&ids[4..]).unwrap();
        assert_eq!(
            actual, expected,
            "{model} checkpoint changed trained logits"
        );
        assert_eq!(resumed.state_fingerprint(), expected_digest);
        assert_eq!(resumed.state_bytes(), expected_bytes);

        let mut altered = bytes.clone();
        altered[128] ^= 1;
        std::fs::write(&corrupt, altered).unwrap();
        let mut invalid = mk();
        assert!(
            invalid
                .restore_cpu_checkpoint(&corrupt, good_model, good_input)
                .is_err()
        );
        assert_eq!(invalid.position(), 0);
        assert_eq!(invalid.state_fingerprint(), fresh_fingerprint);

        std::fs::write(&corrupt, &bytes[..bytes.len() - 12]).unwrap();
        assert!(
            invalid
                .restore_cpu_checkpoint(&corrupt, good_model, good_input)
                .is_err()
        );
        assert_eq!(invalid.state_fingerprint(), fresh_fingerprint);

        let _ = std::fs::remove_file(checkpoint);
        let _ = std::fs::remove_file(corrupt);
    }
}

#[test]
#[ignore = "requires both locally SHA-pinned Qwen3.5 0.8B and 2B models"]
fn qwen_source_matvec_specialization_fallback_and_device_failure_are_atomic() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use zerogravity::accelerator::{MatVecKernel, MatVecRegion, RegionExecution};
    use zerogravity::qwen35::QwenDenseCpu;
    use zerogravity::{Error, Result};

    struct Fallback(AtomicUsize);
    impl MatVecKernel for Fallback {
        fn try_execute(&self, region: MatVecRegion<'_>) -> Result<RegionExecution> {
            assert!(!region.tensor_name.is_empty());
            assert_eq!(region.activation.len(), region.columns);
            assert_eq!(
                region.kind.byte_len(region.columns as u64).unwrap() as usize * region.rows,
                region.packed_weights.len(),
            );
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(RegionExecution::Unsupported)
        }
    }
    struct IncompleteOutput;
    impl MatVecKernel for IncompleteOutput {
        fn try_execute(&self, _: MatVecRegion<'_>) -> Result<RegionExecution> {
            Ok(RegionExecution::Completed(Vec::new()))
        }
    }
    struct DeviceFailure;
    impl MatVecKernel for DeviceFailure {
        fn try_execute(&self, _: MatVecRegion<'_>) -> Result<RegionExecution> {
            Err(Error::State("test device readback failure".into()))
        }
    }
    #[derive(Default)]
    struct CancelAtReadout(AtomicBool);
    impl MatVecKernel for CancelAtReadout {
        fn try_execute(&self, region: MatVecRegion<'_>) -> Result<RegionExecution> {
            if matches!(region.tensor_name, "output.weight" | "token_embd.weight") {
                self.0.store(true, Ordering::Release);
            }
            Ok(RegionExecution::Unsupported)
        }
    }

    for model in ["qwen35-0.8b", "qwen35-2b"] {
        let dir = common::workspace_path("target/models").join(model);
        let gguf = dir.join("model.gguf");
        let config = dir.join("config.json");
        let weights = CpuWeights::open(&gguf).unwrap();
        let token = weights.embed(11, "token_embd.weight").unwrap();
        let reference = weights.matvec("blk.0.attn_gate.weight", &token).unwrap();
        let fallback = Arc::new(Fallback(AtomicUsize::new(0)));
        let requested: Arc<dyn MatVecKernel> = fallback.clone();
        let projected = weights
            .matvec_with("blk.0.attn_gate.weight", &token, Some(requested.as_ref()))
            .unwrap();
        assert_eq!(
            reference, projected,
            "{model} fallback altered CPU source math"
        );
        assert_eq!(fallback.0.load(Ordering::Relaxed), 1);

        let mut cpu = QwenDenseCpu::open_reference(&gguf, &config).unwrap();
        let mut substituted = QwenDenseCpu::open_with_kernel(&gguf, &config, requested).unwrap();
        let prompts = [11, 353, 1007];
        let cpu_logits = cpu.prefill_transaction(&prompts).unwrap();
        let substitute_logits = substituted.prefill_transaction(&prompts).unwrap();
        assert_eq!(
            cpu_logits, substitute_logits,
            "{model} accelerator seam altered logits"
        );
        assert_eq!(cpu.state_fingerprint(), substituted.state_fingerprint());
        assert_eq!(cpu.root_id(), substituted.root_id());
        assert!(fallback.0.load(Ordering::Relaxed) > 10);

        let cancel = Arc::new(CancelAtReadout::default());
        let mut paused = cpu
            .loaded_model()
            .new_reference_session()
            .unwrap()
            .with_kernel(cancel.clone());
        paused
            .prefill_prompt_chunk(&prompts[..1], 0, prompts.len())
            .unwrap();
        let prefix = paused.snapshot();
        let before = (paused.root_id(), paused.position());
        let reason = paused
            .prefill_prompt_chunk_cancellable(&prompts[1..], 1, prompts.len(), Some(&cancel.0))
            .unwrap_err();
        assert!(matches!(reason, Error::State(msg) if msg == "Qwen CPU forward cancelled"));
        assert_eq!((paused.root_id(), paused.position()), before);
        assert_eq!(paused.snapshot().domain_values(), prefix.domain_values());
        let retry = paused
            .prefill_prompt_chunk(&prompts[1..], 1, prompts.len())
            .unwrap();
        assert_eq!(retry, cpu_logits);
        assert_eq!(paused.state_fingerprint(), cpu.state_fingerprint());

        for kernel in [
            Arc::new(IncompleteOutput) as Arc<dyn MatVecKernel>,
            Arc::new(DeviceFailure) as Arc<dyn MatVecKernel>,
        ] {
            let mut device_model = QwenDenseCpu::open_with_kernel(&gguf, &config, kernel).unwrap();
            let original_state = device_model.state_fingerprint();
            let reason = device_model
                .prefill_transaction(&prompts)
                .unwrap_err()
                .to_string();
            assert!(
                reason.contains("invalid or incomplete output")
                    || reason.contains("test device readback failure"),
                "{model}: unexpected device failure {reason}"
            );
            assert_eq!(device_model.position(), 0);
            assert_eq!(device_model.root_id(), 0);
            assert_eq!(device_model.state_fingerprint(), original_state);
        }
    }
}

#[test]
#[ignore = "requires both local source-pinned Qwen checkpoints; recurrent proposal/rollback gate"]
fn recurrent_proposals_validate_both_outputs_and_preserve_nonzero_root() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use zerogravity::{
        Error, Result,
        accelerator::{
            GdnRecurrentCompleted, GdnRecurrentExecution, GdnRecurrentRegion, MatVecKernel,
            MatVecRegion, RegionExecution,
        },
        qwen35::{LoadedQwenModel, source_gdn_recurrent_step},
    };
    struct Proposal {
        failure: usize,
        calls: AtomicUsize,
    }
    impl MatVecKernel for Proposal {
        fn try_execute(&self, _: MatVecRegion<'_>) -> Result<RegionExecution> {
            Ok(RegionExecution::Unsupported)
        }
        fn try_gdn_recurrent(
            &self,
            region: GdnRecurrentRegion<'_>,
        ) -> Result<GdnRecurrentExecution> {
            region.validate()?;
            assert!(region.source_identity.is_bound());
            assert!(
                region.state.iter().any(|&x| x != 0.0),
                "test needs trained nonzero state"
            );
            let call = self.calls.fetch_add(1, Ordering::Relaxed);
            let mut state = region.state.to_vec();
            let mut output = vec![0.0; region.q.len()];
            let d = region.width;
            for (h, &coeff) in region.coefficients.iter().enumerate() {
                source_gdn_recurrent_step(
                    &mut state[h * d * d..(h + 1) * d * d],
                    &region.q[h * d..(h + 1) * d],
                    &region.k[h * d..(h + 1) * d],
                    &region.v[h * d..(h + 1) * d],
                    coeff,
                    &mut output[h * d..(h + 1) * d],
                )?;
            }
            // Let an entire token's 18 proposals reach its private draft,
            // then fail the second token without publishing either token.
            if call == 18 {
                match self.failure {
                    1 => {
                        state.pop();
                    }
                    2 => {
                        output.pop();
                    }
                    3 => {
                        state[0] = f32::NAN;
                    }
                    4 => {
                        output[0] = f32::INFINITY;
                    }
                    5 => {
                        return Err(Error::State(
                            "submitted recurrent completion unknown".into(),
                        ));
                    }
                    _ => {}
                }
            }
            Ok(GdnRecurrentExecution::Completed(GdnRecurrentCompleted {
                state,
                output,
            }))
        }
    }
    for name in ["qwen35-0.8b", "qwen35-2b"] {
        let dir = common::workspace_path("target/models").join(name);
        let model =
            LoadedQwenModel::open(&dir.join("model.gguf"), &dir.join("config.json")).unwrap();
        let mut reference = model.new_reference_session().unwrap();
        reference.prefill_transaction(&[11]).unwrap();
        let expected = reference.prefill_transaction(&[353, 17]).unwrap();
        for failure in 0..=5 {
            let mut session = model.new_reference_session().unwrap();
            session.prefill_transaction(&[11]).unwrap();
            let before = (
                session.root_id(),
                session.position(),
                session.state_fingerprint(),
            );
            let sibling = model.new_reference_session().unwrap();
            let sibling_before = sibling.state_fingerprint();
            let kernel = Arc::new(Proposal {
                failure,
                calls: AtomicUsize::new(0),
            });
            session = session.with_kernel(kernel.clone());
            let result = session.prefill_transaction(&[353, 17]);
            if failure == 0 {
                let actual = result.unwrap();
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert_eq!(session.state_fingerprint(), reference.state_fingerprint());
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 36);
                // A prepared proposal cannot publish itself or survive rewind.
                let snapshot = session.snapshot();
                let (_, stale) = session.next_logits(42).unwrap();
                session.restore(&snapshot).unwrap();
                assert!(session.commit(stale).is_err());
            } else {
                assert!(
                    result.is_err(),
                    "{name} incomplete/error proposal accepted: {failure}"
                );
                assert_eq!(
                    (
                        session.root_id(),
                        session.position(),
                        session.state_fingerprint()
                    ),
                    before
                );
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 19);
            }
            assert_eq!(sibling.state_fingerprint(), sibling_before);
        }
    }
}

#[test]
#[ignore = "requires both local source-pinned Qwen checkpoints; GDN L2 rollback gate"]
fn grouped_gdn_l2_completion_failure_preserves_nonzero_root() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use zerogravity::{
        Error, Result,
        accelerator::{GroupedRmsNormRegion, MatVecKernel, MatVecRegion, RegionExecution},
        qwen35::{LoadedQwenModel, source_grouped_rms_normalize},
    };
    struct L2Completion {
        fault: usize,
        calls: AtomicUsize,
    }
    impl MatVecKernel for L2Completion {
        fn try_execute(&self, _: MatVecRegion<'_>) -> Result<RegionExecution> {
            Ok(RegionExecution::Unsupported)
        }
        fn try_grouped_rms_norm(
            &self,
            region: GroupedRmsNormRegion<'_>,
        ) -> Result<RegionExecution> {
            if !region.tensor_name.ends_with(".gdn_qk_l2") {
                return Ok(RegionExecution::Unsupported);
            }
            assert!(region.source_identity.is_bound());
            assert_eq!((region.group_width, region.groups), (128, 32));
            let mut output = source_grouped_rms_normalize(
                region.input,
                region.weights,
                region.groups,
                region.eps,
            )?;
            if self.calls.fetch_add(1, Ordering::Relaxed) == 18 {
                match self.fault {
                    1 => {
                        output.pop();
                    }
                    2 => {
                        output[0] = f32::NAN;
                    }
                    3 => return Err(Error::State("L2 readback completion unknown".into())),
                    _ => {}
                }
            }
            Ok(RegionExecution::Completed(output))
        }
    }
    for name in ["qwen35-0.8b", "qwen35-2b"] {
        let dir = common::workspace_path("target/models").join(name);
        let model =
            LoadedQwenModel::open(&dir.join("model.gguf"), &dir.join("config.json")).unwrap();
        let mut reference = model.new_reference_session().unwrap();
        reference.prefill_transaction(&[11]).unwrap();
        let expected = reference.prefill_transaction(&[353, 17]).unwrap();
        for fault in 0..=3 {
            let mut session = model.new_reference_session().unwrap();
            session.prefill_transaction(&[11]).unwrap();
            let before = (
                session.root_id(),
                session.position(),
                session.state_fingerprint(),
            );
            let sibling = model.new_reference_session().unwrap();
            let sibling_before = sibling.state_fingerprint();
            let kernel = Arc::new(L2Completion {
                fault,
                calls: AtomicUsize::new(0),
            });
            session = session.with_kernel(kernel.clone());
            let result = session.prefill_transaction(&[353, 17]);
            if fault == 0 {
                let actual = result.unwrap();
                assert_eq!(actual.len(), expected.len());
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert_eq!(session.state_fingerprint(), reference.state_fingerprint());
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 36);
            } else {
                assert!(result.is_err(), "{name}: L2 fault {fault} accepted");
                assert_eq!(
                    (
                        session.root_id(),
                        session.position(),
                        session.state_fingerprint()
                    ),
                    before
                );
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 19);
            }
            assert_eq!(sibling.state_fingerprint(), sibling_before);
        }
    }
}

#[test]
#[ignore = "requires both local source-pinned Qwen checkpoints; GDN SiLU rollback gate"]
fn gdn_silu_completion_failure_preserves_nonzero_root() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use zerogravity::{
        Error, Result,
        accelerator::{MatVecKernel, MatVecRegion, RegionExecution, SiluRegion},
        qwen35::LoadedQwenModel,
    };
    struct SiluCompletion {
        fault: usize,
        role: &'static str,
        calls: AtomicUsize,
    }
    impl MatVecKernel for SiluCompletion {
        fn try_execute(&self, _: MatVecRegion<'_>) -> Result<RegionExecution> {
            Ok(RegionExecution::Unsupported)
        }
        fn try_silu(&self, region: SiluRegion<'_>) -> Result<RegionExecution> {
            if !region.operation.ends_with(self.role) {
                return Ok(RegionExecution::Unsupported);
            }
            assert!(region.source_identity.is_bound());
            let mut output: Vec<_> = region
                .input
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let y = zerogravity::cpu::ops::ggml_source_silu(x);
                    region.multiplier.map_or(y, |m| m[i] * y)
                })
                .collect();
            if self.calls.fetch_add(1, Ordering::Relaxed) == 18 {
                match self.fault {
                    1 => {
                        output.pop();
                    }
                    2 => {
                        output[0] = f32::NAN;
                    }
                    3 => return Err(Error::State("SiLU readback completion unknown".into())),
                    _ => {}
                }
            }
            Ok(RegionExecution::Completed(output))
        }
    }
    for name in ["qwen35-0.8b", "qwen35-2b"] {
        let dir = common::workspace_path("target/models").join(name);
        let model =
            LoadedQwenModel::open(&dir.join("model.gguf"), &dir.join("config.json")).unwrap();
        let mut reference = model.new_reference_session().unwrap();
        reference.prefill_transaction(&[11]).unwrap();
        let expected = reference.prefill_transaction(&[353, 17]).unwrap();
        for (role, fault) in [".gdn_conv_silu", ".gdn_output_gate"]
            .into_iter()
            .flat_map(|role| (0..=3).map(move |fault| (role, fault)))
        {
            let mut session = model.new_reference_session().unwrap();
            session.prefill_transaction(&[11]).unwrap();
            let before = (
                session.root_id(),
                session.position(),
                session.state_fingerprint(),
            );
            let sibling = model.new_reference_session().unwrap();
            let sibling_before = sibling.state_fingerprint();
            let kernel = Arc::new(SiluCompletion {
                fault,
                role,
                calls: AtomicUsize::new(0),
            });
            session = session.with_kernel(kernel.clone());
            let result = session.prefill_transaction(&[353, 17]);
            if fault == 0 {
                let actual = result.unwrap();
                assert_eq!(actual.len(), expected.len());
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert_eq!(session.state_fingerprint(), reference.state_fingerprint());
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 36);
            } else {
                assert!(result.is_err(), "{name}: SiLU fault {fault} accepted");
                assert_eq!(
                    (
                        session.root_id(),
                        session.position(),
                        session.state_fingerprint()
                    ),
                    before
                );
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 19);
            }
            assert_eq!(sibling.state_fingerprint(), sibling_before);
        }
    }
}

#[test]
#[ignore = "requires both local source-pinned Qwen checkpoints; GDN coefficient rollback gate"]
fn gdn_coefficients_completion_failure_preserves_nonzero_root() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use zerogravity::{
        Error, Result,
        accelerator::{
            GdnCoefficientExecution, GdnCoefficientRegion, MatVecKernel, MatVecRegion,
            RegionExecution,
        },
        qwen35::{LoadedQwenModel, source_gdn_coefficients},
    };
    struct CoefficientCompletion {
        fault: usize,
        calls: AtomicUsize,
    }
    impl MatVecKernel for CoefficientCompletion {
        fn try_execute(&self, _: MatVecRegion<'_>) -> Result<RegionExecution> {
            Ok(RegionExecution::Unsupported)
        }
        fn try_gdn_coefficients(
            &self,
            region: GdnCoefficientRegion<'_>,
        ) -> Result<GdnCoefficientExecution> {
            if !region.operation.ends_with(".gdn_coefficients") {
                return Ok(GdnCoefficientExecution::Unsupported);
            }
            assert!(region.source_identity.is_bound());
            let mut output = source_gdn_coefficients(region)?;
            if self.calls.fetch_add(1, Ordering::Relaxed) == 18 {
                match self.fault {
                    1 => {
                        output.coefficients.pop();
                    }
                    2 => {
                        output.coefficients[0].gain = f32::NAN;
                    }
                    3 => {
                        return Err(Error::State(
                            "coefficient readback completion unknown".into(),
                        ));
                    }
                    4 => {
                        output.softplus.pop();
                    }
                    5 => {
                        output.gate_raw[0] = f32::NAN;
                    }
                    6 => {
                        output.coefficients[0].beta = f32::NAN;
                    }
                    7 => {
                        output.coefficients[0].scale = f32::NAN;
                    }
                    8 => {
                        output.coefficients[0].scale = 0.25;
                    }
                    _ => {}
                }
            }
            Ok(GdnCoefficientExecution::Completed(output))
        }
    }
    for name in ["qwen35-0.8b", "qwen35-2b"] {
        let dir = common::workspace_path("target/models").join(name);
        let model =
            LoadedQwenModel::open(&dir.join("model.gguf"), &dir.join("config.json")).unwrap();
        let mut reference = model.new_reference_session().unwrap();
        reference.prefill_transaction(&[11]).unwrap();
        let expected = reference.prefill_transaction(&[353, 17]).unwrap();
        for fault in 0..=8 {
            let mut session = model.new_reference_session().unwrap();
            session.prefill_transaction(&[11]).unwrap();
            let before = (
                session.root_id(),
                session.position(),
                session.state_fingerprint(),
            );
            let sibling = model.new_reference_session().unwrap();
            let sibling_before = sibling.state_fingerprint();
            let kernel = Arc::new(CoefficientCompletion {
                fault,
                calls: AtomicUsize::new(0),
            });
            session = session.with_kernel(kernel.clone());
            let result = session.prefill_transaction(&[353, 17]);
            if fault == 0 {
                let actual = result.unwrap();
                assert_eq!(actual.len(), expected.len());
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert_eq!(session.state_fingerprint(), reference.state_fingerprint());
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 36);
            } else {
                assert!(
                    result.is_err(),
                    "{name}: coefficient fault {fault} accepted"
                );
                assert_eq!(
                    (
                        session.root_id(),
                        session.position(),
                        session.state_fingerprint()
                    ),
                    before
                );
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 19);
            }
            assert_eq!(sibling.state_fingerprint(), sibling_before);
        }
    }
}

#[test]
#[ignore = "requires both local source-pinned Qwen checkpoints; RoPE/private KV rollback gate"]
fn rope_kv_proposal_failures_preserve_committed_nonzero_prefix() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use zerogravity::{
        Error, Result,
        accelerator::{MatVecKernel, MatVecRegion, RegionExecution, RopeKvExecution, RopeKvRegion},
        qwen35::{LoadedQwenModel, source_rope_kv},
    };
    struct Proposal {
        fault: usize,
        calls: AtomicUsize,
    }
    impl MatVecKernel for Proposal {
        fn try_execute(&self, _: MatVecRegion<'_>) -> Result<RegionExecution> {
            Ok(RegionExecution::Unsupported)
        }
        fn try_rope_kv(&self, r: RopeKvRegion<'_>) -> Result<RopeKvExecution> {
            assert!(r.source_identity.is_bound());
            assert!(r.position > 0);
            let mut ready = source_rope_kv(r)?;
            if self.calls.fetch_add(1, Ordering::Relaxed) == 6 {
                match self.fault {
                    1 => {
                        ready.query.pop();
                    }
                    2 => {
                        ready.key.pop();
                    }
                    3 => {
                        ready.value.pop();
                    }
                    4 => {
                        ready.query[0] = f32::NAN;
                    }
                    5 => return Err(Error::State("RoPE/KV physical completion unknown".into())),
                    6 => {
                        ready.value[0] = f32::from_bits(ready.value[0].to_bits() ^ 0x80000000);
                    }
                    7 => {
                        ready.query[r.rotate] =
                            f32::from_bits(ready.query[r.rotate].to_bits() ^ 0x80000000);
                    }
                    8 => {
                        ready.key[r.rotate] =
                            f32::from_bits(ready.key[r.rotate].to_bits() ^ 0x80000000);
                    }
                    _ => {}
                }
            }
            Ok(RopeKvExecution::Completed(ready))
        }
    }
    for name in ["qwen35-0.8b", "qwen35-2b"] {
        let dir = common::workspace_path("target/models").join(name);
        let model =
            LoadedQwenModel::open(&dir.join("model.gguf"), &dir.join("config.json")).unwrap();
        let mut reference = model.new_reference_session().unwrap();
        reference.prefill_transaction(&[11]).unwrap();
        let expected = reference.prefill_transaction(&[353, 17]).unwrap();
        for fault in 0..=8 {
            let mut session = model.new_reference_session().unwrap();
            session.prefill_transaction(&[11]).unwrap();
            let before = (
                session.root_id(),
                session.position(),
                session.state_fingerprint(),
            );
            let sibling = model.new_reference_session().unwrap();
            let sibling_before = sibling.state_fingerprint();
            let kernel = Arc::new(Proposal {
                fault,
                calls: AtomicUsize::new(0),
            });
            session = session.with_kernel(kernel.clone());
            let result = session.prefill_transaction(&[353, 17]);
            if fault == 0 {
                let actual = result.unwrap();
                assert_eq!(actual.len(), expected.len());
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert_eq!(session.state_fingerprint(), reference.state_fingerprint());
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 12);
            } else {
                assert!(
                    result.is_err(),
                    "{name} accepted malformed RoPE/KV fault {fault}"
                );
                assert_eq!(
                    (
                        session.root_id(),
                        session.position(),
                        session.state_fingerprint()
                    ),
                    before
                );
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 7);
            }
            assert_eq!(sibling.state_fingerprint(), sibling_before);
        }
    }
}

#[test]
#[ignore = "requires both original locally pinned Qwen3.5 GGUF checkpoints"]
fn attention_qk_failures_preserve_committed_prefix_after_tentative_token() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use zerogravity::{
        Error, Result,
        accelerator::{
            AttentionQkExecution, AttentionQkRegion, MatVecKernel, MatVecRegion, RegionExecution,
        },
        qwen35::{LoadedQwenModel, source_attention_qk},
    };
    struct Proposal {
        fault: usize,
        calls: AtomicUsize,
    }
    impl MatVecKernel for Proposal {
        fn try_execute(&self, _: MatVecRegion<'_>) -> Result<RegionExecution> {
            Ok(RegionExecution::Unsupported)
        }
        fn try_attention_qk(&self, r: AttentionQkRegion<'_>) -> Result<AttentionQkExecution> {
            assert!(r.source_identity.is_bound());
            assert!(r.keys.len() > 1);
            let mut ready = source_attention_qk(r)?;
            if self.calls.fetch_add(1, Ordering::Relaxed) == 6 {
                match self.fault {
                    1 => {
                        ready.dots.pop();
                    }
                    2 => {
                        ready.scores.pop();
                    }
                    3 => {
                        ready.dots[0] = f32::NAN;
                    }
                    4 => {
                        ready.scores[0] = f32::INFINITY;
                    }
                    5 => return Err(Error::State("QK physical completion unknown".into())),
                    6 => {
                        ready.scores[0] = f32::from_bits(ready.scores[0].to_bits() ^ 0x80000000);
                    }
                    _ => {}
                }
            }
            Ok(AttentionQkExecution::Completed(ready))
        }
    }
    for name in ["qwen35-0.8b", "qwen35-2b"] {
        let dir = common::workspace_path("target/models").join(name);
        let model =
            LoadedQwenModel::open(&dir.join("model.gguf"), &dir.join("config.json")).unwrap();
        let mut reference = model.new_reference_session().unwrap();
        reference.prefill_transaction(&[11]).unwrap();
        let expected = reference.prefill_transaction(&[353, 17]).unwrap();
        for fault in 0..=6 {
            let mut session = model.new_reference_session().unwrap();
            session.prefill_transaction(&[11]).unwrap();
            let before = (
                session.root_id(),
                session.position(),
                session.state_fingerprint(),
            );
            let sibling = model.new_reference_session().unwrap();
            let sibling_before = sibling.state_fingerprint();
            let kernel = Arc::new(Proposal {
                fault,
                calls: AtomicUsize::new(0),
            });
            session = session.with_kernel(kernel.clone());
            let result = session.prefill_transaction(&[353, 17]);
            if fault == 0 {
                let actual = result.unwrap();
                assert_eq!(actual.len(), expected.len());
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert_eq!(session.state_fingerprint(), reference.state_fingerprint());
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 12);
            } else {
                assert!(result.is_err(), "{name} accepted QK fault {fault}");
                assert_eq!(
                    (
                        session.root_id(),
                        session.position(),
                        session.state_fingerprint()
                    ),
                    before
                );
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 7);
            }
            assert_eq!(sibling.state_fingerprint(), sibling_before);
        }
    }
}

#[test]
#[ignore = "requires both original locally pinned Qwen3.5 GGUF checkpoints"]
fn attention_softmax_failures_preserve_nonzero_root_after_tentative_token() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use zerogravity::{
        Error, Result,
        accelerator::{
            AttentionSoftmaxExecution, AttentionSoftmaxRegion, MatVecKernel, MatVecRegion,
            RegionExecution,
        },
        qwen35::{LoadedQwenModel, source_attention_softmax},
    };
    struct Proposal {
        fault: usize,
        calls: AtomicUsize,
    }
    impl MatVecKernel for Proposal {
        fn try_execute(&self, _: MatVecRegion<'_>) -> Result<RegionExecution> {
            Ok(RegionExecution::Unsupported)
        }
        fn try_attention_softmax(
            &self,
            r: AttentionSoftmaxRegion<'_>,
        ) -> Result<AttentionSoftmaxExecution> {
            assert!(r.source_identity.is_bound());
            assert!(r.width > 1);
            let mut ready = source_attention_softmax(r)?;
            if self.calls.fetch_add(1, Ordering::Relaxed) == 6 {
                match self.fault {
                    1 => {
                        ready.probabilities.pop();
                    }
                    2 => {
                        ready.exponentials.pop();
                    }
                    3 => {
                        ready.sums.pop();
                    }
                    4 => {
                        ready.reciprocals.pop();
                    }
                    5 => {
                        ready.inverse.pop();
                    }
                    6 => {
                        ready.exponentials[0] = f32::NAN;
                    }
                    7 => return Err(Error::State("softmax physical completion unknown".into())),
                    8 => {
                        ready.inverse[0] *= 0.5;
                    }
                    9 => {
                        ready.probabilities[0] = f32::NAN;
                    }
                    10 => {
                        ready.reciprocals[0] *= 0.5;
                    }
                    11 => {
                        ready.exponentials[0] = -0.0;
                        ready.probabilities[0] = -0.0;
                    }
                    _ => {}
                }
            }
            Ok(AttentionSoftmaxExecution::Completed(ready))
        }
    }
    for name in ["qwen35-0.8b", "qwen35-2b"] {
        let dir = common::workspace_path("target/models").join(name);
        let model =
            LoadedQwenModel::open(&dir.join("model.gguf"), &dir.join("config.json")).unwrap();
        let mut reference = model.new_reference_session().unwrap();
        reference.prefill_transaction(&[11]).unwrap();
        let expected = reference.prefill_transaction(&[353, 17]).unwrap();
        for fault in 0..=11 {
            let mut session = model.new_reference_session().unwrap();
            session.prefill_transaction(&[11]).unwrap();
            let before = (
                session.root_id(),
                session.position(),
                session.state_fingerprint(),
            );
            let sibling = model.new_reference_session().unwrap();
            let sibling_before = sibling.state_fingerprint();
            let kernel = Arc::new(Proposal {
                fault,
                calls: AtomicUsize::new(0),
            });
            session = session.with_kernel(kernel.clone());
            let result = session.prefill_transaction(&[353, 17]);
            if fault == 0 {
                let actual = result.unwrap();
                assert_eq!(actual.len(), expected.len());
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert_eq!(session.state_fingerprint(), reference.state_fingerprint());
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 12);
            } else {
                assert!(result.is_err(), "{name} accepted softmax fault {fault}");
                assert_eq!(
                    (
                        session.root_id(),
                        session.position(),
                        session.state_fingerprint()
                    ),
                    before
                );
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 7);
            }
            assert_eq!(sibling.state_fingerprint(), sibling_before);
        }
    }
}

#[test]
#[ignore = "requires both original locally pinned Qwen3.5 GGUF checkpoints"]
fn attention_value_failures_preserve_nonzero_root_after_tentative_token() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use zerogravity::{
        Error, Result,
        accelerator::{AttentionValueRegion, MatVecKernel, MatVecRegion, RegionExecution},
        qwen35::{LoadedQwenModel, source_attention_value},
    };
    struct Proposal {
        fault: usize,
        calls: AtomicUsize,
    }
    impl MatVecKernel for Proposal {
        fn try_execute(&self, _: MatVecRegion<'_>) -> Result<RegionExecution> {
            Ok(RegionExecution::Unsupported)
        }
        fn try_attention_value(&self, r: AttentionValueRegion<'_>) -> Result<RegionExecution> {
            assert!(r.source_identity.is_bound());
            assert!(r.values.len() > 1);
            let mut values = source_attention_value(r)?;
            if self.calls.fetch_add(1, Ordering::Relaxed) == 6 {
                match self.fault {
                    1 => {
                        values.pop();
                    }
                    2 => {
                        values.push(0.0);
                    }
                    3 => {
                        values[0] = f32::NAN;
                    }
                    4 => {
                        values[0] = f32::INFINITY;
                    }
                    5 => {
                        return Err(Error::State("value physical completion unknown".into()));
                    }
                    _ => {}
                }
            }
            Ok(RegionExecution::Completed(values))
        }
    }
    for name in ["qwen35-0.8b", "qwen35-2b"] {
        let dir = common::workspace_path("target/models").join(name);
        let model =
            LoadedQwenModel::open(&dir.join("model.gguf"), &dir.join("config.json")).unwrap();
        let mut reference = model.new_reference_session().unwrap();
        reference.prefill_transaction(&[11]).unwrap();
        let expected = reference.prefill_transaction(&[353, 17]).unwrap();
        for fault in 0..=5 {
            let mut session = model.new_reference_session().unwrap();
            session.prefill_transaction(&[11]).unwrap();
            let before = (
                session.root_id(),
                session.position(),
                session.state_fingerprint(),
            );
            let sibling = model.new_reference_session().unwrap();
            let sibling_before = sibling.state_fingerprint();
            let kernel = Arc::new(Proposal {
                fault,
                calls: AtomicUsize::new(0),
            });
            session = session.with_kernel(kernel.clone());
            let result = session.prefill_transaction(&[353, 17]);
            if fault == 0 {
                let actual = result.unwrap();
                assert_eq!(actual.len(), expected.len());
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert_eq!(session.state_fingerprint(), reference.state_fingerprint());
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 12);
            } else {
                assert!(result.is_err(), "{name} accepted value fault {fault}");
                assert_eq!(
                    (
                        session.root_id(),
                        session.position(),
                        session.state_fingerprint()
                    ),
                    before
                );
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 7);
            }
            assert_eq!(sibling.state_fingerprint(), sibling_before);
        }
    }
}

#[test]
#[ignore = "requires both original locally pinned Qwen3.5 GGUF checkpoints"]
fn remaining_operator_proposals_preserve_nonzero_root_on_failure() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use zerogravity::{
        Error, Result,
        accelerator::{
            BinaryRegion, EmbeddingRegion, MatVecKernel, MatVecRegion, RegionExecution, SiluRegion,
        },
        cpu::ops::ggml_source_silu,
        cpu::source::source_reference_embedding,
        qwen35::{LoadedQwenModel, source_binary},
    };
    struct Proposal {
        kind: usize,
        fault: usize,
        calls: AtomicUsize,
    }
    impl Proposal {
        fn output(&self, mut values: Vec<f32>) -> Result<RegionExecution> {
            if self.calls.fetch_add(1, Ordering::Relaxed) == 1 {
                match self.fault {
                    1 => {
                        values.pop();
                    }
                    2 => {
                        values[0] = f32::NAN;
                    }
                    3 => return Err(Error::State("remaining physical completion unknown".into())),
                    _ => {}
                }
            }
            Ok(RegionExecution::Completed(values))
        }
    }
    impl MatVecKernel for Proposal {
        fn try_execute(&self, _: MatVecRegion<'_>) -> Result<RegionExecution> {
            Ok(RegionExecution::Unsupported)
        }
        fn try_embedding(&self, r: EmbeddingRegion<'_>) -> Result<RegionExecution> {
            if self.kind != 0 {
                return Ok(RegionExecution::Unsupported);
            }
            self.output(source_reference_embedding(r)?)
        }
        fn try_binary(&self, r: BinaryRegion<'_>) -> Result<RegionExecution> {
            if (self.kind == 1 && r.operation == "blk.0.attn_residual")
                || (self.kind == 2 && r.operation == "blk.3.attn_gate")
            {
                self.output(source_binary(r)?)
            } else {
                Ok(RegionExecution::Unsupported)
            }
        }
        fn try_silu(&self, r: SiluRegion<'_>) -> Result<RegionExecution> {
            if self.kind != 3 || r.operation != "blk.0.ffn_silu" {
                return Ok(RegionExecution::Unsupported);
            }
            r.validate()?;
            let m = r.multiplier.unwrap();
            self.output(
                r.input
                    .iter()
                    .zip(m)
                    .map(|(&a, &b)| ggml_source_silu(a) * b)
                    .collect(),
            )
        }
    }
    for name in ["qwen35-0.8b", "qwen35-2b"] {
        let dir = common::workspace_path("target/models").join(name);
        let model =
            LoadedQwenModel::open(&dir.join("model.gguf"), &dir.join("config.json")).unwrap();
        let mut reference = model.new_reference_session().unwrap();
        reference.prefill_transaction(&[11]).unwrap();
        let expected = reference.prefill_transaction(&[353, 17]).unwrap();
        for kind in 0..4 {
            for fault in 0..4 {
                let mut session = model.new_reference_session().unwrap();
                session.prefill_transaction(&[11]).unwrap();
                let before = (
                    session.root_id(),
                    session.position(),
                    session.state_fingerprint(),
                );
                let sibling = model.new_reference_session().unwrap();
                let sibling_before = sibling.state_fingerprint();
                let kernel = Arc::new(Proposal {
                    kind,
                    fault,
                    calls: AtomicUsize::new(0),
                });
                session = session.with_kernel(kernel.clone());
                let result = session.prefill_transaction(&[353, 17]);
                if fault == 0 {
                    let actual = result.unwrap();
                    assert_eq!(actual.len(), expected.len());
                    assert!(
                        actual
                            .iter()
                            .zip(&expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                    assert_eq!(session.state_fingerprint(), reference.state_fingerprint());
                } else {
                    assert!(result.is_err(), "{name} kind{kind} fault{fault}");
                    assert_eq!(
                        (
                            session.root_id(),
                            session.position(),
                            session.state_fingerprint()
                        ),
                        before
                    );
                }
                assert_eq!(kernel.calls.load(Ordering::Relaxed), 2);
                assert_eq!(sibling.state_fingerprint(), sibling_before);
            }
        }
    }
}
