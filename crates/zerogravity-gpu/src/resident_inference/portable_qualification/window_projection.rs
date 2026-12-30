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
    run(Check::Session)
}

#[test]
#[ignore = "release X2 gfx1151; Qwen4 Q4 and independent same-file Haswell logits"]
fn physical_hip_projected_profiles() -> Result<()> {
    run(Check::Profiles)
}

#[test]
#[ignore = "release X2; extend a private Qwen4 GGUF CPU vector prefix"]
fn physical_hip_vector_prefix() -> Result<()> {
    run(Check::Prefix)
}

#[test]
#[ignore = "release X2 gfx1151; continue a verified CPU vector prefix across sparse selection"]
fn physical_hip_projected_sparse_session() -> Result<()> {
    run(Check::Sparse)
}

#[cfg(feature = "hardware-abort-probe")]
#[test]
#[ignore = "release X2 gfx1151; real interrupted dispatch in a fresh isolated process"]
fn physical_hip_projected_unknown() -> Result<()> {
    run(Check::Interrupt(Fault::Projection))
}

#[cfg(feature = "hardware-abort-probe")]
#[test]
#[ignore = "release X2 gfx1151; interrupted single-row SwiGLU flight in a fresh process"]
fn physical_hip_swiglu_unknown() -> Result<()> {
    run(Check::Interrupt(Fault::SwiGlu))
}

#[cfg(feature = "hardware-abort-probe")]
#[test]
#[ignore = "release X2 gfx1151; interrupted recurrent state write in a fresh process"]
fn physical_hip_recurrent_unknown() -> Result<()> {
    run(Check::Interrupt(Fault::Recurrence))
}

#[cfg(feature = "hardware-abort-probe")]
#[test]
#[ignore = "release X2 gfx1151; interrupted causal convolution write in a fresh process"]
fn physical_hip_convolution_unknown() -> Result<()> {
    run(Check::Interrupt(Fault::Convolution))
}

#[cfg(feature = "hardware-abort-probe")]
#[test]
#[ignore = "release X2 gfx1151; interrupted KV append in a fresh process"]
fn physical_hip_kv_unknown() -> Result<()> {
    run(Check::Interrupt(Fault::Kv))
}

#[test]
#[ignore = "release X2 gfx1151; n-grams, routing, expert SwiGLU and mapped attention through 16K"]
fn physical_hip_projected_operators() -> Result<()> {
    run(Check::Operators)
}

#[cfg(feature = "hardware-abort-probe")]
#[test]
#[ignore = "release X2 gfx1151; interrupted pooled state write in a fresh process"]
fn physical_hip_pool_unknown() -> Result<()> {
    run(Check::Interrupt(Fault::Pool))
}

#[test]
#[ignore = "release X2 gfx1151; approved Qwen4 GGUF indexer across the sparse boundary"]
fn physical_hip_projected_selector() -> Result<()> {
    run(Check::Selector)
}

enum Check {
    Session,
    Profiles,
    Prefix,
    Sparse,
    Selector,
    Operators,
    #[cfg(feature = "hardware-abort-probe")]
    Interrupt(Fault),
}

#[cfg(feature = "hardware-abort-probe")]
#[derive(Clone, Copy)]
enum Fault {
    Pool,
    Kv,
    Convolution,
    Projection,
    SwiGlu,
    Recurrence,
}

fn run(check: Check) -> Result<()> {
    if cfg!(debug_assertions) {
        return Err(Error::Unsupported(
            "release-only physical comparison".into(),
        ));
    }
    assert!(matches!(
        std::env::var("ZG_NATIVE_GPU_ISOLATION").as_deref(),
        Ok("unshare-user-network" | "bubblewrap-child-network-namespace")
    ));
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
    if matches!(check, Check::Prefix) {
        sparse_session(&native, None, &cancel)?;
        drop(native);
        assert_eq!(host_bytes()?, baseline);
        return Ok(());
    }
    let device = Backend::Hip.device();
    Backend::Hip.validate(&device)?;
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
    let kv = 2
        * 512
        * (config.layer_types.len() - layers)
        * (config.num_key_value_heads * config.head_dim) as usize;
    let pools = (config.layer_types.len() - layers)
        * config.indexer_head_dim as usize
        * ((512 / config.indexer_compress_ratio as usize).max(1) + 3);
    let state_bytes = size_of::<f32>()
        * (3 * (layers * (matrix + convolution) as usize + ple as usize) + kv + pools);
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
    if matches!(check, Check::Operators) {
        ngram_rows(&projector, &cancel)?;
        ranked_rows(&projector, &cancel)?;
        expert_swiglu(&projector, &prompt.ids()[..4], &cancel)?;
        mapped_attention(&projector, &cancel)?;
        assert!(!arbiter.snapshot(&key)?.fenced);
    } else if matches!(check, Check::Profiles) {
        compare_profiles(&native, &projector, &cancel)?;
    } else if matches!(check, Check::Sparse) {
        sparse_session(&native, Some(&projector), &cancel)?;
    } else if matches!(check, Check::Selector) {
        pooled_selection(model, &projector, prompt.ids(), &cancel)?;
        assert!(!arbiter.snapshot(&key)?.fenced);
    } else {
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
            "Live state banks: {state_bytes} device bytes per session; two admitted, third refused"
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
            if let Check::Interrupt(fault) = check {
                let mut sibling = model.projected_session(512, &projector, &cancel)?;
                let initial = sibling.binding();
                let held = host_bytes()?;
                let (hook, expected) = match fault {
                    Fault::Pool => (&projector.interrupt_pool, "interrupted pooled append"),
                    Fault::Kv => (&projector.interrupt_kv, "interrupted KV append"),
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
                    Fault::SwiGlu => (&projector.interrupt_swiglu, "interrupted SwiGLU dispatch"),
                };
                let probe = if matches!(fault, Fault::SwiGlu) {
                    &ids[..1]
                } else {
                    ids
                };
                hook.store(true, Ordering::Release);
                let error = sibling
                    .prepare(probe, &cancel)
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
                for hook in [&projector.cancel_recurrence, &projector.cancel_swiglu] {
                    hook.store(true, Ordering::Release);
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
        assert!(matches!(check, Check::Session));
    }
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

// Each CPU invocation appends the last part of the specified history. The
// projected invocation imports the complete history, never a GGML prefix.
fn sparse_session(
    native: &NativeTokenizer<'_>,
    projector: Option<&HipWindowProjector>,
    cancel: &AtomicBool,
) -> Result<()> {
    use std::path::PathBuf;
    use zerogravity_model_qwen35::qwen4::CpuPrefix;

    let model = native.model();
    let c = model.config();
    let ratio = c.indexer_compress_ratio as usize;
    let first_sparse = (c.indexer_budget as usize / ratio + 1) * ratio;
    let capacity = first_sparse + ratio;
    let prefix = PathBuf::from(std::env::var_os("ZEROGRAVITY_TEST_VECTOR_PREFIX").unwrap());
    let prompt =
        std::fs::read_to_string(std::env::var_os("ZEROGRAVITY_TEST_VECTOR_PROMPT").unwrap())
            .unwrap();
    let encoded = native.encode(&prompt)?;
    let ids = encoded.ids();
    assert!(ids.len() >= capacity);
    let mut end = 0;
    let mut history = Vec::new();
    for bound in std::env::var("ZEROGRAVITY_TEST_VECTOR_ENDS")
        .unwrap()
        .split(',')
    {
        let next = bound.parse::<usize>().unwrap();
        assert!((end + 1..first_sparse).contains(&next));
        history.push(&ids[end..next]);
        end = next;
    }
    let Some(projector) = projector else {
        let chunk = history.pop().unwrap();
        let mut cpu = if history.is_empty() {
            assert!(!prefix.exists());
            CpuPrefix::start_vector(model, capacity, cancel)?
        } else {
            CpuPrefix::restore_vector(model, capacity, &prefix, &history, cancel)?
        };
        let base = cpu.extend(chunk, false, cancel, |_| Ok(()))?;
        assert_eq!(base.frontier() as usize, end);
        cpu.save(&prefix, cancel)?;
        eprintln!("Vector prefix committed and saved through {end}");
        return Ok(());
    };
    assert_eq!(end + 1, first_sparse);
    let restore = || CpuPrefix::restore_vector(model, capacity, &prefix, &history, cancel);
    let mut cpu = restore()?.into_session();
    let saved = restore()?;
    let base = saved.session().binding();
    let mut gpu = saved.into_projected(projector, cancel)?;
    assert_eq!(gpu.binding(), base);
    assert!(gpu.same_committed_state(&cpu)?);
    eprintln!("All committed domains matched after import at {end}");
    // Finish the partial group with different input, then abandon that bank.
    let alternate = (ids[end] + 1) % c.vocab_size as u32;
    let discard = gpu.prepare(&[alternate], cancel)?;
    cancel.store(true, Ordering::Release);
    assert!(discard.commit().is_err());
    cancel.store(false, Ordering::Release);
    assert_eq!(gpu.binding(), base);
    assert!(gpu.same_committed_state(&cpu)?);
    let mut token = ids[end];
    for position in first_sparse..=first_sparse + 1 {
        let control = cpu.prepare(&[token], cancel)?;
        let attempt = gpu.prepare(&[token], cancel)?;
        let logits = control.logits().unwrap();
        assert_eq!(logits.len(), c.vocab_size as usize);
        exact_words(logits, attempt.logits().unwrap(), "sparse continuation")?;
        token = greedy_finite(logits)?.0;
        assert_eq!(control.commit()?.frontier() as usize, position);
        assert_eq!(attempt.commit()?.frontier() as usize, position);
        assert!(gpu.same_committed_state(&cpu)?);
        eprintln!("Sparse CPU/HIP logits and state exact at {position}, next={token}");
    }
    Ok(())
}

// Reproduce the short peer from the mixed HTTP queue. Compare only like
// arithmetic and let each profile feed back its own first decision.
fn compare_profiles(
    native: &NativeTokenizer<'_>,
    projector: &HipWindowProjector,
    cancel: &AtomicBool,
) -> Result<()> {
    let prompt = native.encode(" 1 ")?;
    let ids = std::env::var("ZG_LLAMA_PROMPT_IDS")
        .unwrap()
        .split(',')
        .map(|s| s.parse::<u32>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(prompt.ids(), ids);
    assert_eq!(ids.len(), 3);
    let model = native.model();
    let width = model.config().vocab_size as usize;
    let _workspace = model.source().reserve_workspace(3 * width * 4)?;
    let bytes = std::fs::read(std::env::var_os("ZG_LLAMA_LOGITS").unwrap()).unwrap();
    assert_eq!(bytes.len(), 2 * width * 4);
    let mut matrix = model.ggml_session(512, cancel)?;
    let mut feedback = [0];
    for (step, row) in bytes.chunks_exact(width * 4).enumerate() {
        let input = if step == 0 { prompt.ids() } else { &feedback };
        let attempt = matrix.prepare(input, cancel)?;
        let expected: Vec<_> = row
            .as_chunks()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let logits = attempt.logits().unwrap();
        exact_words(&expected, logits, "Haswell GGML")?;
        feedback[0] = greedy_finite(logits)?.0;
        assert_eq!(
            native.token_bytes(feedback[0])?,
            if step == 0 { b"2" } else { b" " }
        );
        attempt.commit()?;
    }
    drop(matrix);
    let mut reference = model.session(512, cancel)?;
    let mut projected = model.projected_session(512, projector, cancel)?;
    for step in 0..2 {
        let input = if step == 0 { prompt.ids() } else { &feedback };
        let cpu = reference.prepare(input, cancel)?;
        let gpu = projected.prepare(input, cancel)?;
        let logits = cpu.logits().unwrap();
        assert_eq!(logits.len(), width);
        exact_words(logits, gpu.logits().unwrap(), "vector vs HIP")?;
        feedback[0] = greedy_finite(logits)?.0;
        assert_eq!(
            native.token_bytes(feedback[0])?,
            if step == 0 { b"1" } else { b" " }
        );
        if step == 0 {
            for digit in ["1", "2"] {
                let encoded = native.encode(digit)?;
                let &[id] = encoded.ids() else {
                    panic!("digit must be one token")
                };
                let at = id as usize;
                let ggml = f32::from_le_bytes(bytes[4 * at..4 * at + 4].try_into().unwrap());
                eprintln!("digit {digit} ({id}): GGML={ggml} vector={}", logits[at]);
            }
        }
        assert_eq!(gpu.commit()?.frontier(), cpu.commit()?.frontier());
        assert!(projected.same_committed_state(&reference)?);
    }
    Ok(())
}

// Rank probabilities, not logits. The losing weights all underflow to
// zero: increasing raw logits would incorrectly choose the highest IDs.
fn ranked_rows(projector: &HipWindowProjector, cancel: &AtomicBool) -> Result<()> {
    let logits = [
        0., -151., -150., -149., -148., -147., -146., -145., -144., 2., 2., -170., -160., -150.,
        -140., -130., -120., 2.,
    ];
    for vector in [false, true] {
        let mut choices = [[f32::NAN; 2]; 8];
        let mut select = |width| {
            projector.transform(
                WindowTransform::SoftmaxTopK {
                    width,
                    k: 4,
                    vector,
                    logits: &logits,
                    choices: &mut choices,
                },
                cancel,
            )
        };
        assert!(select(3).is_err());
        select(9)?;
        let third = 1.0f32 / 3.;
        assert_eq!(
            choices,
            [
                [0., 1.],
                [1., 0.],
                [2., 0.],
                [3., 0.],
                [0., third],
                [1., third],
                [8., third],
                [2., 0.]
            ]
        );
        let mut ranks = [[f32::NAN; 2]; 8];
        projector.transform(
            WindowTransform::SoftmaxTopK {
                width: 8,
                k: 8,
                vector,
                logits: &[0., -17., -17., -17., -17., -17., -17., -17.],
                choices: &mut ranks,
            },
            cancel,
        )?;
        // Sequential first-lane accumulation rounds all seven addends away.
        assert_eq!(ranks[0][1] < 1., vector);
    }
    // Changing the reduction order loses the small addend or shared row.
    let mut output = [f32::NAN; 2];
    projector.transform(
        WindowTransform::RankedSum {
            width: 1,
            ranks: 3,
            rows: &[1e30, -1e30, 4., 1e30, 4., -1e30],
            weights: &[0.25, 0.25, 0.5, 0.25, 0.5, 0.25],
            shared: &[2., -2.],
            gate: &[0., 0.],
            output: &mut output,
        },
        cancel,
    )?;
    exact_words(&[3., -1.], &output, "ranked then shared")
}

// Real embeddings, one shared expert and one nonzero routed plane.
// Compare the full-tile flight with separate HIP projections and SiLU.
fn expert_swiglu(
    projector: &HipWindowProjector,
    tokens: &[u32],
    cancel: &AtomicBool,
) -> Result<()> {
    use zerogravity_core::accelerator::program::MatrixAxes;

    let source = projector.source();
    let gguf = source.gguf_architecture().is_some();
    let merged = !gguf || source.tensor_info("blk.0.ffn_gate_up_exps.weight").is_ok();
    let n = tokens.len();
    let _workspace = source.reserve_workspace(n * (64 << 10))?;
    let activate = |mut gate: Vec<f32>, up: Option<Vec<f32>>| -> Result<_> {
        let up = up.unwrap_or_else(|| {
            // Original merged experts interleave gate and up per token.
            let width = gate.len() / (2 * n);
            let mut up = Vec::with_capacity(n * width);
            for row in 0..n {
                let at = row * 2 * width;
                up.extend_from_slice(&gate[at + width..at + 2 * width]);
                gate.copy_within(at..at + width, row * width);
            }
            gate.truncate(n * width);
            up
        });
        projector.transform(
            WindowTransform::Silu {
                values: &mut gate,
                multiplier: Some(&up),
                vector: gguf,
            },
            cancel,
        )?;
        Ok(gate)
    };
    let ids = tokens.iter().map(|&id| id as usize);
    if gguf {
        let embed = source.gguf_lookup("token_embd.weight")?;
        let row = source.gather_lookup(&embed, n, ids, cancel)?;
        let input = row.values();
        let shared = |role: &str| source.gguf_projection(&format!("blk.0.ffn_{role}_shexp.weight"));
        let routed = |role: &str| {
            source
                .gguf_experts(&format!("blk.0.ffn_{role}_exps.weight"))?
                .select(1)
        };
        let (gate, up) = if merged {
            (routed("gate_up")?, None)
        } else {
            (routed("gate")?, Some(routed("up")?))
        };
        let shared = (shared("gate")?, Some(shared("up")?), shared("down")?);
        let routed = (gate, up, routed("down")?);
        for (label, (gate, up, down)) in [("shared", shared), ("routed", routed)] {
            let actual = projector
                .try_swiglu_gguf(&gate, up.as_ref(), &down, input, cancel)?
                .unwrap_or_else(|| panic!("{label} GGUF SwiGLU declined"));
            let project = |p| projector.project_gguf(p, input, cancel);
            let gates = project(&gate)?;
            if label == "shared" {
                // Only the last row exceeds the interval. Refuse the flight
                // without poisoning the next submission.
                let last = &gates[gates.len() - gate.rows()..];
                let scale = 320. / last.iter().map(|x| x.abs()).fold(0., f32::max);
                let mut large = input.to_vec();
                for x in &mut large[input.len() - gate.columns()..] {
                    *x *= scale;
                }
                assert!(matches!(
                    projector.try_swiglu_gguf(&gate, up.as_ref(), &down, &large, cancel),
                    Err(Error::Unsupported(s)) if s.contains("SiLU outside")
                ));
            }
            let hidden = activate(gates, up.as_ref().map(project).transpose()?)?;
            let expected = projector.project_gguf(&down, &hidden, cancel)?;
            exact_words(&expected, &actual, label)?;
        }
    } else {
        let embed = source.matrix(
            "model.language_model.embed_tokens.weight",
            MatrixAxes::OutputInput,
        )?;
        let row = source.gather_rows(&embed, n, ids, cancel)?;
        let input = row.values();
        let mlp = "model.language_model.layers.0.mlp";
        let shared = |role: &str| {
            source.matrix(
                &format!("{mlp}.shared_expert.{role}_proj.weight"),
                MatrixAxes::OutputInput,
            )
        };
        let routed = |role: &str| source.expert_matrix(&format!("{mlp}.experts.{role}_proj"), 1);
        let shared = (shared("gate")?, Some(shared("up")?), shared("down")?);
        let routed = (routed("gate_up")?, None, routed("down")?);
        for (label, (gate, up, down)) in [("shared", shared), ("routed", routed)] {
            let actual = projector
                .try_swiglu_original(&gate, up.as_ref(), &down, input, cancel)?
                .unwrap_or_else(|| panic!("{label} original SwiGLU declined"));
            let project = |p| projector.project_original(p, input, cancel);
            let hidden = activate(project(&gate)?, up.as_ref().map(project).transpose()?)?;
            let expected = projector.project_original(&down, &hidden, cancel)?;
            exact_words(&expected, &actual, label)?;
        }
    }
    eprintln!(
        "Shared and routed (merged={merged}, rows={n}) full-tile SwiGLU matched separate HIP ops"
    );
    Ok(())
}

fn ngram_rows(projector: &HipWindowProjector, cancel: &AtomicBool) -> Result<()> {
    use zerogravity_core::accelerator::NgramRows;
    let eos = 248044;
    let tokens = [248319, eos, 29, 42, eos, eos, 0, 361, 26003];
    let multipliers = [23703573157769, 20109073645365, 8052911324071];
    // Include addresses whose bit patterns are nonfinite as FP32.
    let heads = [
        (0, 10000019),
        (10000019, 10000079),
        (20000098, 10000103),
        (0xffc00000, 193),
    ];
    let mut previous = [eos; 2];
    for chunk in tokens.chunks(3) {
        let mut output = [0; 12];
        projector.ngram(
            NgramRows {
                tokens: chunk,
                previous,
                eos,
                multipliers,
                heads: &heads,
                addresses: &mut output,
            },
            cancel,
        )?;
        for (&token, rows) in chunk.iter().zip(output.chunks_exact(4)) {
            let bigram =
                (u64::from(token) * multipliers[0]) ^ (u64::from(previous[0]) * multipliers[1]);
            let trigram = bigram ^ (u64::from(previous[1]) * multipliers[2]);
            for ((&row, (offset, modulus)), key) in rows
                .iter()
                .zip(heads)
                .zip([bigram, bigram, trigram, trigram])
            {
                assert_eq!(u64::from(row), offset + key % modulus);
            }
            previous = if token == eos {
                [eos; 2]
            } else {
                [token, previous[0]]
            };
        }
    }
    let mut output = [11; 2];
    assert!(
        projector
            .ngram(
                NgramRows {
                    tokens: &tokens[..1],
                    previous,
                    eos,
                    multipliers,
                    heads: &[(0, 1), (1, 0)],
                    addresses: &mut output
                },
                cancel
            )
            .is_err()
    );
    assert_eq!(output, [11; 2]);
    eprintln!("Integer n-gram rows matched across EOS and chunk boundaries");
    Ok(())
}

fn mapped_attention(projector: &HipWindowProjector, cancel: &AtomicBool) -> Result<()> {
    use zerogravity_core::{
        accelerator::{
            AttentionQkRegion, AttentionSoftmaxRegion, AttentionValueRegion, KvBankGeometry,
            KvQuery,
        },
        session_root::SessionAuthority,
    };
    use zerogravity_cpu::ops::{self, GgmlBatch};

    let source = projector.source();
    let source_identity = source.source_identity();
    let authority = SessionAuthority::new(source_identity)?;
    let base = authority.binding();
    let (capacity, heads, kv_heads, width) = (16_384, 4, 2, 256);
    let shape = KvBankGeometry {
        capacity,
        heads,
        kv_heads,
        width,
    };
    let mut bank = projector.kv_bank(base, shape, cancel)?;
    assert!(
        bank.begin(&SessionAuthority::new(source_identity)?)
            .is_err()
    );
    bank.begin(&authority)?;

    // Overlapping immutable input windows (~2 MiB), row views and CPU score planes.
    let _workspace = source.reserve_workspace(8 << 20)?;
    let mut seed = 17u32;
    let mut samples = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                seed as i32 as f32 / 2_147_483_648.
            })
            .collect::<Vec<_>>()
    };
    let query = samples(heads * width);
    let scale = (width as f32).sqrt().recip();
    const STRIDE: usize = 16;
    let span = |p: usize| p * STRIDE..p * STRIDE + kv_heads * width;
    let keys = samples(span(capacity - 1).end);
    let mut values = samples(keys.len());
    // Negative underflows retain -0 across interior holes; terminal padding adds +0.
    for v in values.iter_mut().step_by(STRIDE) {
        *v = -f32::from_bits(1);
    }

    // Visible prefix and omitted four-row group starts. Incomplete tails stay visible.
    let cases: &[(usize, &[usize])] = &[
        (31, &[]),
        (32, &[]),
        (33, &[]),
        (2051, &[]),
        (2052, &[1784]),
        (2052, &[2048]),
        (2053, &[2048]),
        (2054, &[1148]),
        (2055, &[620]),
        (2056, &[700, 1888]),
        (2056, &[700, 2052]),
        // No alignment padding to hide an erroneous +0 in the last interior gap.
        (2080, &[416, 2048, 2052, 2056, 2060, 2064, 2068, 2072]),
        // Keep the last group visible, with holes on both sides of 8K.
        (capacity, &[28, 4092, 8192, 12_284, 16_376]),
    ];
    for &(visible, omitted) in cases {
        for p in bank.frontier()..visible {
            bank.append(&keys[span(p)], &values[span(p)], cancel)
                .inspect_err(|e| eprintln!("mapped attention append position={p}: {e}"))?;
        }
        assert_eq!(bank.frontier(), visible);
        let mut selected = Vec::with_capacity(visible);
        selected.extend((0..visible).filter(|&p| !omitted.contains(&(p / 4 * 4))));
        let k: Vec<_> = selected.iter().map(|&p| &keys[span(p)]).collect();
        let v: Vec<_> = selected.iter().map(|&p| &values[span(p)]).collect();
        let scores = ops::source_attention_qk(AttentionQkRegion {
            source_identity,
            operation: "attn_qk",
            query: &query,
            keys: &k,
            head_width: width,
            query_heads: heads,
            kv_heads,
            scale,
        })?
        .scores;
        let softmax = AttentionSoftmaxRegion {
            source_identity,
            operation: "attn_softmax",
            scores: &scores,
            heads,
            width: selected.len(),
        };
        // Empty means dense. Compact sparse queries still address absolute KV rows.
        let positions: &[usize] = if omitted.is_empty() { &[] } else { &selected };
        for preserve_lanes in [false, true] {
            let mapped = preserve_lanes && !positions.is_empty();
            let (weights, extent) = if mapped {
                (
                    ops::source_attention_softmax_at(softmax, positions)?,
                    visible,
                )
            } else {
                (ops::source_attention_softmax(softmax)?, selected.len())
            };
            let pv = AttentionValueRegion {
                source_identity,
                operation: "attn_value",
                probabilities: &weights.probabilities,
                values: &v,
                head_width: width,
                query_heads: heads,
                kv_heads,
                padded_tokens: extent.next_multiple_of(32),
            };
            let expected = if mapped {
                GgmlBatch::Reference.attention_value_at(pv, positions)?
            } else {
                GgmlBatch::Reference.attention_value(pv)?
            };
            let label = format!(
                "mapped attention visible={visible} omitted={omitted:?} preserve_lanes={preserve_lanes}"
            );
            let mut out = vec![f32::NAN; query.len()];
            bank.attend(
                KvQuery {
                    query: &query,
                    positions,
                    preserve_lanes,
                    scale,
                },
                &mut out,
                cancel,
            )
            .inspect_err(|e| eprintln!("{label}: {e}"))?;
            exact_words(&expected, &out, &label)?;
        }
    }
    eprintln!(
        "Mapped attention: {} masks exact in compact and preserved modes through {capacity}",
        cases.len()
    );
    Ok(())
}

// Real GGUF indexer projections on source embedding rows, not hidden states
// from a long traversal. Feed one zero row to force a tie at the cutoff.
fn pooled_selection(
    model: &zerogravity_model_qwen35::qwen4::TextSource,
    projector: &HipWindowProjector,
    ids: &[u32],
    cancel: &AtomicBool,
) -> Result<()> {
    use zerogravity_core::{
        accelerator::{PoolGeometry, PoolRow},
        session_root::SessionAuthority,
    };
    let c = model.config();
    let source = model.source();
    assert!(source.gguf_architecture().is_some());
    let layer = c
        .layer_types
        .iter()
        .position(|&l| l == zerogravity_model_qwen35::qwen4::LayerType::FullAttention)
        .unwrap();
    let ratio = c.indexer_compress_ratio as usize;
    let heads = c.indexer_n_heads as usize;
    let width = c.indexer_head_dim as usize;
    let limit = c.indexer_budget as usize / ratio;
    let (rotate, theta_scale) = c.rotary();
    let capacity = 2060;
    assert_eq!((limit + 1) * ratio, 2052);
    let mut authority = SessionAuthority::new(source.source_identity())?;
    let shape = PoolGeometry {
        capacity,
        width,
        heads,
        ratio,
        rotate,
        theta_scale,
        eps: c.rms_norm_eps,
        scale: (width as f32).sqrt().recip(),
    };
    let mut bank = projector.pool_bank(authority.binding(), shape, cancel)?;
    let mut index = model.indexer(layer, capacity, cancel)?;
    let _workspace = source.reserve_workspace(2 << 20)?;
    let embed = source.gguf_lookup("token_embd.weight")?;
    let rows = source.gather_lookup(&embed, ids.len(), ids.iter().map(|&t| t as usize), cancel)?;
    let hidden = c.hidden_size as usize;
    let mut inputs = rows.values().to_vec();
    inputs.resize((ids.len() + 1) * hidden, 0.);
    let name = |role: &str| format!("blk.{layer}.indexer.{role}.weight");
    let projection =
        |role| projector.project_gguf(&source.gguf_projection(&name(role))?, &inputs, cancel);
    let gamma = |role| {
        let p = source.parameter(&name(role))?;
        let w = source.read_complete_parameter(&p, Some(cancel))?;
        zerogravity_artifacts::codecs::dequantize(p.tensor().kind, w.as_slice(), p.elements())
    };
    let keys = projection("k_proj")?;
    let queries = projection("q_proj")?;
    let key_gamma = gamma("k_norm")?;
    let query_gamma = gamma("q_norm")?;
    let mut selected = vec![usize::MAX; limit];
    let mut ties = 0;
    // Cross the first sparse boundary twice; discard one proposal that
    // completed a group and started another, then recover three prior keys.
    for (end, discard) in [(2051, false), (2054, true), (2057, false), (2060, false)] {
        let first = index.position();
        let root = authority.begin_advance((end - first) as u64)?;
        bank.begin(&authority)?;
        assert_eq!(bank.frontier(), first);
        #[cfg(feature = "hardware-abort-probe")]
        if discard {
            projector.cancel_pool.store(true, Ordering::Release);
            let err = bank
                .append(
                    PoolRow {
                        key: &keys[..width],
                        key_gamma: &key_gamma,
                        query: &queries[..heads * width],
                        query_gamma: &query_gamma,
                        selected: &mut selected,
                    },
                    cancel,
                )
                .unwrap_err();
            assert!(
                matches!(err, Error::State(ref text) if text == "cancelled after window dispatch"),
                "{err}"
            );
            cancel.store(false, Ordering::Release);
            assert_eq!(bank.frontier(), first);
            bank.begin(&authority)?;
        }
        let mut attempt = index.begin(cancel);
        for p in first..end {
            let token = if p == 2055 {
                ids.len()
            } else {
                (p + 2 * (p / ratio) + usize::from(discard)) % ids.len()
            };
            let cpu = attempt.push(&inputs[token * hidden..][..hidden])?;
            let groups = (p + 1) / ratio;
            let sparse = groups > limit;
            selected.fill(usize::MAX);
            let tied = bank.append(
                PoolRow {
                    key: &keys[token * width..][..width],
                    key_gamma: &key_gamma,
                    query: if sparse {
                        &queries[token * heads * width..][..heads * width]
                    } else {
                        &[]
                    },
                    query_gamma: &query_gamma,
                    selected: if sparse { &mut selected } else { &mut [] },
                },
                cancel,
            )?;
            assert_eq!(tied, cpu.cutoff_tied(), "QSA tie at {p}");
            if sparse {
                let positions = selected
                    .iter()
                    .flat_map(|&g| g * ratio..(g + 1) * ratio)
                    .chain(groups * ratio..p + 1);
                assert!(cpu.positions().eq(positions), "QSA selection at {p}");
                ties += usize::from(tied);
                if p == 2055 {
                    assert!(tied && selected.iter().copied().eq(0..limit));
                }
            } else if p == 2050 {
                assert!(cpu.positions().eq(0..2051));
            }
        }
        assert_eq!(bank.frontier(), end);
        if discard {
            cancel.store(true, Ordering::Release);
            assert!(attempt.commit().is_err());
            cancel.store(false, Ordering::Release);
        } else {
            let key = projector.physical_key()?;
            let transition = authority.prepare_publish(root)?;
            ResourceArbiter::process_shared().with_unfenced(&key, || {
                projector.check_publication()?;
                attempt.commit()?;
                Ok(transition.commit())
            })?;
        }
        let base = authority.binding();
        assert_eq!(index.position() as u64, base.frontier());
        let (pools, partial) = index.committed_pool()?;
        let mut received = vec![f32::NAN; pools.len()];
        let mut sum = vec![f32::NAN; width];
        bank.readback(base, &mut received, &mut sum)?;
        exact_words(pools, &received, "pooled keys")?;
        exact_words(partial, &sum, "partial sum")?;
        eprintln!(
            "QSA layer {layer}: all pooled and partial words identical at {}, proposed={end} discarded={discard}, ties={ties}",
            base.frontier()
        );
    }
    Ok(())
}
