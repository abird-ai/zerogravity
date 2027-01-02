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
#[ignore = "release X2 gfx1151; Qwen4 GGUF and independent same-file Haswell logits"]
fn physical_hip_projected_replay() -> Result<()> {
    run(Check::Replay)
}

#[test]
#[ignore = "release X2; extend a private Qwen4 CPU vector prefix"]
fn physical_hip_vector_prefix() -> Result<()> {
    run(Check::Prefix)
}

#[test]
#[ignore = "release X2 gfx1151; extend a private Qwen4 projected prefix"]
fn physical_hip_projected_prefix() -> Result<()> {
    run(Check::ProjectedPrefix)
}

#[test]
#[ignore = "release X2 gfx1151; projected restart against an uninterrupted CPU session"]
fn physical_hip_projected_resume() -> Result<()> {
    run(Check::Resume)
}

#[test]
#[ignore = "release X2 gfx1151; compare vector prefixes across sparse selection"]
fn physical_hip_projected_sparse_session() -> Result<()> {
    run(Check::Sparse)
}

#[cfg(feature = "hardware-abort-probe")]
#[test]
#[ignore = "release X2 gfx1151; rejected physical export in a fresh isolated process"]
fn physical_hip_export_unknown() -> Result<()> {
    run(Check::Export)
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
#[ignore = "release X2 gfx1151; n-grams, routing, expert SwiGLU and mapped attention through 32K"]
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
    Replay,
    Prefix,
    ProjectedPrefix,
    Resume,
    Sparse,
    Selector,
    Operators,
    #[cfg(feature = "hardware-abort-probe")]
    Export,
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
    let wide = std::env::var_os("ZEROGRAVITY_TEST_WINDOW_RESIDENT").is_some();
    arbiter.register_matching(
        admission.resource.clone(),
        if wide { 8 << 30 } else { 4 << 30 },
    )?;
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
        vector_session(&native, None, check, &cancel)?;
        drop(native);
        assert_eq!(host_bytes()?, baseline);
        return Ok(());
    }
    let device = Backend::Hip.device();
    Backend::Hip.validate(&device)?;
    let model = native.model();
    let prompt = native.encode("The capital of France is")?;
    assert_eq!(prompt.ids().len(), 5);
    let device_bytes = if wide { 80 << 30 } else { 2 << 30 };
    let physical = ResidentPhysical::new(device, device_bytes - (1536 << 20), device_bytes as u64)?;
    let key = physical.physical_key();
    assert_eq!(key, PhysicalDeviceKey::new("pci", PCI)?);
    let capacity = physical.available_model_capacity()?;
    let budget = arbiter.snapshot(&key)?;
    assert_eq!(budget.reserved, capacity as u64);
    assert_eq!(budget.limit, device_bytes as u64);
    let attach = |bytes, protected| {
        HipWindowProjector::attach(
            &physical,
            model,
            ResourceOwner::new("projected", "hip")?,
            bytes,
            &cancel,
            |_| Ok(protected),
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
    let partial = attach(state_bytes - 1, state_bytes - 1)?;
    assert!(matches!(
        model.projected_session(512, &partial, &cancel),
        Err(Error::Limit(_) | Error::Resource(_))
    ));
    assert_eq!(physical.resident_bytes()?, 0);
    partial.shutdown()?;
    // A refused first tile must not submit, fence, or advance the logical root.
    let tiny = attach(state_bytes + 4096, state_bytes + 4096)?;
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
    let projector = attach(capacity, 2 * state_bytes + (32 << 20))?;
    let resident = projector.resident_weight_bytes();
    let streamed = projector.streamed_weight_bytes();
    assert!(resident > 0);
    // The original BF16 lookup tables and trunk together exceed 80 GiB.
    let full = streamed == 0;
    assert_eq!(full, wide && model.source().gguf_architecture().is_some());
    eprintln!("HIP placement: immutable={resident}, streamed source={streamed}");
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
    assert_eq!(physical.resident_bytes()?, resident);
    eprintln!(
        "Prepared {weights}, provider={capacity}, device={}, refused small envelope, host={before}",
        budget.limit
    );
    #[cfg(feature = "hardware-abort-probe")]
    if matches!(check, Check::Export) {
        use zerogravity_model_qwen35::qwen4::CpuPrefix;
        let path =
            std::path::PathBuf::from(std::env::var_os("ZEROGRAVITY_TEST_VECTOR_PREFIX").unwrap());
        assert!(!path.exists());
        let ids = prompt.ids();
        let mut reference = model.session(512, &cancel)?;
        reference.prefill_without_logits(ids, &cancel)?;
        let mut gpu = CpuPrefix::start_projected(model, &projector, 512, &cancel)?;
        let base = gpu.extend(ids, false, &cancel, |_| Ok(()))?;
        let discarded = gpu.extend(&ids[..1], false, &cancel, |_| {
            Err(Error::State("discard".into()))
        });
        assert!(matches!(discarded, Err(Error::State(s)) if s == "discard"));
        assert_eq!(gpu.session().binding(), base);
        gpu.save(&path, &cancel)?;
        let next = gpu.extend(&ids[..1], false, &cancel, |_| Ok(()))?;
        let held = host_bytes()?;
        projector.reject_readback.store(true, Ordering::Release);
        let error = gpu.save(&path, &cancel).unwrap_err();
        assert!(
            matches!(&error, Error::State(s) if s == "rejected recurrent readback"),
            "{error}"
        );
        assert_eq!(gpu.session().binding(), next);
        assert!(arbiter.snapshot(&key)?.fenced && host_bytes()? > held);
        let saved = CpuPrefix::restore_vector(model, 512, &path, &[ids], &cancel)?;
        assert!(saved.session().same_committed_state(&reference)?);
        drop((gpu, saved, reference));
        assert!(projector.shutdown().is_err());
        drop(physical);
        let retained = arbiter.snapshot(&key)?;
        assert!(retained.fenced && retained.reserved >= capacity as u64);
        assert!(host_bytes()? > before + (512 << 20));
        eprintln!(
            "Rejected readback fenced the provider; saved frontier {} preserved",
            base.frontier()
        );
        return Ok(());
    }
    if matches!(check, Check::Operators) {
        ngram_rows(&projector, &cancel)?;
        ranked_rows(&projector, &cancel)?;
        expert_swiglu(&projector, &prompt.ids()[..4], wide, &cancel)?;
        mapped_attention(&projector, &cancel)?;
        #[cfg(feature = "hardware-abort-probe")]
        cancelled_prompt_planes(&projector, &cancel)?;
        assert!(!arbiter.snapshot(&key)?.fenced);
    } else if matches!(check, Check::Profiles | Check::Replay) {
        compare_profiles(
            &native,
            &projector,
            matches!(check, Check::Profiles),
            &cancel,
        )?;
    } else if matches!(
        check,
        Check::ProjectedPrefix | Check::Resume | Check::Sparse
    ) {
        vector_session(&native, Some(&projector), check, &cancel)?;
    } else if matches!(check, Check::Selector) {
        pooled_selection(model, &projector, prompt.ids(), &cancel)?;
        assert!(!arbiter.snapshot(&key)?.fenced);
    } else {
        if wide {
            expert_swiglu(&projector, &prompt.ids()[..4], wide, &cancel)?;
        }
        let mut gpu = model.projected_session(512, &projector, &cancel)?;
        let mut cpu = model.session(512, &cancel)?;
        assert_eq!(physical.resident_bytes()?, resident + state_bytes);
        let peer = model.projected_session(512, &projector, &cancel)?;
        if !wide {
            assert!(matches!(
                model.projected_session(512, &projector, &cancel),
                Err(Error::Limit(_) | Error::Resource(_))
            ));
        }
        assert_eq!(physical.resident_bytes()?, resident + 2 * state_bytes);
        drop(peer);
        assert_eq!(physical.resident_bytes()?, resident + state_bytes);
        eprintln!(
            "Live state banks: {state_bytes} device bytes per session; two admitted, pressure check={}",
            !wide
        );
        let mut feedback = [0];
        for step in 0..2 {
            let ids = if step == 0 { prompt.ids() } else { &feedback };
            let reference = cpu.prepare(ids, &cancel)?;
            let expected = reference.logits().unwrap();
            assert_eq!(expected.len(), 248320);
            assert!(expected.iter().all(|x| x.is_finite()));
            let base = gpu.binding();
            let before_reads = model.source().window_cache_stats()?;
            let attempt = gpu.prepare(ids, &cancel)?;
            if full {
                let after = model.source().window_cache_stats()?;
                assert_eq!(
                    (before_reads.hits, before_reads.misses),
                    (after.hits, after.misses)
                );
            }
            exact_words(expected, attempt.logits().unwrap(), "projected logits")?;
            assert_eq!(physical.resident_bytes()?, resident + state_bytes);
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
                assert!(pinned > resident + 2 * state_bytes);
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
                for (hook, ids) in [
                    (&projector.cancel_recurrence, &prompt.ids()[..4]),
                    (&projector.cancel_recurrence, std::slice::from_ref(&next)),
                    (&projector.cancel_swiglu, std::slice::from_ref(&next)),
                ] {
                    hook.store(true, Ordering::Release);
                    let error = gpu
                        .prepare(ids, &cancel)
                        .err()
                        .expect("post-dispatch cancellation");
                    assert!(
                        matches!(error, Error::State(ref s) if s == "cancelled after window dispatch"),
                        "{error}"
                    );
                    cancel.store(false, Ordering::Release);
                    assert_eq!(gpu.binding(), base);
                    assert!(!arbiter.snapshot(&key)?.fenced);
                    assert_eq!(physical.resident_bytes()?, resident + state_bytes);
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
        // Cross a full resident turn, including repeated routes and an odd
        // suffix, against independently tiled CPU state.
        let count = if full { projector.prompt_rows() + 1 } else { 8 };
        let tail: Vec<_> = p.iter().copied().cycle().take(count).collect();
        let end = cpu.prefill_without_logits(&tail, &cancel)?.frontier();
        assert_eq!(gpu.prefill_without_logits(&tail, &cancel)?.frontier(), end);
        assert!(gpu.same_committed_state(&cpu)?);
        assert_eq!(physical.resident_bytes()?, resident + state_bytes);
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

// Extend one independently bound trajectory per process. Compare against
// uninterrupted CPU execution or a separately loaded sparse frontier.
fn vector_session(
    native: &NativeTokenizer<'_>,
    projector: Option<&HipWindowProjector>,
    check: Check,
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
    let segments = |name: &str, span: usize| {
        let mut end = 0;
        let mut history = Vec::new();
        let mut start = 0;
        for bound in std::env::var(name).unwrap().split(',') {
            let next = bound.parse::<usize>().unwrap();
            assert!((end + 1..first_sparse).contains(&next));
            start = history.len();
            history.extend(ids[end..next].chunks(span));
            end = next;
        }
        (history, start, end)
    };
    let control = std::env::var_os("ZEROGRAVITY_TEST_CPU_PREFIX").map(PathBuf::from);
    let projected = match check {
        Check::Sparse => control.is_some(),
        Check::Prefix => false,
        _ => true,
    };
    let (history, start, end) = segments(
        "ZEROGRAVITY_TEST_VECTOR_ENDS",
        if projected { 16 } else { capacity },
    );
    if matches!(check, Check::Prefix | Check::ProjectedPrefix) {
        let mut session = if start == 0 {
            assert!(!prefix.exists());
            match projector {
                Some(p) => CpuPrefix::start_projected(model, p, capacity, cancel)?,
                None => CpuPrefix::start_vector(model, capacity, cancel)?,
            }
        } else {
            let saved =
                CpuPrefix::restore_vector(model, capacity, &prefix, &history[..start], cancel)?;
            match projector {
                Some(p) => saved.project_vector(p, cancel)?,
                None => saved,
            }
        };
        for chunk in &history[start..] {
            session.extend(chunk, false, cancel, |_| Ok(()))?;
        }
        assert_eq!(session.session().binding().frontier() as usize, end);
        session.save(&prefix, cancel)?;
        eprintln!("Vector prefix committed and saved through {end}, projected={projected}");
        return Ok(());
    }
    let projector = projector.unwrap();
    if matches!(check, Check::Sparse) {
        assert_eq!(end + 1, first_sparse);
    }
    assert_eq!((end + 1) % ratio, 0);
    let mut cpu = if matches!(check, Check::Resume) {
        assert!(control.is_none());
        let mut direct = model.session(capacity, cancel)?;
        direct.prefill_without_logits(&ids[..end], cancel)?;
        direct
    } else if let Some(control) = control {
        assert_ne!(prefix, control);
        let (calls, _, cpu_end) = segments("ZEROGRAVITY_TEST_CPU_ENDS", capacity);
        assert_eq!(end, cpu_end);
        CpuPrefix::restore_vector(model, capacity, &control, &calls, cancel)?.into_session()
    } else {
        CpuPrefix::restore_vector(model, capacity, &prefix, &history, cancel)?.into_session()
    };
    let saved = CpuPrefix::restore_vector(model, capacity, &prefix, &history, cancel)?;
    let base = saved.session().binding();
    let mut gpu = saved.into_projected(projector, cancel)?;
    assert_eq!(gpu.binding(), base);
    assert!(gpu.same_committed_state(&cpu)?);
    eprintln!("All committed domains matched after import at {end}, independent={projected}");
    // Finish the partial group with different input, then abandon that bank.
    let alternate = (ids[end] + 1) % c.vocab_size as u32;
    let discard = gpu.prepare(&[alternate], cancel)?;
    cancel.store(true, Ordering::Release);
    assert!(discard.commit().is_err());
    cancel.store(false, Ordering::Release);
    assert_eq!(gpu.binding(), base);
    assert!(gpu.same_committed_state(&cpu)?);
    let mut token = ids[end];
    for position in end + 1..=end + 2 {
        let control = cpu.prepare(&[token], cancel)?;
        let attempt = gpu.prepare(&[token], cancel)?;
        let logits = control.logits().unwrap();
        assert_eq!(logits.len(), c.vocab_size as usize);
        exact_words(logits, attempt.logits().unwrap(), "vector continuation")?;
        token = greedy_finite(logits)?.0;
        assert_eq!(control.commit()?.frontier() as usize, position);
        assert_eq!(attempt.commit()?.frontier() as usize, position);
        assert!(gpu.same_committed_state(&cpu)?);
        eprintln!("CPU/HIP logits and state exact at {position}, next={token}");
    }
    Ok(())
}

// Compare like arithmetic and let each profile feed back its own first
// decision. The mixed HTTP digit regression has Q4-specific expectations.
fn compare_profiles(
    native: &NativeTokenizer<'_>,
    projector: &HipWindowProjector,
    digits: bool,
    cancel: &AtomicBool,
) -> Result<()> {
    let prompt = native.encode(if digits {
        " 1 "
    } else {
        "The capital of France is"
    })?;
    let ids = std::env::var("ZG_LLAMA_PROMPT_IDS")
        .unwrap()
        .split(',')
        .map(|s| s.parse::<u32>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(prompt.ids(), ids);
    assert_eq!(ids.len(), if digits { 3 } else { 5 });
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
        eprintln!(
            "Haswell and GGML: {width} logits exact at step {step}, next={}",
            feedback[0]
        );
        if digits {
            assert_eq!(
                native.token_bytes(feedback[0])?,
                if step == 0 { b"2" } else { b" " }
            );
        }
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
        eprintln!(
            "Reference and HIP: {width} logits exact at step {step}, next={}",
            feedback[0]
        );
        if digits {
            assert_eq!(
                native.token_bytes(feedback[0])?,
                if step == 0 { b"1" } else { b" " }
            );
        }
        if digits && step == 0 {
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

// Real embeddings, shared and nonadjacent routed expert planes.
// Compare the full-tile flight with separate HIP projections and SiLU.
fn expert_swiglu(
    projector: &HipWindowProjector,
    tokens: &[u32],
    wide: bool,
    cancel: &AtomicBool,
) -> Result<()> {
    use zerogravity_artifacts::source_weights::{WindowRankedSum, WindowSwiGlu};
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
            let before = projector.uploaded_bytes();
            let actual = projector
                .try_swiglu_gguf(&gate, up.as_ref(), &down, input, cancel)?
                .unwrap_or_else(|| panic!("{label} GGUF SwiGLU declined"));
            let chain = |input| WindowSwiGlu::Gguf {
                gate: &gate,
                up: up.as_ref(),
                down: &down,
                input,
            };
            if projector.streamed_weight_bytes() == 0 {
                // One input and sticky status only. No weights, scales or minima.
                assert_eq!(
                    projector.uploaded_bytes() - before,
                    (size_of_val(input) + 4) as u64
                );
                // Share the exact same physical reads, but not writes or row extents.
                let last = &input[input.len() - gate.columns()..];
                let before = projector.uploaded_bytes();
                let batch = projector
                    .try_swiglu_batch(&[chain(last), chain(input)], cancel)?
                    .expect("resident batch");
                assert_eq!(
                    projector.uploaded_bytes() - before,
                    (size_of_val(input) + size_of_val(last) + 4) as u64
                );
                assert_eq!(batch.len(), 2);
                exact_words(&actual[actual.len() - down.rows()..], &batch[0], label)?;
                exact_words(&actual, &batch[1], label)?;
                if label == "routed" {
                    // Nonadjacent planes, descending row starts, unequal counts.
                    let other = |role: &str| {
                        source
                            .gguf_experts(&format!("blk.0.ffn_{role}_exps.weight"))?
                            .select(3)
                    };
                    let g = other(if merged { "gate_up" } else { "gate" })?;
                    let u = (!merged).then(|| other("up")).transpose()?;
                    let d = other("down")?;
                    let single = projector
                        .try_swiglu_gguf(&g, u.as_ref(), &d, last, cancel)?
                        .expect("other expert");
                    // Seventeen rows in one ragged pack, including repeated starts.
                    let _batch = source.reserve_workspace(4 * size_of_val(input))?;
                    let jobs = [
                        WindowSwiGlu::Gguf {
                            gate: &g,
                            up: u.as_ref(),
                            down: &d,
                            input: last,
                        },
                        chain(input),
                        chain(input),
                        chain(input),
                        chain(input),
                    ];
                    let grouped = projector
                        .try_swiglu_batch(&jobs, cancel)?
                        .expect("routed batch");
                    exact_words(&single, &grouped[0], "selected packed plane")?;
                    // Reverse the producer order, including two different
                    // expert planes. No rank plane is uploaded for reduction.
                    let width = down.rows();
                    let _reduce = source.reserve_workspace(4 * size_of_val(last))?;
                    let pair = [jobs[0], chain(&input[..width])];
                    let sum = WindowRankedSum {
                        width,
                        ranks: 2,
                        order: &[1, 0],
                        weights: &[0.75, 0.25],
                        shared: last,
                        gate: &[0.375],
                    };
                    let mut expected = vec![f32::NAN; width];
                    let ranked = [&actual[..width], &single].concat();
                    projector.transform(
                        WindowTransform::RankedSum {
                            width,
                            ranks: 2,
                            rows: &ranked,
                            weights: sum.weights,
                            shared: sum.shared,
                            gate: sum.gate,
                            output: &mut expected,
                        },
                        cancel,
                    )?;
                    let before = projector.uploaded_bytes();
                    assert!(matches!(
                        projector.try_swiglu_ranked(
                            &pair,
                            WindowRankedSum {
                                order: &[0, 0],
                                ..sum
                            },
                            cancel
                        ),
                        Err(Error::Malformed(_))
                    ));
                    let reduced = projector
                        .try_swiglu_ranked(&pair, sum, cancel)?
                        .expect("resident expert reduction");
                    exact_words(&expected, &reduced, "ranked expert reduction")?;
                    assert_eq!(
                        projector.uploaded_bytes() - before,
                        (3 * size_of_val(last)
                            + 16
                            + size_of_val(&crate::source_transcendentals::TABLES))
                            as u64
                    );
                    assert_eq!(grouped.len(), jobs.len());
                    for rows in &grouped[1..] {
                        exact_words(&actual, rows, "selected packed rows")?;
                    }
                } else {
                    let tied = projector
                        .try_swiglu_gguf(&gate, Some(&gate), &down, last, cancel)?
                        .expect("tied reads in a single flight");
                    let g = projector.project_gguf(&gate, last, cancel)?;
                    let hidden = activate(g.clone(), Some(g))?;
                    let expected = projector.project_gguf(&down, &hidden, cancel)?;
                    exact_words(&expected, &tied, "tied gate/up")?;
                }
            }
            let project = |p| projector.project_gguf(p, input, cancel);
            let gates = project(&gate)?;
            if label == "shared" {
                // Cross a dense input panel with a partial last panel. Compare
                // every lane to the same real rows on the narrow path.
                let _panel =
                    source.reserve_workspace(9 * (size_of_val(input) + size_of_val(&gates[..])))?;
                let mut panel = input.repeat(9);
                panel.truncate(panel.len() - gate.columns());
                let values = projector.project_gguf(&gate, &panel, cancel)?;
                assert_eq!(values.len(), (9 * n - 1) * gate.rows());
                for chunk in values.chunks(gates.len()) {
                    exact_words(&gates[..chunk.len()], chunk, "dense gate panel")?;
                }
                // Only the last row exceeds the interval. Refuse the flight
                // without poisoning the next submission.
                let last = &gates[gates.len() - gate.rows()..];
                let scale = 320. / last.iter().map(|x| x.abs()).fold(0., f32::max);
                let mut large = input.to_vec();
                for x in &mut large[input.len() - gate.columns()..] {
                    *x *= scale;
                }
                let refused = if projector.streamed_weight_bytes() == 0 {
                    projector
                        .try_swiglu_batch(&[chain(input), chain(&large)], cancel)
                        .map(|_| ())
                } else {
                    projector
                        .try_swiglu_gguf(&gate, up.as_ref(), &down, &large, cancel)
                        .map(|_| ())
                };
                assert!(matches!(
                    refused,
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
            // The lookup table can stream even when all expert planes fit.
            if label == "routed" && wide {
                let last = &input[input.len() - gate.columns()..];
                let other =
                    |role: &str| source.expert_matrix(&format!("{mlp}.experts.{role}_proj"), 3);
                let g = other("gate_up")?;
                let d = other("down")?;
                let single = projector
                    .try_swiglu_original(&g, None, &d, last, cancel)?
                    .expect("other expert");
                let jobs = [
                    WindowSwiGlu::Original {
                        gate: &g,
                        up: None,
                        down: &d,
                        input: last,
                    },
                    WindowSwiGlu::Original {
                        gate: &gate,
                        up: None,
                        down: &down,
                        input,
                    },
                ];
                let grouped = projector
                    .try_swiglu_batch(&jobs, cancel)?
                    .expect("routed batch");
                exact_words(&single, &grouped[0], "selected half plane")?;
                exact_words(&actual, &grouped[1], "selected half rows")?;
            }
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

#[cfg(feature = "hardware-abort-probe")]
fn cancelled_prompt_planes(projector: &HipWindowProjector, cancel: &AtomicBool) -> Result<()> {
    use zerogravity_core::{
        accelerator::{
            GdnBankCoefficients, GdnBankGeometry, GdnBankStep, GdnCoefficientRegion, GdnRmsGate,
            RecurrentPrompt,
        },
        session_root::SessionAuthority,
    };
    let source_identity = projector.source().source_identity();
    let base = SessionAuthority::new(source_identity)?.binding();
    let shape = GdnBankGeometry {
        width: 128,
        heads: 1,
        key_heads: 1,
        grouped: false,
    };
    let mut bank = projector.gdn_bank(base, shape, cancel)?;
    let step = GdnBankStep {
        base,
        prior: 0,
        next: 2,
        q: &[0.01; 256],
        k: &[0.01; 256],
        v: &[1.; 256],
        coefficients: GdnBankCoefficients::Log1p(GdnCoefficientRegion {
            source_identity,
            operation: "gdn_coefficients",
            alpha: &[0.; 2],
            beta: &[1.; 2],
            dt: &[0.],
            a: &[-1.],
            scale: 128f32.sqrt().recip(),
        }),
    };
    let gate = GdnRmsGate {
        gamma: &[1.; 128],
        gate: &[0.; 256],
        eps: 1e-6,
    };
    let prompt = RecurrentPrompt {
        rows: 2,
        alternate: 1,
    };
    let mut output = [0.; 256];
    let mut plane = vec![0.; 128 * 128];
    bank.prompt_gated(step, prompt, gate, &mut output, cancel)?;
    for slot in [1, 2] {
        bank.readback(base, slot, &mut plane)?;
        assert!(plane[0] > 0.);
    }
    // Both initialized planes lose validity when the rewrite is discarded.
    projector.cancel_recurrence.store(true, Ordering::Release);
    assert!(
        bank.prompt_gated(step, prompt, gate, &mut output, cancel)
            .is_err()
    );
    assert!(cancel.swap(false, Ordering::AcqRel));
    for slot in [1, 2] {
        assert!(bank.readback(base, slot, &mut plane).is_err());
    }
    bank.readback(base, 0, &mut plane)?;
    assert!(plane.iter().all(|&x| x == 0.));
    bank.prompt_gated(step, prompt, gate, &mut output, cancel)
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
    let (capacity, heads, kv_heads, width) = (32_768, 4, 2, 256);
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

    // Overlapping immutable input windows (~4 MiB), row views and CPU score planes.
    let _workspace = source.reserve_workspace(16 << 20)?;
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

    // Replay distinct queries at frontiers 31..=36. After a dense row,
    // compact widths 31, 32, 33, 32, 32 cross the pitch boundary both ways.
    let gaps: &[&[usize]] = &[&[], &[3], &[17], &[1], &[0, 5, 34], &[8, 21, 22, 31]];
    let mut positions = Vec::new();
    let mut ends = Vec::new();
    for (i, omitted) in gaps.iter().enumerate() {
        if !omitted.is_empty() {
            positions.extend((0..31 + i).filter(|p| !omitted.contains(p)));
        }
        ends.push(positions.len());
    }
    let row = kv_heads * width;
    let prefix = 30 * row;
    let end = prefix + gaps.len() * row;
    let queries = samples(gaps.len() * query.len());
    bank.append(&keys[..prefix], &values[..prefix], cancel)?;
    let mut actual = vec![f32::NAN; queries.len()];
    let dense = KvQuery {
        query: &queries,
        positions: &[],
        preserve_lanes: true,
        scale,
    };
    let stopped = AtomicBool::new(true);
    assert!(
        bank.append(&keys[prefix..end], &values[prefix..end], &stopped)
            .is_err()
    );
    assert_eq!(bank.frontier(), 30);
    bank.append(&keys[prefix..end], &values[prefix..end], cancel)?;
    assert!(
        bank.attend(
            KvQuery {
                positions: &[0],
                ..dense
            },
            &mut actual,
            cancel
        )
        .is_err()
    );
    // Move the second mask to the first row: token 31 is still in its future.
    let mut future = ends.clone();
    future[0] = ends[1];
    assert!(
        bank.attend_suffix(
            KvQuery {
                positions: &positions,
                ..dense
            },
            &future,
            &mut actual,
            cancel,
        )
        .is_err()
    );
    let mut mapped = [false, true].map(|preserve| (preserve, vec![f32::NAN; queries.len()]));
    for (preserve, out) in &mut mapped {
        bank.attend_suffix(
            KvQuery {
                positions: &positions,
                preserve_lanes: *preserve,
                ..dense
            },
            &ends,
            out,
            cancel,
        )?;
    }
    bank.attend(dense, &mut actual, cancel)?;
    bank.begin(&authority)?;
    for (k, v) in keys[..prefix]
        .chunks_exact(row)
        .zip(values[..prefix].chunks_exact(row))
    {
        bank.append(k, v, cancel)?;
    }
    let mut expected = vec![f32::NAN; queries.len()];
    let mut scalar = vec![f32::NAN; query.len()];
    let mut offset = 0;
    for (i, (q, out)) in queries
        .chunks_exact(query.len())
        .zip(expected.chunks_exact_mut(query.len()))
        .enumerate()
    {
        let start = prefix + i * row;
        bank.append(
            &keys[start..start + row],
            &values[start..start + row],
            cancel,
        )?;
        bank.attend(
            KvQuery {
                query: q,
                positions: &[],
                preserve_lanes: true,
                scale,
            },
            out,
            cancel,
        )?;
        for (preserve, batch) in &mapped {
            bank.attend(
                KvQuery {
                    query: q,
                    positions: &positions[offset..ends[i]],
                    preserve_lanes: *preserve,
                    scale,
                },
                &mut scalar,
                cancel,
            )?;
            exact_words(
                &scalar,
                &batch[i * q.len()..][..q.len()],
                &format!("mapped KV suffix row={i} preserve_lanes={preserve}"),
            )?;
        }
        offset = ends[i];
    }
    exact_words(&expected, &actual, "dense KV across 32 lanes")?;
    bank.begin(&authority)?;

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
        // Keep the last group visible across both ranking widths.
        (16_384, &[28, 4092, 8192, 12_284, 16_376]),
        (capacity, &[28, 8192, 16_380, 16_384, 24_576, 32_760]),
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

// Synthetic committed history ending one key before the first wide ranking
// or the last legal group. Abandon a tied close, then select the new high ID.
fn wide_pool(
    projector: &HipWindowProjector,
    mut shape: zerogravity_core::accelerator::PoolGeometry,
    limit: usize,
    cancel: &AtomicBool,
) -> Result<()> {
    use zerogravity_artifacts::source_weights::WindowStateImport;
    use zerogravity_core::{accelerator::PoolRow, session_root::SessionAuthority};

    let source = projector.source();
    shape.capacity = 32_768;
    shape.rotate = 2; // Leave the last channel unrotated for a known positive dot.
    let width = shape.width;
    let _workspace = source.reserve_workspace(
        (8192 * width + (shape.heads + 4) * width) * 4 + limit * size_of::<usize>(),
    )?;
    let zeros = vec![0.; 8192 * width];
    let gamma = vec![1.; width];
    let mut query = vec![0.; shape.heads * width];
    query[width - 1] = 1.;
    let mut selected = vec![usize::MAX; limit];
    for groups in [4097, 8192] {
        let start = groups * shape.ratio - 1;
        let mut authority = SessionAuthority::new(source.source_identity())?;
        let import = authority.begin_import(start as u64)?;
        let base = authority.prepare_publish(import)?.commit();
        let mut bank = projector.import_pool_bank(
            base,
            shape,
            (&zeros[..(groups - 1) * width], &zeros[..width]),
            cancel,
        )?;
        for promote in [false, true] {
            bank.begin(&authority)?;
            assert_eq!(bank.frontier(), start);
            selected.fill(usize::MAX);
            let tied = bank.append(
                PoolRow {
                    key: if promote {
                        &query[..width]
                    } else {
                        &zeros[..width]
                    },
                    key_gamma: &gamma,
                    query: &query,
                    query_gamma: &gamma,
                    selected: &mut selected,
                },
                cancel,
            )?;
            assert!(tied);
            assert!(selected[..limit - 1].iter().copied().eq(0..limit - 1));
            assert_eq!(
                selected[limit - 1],
                if promote { groups - 1 } else { limit - 1 }
            );
        }
        eprintln!("Pooled selection: discarded tie and selected final group of {groups}");
    }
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
    wide_pool(projector, shape, limit, cancel)?;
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
    // Start a partial, carry it across full turns, then end exactly on a
    // group boundary. Cross the sparse cutoff twice with a discarded draft.
    let mut unranked = Vec::with_capacity(32 * width);
    for (end, discard) in [
        (3, false),
        (2048, false),
        (2051, false),
        (2054, true),
        (2057, false),
        (2060, false),
    ] {
        let first = index.position();
        bank.begin(&authority)?;
        assert_eq!(bank.frontier(), first);
        if first == 3 {
            // Exercise the no-score-plane selector too: both groups tie on zero Q.
            let _short = authority.begin_advance(5)?;
            let zeros = vec![0.; heads.max(4) * width];
            assert!(bank.try_append_keys(&zeros[..4 * width], &key_gamma, cancel)?);
            let tied = bank.append(
                PoolRow {
                    key: &zeros[..width],
                    key_gamma: &key_gamma,
                    query: &zeros[..heads * width],
                    query_gamma: &query_gamma,
                    selected: &mut selected[..1],
                },
                cancel,
            )?;
            assert!(tied && selected[0] == 0);
            bank.begin(&authority)?;
            assert_eq!(bank.frontier(), first);
        }
        if discard {
            // State-only rows past the cutoff can close multiple groups.
            // Abandon that suffix and recover the three published partial keys.
            let _draft = authority.begin_advance((capacity - first) as u64)?;
            let draft = vec![0.; (capacity - first) * width];
            #[cfg(feature = "hardware-abort-probe")]
            {
                projector.cancel_pool.store(true, Ordering::Release);
                let err = bank
                    .try_append_keys(&draft, &key_gamma, cancel)
                    .unwrap_err();
                assert!(
                    matches!(err, Error::State(ref text) if text == "cancelled after window dispatch"),
                    "{err}"
                );
                cancel.store(false, Ordering::Release);
                assert_eq!(bank.frontier(), first);
                bank.begin(&authority)?;
            }
            assert!(bank.try_append_keys(&draft, &key_gamma, cancel)?);
            assert_eq!(bank.frontier(), capacity);
            bank.begin(&authority)?;
            assert_eq!(bank.frontier(), first);
        }
        let root = authority.begin_advance((end - first) as u64)?;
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
            let key = &keys[token * width..][..width];
            if groups <= limit {
                unranked.extend_from_slice(key);
                if unranked.len() == 32 * width || p + 1 == end {
                    assert!(bank.try_append_keys(&unranked, &key_gamma, cancel)?);
                    assert_eq!(bank.frontier(), p + 1);
                    unranked.clear();
                }
                assert!(!cpu.cutoff_tied());
                if p == 2050 {
                    assert!(cpu.positions().eq(0..2051));
                }
                continue;
            }
            assert!(unranked.is_empty());
            selected.fill(usize::MAX);
            let tied = bank.append(
                PoolRow {
                    key,
                    key_gamma: &key_gamma,
                    query: &queries[token * heads * width..][..heads * width],
                    query_gamma: &query_gamma,
                    selected: &mut selected,
                },
                cancel,
            )?;
            assert_eq!(tied, cpu.cutoff_tied(), "QSA tie at {p}");
            let positions = selected
                .iter()
                .flat_map(|&g| g * ratio..(g + 1) * ratio)
                .chain(groups * ratio..p + 1);
            assert!(cpu.positions().eq(positions), "QSA selection at {p}");
            ties += usize::from(tied);
            if p == 2055 {
                assert!(tied && selected.iter().copied().eq(0..limit));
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
