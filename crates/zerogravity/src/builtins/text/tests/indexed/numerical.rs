//! Compare the mixed Torch CPU session with the pinned HF teacher or a fresh greedy trajectory.
use super::{ALIAS, AtomicBool, CacheStore, Check, ServingHost, Source, cache, original_cpu};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{env::var_os, io::Read, sync::atomic::Ordering, time::Instant};
use zerogravity_core::{
    accelerator::program::{ConvDomain, KvDomain, RecurrentDomain, StateSlot},
    numerics::greedy_finite,
};
use zerogravity_model_qwen35::source::binding::WindowCpuSession;

#[derive(Deserialize)]
struct Manifest {
    schema: Option<String>,
    snapshot: String,
    calls: Vec<Call>,
    records: Vec<Record>,
}

#[derive(Deserialize)]
struct Call {
    repeat: usize,
    call: usize,
    // The natural producer also names the actual input `teacher`.
    teacher: u32,
    #[serde(rename = "greedy_id_diagnostic_only")]
    selected: u32,
    natural_feedback_used: Option<bool>,
    selected_max_bits: Option<u32>,
    logits_record_sha256: Option<String>,
    predecessor_logits_sha256: Option<String>,
}

fn load_manifest() -> Result<(Manifest, bool), Box<dyn std::error::Error>> {
    let (path, natural) = match (
        var_os("ZEROGRAVITY_QWEN27B_TEACHER_MANIFEST"),
        var_os("ZEROGRAVITY_QWEN27B_NATURAL_MANIFEST"),
    ) {
        (Some(path), None) => (path, false),
        (None, Some(path)) => (path, true),
        _ => return Err("supply exactly one HF teacher or natural manifest".into()),
    };
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(1 << 20)
        .read_to_end(&mut bytes)?;
    assert!(bytes.len() < 1 << 20);
    if !natural {
        // Accepted original teacher capture; never use its second row for feedback.
        assert_eq!(bytes.len(), 1_034_546);
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            "dbb5e7f0de454b667ad533a4bc195fe8cd0bd42c12ad00f057d6b154607a1860"
        );
    }
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    if natural {
        // One trajectory, one full logit record and all state components per call.
        assert!((2..=64).contains(&manifest.calls.len()));
        assert_eq!(manifest.records.len(), manifest.calls.len() * 129);
    } else {
        assert_eq!(
            manifest.schema.as_deref(),
            Some("zg.original27b-full-window-capture.v1")
        );
        assert_eq!(manifest.records.len(), 1040);
        assert_eq!(manifest.calls.len(), 4);
    }
    Ok((manifest, natural))
}

#[derive(Deserialize)]
struct Record {
    call: usize,
    repeat: usize,
    teacher: u32,
    layer: Option<usize>,
    label: String,
    shape: Vec<usize>,
    dtype: String,
    sha256: String,
}

impl Record {
    fn matches(&self, values: &[f32]) -> bool {
        assert_eq!(values.len(), self.shape.iter().product::<usize>());
        let mut hash = Sha256::new();
        for i in 0..values.len() {
            // HF KV is [head, token, lane]. The session stores [token, head, lane].
            let index = if matches!(self.label.as_str(), "after.key" | "after.value") {
                let [_, heads, tokens, width] = self.shape[..] else {
                    panic!("KV shape")
                };
                ((i / width % tokens) * heads + i / width / tokens) * width + i % width
            } else {
                i
            };
            let x = values[index];
            assert!(x.is_finite());
            match self.dtype.as_str() {
                "BF16" => {
                    assert_eq!(x.to_bits() as u16, 0);
                    hash.update(((x.to_bits() >> 16) as u16).to_le_bytes());
                }
                "F32" => hash.update(x.to_le_bytes()),
                _ => panic!("unexpected HF record type"),
            }
        }
        format!("{:x}", hash.finalize()) == self.sha256
    }
}

#[test]
#[ignore = "managed 27B and HF teacher or natural capture, isolated release worker"]
fn indexed_bf16_windowed_teacher() -> Check {
    windowed(false)
}

#[test]
#[ignore = "managed 27B and HF natural capture, isolated release worker"]
fn indexed_bf16_windowed_prompt() -> Check {
    windowed(true)
}

fn windowed(prompt: bool) -> Check {
    let host = ServingHost::new(4096)?;
    let admission = host.transfer_admission(ALIAS, "startup")?;
    crate::cpu::runtime::admit_global_rayon(&admission)?;
    crate::tokenize_admission::approve_arbiter(&admission, "bootstrap")?;
    let totals = || host.budget_snapshot().unwrap().totals();
    let baseline = totals();
    let result = compare(&host, prompt);
    assert_eq!(totals(), baseline);
    result
}

fn compare(host: &ServingHost, prompt: bool) -> Check {
    let start = Instant::now();
    let spec = crate::models::qwen_source_inventory::for_target("qwen3.8-27b").unwrap();
    let lease = CacheStore::open_existing(cache())?.open_snapshot_descriptors(spec.snapshot_sha)?;
    let model = original_cpu::prepare(
        host,
        ALIAS,
        &lease,
        Source::TorchBf16(spec.snapshot_sha),
        2,
        1,
        &AtomicBool::new(false),
    )?;
    drop(lease);
    let operators = model.torch();
    let _charge = operators.source().reserve_workspace(4 << 20)?;
    let (manifest, natural) = load_manifest()?;
    assert_eq!(manifest.snapshot, spec.snapshot_sha);
    let mode = if natural { "natural" } else { "teacher" };
    let calls = if natural { manifest.calls.len() } else { 2 };
    let cancel = AtomicBool::new(false);
    assert!(operators.cpu_session(65, &cancel).is_err());
    let mut session = operators.dynamic_cpu_session(calls, &cancel)?;
    assert_eq!(session.domain_count(), 112);
    // Replay the HF trajectory as ordinary prompt windows. Check every
    // committed boundary, then feed back the terminal prompt decision.
    let mut ids = Vec::new();
    if prompt {
        assert!(natural && calls >= 3);
    }
    let mut feedback = 11;
    let mut previous_logits = None;
    for (call, expected) in manifest.calls[..calls].iter().enumerate() {
        let input = if natural { feedback } else { expected.teacher };
        assert_eq!(
            (expected.repeat, expected.call, expected.teacher),
            (0, call, input)
        );
        let records = || {
            manifest
                .records
                .iter()
                .filter(|r| r.repeat == 0 && r.call == call)
        };
        let logits = records().find(|r| r.label == "logits").unwrap();
        assert_eq!(logits.shape, [1, 1, 248320]);
        assert_eq!(logits.dtype, "BF16");
        if natural {
            assert_eq!(expected.natural_feedback_used, Some(call > 0));
            assert_eq!(expected.logits_record_sha256.as_ref(), Some(&logits.sha256));
            assert_eq!(expected.predecessor_logits_sha256.as_ref(), previous_logits);
        } else {
            let repeated = &manifest.calls[call + calls];
            assert_eq!(
                (
                    repeated.repeat,
                    repeated.call,
                    repeated.teacher,
                    repeated.selected
                ),
                (1, call, input, expected.selected)
            );
        }
        let readout = |values: Option<&[f32]>| -> zerogravity_core::Result<u32> {
            let values = values.unwrap();
            assert!(
                logits.matches(values),
                "{mode} logits mismatch: call={call}"
            );
            let (next, max) = greedy_finite(values)?;
            assert_eq!(next, expected.selected);
            if natural {
                assert_eq!(Some(max.to_bits()), expected.selected_max_bits);
            }
            Ok(next)
        };
        ids.push(input);
        let output = !prompt || call + 2 >= calls;
        if !output && ids.len() < WindowCpuSession::PROMPT_ROWS {
            feedback = expected.selected;
            previous_logits = Some(&logits.sha256);
            continue;
        }
        if !prompt && call == 1 {
            // Late cancellation must discard even a complete candidate. Retry
            // from the same populated root, then check all its new words.
            let before = session.binding();
            assert!(
                session
                    .step(input, true, &cancel, |values| {
                        readout(values)?;
                        cancel.store(true, Ordering::Release);
                        Ok(())
                    })
                    .is_err()
            );
            assert!(cancel.swap(false, Ordering::AcqRel));
            assert_eq!(session.binding(), before);
        }
        let next = session.prompt(&ids, output, &cancel, |values| {
            if output {
                readout(values)
            } else {
                assert!(values.is_none());
                Ok(expected.selected)
            }
        })?;
        eprintln!("{} input row(s) committed as one root", ids.len());
        ids.clear();
        feedback = next;
        previous_logits = Some(&logits.sha256);
        assert_eq!(session.binding().frontier(), call as u64 + 1);
        let mut seen = std::collections::BTreeSet::new();
        for row in records() {
            assert_eq!(row.teacher, input);
            let layer = || row.layer.unwrap();
            let values = match row.label.as_str() {
                "after.conv4" => session.state(StateSlot::Conv(ConvDomain(layer())))?[0],
                "after.recurrent" => {
                    session.state(StateSlot::Recurrent(RecurrentDomain(layer())))?[0]
                }
                "after.key" | "after.value" => session.state(StateSlot::Kv(KvDomain(layer())))?
                    [usize::from(row.label == "after.value")],
                _ => continue,
            };
            assert!(
                row.matches(values),
                "{mode} mismatch: call={call} layer={:?} {}",
                row.layer,
                row.label
            );
            assert!(seen.insert((layer(), &row.label)));
        }
        let count = seen.len();
        assert_eq!(count, 128);
        let checked = if output { "logits and " } else { "" };
        eprintln!(
            "{mode} {call}: id={input} next={next} {checked}{count} state components exact in {:?}",
            start.elapsed()
        );
    }
    Ok(())
}
