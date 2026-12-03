use super::{
    WIDTH,
    test_support::{KH, ProviderCase, QH, assert_sm86_midpoint, sm86_midpoint, word},
};
use crate::{
    cuda::test_support::CudaDiagnostic,
    program_kernels::{NONFINITE_VALUE, VIEW_OUT_OF_BOUNDS},
    resident_program::cuda_forward::attention_plan::CheckedAttentionLibraries,
};
use cubecl::cuda::{Bf16FlashInferDecode, FlashInferDecodeKind, FlashInferLibrary};
use std::{path::PathBuf, sync::Arc};
use zerogravity_core::{Result, accelerator::program::InvocationPhase};

fn prepare_decode(
    diagnostic: CudaDiagnostic,
    capacity: usize,
    kind: FlashInferDecodeKind,
) -> Result<Arc<ProviderCase>> {
    let path = PathBuf::from(
        std::env::var_os("ZEROGRAVITY_FLASHINFER_LIBRARY")
            .expect("set the trusted FlashInfer provider path"),
    );
    let plan = Bf16FlashInferDecode::new(kind, capacity, QH, KH, super::SCALE).unwrap();
    // SAFETY: the operator provides the trusted versioned DSO for this ignored test.
    let library =
        unsafe { FlashInferLibrary::prepare(&path, diagnostic.service.pinned_cuda_queue()?, plan) }
            .unwrap();
    let owner = ProviderCase::prepare(
        diagnostic,
        capacity,
        CheckedAttentionLibraries {
            #[cfg(feature = "cuda-flash-attn")]
            fa2: None,
            flashinfer: Some(library),
        },
    )?;
    assert_eq!(
        owner.attention.provider(InvocationPhase::Decode),
        crate::AttentionProvider::FlashInferDecode(kind)
    );
    assert_eq!(
        owner
            .attention
            .scratch()
            .map(|lease| lease.bytes())
            .sum::<usize>(),
        plan.scratch_bytes()
    );
    Ok(owner)
}

#[test]
#[ignore = "requires NVIDIA CUDA and an explicitly configured FlashInfer v2 library"]
fn decode_preserves_visible_faults_across_partition_on_nvidia() -> Result<()> {
    const CAP: usize = 513;
    let diagnostic = CudaDiagnostic::new("flashinfer-decode-status")?;
    let service = diagnostic.service.clone();
    let owner = prepare_decode(diagnostic, CAP, FlashInferDecodeKind::SimtV2)?;
    let mut query = vec![0; QH * WIDTH];
    let mut keys = vec![0; CAP * KH * WIDTH];
    let mut values = vec![0x3f80; CAP * KH * WIDTH];
    for head in query.chunks_exact_mut(WIDTH) {
        head[0] = 0x7180; // +2^100
    }
    for h in 0..KH {
        keys[(256 * KH + h) * WIDTH] = 0xf180; // -2^100
    }
    // The same finite operands overflow only once key 256 becomes visible. The
    // partitioned result is still finite: an output-only check misses this fault.
    for (len, fault) in [
        (5, 0),
        (256, 0),
        (257, NONFINITE_VALUE),
        (CAP, NONFINITE_VALUE),
    ] {
        let (status, out) =
            owner.launch(InvocationPhase::Decode, 1, len - 1, &query, &keys, &values)?;
        assert_eq!(status, VIEW_OUT_OF_BOUNDS | fault, "length {len}");
        assert!(
            (0..QH * WIDTH).all(|i| word(&out, i) == 0x3f80),
            "length {len}"
        );
    }
    // Give the last, partial chunk all the probability. This catches a merge
    // that drops a live tail while still producing finite output.
    keys.fill(0);
    for h in 0..KH {
        keys[(512 * KH + h) * WIDTH] = 0x3f80;
        values[(512 * KH + h) * WIDTH..(512 * KH + h + 1) * WIDTH].fill(0x4040);
    }
    let (status, out) =
        owner.launch(InvocationPhase::Decode, 1, CAP - 1, &query, &keys, &values)?;
    assert_eq!(status, VIEW_OUT_OF_BOUNDS);
    assert!((0..QH * WIDTH).all(|i| word(&out, i) == 0x4040));
    values[(512 * KH + 1) * WIDTH + 7] = 0x7fc1;
    let (status, out) =
        owner.launch(InvocationPhase::Decode, 1, CAP - 1, &query, &keys, &values)?;
    assert_eq!(status, VIEW_OUT_OF_BOUNDS | NONFINITE_VALUE);
    for h in QH / KH..QH {
        assert_eq!(word(&out, h * WIDTH + 7) & 0x7f80, 0x7f80);
    }
    drop(owner);
    service.cleanup_and_close_model()
}

#[test]
#[ignore = "requires NVIDIA SM86 and an explicitly configured FlashInfer MMA v3 library"]
fn mma_decode_preserves_score_output_faults_and_midpoint_on_sm86() -> Result<()> {
    const CAP: usize = 513;
    let diagnostic = CudaDiagnostic::new("flashinfer-mma-decode")?;
    let service = diagnostic.service.clone();
    let owner = prepare_decode(diagnostic, CAP, FlashInferDecodeKind::Sm86MmaV3)?;
    assert_eq!(owner.attention.scratch().count(), 0);
    let launch = |len: usize, q: &[u16], k: &[u16], v: &[u16]| {
        owner.launch(InvocationPhase::Decode, 1, len - 1, q, k, v)
    };
    let mut query = vec![0; QH * WIDTH];
    let mut keys = vec![0; CAP * KH * WIDTH];
    let mut values = vec![0x3f80; keys.len()];

    // Only the last Q head overflows, and only when the finite key at 65 is visible.
    query[(QH - 1) * WIDTH] = 0x7180;
    keys[(65 * KH + KH - 1) * WIDTH] = 0xf180;
    for (len, fault) in [(65, 0), (66, NONFINITE_VALUE)] {
        let (status, output) = launch(len, &query, &keys, &values)?;
        assert_eq!(status, VIEW_OUT_OF_BOUNDS | fault, "length {len}");
        assert!(
            (0..query.len()).all(|i| word(&output, i) == 0x3f80),
            "-Inf score, finite O at length {len}"
        );
    }

    // Last key, partial tile: finite scores, nonfinite O in just the affected GQA group.
    keys.fill(0);
    values.fill(0);
    values[((CAP - 1) * KH + KH - 1) * WIDTH + 7] = 0x7fc1;
    let (status, output) = launch(CAP, &query, &keys, &values)?;
    assert_eq!(status, VIEW_OUT_OF_BOUNDS | NONFINITE_VALUE);
    for i in 0..query.len() {
        if i / WIDTH >= QH - QH / KH && i % WIDTH == 7 {
            let bits = word(&output, i);
            assert!(
                bits & 0x7f80 == 0x7f80 && bits & 0x7f != 0,
                "V-only fault, word {i}"
            );
        } else {
            assert_eq!(word(&output, i), 0, "V-only fault, word {i}");
        }
    }

    sm86_midpoint(&mut query, &mut keys, &mut values);
    let (status, output) = launch(97, &query, &keys, &values)?;
    assert_eq!(status, VIEW_OUT_OF_BOUNDS);
    assert_sm86_midpoint(&output, 0);

    // Finite scores and V, but the unnormalized PV sum overflows before division.
    query.fill(0);
    keys.fill(0);
    values.fill(0x7f7f);
    let (status, output) = launch(2, &query, &keys, &values)?;
    assert_eq!(status, VIEW_OUT_OF_BOUNDS | NONFINITE_VALUE);
    assert!((0..query.len()).all(|i| word(&output, i) == 0x7f80));

    // A genuinely zero denominator selects inverse one, not NaN.
    for head in query.chunks_exact_mut(WIDTH) {
        head[0] = 0x5382;
    }
    for head in keys.chunks_exact_mut(WIDTH) {
        head[0] = 0x3f80;
    }
    values.fill(0x3f80);
    let (status, output) = launch(1, &query, &keys, &values)?;
    assert_eq!(status, VIEW_OUT_OF_BOUNDS);
    assert!((0..query.len()).all(|i| word(&output, i) == 0));

    // Overflowed denominator rescaled by zero: keep NaN and certify O on the queue.
    for head in query.chunks_exact_mut(WIDTH) {
        head[0] = 0x3f80;
    }
    for (i, head) in keys.chunks_exact_mut(WIDTH).enumerate() {
        head[0] = if i / KH < 64 { 0x5100 } else { 0x50b4 };
    }
    values.fill(0);
    let (status, output) = launch(128, &query, &keys, &values)?;
    assert_eq!(status, VIEW_OUT_OF_BOUNDS | NONFINITE_VALUE);
    assert!((0..query.len()).all(|i| word(&output, i) == 0x7fff));
    drop(owner);
    service.cleanup_and_close_model()
}
