use super::{
    WIDTH,
    test_support::{KH, ProviderCase, QH, word},
};
use crate::{
    cuda::test_support::CudaDiagnostic,
    program_kernels::{NONFINITE_VALUE, VIEW_OUT_OF_BOUNDS},
    resident_program::cuda_forward::attention_plan::CheckedAttentionLibraries,
};
use cubecl::cuda::{Bf16FlashInferDecode, FlashInferLibrary};
use std::path::PathBuf;
use zerogravity_core::{Result, accelerator::program::InvocationPhase};

#[test]
#[ignore = "requires NVIDIA CUDA and an explicitly configured FlashInfer v2 library"]
fn decode_preserves_visible_faults_across_partition_on_nvidia() -> Result<()> {
    const CAP: usize = 513;
    let path = PathBuf::from(
        std::env::var_os("ZEROGRAVITY_FLASHINFER_LIBRARY")
            .expect("set the trusted FlashInfer v2 path"),
    );
    let diagnostic = CudaDiagnostic::new("flashinfer-decode-status")?;
    let service = diagnostic.service.clone();
    let op = Bf16FlashInferDecode::new(1, CAP, QH, KH, super::SCALE).unwrap();
    // SAFETY: the operator supplies the trusted native provider for this ignored test.
    let library =
        unsafe { FlashInferLibrary::prepare(&path, service.pinned_cuda_queue()?, op) }.unwrap();
    let owner = ProviderCase::prepare(
        diagnostic,
        CAP,
        CheckedAttentionLibraries {
            #[cfg(feature = "cuda-flash-attn")]
            fa2: None,
            flashinfer: Some((library, op.scratch_bytes())),
        },
    )?;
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
