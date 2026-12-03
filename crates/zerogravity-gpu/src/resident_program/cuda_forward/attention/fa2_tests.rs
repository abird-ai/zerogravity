use super::{
    WIDTH,
    test_support::{KH, ProviderCase, QH, word},
};
use crate::{
    cuda::test_support::CudaDiagnostic,
    physical_service::ObservedCudaDevice,
    program_kernels::{NONFINITE_VALUE, VIEW_OUT_OF_BOUNDS},
    resident_program::cuda_forward::attention_plan::CheckedAttentionLibraries,
};
use cubecl::cuda::FlashAttentionLibrary;
use std::path::PathBuf;
use zerogravity_core::{Result, accelerator::program::InvocationPhase};

#[test]
#[ignore = "requires NVIDIA CUDA and an explicitly configured FA2 v3 library"]
fn fa2_causal_overflow_status_on_nvidia() -> Result<()> {
    const CAP: usize = 128;
    let path = PathBuf::from(
        std::env::var_os("ZEROGRAVITY_FLASH_ATTN_LIBRARY").expect("set the trusted FA2 v3 path"),
    );
    assert!(path.is_absolute(), "FA2 v3 path must be absolute");
    // SAFETY: the operator explicitly supplies the trusted v3 DSO for this ignored test.
    let library = unsafe { FlashAttentionLibrary::load(&path) }.unwrap();
    let diagnostic = CudaDiagnostic::new("fa2-causal-status")?;
    let service = diagnostic.service.clone();
    library
        .check_compatible(service.pinned_cuda_queue()?)
        .unwrap();
    let device = ObservedCudaDevice::select(&service.physical_owner().device())?;
    let owner = ProviderCase::prepare(
        diagnostic,
        CAP,
        CheckedAttentionLibraries {
            fa2: Some((library, 64 * QH * size_of::<f32>())),
            #[cfg(feature = "cuda-flashinfer")]
            flashinfer: None,
        },
    )?;
    let launch = |rows, base, q: &[u16], k: &[u16], v: &[u16]| {
        owner.launch(InvocationPhase::Prefill, rows, base, q, k, v)
    };
    let mut keys = vec![0; CAP * KH * WIDTH];
    let mut values = vec![0; keys.len()];
    for head in 0..KH {
        keys[(KH + head) * WIDTH] = 0xf180; // -2^100
    }
    values[..KH * WIDTH].fill(0x3f80);
    values[KH * WIDTH..2 * KH * WIDTH].fill(0x4040);
    // Move +2^100 between rows: the overflowing dot is causal-visible or masked.
    for (q_row, added_status, last_word) in [(1, NONFINITE_VALUE, 0x3f80), (0, 0, 0x4000)] {
        let mut query = vec![0; 2 * QH * WIDTH];
        for head in 0..QH {
            query[(q_row * QH + head) * WIDTH] = 0x7180;
        }
        let (status, output) = launch(2, 0, &query, &keys, &values)?;
        assert_eq!(status, VIEW_OUT_OF_BOUNDS | added_status, "Q row {q_row}");
        for i in 0..query.len() {
            let expected = if i < QH * WIDTH { 0x3f80 } else { last_word };
            assert_eq!(word(&output, i), expected, "Q row {q_row}, word {i}");
        }
    }

    // Finite scores, but active V is NaN or the finite PV accumulator overflows.
    keys.fill(0);
    let query = vec![0; 2 * QH * WIDTH];
    for (first_row, value) in [(1, 0x7fc1), (0, 0x7f7f)] {
        values[..2 * KH * WIDTH].fill(0x3f80);
        for row in first_row..2 {
            values[(row * KH + 1) * WIDTH + 63] = value;
        }
        let (status, output) = launch(2, 0, &query, &keys, &values)?;
        assert_eq!(
            status,
            VIEW_OUT_OF_BOUNDS | NONFINITE_VALUE,
            "V={value:#06x}"
        );
        for head in QH / KH..QH {
            assert_eq!(
                word(&output, (QH + head) * WIDTH + 63) & 0x7f80,
                0x7f80,
                "V={value:#06x}, head {head}"
            );
        }
    }

    // Two sparse V lanes straddle BF16 midpoints at the measured SM86 reciprocal.
    let mut query = vec![0; 18 * QH * WIDTH];
    for head in query.chunks_exact_mut(WIDTH) {
        head[0] = 0x3f80;
    }
    for (i, head) in keys.chunks_exact_mut(WIDTH).enumerate() {
        let k = i / KH;
        head[0] = if k == 2 {
            0
        } else if k == 0 || (k >= 64 && k % 8 < 2) {
            0xbc80
        } else {
            0xc500
        }; // -1/64 or -2048
    }
    values.fill(0);
    for head in 0..KH {
        let a = head * WIDTH;
        let b = (2 * KH + head) * WIDTH;
        values[a..a + 2].copy_from_slice(&[0x4193, 0x41af]);
        values[b..b + 2].copy_from_slice(&[0x3d2d, 0xbcbf]);
    }
    let (status, output) = launch(18, 80, &query, &keys, &values)?;
    assert_eq!(status, VIEW_OUT_OF_BOUNDS);
    if device.compute_capability == (8, 6) {
        for head in 0..QH {
            let i = (16 * QH + head) * WIDTH; // absolute row 96
            assert_eq!(
                [word(&output, i), word(&output, i + 1)],
                [0x3fd7, 0x3fff],
                "row 96, head {head}"
            );
        }

        // All operands are finite. For the last seven rows the carried sum overflows,
        // then the older tile rescales it by zero. A NaN denominator is not an empty row.
        let mut query = vec![0; 64 * QH * WIDTH];
        for head in query.chunks_exact_mut(WIDTH) {
            head[0] = 0x3f80;
        }
        for (i, head) in keys.chunks_exact_mut(WIDTH).enumerate() {
            head[0] = if i / KH < 64 { 0x5100 } else { 0x50b4 };
        }
        values.fill(0);
        let (status, output) = launch(64, 64, &query, &keys, &values)?;
        assert_eq!(status, VIEW_OUT_OF_BOUNDS | NONFINITE_VALUE);
        for i in 0..query.len() {
            let bits = word(&output, i);
            if i / (QH * WIDTH) < 57 {
                assert_eq!(bits, 0);
            } else {
                assert!(bits & 0x7f80 == 0x7f80 && bits & 0x007f != 0);
            }
        }
    }
    drop(owner);
    service.cleanup_and_close_model()
}
