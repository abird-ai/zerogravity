//! Shared register reductions and word permutations.
use std::arch::x86_64::*;

// GGML quantize_row_q8_0, extended to preserve Q8_K's first-sign rule.
// Inputs are finite. Find the first matching lane only for signed scales.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn peak<const N: usize, const SIGNED: bool>(input: &[f32; N]) -> f32 {
    let chunks = input.as_chunks::<8>().0;
    let abs = |x: &[f32; 8]| {
        // SAFETY: one complete unaligned vector.
        _mm256_andnot_ps(_mm256_set1_ps(-0.), unsafe { _mm256_loadu_ps(x.as_ptr()) })
    };
    const {
        assert!(N.is_multiple_of(32));
    }
    let mut peaks = [_mm256_setzero_ps(); 4];
    for block in chunks.as_chunks::<4>().0 {
        for (peak, x) in peaks.iter_mut().zip(block) {
            *peak = _mm256_max_ps(*peak, abs(x));
        }
    }
    let [a, b, c, d] = peaks;
    let max = _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d));
    let halves = _mm_max_ps(_mm256_castps256_ps128(max), _mm256_extractf128_ps::<1>(max));
    let pairs = _mm_max_ps(halves, _mm_movehl_ps(halves, halves));
    let peak = _mm_cvtss_f32(_mm_max_ss(pairs, _mm_movehdup_ps(pairs)));
    if SIGNED && peak != 0. {
        let target = _mm256_set1_ps(peak);
        for chunk in chunks {
            let mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(abs(chunk), target));
            if mask != 0 {
                return chunk[mask.trailing_zeros() as usize];
            }
        }
    }
    peak
}

/// Eight ordered FP32 lanes: offsets 4, 2, 1 (not two horizontal adds).
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn sum8(lanes: __m256) -> f32 {
    let halves = _mm_add_ps(
        _mm256_castps256_ps128(lanes),
        _mm256_extractf128_ps::<1>(lanes),
    );
    sum4(halves)
}

#[inline]
pub(crate) fn sum4(lanes: __m128) -> f32 {
    // SAFETY: SSE2 is baseline on x86-64.
    unsafe {
        let pairs = _mm_add_ps(lanes, _mm_movehl_ps(lanes, lanes));
        _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps::<0x55>(pairs, pairs)))
    }
}

/// Transpose eight rows of eight 32-bit words.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn transpose8(x: [__m256i; 8]) -> [__m256i; 8] {
    let a = std::array::from_fn::<_, 8, _>(|i| {
        let j = i / 2 * 2;
        if i % 2 == 0 {
            _mm256_unpacklo_epi32(x[j], x[j + 1])
        } else {
            _mm256_unpackhi_epi32(x[j], x[j + 1])
        }
    });
    let b = std::array::from_fn::<_, 8, _>(|i| {
        let j = i / 4 * 4 + (i / 2 % 2);
        if i % 2 == 0 {
            _mm256_unpacklo_epi64(a[j], a[j + 2])
        } else {
            _mm256_unpackhi_epi64(a[j], a[j + 2])
        }
    });
    std::array::from_fn(|i| {
        let j = i % 4;
        if i < 4 {
            _mm256_permute2x128_si256::<0x20>(b[j], b[j + 4])
        } else {
            _mm256_permute2x128_si256::<0x31>(b[j], b[j + 4])
        }
    })
}
