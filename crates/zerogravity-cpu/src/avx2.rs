//! Word permutations shared by quantized activation and FP32 value panels.
use std::arch::x86_64::*;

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
