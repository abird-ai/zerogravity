//! Float GGUF dots over the original weights. Keep each input's GGML tree.
use super::{GgmlBatch, sum8};
use std::arch::x86_64::*;
use zerogravity_core::encoding::ScalarDType;

pub(super) fn supports(width: usize, batch: GgmlBatch) -> bool {
    match batch {
        GgmlBatch::Matrix => width.is_multiple_of(8),
        GgmlBatch::Vector => width.is_multiple_of(32),
        _ => false,
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn columns<const N: usize>(
    kind: ScalarDType,
    row: &[u8],
    inputs: [&[f32]; N],
    batch: GgmlBatch,
) -> [f32; N] {
    match kind {
        ScalarDType::F32 => project::<4, false, N>(row, inputs, batch),
        ScalarDType::F16 => project::<2, false, N>(row, inputs, batch),
        ScalarDType::Bf16 => project::<2, true, N>(row, inputs, batch),
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn project<const BYTES: usize, const BF16: bool, const N: usize>(
    row: &[u8],
    inputs: [&[f32]; N],
    batch: GgmlBatch,
) -> [f32; N] {
    let width = inputs[0].len();
    assert!(
        supports(width, batch)
            && row.len() / BYTES == width
            && inputs.iter().all(|x| x.len() == width)
    );
    let row = row.as_ptr();
    let inputs = inputs.map(<[f32]>::as_ptr);
    if batch == GgmlBatch::Matrix {
        let mut sums = [_mm256_setzero_ps(); N];
        for i in (0..width).step_by(8) {
            // SAFETY: all slices contain this complete eight-element block.
            unsafe {
                let w = weights::<BYTES, BF16>(row.add(i * BYTES));
                for (sum, x) in sums.iter_mut().zip(inputs) {
                    *sum = _mm256_fmadd_ps(w, activation::<BF16>(x.add(i)), *sum);
                }
            }
        }
        return sums.map(|sum| sum8(sum));
    }

    let mut sums = [[_mm256_setzero_ps(); N]; 4];
    for base in (0..width).step_by(32) {
        for (r, bank) in sums.iter_mut().enumerate() {
            let i = base + r * 8;
            // SAFETY: a complete 32-element block contains all four banks.
            unsafe {
                let w = weights::<BYTES, BF16>(row.add(i * BYTES));
                for (sum, x) in bank.iter_mut().zip(inputs) {
                    let a = activation::<BF16>(x.add(i));
                    *sum = if BF16 {
                        _mm256_add_ps(*sum, _mm256_mul_ps(w, a))
                    } else {
                        _mm256_fmadd_ps(w, a, *sum)
                    };
                }
            }
        }
    }
    let [a, b, c, d] = sums;
    std::array::from_fn(|i| {
        let lanes = if BYTES == 2 && !BF16 {
            _mm256_add_ps(_mm256_add_ps(a[i], b[i]), _mm256_add_ps(c[i], d[i]))
        } else {
            _mm256_add_ps(_mm256_add_ps(a[i], c[i]), _mm256_add_ps(b[i], d[i]))
        };
        if BYTES == 4 {
            // F32 vec_dot uses two horizontal adds, unlike the float matrix dot.
            let halves = _mm_add_ps(
                _mm256_castps256_ps128(lanes),
                _mm256_extractf128_ps::<1>(lanes),
            );
            let pairs = _mm_hadd_ps(halves, halves);
            _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs))
        } else {
            sum8(lanes)
        }
    })
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn weights<const BYTES: usize, const BF16: bool>(ptr: *const u8) -> __m256 {
    // SAFETY: the caller provides eight complete, possibly unaligned words.
    unsafe {
        if BYTES == 4 {
            _mm256_loadu_ps(ptr.cast())
        } else {
            let words = _mm_loadu_si128(ptr.cast());
            if BF16 {
                _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(words)))
            } else {
                _mm256_cvtph_ps(words)
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn activation<const BF16: bool>(ptr: *const f32) -> __m256 {
    // SAFETY: the caller provides eight complete, possibly unaligned values.
    let x = unsafe { _mm256_loadu_ps(ptr) };
    if !BF16 {
        return x;
    }
    let bits = _mm256_castps_si256(x);
    let odd = _mm256_and_si256(_mm256_srli_epi32::<16>(bits), _mm256_set1_epi32(1));
    let rounded = _mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7fff), odd));
    _mm256_castsi256_ps(_mm256_and_si256(rounded, _mm256_set1_epi32(-65536)))
}
