//! Direct GGUF blocks. Same integer groups and floating reduction as the
//! portable source dots; no repack, widened weight cache or activation change.
use super::Q8SmallBlock;
use std::arch::x86_64::*;
use zerogravity_core::encoding::{QuantScheme, StoredTensorEncoding};

pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn dot(
    kind: StoredTensorEncoding,
    repacked: bool,
    row: &[u8],
    blocks: &[Q8SmallBlock],
) -> f32 {
    match kind {
        StoredTensorEncoding::Quantized(QuantScheme::Q4_0) if repacked => {
            small::<18, true>(row, blocks)
        }
        StoredTensorEncoding::Quantized(QuantScheme::Q4_0) => small::<18, false>(row, blocks),
        StoredTensorEncoding::Quantized(QuantScheme::Q4_1) => small::<20, false>(row, blocks),
        StoredTensorEncoding::Quantized(QuantScheme::Q8_0) => small::<34, false>(row, blocks),
        _ => unreachable!("validated small-block activation"),
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn small<const BYTES: usize, const SINGLE: bool>(row: &[u8], blocks: &[Q8SmallBlock]) -> f32 {
    let mut lanes = _mm256_setzero_ps();
    let mut sum = 0.0f32;
    let mut offset = 0.0f32;
    let ones = _mm256_set1_epi16(1);
    for (w, a) in row.as_chunks::<BYTES>().0.iter().zip(blocks) {
        // Only Q4_1 has two half words. Never convert packed codes as FP16.
        let header = if BYTES == 20 {
            i32::from_le_bytes(w[..4].try_into().unwrap())
        } else {
            i32::from(u16::from_le_bytes([w[0], w[1]]))
        };
        let scales = _mm_cvtph_ps(_mm_cvtsi32_si128(header));
        let scale = _mm_cvtss_f32(scales) * a.d;
        // SAFETY: exactly 32 activation bytes; loads tolerate any alignment.
        let x = unsafe { _mm256_loadu_si256(a.qs.as_ptr().cast()) };
        let (codes, bias) = if BYTES == 34 {
            // Signed w = (w & 127) - (w & 128). Both unsigned parts
            // times signed pairs fit i16, even for -128 * -128. Widen
            // before subtracting, as the corrected pair may not fit.
            let packed = w.last_chunk::<32>().unwrap();
            // SAFETY: exactly 32 bytes, unaligned.
            let v = unsafe { _mm256_loadu_si256(packed.as_ptr().cast()) };
            let sign = _mm256_set1_epi8(i8::MIN);
            (_mm256_andnot_si256(sign, v), _mm256_and_si256(sign, v))
        } else {
            let packed = w.last_chunk::<16>().unwrap();
            // SAFETY: exactly 16 bytes, unaligned.
            let v = unsafe { _mm_loadu_si128(packed.as_ptr().cast()) };
            let both = _mm256_set_m128i(_mm_srli_epi16::<4>(v), v);
            let bias = if BYTES == 20 {
                offset += _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(scales, scales)) * a.s;
                0
            } else {
                8
            };
            (
                _mm256_and_si256(both, _mm256_set1_epi8(15)),
                _mm256_set1_epi8(bias),
            )
        };
        let products = _mm256_madd_epi16(_mm256_maddubs_epi16(codes, x), ones);
        let correction = _mm256_madd_epi16(_mm256_maddubs_epi16(bias, x), ones);
        let dot = _mm256_sub_epi32(products, correction);
        if SINGLE {
            let halves = _mm_add_epi32(
                _mm256_castsi256_si128(dot),
                _mm256_extracti128_si256::<1>(dot),
            );
            let pairs = _mm_add_epi32(halves, _mm_srli_si128::<8>(halves));
            let total = _mm_cvtsi128_si32(_mm_add_epi32(pairs, _mm_srli_si128::<4>(pairs)));
            sum = (total as f32).mul_add(scale, sum);
        } else {
            lanes = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(scale), lanes);
        }
    }
    if SINGLE {
        return sum;
    }
    let halves = _mm_add_ps(
        _mm256_castps256_ps128(lanes),
        _mm256_extractf128_ps::<1>(lanes),
    );
    let pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    let result = _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps::<0x55>(pairs, pairs)));
    if BYTES == 20 { result + offset } else { result }
}
