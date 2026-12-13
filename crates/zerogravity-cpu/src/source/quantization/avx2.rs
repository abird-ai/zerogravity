//! Direct GGUF blocks. Same integer groups and floating reduction as the
//! portable source dots; no repack, widened weight cache or activation change.
use super::{AffineKBlock, Q8KBlock, Q8SmallBlock};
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
    let result = sum8(lanes);
    if BYTES == 20 { result + offset } else { result }
}

#[target_feature(enable = "avx2")]
fn sum8(lanes: __m256) -> f32 {
    let halves = _mm_add_ps(
        _mm256_castps256_ps128(lanes),
        _mm256_extractf128_ps::<1>(lanes),
    );
    sum4(halves)
}

fn sum4(lanes: __m128) -> f32 {
    // SAFETY: SSE2 is baseline on x86-64.
    unsafe {
        let pairs = _mm_add_ps(lanes, _mm_movehl_ps(lanes, lanes));
        _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps::<0x55>(pairs, pairs)))
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn dot_k(kind: StoredTensorEncoding, row: &[u8], blocks: &[Q8KBlock]) -> f32 {
    match kind {
        StoredTensorEncoding::Quantized(QuantScheme::Q4K) => affine_k(
            row.as_chunks::<144>().0.iter().map(AffineKBlock::q4),
            blocks,
        ),
        StoredTensorEncoding::Quantized(QuantScheme::Q5K) => affine_k(
            row.as_chunks::<176>().0.iter().map(AffineKBlock::q5),
            blocks,
        ),
        StoredTensorEncoding::Quantized(QuantScheme::Q6K) => q6_k(row, blocks),
        _ => unreachable!("validated Q8_K activation"),
    }
}

#[target_feature(enable = "avx2")]
fn load(bytes: &[u8; 32]) -> __m256i {
    // SAFETY: one complete vector, no alignment requirement.
    unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
}

#[target_feature(enable = "avx2")]
fn sums(a: &Q8KBlock) -> __m256i {
    // SAFETY: exactly sixteen i16 sums.
    unsafe { _mm256_loadu_si256(a.sums.as_ptr().cast()) }
}

#[target_feature(enable = "avx2")]
fn products(codes: __m256i, x: &[i8; 32], scale: __m256i) -> __m256i {
    // SAFETY: one complete group. Two 6-bit codes times signed bytes
    // fit i16 before multiplying by the subscale and widening to i32.
    let q = unsafe { _mm256_loadu_si256(x.as_ptr().cast()) };
    _mm256_madd_epi16(_mm256_maddubs_epi16(codes, q), scale)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn affine_k<'a>(weights: impl Iterator<Item = AffineKBlock<'a>>, blocks: &[Q8KBlock]) -> f32 {
    let mut lanes = _mm256_setzero_ps();
    let mut mins = _mm_setzero_ps();
    let mask = _mm256_set1_epi8(15);
    for (w, a) in weights.zip(blocks) {
        let bases = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from_le_bytes(w.bases)));
        let d = a.d * _mm_cvtss_f32(bases);
        let dm = -a.d * _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(bases, bases));
        let s = sums(a);
        let sums32 = _mm_hadd_epi16(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
        let m = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_le_bytes(w.mins)));
        let correction = _mm_madd_epi16(sums32, m);
        if w.high.is_some() {
            let pairs = _mm_add_epi32(correction, _mm_srli_si128::<8>(correction));
            let total = _mm_add_epi32(pairs, _mm_srli_si128::<4>(pairs));
            mins = _mm_fmadd_ss(_mm_set_ss(dm), _mm_cvtepi32_ps(total), mins);
        } else {
            mins = _mm_fmadd_ps(_mm_set1_ps(dm), _mm_cvtepi32_ps(correction), mins);
        }
        let mut dot = _mm256_setzero_si256();
        let mut high = w.high.map_or(_mm256_setzero_si256(), |h| load(h));
        let inputs = a.qs.as_chunks::<32>().0;
        for (pair, bytes) in w.low.as_chunks::<32>().0.iter().enumerate() {
            let v = load(bytes);
            for (half, bits) in [v, _mm256_srli_epi16::<4>(v)].into_iter().enumerate() {
                let group = 2 * pair + half;
                let mut codes = _mm256_and_si256(bits, mask);
                if w.high.is_some() {
                    let bit = _mm256_and_si256(high, _mm256_set1_epi8(1));
                    codes = _mm256_or_si256(codes, _mm256_slli_epi16::<4>(bit));
                    high = _mm256_srli_epi16::<1>(high);
                }
                let scale = _mm256_set1_epi16(i16::from(w.scales[group]));
                dot = _mm256_add_epi32(dot, products(codes, &inputs[group], scale));
            }
        }
        lanes = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(dot), lanes);
    }
    sum8(lanes) + sum4(mins)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn q6_k(row: &[u8], blocks: &[Q8KBlock]) -> f32 {
    let mut lanes = _mm256_setzero_ps();
    for (w, a) in row.as_chunks::<210>().0.iter().zip(blocks) {
        let d = i32::from(u16::from_le_bytes([w[208], w[209]]));
        let scale = a.d * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d)));
        let scales: &[u8; 16] = w[192..208].try_into().unwrap();
        // SAFETY: sixteen signed subscales. Correction pairs contiguous
        // groups of 16; products use four consecutive codes per lane.
        let sub = unsafe { _mm_loadu_si128(scales.as_ptr().cast()) };
        let offsets = _mm256_madd_epi16(sums(a), _mm256_cvtepi8_epi16(sub));
        let mut dot = _mm256_setzero_si256();
        let planes = w.as_chunks::<32>().0;
        let inputs = a.qs.as_chunks::<32>().0;
        for half in 0..2 {
            let mut high = load(&planes[4 + half]);
            let x = load(&planes[2 * half]);
            let y = load(&planes[2 * half + 1]);
            for (j, v) in [x, y, _mm256_srli_epi16::<4>(x), _mm256_srli_epi16::<4>(y)]
                .into_iter()
                .enumerate()
            {
                let lo = _mm256_and_si256(v, _mm256_set1_epi8(15));
                let hi = _mm256_and_si256(high, _mm256_set1_epi8(3));
                high = _mm256_srli_epi16::<2>(high);
                let codes = _mm256_or_si256(lo, _mm256_slli_epi16::<4>(hi));
                let g = 4 * half + j;
                let subscales = _mm256_set_m128i(
                    _mm_set1_epi16(i16::from(scales[2 * g + 1] as i8)),
                    _mm_set1_epi16(i16::from(scales[2 * g] as i8)),
                );
                dot = _mm256_add_epi32(dot, products(codes, &inputs[g], subscales));
            }
        }
        dot = _mm256_sub_epi32(dot, _mm256_slli_epi32::<5>(offsets));
        lanes = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(dot), lanes);
    }
    sum8(lanes)
}
