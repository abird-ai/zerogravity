//! GGML llamafile tinyBLAS_Q0_AVX products over eight direct inputs.
//! Transpose activation groups, not weights: one four-code dot per
//! column in each vector. Preserve all eight FP32 chains until the end.
use super::*;

#[repr(C, align(32))]
pub(super) struct Slab {
    groups: [[i8; 32]; 8],
    scales: [f32; 8],
    sums: [f32; 8],
}

pub(super) fn prepare(
    kind: StoredTensorEncoding,
    packs: &[QuantizedActivation; 8],
) -> Option<Vec<Slab>> {
    let signed = match kind {
        Quantized(Q4_0 | Q5_0 | Q8_0) => true,
        Quantized(Q4_1 | Q5_1) => false,
        _ => return None,
    };
    let mut cols: [&[Q8SmallBlock]; 8] = [&[]; 8];
    for (dst, pack) in cols.iter_mut().zip(packs) {
        let QuantizedActivation::Small(blocks) = pack else {
            return None;
        };
        // PSIGNB cannot negate -128. Keep the four-column/row fallback.
        if signed && !can_sign(blocks) {
            return None;
        }
        *dst = blocks;
    }
    Some(
        (0..cols[0].len())
            .map(|b| {
                let inputs = cols.map(|col| &col[b]);
                Slab {
                    groups: std::array::from_fn(|g| {
                        let mut group = [0; 32];
                        for (dst, x) in group.as_chunks_mut::<4>().0.iter_mut().zip(inputs) {
                            *dst = x.qs.as_chunks::<4>().0[g];
                        }
                        group
                    }),
                    scales: inputs.map(|x| x.d),
                    sums: inputs.map(|x| x.s),
                }
            })
            .collect(),
    )
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn dot(kind: StoredTensorEncoding, row: &[u8], slabs: &[Slab]) -> [f32; 8] {
    match kind {
        Quantized(Q4_0) => tile::<18>(row, slabs),
        Quantized(Q4_1) => tile::<20>(row, slabs),
        Quantized(Q5_0) => tile::<22>(row, slabs),
        Quantized(Q5_1) => tile::<24>(row, slabs),
        Quantized(Q8_0) => tile::<34>(row, slabs),
        _ => unreachable!("validated small-block columns"),
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn tile<const BYTES: usize>(row: &[u8], slabs: &[Slab]) -> [f32; 8] {
    let mut lanes = [_mm256_setzero_ps(); 8];
    let mut offset = _mm256_setzero_ps();
    for (w, slab) in row.as_chunks::<BYTES>().0.iter().zip(slabs) {
        let d = half(u16::from_le_bytes([w[0], w[1]]));
        // SAFETY: eight complete F32 words in each field.
        let scales = _mm256_mul_ps(_mm256_set1_ps(d), unsafe {
            _mm256_loadu_ps(slab.scales.as_ptr())
        });
        if matches!(BYTES, 20 | 24) {
            let m = half(u16::from_le_bytes([w[2], w[3]]));
            // SAFETY: eight complete F32 words.
            let sums = unsafe { _mm256_loadu_ps(slab.sums.as_ptr()) };
            offset = _mm256_add_ps(offset, _mm256_mul_ps(_mm256_set1_ps(m), sums));
        }
        let codes = if BYTES == 34 {
            *w.last_chunk::<32>().unwrap()
        } else {
            let (low, bias) = small_codes(w);
            // SAFETY: all 32 bytes initialized. The centered codes fit i8.
            unsafe { std::mem::transmute::<__m256i, [u8; 32]>(_mm256_sub_epi8(low, bias)) }
        };
        for (i, lane) in lanes.iter_mut().enumerate() {
            let weights = _mm256_set1_epi32(i32::from_le_bytes(codes.as_chunks::<4>().0[i]));
            // SAFETY: one full group. The largest signed pair is
            // 2 * 128 * 127; unsigned codes are at most 31.
            let x = unsafe { _mm256_loadu_si256(slab.groups[i].as_ptr().cast()) };
            let pair = if matches!(BYTES, 20 | 24) {
                _mm256_maddubs_epi16(weights, x)
            } else {
                _mm256_maddubs_epi16(_mm256_abs_epi8(weights), _mm256_sign_epi8(x, weights))
            };
            let dot = _mm256_madd_epi16(pair, _mm256_set1_epi16(1));
            *lane = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), scales, *lane);
        }
    }
    // Same horizontal tree as sum8, across vectors instead of lanes.
    let [a, b, c, d, e, f, g, h] = lanes;
    let even = _mm256_add_ps(_mm256_add_ps(a, e), _mm256_add_ps(c, g));
    let odd = _mm256_add_ps(_mm256_add_ps(b, f), _mm256_add_ps(d, h));
    let sum = _mm256_add_ps(even, odd);
    finish_k8(if matches!(BYTES, 20 | 24) {
        _mm256_add_ps(sum, offset)
    } else {
        sum
    })
}
