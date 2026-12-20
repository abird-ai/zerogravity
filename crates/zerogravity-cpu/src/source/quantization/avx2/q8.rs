//! GGML llamafile tinyBLAS_Q0_AVX::gemm4xN<2>, Q8_0 × Q8_0.
//! Four source rows share one conversion of their FP16 scales. Keep
//! eight independent FP32 accumulators until the horizontal reductions.
use super::*;

pub(in crate::source) fn pairs(
    packs: &[QuantizedActivation; 2],
) -> Option<impl Fn([&[u8]; 4]) -> [[f32; 4]; 2] + '_> {
    if !available() {
        return None;
    }
    let [QuantizedActivation::Small(x), QuantizedActivation::Small(y)] = packs else {
        return None;
    };
    if x.len() != y.len() || !can_sign(x) || !can_sign(y) {
        return None;
    }
    Some(move |rows: [&[u8]; 4]| {
        let weights = rows.map(|row| {
            assert_eq!(row.len(), 34 * x.len());
            row.as_chunks::<34>().0
        });
        // SAFETY: checked AVX2/FMA/F16C, signed activations and row extents.
        unsafe { tile(weights, [x, y]) }
    })
}

#[target_feature(enable = "avx2,fma,f16c")]
fn tile(weights: [&[[u8; 34]]; 4], inputs: [&[Q8SmallBlock]; 2]) -> [[f32; 4]; 2] {
    let mut sums = [[_mm256_setzero_ps(); 4]; 2];
    let [a, b, c, d] = weights;
    let [x, y] = inputs;
    for (((a, b), (c, d)), (x, y)) in a.iter().zip(b).zip(c.iter().zip(d)).zip(x.iter().zip(y)) {
        let blocks = [a, b, c, d];
        let [da, db, dc, dd] = blocks.map(|w| i16::from_le_bytes([w[0], w[1]]));
        let scales = _mm256_cvtph_ps(_mm_setr_epi16(da, db, dc, dd, da, db, dc, dd));
        let [sx, sy] = [x, y].map(|c| _mm256_mul_ps(scales, _mm256_set1_ps(c.d)));
        // SAFETY: each column has 32 signed input bytes.
        let [x, y] = [x, y].map(|c| unsafe { _mm256_loadu_si256(c.qs.as_ptr().cast()) });
        let mut apply = |i: usize, dx, dy| {
            let w = load(blocks[i].last_chunk::<32>().unwrap());
            let abs = _mm256_abs_epi8(w);
            for ((sum, v), scale) in sums.iter_mut().zip([x, y]).zip([dx, dy]) {
                // Each pair fits i16 (2 × 128 × 127).
                let p = _mm256_maddubs_epi16(abs, _mm256_sign_epi8(v, w));
                let dot = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
                sum[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), scale, sum[i]);
            }
        };
        apply(0, _mm256_permute_ps::<0>(sx), _mm256_permute_ps::<0>(sy));
        apply(
            1,
            _mm256_permute_ps::<0x55>(sx),
            _mm256_permute_ps::<0x55>(sy),
        );
        apply(
            2,
            _mm256_permute_ps::<0xaa>(sx),
            _mm256_permute_ps::<0xaa>(sy),
        );
        apply(
            3,
            _mm256_permute_ps::<0xff>(sx),
            _mm256_permute_ps::<0xff>(sy),
        );
    }
    sums.map(|s| s.map(|v| sum8(v)))
}
