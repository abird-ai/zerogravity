//! Two ZMM registers per GGML dot, with the original 32 independent lanes.
use std::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx512f")]
pub(in crate::ops) fn load(x: &[f32; 16]) -> __m512 {
    // SAFETY: one complete unaligned vector.
    unsafe { _mm512_loadu_ps(x.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(in crate::ops) fn store(x: &mut [f32; 16], v: __m512) {
    // SAFETY: exclusive access to a complete vector.
    unsafe { _mm512_storeu_ps(x.as_mut_ptr(), v) }
}

#[inline]
#[target_feature(enable = "avx2,fma,avx512f")]
pub(in crate::ops) fn reduce(sums: [__m512; 2]) -> f32 {
    let [[a, b], [c, d]] = sums.map(|s| {
        [
            _mm512_castps512_ps256(s),
            _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(s))),
        ]
    });
    super::reduce_dot_avx2([a, b, c, d])
}

// Four queries sharing one or two keys. Do not reassociate across K chunks.
#[inline]
#[target_feature(enable = "avx2,fma,avx512f")]
pub(in crate::ops) fn dots<const N: usize>(
    queries: [&[f32; 256]; 4],
    keys: &[[f32; 256]; N],
) -> [[f32; N]; 4] {
    let mut sums = [[[_mm512_setzero_ps(); 2]; N]; 4];
    for i in 0..16 {
        let k = keys.each_ref().map(|row| load(&row.as_chunks::<16>().0[i]));
        for (row, dots) in queries.iter().zip(&mut sums) {
            let q = load(&row.as_chunks::<16>().0[i]);
            for (dot, key) in dots.iter_mut().zip(k) {
                dot[i % 2] = _mm512_fmadd_ps(q, key, dot[i % 2]);
            }
        }
    }
    sums.map(|row| row.map(|dot| super::finish(reduce(dot), &[], &[])))
}
