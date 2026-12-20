//! Bounded token-axis PV. GGML llamafile FP32 port (license in source_f32).
//! Retained for layouts where packing is amortized; not selected by default.

use super::{AttentionValueRegion, finish_tile};
use crate::avx2::transpose8;
use std::arch::x86_64::*;

// GGML llamafile tinyBLAS::gemm_bloc, four channels by three heads.
// Each register keeps the same eight token lanes across all panels.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn packed_dots<const N: usize, const C: usize>(
    sums: &mut [[__m256; C]; N],
    x: &[[__m256; C]; 8],
    weights: &[[__m256; 8]; N],
) {
    for c in 0..C / 4 {
        let mut tile = sums.each_ref().map(|h| h.as_chunks::<4>().0[c]);
        for t in 0..8 {
            let w = weights.each_ref().map(|p| p[t]);
            for (i, &v) in x[t].as_chunks::<4>().0[c].iter().enumerate() {
                for h in 0..N {
                    tile[h][i] = _mm256_fmadd_ps(v, w[h], tile[h][i]);
                }
            }
        }
        for (h, part) in sums.iter_mut().zip(tile) {
            h.as_chunks_mut::<4>().0[c] = part;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn tile<const HEADS: usize, const C: usize>(
    r: AttentionValueRegion<'_>,
    probabilities: [&[f32]; HEADS],
    start: usize,
) -> [[f32; C]; HEADS] {
    const { assert!(C.is_multiple_of(8)) };
    let mut sums = [[_mm256_setzero_ps(); C]; HEADS];
    let common = probabilities[0].len() / 64 * 64;
    for p in (0..common).step_by(64) {
        // Transpose only the current channel strip, never the retained KV.
        let mut x = [[_mm256_setzero_ps(); C]; 8];
        for (g, group) in x.iter_mut().enumerate() {
            let first = p + 8 * g;
            let rows = r.values[first..]
                .first_chunk::<8>()
                .unwrap()
                .each_ref()
                .map(|v| v[start..].first_chunk::<C>().unwrap());
            for (j, block) in group.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let bits = rows.map(|v| {
                    // SAFETY: each block contains eight complete FP32 words.
                    unsafe { _mm256_loadu_si256(v.as_chunks::<8>().0[j].as_ptr().cast()) }
                });
                *block = transpose8(bits).map(|v| _mm256_castsi256_ps(v));
            }
        }
        let w = probabilities.map(|row| {
            let panel = row[p..].first_chunk::<64>().unwrap();
            std::array::from_fn(|i| {
                // SAFETY: eight complete vectors per panel.
                unsafe { _mm256_loadu_ps(panel.as_ptr().add(8 * i)) }
            })
        });
        let (tiles, tail) = sums.as_chunks_mut::<3>();
        let (weights, rem) = w.as_chunks::<3>();
        for (tile, weights) in tiles.iter_mut().zip(weights) {
            packed_dots(tile, &x, weights);
        }
        for (s, p) in tail.iter_mut().zip(rem) {
            packed_dots(std::array::from_mut(s), &x, std::array::from_ref(p));
        }
    }
    std::array::from_fn(|h| {
        let mut lanes = [[0.; C]; 8];
        for (j, block) in sums[h].as_chunks::<8>().0.iter().enumerate() {
            let values = transpose8(block.map(|v| _mm256_castps_si256(v)));
            for (dst, v) in lanes.iter_mut().zip(values) {
                // SAFETY: one complete eight-word destination.
                unsafe {
                    _mm256_storeu_si256(dst.as_chunks_mut::<8>().0[j].as_mut_ptr().cast(), v)
                };
            }
        }
        finish_tile(r, None, [probabilities[h]], start, common, &mut [lanes])[0]
    })
}
