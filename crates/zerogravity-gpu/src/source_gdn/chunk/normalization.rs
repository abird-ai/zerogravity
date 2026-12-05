//! One 32-unit cube per `[lane*head, padded row]`.
use super::active_group;
use crate::program_kernels::NONFINITE_VALUE;
use crate::source_arithmetic::{add, div, finite, mul, source_bf16};
use cubecl::prelude::*;

#[cube(launch_unchecked)]
pub(crate) fn normalize_plane32(
    query: &[f32],
    key: &[f32],
    scaled_query: &mut [f32],
    normalized_key: &mut [f32],
    status: &[Atomic<u32>],
    rows: u32,
    #[comptime] heads: usize,
) {
    let at = usize::cast_from(CUBE_POS_X);
    let lane = usize::cast_from(UNIT_POS);
    let t = at % 64usize;
    let dst = at * 128usize;
    if t < usize::cast_from(rows) {
        let src = active_group(at / 64usize, t, rows, heads) * 128usize;
        let mut qs = 0.0f32;
        let mut ks = 0.0f32;
        for block in 0..4usize {
            let d = block * 32usize + lane;
            let q = query[src + d];
            let k = key[src + d];
            qs = add(qs, mul(q, q));
            ks = add(ks, mul(k, k));
            if !source_bf16(q) || !source_bf16(k) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
        let mut parts = Shared::<[f32]>::new_slice(64usize);
        parts[lane] = qs;
        parts[32usize + lane] = ks;
        sync_cube();
        // Eight disjoint left folds per vector, not a pairwise tree.
        if lane < 16usize {
            let i = lane / 8usize * 32usize + lane % 8usize;
            parts[i] = add(
                add(add(parts[i], parts[i + 8usize]), parts[i + 16usize]),
                parts[i + 24usize],
            );
        }
        sync_cube();
        // One lane per vector folds the eight group sums in source order.
        if lane < 2usize {
            let base = lane * 32usize;
            let mut sum = 0.0f32;
            for i in 0..8usize {
                sum = add(sum, parts[base + i]);
            }
            let den = add(sum, f32::reinterpret(0x358637bdu32));
            let inv = div(
                1.0f32,
                f32::cast_from(crate::source_float::widen_source(den).sqrt()),
            );
            parts[base] = inv;
            if !finite(den) || !finite(inv) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
        sync_cube();
        let qi = parts[0usize];
        let ki = parts[32usize];
        for block in 0..4usize {
            let d = block * 32usize + lane;
            let q = mul(mul(query[src + d], qi), f32::reinterpret(0x3db504f3u32));
            let k = mul(key[src + d], ki);
            scaled_query[dst + d] = q;
            normalized_key[dst + d] = k;
            if !finite(q) || !finite(k) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
    } else {
        for block in 0..4usize {
            let d = block * 32usize + lane;
            scaled_query[dst + d] = 0.0f32;
            normalized_key[dst + d] = 0.0f32;
        }
    }
}

#[cfg(test)]
mod tests;
