//! Exact long-row PV: one wave per original accumulation stripe and dimension
//! tile. Heads sharing a KV head reuse the same value load.
use super::active::{accumulate_value, normalize_scores, rounded_probability};
use crate::{
    program_kernels::NONFINITE_VALUE,
    source_arithmetic::{add_normal, bf16, finite},
};
use cubecl::prelude::*;

/// In-place BF16 probabilities in the existing compact score plane.
#[cube(launch_unchecked)]
pub(super) fn probability_rows(scores: &mut [f32], status: &[Atomic<u32>], tokens: u32) {
    let tokens = usize::cast_from(tokens);
    let start = usize::cast_from(CUBE_POS_X) * tokens;
    let lane = usize::cast_from(UNIT_POS);
    let mut tile = Shared::<[f32]>::new_slice(256usize);
    let (inv, e) = normalize_scores(scores, status, start, tokens, lane, &mut tile);
    let blocks = tokens.div_ceil(256usize);
    for block in 0..blocks {
        let first = block * 256usize;
        if first + lane < tokens {
            let mut x = e;
            if block + 1usize < blocks {
                x = scores[start + first + lane];
            }
            scores[start + first + lane] = rounded_probability(x, inv, status);
        }
    }
}

/// Four waves independently accumulate the four source strides. Stripe zero
/// alone handles the terminal remainder. Combine in the original left fold.
/// All participating query heads use the same KV head, no state repacking.
#[cube(launch_unchecked)]
pub(super) fn grouped_pv(
    probabilities: &[f32],
    values: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    zero: &[f32],
    tokens: u32,
    row: u32,
    #[comptime] heads: usize,
    #[comptime] kv_heads: usize,
    #[comptime] tile_heads: usize,
) {
    let tokens = usize::cast_from(tokens);
    let lane = usize::cast_from(UNIT_POS);
    let stripe = lane / 32usize;
    let dimension = usize::cast_from(CUBE_POS_Y) * 32usize + lane % 32usize;
    let group = usize::cast_from(CUBE_POS_X) * tile_heads;
    let kv = group % heads / (heads / kv_heads);
    let stride = kv_heads * 256usize;
    let index = kv * 256usize + dimension;
    let z = zero[0];
    let mut carry = Array::<f32>::new(tile_heads);
    #[unroll]
    for h in 0..tile_heads {
        carry[h] = z;
    }
    for block in 0..tokens / 4usize {
        let t = block * 4usize + stripe;
        let v = values[t * stride + index];
        #[unroll]
        for h in 0..tile_heads {
            let p = probabilities[(group + h) * tokens + t];
            carry[h] = accumulate_value(v, p, carry[h], status);
        }
    }
    if stripe == 0usize {
        for t in tokens / 4usize * 4usize..tokens {
            let v = values[t * stride + index];
            #[unroll]
            for h in 0..tile_heads {
                let p = probabilities[(group + h) * tokens + t];
                carry[h] = accumulate_value(v, p, carry[h], status);
            }
        }
    }
    let mut partial = Shared::<[f32]>::new_slice(tile_heads * 128usize);
    #[unroll]
    for h in 0..tile_heads {
        partial[h * 128usize + lane] = carry[h];
    }
    sync_cube();
    if stripe == 0usize {
        #[unroll]
        for h in 0..tile_heads {
            let at = h * 128usize + lane;
            let mut x = partial[at];
            if tokens != 1usize {
                x = add_normal(
                    add_normal(add_normal(x, partial[at + 32usize]), partial[at + 64usize]),
                    partial[at + 96usize],
                );
            }
            let y = bf16(x);
            output[(usize::cast_from(row) * heads + group + h) * 256usize + dimension] = y;
            if !finite(y) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
    }
}
