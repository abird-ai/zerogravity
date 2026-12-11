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
pub(super) fn probability_rows(
    scores: &mut [f32],
    status: &[Atomic<u32>],
    tokens: u32,
    #[comptime] packed: bool,
    #[comptime] ieee: bool,
    #[comptime] temporal: bool,
) {
    let tokens = usize::cast_from(tokens);
    probability_body(
        scores,
        status,
        usize::cast_from(CUBE_POS_X) * tokens,
        tokens,
        packed,
        ieee,
        temporal,
    );
}

#[cube]
fn probability_body(
    scores: &mut [f32],
    status: &[Atomic<u32>],
    start: usize,
    tokens: usize,
    #[comptime] packed: bool,
    #[comptime] ieee: bool,
    #[comptime] temporal: bool,
) {
    let lane = usize::cast_from(UNIT_POS);
    let mut tile = Shared::<[f32]>::new_slice(256usize);
    let (inv, e) = normalize_scores(scores, status, start, tokens, lane, &mut tile, ieee);
    let blocks = tokens.div_ceil(256usize);
    for block in 0..blocks {
        let first = block * 256usize;
        let mut probability = 0.0f32;
        if first + lane < tokens {
            let mut x = e;
            if block + 1usize < blocks {
                x = scores[start + first + lane];
            }
            probability = rounded_probability(x, inv, status, ieee);
        }
        if comptime!(temporal) {
            // All reads of this exponent tile precede its in-place
            // permutation. Complete 16-token tiles preserve source stripes.
            if comptime!(packed) {
                let other = plane_shuffle_xor(probability, 4u32);
                sync_cube();
                if lane % 8usize < 4usize && first + lane < tokens {
                    let word = (u32::reinterpret(probability) >> 16u32)
                        | (u32::reinterpret(other) & 0xffff0000u32);
                    let at = (first + lane) / 16usize * 8usize
                        + (lane % 4usize) * 2usize
                        + (lane % 16usize) / 8usize;
                    scores[start + at] = f32::reinterpret(word);
                }
            } else if comptime!(ieee) {
                // The 4x4 transpose is an involution entirely within each
                // complete 16-lane tile. Gather in-register on the qualified
                // native wave, then write contiguous words. No other wave
                // reads or writes this tile, so no workgroup barrier is needed.
                let local = UNIT_POS_PLANE;
                let source = local / 16u32 * 16u32 + (local % 4u32) * 4u32 + (local % 16u32) / 4u32;
                let reordered = plane_shuffle(probability, source);
                if first + lane < tokens {
                    scores[start + first + lane] = reordered;
                }
            } else {
                sync_cube();
                if first + lane < tokens {
                    let at = (first + lane) / 16usize * 16usize
                        + (lane % 4usize) * 4usize
                        + (lane % 16usize) / 4usize;
                    scores[start + at] = probability;
                }
            }
        } else if comptime!(packed) {
            // Keep the original pitch; pack pairs into each group's first half.
            // Complete every tile's reads before stores: later waves can
            // otherwise overtake reads of the earlier exponent tiles.
            let other = plane_shuffle_xor(probability, 1u32);
            sync_cube();
            if lane % 2usize == 0usize && first + lane < tokens {
                let word = (u32::reinterpret(probability) >> 16u32)
                    | (u32::reinterpret(other) & 0xffff0000u32);
                scores[start + (first + lane) / 2usize] = f32::reinterpret(word);
            }
        } else if first + lane < tokens {
            scores[start + first + lane] = probability;
        }
    }
}

// One exact softmax per original head/member; no padded score participates.
#[cfg(all(feature = "hip-source", target_os = "linux"))]
#[allow(clippy::manual_is_multiple_of)] // CubeCL scalar lowering.
#[cube(launch_unchecked)]
pub(super) fn probability_members(
    scores: &mut [f32],
    status: &[Atomic<u32>],
    frontiers: &Sequence<u32>,
    batch: u32,
    #[comptime] heads: usize,
) {
    let member = usize::cast_from(CUBE_POS_Y);
    let mut tokens = 0usize;
    let mut offset = 0usize;
    #[unroll]
    for m in 0..frontiers.len() {
        let n = usize::cast_from(frontiers[m]);
        if m < member {
            offset += n * heads * batch as usize;
        }
        if m == member {
            tokens = n;
        }
    }
    let start = offset + usize::cast_from(CUBE_POS_X) * tokens;
    if tokens % 16usize == 0usize {
        probability_body(scores, status, start, tokens, false, true, true);
    } else {
        probability_body(scores, status, start, tokens, false, true, false);
    }
}

#[allow(clippy::manual_is_multiple_of)] // CubeCL expands scalar modulo.
#[cube]
fn probability_at(
    probabilities: &[f32],
    group: usize,
    tokens: usize,
    token: usize,
    #[comptime] packed: bool,
) -> f32 {
    if comptime!(packed) {
        let word = u32::reinterpret(probabilities[group * tokens + token / 2usize]);
        let bits = if token % 2usize == 0usize {
            word << 16u32
        } else {
            word & 0xffff0000u32
        };
        f32::reinterpret(bits)
    } else {
        probabilities[group * tokens + token]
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
    #[comptime] tile_rows: usize,
    #[comptime] packed: bool,
) {
    let tokens = usize::cast_from(tokens);
    let lane = usize::cast_from(UNIT_POS);
    let stripe = lane / 32usize;
    let dimension = usize::cast_from(CUBE_POS_Y) * 32usize + lane % 32usize;
    let group = crate::source_attention::rows::first_group(
        usize::cast_from(CUBE_POS_X),
        heads,
        tile_heads,
        tile_rows,
    );
    let kv = group % heads / (heads / kv_heads);
    let stride = kv_heads * 256usize;
    let index = kv * 256usize + dimension;
    let z = zero[0];
    let mut carry = Array::<f32>::new(tile_heads * tile_rows);
    #[unroll]
    for h in 0..tile_heads * tile_rows {
        carry[h] = z;
    }
    for block in 0..tokens / 4usize {
        let t = block * 4usize + stripe;
        let v = values[t * stride + index];
        #[unroll]
        for h in 0..tile_heads * tile_rows {
            let p = probability_at(
                probabilities,
                group + h / tile_heads * heads + h % tile_heads,
                tokens,
                t,
                packed,
            );
            carry[h] = accumulate_value(v, p, carry[h], status);
        }
    }
    if stripe == 0usize {
        for t in tokens / 4usize * 4usize..tokens {
            let v = values[t * stride + index];
            #[unroll]
            for h in 0..tile_heads * tile_rows {
                let p = probability_at(
                    probabilities,
                    group + h / tile_heads * heads + h % tile_heads,
                    tokens,
                    t,
                    packed,
                );
                carry[h] = accumulate_value(v, p, carry[h], status);
            }
        }
    }
    let mut partial = Shared::<[f32]>::new_slice(tile_heads * tile_rows * 128usize);
    #[unroll]
    for h in 0..tile_heads * tile_rows {
        partial[h * 128usize + lane] = carry[h];
    }
    sync_cube();
    if stripe == 0usize {
        #[unroll]
        for h in 0..tile_heads * tile_rows {
            let at = h * 128usize + lane;
            let mut x = partial[at];
            if tokens != 1usize {
                x = add_normal(
                    add_normal(add_normal(x, partial[at + 32usize]), partial[at + 64usize]),
                    partial[at + 96usize],
                );
            }
            let y = bf16(x);
            output[(usize::cast_from(row) * heads
                + group
                + h / tile_heads * heads
                + h % tile_heads)
                * 256usize
                + dimension] = y;
            if !finite(y) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
    }
}
