//! Complete private-head recurrence with the source RMS/gate epilogue.
//! All eight key subtotals retain their original order and FP32 boundaries.
use super::{
    NONFINITE_VALUE, add_normal, bf16, finite, mul_normal, mul_then_add_normal, private_load,
    private_store, sub,
};
use crate::{
    source_activation::{gated_value, silu_bf16},
    source_rms::kernels::{normalized_store, row_inverse},
};
use cubecl::prelude::*;

/// Grid X is value heads, Y is actual private members. 512 threads/head:
/// four 128-column stripes, two ordered key subtotals per lane. Reread
/// the immutable prior after delta to bound live registers without scratch.
#[allow(dead_code, clippy::manual_range_contains)]
#[cube(launch_unchecked)]
pub(crate) fn cached_head_gated(
    first_prior: &[f32],
    more_priors: &Sequence<Box<[f32]>>,
    decay: &[f32],
    key: &[f32],
    activated: &[f32],
    beta: &[f32],
    query: &[f32],
    first_next: &mut [f32],
    more_candidates: &mut Sequence<Box<[f32]>>,
    gate: &[f32],
    gamma: &[f32],
    table: &[f32],
    zero: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    value_prefix: u32,
    #[comptime] bf16_gamma: bool,
    #[comptime] lookup: bool,
) {
    let member = usize::cast_from(CUBE_POS_Y);
    let heads = usize::cast_from(CUBE_COUNT_X);
    let head = usize::cast_from(CUBE_POS_X);
    let lane = usize::cast_from(UNIT_POS);
    let column = lane % 128usize;
    let group = lane / 128usize * 2usize;
    let head_base = head * 128usize;
    let vector_base = member * heads * 128usize + head_base;
    let value_base =
        member * (value_prefix as usize + heads * 128usize) + value_prefix as usize + head_base;
    let coeff = member * heads + head;
    let d = decay[coeff];
    let mut invalid = d < 0.0f32 || d > 1.0f32;
    let mut partials = Shared::<[f32]>::new_slice(1024usize);
    let mut deltas = Shared::<[f32]>::new_slice(128usize);

    #[unroll]
    for part in 0..2usize {
        let block = group + part;
        let start = block * 16usize;
        let mut subtotal = 0.0f32;
        for j in 0..16usize {
            let k = start + j;
            let at = (head_base + k) * 128usize + column;
            let x = private_load(first_prior, more_priors, member, at);
            let v = mul_normal(x, d);
            subtotal = mul_then_add_normal(v, key[vector_base + k], subtotal);
            invalid |= !finite(x) || !finite(v);
        }
        partials[block * 128usize + column] = subtotal;
    }
    sync_cube();
    if lane < 128usize {
        let mut memory = 0.0f32;
        for block in 0..8usize {
            memory = add_normal(memory, partials[block * 128usize + column]);
        }
        let delta = mul_normal(sub(activated[value_base + column], memory), beta[coeff]);
        deltas[column] = delta;
        invalid |= !finite(memory) || !finite(delta);
    }
    sync_cube();
    let delta = deltas[column];
    #[unroll]
    for part in 0..2usize {
        let block = group + part;
        let start = block * 16usize;
        let mut subtotal = 0.0f32;
        for j in 0..16usize {
            let k = start + j;
            let at = (head_base + k) * 128usize + column;
            let x = private_load(first_prior, more_priors, member, at);
            let v = mul_normal(x, d);
            let y = mul_then_add_normal(key[vector_base + k], delta, v);
            private_store(first_next, more_candidates, member, at, y);
            subtotal = mul_then_add_normal(y, query[vector_base + k], subtotal);
            invalid |= !finite(y);
        }
        partials[block * 128usize + column] = subtotal;
    }
    if invalid {
        status[0].fetch_or(NONFINITE_VALUE);
    }
    sync_cube();
    // Materialize the original BF16 core before source RMS.
    let mut core = Shared::<[f32]>::new_slice(128usize);
    let mut squares = Shared::<[f32]>::new_slice(128usize);
    if lane < 128usize {
        let mut carry = 0.0f32;
        for block in 0..8usize {
            carry = add_normal(carry, partials[block * 128usize + column]);
        }
        let v = bf16(carry);
        let square = mul_normal(v, v);
        core[column] = v;
        squares[column] = square;
        if !finite(v) || !finite(square) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
    let inv = row_inverse(&mut squares, status, zero[0], 128usize);
    if lane < 128usize {
        let norm = normalized_store(core[column], inv, gamma, column, status, 3u32, true);
        let at = vector_base + column;
        let x = gate[at];
        output[at] = gated_value(norm, x, silu_bf16(x, table, lookup), status, bf16_gamma);
    }
}

#[cfg(test)]
mod tests;
