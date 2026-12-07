//! The grid's member axis selects private state, never another query token.
use super::active::{score_body, value_body};
use crate::{program_kernels::NONFINITE_VALUE, source_arithmetic::source_bf16};
use cubecl::prelude::*;

/// Also used by the private prefill/decode append. Future capacity is written
/// even when the prior and candidate tails contain arbitrary stale data.
#[cube]
pub(crate) fn append_row(
    prior_key: &[f32],
    prior_value: &[f32],
    key: &[f32],
    packed: &[f32],
    next_key: &mut [f32],
    next_value: &mut [f32],
    status: &[Atomic<u32>],
    i: usize,
    base: usize,
    rows: usize,
    value_offset: usize,
    #[comptime] width: usize,
    #[comptime] packed_stride: usize,
    #[comptime] capacity: usize,
) {
    if i < capacity * width {
        let t = i / width;
        let c = i % width;
        let mut k = 0.0f32;
        let mut v = 0.0f32;
        if t < base {
            k = prior_key[i];
            v = prior_value[i];
        } else if t < base + rows {
            let row = t - base;
            k = key[row * width + c];
            v = packed[row * packed_stride + value_offset + c];
        }
        next_key[i] = k;
        next_value[i] = v;
        if !source_bf16(k) || !source_bf16(v) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn append_members(
    prior_keys: &Sequence<Box<[f32]>>,
    prior_values: &Sequence<Box<[f32]>>,
    key: &[f32],
    packed: &[f32],
    next_keys: &mut Sequence<Box<[f32]>>,
    next_values: &mut Sequence<Box<[f32]>>,
    status: &[Atomic<u32>],
    value_offset: u32,
    rows: u32,
    #[comptime] width: usize,
    #[comptime] packed_stride: usize,
    #[comptime] capacity: usize,
) {
    let member = usize::cast_from(CUBE_POS_Y);
    let i =
        usize::cast_from(CUBE_POS_X) * usize::cast_from(CUBE_DIM_X) + usize::cast_from(UNIT_POS);
    #[unroll]
    for b in 0..prior_keys.len() {
        if member == b {
            let p = &prior_keys[b];
            let base = p.len() / width;
            let rows = rows as usize;
            append_row(
                p,
                &prior_values[b],
                &key[b * rows * width..(b + 1usize) * rows * width],
                &packed[b * rows * packed_stride..(b + 1usize) * rows * packed_stride],
                &mut next_keys[b],
                &mut next_values[b],
                status,
                i,
                base,
                rows,
                value_offset as usize,
                width,
                packed_stride,
                capacity,
            );
        }
    }
}

/// Candidate views end at the *member's* active KV frontier. A uniform score
/// tile is only an address pitch; no padded score enters either reduction.
#[cube]
fn tokens(
    first: &[f32],
    more: &Sequence<Box<[f32]>>,
    member: usize,
    #[comptime] kv_heads: usize,
) -> u32 {
    let mut n = first.len();
    #[unroll]
    for b in 0..more.len() {
        if member == b + 1usize {
            n = more[b].len();
        }
    }
    (n / (kv_heads * 256usize)) as u32
}

#[cube(launch_unchecked)]
pub(super) fn score_members(
    query: &[f32],
    keys: &[f32],
    more: &Sequence<Box<[f32]>>,
    scores: &mut [f32],
    status: &[Atomic<u32>],
    zero: &[f32],
    rows: u32,
    tile: u32,
    #[comptime] heads: usize,
    #[comptime] kv_heads: usize,
) {
    let m = usize::cast_from(CUBE_POS_Z);
    let plane = scores.len() / (more.len() + 1usize);
    let n = tokens(keys, more, m, kv_heads);
    score_body(
        query,
        keys,
        more,
        m,
        &mut scores[m * plane..(m + 1usize) * plane],
        status,
        zero,
        n,
        m as u32 * rows + tile,
        n - rows + tile + 1u32,
        heads,
        kv_heads,
    );
}

#[cube(launch_unchecked)]
pub(super) fn value_members(
    scores: &mut [f32],
    values: &[f32],
    more: &Sequence<Box<[f32]>>,
    output: &mut [f32],
    status: &[Atomic<u32>],
    zero: &[f32],
    rows: u32,
    tile: u32,
    #[comptime] heads: usize,
    #[comptime] kv_heads: usize,
) {
    let m = usize::cast_from(CUBE_POS_Z);
    let plane = scores.len() / (more.len() + 1usize);
    let n = tokens(values, more, m, kv_heads);
    value_body(
        &mut scores[m * plane..(m + 1usize) * plane],
        values,
        more,
        m,
        output,
        status,
        zero,
        n,
        m as u32 * rows + tile,
        heads,
        kv_heads,
    );
}
