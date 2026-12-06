//! Compact full-call attention. QK assigns 32 lanes per key; softmax and PV
//! share one workgroup per query/head. No online rescaling or KV repacking.
use super::super::kernels::{combine, finish_vec8};
use crate::program_kernels::private_members::private_load;
use crate::{
    program_kernels::NONFINITE_VALUE,
    source_arithmetic::{
        add_normal as add, bf16, div, finite, fused, mul_normal, mul_then_add_normal, source_bf16,
        sub,
    },
    source_sleef::exp,
};
use cubecl::prelude::*;

/// In this widened BF16 subset all products are exact FP32, multiples of
/// 2^-110 with magnitude <=2^96. A 256-term dot cannot overflow or underflow.
#[allow(clippy::manual_range_contains)]
#[cube]
fn ordinary(x: f32) -> bool {
    let b = u32::reinterpret(x) & 0x7fffffffu32;
    b == 0u32 || (b & 0xffffu32 == 0u32 && b >= 0x27800000u32 && b <= 0x57800000u32)
}

#[cube]
fn partial(
    q: &[f32],
    k: &[f32],
    more: &Sequence<Box<[f32]>>,
    member: usize,
    qi: usize,
    ki: usize,
    zero: f32,
    status: &[Atomic<u32>],
) -> f32 {
    let mut sum = zero;
    let mut bounded = true;
    #[unroll]
    for chunk in 0..4usize {
        let a = q[qi + 64usize * chunk];
        let b = private_load(k, more, member, ki + 64usize * chunk);
        bounded &= ordinary(a) && ordinary(b);
        sum = fma(a, b, sum);
    }
    if !bounded {
        sum = zero;
        for chunk in 0..4usize {
            let a = q[qi + 64usize * chunk];
            let b = private_load(k, more, member, ki + 64usize * chunk);
            if !source_bf16(a) || !source_bf16(b) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
            sum = fused(a, b, sum);
        }
    }
    sum
}

#[cube(launch_unchecked)]
pub(super) fn active_scores(
    query: &[f32],
    keys: &[f32],
    scores: &mut [f32],
    status: &[Atomic<u32>],
    zero: &[f32],
    tokens: u32,
    row: u32,
    visible: u32,
    #[comptime] heads: usize,
    #[comptime] kv_heads: usize,
) {
    let more = Sequence::<Box<[f32]>>::new();
    score_body(
        query, keys, &more, 0usize, scores, status, zero, tokens, row, visible, heads, kv_heads,
    );
}

#[cube]
pub(super) fn score_body(
    query: &[f32],
    keys: &[f32],
    more: &Sequence<Box<[f32]>>,
    member: usize,
    scores: &mut [f32],
    status: &[Atomic<u32>],
    zero: &[f32],
    tokens: u32,
    row: u32,
    visible: u32,
    #[comptime] heads: usize,
    #[comptime] kv_heads: usize,
) {
    let group = usize::cast_from(CUBE_POS_Y);
    let lane = usize::cast_from(UNIT_POS);
    let token = usize::cast_from(CUBE_POS_X) * 4usize + lane / 32usize;
    let tokens = usize::cast_from(tokens);
    if token < tokens {
        let qi = (usize::cast_from(row) * heads + group) * 256usize + lane % 32usize;
        let ki =
            (token * kv_heads + group % heads / (heads / kv_heads)) * 256usize + lane % 32usize;
        let z = zero[0];
        let a = partial(query, keys, more, member, qi, ki, z, status);
        let b = partial(
            query,
            keys,
            more,
            member,
            qi + 32usize,
            ki + 32usize,
            z,
            status,
        );
        let mut dot = add(a, b);
        // Lane zero sees the original +32,+16,+8,+4,+2,+1 tree.
        #[unroll]
        for i in 0..5usize {
            dot = add(dot, plane_shuffle_xor(dot, 16u32 >> u32::cast_from(i)));
        }
        if (lane & 31usize) == 0usize {
            dot = bf16(add(dot, z));
            if !finite(dot) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
            let mut y = f32::reinterpret(0xff800000u32);
            if token < usize::cast_from(visible) + group / heads {
                y = bf16(mul_normal(dot, 0.0625f32));
                if !finite(y) {
                    status[0].fetch_or(NONFINITE_VALUE);
                }
            }
            scores[group * tokens + token] = y;
        }
    }
}

#[allow(clippy::manual_range_contains)] // CubeCL expands scalar comparisons.
#[cube]
fn accumulate(
    values: &[f32],
    more: &Sequence<Box<[f32]>>,
    member: usize,
    index: usize,
    p: f32,
    carry: f32,
    status: &[Atomic<u32>],
) -> f32 {
    let v = private_load(values, more, member, index);
    let c = u32::reinterpret(carry) & 0x7fffffffu32;
    // p was rounded/validated once per token. A bounded product is exact;
    // even near cancellation a nonzero sum is >=2^-120. Two RN operations
    // thus equal one FMA, independent of denorm mode. Never assume that of
    // tiny probabilities, tiny values or an incoming subnormal carry.
    if ordinary(v) && ordinary(p) && (c == 0u32 || c >= 0x00800000u32 && c < 0x7f800000u32) {
        fma(v, p, carry)
    } else {
        if !source_bf16(v) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
        mul_then_add_normal(v, p, carry)
    }
}

/// Tile boundaries are multiples of both 8 (softmax stripes) and 4 (PV
/// accumulators). Only the full-call end has a PV remainder. For long rows
/// spill earlier exponent tiles in the compact score slots, read back by
/// their same producing thread; the final (usually only) tile is kept live.
#[allow(clippy::manual_range_contains)]
#[cube(launch_unchecked)]
pub(super) fn normalized_values(
    scores: &mut [f32],
    values: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    zero: &[f32],
    tokens: u32,
    row: u32,
    #[comptime] heads: usize,
    #[comptime] kv_heads: usize,
) {
    let more = Sequence::<Box<[f32]>>::new();
    value_body(
        scores, values, &more, 0usize, output, status, zero, tokens, row, heads, kv_heads,
    );
}

#[allow(clippy::manual_range_contains)]
#[cube]
pub(super) fn value_body(
    scores: &mut [f32],
    values: &[f32],
    more: &Sequence<Box<[f32]>>,
    member: usize,
    output: &mut [f32],
    status: &[Atomic<u32>],
    zero: &[f32],
    tokens: u32,
    row: u32,
    #[comptime] heads: usize,
    #[comptime] kv_heads: usize,
) {
    let tokens = usize::cast_from(tokens);
    let group = usize::cast_from(CUBE_POS_X);
    let lane = usize::cast_from(UNIT_POS);
    let start = group * tokens;
    let mut lanes = Shared::<[f32]>::new_slice(8usize);
    let mut scalar = Shared::<[f32]>::new_slice(1usize);
    let mut tile = Shared::<[f32]>::new_slice(256usize);
    if lane < 8usize && lane < tokens {
        let mut m = scores[start + lane];
        for t in range_stepped(lane + 8usize, tokens, 8usize) {
            m = combine(m, scores[start + t], true);
        }
        lanes[lane] = m;
    }
    sync_cube();
    if lane == 0usize {
        let m = finish_vec8(&lanes, tokens, true);
        scalar[0] = m;
        if !finite(m) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
    sync_cube();
    let m = scalar[0];
    let mut sum = 0.0f32;
    let mut e = 0.0f32;
    let tiles = tokens.div_ceil(256usize);
    for block in 0..tiles {
        let first = block * 256usize;
        let n = usize::min(256usize, tokens - first);
        if lane < n {
            let x = sub(scores[start + first + lane], m);
            e = 0.0f32;
            if u32::reinterpret(x) != 0xff800000u32 {
                e = exp(x);
            }
            if !finite(e) || e < 0.0f32 || e > 1.0f32 {
                status[0].fetch_or(NONFINITE_VALUE);
            }
            tile[lane] = e;
            if block + 1usize < tiles {
                scores[start + first + lane] = e;
            }
        }
        sync_cube();
        if lane < 8usize && lane < n {
            let mut at = lane;
            if block == 0usize {
                sum = tile[at];
                at += 8usize;
            }
            while at < n {
                sum = add(sum, tile[at]);
                at += 8usize;
            }
        }
        sync_cube();
    }
    if lane < 8usize && lane < tokens {
        lanes[lane] = sum;
    }
    sync_cube();
    if lane == 0usize {
        let total = finish_vec8(&lanes, tokens, false);
        let inv = div(1.0f32, total);
        if !finite(total) || !finite(inv) || total < 1.0f32 || inv <= 0.0f32 {
            status[0].fetch_or(NONFINITE_VALUE);
        }
        scalar[0] = inv;
    }
    sync_cube();
    let inv = scalar[0];
    let stride = kv_heads * 256usize;
    let index = (group % heads / (heads / kv_heads)) * 256usize + lane;
    let z = zero[0];
    let mut p0 = z;
    let mut p1 = z;
    let mut p2 = z;
    let mut p3 = z;
    for block in 0..tiles {
        let first = block * 256usize;
        let n = usize::min(256usize, tokens - first);
        if lane < n {
            let mut x = e;
            if block + 1usize < tiles {
                x = scores[start + first + lane];
            }
            let p = bf16(mul_normal(x, inv));
            tile[lane] = p;
            if !source_bf16(p) || p < 0.0f32 || p > 1.0f32 {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
        sync_cube();
        for k in 0..n / 4usize {
            let t = k * 4usize;
            let i = (first + t) * stride + index;
            p0 = accumulate(values, more, member, i, tile[t], p0, status);
            p1 = accumulate(
                values,
                more,
                member,
                i + stride,
                tile[t + 1usize],
                p1,
                status,
            );
            p2 = accumulate(
                values,
                more,
                member,
                i + 2usize * stride,
                tile[t + 2usize],
                p2,
                status,
            );
            p3 = accumulate(
                values,
                more,
                member,
                i + 3usize * stride,
                tile[t + 3usize],
                p3,
                status,
            );
        }
        for t in n / 4usize * 4usize..n {
            p0 = accumulate(
                values,
                more,
                member,
                (first + t) * stride + index,
                tile[t],
                p0,
                status,
            );
        }
        sync_cube();
    }
    // rows*tokens*width<400 iff tokens==1 for an admitted width-256 call.
    if tokens != 1usize {
        p0 = add(add(add(p0, p1), p2), p3);
    }
    let y = bf16(p0);
    output[(usize::cast_from(row) * heads + group) * 256usize + lane] = y;
    if !finite(y) {
        status[0].fetch_or(NONFINITE_VALUE);
    }
}
