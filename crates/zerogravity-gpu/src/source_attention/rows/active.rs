//! Compact full-call attention. QK assigns 32 lanes per key; softmax and PV
//! share one workgroup per query/head. No online rescaling or KV repacking.
use super::super::kernels::{combine, finish_vec8};
use crate::program_kernels::private_members::private_load;
use crate::{
    program_kernels::NONFINITE_VALUE,
    source_arithmetic::{
        add_ieee, add_normal as add, bf16, div, finite, fused, mul_ieee, mul_normal,
        mul_then_add_normal, source_bf16, sub,
    },
    source_sleef::exp_with_mode,
};
use cubecl::prelude::*;

/// In this widened BF16 subset all products are exact FP32, multiples of
/// 2^-110 with magnitude <=2^96. A 256-term dot cannot overflow or underflow.
#[allow(clippy::manual_range_contains)]
#[cube]
fn ordinary(x: f32) -> bool {
    let b = u32::reinterpret(x) & 0x7fffffffu32;
    (b == 0u32) | ((b & 0xffffu32 == 0u32) & (b >= 0x27800000u32) & (b <= 0x57800000u32))
}

/// Read canonical BF16 storage without expanding a history plane. The
/// compile-time widened route is unchanged for portable consumers.
#[allow(clippy::manual_is_multiple_of)] // CubeCL expands scalar comparisons.
#[cube]
fn kv_load(
    first: &[f32],
    more: &Sequence<Box<[f32]>>,
    member: usize,
    at: usize,
    #[comptime] compact: bool,
) -> f32 {
    if comptime!(compact) {
        let pair = u32::reinterpret(private_load(first, more, member, at / 2usize));
        f32::reinterpret(if at % 2usize == 0usize {
            pair << 16u32
        } else {
            pair & 0xffff0000u32
        })
    } else {
        private_load(first, more, member, at)
    }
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
    #[comptime] compact: bool,
) -> f32 {
    let mut sum = zero;
    let mut bounded = true;
    #[unroll]
    for chunk in 0..4usize {
        let a = q[qi + 64usize * chunk];
        let b = kv_load(k, more, member, ki + 64usize * chunk, compact);
        bounded &= ordinary(a) && ordinary(b);
        sum = fma(a, b, sum);
    }
    if !bounded {
        sum = zero;
        for chunk in 0..4usize {
            let a = q[qi + 64usize * chunk];
            let b = kv_load(k, more, member, ki + 64usize * chunk, compact);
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
    #[comptime] compact: bool,
) {
    let more = Sequence::<Box<[f32]>>::new();
    score_body(
        query, keys, &more, 0usize, scores, status, zero, tokens, row, visible, heads, kv_heads,
        compact,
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
    #[comptime] compact: bool,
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
        let a = partial(query, keys, more, member, qi, ki, z, status, compact);
        let b = partial(
            query,
            keys,
            more,
            member,
            qi + 32usize,
            ki + 32usize,
            z,
            status,
            compact,
        );
        let dot = score_dot(a, b, false);
        store_score(
            dot,
            z,
            scores,
            status,
            group,
            token,
            tokens,
            usize::cast_from(visible) + group / heads,
        );
    }
}

/// Preserve the 64-way source reduction tree. When every input in the
/// wave was bounded, sums are multiples of 2^-110 or signed zero and cannot
/// underflow or overflow. The hardware add is then exact to the guarded add.
#[cube]
fn score_dot(a: f32, b: f32, bounded: bool) -> f32 {
    if bounded {
        let mut dot = fma(a, 1.0f32, b);
        #[unroll]
        for i in 0..5usize {
            dot = fma(
                dot,
                1.0f32,
                plane_shuffle_xor(dot, 16u32 >> u32::cast_from(i)),
            );
        }
        dot
    } else {
        let mut dot = add(a, b);
        #[unroll]
        for i in 0..5usize {
            dot = add(dot, plane_shuffle_xor(dot, 16u32 >> u32::cast_from(i)));
        }
        dot
    }
}

#[cube]
fn store_score(
    dot: f32,
    zero: f32,
    scores: &mut [f32],
    status: &[Atomic<u32>],
    group: usize,
    token: usize,
    tokens: usize,
    visible: usize,
) {
    let lane = usize::cast_from(UNIT_POS);
    if (lane & 31usize) == 0usize {
        let dot = bf16(add(dot, zero));
        if !finite(dot) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
        let mut y = f32::reinterpret(0xff800000u32);
        if token < visible {
            y = bf16(mul_normal(dot, 0.0625f32));
            if !finite(y) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
        scores[group * tokens + token] = y;
    }
}

/// Register-resident K lane values shared by multiple query heads. The
/// exceptional arithmetic is the original fused four-term partial.
#[cube]
fn cached_partial(
    query: &[f32],
    keys: &Array<f32>,
    qi: usize,
    zero: f32,
    status: &[Atomic<u32>],
    key_bounded: bool,
    #[comptime] half: usize,
) -> (f32, bool) {
    let mut sum = zero;
    let mut bounded = key_bounded;
    #[unroll]
    for chunk in 0..4usize {
        let a = query[qi + chunk * 64usize];
        let b = keys[half * 4usize + chunk];
        bounded &= ordinary(a);
        sum = fma(a, b, sum);
    }
    if !bounded {
        sum = zero;
        #[unroll]
        for chunk in 0..4usize {
            let a = query[qi + chunk * 64usize];
            let b = keys[half * 4usize + chunk];
            if !source_bf16(a) || !source_bf16(b) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
            sum = fused(a, b, sum);
        }
    }
    (sum, bounded)
}

/// One key per wave, multiple heads and query rows sharing that KV head.
/// Preserve every masked dot's validation, including future entries.
#[cube(launch_unchecked)]
pub(super) fn grouped_scores(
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
    #[comptime] tile_heads: usize,
    #[comptime] tile_rows: usize,
) {
    let group = crate::source_attention::rows::first_group(
        usize::cast_from(CUBE_POS_Y),
        heads,
        tile_heads,
        tile_rows,
    );
    let lane = usize::cast_from(UNIT_POS);
    let token = usize::cast_from(CUBE_POS_X) * 4usize + lane / 32usize;
    let tokens = usize::cast_from(tokens);
    if token < tokens {
        let q_base = (usize::cast_from(row) * heads + group) * 256usize + lane % 32usize;
        let k_base =
            (token * kv_heads + group % heads / (heads / kv_heads)) * 256usize + lane % 32usize;
        let z = zero[0];
        let mut cache = Array::<f32>::new(8usize);
        let mut low = true;
        let mut high = true;
        #[unroll]
        for chunk in 0..4usize {
            let a = keys[k_base + chunk * 64usize];
            let b = keys[k_base + chunk * 64usize + 32usize];
            cache[chunk] = a;
            cache[4usize + chunk] = b;
            low &= ordinary(a);
            high &= ordinary(b);
        }
        // Reuse the loaded K lane across successive queries without
        // duplicating the entire exceptional reduction body for each row.
        for r in 0..tile_rows {
            #[unroll]
            for h in 0..tile_heads {
                let qi = q_base + (r * heads + h) * 256usize;
                let (a, a_ok) = cached_partial(query, &cache, qi, z, status, low, 0usize);
                let (b, b_ok) =
                    cached_partial(query, &cache, qi + 32usize, z, status, high, 1usize);
                let dot = score_dot(a, b, plane_all(a_ok & b_ok));
                store_score(
                    dot,
                    z,
                    scores,
                    status,
                    group + r * heads + h,
                    token,
                    tokens,
                    usize::cast_from(visible) + group / heads + r,
                );
            }
        }
    }
}

#[cube]
fn accumulate(
    values: &[f32],
    more: &Sequence<Box<[f32]>>,
    member: usize,
    index: usize,
    p: f32,
    carry: f32,
    status: &[Atomic<u32>],
    #[comptime] compact: bool,
) -> f32 {
    accumulate_value(
        kv_load(values, more, member, index, compact),
        p,
        carry,
        status,
    )
}

#[allow(clippy::manual_range_contains)] // CubeCL expands scalar comparisons.
#[cube]
pub(super) fn accumulate_value(v: f32, p: f32, carry: f32, status: &[Atomic<u32>]) -> f32 {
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

/// Original Vec8 max/sum and final exponent tile, shared by both value paths.
#[allow(clippy::manual_range_contains)]
#[cube]
pub(super) fn normalize_scores(
    scores: &mut [f32],
    status: &[Atomic<u32>],
    start: usize,
    tokens: usize,
    lane: usize,
    tile: &mut Shared<[f32]>,
    #[comptime] ieee: bool,
) -> (f32, f32) {
    let mut lanes = Shared::<[f32]>::new_slice(8usize);
    let mut scalar = Shared::<[f32]>::new_slice(1usize);
    // Divide each original stripe into consecutive segments. A right-biased
    // maximum of finite scores (including masked -inf) is associative;
    // combining the segments in order preserves the last equal value,
    // including signed zero. QK has already certified the score plane.
    if ieee && tokens >= 1024usize {
        let segment = tokens.div_ceil(256usize);
        let stripe = lane % 8usize;
        let first = (lane / 8usize) * segment * 8usize + stripe;
        let end = usize::min(first + segment * 8usize, tokens);
        let mut m = f32::reinterpret(0xff800000u32);
        if first < tokens {
            m = scores[start + first];
            for t in range_stepped(first + 8usize, end, 8usize) {
                m = combine(m, scores[start + t], true);
            }
        }
        tile[lane] = m;
        sync_cube();
        if lane < 8usize {
            let mut m = tile[lane];
            for part in 1..32usize {
                m = combine(m, tile[part * 8usize + lane], true);
            }
            lanes[lane] = m;
        }
    } else if lane < 8usize && lane < tokens {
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
            let x = if comptime!(ieee) {
                add_ieee(
                    scores[start + first + lane],
                    crate::source_arithmetic::neg(m),
                )
            } else {
                sub(scores[start + first + lane], m)
            };
            e = 0.0f32;
            if u32::reinterpret(x) != 0xff800000u32 {
                e = exp_with_mode(x, ieee);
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
            if comptime!(ieee) && n == 256usize {
                // The full tile contains 32 consecutive values of each
                // original Vec8 stripe. Unroll without changing their order.
                #[unroll]
                for j in 0..32usize {
                    let value = tile[j * 8usize + lane];
                    if j == 0usize && block == 0usize {
                        sum = value;
                    } else {
                        sum = add_ieee(sum, value);
                    }
                }
            } else {
                let mut at = lane;
                if block == 0usize {
                    sum = tile[at];
                    at += 8usize;
                }
                while at < n {
                    sum = if comptime!(ieee) {
                        add_ieee(sum, tile[at])
                    } else {
                        add(sum, tile[at])
                    };
                    at += 8usize;
                }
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
    (inv, e)
}

#[allow(clippy::manual_range_contains)] // CubeCL expands scalar comparisons.
#[cube]
pub(super) fn rounded_probability(
    x: f32,
    inv: f32,
    status: &[Atomic<u32>],
    #[comptime] ieee: bool,
) -> f32 {
    let p = bf16(if comptime!(ieee) {
        mul_ieee(x, inv)
    } else {
        mul_normal(x, inv)
    });
    if !source_bf16(p) || p < 0.0f32 || p > 1.0f32 {
        status[0].fetch_or(NONFINITE_VALUE);
    }
    p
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
    #[comptime] compact: bool,
) {
    let more = Sequence::<Box<[f32]>>::new();
    value_body(
        scores, values, &more, 0usize, output, status, zero, tokens, row, heads, kv_heads, compact,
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
    #[comptime] compact: bool,
) {
    let tokens = usize::cast_from(tokens);
    let group = usize::cast_from(CUBE_POS_X);
    let lane = usize::cast_from(UNIT_POS);
    let start = group * tokens;
    let mut tile = Shared::<[f32]>::new_slice(256usize);
    let (inv, e) = normalize_scores(scores, status, start, tokens, lane, &mut tile, false);
    let tiles = tokens.div_ceil(256usize);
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
            tile[lane] = rounded_probability(x, inv, status, false);
        }
        sync_cube();
        for k in 0..n / 4usize {
            let t = k * 4usize;
            let i = (first + t) * stride + index;
            p0 = accumulate(values, more, member, i, tile[t], p0, status, compact);
            p1 = accumulate(
                values,
                more,
                member,
                i + stride,
                tile[t + 1usize],
                p1,
                status,
                compact,
            );
            p2 = accumulate(
                values,
                more,
                member,
                i + 2usize * stride,
                tile[t + 2usize],
                p2,
                status,
                compact,
            );
            p3 = accumulate(
                values,
                more,
                member,
                i + 3usize * stride,
                tile[t + 3usize],
                p3,
                status,
                compact,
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
                compact,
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
