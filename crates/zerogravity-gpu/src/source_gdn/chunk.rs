//! Padded64 source chunk arithmetic, distinct from cached single-row recurrence.
//! Active vectors are lane-major `[lane,row,head,128]`; internal padded vectors
//! are `[lane*head,64,128]`. State stacks complete key-major private matrices.
use crate::program_kernels::NONFINITE_VALUE;
use crate::source_arithmetic::{
    add, add_ieee, add_normal, bf16, div, finite, fused, mul, mul_ieee, mul_normal,
    mul_then_add_normal, neg, source_bf16, sub,
};
use crate::source_standalone_exp::negative::{add64, lane as exp};
use cubecl::prelude::*;
pub(crate) mod execution;
pub(crate) mod normalization;
pub(crate) mod prepared;

#[cfg(all(
    test,
    feature = "qwen-source-qualification",
    feature = "hip",
    feature = "hardware-abort-probe"
))]
mod physical;

/// Convert an internal `(flattened head, padded row)` to the active source
/// layout. Only call for active rows: padding is never read from the next lane.
#[cube]
fn active_group(batch: usize, row: usize, rows: u32, #[comptime] heads: usize) -> usize {
    ((batch / heads) * (rows as usize) + row) * heads + batch % heads
}

#[cube(launch_unchecked)]
pub(crate) fn normalize(
    query: &[f32],
    key: &[f32],
    scaled_query: &mut [f32],
    normalized_key: &mut [f32],
    status: &[Atomic<u32>],
    rows: u32,
    #[comptime] heads: usize,
) {
    let at = ABSOLUTE_POS;
    if at < heads * 64usize {
        let h = at / 64usize;
        let t = at % 64usize;
        let mut qs = Array::<f32>::new(32usize);
        let mut ks = Array::<f32>::new(32usize);
        for lane in 0..32usize {
            qs[lane] = 0.0f32;
            ks[lane] = 0.0f32;
        }
        if t < usize::cast_from(rows) {
            let base = (t * heads + h) * 128usize;
            for block in 0..4usize {
                for lane in 0..32usize {
                    let q = query[base + block * 32usize + lane];
                    let k = key[base + block * 32usize + lane];
                    qs[lane] = add(qs[lane], mul(q, q));
                    ks[lane] = add(ks[lane], mul(k, k));
                    if !source_bf16(q) || !source_bf16(k) {
                        status[0].fetch_or(NONFINITE_VALUE);
                    }
                }
            }
            let mut qsum = 0.0f32;
            let mut ksum = 0.0f32;
            for lane in 0..8usize {
                qsum = add(
                    qsum,
                    add(
                        add(add(qs[lane], qs[lane + 8usize]), qs[lane + 16usize]),
                        qs[lane + 24usize],
                    ),
                );
                ksum = add(
                    ksum,
                    add(
                        add(add(ks[lane], ks[lane + 8usize]), ks[lane + 16usize]),
                        ks[lane + 24usize],
                    ),
                );
            }
            let qden = add(qsum, f32::reinterpret(0x358637bdu32));
            let kden = add(ksum, f32::reinterpret(0x358637bdu32));
            let qi = div(
                1.0f32,
                f32::cast_from(crate::source_float::widen_source(qden).sqrt()),
            );
            let ki = div(
                1.0f32,
                f32::cast_from(crate::source_float::widen_source(kden).sqrt()),
            );
            if !finite(qden) || !finite(kden) || !finite(qi) || !finite(ki) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
            for d in 0..128usize {
                let q = mul(mul(query[base + d], qi), f32::reinterpret(0x3db504f3u32));
                let k = mul(key[base + d], ki);
                scaled_query[at * 128usize + d] = q;
                normalized_key[at * 128usize + d] = k;
                if !finite(q) || !finite(k) {
                    status[0].fetch_or(NONFINITE_VALUE);
                }
            }
        } else {
            for d in 0..128usize {
                scaled_query[at * 128usize + d] = 0.0f32;
                normalized_key[at * 128usize + d] = 0.0f32;
            }
        }
    }
}

#[allow(clippy::manual_range_contains)]
#[cube(launch_unchecked)]
pub(crate) fn beta_vectors(
    key: &[f32],
    value: &[f32],
    beta: &[f32],
    k_beta: &mut [f32],
    v_beta: &mut [f32],
    status: &[Atomic<u32>],
    rows: u32,
    #[comptime] heads: usize,
) {
    let at = ABSOLUTE_POS;
    if at < k_beta.len() {
        let h = at / 8192usize;
        let t = (at / 128usize) % 64usize;
        let d = at % 128usize;
        let mut kb = 0.0f32;
        let mut vb = 0.0f32;
        if t < usize::cast_from(rows) {
            let group = active_group(h, t, rows, heads);
            let b = beta[group];
            let v = value[group * 128usize + d];
            kb = mul(key[at], b);
            vb = mul(v, b);
            if !source_bf16(b) || b < 0.0f32 || b > 1.0f32 || !source_bf16(v) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
        k_beta[at] = kb;
        v_beta[at] = vb;
        if !finite(kb) || !finite(vb) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

#[cube(launch_unchecked)]
pub(crate) fn cumulative(
    decay: &[f32],
    table: &[u64],
    output: &mut [f32],
    status: &[Atomic<u32>],
    rows: u32,
    #[comptime] heads: usize,
) {
    let h = ABSOLUTE_POS;
    if h < output.len() / 64usize {
        let mut sum = f64::reinterpret(table[1usize]);
        for t in 0..64usize {
            let mut x = 0.0f32;
            if t < usize::cast_from(rows) {
                x = decay[active_group(h, t, rows, heads)];
            }
            if !finite(x) || x > 0.0f32 {
                status[0].fetch_or(NONFINITE_VALUE);
                x = 0.0f32;
            }
            sum = add64(sum, crate::source_float::widen_source(x), table);
            let mut y = crate::source_float::round_source(sum, 0u32);
            if !finite(y) {
                status[0].fetch_or(NONFINITE_VALUE);
                y = 0.0f32;
            }
            output[h * 64usize + t] = y;
        }
    }
}

#[cube(launch_unchecked)]
pub(crate) fn decays(
    cumulative: &[f32],
    normal: &[u32],
    rare: &[u64],
    pairwise: &mut [f32],
    exponents: &mut [f32],
    final_exponents: &mut [f32],
    chunk_decay: &mut [f32],
    status: &[Atomic<u32>],
) {
    let at = ABSOLUTE_POS;
    let heads = chunk_decay.len();
    if at < heads * 4096usize {
        let h = at / 4096usize;
        let t = (at / 64usize) % 64usize;
        let s = at % 64usize;
        let mut x = f32::reinterpret(0xff800000u32);
        if s <= t {
            x = sub(cumulative[h * 64usize + t], cumulative[h * 64usize + s]);
        }
        pairwise[at] = exp(x, normal, rare, status);
    }
    if at < heads * 64usize {
        let h = at / 64usize;
        let x = cumulative[at];
        exponents[at] = exp(x, normal, rare, status);
        final_exponents[at] = exp(
            sub(cumulative[h * 64usize + 63usize], x),
            normal,
            rare,
            status,
        );
    }
    if at < heads {
        chunk_decay[at] = exp(cumulative[at * 64usize + 63usize], normal, rare, status);
    }
}

// Native private schedule consumes row exponents before producing the dense
// operands. The pairwise plane is folded into the later Gram epilogue.
#[cube(launch_unchecked)]
pub(crate) fn decay_rows(
    cumulative: &[f32],
    normal: &[u32],
    rare: &[u64],
    exponents: &mut [f32],
    final_exponents: &mut [f32],
    chunk_decay: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] ieee: bool,
) {
    let at = ABSOLUTE_POS;
    if at < exponents.len() {
        let h = at / 64usize;
        let x = cumulative[at];
        let e =
            crate::source_standalone_exp::negative::lane_with_mode(x, normal, rare, status, ieee);
        exponents[at] = e;
        let last = cumulative[h * 64usize + 63usize];
        let delta = if comptime!(ieee) {
            add_ieee(last, neg(x))
        } else {
            sub(last, x)
        };
        final_exponents[at] = crate::source_standalone_exp::negative::lane_with_mode(
            delta, normal, rare, status, ieee,
        );
        if at % 64usize == 63usize {
            chunk_decay[h] = e;
        }
    }
}

#[cube(launch_unchecked)]
pub(crate) fn gram(
    query: &[f32],
    key: &[f32],
    beta_key: &[f32],
    decay: &[f32],
    system: &mut [f32],
    attention: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] heads: usize,
) {
    let at = ABSOLUTE_POS;
    if at < heads * 4096usize {
        let h = at / 4096usize;
        let t = (at / 64usize) % 64usize;
        let s = at % 64usize;
        let left = (h * 64usize + t) * 128usize;
        let right = (h * 64usize + s) * 128usize;
        let mut a = 0.0f32;
        let mut b = 0.0f32;
        for d in 0..128usize {
            let k = key[right + d];
            a = fused(beta_key[left + d], k, a);
            b = fused(query[left + d], k, b);
        }
        // Original SGEMM adds its separately zero-initialized C plane.
        a = mul(add(0.0f32, a), decay[at]);
        b = mul(add(0.0f32, b), decay[at]);
        system[at] = a;
        attention[at] = b;
        if !finite(a) || !finite(b) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

#[cube(launch_unchecked)]
pub(crate) fn decay_vectors(
    query: &[f32],
    key: &[f32],
    beta_key: &[f32],
    exponents: &[f32],
    final_exponents: &[f32],
    decayed_beta: &mut [f32],
    decayed_query: &mut [f32],
    decayed_key: &mut [f32],
    status: &[Atomic<u32>],
) {
    let at = ABSOLUTE_POS;
    if at < decayed_key.len() {
        let d = exponents[at / 128usize];
        let b = mul(beta_key[at], d);
        let q = mul(query[at], d);
        let k = mul(key[at], final_exponents[at / 128usize]);
        decayed_beta[at] = b;
        decayed_query[at] = q;
        decayed_key[at] = k;
        if !finite(b) || !finite(q) || !finite(k) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

#[cube]
fn triangular_accumulate(a: f32, b: f32, c: f32, #[comptime] guarded: bool) -> f32 {
    if comptime!(guarded) {
        crate::source_arithmetic::mul_then_add_normal(a, b, c)
    } else {
        add(c, mul(a, b))
    }
}

#[cube(launch_unchecked)]
pub(crate) fn triangular(
    system: &[f32],
    values: &[f32],
    decayed_beta: &[f32],
    new_values: &mut [f32],
    cumulative_key: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] heads: usize,
) {
    triangular_column(
        system,
        values,
        decayed_beta,
        new_values,
        cumulative_key,
        status,
        heads,
        false,
    );
}

/// Exact guarded FP32 inner products; the original sequential solve, final
/// reductions, subtraction and status publication remain unchanged.
#[allow(dead_code)]
#[cube(launch_unchecked)]
pub(crate) fn triangular_guarded(
    system: &[f32],
    values: &[f32],
    decayed_beta: &[f32],
    new_values: &mut [f32],
    cumulative_key: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] heads: usize,
) {
    triangular_column(
        system,
        values,
        decayed_beta,
        new_values,
        cumulative_key,
        status,
        heads,
        true,
    );
}

#[cube]
fn triangular_column(
    system: &[f32],
    values: &[f32],
    decayed_beta: &[f32],
    new_values: &mut [f32],
    cumulative_key: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] heads: usize,
    #[comptime] guarded: bool,
) {
    let at = ABSOLUTE_POS;
    if at < heads * 128usize {
        let h = at / 128usize;
        let col = at % 128usize;
        // Each work item owns one complete column; no cross-thread dependency.
        for row in 0..64usize {
            let mut v = Array::<f32>::new(4usize);
            let mut k = Array::<f32>::new(4usize);
            for lane in 0..4usize {
                v[lane] = 0.0f32;
                k[lane] = 0.0f32;
            }
            let groups = row / 4usize;
            for group in 0..groups {
                for lane in 0..4usize {
                    let j = group * 4usize + lane;
                    let a = system[(h * 64usize + row) * 64usize + j];
                    let prior = (h * 64usize + j) * 128usize + col;
                    v[lane] = triangular_accumulate(a, new_values[prior], v[lane], guarded);
                    k[lane] = triangular_accumulate(a, cumulative_key[prior], k[lane], guarded);
                }
            }
            let mut sv = add(add(v[0usize], v[2usize]), add(v[1usize], v[3usize]));
            let mut sk = add(add(k[0usize], k[2usize]), add(k[1usize], k[3usize]));
            for j in groups * 4usize..row {
                let a = system[(h * 64usize + row) * 64usize + j];
                let prior = (h * 64usize + j) * 128usize + col;
                sv = triangular_accumulate(a, new_values[prior], sv, guarded);
                sk = triangular_accumulate(a, cumulative_key[prior], sk, guarded);
            }
            let out = (h * 64usize + row) * 128usize + col;
            let vv = sub(values[out], sv);
            let kk = sub(decayed_beta[out], sk);
            new_values[out] = vv;
            cumulative_key[out] = kk;
            if !finite(vv) || !finite(kk) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
    }
}

#[cube(launch_unchecked)]
pub(crate) fn prior_products(
    cumulative_key: &[f32],
    decayed_query: &[f32],
    prior: &[f32],
    new_values: &[f32],
    correction: &mut [f32],
    inter: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] heads: usize,
) {
    let at = ABSOLUTE_POS;
    if at < heads * 8192usize {
        let h = at / 8192usize;
        let row = (at / 128usize) % 64usize;
        let col = at % 128usize;
        let mut a = 0.0f32;
        let mut b = 0.0f32;
        for j in 0..128usize {
            let state = prior[(h * 128usize + j) * 128usize + col];
            let pos = (h * 64usize + row) * 128usize + j;
            a = fused(cumulative_key[pos], state, a);
            b = fused(decayed_query[pos], state, b);
            if !finite(state) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
        a = sub(new_values[at], add(0.0f32, a));
        b = add(0.0f32, b);
        correction[at] = a;
        inter[at] = b;
        if !finite(a) || !finite(b) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

#[cube(launch_unchecked)]
pub(crate) fn core_product(
    attention: &[f32],
    correction: &[f32],
    inter: &[f32],
    core: &mut [f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    rows: u32,
    #[comptime] heads: usize,
) {
    let at = ABSOLUTE_POS;
    if at < heads * 8192usize {
        let h = at / 8192usize;
        let row = (at / 128usize) % 64usize;
        let col = at % 128usize;
        let mut dot = 0.0f32;
        for j in 0..64usize {
            dot = fused(
                attention[(h * 64usize + row) * 64usize + j],
                correction[(h * 64usize + j) * 128usize + col],
                dot,
            );
        }
        let y = add(inter[at], add(0.0f32, dot));
        core[at] = y;
        if row < usize::cast_from(rows) {
            let out = bf16(y);
            output[(row * heads + h) * 128usize + col] = out;
            if !finite(out) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
        if !finite(y) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

#[cube(launch_unchecked)]
pub(crate) fn state_product(
    decayed_key: &[f32],
    correction: &[f32],
    prior: &[f32],
    chunk_decay: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] heads: usize,
) {
    let at = ABSOLUTE_POS;
    if at < heads * 16384usize {
        let h = at / 16384usize;
        let row = (at / 128usize) % 128usize;
        let col = at % 128usize;
        let mut dot = 0.0f32;
        for j in 0..64usize {
            dot = fused(
                decayed_key[(h * 64usize + j) * 128usize + row],
                correction[(h * 64usize + j) * 128usize + col],
                dot,
            );
        }
        let y = add(mul(prior[at], chunk_decay[h]), add(0.0f32, dot));
        output[at] = y;
        if !finite(y) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

// The source SGEMM adds its separately initialized +0 plane. For finite
// words that changes only -0, including on devices that flush subnormals.
// Nonfinite products still reach the epilogues' sticky refusal checks.
#[cube]
fn plus_zero(dot: f32) -> f32 {
    if u32::reinterpret(dot) == 0x80000000u32 {
        0.0f32
    } else {
        dot
    }
}

#[cube(launch_unchecked)]
pub(crate) fn gram_epilogue(
    system: &mut [f32],
    attention: &mut [f32],
    decay: &[f32],
    status: &[Atomic<u32>],
) {
    let at = ABSOLUTE_POS;
    if at < system.len() {
        scale_grams(system, attention, at, decay[at], status, false);
    }
}

#[cube(launch_unchecked)]
pub(crate) fn gram_decay_epilogue(
    system: &mut [f32],
    attention: &mut [f32],
    cumulative: &[f32],
    final_exponents: &[f32],
    normal: &[u32],
    rare: &[u64],
    status: &[Atomic<u32>],
    rows: u32,
    #[comptime] bounded: bool,
    #[comptime] ieee: bool,
) {
    let at = ABSOLUTE_POS;
    if at < system.len() {
        let base = at / 4096usize * 64usize;
        let t = at / 64usize % 64usize;
        let s = at % 64usize;
        // exp(-inf) is exactly +0. The last active cumulative and all
        // following padding have identical bits (the serial scan adds +0).
        let d = if s > t {
            0.0f32
        } else if t + 1usize >= rows as usize {
            final_exponents[base + s]
        } else {
            let a = cumulative[base + t];
            let b = cumulative[base + s];
            let delta = if comptime!(ieee) {
                add_ieee(a, neg(b))
            } else {
                sub(a, b)
            };
            if comptime!(ieee) {
                crate::source_standalone_exp::negative::lane_with_mode(
                    delta, normal, rare, status, true,
                )
            } else if comptime!(bounded) {
                crate::source_standalone_exp::negative::bounded_lane(delta, normal, rare, status)
            } else {
                exp(delta, normal, rare, status)
            }
        };
        scale_grams(system, attention, at, d, status, ieee);
    }
}

#[cube]
fn scale_grams(
    system: &mut [f32],
    attention: &mut [f32],
    at: usize,
    decay: f32,
    status: &[Atomic<u32>],
    #[comptime] ieee: bool,
) {
    let x = plus_zero(system[at]);
    let y = plus_zero(attention[at]);
    // Preserve the original nonfinite path and its published sticky fault.
    let a = if comptime!(ieee) && finite(x) && finite(decay) {
        mul_ieee(x, decay)
    } else {
        mul_normal(x, decay)
    };
    let b = if comptime!(ieee) && finite(y) && finite(decay) {
        mul_ieee(y, decay)
    } else {
        mul_normal(y, decay)
    };
    system[at] = a;
    attention[at] = b;
    if !finite(a) || !finite(b) {
        status[0].fetch_or(NONFINITE_VALUE);
    }
}

#[cube(launch_unchecked)]
pub(crate) fn prior_epilogue(
    values: &[f32],
    cumulative_key: &[f32],
    correction: &mut [f32],
    inter: &mut [f32],
    status: &[Atomic<u32>],
) {
    let at = ABSOLUTE_POS;
    if at < correction.len() {
        let value = values[at];
        let a = add_normal(value, neg(plus_zero(correction[at])));
        let b = plus_zero(inter[at]);
        correction[at] = a;
        inter[at] = b;
        // Certify the solve results themselves, not just the two products.
        if !finite(value) || !finite(cumulative_key[at]) || !finite(a) || !finite(b) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

#[cube(launch_unchecked)]
pub(crate) fn core_epilogue(
    inter: &[f32],
    core: &mut [f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    rows: u32,
    #[comptime] heads: usize,
) {
    let at = ABSOLUTE_POS;
    if at < core.len() {
        let h = at / 8192usize;
        let row = (at / 128usize) % 64usize;
        let col = at % 128usize;
        let y = add_normal(inter[at], plus_zero(core[at]));
        core[at] = y;
        if row < usize::cast_from(rows) {
            let out = bf16(y);
            output[active_group(h, row, rows, heads) * 128usize + col] = out;
            if !finite(out) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
        if !finite(y) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

/// One contiguous RHS for the prior GEMMs. Grid Y selects a real, retained
/// member binding; no inference about backing allocation or offsets.
#[cube(launch_unchecked)]
pub(crate) fn gather_prior(
    priors: &Sequence<Box<[u32]>>,
    packed: &mut [u32],
    status: &[Atomic<u32>],
) {
    let member = usize::cast_from(CUBE_POS_Y);
    let local =
        usize::cast_from(CUBE_POS_X) * usize::cast_from(CUBE_DIM_X) + usize::cast_from(UNIT_POS);
    #[unroll]
    for b in 0..priors.len() {
        if member == b {
            let root = &priors[b];
            if local < root.len() {
                let bits = root[local];
                packed[member * root.len() + local] = bits;
                if (bits & 0x7f800000u32) == 0x7f800000u32 {
                    status[0].fetch_or(NONFINITE_VALUE);
                }
            }
        }
    }
}

#[cube]
fn state_word(prior: f32, decay: f32, product: f32, status: &[Atomic<u32>]) -> f32 {
    let y = mul_then_add_normal(prior, decay, plus_zero(product));
    if !finite(y) {
        status[0].fetch_or(NONFINITE_VALUE);
    }
    y
}

#[cube(launch_unchecked)]
pub(crate) fn state_epilogue_members(
    prior: &[f32],
    chunk_decay: &[f32],
    product: &[f32],
    candidates: &mut Sequence<Box<[f32]>>,
    status: &[Atomic<u32>],
) {
    let member = usize::cast_from(CUBE_POS_Y);
    let local =
        usize::cast_from(CUBE_POS_X) * usize::cast_from(CUBE_DIM_X) + usize::cast_from(UNIT_POS);
    let words = product.len() / candidates.len();
    if local < words {
        let at = member * words + local;
        let y = state_word(prior[at], chunk_decay[at / 16384usize], product[at], status);
        #[unroll]
        for b in 0..candidates.len() {
            if member == b {
                let root = &mut candidates[b];
                root[local] = y;
            }
        }
    }
}

#[cube(launch_unchecked)]
pub(crate) fn state_epilogue(
    prior: &[f32],
    chunk_decay: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
) {
    let at = ABSOLUTE_POS;
    if at < output.len() {
        let h = at / 16384usize;
        output[at] = state_word(prior[at], chunk_decay[h], output[at], status);
    }
}
