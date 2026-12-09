//! One 32-unit cube per `[lane*head, padded row]`.
use super::active_group;
use crate::program_kernels::NONFINITE_VALUE;
use crate::source_arithmetic::{
    add_normal, div, finite, mul_normal, mul_then_add_normal, source_bf16,
};
use cubecl::prelude::*;

/// Source-ordered inverse norms, shared by split and fused Q/K layouts.
#[cube]
fn qk_inverse_plane32(
    query: &[f32],
    key: &[f32],
    q_src: usize,
    k_src: usize,
    status: &[Atomic<u32>],
) -> (f32, f32) {
    let lane = usize::cast_from(UNIT_POS);
    let mut qs = 0.0f32;
    let mut ks = 0.0f32;
    for block in 0..4usize {
        let d = block * 32usize + lane;
        let q = query[q_src + d];
        let k = key[k_src + d];
        // Two separately rounded ops, not a contracted square-add.
        qs = mul_then_add_normal(q, q, qs);
        ks = mul_then_add_normal(k, k, ks);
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
        parts[i] = add_normal(
            add_normal(add_normal(parts[i], parts[i + 8usize]), parts[i + 16usize]),
            parts[i + 24usize],
        );
    }
    sync_cube();
    // One lane per vector folds the eight group sums in source order.
    if lane < 2usize {
        let base = lane * 32usize;
        let mut sum = 0.0f32;
        for i in 0..8usize {
            sum = add_normal(sum, parts[base + i]);
        }
        let den = add_normal(sum, f32::reinterpret(0x358637bdu32));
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
    (parts[0usize], parts[32usize])
}

/// Parallel normalization of independent Q/K views into the padded chunk layout.
/// Retained independently of the fused seven-operand producer.
#[allow(dead_code)]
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
        let (qi, ki) = qk_inverse_plane32(query, key, src, src, status);
        for block in 0..4usize {
            let d = block * 32usize + lane;
            let q = mul_normal(
                mul_normal(query[src + d], qi),
                f32::reinterpret(0x3db504f3u32),
            );
            let k = mul_normal(key[src + d], ki);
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

/// Native V2 only. Form the seven actual dense operands from the Conv4
/// activation. Nothing crosses a row, head repeat group, or request boundary.
#[allow(dead_code, clippy::manual_range_contains)]
#[cube(launch_unchecked)]
pub(crate) fn prepare_qkv_plane32(
    activated: &[f32],
    beta: &[f32],
    exponents: &[f32],
    final_exponents: &[f32],
    scaled_query: &mut [f32],
    normalized_key: &mut [f32],
    k_beta: &mut [f32],
    value_rhs: &mut [f32],
    key_rhs: &mut [f32],
    decayed_query: &mut [f32],
    decayed_key: &mut [f32],
    status: &[Atomic<u32>],
    rows: u32,
    #[comptime] key_heads: usize,
    #[comptime] heads: usize,
) {
    let at = usize::cast_from(CUBE_POS_X);
    let lane = usize::cast_from(UNIT_POS);
    let t = at % 64usize;
    let dst = at * 128usize;
    if t < usize::cast_from(rows) {
        let group = active_group(at / 64usize, t, rows, heads);
        let h = group % heads;
        let row = (group / heads) * (key_heads * 2usize + heads) * 128usize;
        let q_src = row + (h / (heads / key_heads)) * 128usize;
        let k_src = q_src + key_heads * 128usize;
        let v_src = row + (2usize * key_heads + h) * 128usize;
        let (qi, ki) = qk_inverse_plane32(activated, activated, q_src, k_src, status);
        let b = beta[group];
        let e = exponents[at];
        let f = final_exponents[at];
        if !source_bf16(b) || b < 0.0f32 || b > 1.0f32 {
            status[0].fetch_or(NONFINITE_VALUE);
        }
        for block in 0..4usize {
            let d = block * 32usize + lane;
            let q = mul_normal(
                mul_normal(activated[q_src + d], qi),
                f32::reinterpret(0x3db504f3u32),
            );
            let k = mul_normal(activated[k_src + d], ki);
            let v = activated[v_src + d];
            let kb = mul_normal(k, b);
            let vb = mul_normal(v, b);
            let ke = mul_normal(kb, e);
            let qe = mul_normal(q, e);
            let kf = mul_normal(k, f);
            scaled_query[dst + d] = q;
            normalized_key[dst + d] = k;
            k_beta[dst + d] = kb;
            value_rhs[dst + d] = vb;
            key_rhs[dst + d] = ke;
            decayed_query[dst + d] = qe;
            decayed_key[dst + d] = kf;
            if !source_bf16(v)
                || !finite(q)
                || !finite(k)
                || !finite(kb)
                || !finite(vb)
                || !finite(ke)
                || !finite(qe)
                || !finite(kf)
            {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
    } else {
        for block in 0..4usize {
            let d = block * 32usize + lane;
            scaled_query[dst + d] = 0.0f32;
            normalized_key[dst + d] = 0.0f32;
            k_beta[dst + d] = 0.0f32;
            value_rhs[dst + d] = 0.0f32;
            // Padding in the staged producer is +0; its exponent factors
            // are nonnegative finite (including exp(-inf) = +0).
            key_rhs[dst + d] = 0.0f32;
            decayed_query[dst + d] = 0.0f32;
            decayed_key[dst + d] = 0.0f32;
        }
    }
}

#[cfg(test)]
mod tests;
