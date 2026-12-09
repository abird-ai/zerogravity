//! Original distinct softplus/vector-scalar sigmoid/standalone-exp contracts.
use crate::program_kernels::NONFINITE_VALUE;
use crate::source_arithmetic::{add, bf16, finite, mul, neg, source_bf16};
use cubecl::prelude::*;

#[cube(launch_unchecked)]
pub(crate) fn biased_softplus(
    alpha: &[f32],
    bias: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] heads: usize,
) {
    let h = ABSOLUTE_POS;
    if h < heads {
        let x = add(alpha[h], bias[h]);
        let y = crate::source_sleef::softplus(x);
        output[h] = y;
        if !source_bf16(alpha[h]) || !finite(bias[h]) || !finite(y) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

#[cube(launch_unchecked)]
pub(crate) fn log_decay(
    a_exp: &[f32],
    softplus: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] heads: usize,
) {
    let h = ABSOLUTE_POS;
    if h < heads {
        let y = mul(neg(a_exp[h]), softplus[h]);
        output[h] = y;
        if !finite(y) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

#[cfg(feature = "qwen-source-qualification")]
pub(crate) use crate::source_sigmoid::{sigmoid, sigmoid_shift};

#[cube(launch_unchecked)]
pub(crate) fn gated(
    normalized: &[f32],
    gate: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] elements: usize,
    #[comptime] bf16_gamma: bool,
) {
    let i = ABSOLUTE_POS;
    if i < elements {
        let x = gate[i];
        output[i] = gated_value(
            normalized[i],
            x,
            crate::source_sleef::silu(x),
            status,
            bf16_gamma,
        );
    }
}

/// Initialize the immutable FP32 table from the source arithmetic on-device.
/// Every possible BF16 encoding has a slot; consumers retain their own rounding.
#[cfg(all(feature = "hip-source", feature = "hip"))]
#[cube(launch_unchecked)]
pub(crate) fn fill_silu_table(table: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i < table.len() {
        let x = f32::reinterpret(u32::cast_from(i) << 16u32);
        table[i] = if finite(x) {
            crate::source_sleef::silu(x)
        } else {
            f32::reinterpret(0x7fc00000u32)
        };
    }
}

/// The native table holds FP32 SiLU results, before any consumer's BF16 store.
/// Invalid gates are rejected by the caller; preserve positive overflow from Conv4.
#[cfg(all(feature = "hip-source", feature = "hip"))]
#[cube]
pub(crate) fn silu_bf16(x: f32, table: &[f32], #[comptime] lookup: bool) -> f32 {
    if comptime!(lookup) {
        let bits = u32::reinterpret(x);
        if source_bf16(x) {
            table[(bits >> 16u32) as usize]
        } else if bits == 0x7f800000u32 {
            x
        } else {
            f32::reinterpret(0x7fc00000u32)
        }
    } else {
        crate::source_sleef::silu(x)
    }
}

/// Same source epilogue, with the actual borrowed output extent rather than
/// a fixed token row. One dispatch covers independent token/head groups.
#[cfg(all(feature = "hip-source", feature = "hip"))]
#[cube(launch_unchecked)]
pub(crate) fn gated_rows(
    normalized: &[f32],
    gate: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    table: &[f32],
    #[comptime] bf16_gamma: bool,
    #[comptime] lookup: bool,
) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        let x = gate[i];
        output[i] = gated_value(
            normalized[i],
            x,
            silu_bf16(x, table, lookup),
            status,
            bf16_gamma,
        );
    }
}

#[cube]
pub(crate) fn gated_value(
    normalized: f32,
    gate: f32,
    silu: f32,
    status: &[Atomic<u32>],
    #[comptime] bf16_gamma: bool,
) -> f32 {
    let mut n = normalized;
    if comptime!(bf16_gamma) {
        n = bf16(n);
    }
    let y = bf16(mul(n, silu));
    if !source_bf16(gate) || !finite(y) {
        status[0].fetch_or(NONFINITE_VALUE);
    }
    y
}

#[cube(launch_unchecked)]
pub(crate) fn ffn_silu_mul(
    gate: &[f32],
    up: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] elements: usize,
) {
    let i = ABSOLUTE_POS;
    if i < elements {
        let s = bf16(crate::source_sleef::silu(gate[i]));
        let y = bf16(mul(s, up[i]));
        output[i] = y;
        if !source_bf16(gate[i]) || !source_bf16(up[i]) || !finite(y) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}
