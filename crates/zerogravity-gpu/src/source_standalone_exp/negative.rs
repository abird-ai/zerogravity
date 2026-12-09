//! Separate nonpositive/causal-mask source exp. Normal-only profile unchanged.
use crate::program_kernels::NONFINITE_VALUE;
use cubecl::prelude::*;

// The authenticated table starts with (1, +0). Runtime operands prevent the
// IR optimizer from eliding separate FP64 rounding/compensated residuals.
// Each FMA is exactly one multiply OR add, never a contracted source pair.
#[cube]
pub(crate) fn add64(a: f64, b: f64, table: &[u64]) -> f64 {
    fma(a, f64::reinterpret(table[0usize]), b)
}
#[cube]
fn mul64(a: f64, b: f64, table: &[u64]) -> f64 {
    fma(a, b, f64::reinterpret(table[1usize]))
}

/// Bounded [-64, 0] specialization; every other word retains the original lane.
#[cube]
pub(crate) fn bounded_lane(x: f32, normal: &[u32], table: &[u64], status: &[Atomic<u32>]) -> f32 {
    let bits = u32::reinterpret(x);
    let magnitude = bits & 0x7fffffffu32;
    let negative = (bits >> 31u32) != 0u32;
    if (negative | (bits == 0u32)) & (magnitude <= 0x42800000u32) {
        if magnitude <= 0x32800000u32 {
            // |x| <= 2^-26: n=0, table=(1,+0), correction in [-2^-26,0].
            1.0f32
        } else {
            // On this interval x and both split products are on a 2^-49
            // grid, so even after cancellation r²/2 is zero or >= 2^-99.
            // hi >= 1; adding the table tail stays on a 2^-122 grid. The
            // unscaled result exceeds 1/2 and the scale is at least 2^-93.
            crate::source_standalone_exp::mkl_ha(x, normal, true)
        }
    } else {
        lane(x, normal, table, status)
    }
}

#[cube]
pub(crate) fn lane(x: f32, normal: &[u32], table: &[u64], status: &[Atomic<u32>]) -> f32 {
    lane_with_mode(x, normal, table, status, false)
}

/// Same normal-domain polynomial in the qualified native IEEE mode.
/// The original rare/underflow FP64 path remains shared.
#[cube]
pub(crate) fn lane_with_mode(
    x: f32,
    normal: &[u32],
    table: &[u64],
    status: &[Atomic<u32>],
    #[comptime] ieee: bool,
) -> f32 {
    let mut result = 0.0f32;
    let magnitude = u32::reinterpret(x) & 0x7fffffffu32;
    if magnitude > 0x7f800000u32 || x > 0.0f32 {
        status[0].fetch_or(NONFINITE_VALUE);
    } else if x >= -f32::reinterpret(0x42aeac4fu32) {
        result = crate::source_standalone_exp::mkl_ha(x, normal, ieee);
    } else if x >= f32::reinterpret(0xc2cff1b4u32) {
        let wide = crate::source_float::widen_source(x);
        let scaled = mul64(wide, f64::reinterpret(0x40571547652b82feu64), table);
        let rounded = add64(scaled, 6755399441055744.0f64, table);
        let n = add64(rounded, -6755399441055744.0f64, table);
        let hi = mul64(n, f64::reinterpret(0xbf862e42fefa0000u64), table);
        let lo = mul64(n, f64::reinterpret(0xbd1cf79abc9e3b3au64), table);
        let r = add64(add64(hi, wide, table), lo, table);
        let p = mul64(f64::reinterpret(0x3f56c16a1c2a3ffdu64), r, table);
        let p = add64(p, f64::reinterpret(0x3f8111123aaf20d3u64), table);
        let p = mul64(p, r, table);
        let p = add64(p, f64::reinterpret(0x3fa5555555558fccu64), table);
        let p = mul64(p, r, table);
        let p = add64(p, f64::reinterpret(0x3fc55555555548f8u64), table);
        let p = mul64(p, r, table);
        let p = add64(p, 0.5f64, table);
        let p = mul64(p, r, table);
        let p = mul64(p, r, table);
        let p = add64(p, r, table);
        let bits = u32::cast_from(u64::reinterpret(rounded));
        let index = usize::cast_from((bits & 63u32) * 2u32);
        let correction = add64(p, f64::reinterpret(table[index + 1usize]), table);
        let hi = f64::reinterpret(table[index]);
        let correction = mul64(correction, hi, table);
        let exponent = ((bits >> 6u32) + 0x43bu32) & 0x7ffu32;
        let scale = f64::reinterpret(u64::cast_from(exponent) << 52u64);
        let correction = mul64(correction, scale, table);
        let hi = mul64(hi, scale, table);
        let sum = add64(hi, correction, table);
        let residual = add64(add64(hi, -sum, table), correction, table);
        let shifted = mul64(sum, 6442450944.0f64, table);
        let split = add64(add64(sum, shifted, table), -shifted, table);
        let tail = add64(add64(sum, -split, table), residual, table);
        let down = f64::reinterpret(0x3c30000000000000u64);
        let hi = mul64(split, down, table);
        let lo = mul64(tail, down, table);
        result = crate::source_float::round_source(add64(hi, lo, table), 0u32);
    }
    result
}
