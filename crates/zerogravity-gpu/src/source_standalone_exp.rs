//! Explicit standalone-exp lane; no family/model dispatch or fallback.
//! Original HA/FTZ-off normal domain only; physical qualification is separate.
use crate::program_kernels::NONFINITE_VALUE;
use crate::source_arithmetic::{add, mul, neg};
use cubecl::prelude::*;

pub(crate) mod negative;

// In the bounded specialization the authenticated first table pair is (1, +0).
// Runtime operands keep each fma a distinct rounding, not a contractible
// multiply/add pair. A -0 addend preserves the sign of an exact zero product.
#[cube]
fn ha_mul(a: f32, b: f32, table: &[u32], #[comptime] bounded: bool) -> f32 {
    if comptime!(bounded) {
        fma(a, b, f32::reinterpret(table[1usize] ^ 0x80000000u32))
    } else {
        mul(a, b)
    }
}

#[cube]
fn ha_add(a: f32, b: f32, table: &[u32], #[comptime] bounded: bool) -> f32 {
    if comptime!(bounded) {
        fma(a, f32::reinterpret(table[0usize]), b)
    } else {
        add(a, b)
    }
}

/// Original HA lane. All operations still use the shared source rounding.
#[cube]
pub(crate) fn mkl_ha_normal(x: f32, table: &[u32]) -> f32 {
    mkl_ha(x, table, false)
}

#[cube]
fn mkl_ha(x: f32, table: &[u32], #[comptime] bounded: bool) -> f32 {
    let scaled = ha_mul(x, f32::reinterpret(0x4338aa3bu32), table, bounded);
    let rounded = ha_add(scaled, 12582912.0f32, table, bounded);
    let n = ha_add(rounded, -12582912.0f32, table, bounded);
    let index = usize::cast_from((u32::reinterpret(rounded) & 127u32) * 2u32);
    let high = ha_mul(n, f32::reinterpret(0x3bb18000u32), table, bounded);
    let r = ha_add(x, neg(high), table, bounded);
    let low = ha_mul(n, f32::reinterpret(0x35de8083u32), table, bounded);
    let r = ha_add(r, low, table, bounded);
    let square = ha_mul(r, r, table, bounded);
    let quadratic = ha_mul(square, 0.5f32, table, bounded);
    let correction = ha_add(quadratic, r, table, bounded);
    let hi = f32::reinterpret(table[index]);
    let lo = f32::reinterpret(table[index + 1usize]);
    let corrected = ha_mul(correction, hi, table, bounded);
    let corrected = ha_add(corrected, lo, table, bounded);
    let unscaled = ha_add(corrected, hi, table, bounded);
    // Modulo2^32 exponent arithmetic. Splitting low/high bits avoids overflow
    // in the sum even in host-debug extraction of this actual shader body.
    let exponent = ((u32::reinterpret(rounded) & 0x7fffu32) + 0x3f80u32) & 0x7f80u32;
    let scale = f32::reinterpret(exponent << 16u32);
    ha_mul(unscaled, scale, table, bounded)
}

#[cube(launch_unchecked)]
pub(crate) fn normal_vector(
    input: &[f32],
    table: &[u32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] elements: usize,
) {
    // X covers the prepared vector width; Y optionally repeats that vector.
    let local =
        usize::cast_from(CUBE_POS_X) * usize::cast_from(CUBE_DIM_X) + usize::cast_from(UNIT_POS);
    if local < elements {
        let i = usize::cast_from(CUBE_POS_Y) * elements + local;
        let x = input[i];
        let bits = u32::reinterpret(x) & 0x7fffffffu32;
        if bits <= 0x42ae0000u32 {
            output[i] = mkl_ha_normal(x, table);
        } else {
            // Refuse through the original flight status before any publication.
            status[0].fetch_or(NONFINITE_VALUE);
            output[i] = 0.0f32;
        }
    }
}
