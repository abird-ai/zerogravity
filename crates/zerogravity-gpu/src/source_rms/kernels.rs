//! Direct gamma and source-defined unit RMS; CPU cascade reduction order.
use crate::program_kernels::NONFINITE_VALUE;
use crate::source_arithmetic::*;
use crate::source_float::{round_source, widen_source};
use cubecl::prelude::*;

#[cube(launch_unchecked)]
pub(crate) fn squares(input: &[f32], output: &mut [f32], status: &[Atomic<u32>]) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        let x = input[i];
        let y = mul(x, x);
        output[i] = y;
        if !source_bf16(x) || !finite(y) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

/// Residual-RMS first pass: materialize the source-defined BF16 residual and
/// square that exact rounded value for the unchanged RMS reduction cascade.
#[cube(launch_unchecked)]
pub(crate) fn residual_squares(
    input: &[f32],
    prior: &[f32],
    residual: &mut [f32],
    squares: &mut [f32],
    status: &[Atomic<u32>],
) {
    let i = ABSOLUTE_POS;
    if i < squares.len() {
        let x = input[i];
        let y = prior[i];
        let z = bf16(add(x, y));
        let square = mul(z, z);
        residual[i] = z;
        squares[i] = square;
        if !source_bf16(x) || !source_bf16(y) || !source_bf16(z) || !finite(square) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}
#[cube(launch_unchecked)]
pub(crate) fn sum(input: &[f32], zero: &[f32], output: &mut [f32], #[comptime] width: usize) {
    let lane = usize::cast_from(UNIT_POS);
    let row = usize::cast_from(CUBE_POS_X);
    let z = zero[0];
    let mut subtotal = z;
    let mut carry = z;
    for iteration in 0..width / 32usize {
        subtotal = add(subtotal, input[row * width + iteration * 32usize + lane]);
        if (iteration + 1usize).is_multiple_of(16usize) {
            carry = add(carry, subtotal);
            subtotal = z;
        }
    }
    let total = fold_lanes(subtotal, carry, z, false);
    if lane == 0usize {
        output[row] = total;
    }
}

/// Preserve the original CPU cascade's lane and group order. The guarded
/// arithmetic uses native FP32 only for normal operands/results.
#[cube]
fn sum_add(a: f32, b: f32, #[comptime] guarded: bool) -> f32 {
    if comptime!(guarded) {
        add_normal(a, b)
    } else {
        add(a, b)
    }
}

#[cube]
fn fold_lanes(subtotal: f32, carry: f32, zero: f32, #[comptime] guarded: bool) -> f32 {
    let lane = usize::cast_from(UNIT_POS);
    let mut values = Shared::<[f32]>::new_slice(32usize);
    if lane < 32usize {
        values[lane] = sum_add(
            sum_add(sum_add(subtotal, carry, guarded), zero, guarded),
            zero,
            guarded,
        );
    }
    sync_cube();
    if lane < 8usize {
        values[lane] = sum_add(
            sum_add(
                sum_add(values[lane], values[8usize + lane], guarded),
                values[16usize + lane],
                guarded,
            ),
            values[24usize + lane],
            guarded,
        );
    }
    sync_cube();
    let mut total = zero;
    if lane == 0usize {
        for i in 0..8usize {
            total = sum_add(total, values[i], guarded);
        }
    }
    sum_add(zero, total, guarded)
}
#[cube]
fn scalar_value(x: f32, #[comptime] stage: u32, #[comptime] width: usize) -> f32 {
    let mut y = x;
    if comptime!(stage == 0) {
        y = round_source(widen_source(x) / f64::cast_from(width), 0u32);
    }
    if comptime!(stage == 1) {
        y = add(x, f32::reinterpret(0x358637bdu32));
    }
    if comptime!(stage == 2) {
        y = f32::cast_from(widen_source(x).sqrt());
    }
    if comptime!(stage == 3) {
        y = div(1.0f32, x);
    }
    y
}

#[cube(launch_unchecked)]
pub(crate) fn scalar(
    input: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] stage: u32,
    #[comptime] width: usize,
) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        let y = scalar_value(input[i], stage, width);
        output[i] = y;
        if !finite(y) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

/// Retained alternate RMS scalar chain: mean -> epsilon -> sqrt -> reciprocal.
/// Each stage retains the standalone kernel's f32 operation and status check.
/// Current gfx1150 Qwen keeps separate stages because the cascade loses wall time.
#[allow(dead_code)]
#[cube(launch_unchecked)]
pub(crate) fn scalar_cascade(
    input: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] width: usize,
) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        output[i] = inverse_value(input[i], status, width);
    }
}

#[cube]
fn inverse_value(total: f32, status: &[Atomic<u32>], #[comptime] width: usize) -> f32 {
    let mut y = scalar_value(total, 0u32, width);
    if !finite(y) {
        status[0].fetch_or(NONFINITE_VALUE);
    }
    y = scalar_value(y, 1u32, width);
    if !finite(y) {
        status[0].fetch_or(NONFINITE_VALUE);
    }
    y = scalar_value(y, 2u32, width);
    if !finite(y) {
        status[0].fetch_or(NONFINITE_VALUE);
    }
    y = scalar_value(y, 3u32, width);
    if !finite(y) {
        status[0].fetch_or(NONFINITE_VALUE);
    }
    y
}

/// One 32-thread wave per row, writing only the inverse for the vector tail.
#[cfg(all(feature = "hip-source", feature = "hip"))]
#[cube(launch_unchecked)]
pub(crate) fn region_inverse(
    input: &[f32],
    zero: &[f32],
    inverse: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] width: usize,
) {
    let lane = usize::cast_from(UNIT_POS);
    let row = usize::cast_from(CUBE_POS_X);
    let z = zero[0];
    let mut subtotal = z;
    let mut carry = z;
    let mut invalid = false;
    for iteration in 0..width / 32usize {
        let x = input[row * width + iteration * 32usize + lane];
        let square = mul_bf16(x, x);
        invalid |= !source_bf16(x) || !finite(square);
        subtotal = add_normal(subtotal, square);
        if (iteration + 1usize).is_multiple_of(16usize) {
            carry = add_normal(carry, subtotal);
            subtotal = z;
        }
    }
    if invalid {
        status[0].fetch_or(NONFINITE_VALUE);
    }
    let total = fold_lanes(subtotal, carry, z, true);
    if lane == 0usize {
        inverse[row] = inverse_value(total, status, width);
    }
}

/// One wave per row: materialize the BF16 residual and its RMS inverse.
#[cfg(all(feature = "hip-source", feature = "hip"))]
#[cube(launch_unchecked)]
pub(crate) fn region_residual_inverse(
    input: &[f32],
    prior: &[f32],
    residual: &mut [f32],
    zero: &[f32],
    inverse: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] width: usize,
) {
    let lane = usize::cast_from(UNIT_POS);
    let row = usize::cast_from(CUBE_POS_X);
    let z = zero[0];
    let mut subtotal = z;
    let mut carry = z;
    let mut invalid = false;
    for iteration in 0..width / 32usize {
        let i = row * width + iteration * 32usize + lane;
        let x = input[i];
        let y = prior[i];
        let r = bf16(add_normal(x, y));
        residual[i] = r;
        let square = mul_bf16(r, r);
        invalid |= !source_bf16(x) || !source_bf16(y) || !source_bf16(r) || !finite(square);
        subtotal = add_normal(subtotal, square);
        if (iteration + 1usize).is_multiple_of(16usize) {
            carry = add_normal(carry, subtotal);
            subtotal = z;
        }
    }
    if invalid {
        status[0].fetch_or(NONFINITE_VALUE);
    }
    let total = fold_lanes(subtotal, carry, z, true);
    if lane == 0usize {
        inverse[row] = inverse_value(total, status, width);
    }
}

/// Each stripe is one source lane in one 16-iteration segment. Stripes
/// are independent, so publish their ordered subtotals in-place in LDS.
/// Only complete segments enter carry; the last partial stays in subtotal.
#[cfg(all(feature = "hip-source", feature = "hip"))]
#[cube]
pub(crate) fn row_inverse(
    squares: &mut Shared<[f32]>,
    status: &[Atomic<u32>],
    z: f32,
    #[comptime] width: usize,
) -> f32 {
    let lane = usize::cast_from(UNIT_POS);
    let stride = usize::cast_from(CUBE_DIM_X);
    sync_cube();
    for stripe in range_stepped(lane, width.div_ceil(512usize) * 32usize, stride) {
        let first = stripe / 32usize * 512usize + stripe % 32usize;
        let mut part = z;
        for j in range_stepped(first, usize::min(first + 512usize, width), 32usize) {
            part = add_normal(part, squares[j]);
        }
        squares[first] = part;
    }
    sync_cube();
    let mut carry = z;
    let mut subtotal = z;
    if lane < 32usize {
        for seg in 0..width / 512usize {
            carry = add_normal(carry, squares[seg * 512usize + lane]);
        }
        if comptime!(!width.is_multiple_of(512)) {
            subtotal = squares[width / 512usize * 512usize + lane];
        }
    }
    let total = fold_lanes(subtotal, carry, z, true);
    // The fold's block barrier follows every last reader of squares.
    if lane == 0usize {
        squares[0] = inverse_value(total, status, width);
    }
    sync_cube();
    squares[0]
}

#[cfg(all(feature = "hip-source", feature = "hip"))]
#[cube(launch_unchecked)]
pub(crate) fn region_row(
    input: &[f32],
    zero: &[f32],
    gamma: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] width: usize,
    #[comptime] mode: u32,
) {
    let mut squares = Shared::<[f32]>::new_slice(width);
    let base = usize::cast_from(CUBE_POS_X) * width;
    let lane = usize::cast_from(UNIT_POS);
    let stride = usize::cast_from(CUBE_DIM_X);
    for j in range_stepped(lane, width, stride) {
        let x = input[base + j];
        let square = mul_normal(x, x);
        squares[j] = square;
        if !source_bf16(x) || !finite(square) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
    let inv = row_inverse(&mut squares, status, zero[0], width);
    for j in range_stepped(lane, width, stride) {
        output[base + j] = normalized_store(input[base + j], inv, gamma, j, status, mode, true);
    }
}

#[cfg(all(feature = "hip-source", feature = "hip"))]
#[cube(launch_unchecked)]
pub(crate) fn region_residual_row(
    input: &[f32],
    prior: &[f32],
    residual: &mut [f32],
    zero: &[f32],
    gamma: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] width: usize,
    #[comptime] mode: u32,
) {
    let mut squares = Shared::<[f32]>::new_slice(width);
    let base = usize::cast_from(CUBE_POS_X) * width;
    let lane = usize::cast_from(UNIT_POS);
    let stride = usize::cast_from(CUBE_DIM_X);
    for j in range_stepped(lane, width, stride) {
        let i = base + j;
        let x = input[i];
        let y = prior[i];
        let r = bf16(add_normal(x, y));
        residual[i] = r;
        let square = mul_normal(r, r);
        squares[j] = square;
        if !source_bf16(x) || !source_bf16(y) || !source_bf16(r) || !finite(square) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
    let inv = row_inverse(&mut squares, status, zero[0], width);
    for j in range_stepped(lane, width, stride) {
        let i = base + j;
        output[i] = normalized_store(residual[i], inv, gamma, j, status, mode, true);
    }
}
#[cube]
fn normalize_value(input: f32, inverse: f32) -> f32 {
    mul(input, inverse)
}

#[cube]
fn product(a: f32, b: f32, #[comptime] guarded: bool) -> f32 {
    if comptime!(guarded) {
        mul_normal(a, b)
    } else {
        mul(a, b)
    }
}

#[cube]
fn weight_value(input: f32, raw: f32, #[comptime] mode: u32, #[comptime] guarded: bool) -> f32 {
    let mut y = input;
    if comptime!(mode != 0u32) {
        let mut g = raw;
        if comptime!(mode == 2u32) {
            g = sum_add(1.0f32, raw, guarded);
        }
        if comptime!(mode == 3u32) {
            y = bf16(y);
        }
        y = product(y, g, guarded);
    }
    y
}

#[cube(launch_unchecked)]
pub(crate) fn normalize(
    input: &[f32],
    inverse: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] width: usize,
) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        let y = normalize_value(input[i], inverse[i / width]);
        output[i] = y;
        if !finite(y) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}
#[cube(launch_unchecked)]
pub(crate) fn weight(
    input: &[f32],
    gamma: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] width: usize,
    #[comptime] mode: u32,
) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        let mut raw = 0.0f32;
        if comptime!(mode != 0u32) {
            raw = gamma[i % width];
            if !finite(raw) || (mode == 1u32 && !source_bf16(raw)) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
        let y = weight_value(input[i], raw, mode, false);
        output[i] = y;
        if !finite(y) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}
#[cube(launch_unchecked)]
pub(crate) fn store(input: &[f32], output: &mut [f32], status: &[Atomic<u32>]) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        let y = bf16(input[i]);
        output[i] = y;
        if !finite(y) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
    }
}

/// Shared vector tail for a materialized inverse: normalize, gamma and store.
#[allow(dead_code)]
#[cube(launch_unchecked)]
pub(crate) fn normalize_weight_store(
    input: &[f32],
    inverse: &[f32],
    gamma: &[f32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] width: usize,
    #[comptime] mode: u32,
) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        output[i] = normalized_store(
            input[i],
            inverse[i / width],
            gamma,
            i % width,
            status,
            mode,
            false,
        );
    }
}

#[cube]
pub(crate) fn normalized_store(
    x: f32,
    inverse: f32,
    gamma: &[f32],
    j: usize,
    status: &[Atomic<u32>],
    #[comptime] mode: u32,
    #[comptime] guarded: bool,
) -> f32 {
    let normalized = product(x, inverse, guarded);
    let mut raw = 0.0f32;
    let mut invalid = !finite(normalized);
    if comptime!(mode != 0u32) {
        raw = gamma[j];
        invalid |= !finite(raw) || (mode == 1u32 && !source_bf16(raw));
    }
    let weighted = weight_value(normalized, raw, mode, guarded);
    let mut stored = weighted;
    if comptime!(mode != 3u32) {
        stored = bf16(weighted);
    }
    if invalid || !finite(weighted) || !finite(stored) {
        status[0].fetch_or(NONFINITE_VALUE);
    }
    stored
}
