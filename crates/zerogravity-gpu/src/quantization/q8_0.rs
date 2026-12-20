//! Source-exact Q8_0 weights and dynamic activation projection.
use super::common::{eight_lane_reduce, matrix_row, signed_byte};
use crate::source_accumulation;
use cubecl::prelude::*;

/// One canonical Q8_0 × dynamic Q8_0 GGML dot, shared by B1 and
/// fused B>1. Original 8-lane FP32 reduction and scale math unchanged.
#[cube]
pub(crate) fn source_q8_0_dot(
    packed: &[u8],
    scales: &[f32],
    q8: &[i32],
    row: usize,
    scale_offset: usize,
    code_offset: usize,
    #[comptime] blocks: usize,
    #[comptime] wide_accumulate: bool,
) -> f32 {
    let mut lanes = Array::<f32>::new(8usize);
    for i in 0..8usize {
        lanes[i] = 0.0;
    }
    for block in 0..blocks {
        let bid = row * blocks + block;
        for lane in 0..8usize {
            let mut dot = 0i32;
            for sub in 0..4usize {
                let at = lane * 4 + sub;
                let w = signed_byte(u32::cast_from(packed[bid * 34 + 2 + at]));
                dot += w * q8[code_offset + block * 32 + at];
            }
            lanes[lane] = source_accumulation::source_mul_add(
                f32::cast_from(dot),
                scales[scale_offset + bid],
                lanes[lane],
                wide_accumulate,
            );
        }
    }
    eight_lane_reduce(&lanes)
}

#[cube(launch_unchecked)]
pub(crate) fn q8_0_q8_0_gemv(
    packed: &[u8],
    scales: &[f32],
    q8: &[i32],
    output: &mut [f32],
    #[comptime] blocks: usize,
    #[comptime] rows: usize,
    #[comptime] batch: usize,
    #[comptime] wide_accumulate: bool,
) {
    let index = ABSOLUTE_POS;
    if index < rows * batch {
        let (request, row) = matrix_row(index, rows, batch);
        output[index] = source_q8_0_dot(
            packed,
            scales,
            q8,
            row,
            request * rows * blocks,
            request * blocks * 32usize,
            blocks,
            wide_accumulate,
        );
    }
}
