//! Shared source reduction and signed-byte decoding.
use cubecl::prelude::*;

#[cube]
pub(crate) fn signed_byte(value: u32) -> i32 {
    let mut result = i32::cast_from(value);
    if value >= 128u32 {
        result -= 256i32;
    }
    result
}

/// Request-major outputs and composites, shared immutable weight rows.
/// Compile away quotient and remainder on single-row launches.
#[cube]
pub(super) fn matrix_row(
    index: usize,
    #[comptime] rows: usize,
    #[comptime] batch: usize,
) -> (usize, usize) {
    let mut request = 0usize;
    let mut row = index;
    if comptime!(batch > 1) {
        request = index / rows;
        row = index % rows;
    }
    (request, row)
}

/// GGML reduction in independent eight-lane groups. All lanes participate.
#[cube]
pub(crate) fn wave_sum8(value: f32, #[comptime] denormals: bool) -> f32 {
    let mut sum = value;
    #[unroll]
    for step in 0..3usize {
        let other = plane_shuffle_xor(sum, 4u32 >> u32::cast_from(step));
        sum = if denormals {
            crate::source_arithmetic::add(sum, other)
        } else {
            sum + other
        };
    }
    sum
}

/// Kernel lanes preserve original GGML eight-way float reduction order.
#[cube]
pub(crate) fn eight_lane_reduce(lanes: &Array<f32>) -> f32 {
    let r0 = lanes[0] + lanes[4];
    let r1 = lanes[1] + lanes[5];
    let r2 = lanes[2] + lanes[6];
    let r3 = lanes[3] + lanes[7];
    (r0 + r2) + (r1 + r3)
}
