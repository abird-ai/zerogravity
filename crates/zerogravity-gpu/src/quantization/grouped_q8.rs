//! Packed 18-byte weights covering several independently scaled Q8_0 groups.
use super::activation::PARAMETER_WORDS;
use cubecl::prelude::*;

#[cube]
fn dot4(byte: u32, q8: &[i32], at: usize, #[comptime] one_bit: bool) -> i32 {
    let mut sum = 0i32;
    #[unroll]
    for i in 0..4usize {
        let a = q8[at + i];
        if one_bit {
            // GGML's signed-byte negation wraps -128 to itself.
            let bit = (byte >> u32::cast_from(i)) & 1u32;
            let product = (2i32 * i32::cast_from(bit) - 1i32) * a;
            sum += ((product + 128i32) & 255i32) - 128i32;
        } else {
            let bits = (byte >> u32::cast_from(i * 2)) & 3u32;
            sum += (i32::cast_from(bits) - 1i32) * a;
        }
    }
    sum
}

/// Four rows per wave32. Finite half scales and integer dots keep nonzero
/// products and sums on a 2^-48 lattice, well inside normal FP32 range.
/// Explicit HIP FMA preserves each source rounding without denormal emulation.
#[cube(launch_unchecked)]
pub(crate) fn grouped_q8_gemv(
    packed: &[u8],
    scales: &[f32],
    parameters: &[f32],
    q8: &[i32],
    output: &mut [f32],
    #[comptime] blocks: usize,
    #[comptime] rows: usize,
    #[comptime] one_bit: bool,
) {
    let row = ABSOLUTE_POS / 8usize;
    let lane = ABSOLUTE_POS % 8usize;
    let mut even = 0.0f32;
    let mut odd = 0.0f32;
    if row < rows {
        for block in 0..blocks {
            let index = row * blocks + block;
            let base = index * 18 + 2;
            let d = scales[index];
            if one_bit {
                // Q1_0 applies its weight scale after four activation FMAs.
                let mut sub = 0.0f32;
                #[unroll]
                for part in 0..4usize {
                    let group = block * 4 + part;
                    let byte = u32::cast_from(packed[base + part * 4 + lane / 2]);
                    let nibble = byte >> u32::cast_from(4 * (lane % 2));
                    let dot = dot4(nibble, q8, group * 32 + lane * 4, true);
                    sub = fma(
                        parameters[group * PARAMETER_WORDS + 2],
                        f32::cast_from(dot),
                        sub,
                    );
                }
                even = fma(d, sub, even);
            } else {
                // Q2_0 folds each scale pair first, alternating whole blocks.
                #[unroll]
                for part in 0..2usize {
                    let group = block * 2 + part;
                    let byte = u32::cast_from(packed[base + part * 8 + lane]);
                    let dot = dot4(byte, q8, group * 32 + lane * 4, false);
                    let scale = d * parameters[group * PARAMETER_WORDS + 2];
                    if (block & 1usize) == 0usize {
                        even = fma(scale, f32::cast_from(dot), even);
                    } else {
                        odd = fma(scale, f32::cast_from(dot), odd);
                    }
                }
            }
        }
    }
    if !one_bit {
        even += odd;
    }
    // Same 4,2,1 tree as eight_lane_reduce; no cross-row exchange.
    let pairs = even + plane_shuffle_xor(even, 4u32);
    let quads = pairs + plane_shuffle_xor(pairs, 2u32);
    let sum = quads + plane_shuffle_xor(quads, 1u32);
    if row < rows && lane == 0usize {
        output[row] = sum;
    }
}
