//! Packed Q4_K/Q5_K × signed Q8_K. One work item owns a complete row.
use super::common::eight_lane_reduce;
use crate::source_arithmetic::fused;
use cubecl::prelude::*;

#[cube]
fn factors(packed: &[u8], base: usize, group: usize) -> (i32, i32) {
    // Upper two bits of groups 0..4 complete the nibbles for 4..8.
    let at = base + group % 4;
    let s = u32::cast_from(packed[at + 4]);
    let m = u32::cast_from(packed[at + 8]);
    let mut scale = s & 63u32;
    let mut minimum = m & 63u32;
    if group >= 4usize {
        let tail = u32::cast_from(packed[at + 12]);
        scale = (tail & 15u32) | ((s >> 2u32) & 48u32);
        minimum = (tail >> 4u32) | ((m >> 2u32) & 48u32);
    }
    (i32::cast_from(scale), i32::cast_from(minimum))
}

#[cube(launch_unchecked)]
pub(crate) fn affine_k_q8_k_gemv(
    packed: &[u8],
    scales: &[f32],
    offsets: &[f32],
    q8: &[i32],
    output: &mut [f32],
    #[comptime] blocks: usize,
    #[comptime] rows: usize,
    #[comptime] high_plane: bool,
) {
    let row = ABSOLUTE_POS;
    if row < rows {
        let mut lanes = Array::<f32>::new(8usize);
        let mut minima = Array::<f32>::new(4usize);
        for i in 0..8usize {
            lanes[i] = 0.0;
        }
        for i in 0..4usize {
            minima[i] = 0.0;
        }
        for block in 0..blocks {
            let bid = row * blocks + block;
            let base = bid * if high_plane { 176usize } else { 144usize };
            let low = base + if high_plane { 48usize } else { 16usize };
            let mut products = Array::<i32>::new(8usize);
            for i in 0..8usize {
                products[i] = 0;
            }
            let mut correction = 0i32;
            for pair in 0..4usize {
                let (s0, m0) = factors(packed, base, pair * 2);
                let (s1, m1) = factors(packed, base, pair * 2 + 1);
                let mut sum0 = 0i32;
                let mut sum1 = 0i32;
                for i in 0..32usize {
                    let byte = u32::cast_from(packed[low + pair * 32 + i]);
                    let mut w0 = byte & 15u32;
                    let mut w1 = byte >> 4u32;
                    if high_plane {
                        let high =
                            u32::cast_from(packed[base + 16 + i]) >> u32::cast_from(pair * 2);
                        w0 |= (high & 1u32) << 4u32;
                        w1 |= (high & 2u32) << 3u32;
                    }
                    let at = block * 256 + pair * 64 + i;
                    let a0 = q8[at];
                    let a1 = q8[at + 32];
                    sum0 += a0;
                    sum1 += a1;
                    products[i / 4] += s0 * i32::cast_from(w0) * a0 + s1 * i32::cast_from(w1) * a1;
                }
                // Each 32-code sum equals two exact Q8_K subblock sums.
                let offset = m0 * sum0 + m1 * sum1;
                if high_plane {
                    correction += offset;
                } else {
                    minima[pair] = fused(offsets[bid], f32::cast_from(offset), minima[pair]);
                }
            }
            // Q5_K combines integer corrections before FMA; Q4_K keeps four lanes.
            if high_plane {
                minima[0] = fused(offsets[bid], f32::cast_from(correction), minima[0]);
            }
            for lane in 0..8usize {
                lanes[lane] = fused(scales[bid], f32::cast_from(products[lane]), lanes[lane]);
            }
        }
        let minimum = (minima[0] + minima[2]) + (minima[1] + minima[3]);
        output[row] = eight_lane_reduce(&lanes) + minimum;
    }
}
