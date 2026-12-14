//! Packed Q2_K/Q3_K × signed Q8_K. Two 16-value subscales per plane.
use super::common::eight_lane_reduce;
use crate::source_arithmetic::fused;
use cubecl::prelude::*;

#[cube]
fn signed_scale(packed: &[u8], base: usize, group: usize) -> i32 {
    let lo = u32::cast_from(packed[base + 96 + group % 8]) >> u32::cast_from(4 * (group / 8));
    let hi = u32::cast_from(packed[base + 104 + group % 4]) >> u32::cast_from(2 * (group / 4));
    i32::cast_from((lo & 15u32) | ((hi & 3u32) << 4u32)) - 32
}

#[cube(launch_unchecked)]
pub(crate) fn low_k_q8_k_gemv(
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
        for i in 0..8usize {
            lanes[i] = 0.0;
        }
        for block in 0..blocks {
            let bid = row * blocks + block;
            let base = bid * if high_plane { 110usize } else { 84usize };
            let low = base + if high_plane { 32usize } else { 16usize };
            let mut products = Array::<i32>::new(8usize);
            for i in 0..8usize {
                products[i] = 0;
            }
            for plane in 0..8usize {
                let shift = u32::cast_from(2 * (plane % 4));
                let mut correction = 0i32;
                for half in 0..2usize {
                    let group = 2 * plane + half;
                    let mut minimum = 0i32;
                    let scale = if high_plane {
                        signed_scale(packed, base, group)
                    } else {
                        let factors = u32::cast_from(packed[base + group]);
                        minimum = i32::cast_from(factors >> 4u32);
                        i32::cast_from(factors & 15u32)
                    };
                    let mut sum = 0i32;
                    for i in 0..16usize {
                        let pos = half * 16 + i;
                        let bits = u32::cast_from(packed[low + (plane / 4) * 32 + pos]);
                        let mut code = i32::cast_from((bits >> shift) & 3u32);
                        if high_plane {
                            let high = u32::cast_from(packed[base + pos]);
                            if (high & (1u32 << u32::cast_from(plane))) == 0u32 {
                                code -= 4i32;
                            }
                        }
                        let a = q8[block * 256 + plane * 32 + pos];
                        products[pos / 4] += scale * code * a;
                        if !high_plane {
                            sum += a;
                        }
                    }
                    if !high_plane {
                        correction += minimum * sum;
                    }
                }
                // Q2_K adds each pair of minima to its product lane *before* the dot FMA.
                if !high_plane {
                    lanes[plane] = fused(offsets[bid], f32::cast_from(correction), lanes[plane]);
                }
            }
            for lane in 0..8usize {
                lanes[lane] = fused(scales[bid], f32::cast_from(products[lane]), lanes[lane]);
            }
        }
        output[row] = eight_lane_reduce(&lanes);
    }
}
