//! Wave32 port of llama.cpp v1.1.1, ggml/src/ggml-cpu/arch/x86/quants.c:
//! ggml_vec_dot_iq4_nl_q8_0 and ggml_vec_dot_iq4_xs_q8_K (AVX2/FMA).
/*
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

use super::{activation::PARAMETER_WORDS, common::wave_sum8};
use crate::source_arithmetic::fused;
use cubecl::prelude::*;
use zerogravity_artifacts::codecs::low_bit::IQ4_LEVELS;

// Two immediates instead of a per-thread table or a device allocation.
const fn levels(start: usize) -> u64 {
    let mut packed = 0;
    let mut i = 0;
    while i < 8 {
        packed |= (IQ4_LEVELS[start + i] as u8 as u64) << (8 * i);
        i += 1;
    }
    packed
}
const LOW: u64 = levels(0);
const HIGH: u64 = levels(8);

#[cube]
pub(crate) fn lookup(key: u32) -> i32 {
    let table = select(key < 8u32, LOW, HIGH);
    let byte = u32::cast_from(table >> u64::cast_from((key & 7u32) * 8u32)) & 255u32;
    i32::cast_from(byte ^ 128u32) - 128i32
}

// Each lane owns four adjacent products. Low nibbles precede high nibbles.
#[cube]
fn dot4(packed: &[u8], base: usize, q8: &[i32], input: usize, lane: usize) -> i32 {
    let at = base + (lane % 4) * 4;
    let shift = u32::cast_from(lane / 4) * 4u32;
    let mut dot = 0i32;
    #[unroll]
    for i in 0..4usize {
        let key = (u32::cast_from(packed[at + i]) >> shift) & 15u32;
        dot += lookup(key) * q8[input + lane * 4 + i];
    }
    dot
}

#[cube(launch_unchecked)]
pub(crate) fn iq4_nl_q8_0_gemv(
    packed: &[u8],
    scales: &[f32],
    parameters: &[f32],
    q8: &[i32],
    output: &mut [f32],
    #[comptime] blocks: usize,
    #[comptime] rows: usize,
) {
    let row = ABSOLUTE_POS / 8usize;
    let lane = ABSOLUTE_POS % 8usize;
    let mut even = 0.0f32;
    let mut odd = 0.0f32;
    if row < rows {
        for pair in 0..blocks / 2 {
            let b = pair * 2;
            let idx = row * blocks + b;
            let d0 = scales[idx] * parameters[b * PARAMETER_WORDS + 2];
            let d1 = scales[idx + 1] * parameters[(b + 1) * PARAMETER_WORDS + 2];
            let p0 = dot4(packed, idx * 18 + 2, q8, b * 32, lane);
            let p1 = dot4(packed, (idx + 1) * 18 + 2, q8, (b + 1) * 32, lane);
            even = fma(d0, f32::cast_from(p0), even);
            odd = fma(d1, f32::cast_from(p1), odd);
        }
    }
    let mut sum = wave_sum8(even + odd, false);
    if comptime!(!blocks.is_multiple_of(2)) {
        // GGML adds an unpaired block after reduction. All 32 products
        // together fit exactly in an FP32 integer.
        let b = blocks - 1;
        let idx = row * blocks + b;
        let mut tail = 0.0f32;
        if row < rows {
            tail = f32::cast_from(dot4(packed, idx * 18 + 2, q8, b * 32, lane));
        }
        let dot = wave_sum8(tail, false);
        if row < rows {
            let d = scales[idx] * parameters[b * PARAMETER_WORDS + 2];
            sum = fma(d, dot, sum);
        }
    }
    if row < rows && lane == 0usize {
        output[row] = sum;
    }
}

#[cube(launch_unchecked)]
pub(crate) fn iq4_xs_q8_k_gemv(
    packed: &[u8],
    scales: &[f32],
    q8: &[i32],
    output: &mut [f32],
    #[comptime] blocks: usize,
    #[comptime] rows: usize,
) {
    let row = ABSOLUTE_POS / 8usize;
    let lane = ABSOLUTE_POS % 8usize;
    let mut acc = 0.0f32;
    if row < rows {
        for block in 0..blocks {
            let idx = row * blocks + block;
            let base = idx * 136;
            let mut dot = 0i32;
            for group in 0..8usize {
                let lo =
                    u32::cast_from(packed[base + 4 + group / 2]) >> u32::cast_from(4 * (group % 2));
                let hi =
                    u32::cast_from(packed[base + 2 + group / 4]) >> u32::cast_from(2 * (group % 4));
                let scale = i32::cast_from((lo & 15u32) | ((hi & 3u32) << 4u32)) - 32i32;
                dot += scale
                    * dot4(
                        packed,
                        base + 8 + group * 16,
                        q8,
                        block * 256 + group * 32,
                        lane,
                    );
            }
            acc = fused(scales[idx], f32::cast_from(dot), acc);
        }
    }
    let sum = wave_sum8(acc, true);
    if row < rows && lane == 0usize {
        output[row] = sum;
    }
}
