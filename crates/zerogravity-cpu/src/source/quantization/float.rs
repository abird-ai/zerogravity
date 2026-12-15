//! Native float GGUF rows, llama.cpp 1.1.1 Haswell vec.cpp and llamafile/sgemm.cpp.
/*
MIT License

Copyright (c) 2023-2026 The ggml authors
Copyright 2024 Mozilla Foundation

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
use super::{GgmlBatch, f16_to_f32, sum8};
use zerogravity_core::encoding::ScalarDType;

#[inline(always)]
pub(super) fn dot(kind: ScalarDType, row: &[u8], input: &[f32], batch: GgmlBatch) -> f32 {
    match kind {
        ScalarDType::F32 => {
            let words = row.as_chunks::<4>().0;
            let weight = |i: usize| f32::from_le_bytes(words[i]);
            if batch == GgmlBatch::Matrix {
                matrix(input.iter().copied(), weight)
            } else {
                // The Haswell build contracts only the final 0–3 scalar
                // products. Complete four-word tails round before adding.
                let end = input.len() / 4 * 4;
                let mut sum = super::super::dot_f32_source_reduction(&input[..end], weight);
                for (i, &x) in input.iter().enumerate().skip(end) {
                    sum = weight(i).mul_add(x, sum);
                }
                sum
            }
        }
        ScalarDType::F16 => {
            let words = row.as_chunks::<2>().0;
            let weight = |i: usize| f16_to_f32(u16::from_le_bytes(words[i]));
            if batch == GgmlBatch::Matrix {
                matrix(input.iter().copied(), weight)
            } else {
                half_vector::<false>(input, weight)
            }
        }
        ScalarDType::Bf16 => {
            let words = row.as_chunks::<2>().0;
            let weight = |i: usize| f32::from_bits(u32::from(u16::from_le_bytes(words[i])) << 16);
            // GGML retries tinyBLAS after packing the F32 input to BF16.
            if batch == GgmlBatch::Matrix {
                matrix(input.iter().copied().map(bf16), weight)
            } else {
                half_vector::<true>(input, weight)
            }
        }
    }
}

#[inline(always)]
fn matrix(input: impl Iterator<Item = f32>, weight: impl Fn(usize) -> f32) -> f32 {
    let mut sums = [0.; 8];
    for (i, x) in input.enumerate() {
        sums[i % 8] = weight(i).mul_add(x, sums[i % 8]);
    }
    sum8(sums)
}

#[inline]
fn bf16(x: f32) -> f32 {
    let u = x.to_bits();
    f32::from_bits(u.wrapping_add(0x7fff + ((u >> 16) & 1)) & 0xffff_0000)
}

// F16 widens the weight and keeps F32 activations. BF16 rounds both
// operands to BF16 and uses a different register tree, even for prompts.
#[inline(always)]
fn half_vector<const BF: bool>(input: &[f32], weight: impl Fn(usize) -> f32) -> f32 {
    let mut sums = [[0.; 8]; 4];
    let mut end = input.len() / 32 * 32;
    for base in (0..end).step_by(32) {
        for (r, reg) in sums.iter_mut().enumerate() {
            for (lane, sum) in reg.iter_mut().enumerate() {
                let i = base + r * 8 + lane;
                *sum = if BF {
                    *sum + weight(i) * bf16(input[i])
                } else {
                    weight(i).mul_add(input[i], *sum)
                };
            }
        }
    }
    if !BF {
        while end + 8 <= input.len() {
            for (j, sum) in sums[0].iter_mut().enumerate() {
                *sum = weight(end + j).mul_add(input[end + j], *sum);
            }
            end += 8;
        }
    }
    let [a, b, c, d] = sums;
    let lanes = std::array::from_fn(|i| {
        if BF {
            (a[i] + c[i]) + (b[i] + d[i])
        } else {
            (a[i] + b[i]) + (c[i] + d[i])
        }
    });
    let mut value = f64::from(sum8(lanes));
    for (i, &x) in input.iter().enumerate().skip(end) {
        value += f64::from(weight(i) * if BF { bf16(x) } else { x });
    }
    value as f32
}
