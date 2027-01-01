//! Pinned Torch CPU AVX2 BF16 output-first projection; original dot reduction.

// Numerical topology follows PyTorch cf30153c4c131c8164ee7798e5022d810682e2cb,
// ReducedPrecisionFloatGemvFastPathKernel.cpp and functional_base.h (AVX2).
// That reduction carries this ggml attribution; no foreign runtime is called.
//
// MIT License
// Copyright (c) 2023-2024 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
use crate::numerics::sum8;
use rayon::prelude::*;

pub(crate) fn dot_bf16_cpu_avx2(row: &[u8], x: &[f32]) -> f32 {
    dispatch(row.as_chunks::<2>().0, x, |[lo, hi]| {
        f32::from_le_bytes([0, 0, lo, hi])
    })
}

/// QK cache rows are already validated, widened BF16. No byte round trip.
pub(crate) fn dot_widened_bf16(row: &[f32], x: impl AsRef<[f32]>) -> f32 {
    dispatch(row, x, |v| v)
}

fn dispatch<T: Copy>(row: &[T], x: impl AsRef<[f32]>, widen: impl Fn(T) -> f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: both target features checked; identical reduction below.
        return unsafe { native_dot(row, x, widen) };
    }
    dot(row, x.as_ref(), widen)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn native_dot<T: Copy>(row: &[T], x: impl AsRef<[f32]>, widen: impl Fn(T) -> f32) -> f32 {
    use std::arch::x86_64::*;
    let x = x.as_ref();
    // Keep the eight Torch accumulators in registers. Autovectorizing
    // the scalar tree can split them into two-lane FMAs with spills.
    let mut sums = [_mm256_setzero_ps(); 8];
    let aligned = x.len() / 64 * 64;
    for (words, activations) in row[..aligned]
        .as_chunks::<64>()
        .0
        .iter()
        .zip(x.as_chunks::<64>().0)
    {
        let weights = words.as_chunks::<8>().0;
        let inputs = activations.as_chunks::<8>().0;
        for i in 0..8 {
            let w = weights[i].map(&widen);
            // SAFETY: two complete, possibly unaligned eight-word arrays.
            let (a, b) = unsafe {
                (
                    _mm256_loadu_ps(w.as_ptr()),
                    _mm256_loadu_ps(inputs[i].as_ptr()),
                )
            };
            sums[i] = _mm256_fmadd_ps(a, b, sums[i]);
        }
    }
    for offset in [4, 2, 1] {
        for i in 0..offset {
            sums[i] = _mm256_add_ps(sums[i], sums[i + offset]);
        }
    }
    finish(row, x, widen, crate::avx2::sum8(sums[0]))
}

// Each ZMM holds two adjacent Torch accumulators. Widen the source once
// for four readers, keeping all 64 independent FMA chains per reader.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
fn dot_four(weight: &[u8], input: [&[[f32; 64]]; 4]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut sums = [[_mm512_setzero_ps(); 4]; 4];
    for (block, words) in weight.as_chunks::<128>().0.iter().enumerate() {
        let rows = input.map(|row| &row[block]);
        for (i, packed) in words.as_chunks::<32>().0.iter().enumerate() {
            // SAFETY: 16 complete unaligned BF16 words, little endian on x86.
            let bits = unsafe { _mm256_loadu_si256(packed.as_ptr().cast()) };
            let w = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(bits)));
            for (row, sum) in rows.iter().zip(&mut sums) {
                // SAFETY: four complete vectors in each 64-element row block.
                let x = unsafe { _mm512_loadu_ps(row.as_ptr().add(16 * i)) };
                sum[i] = _mm512_fmadd_ps(w, x, sum[i]);
            }
        }
    }
    sums.map(|s| fold_wide(s))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma,avx512f")]
fn fold_wide([a, b, c, d]: [std::arch::x86_64::__m512; 4]) -> f32 {
    use std::arch::x86_64::*;
    let pairs = _mm512_add_ps(_mm512_add_ps(a, c), _mm512_add_ps(b, d));
    let lo = _mm512_castps512_ps256(pairs);
    let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(pairs)));
    // Same final reduction and empty-tail addition as native_dot.
    crate::avx2::sum8(_mm256_add_ps(lo, hi)) + 0.0
}

// Each dot keeps all 64 Torch FMA chains in four ZMMs. Two channels by
// three readers leaves eight registers for the widened weights and inputs.
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)] // Retained for other shapes; no serving selector after the X2 comparison.
#[target_feature(enable = "avx2,fma,avx512f")]
fn dot_pair<const R: usize>(weights: [&[u8]; 2], input: [&[[f32; 64]]; R]) -> [[f32; R]; 2] {
    use std::arch::x86_64::*;
    let blocks = input[0].len();
    let weights = weights.map(|w| &w.as_chunks::<128>().0[..blocks]);
    let input = input.map(|x| &x[..blocks]);
    let mut sums = [[[_mm512_setzero_ps(); 4]; R]; 2];
    for block in 0..blocks {
        let words = weights.map(|w| &w[block]);
        let rows = input.map(|row| &row[block]);
        for i in 0..4 {
            let widened = words.map(|packed| {
                let bytes = &packed.as_chunks::<32>().0[i];
                // SAFETY: 16 complete unaligned BF16 words, little endian on x86.
                let bits = unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) };
                _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(bits)))
            });
            for (r, row) in rows.iter().enumerate() {
                // SAFETY: a complete, possibly unaligned activation vector.
                let x = unsafe { _mm512_loadu_ps(row.as_chunks::<16>().0[i].as_ptr()) };
                for (w, channel) in widened.into_iter().zip(&mut sums) {
                    channel[r][i] = _mm512_fmadd_ps(w, x, channel[r][i]);
                }
            }
        }
    }
    sums.map(|channel| channel.map(|s| fold_wide(s)))
}

fn dot<T: Copy>(row: &[T], x: &[f32], widen: impl Fn(T) -> f32) -> f32 {
    let aligned = x.len() / 64 * 64;
    let mut registers = [[0.0f32; 8]; 8];
    let blocks = row[..aligned].as_chunks::<64>().0;
    for (words, activations) in blocks.iter().zip(x.as_chunks::<64>().0) {
        for (register, lanes) in registers.iter_mut().enumerate() {
            for (lane, sum) in lanes.iter_mut().enumerate() {
                let i = register * 8 + lane;
                *sum = widen(words[i]).mul_add(activations[i], *sum);
            }
        }
    }
    for offset in [4, 2, 1] {
        let (low, high) = registers.split_at_mut(offset);
        for (lanes, other) in low.iter_mut().zip(high.iter()) {
            for (sum, &value) in lanes.iter_mut().zip(other) {
                *sum += value;
            }
        }
    }
    finish(row, x, widen, sum8(registers[0]))
}

#[inline(always)]
fn finish<T: Copy>(row: &[T], x: &[f32], widen: impl Fn(T) -> f32, mut result: f32) -> f32 {
    let aligned = x.len() / 64 * 64;
    let vector_end = x.len() / 16 * 16;
    let weight = |i: usize| widen(row[i]);
    let mut tail = [0.0f32; 8];
    for chunk in (aligned..vector_end).step_by(16) {
        for (lane, sum) in tail.iter_mut().enumerate() {
            let i = chunk + lane;
            *sum = weight(i).mul_add(x[i], *sum);
            *sum = weight(i + 8).mul_add(x[i + 8], *sum);
        }
    }
    result += sum8(tail);
    for (i, &activation) in x.iter().enumerate().skip(vector_end) {
        result += weight(i) * activation;
    }
    result
}

/// Token-major source rows against an original `[output,input]` BF16 tensor.
/// Private BF16 results only; caller admits storage and retains source ownership.
/// Readers share a cache-hot weight row, not accumulators. No weight repack or
/// output transpose. This does not select a model, backend or execution phase.
pub fn project_bf16_rows(
    source: crate::accelerator::SourceIdentity,
    weights: zerogravity_core::source::SourceTensorRef<'_>,
    input: &[f32],
    rows: usize,
) -> crate::Result<Vec<f32>> {
    use crate::Error;
    let (outputs, columns, count) = geometry(source, weights, input, rows)?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_| Error::Limit("BF16 projection output allocation".into()))?;
    if result.capacity() != count {
        return Err(Error::Limit("BF16 projection output capacity".into()));
    }
    result.resize(count, 0.0);
    rows_into(
        weights.packed_bytes,
        input,
        &mut result,
        outputs,
        columns,
        outputs,
        super::norm::round_bf16,
    )?;
    Ok(result)
}

fn geometry(
    source: crate::accelerator::SourceIdentity,
    weights: zerogravity_core::source::SourceTensorRef<'_>,
    input: &[f32],
    rows: usize,
) -> crate::Result<(usize, usize, usize)> {
    use crate::Error;
    use zerogravity_core::{
        encoding::{ScalarDType, StoredTensorEncoding},
        numerics::ActivationPrecision,
    };
    if !source.is_bound() || !(1..=64).contains(&rows) {
        return Err(Error::Malformed(
            "BF16 projection source/row geometry".into(),
        ));
    }
    weights.validate()?;
    if weights.kind != StoredTensorEncoding::Scalar(ScalarDType::Bf16) || weights.shape.len() != 2 {
        return Err(Error::Unsupported(
            "BF16 projection original output-first tensor".into(),
        ));
    }
    let dimension = |n: u64| {
        usize::try_from(n)
            .ok()
            .filter(|n| *n > 0 && *n <= u32::MAX as usize)
            .ok_or_else(|| Error::Limit("BF16 projection dimension".into()))
    };
    let outputs = dimension(weights.shape[0])?;
    let columns = dimension(weights.shape[1])?;
    if columns.checked_mul(rows) != Some(input.len()) {
        return Err(Error::Malformed(
            "BF16 projection complete input rows".into(),
        ));
    }
    ActivationPrecision::Bf16WidenedF32.validate_values(input)?;
    let count = outputs
        .checked_mul(rows)
        .filter(|n| n.checked_mul(4).is_some())
        .ok_or_else(|| Error::Limit("BF16 projection output extent".into()))?;
    Ok((outputs, columns, count))
}

#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
/// Unrounded full-width Torch dots for a contiguous range of output
/// channels within each row of a larger token-major projection.
pub(crate) fn accumulate_bf16_rows_into(
    source: crate::accelerator::SourceIdentity,
    weights: zerogravity_core::source::SourceTensorRef<'_>,
    input: &[f32],
    rows: usize,
    result: &mut [f32],
    stride: usize,
) -> crate::Result<()> {
    use crate::Error;
    let (outputs, columns, _) = geometry(source, weights, input, rows)?;
    if stride < outputs
        || stride
            .checked_mul(rows - 1)
            .and_then(|n| n.checked_add(outputs))
            != Some(result.len())
        || stride.checked_mul(2).is_none()
    {
        return Err(Error::Malformed(
            "BF16 projection destination stride".into(),
        ));
    }
    rows_into(
        weights.packed_bytes,
        input,
        result,
        outputs,
        columns,
        stride,
        |value| {
            if value.is_finite() {
                Ok(value)
            } else {
                Err(Error::Malformed(
                    "nonfinite BF16 projection accumulation".into(),
                ))
            }
        },
    )
}

fn rows_into(
    matrix: &[u8],
    input: &[f32],
    result: &mut [f32],
    outputs: usize,
    columns: usize,
    stride: usize,
    finish: impl Fn(f32) -> crate::Result<f32> + Sync,
) -> crate::Result<()> {
    use crate::Error;
    let row_bytes = columns * 2;
    let min_rows = (32 * 1024 / row_bytes).max(1);
    // Every weight enters each ordered dot. A nonfinite weight (even with
    // zero activation) produces a nonfinite dot and the consumer refuses it.
    let project = |weight: &[u8], activation: &[f32]| finish(dot_bf16_cpu_avx2(weight, activation));
    let readers = input.len() / columns;
    if (3..=crate::source::STRIPE_ROWS).contains(&readers) {
        #[cfg(target_arch = "x86_64")]
        let wide = columns.is_multiple_of(64)
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("avx512f");
        // Split output channels once. Each stripe visits all readers before
        // advancing to the next weight row, including a partial final stride.
        return crate::source::project_stripes(
            matrix,
            row_bytes,
            outputs,
            result,
            stride,
            |out, weights, start| {
                #[cfg(target_arch = "x86_64")]
                let (out, input) = if wide {
                    let (groups, tail) = out.as_chunks_mut::<4>();
                    let mut inputs = input;
                    for group in groups {
                        let rows = std::array::from_fn(|_| {
                            inputs.split_off(..columns).unwrap().as_chunks::<64>().0
                        });
                        for (i, weight) in weights.chunks_exact(row_bytes).enumerate() {
                            // SAFETY: checked ISA, complete rows and no column tail.
                            let values = unsafe { dot_four(weight, rows) };
                            for (y, value) in group.iter_mut().zip(values) {
                                y[start + i] = finish(value)?;
                            }
                        }
                    }
                    (tail, inputs)
                } else {
                    (out, input)
                };
                if out.is_empty() {
                    return Ok(());
                }
                for (i, weight) in weights.chunks_exact(row_bytes).enumerate() {
                    for (y, x) in out.iter_mut().zip(input.chunks_exact(columns)) {
                        y[start + i] = project(weight, x)?;
                    }
                }
                Ok(())
            },
        );
    }
    for (input, output) in input.chunks(2 * columns).zip(result.chunks_mut(2 * stride)) {
        let (first, second) = input.split_at(columns);
        let (a, rest) = output.split_at_mut(outputs);
        crate::runtime::record_generic_rayon();
        if second.is_empty() {
            a.par_iter_mut()
                .zip(matrix.par_chunks_exact(row_bytes))
                .with_min_len(min_rows)
                .try_for_each(|(a, weight)| {
                    *a = project(weight, first)?;
                    Ok::<_, Error>(())
                })?;
        } else {
            let b = &mut rest[stride - outputs..stride];
            (a, b, matrix.par_chunks_exact(row_bytes))
                .into_par_iter()
                .with_min_len(min_rows)
                .try_for_each(|(a, b, weight)| {
                    *a = project(weight, first)?;
                    *b = project(weight, second)?;
                    Ok::<_, Error>(())
                })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod rows_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_bf16_vector_and_scalar_tails_match_pinned_actual_torch_golden_bits() {
        // Synthetic B1 F.linear, Torch cf30153..., CPU AVX2, no GPU.
        // x=1; w_i=(i%7-3)*2^-10, first=16384, last=-16384 if width>1.
        for (width, expected) in [
            (1, 0x4680_0000u32),
            (2, 0),
            (7, 0),
            (8, 0x3b80_0000),
            (9, 0),
            (15, 0x3b80_0000),
            (16, 0xbb40_0000),
            (17, 0xbb40_0000),
            (31, 0xbb40_0000),
            (32, 0xbb40_0000),
            (33, 0xbb40_0000),
            (47, 0xbb40_0000),
            (48, 0xbb00_0000),
            (49, 0),
            (63, 0),
            (64, 0x3b00_0000),
            (65, 0xba80_0000),
            (79, 0xba80_0000),
            (80, 0xbb40_0000),
            (95, 0xbb80_0000),
            (96, 0xbb40_0000),
            (127, 0x3b00_0000),
            (128, 0xbb40_0000),
            (129, 0xbb40_0000),
            (255, 0xbb00_0000),
            (256, 0xbb40_0000),
            (257, 0xbb40_0000),
            (1024, 0xbb40_0000),
        ] {
            let mut weight = (0..width)
                .map(|i| ((i % 7) as f32 - 3.0) * 2f32.powi(-10))
                .collect::<Vec<_>>();
            weight[0] = 16384.0;
            if width > 1 {
                weight[width - 1] = -16384.0;
            }
            let packed = weight
                .iter()
                .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
                .collect::<Vec<_>>();
            let input = vec![1.0; width];
            let value = dot_bf16_cpu_avx2(&packed, &input);
            assert_eq!(dot_widened_bf16(&weight, &input).to_bits(), value.to_bits());
            let word = value.to_bits();
            let rounded = word.wrapping_add(0x7fff + ((word >> 16) & 1)) & 0xffff_0000;
            assert_eq!(rounded, expected, "synthetic width={width}");
        }
    }
}
