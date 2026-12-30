//! GGML FP32 normalization, Haswell dots and activation lanes. Adapted from llama.cpp
//! 1.1.1, ggml/src/ggml-cpu/{vec.cpp,vec.h,simd-mappings.h,llamafile/sgemm.cpp}
//! and ops.cpp (gated delta net in gdn.rs).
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

use crate::{Error, Result, accelerator::SiluRegion};
use zerogravity_core::numerics::all_finite_f32;

#[cfg(target_arch = "x86_64")]
pub(super) mod wide;

fn validate_rms_input(input: &[f32], eps: f32) -> Result<()> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(Error::Malformed("invalid source RMSNorm geometry".into()));
    }
    if !all_finite_f32(input) {
        return Err(Error::Malformed("nonfinite source RMSNorm input".into()));
    }
    Ok(())
}

fn sum_squares(x: &[f32]) -> f64 {
    x.iter().map(|&v| f64::from(v * v)).sum()
}

fn rms_scale(sum: f64, width: usize, eps: f32) -> f32 {
    let mean = (sum / width as f64) as f32;
    (mean + eps).sqrt().recip()
}

#[inline]
fn write_rms(row: &[f32], weights: &[f32], sum: f64, eps: f32, output: &mut Vec<f32>) {
    let inv = rms_scale(sum, row.len(), eps);
    output.extend(row.iter().zip(weights).map(|(&v, &w)| (v * inv) * w));
}

/// RMS inverse with rounded FP32 squares, an ordered FP64 sum, then
/// FP32 mean, epsilon, square root and reciprocal. The weights specify
/// the head width; the caller applies them and checks the final values.
pub fn source_rms_inverse(x: &[f32], weight: &[f32], eps: f32) -> Result<f32> {
    if x.len() != weight.len() || x.is_empty() {
        return Err(Error::Malformed("invalid source RMSNorm geometry".into()));
    }
    validate_rms_input(x, eps)?;
    Ok(rms_scale(sum_squares(x), x.len(), eps))
}

/// Source RMSNorm with separately rounded inverse and weight products.
pub fn source_rms_normalize(x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    source_grouped_rms_normalize(x, weight, 1, eps)
}

/// Independent head reductions, shared weights and one output allocation.
pub fn source_grouped_rms_normalize(
    input: &[f32],
    weights: &[f32],
    groups: usize,
    eps: f32,
) -> Result<Vec<f32>> {
    let width = weights.len();
    if width == 0 || groups == 0 || width.checked_mul(groups) != Some(input.len()) {
        return Err(Error::Malformed(
            "invalid grouped source RMS normalization dimensions".into(),
        ));
    }
    validate_rms_input(input, eps)?;
    let mut output = Vec::with_capacity(input.len());
    #[cfg(target_arch = "x86_64")]
    let input = if groups >= 4
        && width >= 128
        && width.is_multiple_of(4)
        && std::is_x86_feature_detected!("avx2")
        && zerogravity_core::numerics::source_f32_environment()
    {
        // SAFETY: AVX2 and source FP controls checked on this worker.
        unsafe { rms_tiles_avx2(input, weights, eps, &mut output) }
    } else {
        input
    };
    for row in input.chunks_exact(width) {
        write_rms(row, weights, sum_squares(row), eps, &mut output);
    }
    if !all_finite_f32(&output) {
        return Err(Error::Malformed("nonfinite source RMSNorm output".into()));
    }
    Ok(output)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn rms_tiles_avx2<'a>(
    input: &'a [f32],
    weights: &[f32],
    eps: f32,
    output: &mut Vec<f32>,
) -> &'a [f32] {
    use std::arch::x86_64::*;

    let width = weights.len();
    assert!(width.is_multiple_of(4));
    let mut tiles = input.chunks_exact(4 * width);
    for tile in &mut tiles {
        let mut sums = _mm256_setzero_pd();
        for i in (0..width).step_by(4) {
            let [mut a, mut b, mut c, mut d] = [0, 1, 2, 3].map(|head| {
                // SAFETY: four complete rows, each a multiple of four words.
                let v = unsafe { _mm_loadu_ps(tile.as_ptr().add(head * width + i)) };
                _mm_mul_ps(v, v)
            });
            // One head per FP64 lane. Add the rounded squares in source order.
            _MM_TRANSPOSE4_PS(&mut a, &mut b, &mut c, &mut d);
            for column in [a, b, c, d] {
                sums = _mm256_add_pd(sums, _mm256_cvtps_pd(column));
            }
        }
        let mut totals = [0.; 4];
        // SAFETY: exactly four FP64 lanes.
        unsafe { _mm256_storeu_pd(totals.as_mut_ptr(), sums) };
        for (row, sum) in tile.chunks_exact(width).zip(totals) {
            write_rms(row, weights, sum, eps, output);
        }
    }
    tiles.remainder()
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn avx2_available() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && zerogravity_core::numerics::source_f32_environment()
}

// Dispatch the whole row so the exponential and its ordered reduction
// stay in the same AVX2 loop. Only the finite maximum is reassociated.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) fn exp_sum_avx2<const PADDED: bool>(
    blocks: &[[f32; 8]],
    tail: &[f32],
    emit: impl FnMut(&[f32]),
) -> f64 {
    use std::arch::x86_64::*;
    let mut lanes = _mm256_set1_ps(f32::NEG_INFINITY);
    for block in blocks {
        // SAFETY: one complete unaligned eight-word block.
        lanes = _mm256_max_ps(lanes, unsafe { _mm256_loadu_ps(block.as_ptr()) });
    }
    let mut peaks = [0.; 8];
    // SAFETY: eight contiguous words.
    unsafe { _mm256_storeu_ps(peaks.as_mut_ptr(), lanes) };
    let max = peaks
        .into_iter()
        .chain(tail.iter().copied())
        .fold(f32::NEG_INFINITY, f32::max);
    super::exp_sum::<PADDED>(blocks, tail, emit, max, |x| exp8(x))
}

// GGML ggml_v_expf. |x| <= 80 guarantees |round(x * log2(e))| < 126.
// A mixed block with extreme values uses the scalar scaling branches.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
fn exp8(x: [f32; 8]) -> [f32; 8] {
    exp8_lanes(x)
}

// Inline into the SiLU loop; keep the AVX2/FMA wrapper for the softmax callback.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn exp8_lanes(mut x: [f32; 8]) -> [f32; 8] {
    if x.iter().fold(true, |ok, v| ok & (v.abs() <= 80.)) {
        // Array::map can outline the polynomial into scalar fmaf calls.
        for v in &mut x {
            *v = super::source_exp::<true>(*v);
        }
        x
    } else {
        x.map(super::ggml_source_exp)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) fn silu_avx2(blocks: &mut [[f32; 8]]) {
    for x in blocks {
        *x = silu8(*x);
    }
}

/// GGML SiLU with an optional, separately rounded product.
pub fn source_silu(region: SiluRegion<'_>) -> Result<Vec<f32>> {
    region.validate()?;
    let mut output = Vec::with_capacity(region.input.len());
    #[cfg(target_arch = "x86_64")]
    if region.input.len() >= 8 && avx2_available() {
        // SAFETY: AVX2/FMA and source FP controls checked on this worker.
        unsafe { write_silu_avx2(region.input, region.multiplier, &mut output) };
    }
    for i in output.len()..region.input.len() {
        let y = super::ggml_source_silu(region.input[i]);
        output.push(match region.multiplier {
            Some(m) => y * m[i],
            None => y,
        });
    }
    Ok(output)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn silu8(mut x: [f32; 8]) -> [f32; 8] {
    let e = exp8_lanes(x.map(|v| 0. - v));
    for i in 0..8 {
        x[i] /= 1. + e[i];
    }
    x
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn write_silu_avx2(input: &[f32], multiplier: Option<&[f32]>, output: &mut Vec<f32>) {
    let blocks = input.as_chunks::<8>().0;
    if let Some(m) = multiplier {
        for (&x, factors) in blocks.iter().zip(m.as_chunks::<8>().0) {
            let mut y = silu8(x);
            for i in 0..8 {
                y[i] *= factors[i];
            }
            output.extend_from_slice(&y);
        }
    } else {
        for &x in blocks {
            output.extend_from_slice(&silu8(x));
        }
    }
}

/// Source-order dot. Callers validate finiteness at the operator boundary.
pub fn source_dot_f32(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(Error::Malformed("source dot width mismatch".into()));
    }
    #[cfg(target_arch = "x86_64")]
    if a.len() >= 32 && avx2_available() {
        // SAFETY: checked AVX2 and FMA on this host.
        return Ok(unsafe { dot_avx2(a, b) });
    }
    Ok(dot(a, b))
}

// Keep GGML's four contiguous registers explicit. Auto-vectorization of
// the standalone dot otherwise shuffles even/odd lanes and spills sums.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    dots_avx2([a], b)[0]
}

// Share the right-hand load, not a reduction lane, across independent dots.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn dots_avx2<const N: usize>(a: [&[f32]; N], b: &[f32]) -> [f32; N] {
    use std::arch::x86_64::*;
    let a = a.map(|x| x.as_chunks::<32>());
    let (b, b_tail) = b.as_chunks::<32>();
    let mut sums = [[_mm256_setzero_ps(); 4]; N];
    for (j, y) in b.iter().enumerate() {
        let rows = a.map(|(x, _)| &x[j]);
        for i in 0..4 {
            // SAFETY: each 32-word chunk contains four unaligned vectors.
            let w = unsafe { _mm256_loadu_ps(y.as_ptr().add(i * 8)) };
            for (sum, row) in sums.iter_mut().zip(rows) {
                let x = unsafe { _mm256_loadu_ps(row.as_ptr().add(i * 8)) };
                sum[i] = _mm256_fmadd_ps(x, w, sum[i]);
            }
        }
    }
    std::array::from_fn(|i| finish(reduce_dot_avx2(sums[i]), a[i].1, b_tail))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn reduce_dot_avx2(sums: [std::arch::x86_64::__m256; 4]) -> f32 {
    use std::arch::x86_64::*;
    let lanes = _mm256_add_ps(
        _mm256_add_ps(sums[0], sums[2]),
        _mm256_add_ps(sums[1], sums[3]),
    );
    let halves = _mm_add_ps(
        _mm256_castps256_ps128(lanes),
        _mm256_extractf128_ps::<1>(lanes),
    );
    let pairs = _mm_hadd_ps(halves, halves);
    _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs))
}

pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let (a, a_tail) = a.as_chunks::<32>();
    let (b, b_tail) = b.as_chunks::<32>();
    let mut sums = [[0.0f32; 1]; 32];
    for (x, y) in a.iter().zip(b) {
        for i in 0..32 {
            sums[i][0] = x[i].mul_add(y[i], sums[i][0]);
        }
    }
    finish(reduce(&mut sums)[0], a_tail, b_tail)
}

// Same GGML tree for a single dot or C independent output channels.
#[inline(always)]
pub(super) fn reduce<const C: usize, const LANES: usize>(sums: &mut [[f32; C]; LANES]) -> [f32; C] {
    const { assert!(LANES == 8 || LANES == 32) };
    for offset in [16, 8, 4] {
        if offset >= LANES {
            continue;
        }
        let (low, high) = sums.split_at_mut(offset);
        for (a, b) in low.as_flattened_mut().iter_mut().zip(high.as_flattened()) {
            *a += *b;
        }
    }
    if LANES == 8 {
        // llamafile hsum: movehl, then movehdup (not two hadds).
        std::array::from_fn(|j| (sums[0][j] + sums[2][j]) + (sums[1][j] + sums[3][j]))
    } else {
        std::array::from_fn(|j| (sums[0][j] + sums[1][j]) + (sums[2][j] + sums[3][j]))
    }
}

// Accumulate rounded FP32 products separately in FP64, even below 32.
#[inline]
fn finish(reduced: f32, a_tail: &[f32], b_tail: &[f32]) -> f32 {
    let tail = a_tail
        .iter()
        .zip(b_tail)
        .map(|(&x, &y)| f64::from(x * y))
        .sum::<f64>();
    (f64::from(reduced) + tail) as f32
}
