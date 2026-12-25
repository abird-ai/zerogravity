//! Packed E4M3FN with 128×128 F32 inverse scales. Weight-only and
//! dynamic W8A8 are distinct CPU arithmetic contracts.
use super::MAX_MATRIX_ROWS;
use crate::codecs::e4m3fn_to_f32;
use crate::{Error, Result};
use rayon::prelude::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::__m256;
use zerogravity_core::encoding::{ScalarDType, StoredTensorEncoding};
use zerogravity_core::numerics::all_finite_f32;
use zerogravity_core::source::TensorSource;

const BLOCK: usize = 128;

/// Borrow packed [output,input] codes and their F32 weight_scale_inv grid
/// from one immutable source. No full-size dequantized weight allocation.
pub struct BlockScaledE4M3<'a> {
    codes: &'a [u8],
    scales: &'a [[u8; 4]],
    columns: usize,
    scale_columns: usize,
}

impl<'a> BlockScaledE4M3<'a> {
    /// Caller selects this exact format from the model configuration.
    pub fn bind(source: &'a dyn TensorSource, name: &str) -> Result<Self> {
        if !source.source_identity().is_bound() || !(name == "weight" || name.ends_with(".weight"))
        {
            return Err(Error::Malformed(
                "FP8 projection requires a bound weight".into(),
            ));
        }
        let weight = source.tensor(name)?;
        let grid = source.tensor(&format!("{name}_scale_inv"))?;
        weight.validate()?;
        grid.validate()?;
        if weight.kind != StoredTensorEncoding::F8E4M3
            || grid.kind != StoredTensorEncoding::Scalar(ScalarDType::F32)
        {
            return Err(Error::Unsupported(
                "FP8 projection requires E4M3FN codes and F32 inverse scales".into(),
            ));
        }
        let &[rows, columns] = weight.shape else {
            return Err(Error::Malformed("FP8 matrix rank".into()));
        };
        if rows > MAX_MATRIX_ROWS
            || grid.shape != [rows.div_ceil(BLOCK as u64), columns.div_ceil(BLOCK as u64)]
        {
            return Err(Error::Malformed(
                "FP8 inverse-scale geometry or matrix extent".into(),
            ));
        }
        let scales = grid.packed_bytes.as_chunks::<4>().0;
        if weight.packed_bytes.iter().any(|x| x & 0x7f == 0x7f)
            || scales.iter().any(|&b| {
                let d = f32::from_le_bytes(b);
                !d.is_finite() || d <= 0.0
            })
        {
            return Err(Error::Malformed("invalid FP8 code or inverse scale".into()));
        }
        // Both shapes already close exactly over addressable byte slices.
        Ok(Self {
            codes: weight.packed_bytes,
            scales,
            columns: columns as usize,
            scale_columns: grid.shape[1] as usize,
        })
    }

    /// F32 weight × inverse scale, then ordered F32 multiply-add per column.
    pub fn project(&self, input: &[f32]) -> Result<Vec<f32>> {
        self.validate_input(input)?;
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("fma") {
            // SAFETY: runtime feature check above, same rounded dot.
            return self.rows(|row, scales| unsafe { dot_fma(row, scales, input) });
        }
        self.rows(|row, scales| dot(row, scales, input))
    }

    /// Dynamic E4M3FN per 128 input channels. Eight ordered F32 lanes
    /// per block; scale by activation then weight, sum blocks in order.
    /// Caller owns input/output dtype boundaries (e.g. BF16).
    pub fn project_dynamic(&self, input: &[f32]) -> Result<Vec<f32>> {
        self.validate_input(input)?;
        if !self.columns.is_multiple_of(BLOCK) {
            return Err(Error::Unsupported(
                "FP8 requires complete activation groups".into(),
            ));
        }
        let inputs = input.as_chunks::<BLOCK>().0;
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
            // SAFETY: both target features checked; complete finite groups above.
            let groups = unsafe { Activation::groups_avx2(inputs) };
            if groups.len().is_multiple_of(4) {
                return self.rows(|row, scales| unsafe { dynamic_avx2::<4>(row, scales, &groups) });
            }
            return self.rows(|row, scales| unsafe { dynamic_avx2::<1>(row, scales, &groups) });
        }
        let groups: Vec<_> = inputs.iter().map(Activation::new).collect();
        self.rows(|row, scales| dynamic_dot(row, scales, &groups, block_dot))
    }

    /// Token-major activations and outputs. Decode each weight once for
    /// independent ordered dots; no weight repack or scale folding.
    pub fn project_dynamic_rows(&self, input: &[f32], rows: usize) -> Result<Vec<f32>> {
        if rows == 1 {
            return self.project_dynamic(input);
        }
        if rows == 0 || self.columns == 0 || self.columns.checked_mul(rows) != Some(input.len()) {
            return Err(Error::Malformed("FP8 projection rows".into()));
        }
        let width = self.codes.len() / self.columns;
        let count = width
            .checked_mul(rows)
            .ok_or_else(|| Error::Limit("FP8 projection extent".into()))?;
        let mut out = Vec::new();
        out.try_reserve_exact(count)
            .map_err(|_| Error::Limit("FP8 projection output".into()))?;
        #[cfg(target_arch = "x86_64")]
        if matches!(rows, 4 | 8)
            && self.columns.is_multiple_of(BLOCK)
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("fma")
        {
            for row in input.chunks_exact(self.columns) {
                self.validate_input(row)?;
            }
            out.resize(count, 0.);
            // SAFETY: all three features checked; complete finite groups.
            unsafe {
                let inputs = input.as_chunks::<BLOCK>().0;
                if rows == 8 {
                    self.input_tiles::<8, 1, 1>(inputs, &mut out);
                } else {
                    self.input_tiles::<4, 1, 1>(inputs, &mut out);
                }
            }
            if !all_finite_f32(&out) {
                return Err(Error::Malformed("nonfinite FP8 projection".into()));
            }
            return Ok(out);
        }
        for row in input.chunks_exact(self.columns) {
            out.extend(self.project_dynamic(row)?);
        }
        Ok(out)
    }

    // Reuse each weight across M inputs. Adjacent outputs within a
    // scale row may also share activation loads as in GGML's unrolled dot.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,f16c,fma")]
    fn input_tiles<const M: usize, const N: usize, const PANEL: usize>(
        &self,
        inputs: &[[f32; BLOCK]],
        out: &mut [f32],
    ) {
        const { assert!(matches!(M, 4 | 8) && BLOCK.is_multiple_of(PANEL * N)) };
        assert_eq!(inputs.len(), M * self.scale_columns);
        let mut groups = Vec::with_capacity(self.scale_columns);
        for k in 0..self.scale_columns {
            let mut tile = ActivationTile {
                values: [[[0.; 16]; M]; BLOCK / 16],
                scales: [0.; M],
            };
            for j in 0..M {
                let x = &inputs[j * self.scale_columns + k];
                let act = Activation::from_peak(x, crate::avx2::peak::<BLOCK, false>(x));
                tile.scales[j] = act.scale;
                for (panel, chunk) in tile.values.iter_mut().zip(act.values.as_chunks::<16>().0) {
                    panel[j] = *chunk;
                }
            }
            groups.push(tile);
        }
        // Every output panel belongs to one inverse-scale row.
        let stride = self.columns * N;
        assert!(self.codes.len().is_multiple_of(stride));
        let width = self.codes.len() / stride;
        let (out, tail) = out.as_chunks_mut::<N>();
        assert!(tail.is_empty() && out.len() == M * width);
        let mut rows = out.chunks_exact_mut(width).map(|r| r.par_chunks_mut(PANEL));
        let [a, b, c, d] = std::array::from_fn(|_| rows.next().unwrap());
        crate::runtime::record_generic_rayon();
        let tiles = self
            .codes
            .par_chunks(PANEL * stride)
            .with_min_len((32 * 1024 / (PANEL * stride)).max(1))
            .enumerate();
        let project = |(i, tile): (usize, &[u8]), dst: &mut [&mut [[f32; N]]]| {
            let start = i * PANEL * N / BLOCK * self.scale_columns;
            let scales = &self.scales[start..start + self.scale_columns];
            let mut panel = [[[0.; N]; M]; PANEL];
            dynamic_inputs_avx2(tile.as_chunks::<BLOCK>().0, scales, &groups, &mut panel);
            for (j, row) in dst.iter_mut().enumerate() {
                for (x, y) in row.iter_mut().zip(&panel) {
                    *x = y[j];
                }
            }
        };
        // Disjoint token-major destinations, no global transpose or repack.
        if M == 8 {
            let [e, f, g, h] = std::array::from_fn(|_| rows.next().unwrap());
            (a, b, c, d, e, f, g, h, tiles).into_par_iter().for_each(
                |(a, b, c, d, e, f, g, h, tile)| project(tile, &mut [a, b, c, d, e, f, g, h]),
            );
        } else {
            (a, b, c, d, tiles)
                .into_par_iter()
                .for_each(|(a, b, c, d, tile)| project(tile, &mut [a, b, c, d]));
        }
    }

    fn validate_input(&self, input: &[f32]) -> Result<()> {
        if input.len() != self.columns || !all_finite_f32(input) {
            return Err(Error::Malformed("FP8 projection input".into()));
        }
        Ok(())
    }

    fn rows(&self, compute: impl Fn(&[u8], &[[u8; 4]]) -> f32 + Sync) -> Result<Vec<f32>> {
        self.tiles(|[row], scales| [compute(row, scales)])
    }

    fn tiles<const N: usize>(
        &self,
        compute: impl Fn([&[u8]; N], &[[u8; 4]]) -> [f32; N] + Sync,
    ) -> Result<Vec<f32>> {
        const {
            assert!(BLOCK.is_multiple_of(N));
        }
        let stride = N * self.columns;
        assert!(self.codes.len().is_multiple_of(stride));
        crate::runtime::record_generic_rayon();
        let output = self
            .codes
            .par_chunks_exact(stride)
            .with_min_len((32 * 1024 / stride).max(1))
            .enumerate()
            .map(|(i, tile)| {
                let start = (i * N / BLOCK) * self.scale_columns;
                let scales = &self.scales[start..start + self.scale_columns];
                let rows = std::array::from_fn(|j| &tile[j * self.columns..(j + 1) * self.columns]);
                compute(rows, scales)
            })
            .collect::<Vec<_>>()
            .into_flattened();
        if !all_finite_f32(&output) {
            return Err(Error::Malformed("nonfinite FP8 projection".into()));
        }
        Ok(output)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn dot_fma(row: &[u8], scales: &[[u8; 4]], input: &[f32]) -> f32 {
    dot(row, scales, input)
}

#[inline(always)]
fn dot(row: &[u8], scales: &[[u8; 4]], input: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for ((codes, x), &bytes) in row.chunks(BLOCK).zip(input.chunks(BLOCK)).zip(scales) {
        let scale = f32::from_le_bytes(bytes);
        for (&code, &value) in codes.iter().zip(x) {
            sum = (e4m3fn_to_f32(code) * scale).mul_add(value, sum);
        }
    }
    sum
}

struct Activation {
    values: [f32; BLOCK],
    scale: f32,
}

impl Activation {
    fn new(input: &[f32; BLOCK]) -> Self {
        Self::from_peak(input, input.iter().fold(0.0f32, |a, x| a.max(x.abs())))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn groups_avx2(inputs: &[[f32; BLOCK]]) -> Vec<Self> {
        inputs
            .iter()
            .map(|input| Self::from_peak(input, crate::avx2::peak::<BLOCK, false>(input)))
            .collect()
    }

    #[inline(always)]
    fn from_peak(input: &[f32; BLOCK], peak: f32) -> Self {
        let scale = peak.max(1e-10) * (1.0 / 448.0);
        Self {
            values: input.map(|x| round_e4m3fn(x / scale)),
            scale,
        }
    }
}

// Finite input, saturating round-to-nearest-even. Keep the exact widened
// values for reuse across output rows; subnormals have a fixed 2^-9 step.
#[inline]
fn round_e4m3fn(x: f32) -> f32 {
    if x.abs() < 1.0 / 64.0 {
        return (x * 512.0).round_ties_even() / 512.0;
    }
    let bits = x.clamp(-448.0, 448.0).to_bits();
    f32::from_bits((bits + 0x7ffff + ((bits >> 20) & 1)) & !0xfffff)
}

#[inline(always)]
fn dynamic_dot<const N: usize>(
    row: &[u8],
    scales: &[[u8; 4]],
    groups: &[Activation],
    dot: impl Fn(&[[u8; BLOCK]; N], &[Activation; N]) -> [f32; N],
) -> f32 {
    debug_assert!(groups.len().is_multiple_of(N));
    let blocks = row.as_chunks::<BLOCK>().0;
    let mut sum = 0.0;
    for ((codes, x), weights) in blocks
        .as_chunks::<N>()
        .0
        .iter()
        .zip(groups.as_chunks::<N>().0)
        .zip(scales.as_chunks::<N>().0)
    {
        // Only the unscaled dots are independent. Keep both scales and
        // the final accumulation in the original block order.
        let dots = dot(codes, x);
        for i in 0..N {
            sum += dots[i] * x[i].scale * f32::from_le_bytes(weights[i]);
        }
    }
    sum
}

fn block_dot([codes]: &[[u8; BLOCK]; 1], [x]: &[Activation; 1]) -> [f32; 1] {
    let mut lanes = [0.0; 8];
    for i in 0..BLOCK {
        lanes[i % 8] += e4m3fn_to_f32(codes[i]) * x.values[i];
    }
    [crate::numerics::sum8(lanes)]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
fn dynamic_avx2<const N: usize>(row: &[u8], scales: &[[u8; 4]], groups: &[Activation]) -> f32 {
    use std::arch::x86_64::*;
    block_groups::<N>(row, scales, groups, |x, w, sum| {
        _mm256_add_ps(sum, _mm256_mul_ps(x, w))
    })
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(not(test), allow(dead_code))] // No clear gain on Zen 3.
#[target_feature(enable = "avx2,f16c,fma")]
fn dynamic_fma(row: &[u8], scales: &[[u8; 4]], groups: &[Activation]) -> f32 {
    // Only fuse the unscaled products. E4M3 × E4M3 fits in eight
    // significand bits, so only the lane addition rounds.
    block_groups::<4>(row, scales, groups, |x, w, sum| {
        std::arch::x86_64::_mm256_fmadd_ps(x, w, sum)
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,f16c")]
fn block_groups<const N: usize>(
    row: &[u8],
    scales: &[[u8; 4]],
    groups: &[Activation],
    mac: impl Fn(__m256, __m256, __m256) -> __m256,
) -> f32 {
    use std::arch::x86_64::*;
    dynamic_dot::<N>(row, scales, groups, |codes, input| {
        let mut sums = [_mm256_setzero_ps(); N];
        for i in (0..BLOCK).step_by(16) {
            for j in 0..N {
                let [a, b] = widen16(&codes[j].as_chunks::<16>().0[i / 16]);
                // SAFETY: two complete vectors in a 128-element group.
                let (lo, hi) = unsafe {
                    let x = input[j].values.as_ptr().add(i);
                    (_mm256_loadu_ps(x), _mm256_loadu_ps(x.add(8)))
                };
                sums[j] = mac(lo, a, sums[j]);
                sums[j] = mac(hi, b, sums[j]);
            }
        }
        sums.map(|sum| crate::avx2::sum8(sum) * 256.0)
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
fn widen16(codes: &[u8; 16]) -> [std::arch::x86_64::__m256; 2] {
    use std::arch::x86_64::*;
    // SAFETY: one complete unaligned vector.
    let bytes = unsafe { _mm_loadu_si128(codes.as_ptr().cast()) };
    // Clear the extra sign bit after widening. The binary16 bias
    // scales finite E4M3 values (including subnormals) by 2^-8.
    let wide = _mm256_slli_epi16::<7>(_mm256_cvtepi8_epi16(bytes));
    let half = _mm256_and_si256(wide, _mm256_set1_epi16(!0x4000));
    [
        _mm256_cvtph_ps(_mm256_castsi256_si128(half)),
        _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(half)),
    ]
}

// In weight-consumption order: one contiguous pair of vectors per input.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct ActivationTile<const M: usize> {
    values: [[[f32; 16]; M]; BLOCK / 16],
    scales: [f32; M],
}

// Reuse the packed source across activation rows. As in dynamic_fma,
// E4M3 products are exact in F32; both scale multiplies stay separate.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
fn dynamic_inputs_avx2<const M: usize, const N: usize, const PANEL: usize>(
    blocks: &[[u8; BLOCK]],
    scales: &[[u8; 4]],
    inputs: &[ActivationTile<M>],
    output: &mut [[[f32; N]; M]; PANEL],
) {
    use std::arch::x86_64::*;
    let stride = scales.len();
    // Stream one row by default. Wider output panels can reuse four
    // activation blocks (≤17 KiB) while keeping additions in order.
    let depth = if PANEL == 1 { stride } else { 4 };
    for first in (0..stride).step_by(depth) {
        let last = (first + depth).min(stride);
        for (rows, acc) in blocks.chunks_exact(N * stride).zip(output.iter_mut()) {
            for k in first..last {
                let group = &inputs[k];
                let weight = f32::from_le_bytes(scales[k]);
                let codes = std::array::from_fn::<_, N, _>(|j| &rows[j * stride + k]);
                let mut sums = [[_mm256_setzero_ps(); N]; M];
                for i in 0..BLOCK / 16 {
                    let weights = codes.map(|row| widen16(&row.as_chunks::<16>().0[i]));
                    for (row, input) in sums.iter_mut().zip(&group.values[i]) {
                        // SAFETY: two complete vectors in a 16-value panel.
                        let (lo, hi) = unsafe {
                            let ptr = input.as_ptr();
                            (_mm256_loadu_ps(ptr), _mm256_loadu_ps(ptr.add(8)))
                        };
                        for (sum, [a, b]) in row.iter_mut().zip(weights) {
                            *sum = _mm256_fmadd_ps(a, lo, *sum);
                            *sum = _mm256_fmadd_ps(b, hi, *sum);
                        }
                    }
                }
                if M == 8 && N == 1 {
                    let dots = crate::avx2::sum8_rows(std::array::from_fn(|i| sums[i][0]));
                    for (j, dot) in dots.into_iter().enumerate() {
                        acc[j][0] += dot * 256.0 * group.scales[j] * weight;
                    }
                } else {
                    for j in 0..M {
                        for (dst, sum) in acc[j].iter_mut().zip(sums[j]) {
                            *dst += crate::avx2::sum8(sum) * 256.0 * group.scales[j] * weight;
                        }
                    }
                }
            }
        }
    }
}

// Share activation loads across rows as in GGML vec.h's
// ggml_vec_dot_f16_unroll (MIT notice in quantization.rs).
#[cfg(target_arch = "x86_64")]
#[cfg_attr(not(test), allow(dead_code))] // Retained tile; contiguous blocks won on Zen 3.
#[target_feature(enable = "avx2,f16c,fma")]
fn dynamic_rows_avx2(rows: [&[u8]; 4], scales: &[[u8; 4]], groups: &[Activation]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut output = [0.0; 4];
    for (k, (x, &scale)) in groups.iter().zip(scales).enumerate() {
        // Retain the fixed extent through the inner loop.
        let block = |j: usize| &rows[j].as_chunks::<BLOCK>().0[k];
        let codes = [block(0), block(1), block(2), block(3)];
        let mut sums = [_mm256_setzero_ps(); 4];
        for (i, values) in x.values.as_chunks::<16>().0.iter().enumerate() {
            // SAFETY: two complete vectors in this chunk.
            let (lo, hi) = unsafe {
                (
                    _mm256_loadu_ps(values.as_ptr()),
                    _mm256_loadu_ps(values.as_ptr().add(8)),
                )
            };
            for j in 0..4 {
                let [a, b] = widen16(&codes[j].as_chunks::<16>().0[i]);
                // Two E4M3 significands need at most eight product bits.
                // The product is exact; only the addition rounds. Keep scales separate.
                sums[j] = _mm256_fmadd_ps(lo, a, sums[j]);
                sums[j] = _mm256_fmadd_ps(hi, b, sums[j]);
            }
        }
        for j in 0..4 {
            output[j] += crate::avx2::sum8(sums[j]) * 256.0 * x.scale * f32::from_le_bytes(scale);
        }
    }
    output
}

#[cfg(test)]
mod dynamic_tests {
    use super::*;

    #[test]
    fn saturate_and_round_ties_to_even() {
        for code in 0..126 {
            let a = e4m3fn_to_f32(code);
            let b = e4m3fn_to_f32(code + 1);
            let midpoint = (a + b) * 0.5;
            let even = if code % 2 == 0 { a } else { b };
            assert_eq!(round_e4m3fn(midpoint.next_down()), a);
            assert_eq!(round_e4m3fn(midpoint), even);
            assert_eq!(round_e4m3fn(-midpoint).to_bits(), (-even).to_bits());
            assert_eq!(round_e4m3fn(midpoint.next_up()), b);
        }
        assert_eq!(round_e4m3fn(-500.), -448.);
        assert_eq!(round_e4m3fn(500.), 448.);
        assert_eq!(Activation::new(&[0.; BLOCK]).scale, 1e-10 * (1. / 448.));
    }

    #[test]
    fn dynamic_rows_preserve_block_order_and_scales() {
        for (count, rows) in [(2, 129), (4, 132), (5, 132)] {
            let width = count * BLOCK;
            let codes: Vec<_> = (0..rows * width)
                .map(|i| ((i * 29 + i / BLOCK) % 256) as u8)
                .map(|x| if x & 127 == 127 { 0 } else { x })
                .collect();
            let scales =
                [0.025f32, 0.5, 1.5, 0.125, 0.75, 0.3, 0.03, 2.0, 0.15, 1.25].map(f32::to_le_bytes);
            let matrix = BlockScaledE4M3 {
                codes: &codes,
                scales: &scales[..2 * count],
                columns: width,
                scale_columns: count,
            };
            let input: Vec<_> = (0..width)
                .map(|i| (i as f32 - 97.) * if i < 128 { 0.1 } else { -0.001 })
                .collect();
            let groups: Vec<_> = input
                .as_chunks::<BLOCK>()
                .0
                .iter()
                .map(Activation::new)
                .collect();
            let output = matrix.project_dynamic(&input).unwrap();
            let mut batch = input.repeat(8);
            for (j, x) in batch.chunks_exact_mut(width).enumerate() {
                x.rotate_left(13 * j);
            }
            let tiled = matrix.project_dynamic_rows(&batch, 8).unwrap();
            for (x, y) in batch.chunks_exact(width).zip(tiled.chunks_exact(rows)) {
                assert!(
                    matrix
                        .project_dynamic(x)
                        .unwrap()
                        .iter()
                        .zip(y)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            #[cfg(target_arch = "x86_64")]
            if rows.is_multiple_of(4)
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("f16c")
                && is_x86_feature_detected!("fma")
            {
                // SAFETY: all three features checked, complete groups and tiles.
                let inputs = batch[..4 * width].as_chunks::<BLOCK>().0;
                let mut paired = vec![0.; 4 * rows];
                unsafe { matrix.input_tiles::<4, 2, 16>(inputs, &mut paired) };
                assert!(
                    paired
                        .iter()
                        .zip(&tiled)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                if count.is_multiple_of(4) {
                    let fused = matrix
                        .rows(|row, scales| unsafe { dynamic_fma(row, scales, &groups) })
                        .unwrap();
                    let tiled = matrix
                        .tiles(|rows, scales| unsafe { dynamic_rows_avx2(rows, scales, &groups) })
                        .unwrap();
                    for variant in [fused, tiled] {
                        assert!(
                            variant
                                .iter()
                                .zip(&output)
                                .all(|(a, b)| a.to_bits() == b.to_bits())
                        );
                    }
                }
            }
            for (i, row) in codes.chunks_exact(width).enumerate() {
                let expected = dynamic_dot(row, &scales[i / BLOCK * count..], &groups, block_dot);
                assert_eq!(output[i].to_bits(), expected.to_bits());
            }
            assert!(matrix.project_dynamic(&[0.; 128]).is_err());
            assert!(matrix.project_dynamic(&vec![f32::INFINITY; width]).is_err());
            assert_eq!(
                matrix.project_dynamic(&vec![0.; width]).unwrap(),
                vec![0.; rows]
            );
        }
    }
}

#[cfg(all(test, feature = "cache", unix))]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::{fs, io::Write, path::Path};
    use zerogravity_artifacts::{
        artifact::Artifact,
        cache::TransferAdmission,
        source_weights::{ExpectedSourceShard, SourceOpenLimits, SourceWeights},
    };
    use zerogravity_core::resource_arbiter::{PhysicalDeviceKey, ResourceArbiter, ResourceOwner};

    fn source(code: u8, scale: f32) -> SourceWeights {
        const FILE: &str = "original.safetensors";
        const N: usize = 129 * 129;
        let header = serde_json::to_vec(&serde_json::json!({
            "proj.weight":{"dtype":"F8_E4M3","shape":[129,129],"data_offsets":[0,N]},
            "proj.weight_scale_inv":{"dtype":"F32","shape":[2,2],"data_offsets":[N,N+16]}
        }))
        .unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(std::iter::repeat_n(code, N));
        for d in [scale, 2.0, 0.5, 4.0] {
            bytes.extend(d.to_le_bytes());
        }
        let index = serde_json::to_vec(&serde_json::json!({
            "metadata":{"total_size":N+16},
            "weight_map":{"proj.weight":FILE,"proj.weight_scale_inv":FILE}
        }))
        .unwrap();
        let path = std::env::temp_dir().join(format!("zg-fp8-{}", std::process::id()));
        let mut file = fs::OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        fs::remove_file(path).unwrap();
        file.write_all(&bytes).unwrap();
        let shard = ExpectedSourceShard::new(
            FILE.into(),
            Artifact::from_file(file, Path::new(FILE)).unwrap(),
            bytes.len() as u64,
            format!("{:x}", Sha256::digest(&bytes)),
        )
        .unwrap();
        let arbiter = ResourceArbiter::new();
        let resource = PhysicalDeviceKey::new("host", "fp8").unwrap();
        arbiter.register(resource.clone(), 64 << 20).unwrap();
        let host = TransferAdmission {
            arbiter,
            resource,
            owner: ResourceOwner::new("test", "fp8").unwrap(),
        };
        SourceWeights::prepare_verified_shards(
            &index,
            &format!("{:x}", Sha256::digest(&index)),
            vec![shard],
            SourceOpenLimits {
                max_owned_bytes: 1 << 20,
                max_metadata_bytes: 16 << 20,
                max_shards: 1,
                max_tensors: 2,
            },
            &host,
        )
        .unwrap()
        .materialize()
        .unwrap()
    }

    #[test]
    fn verified_block_scales_cover_both_partial_axes() {
        let weights = source(0xb8, 1.0);
        let matrix = BlockScaledE4M3::bind(&weights, "proj.weight").unwrap();
        let out = matrix.project(&[1.; 129]).unwrap();
        assert_eq!(&out[..128], &[-130.; 128]);
        assert_eq!(out[128], -68.);
        assert!(matrix.project(&[0.; 128]).is_err());
        assert!(matrix.project(&[f32::NAN; 129]).is_err());
        assert!(weights.matrix_f32("proj.weight").is_err());
        for (code, scale) in [(0x7f, 1.0), (0xff, 1.0), (0x38, 0.0), (0x38, f32::INFINITY)] {
            assert!(BlockScaledE4M3::bind(&source(code, scale), "proj.weight").is_err());
        }
    }
}
