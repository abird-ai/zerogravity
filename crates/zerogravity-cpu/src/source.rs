//! CPU access and operations over an immutable source owner.

pub mod fp8;
pub mod projection;
mod quantization;
#[cfg(test)]
mod scaled_tests;
#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
pub mod window_embedding;
#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
pub mod window_projection;

use crate::accelerator::{
    EmbeddingRegion, MatVecKernel, MatVecRegion, RegionExecution, SourceIdentity,
    validate_completed,
};
use crate::artifact::TensorInfo;
use crate::codecs::{AffineKBlock, dequantize, f16_to_f32, iq, low_bit};
use crate::numerics::torch_cpu::projection::dot_bf16_cpu_avx2;
use crate::{Error, Result};
use quantization::QuantizedActivation;
use rayon::prelude::*;
use std::path::Path;
use zerogravity_artifacts::SourceWeights;
use zerogravity_core::encoding::{QuantScheme, StoredTensorEncoding};
use zerogravity_core::numerics::{ActivationEncoding, ActivationPrecision, ProjectionContract};
use zerogravity_core::placement::PreparedTensorLayout;
pub(crate) const MAX_MATRIX_ROWS: u64 = 1_000_000;

#[derive(Debug)]
pub struct CpuWeights {
    source: SourceWeights,
    pub architecture: String,
}
impl std::ops::Deref for CpuWeights {
    type Target = SourceWeights;
    fn deref(&self) -> &Self::Target {
        &self.source
    }
}
impl CpuWeights {
    pub fn open(path: &Path) -> Result<Self> {
        let source = SourceWeights::open(path)?;
        let architecture = source.architecture().to_owned();
        Ok(Self {
            source,
            architecture,
        })
    }
    pub fn source_identity(&self) -> SourceIdentity {
        self.source.source_identity()
    }
    pub fn source_len(&self) -> usize {
        self.source.source_len()
    }
    pub fn contains(&self, key: &str) -> bool {
        self.source.contains(key)
    }
    pub fn tensor(&self, key: &str) -> Result<&TensorInfo> {
        self.source.tensor(key)
    }
    pub fn tensor_bytes(&self, key: &str) -> Result<&[u8]> {
        self.source.tensor_bytes(key)
    }
    pub fn vector(&self, name: &str) -> Result<Vec<f32>> {
        self.source.vector(name)
    }
    pub fn matrix_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.source.matrix_f32(name)
    }
    pub fn embedding_region<'a>(
        &'a self,
        token: u32,
        name: &'a str,
    ) -> Result<EmbeddingRegion<'a>> {
        self.source.embedding_region(token, name)
    }
    pub fn embed(&self, token: u32, name: &str) -> Result<Vec<f32>> {
        source_reference_embedding(self.embedding_region(token, name)?)
    }
    pub fn matvec_fp32_reference(&self, name: &str, input: &[f32]) -> Result<Vec<f32>> {
        SourceCpu::new(&self.source).matvec_fp32_reference(name, input)
    }
    pub fn matvec(&self, name: &str, input: &[f32]) -> Result<Vec<f32>> {
        SourceCpu::new(&self.source).matvec(name, input)
    }
    pub fn matvec_with(
        &self,
        name: &str,
        input: &[f32],
        provider: Option<&dyn MatVecKernel>,
    ) -> Result<Vec<f32>> {
        matvec_with_source(&self.source, name, input, provider)
    }
}

struct SourceCpu<'a>(&'a SourceWeights);
impl<'a> SourceCpu<'a> {
    fn new(source: &'a SourceWeights) -> Self {
        Self(source)
    }
}
impl std::ops::Deref for SourceCpu<'_> {
    type Target = SourceWeights;
    fn deref(&self) -> &Self::Target {
        self.0
    }
}
impl SourceCpu<'_> {
    /// Pure source-tensor dequantized f32 mathematical diagnostic.
    /// This is NOT the GGUF CPU execution path for quantized tensors:
    /// GGML pairs Q4_0 with Q8_0 activation blocks, Q4_1 with Q8_1, etc.
    /// Used for independently checked FP32 ideal-reference projection probes.
    pub fn matvec_fp32_reference(&self, name: &str, input: &[f32]) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        if t.kind == StoredTensorEncoding::I64
            || t.kind.requires_ggml_scale()
            || self.gguf_projection_scale(name).is_some()
        {
            return Err(Error::Unsupported(
                "source buffer is not a standalone projection weight".into(),
            ));
        }
        if input.is_empty()
            || t.shape.len() != 2
            || t.shape[0] != input.len() as u64
            || t.shape[1] > MAX_MATRIX_ROWS
        {
            return Err(Error::Malformed(format!(
                "FP32 reference matvec shape {name}"
            )));
        }
        let bytes = self.bytes(t)?;
        let row_len = t.kind.byte_len(t.shape[0])? as usize;
        let rows = t.shape[1] as usize;
        if rows.checked_mul(row_len) != Some(bytes.len()) {
            return Err(Error::Malformed(
                "FP32 matrix source geometry mismatch".into(),
            ));
        }
        let mut result = vec![0.0f32; rows];
        // Bounded Rayon split: <= MAX_MATRIX_ROWS rows, depth <= 20, no
        // nested Rayon and no per-worker deque growth beyond the splitter.
        crate::runtime::record_generic_rayon();
        result
            .par_iter_mut()
            .zip(bytes.par_chunks_exact(row_len))
            .for_each(|(out, row)| *out = dot_row(t.kind, row, input));
        Ok(result)
    }

    /// Authoritative original Rust source-math implementation, no device.
    pub fn matvec(&self, name: &str, input: &[f32]) -> Result<Vec<f32>> {
        self.matvec_with(name, input, None)
    }

    /// Optionally specialize a fully source-validated closed matvec region.
    /// A Completed result is validated before it can affect model state.
    /// Unsupported alone permits local CPU fallback; a device error does not.
    /// Future providers may cache source weights/device buffers independently.
    pub fn matvec_with(
        &self,
        name: &str,
        input: &[f32],
        provider: Option<&dyn MatVecKernel>,
    ) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        let scale = self.gguf_projection_scale(name);
        if t.kind == StoredTensorEncoding::I64 || (t.kind.requires_ggml_scale() && scale.is_none())
        {
            return Err(Error::Unsupported(
                "source buffer is not a standalone projection weight".into(),
            ));
        }
        if input.is_empty()
            || t.shape.len() != 2
            || t.shape[0] != input.len() as u64
            || t.shape[1] > MAX_MATRIX_ROWS
        {
            return Err(Error::Malformed(format!(
                "matvec '{}' mismatch: {:?} vs input {}",
                name,
                t.shape,
                input.len()
            )));
        }
        let rows = t.shape[1] as usize;
        let row_len = t.kind.byte_len(t.shape[0])? as usize;
        let source = self.bytes(t)?;
        if rows.checked_mul(row_len) != Some(source.len()) {
            return Err(Error::Malformed(
                "source matrix byte geometry mismatch".into(),
            ));
        }
        if !input.iter().all(|v| v.is_finite()) {
            return Err(Error::Malformed("nonfinite GEMV input".into()));
        }
        let request = MatVecRegion {
            source_identity: self.source_identity(),
            tensor_name: name,
            kind: t.kind,
            columns: input.len(),
            rows,
            packed_weights: source,
            activation: input,
        };
        if let Some(provider) = provider {
            if scale.is_some() {
                return Err(Error::Unsupported(
                    "matvec provider cannot bind GGUF scales".into(),
                ));
            }
            match provider.try_execute(request)? {
                RegionExecution::Unsupported => {}
                RegionExecution::Completed(values) => {
                    validate_completed(request, &values)?;
                    return Ok(values);
                }
            }
        }
        project_rows(request, ProjectionContract::Source, scale)
    }
}

pub fn matvec_with_source(
    source: &SourceWeights,
    name: &str,
    input: &[f32],
    provider: Option<&dyn MatVecKernel>,
) -> Result<Vec<f32>> {
    SourceCpu::new(source).matvec_with(name, input, provider)
}

/// Source row dequantization shared by CPU embedding and physical qualification.
pub fn source_reference_embedding(r: EmbeddingRegion<'_>) -> Result<Vec<f32>> {
    r.validate()?;
    let row = usize::try_from(r.kind.byte_len(r.width as u64)?)
        .map_err(|_| Error::Limit("embedding row size".into()))?;
    let offset = r.token as usize * row;
    let values = dequantize(r.kind, &r.packed_weights[offset..offset + row], r.width)?;
    r.validate_completed(&values)?;
    Ok(values)
}

/// Project a native matrix or one expert plane without materializing the
/// weight. The caller admits result and activation; partial tiles and reads
/// remain charged to this issuer. Preserve the packed row arithmetic.
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub fn project_gguf_matrix(
    source: &zerogravity_artifacts::source_weights::VerifiedTensorSource,
    matrix: &zerogravity_artifacts::source_weights::VerifiedMatrix,
    input: &[f32],
    cancelled: &std::sync::atomic::AtomicBool,
) -> Result<Vec<f32>> {
    let projection =
        zerogravity_artifacts::source_weights::VerifiedProjection::unscaled(matrix.clone())?;
    project_gguf(source, &projection, input, cancelled)
}

/// Project paired GGUF operands without ever exposing a standalone weight
/// window. The caller admits result and activation, as for unscaled matrices.
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub fn project_gguf(
    source: &zerogravity_artifacts::source_weights::VerifiedTensorSource,
    projection: &zerogravity_artifacts::source_weights::VerifiedProjection,
    input: &[f32],
    cancelled: &std::sync::atomic::AtomicBool,
) -> Result<Vec<f32>> {
    let rows = projection.tile_rows(source)?;
    let count = projection.rows();
    if projection.columns() != input.len() || count as u64 > MAX_MATRIX_ROWS {
        return Err(Error::Malformed("GGUF projection geometry".into()));
    }
    let tensor = projection.tensor();
    let tiled = rows < count;
    let _tile = tiled
        .then(|| source.reserve_workspace(rows * size_of::<f32>()))
        .transpose()?;
    let mut result = if tiled {
        Vec::with_capacity(count)
    } else {
        Vec::new()
    };
    let mut previous = None;
    for start in (0..count).step_by(rows) {
        let end = (start + rows).min(count);
        let window = source.read_projection_rows(projection, start..end, cancelled, previous)?;
        let (packed_weights, scale) = window.operands();
        let values = project_rows(
            MatVecRegion {
                source_identity: source.source_identity(),
                tensor_name: &tensor.name,
                kind: tensor.kind,
                columns: projection.columns(),
                rows: end - start,
                packed_weights,
                activation: input,
            },
            ProjectionContract::Source,
            scale,
        )?;
        if cancelled.load(std::sync::atomic::Ordering::Acquire) {
            return Err(Error::State("GGUF projection cancelled".into()));
        }
        if !tiled {
            return Ok(values);
        }
        result.extend(values);
        previous = Some(window);
    }
    Ok(result)
}

/// Apply the packed source dot directly to the authenticated row span.
/// The caller admits output and activation scratch. No provider/cache key
/// is minted for a subrange or an expert plane.
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub fn project_gguf_window(
    window: &zerogravity_artifacts::source_weights::TensorWindow,
    input: &[f32],
) -> Result<Vec<f32>> {
    let matrix = window.matrix();
    if matrix.axes() != crate::accelerator::program::MatrixAxes::InputOutput {
        return Err(Error::Unsupported(
            "expected native GGUF matrix axes".into(),
        ));
    }
    source_reference_projection(MatVecRegion {
        source_identity: matrix.source_identity(),
        tensor_name: &matrix.tensor().name,
        kind: matrix.tensor().kind,
        columns: matrix.columns(),
        rows: window.row_range().len(),
        packed_weights: window.as_slice(),
        activation: input,
    })
}

/// Exact Rust CPU interpretation of a standalone immutable GGUF GEMV region.
///
/// Used both by normal CPU execution and opt-in *physical* accelerator
/// qualification so the latter compares identical runtime activations and
/// source tensor bytes without loading a second model or duplicating the
/// mathematical implementation. Not an idealized dequantized FP32 dot.
pub fn source_reference_projection(region: MatVecRegion<'_>) -> Result<Vec<f32>> {
    source_reference_projection_with_profile(region, ProjectionContract::Source)
}

pub fn source_reference_projection_with_profile(
    region: MatVecRegion<'_>,
    profile: ProjectionContract,
) -> Result<Vec<f32>> {
    project_rows(region, profile, None)
}

// Only SourceCpu may supply a scale: from the same immutable GGUF as the row.
fn project_rows(
    region: MatVecRegion<'_>,
    profile: ProjectionContract,
    scale: Option<&[[u8; 4]]>,
) -> Result<Vec<f32>> {
    if region.rows == 0
        || region.rows as u64 > MAX_MATRIX_ROWS
        || region.columns == 0
        || region.activation.len() != region.columns
        || region.tensor_name.is_empty()
        || !region.activation.iter().all(|v| v.is_finite())
    {
        return Err(Error::Malformed(
            "invalid source reference projection region".into(),
        ));
    }
    if profile == ProjectionContract::TorchCpuBf16Avx2 {
        if region.kind
            != StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16)
        {
            return Err(Error::Unsupported(
                "CPU BF16 AVX2 profile requires BF16 source rows".into(),
            ));
        }
        if !region.source_identity.is_bound()
            || region.activation.iter().any(|x| x.to_bits() & 0xffff != 0)
        {
            return Err(Error::Malformed(
                "CPU BF16 AVX2 profile needs bound source and BF16 activations".into(),
            ));
        }
    }
    let layout = PreparedTensorLayout::packed_rows(region.kind, region.columns, region.rows)?;
    let row_bytes = layout.row_bytes();
    if layout.byte_len()? != region.packed_weights.len() {
        return Err(Error::Malformed(
            "source reference projection weight size mismatch".into(),
        ));
    }
    // Prepare source GGML Q8 activation once, not a changed dequantized-F32
    // diagnostic. All dot_row primitives below are shared with CPU Qwen.
    let encoding = match (scale, region.kind) {
        (Some(_), StoredTensorEncoding::Quantized(QuantScheme::NvFp4)) => {
            ActivationEncoding::GgmlQ8_0
        }
        (Some(_), StoredTensorEncoding::F8E4M3) => {
            ActivationEncoding::Scalar(ActivationPrecision::F32)
        }
        _ => profile.activation(region.kind)?,
    };
    let activation = QuantizedActivation::prepare(encoding, region.activation)?;
    let dot = quantization::row_dot(region.kind, region.rows, region.activation, &activation);
    let mut output = vec![0f32; region.rows];
    // Bounded Rayon split: <= MAX_MATRIX_ROWS rows, depth <= 20, no nested
    // Rayon and no per-worker deque growth beyond the splitter.
    crate::runtime::record_generic_rayon();
    output
        .par_iter_mut()
        .zip(region.packed_weights.par_chunks_exact(row_bytes))
        .for_each(|(dst, row)| {
            *dst = if profile == ProjectionContract::TorchCpuBf16Avx2 {
                dot_bf16_cpu_avx2(row, region.activation)
            } else {
                dot(row)
            };
        });
    // GGML mul_mat_ext broadcasts after reduction, not into the codes or activations.
    if let Some(scale) = scale {
        if let [scalar] = scale {
            let factor = f32::from_le_bytes(*scalar);
            output.iter_mut().for_each(|v| *v *= factor);
        } else {
            if scale.len() != output.len() {
                return Err(Error::Malformed("GGUF projection scale extent".into()));
            }
            for (v, &factor) in output.iter_mut().zip(scale) {
                *v *= f32::from_le_bytes(factor);
            }
        }
    }
    if !output.iter().all(|v| v.is_finite()) {
        return Err(Error::Malformed(format!(
            "nonfinite result from matrix '{}'",
            region.tensor_name
        )));
    }
    Ok(output)
}

/// Inner GEMV reference with direct byte decoding, avoiding a full f32 expansion
/// GGML x86 AVX2+FMA f32 dot numerical reduction, written as portable scalar
/// lanes. Four 8-wide accumulators receive fused multiply-adds in blocks of 32.
/// The two reduction trees and final horizontal adds deliberately preserve
/// the source's FP32 rounding points. A single scalar f32 sum accumulates
/// in a different order; it was the first observable mismatch in Qwen3.5
/// Gated DeltaNet's F32 ssm_alpha projection and caused downstream amplification.
///
/// This is a source/ISA-specific numerical reference, not an optimized SIMD
/// implementation, and is independent of a foreign inference runtime.
#[inline(always)]
fn dot_f32_source_reduction(x: &[f32], weight: impl Fn(usize) -> f32) -> f32 {
    let np = x.len() & !31usize;
    let mut accum = [[0.0f32; 8]; 4];
    for base in (0..np).step_by(32) {
        for (j, lanes) in accum.iter_mut().enumerate() {
            for (lane, sum) in lanes.iter_mut().enumerate() {
                let index = base + j * 8 + lane;
                *sum = weight(index).mul_add(x[index], *sum);
            }
        }
    }
    let mut reduced = [0.0f32; 8];
    for (lane, sum) in reduced.iter_mut().enumerate() {
        *sum = (accum[0][lane] + accum[2][lane]) + (accum[1][lane] + accum[3][lane]);
    }
    // GGML Haswell: low 128 + high 128, two SSE horizontal additions.
    let horizontal = [
        reduced[0] + reduced[4],
        reduced[1] + reduced[5],
        reduced[2] + reduced[6],
        reduced[3] + reduced[7],
    ];
    let mut result = (horizontal[0] + horizontal[1]) + (horizontal[2] + horizontal[3]);
    for (index, &v) in x.iter().enumerate().skip(np) {
        result += weight(index) * v;
    }
    result
}

fn dot_values(values: impl Iterator<Item = f32>, x: &[f32]) -> f32 {
    values.zip(x).fold(0., |sum, (w, &v)| sum + w * v)
}

fn dot_row(kind: StoredTensorEncoding, row: &[u8], x: &[f32]) -> f32 {
    use crate::codecs::iq::Grid;
    use zerogravity_core::encoding::{QuantScheme::*, StoredTensorEncoding::Quantized};
    match kind {
        StoredTensorEncoding::I64 | StoredTensorEncoding::F8E4M3 | Quantized(NvFp4) => {
            unreachable!("validated floating projection")
        }
        StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32) => {
            let words = row.as_chunks::<4>().0;
            dot_f32_source_reduction(x, |i| f32::from_le_bytes(words[i]))
        }
        StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F16)
        | StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16) => row
            .chunks_exact(2)
            .zip(x)
            .map(|(b, &v)| {
                let raw = u16::from_le_bytes([b[0], b[1]]);
                (if kind
                    == StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F16)
                {
                    f16_to_f32(raw)
                } else {
                    f32::from_bits(u32::from(raw) << 16)
                }) * v
            })
            .sum(),
        Quantized(Q8_0) => {
            let mut sum = 0f32;
            for (block, inp) in row.chunks_exact(34).zip(x.chunks_exact(32)) {
                let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let dot: f32 = block[2..]
                    .iter()
                    .zip(inp)
                    .map(|(&q, &v)| (q as i8 as f32) * v)
                    .sum();
                sum = dot.mul_add(scale, sum);
            }
            sum
        }
        Quantized(Q4_0) | Quantized(Q4_1) => {
            let len = if kind == Quantized(Q4_0) { 18 } else { 20 };
            let mut sum = 0f32;
            for (block, inp) in row.chunks_exact(len).zip(x.chunks_exact(32)) {
                let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let offset = if kind == Quantized(Q4_0) {
                    -8.0 * scale
                } else {
                    f16_to_f32(u16::from_le_bytes([block[2], block[3]]))
                };
                let bytes = &block[len - 16..];
                let mut dot = 0f32;
                for i in 0..16 {
                    dot += (f32::from(bytes[i] & 15) * scale + offset) * inp[i];
                    dot += (f32::from(bytes[i] >> 4) * scale + offset) * inp[i + 16];
                }
                sum += dot;
            }
            sum
        }
        Quantized(Q5_0) => dot_values(low_bit::q5::<22>(row.as_chunks().0), x),
        Quantized(Q5_1) => dot_values(low_bit::q5::<24>(row.as_chunks().0), x),
        Quantized(Iq2Xxs) => dot_values(iq::Iq2Xxs.values(row.as_chunks().0), x),
        Quantized(Iq2Xs) => dot_values(iq::Iq2Xs.values(row.as_chunks().0), x),
        Quantized(Iq3Xxs) => dot_values(iq::Iq3Xxs.values(row.as_chunks().0), x),
        Quantized(Iq1S) => dot_values(iq::Iq1S.values(row.as_chunks().0), x),
        Quantized(Iq3S) => dot_values(iq::Iq3S.values(row.as_chunks().0), x),
        Quantized(Iq2S) => dot_values(iq::Iq2S.values(row.as_chunks().0), x),
        Quantized(Iq1M) => dot_values(iq::Iq1M.values(row.as_chunks().0), x),
        Quantized(MxFp4) => dot_values(low_bit::mxfp4(row.as_chunks().0), x),
        Quantized(Q1_0) => dot_values(low_bit::q1_0(row.as_chunks().0), x),
        Quantized(Q2_0) => dot_values(low_bit::q2_0(row.as_chunks().0), x),
        Quantized(Q2K) => dot_values(low_bit::q2_k(row.as_chunks().0), x),
        Quantized(Q3K) => dot_values(low_bit::q3_k(row.as_chunks().0), x),
        Quantized(Iq4Nl) => dot_values(low_bit::iq4_nl(row.as_chunks().0), x),
        Quantized(Iq4Xs) => dot_values(low_bit::iq4_xs(row.as_chunks().0), x),
        Quantized(Tq1_0) => dot_values(low_bit::tq1_0(row.as_chunks().0), x),
        Quantized(Tq2_0) => dot_values(low_bit::tq2_0(row.as_chunks().0), x),
        Quantized(Q4K) => row
            .as_chunks::<144>()
            .0
            .iter()
            .map(AffineKBlock::q4)
            .flat_map(AffineKBlock::values)
            .zip(x)
            .fold(0., |sum, (w, &v)| sum + w * v),
        Quantized(Q5K) => row
            .as_chunks::<176>()
            .0
            .iter()
            .map(AffineKBlock::q5)
            .flat_map(AffineKBlock::values)
            .zip(x)
            .fold(0., |sum, (w, &v)| sum + w * v),
        Quantized(Q6K) => {
            let mut sum = 0.0f32;
            for (b, inp) in row.chunks_exact(210).zip(x.chunks_exact(256)) {
                let d = f16_to_f32(u16::from_le_bytes([b[208], b[209]]));
                for half in 0..2 {
                    let low = &b[half * 64..half * 64 + 64];
                    let high = &b[128 + half * 32..128 + half * 32 + 32];
                    let scales = &b[192 + half * 8..192 + half * 8 + 8];
                    for lane in 0..32 {
                        let hi = high[lane];
                        for group in 0..4 {
                            let lo = if group < 2 {
                                low[lane + group * 32] & 15
                            } else {
                                low[lane + (group - 2) * 32] >> 4
                            };
                            let q = ((lo | (((hi >> (group * 2)) & 3) << 4)) as i32 - 32) as f32;
                            let scale = scales[group * 2 + lane / 16] as i8 as f32;
                            sum += d * scale * q * inp[half * 128 + group * 32 + lane];
                        }
                    }
                }
            }
            sum
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_projection(
        weights: &[f32],
        input: &[f32],
        profile: ProjectionContract,
    ) -> Result<Vec<f32>> {
        let packed = weights
            .iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect::<Vec<_>>();
        source_reference_projection_with_profile(
            MatVecRegion {
                source_identity: SourceIdentity::for_new_allocation().unwrap(),
                tensor_name: "synthetic.bf16.weight",
                kind: StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
                columns: input.len(),
                rows: weights.len() / input.len(),
                packed_weights: &packed,
                activation: input,
            },
            profile,
        )
    }

    #[test]
    fn explicit_bf16_avx2_keeps_lane_cancellation_separate_from_legacy_serial_sum() {
        let mut weight = vec![0.0; 128];
        weight[0] = 16384.0;
        weight[1] = 2f32.powi(-10);
        weight[64] = -16384.0;
        let input = [1.0; 128];
        assert_eq!(
            bf16_projection(&weight, &input, ProjectionContract::Source).unwrap(),
            [0.0]
        );
        assert_eq!(
            bf16_projection(&weight, &input, ProjectionContract::TorchCpuBf16Avx2).unwrap(),
            [2f32.powi(-10)]
        );
    }

    #[test]
    fn explicit_bf16_profile_keeps_signed_zero_and_rejects_unbound_or_non_bf16_inputs() {
        for width in [1, 16, 64, 65, 128] {
            for zero in [0.0, -0.0] {
                let result = bf16_projection(
                    &vec![zero; width],
                    &vec![1.0; width],
                    ProjectionContract::TorchCpuBf16Avx2,
                )
                .unwrap()[0];
                assert_eq!(result.to_bits(), 0);
            }
        }
        let packed = 0x3f80u16.to_le_bytes();
        let mut region = MatVecRegion {
            source_identity: SourceIdentity::for_new_allocation().unwrap(),
            tensor_name: "synthetic.one.weight",
            kind: StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            columns: 1,
            rows: 1,
            packed_weights: &packed,
            activation: &[1.0],
        };
        let profile = ProjectionContract::TorchCpuBf16Avx2;
        assert_eq!(
            source_reference_projection_with_profile(region, profile).unwrap(),
            [1.0]
        );
        region.activation = &[1.1];
        assert!(source_reference_projection_with_profile(region, profile).is_err());
        region.activation = &[f32::NAN];
        assert!(source_reference_projection_with_profile(region, profile).is_err());
        region.activation = &[1.0];
        region.source_identity = SourceIdentity::unbound();
        assert!(source_reference_projection_with_profile(region, profile).is_err());
        region.source_identity = SourceIdentity::for_new_allocation().unwrap();
        region.kind = StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F16);
        assert!(source_reference_projection_with_profile(region, profile).is_err());
        region.kind = StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16);
        region.packed_weights = &packed[..1];
        assert!(source_reference_projection_with_profile(region, profile).is_err());
    }

    #[test]
    fn standalone_source_reference_projection_is_bounded_and_exactly_typed() {
        let mut packed = vec![0u8; 8 * 18];
        for chunk in packed.chunks_exact_mut(18) {
            chunk[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        let x = [1.0f32; 32];
        let mut region = MatVecRegion {
            source_identity: SourceIdentity::unbound(),
            tensor_name: "synthetic.quant.weight",
            kind: StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4_0),
            columns: 32,
            rows: 8,
            packed_weights: &packed,
            activation: &x,
        };
        let result = source_reference_projection(region).unwrap();
        assert_eq!(result.len(), 8);
        assert!(result.iter().all(|v| *v == result[0] && v.is_finite()));
        region.rows = usize::MAX;
        assert!(source_reference_projection(region).is_err());
        region.rows = 8;
        region.columns = 33;
        assert!(source_reference_projection(region).is_err());
        region.columns = 32;
        region.packed_weights = &packed[..18];
        assert!(source_reference_projection(region).is_err());
    }

    #[test]
    fn equal_byte_counts_do_not_identify_the_low_bit_weight_format() {
        use zerogravity_core::encoding::QuantScheme;
        let mut packed = [0; 18];
        packed[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let input = [127.; 128];
        let mut region = MatVecRegion {
            source_identity: SourceIdentity::unbound(),
            tensor_name: "synthetic.quant.weight",
            kind: StoredTensorEncoding::Quantized(QuantScheme::Q1_0),
            columns: 128,
            rows: 1,
            packed_weights: &packed,
            activation: &input,
        };
        assert_eq!(source_reference_projection(region).unwrap(), [-128. * 127.]);
        for (scheme, width, level) in [
            (QuantScheme::Q2_0, 64, -1.),
            (QuantScheme::Iq4Nl, 32, -127.),
        ] {
            region.kind = StoredTensorEncoding::Quantized(scheme);
            assert!(source_reference_projection(region).is_err());
            region.columns = width;
            region.activation = &input[..width];
            assert_eq!(
                source_reference_projection(region).unwrap(),
                [width as f32 * level * 127.]
            );
        }
    }

    #[test]
    fn q4_k_source_projection_uses_quantized_activations() {
        let kind = StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4K);
        let mut packed = [0u8; 144];
        packed[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1
        packed[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // dmin = 1/2
        packed[4..8].fill(2);
        packed[8..12].fill(3);
        packed[12..16].fill(0x32); // all eight groups: scale = 2, min = 3
        packed[16..].fill(0x51); // alternating 32-value groups: q = 1, q = 5
        let decoded = dequantize(kind, &packed, 256).unwrap();
        assert_eq!(decoded.len(), 256);
        for (group, values) in decoded.chunks_exact(32).enumerate() {
            let expected: f32 = if group % 2 == 0 { 0.5 } else { 8.5 };
            assert!(values.iter().all(|v| v.to_bits() == expected.to_bits()));
        }
        // d = -1; 0.25 vanishes in Q8_K but contributes to the diagnostic.
        let mut input = [0.25; 256];
        input[0] = 127.0;
        input[32] = -2.0;
        let region = MatVecRegion {
            source_identity: SourceIdentity::for_new_allocation().unwrap(),
            tensor_name: "synthetic.q4_k.weight",
            kind,
            columns: 256,
            rows: 1,
            packed_weights: &packed,
            activation: &input,
        };
        assert_eq!(source_reference_projection(region).unwrap(), [46.5]);
        assert_eq!(dot_row(kind, &packed, &input), 332.25);
    }

    #[test]
    fn q4_block_matrix_row_dot_matches_reference() {
        for kind in [
            StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4_0),
            StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4_1),
            StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q8_0),
            StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4K),
            StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q5K),
            StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q6K),
        ] {
            let (block, bytes) = kind.block();
            let mut v = vec![0u8; bytes as usize];
            // finite scale values for q4_0/q8_0/q4_1; q4k and q6k zero is valid
            if matches!(
                kind,
                StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4_0)
                    | StoredTensorEncoding::Quantized(
                        zerogravity_core::encoding::QuantScheme::Q4_1
                    )
                    | StoredTensorEncoding::Quantized(
                        zerogravity_core::encoding::QuantScheme::Q8_0
                    )
            ) {
                v[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            }
            let input = (0..block as usize)
                .map(|i| (i % 17) as f32 - 8.)
                .collect::<Vec<_>>();
            let decoded = dequantize(kind, &v, block as usize).unwrap();
            let oracle = decoded
                .iter()
                .zip(&input)
                .map(|(&a, &b)| a * b)
                .sum::<f32>();
            let actual = dot_row(kind, &v, &input);
            assert!(
                (actual - oracle).abs() < 0.05,
                "{kind:?} {actual} vs {oracle}"
            );
        }
    }
}
