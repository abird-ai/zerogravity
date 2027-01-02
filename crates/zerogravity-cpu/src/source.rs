//! CPU access and operations over an immutable source owner.

mod batch;
pub(crate) use batch::{MAX_ROWS as STRIPE_ROWS, project_stripes};
pub use batch::{SourceBatch, matmul_with_source, projection_batch_rows};
pub use quantization::projection_reader_rows;
pub mod fp8;
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
mod gguf;
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub mod greedy;
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub use gguf::{
    GgufInput, project_gguf, project_gguf_batch, project_gguf_matrix, project_gguf_window,
};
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
use crate::ops::GgmlBatch;
use crate::{Error, Result};
use quantization::QuantizedActivation;
use rayon::prelude::*;
use std::path::Path;
use zerogravity_artifacts::SourceWeights;
use zerogravity_core::encoding::{QuantScheme, StoredTensorEncoding};
use zerogravity_core::numerics::{
    ActivationEncoding, ActivationPrecision, ProjectionContract, all_finite_f32,
};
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
        self.matvec_for(name, input, provider, GgmlBatch::Reference)
    }

    fn matvec_for(
        &self,
        name: &str,
        input: &[f32],
        provider: Option<&dyn MatVecKernel>,
        batch: GgmlBatch,
    ) -> Result<Vec<f32>> {
        let scale = self.gguf_projection_scale(name);
        if scale.is_some() && provider.is_some() {
            return Err(Error::Unsupported(
                "matvec provider cannot bind GGUF scales".into(),
            ));
        }
        let request = self.projection(name, input, scale.is_some())?;
        // Optional providers implement the fixed source dot, not the
        // no-repack Q4_0, half-precision or fused F32 tail reductions.
        use zerogravity_core::encoding::ScalarDType::{Bf16, F16, F32};
        let compatible = batch == GgmlBatch::Reference
            || match request.kind {
                StoredTensorEncoding::Quantized(QuantScheme::Q4_0) => {
                    !request.rows.is_multiple_of(8)
                }
                StoredTensorEncoding::Scalar(F16 | Bf16) => false,
                StoredTensorEncoding::Scalar(F32) => input.len().is_multiple_of(4),
                _ => true,
            };
        if let Some(provider) = provider.filter(|_| compatible) {
            // The CPU fallback validates finiteness during activation preparation.
            if !input.iter().all(|v| v.is_finite()) {
                return Err(Error::Malformed("nonfinite GEMV input".into()));
            }
            match provider.try_execute(request)? {
                RegionExecution::Unsupported => {}
                RegionExecution::Completed(values) => {
                    validate_completed(request, &values)?;
                    return Ok(values);
                }
            }
        }
        project_rows(request, ProjectionContract::Source, batch, scale)
    }

    fn projection<'a>(
        &'a self,
        name: &'a str,
        input: &'a [f32],
        scaled: bool,
    ) -> Result<MatVecRegion<'a>> {
        let t = self.tensor(name)?;
        if t.kind == StoredTensorEncoding::I64 || (t.kind.requires_ggml_scale() && !scaled) {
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
        Ok(MatVecRegion {
            source_identity: self.source_identity(),
            tensor_name: name,
            kind: t.kind,
            columns: input.len(),
            rows,
            packed_weights: source,
            activation: input,
        })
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

impl GgmlBatch {
    /// A single output row of activations, including a cropped readout.
    pub fn matvec_with_source(
        self,
        source: &SourceWeights,
        name: &str,
        input: &[f32],
        provider: Option<&dyn MatVecKernel>,
    ) -> Result<Vec<f32>> {
        SourceCpu::new(source).matvec_for(name, input, provider, self.single())
    }

    /// Execute a recorded GGML weight/scale pair without a provider fallback.
    pub fn matvec_gguf_scaled(
        self,
        source: &SourceWeights,
        projection: &zerogravity_core::accelerator::program::GgufScaledProjection,
        input: &[f32],
    ) -> Result<Vec<f32>> {
        let (region, scale) = scaled_projection_region(source, projection, input)?;
        project_rows(
            region,
            ProjectionContract::Source,
            self.single(),
            Some(scale),
        )
    }

    /// Standalone GEMV, including a rank-one weight with one output.
    pub fn project_vector(self, region: MatVecRegion<'_>) -> Result<Vec<f32>> {
        project_rows(region, ProjectionContract::Source, self.single(), None)
    }
}

fn scaled_projection_region<'a>(
    source: &'a SourceWeights,
    projection: &'a zerogravity_core::accelerator::program::GgufScaledProjection,
    input: &'a [f32],
) -> Result<(MatVecRegion<'a>, &'a [[u8; 4]])> {
    let pair = projection.bind_source(source)?;
    let weight = projection.weight();
    if weight.columns != input.len() || weight.rows as u64 > MAX_MATRIX_ROWS {
        return Err(Error::Malformed("scaled GGUF projection geometry".into()));
    }
    Ok((
        MatVecRegion {
            source_identity: weight.source,
            tensor_name: &weight.name,
            kind: weight.kind,
            columns: weight.columns,
            rows: weight.rows,
            packed_weights: pair.weight.packed_bytes,
            activation: input,
        },
        pair.scale,
    ))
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
    project_rows(region, profile, GgmlBatch::Reference, None)
}

// Scales come only from the same immutable GGUF as the rows.
fn activation_encoding(
    kind: StoredTensorEncoding,
    profile: ProjectionContract,
    scaled: bool,
) -> Result<ActivationEncoding> {
    match (scaled, kind) {
        (true, StoredTensorEncoding::Quantized(QuantScheme::NvFp4)) => {
            Ok(ActivationEncoding::GgmlQ8_0)
        }
        (true, StoredTensorEncoding::F8E4M3) => {
            Ok(ActivationEncoding::Scalar(ActivationPrecision::F32))
        }
        _ => profile.activation(kind),
    }
}

fn checked_row_bytes(region: MatVecRegion<'_>) -> Result<usize> {
    let layout = PreparedTensorLayout::packed_rows(region.kind, region.columns, region.rows)?;
    if layout.byte_len()? != region.packed_weights.len() {
        return Err(Error::Malformed(
            "source reference projection weight size mismatch".into(),
        ));
    }
    Ok(layout.row_bytes())
}

fn project_rows(
    region: MatVecRegion<'_>,
    profile: ProjectionContract,
    batch: GgmlBatch,
    scale: Option<&[[u8; 4]]>,
) -> Result<Vec<f32>> {
    let row_bytes = validate_projection(region, profile)?;
    let encoding = activation_encoding(region.kind, profile, scale.is_some())?;
    let activation = QuantizedActivation::prepare(encoding, region.activation)?;
    let mut output = vec![0.; region.rows];
    project_into(
        region,
        row_bytes,
        profile,
        (batch, region.rows),
        scale,
        &activation,
        &mut output,
    )?;
    Ok(output)
}

fn validate_projection(region: MatVecRegion<'_>, profile: ProjectionContract) -> Result<usize> {
    if region.rows == 0
        || region.rows as u64 > MAX_MATRIX_ROWS
        || region.columns == 0
        || region.activation.len() != region.columns
        || region.tensor_name.is_empty()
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
    checked_row_bytes(region)
}

const GEMV_GRAIN_BYTES: usize = 32 * 1024;

fn project_into(
    region: MatVecRegion<'_>,
    row_bytes: usize,
    profile: ProjectionContract,
    (batch, logical_rows): (GgmlBatch, usize),
    scale: Option<&[[u8; 4]]>,
    activation: &QuantizedActivation,
    output: &mut [f32],
) -> Result<()> {
    debug_assert_eq!(output.len(), region.rows);
    // Reference Q4_0 selects its reduction by matrix height, not window size.
    let dot = quantization::row_dot(
        region.kind,
        logical_rows,
        region.activation,
        activation,
        batch,
    );
    // Each sibling splits at most MAX_MATRIX_ROWS rows on the same pool.
    // A cache-sized packed matrix costs less than a pool round trip.
    let packed = !matches!(activation, QuantizedActivation::Direct);
    if packed && region.packed_weights.len() <= GEMV_GRAIN_BYTES {
        for (dst, row) in output
            .iter_mut()
            .zip(region.packed_weights.chunks_exact(row_bytes))
        {
            *dst = dot(row);
        }
    } else {
        crate::runtime::record_generic_rayon();
        #[cfg(target_arch = "x86_64")]
        if packed
            && scale.is_none()
            && let Some((rows, ahead)) = streaming_ranges(region, row_bytes)
        {
            return output
                .par_chunks_mut(rows)
                .zip(region.packed_weights.par_chunks(rows * row_bytes))
                .try_for_each(|(dst, weights)| {
                    stream_packed_rows(dst, weights, row_bytes, ahead, &dot);
                    // Validate the range while it is still local to this worker.
                    finish_projection(region.tensor_name, None, dst)
                });
        }
        output
            .par_iter_mut()
            .zip(region.packed_weights.par_chunks_exact(row_bytes))
            .with_min_len(if packed {
                (GEMV_GRAIN_BYTES / row_bytes).max(1)
            } else {
                1
            })
            .for_each(|(dst, row)| {
                *dst = if profile == ProjectionContract::TorchCpuBf16Avx2 {
                    dot_bf16_cpu_avx2(row, region.activation)
                } else {
                    dot(row)
                };
            });
    }
    finish_projection(region.tensor_name, scale, output)
}

#[cfg(target_arch = "x86_64")]
fn streaming_ranges(region: MatVecRegion<'_>, row_bytes: usize) -> Option<(usize, usize)> {
    let bytes = region.packed_weights.len();
    if bytes >= 16 * 1024 * 1024 && row_bytes <= 4 * 1024 {
        // Beyond a typical last-level cache, keep the lookahead within 8 KiB.
        return Some((GEMV_GRAIN_BYTES / row_bytes, 2));
    }
    // Keep at least two K ranges. Hint up to 4 KiB ahead on narrow rows
    // and 3 KiB ahead on wider rows.
    const RANGE: usize = 128 * 1024;
    if bytes >= 2 * RANGE
        && (512..=1536).contains(&row_bytes)
        && matches!(
            region.kind,
            StoredTensorEncoding::Quantized(QuantScheme::Q4K | QuantScheme::Q5K | QuantScheme::Q6K)
        )
    {
        let ahead = if row_bytes <= 1024 { 4 } else { 2 };
        // Let a narrow projection use the whole pool without splitting tiny ranges.
        let balanced = region.rows.div_ceil(crate::runtime::current_workers());
        let rows = balanced.clamp(GEMV_GRAIN_BYTES / row_bytes, RANGE / row_bytes);
        return Some((rows, ahead));
    }
    None
}

#[cfg(target_arch = "x86_64")]
fn stream_packed_rows(
    output: &mut [f32],
    weights: &[u8],
    row_bytes: usize,
    ahead: usize,
    dot: &impl Fn(&[u8]) -> f32,
) {
    use std::arch::x86_64::{_MM_HINT_T1, _mm_prefetch};

    let rows = weights.chunks_exact(row_bytes);
    let mut lookahead = rows.clone().skip(ahead);
    for (value, row) in output.iter_mut().zip(rows) {
        if let Some(next) = lookahead.next() {
            for line in next.chunks(64) {
                // SAFETY: SSE is baseline on x86-64. Each hint points
                // inside a live, immutable weight row in this range.
                unsafe { _mm_prefetch(line.as_ptr().cast(), _MM_HINT_T1) };
            }
        }
        *value = dot(row);
    }
}

fn finish_projection(name: &str, scale: Option<&[[u8; 4]]>, output: &mut [f32]) -> Result<()> {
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
    if !all_finite_f32(output) {
        return Err(Error::Malformed(format!(
            "nonfinite result from matrix '{name}'"
        )));
    }
    Ok(())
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
    fn q4_0_reference_windows_match_complete_matrix_height() -> Result<()> {
        // The block-order regression: 2^24, 1, -2^24. Block FMAs lose the
        // unit; the eight-lane dot cancels the extremes before adding it.
        let mut large = [0x88; 18];
        large[..3].copy_from_slice(&[0, 0x78, 0x80]); // d=32768, q[0]=-8
        let mut unit = [0x88; 18];
        unit[..2].copy_from_slice(&[0, 0x3c]);
        unit[6] = 0x89; // d=1, q[4]=1
        let mut input = [127.; 96];
        input[0] = -64.;
        input[36] = 1.;
        input[64] = 64.;
        let kind = StoredTensorEncoding::Quantized(QuantScheme::Q4_0);
        let profile = ProjectionContract::Source;
        let encoding = profile.activation(kind)?;
        let activation = QuantizedActivation::prepare(encoding, &input)?;
        // Exercise both full and off-stripe reader ceilings plus a scalar tail.
        let zero = [0.; 96];
        let inputs: [_; STRIPE_ROWS + 7] =
            std::array::from_fn(|i| if i % 3 == 0 { &zero[..] } else { &input[..] });
        let mut tile = batch::BatchInputs::new(&inputs);
        assert!(matches!(
            tile.prepare::<false>(encoding, input.len(), 8, 0, None),
            Err(Error::Limit(_))
        ));
        for (reduction, rows, span, limit, value) in [
            (GgmlBatch::Reference, 8, 3, STRIPE_ROWS, 0.),
            (GgmlBatch::Reference, 9, 8, STRIPE_ROWS - 2, 1.),
            (GgmlBatch::Vector, 8, 3, STRIPE_ROWS - 2, 1.),
        ] {
            let weights = [large, unit, large].as_flattened().repeat(rows);
            let matrix = MatVecRegion {
                source_identity: SourceIdentity::unbound(),
                tensor_name: "synthetic.q4_0.weight",
                kind,
                columns: input.len(),
                rows,
                packed_weights: &weights,
                activation: &input,
            };
            let full = reduction.project_vector(matrix)?;
            assert_eq!(full, vec![value; rows]);
            tile.prepare::<true>(encoding, input.len(), rows, 0, None)?;
            let batch = tile.prepare::<true>(encoding, input.len(), rows, 2, None)?;
            let mut one = vec![f32::NAN; rows];
            let mut many = vec![f32::NAN; rows * batch.inputs.len()];
            let bytes = checked_row_bytes(matrix)?;
            for start in (0..rows).step_by(span) {
                let end = (start + span).min(rows);
                let window = MatVecRegion {
                    rows: end - start,
                    packed_weights: &weights[start * bytes..end * bytes],
                    ..matrix
                };
                project_into(
                    window,
                    checked_row_bytes(window)?,
                    profile,
                    (reduction, rows),
                    None,
                    &activation,
                    &mut one[start..end],
                )?;
                batch.project_window::<true>(
                    window,
                    None,
                    &mut many[start..],
                    reduction,
                    batch::StripeBudget::Prompt(limit),
                    &false.into(),
                )?;
            }
            assert_eq!(one, full);
            for (actual, x) in many.chunks_exact(rows).zip(&inputs[2..]) {
                assert_eq!(
                    actual,
                    reduction.project_vector(MatVecRegion {
                        activation: x,
                        ..matrix
                    })?
                );
            }
        }
        Ok(())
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
    fn streamed_projection_rejects_nonfinite_last_row() {
        for (bytes, blocks) in [(16 * 1024 * 1024, 1), (256 * 1024, 4), (256 * 1024, 6)] {
            let row_bytes = blocks * 210;
            let rows = bytes / row_bytes + 1;
            let mut weights = vec![0; rows * row_bytes];
            // Q6_K stores the half scale at the end of each block.
            weights[rows * row_bytes - 2..].copy_from_slice(&0x7e00u16.to_le_bytes());
            let columns = blocks * 256;
            let region = MatVecRegion {
                source_identity: SourceIdentity::unbound(),
                tensor_name: "projection.weight",
                kind: StoredTensorEncoding::Quantized(QuantScheme::Q6K),
                columns,
                rows,
                packed_weights: &weights,
                activation: &[1.; 1536][..columns],
            };
            assert!(
                matches!(source_reference_projection(region), Err(Error::Malformed(reason)) if reason.contains("nonfinite result"))
            );
        }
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
