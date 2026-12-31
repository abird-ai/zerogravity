//! P07-D: source-weight decode-once host descriptor.
//! Original GGUF source weights are parsed into immutable scales/zero points
//! once per SourceIdentity cache miss. Later token preparation touches only
//! live activation plus retained small metadata, never walks/copied weights.
//! Numeric order is source-compatible with P07-A/B.
use crate::quantization::ProjectionFormat;
use std::sync::Arc;
use zerogravity_artifacts::codecs::{f16_to_f32, f32_to_f16_rne};
use zerogravity_core::Error;
use zerogravity_core::Result;
use zerogravity_core::accelerator::MatVecRegion;
use zerogravity_core::encoding::{QuantScheme, ScalarDType, StoredTensorEncoding};
use zerogravity_core::placement::PreparedTensorLayout;

pub struct StaticSource {
    pub kind: StoredTensorEncoding,
    pub rows: usize,
    pub cols: usize,
    pub blocks: usize,
    pub gpu_bytes: usize,
    pub gpu_elements: usize,
    weight_scales: Arc<[f32]>,
    biases: Arc<[f32]>,
}
/// One host-coded input and its matrix-local composites, not a route grant.
#[derive(Default)]
pub(crate) struct WordInputs {
    pub scales: Vec<f32>,
    pub offsets: Vec<f32>,
    pub codes: Vec<i32>,
}

pub enum DynamicStep {
    Q4(crate::quantization::q4_0::PreparedQ4Q8),
    Mixed(crate::quantization::projection::Prepared),
}

pub struct DeviceStep {
    pub kind: StoredTensorEncoding,
    pub layout: crate::quantization::activation::ActivationLayout,
    pub input: Vec<f32>,
    pub scales: Arc<[f32]>,
    pub biases: Arc<[f32]>,
}

/// Projection storage before any source bytes are staged. Only Q4_0 strips
/// the in-block scale; F32 is addressed in words rather than bytes.
pub(crate) struct StaticLayout {
    source_bytes: usize,
    pub gpu_bytes: usize,
    pub gpu_elements: usize,
}

impl StaticLayout {
    pub(crate) fn new(kind: StoredTensorEncoding, columns: usize, rows: usize) -> Result<Self> {
        if rows == 0 || columns == 0 {
            return Err(Error::Malformed("source tensor dimensions zero".into()));
        }
        let q4 = kind == StoredTensorEncoding::Quantized(QuantScheme::Q4_0);
        let is_f32 = kind == StoredTensorEncoding::Scalar(ScalarDType::F32);
        if !is_f32 {
            ProjectionFormat::new(kind)?;
        }
        if q4 && !rows.is_multiple_of(8) {
            return Err(Error::Unsupported(
                "Q4_0 source requires 8-row alignment".into(),
            ));
        }
        if !columns.is_multiple_of((kind.block().0 as usize).max(32)) {
            return Err(Error::Unsupported(
                "GPU source vector alignment invalid".into(),
            ));
        }
        let source_bytes = PreparedTensorLayout::packed_rows(kind, columns, rows)?.byte_len()?;
        let gpu_bytes = if q4 {
            rows.checked_mul(columns / 2)
                .ok_or_else(|| Error::Limit("Q4_0 GPU buffer size overflow".into()))?
        } else {
            source_bytes
        };
        Ok(Self {
            source_bytes,
            gpu_bytes,
            gpu_elements: if is_f32 { gpu_bytes / 4 } else { gpu_bytes },
        })
    }

    #[cfg(all(feature = "hip-source", target_os = "linux"))]
    /// Size the entire destination before using it to charge conversion workspace.
    pub(crate) fn page_bytes(
        kind: StoredTensorEncoding,
        columns: usize,
        rows: usize,
        scales: bool,
    ) -> Result<[Option<usize>; 3]> {
        use StoredTensorEncoding::{Quantized, Scalar};
        // Sealed matrices exclude companion scales, even for raw gather rows.
        if kind.requires_ggml_scale() || !matches!(kind, Scalar(_) | Quantized(_)) {
            return Err(Error::Unsupported("matrix upload encoding".into()));
        }
        if !scales {
            let packed = PreparedTensorLayout::packed_rows(kind, columns, rows)?.byte_len()?;
            return Ok([Some(packed), None, None]);
        }
        let format = ProjectionFormat::new(kind)?;
        let packed = StaticLayout::new(kind, columns, rows)?.gpu_bytes;
        // One F32 per weight block, independent of individual dot launch limits.
        let factors = (columns / kind.block().0 as usize)
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| Error::Limit("matrix upload factor bytes".into()))?;
        Ok([
            Some(packed),
            Some(factors),
            format.with_bias.then_some(factors),
        ])
    }

    fn for_region(region: MatVecRegion<'_>) -> Result<Self> {
        let layout = Self::new(region.kind, region.columns, region.rows)?;
        if layout.source_bytes != region.packed_weights.len() {
            return Err(Error::Malformed("GPU source weight length mismatch".into()));
        }
        Ok(layout)
    }
}

impl StaticSource {
    pub fn gpu_bytes_for(region: MatVecRegion<'_>) -> Result<usize> {
        Ok(StaticLayout::for_region(region)?.gpu_bytes)
    }

    pub fn from_region(region: MatVecRegion<'_>) -> Result<(Self, Vec<u8>)> {
        let StaticLayout {
            gpu_bytes,
            gpu_elements,
            ..
        } = StaticLayout::for_region(region)?;
        let block_width = (region.kind.block().0 as usize).max(32);
        let blocks = region.columns / block_width;
        let count = blocks
            .checked_mul(region.rows)
            .ok_or_else(|| Error::Limit("GPU source block count overflow".into()))?;
        let mut scales = Vec::new();
        let mut biases = Vec::new();
        let mut gpu = Vec::with_capacity(gpu_bytes);
        let is_f32 = region.kind == StoredTensorEncoding::Scalar(ScalarDType::F32);
        if is_f32 {
            for chunk in region.packed_weights.chunks_exact(4) {
                if !f32::from_le_bytes(chunk.try_into().expect("validated F32 chunk")).is_finite() {
                    return Err(Error::Malformed("GPU source F32 weight nonfinite".into()));
                }
            }
            gpu.extend_from_slice(region.packed_weights);
        } else {
            let factors = ProjectionFormat::new(region.kind)?;
            scales.reserve_exact(count);
            if factors.with_bias {
                biases.reserve_exact(count);
            }
            let physical = region.kind.block().1 as usize;
            for chunk in region.packed_weights.chunks_exact(physical) {
                let (scale, bias) = factors.decode(chunk);
                if !scale.is_finite() {
                    return Err(Error::Malformed("GPU source scale nonfinite".into()));
                }
                scales.push(scale);
                if let Some(bias) = bias {
                    if !bias.is_finite() {
                        return Err(Error::Malformed("GPU source bias nonfinite".into()));
                    }
                    biases.push(bias);
                }
                if region.kind == StoredTensorEncoding::Quantized(QuantScheme::Q4_0) {
                    gpu.extend_from_slice(&chunk[2..18]);
                } else {
                    gpu.extend_from_slice(chunk);
                }
            }
        }
        let expected_scales = if is_f32 { 0 } else { count };
        if gpu.len() != gpu_bytes || scales.len() != expected_scales {
            return Err(Error::State("static GPU source incomplete".into()));
        }
        Ok((
            Self {
                kind: region.kind,
                rows: region.rows,
                cols: region.columns,
                blocks,
                gpu_bytes,
                gpu_elements,
                weight_scales: scales.into(),
                biases: biases.into(),
            },
            gpu,
        ))
    }

    /// Immutable miss-only metadata for device-side activation preparation.
    pub(crate) fn weight_scales(&self) -> &[f32] {
        &self.weight_scales
    }
    pub(crate) fn biases(&self) -> &[f32] {
        &self.biases
    }

    pub fn dynamic_device(&self, activation: &[f32]) -> Result<DeviceStep> {
        let layout = crate::quantization::activation::ActivationLayout::new(
            self.kind, self.cols, self.rows,
        )?;
        crate::device_activation::DeviceActivation::validate_inputs(
            &layout,
            activation,
            &self.weight_scales,
            &self.biases,
        )?;
        Ok(DeviceStep {
            kind: self.kind,
            layout,
            input: activation.to_vec(),
            scales: self.weight_scales.clone(),
            biases: self.biases.clone(),
        })
    }

    pub fn dynamic(&self, activation: &[f32]) -> Result<DynamicStep> {
        if matches!(self.kind, StoredTensorEncoding::Quantized(_))
            && ProjectionFormat::new(self.kind)?.dot.resident_only()
        {
            return Err(Error::Unsupported(
                "packed projection requires resident device preparation".into(),
            ));
        }
        if self.kind == StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32) {
            self.validate_activation(activation)?;
            return Ok(DynamicStep::Mixed(
                crate::quantization::projection::Prepared {
                    kind: self.kind,
                    rows: self.rows,
                    cols: self.cols,
                    blocks: self.blocks,
                    #[cfg(any(test, feature = "qualification"))]
                    source: Vec::new(),
                    scales: Vec::new(),
                    offsets: Vec::new(),
                    activation: Vec::new(),
                    #[cfg(any(test, feature = "qualification"))]
                    weights_f32: Vec::new(),
                    input_f32: activation.to_vec(),
                },
            ));
        }
        let WordInputs {
            scales,
            offsets,
            codes: q8,
        } = self.word_inputs(activation)?;
        if self.kind
            == StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4_0)
        {
            Ok(DynamicStep::Q4(crate::quantization::q4_0::PreparedQ4Q8 {
                rows: self.rows,
                blocks_per_row: self.blocks,
                #[cfg(any(test, feature = "qualification"))]
                weights: Vec::new(),
                scales,
                activations: q8,
            }))
        } else {
            Ok(DynamicStep::Mixed(
                crate::quantization::projection::Prepared {
                    kind: self.kind,
                    rows: self.rows,
                    cols: self.cols,
                    blocks: self.blocks,
                    #[cfg(any(test, feature = "qualification"))]
                    source: Vec::new(),
                    scales,
                    offsets,
                    activation: q8,
                    #[cfg(any(test, feature = "qualification"))]
                    weights_f32: Vec::new(),
                    input_f32: Vec::new(),
                },
            ))
        }
    }

    fn validate_activation(&self, activation: &[f32]) -> Result<()> {
        if activation.len() != self.cols || !activation.iter().all(|v| v.is_finite()) {
            return Err(Error::Malformed(
                "GPU live activation geometry/finite mismatch".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn word_inputs(&self, activation: &[f32]) -> Result<WordInputs> {
        use zerogravity_core::numerics::{ActivationEncoding, ProjectionContract};
        self.validate_activation(activation)?;
        let row = ProjectionContract::Source.activation_row(self.kind, self.cols)?;
        let path = ProjectionFormat::new(self.kind)?.dot;
        if row.blocks() != self.blocks || !path.has_word_rows() {
            return Err(Error::Unsupported("GPU host word projection".into()));
        }
        let mut input_scales = Vec::with_capacity(self.blocks);
        let with_bias = !self.biases.is_empty();
        let mut corrections = Vec::with_capacity(if with_bias { self.blocks } else { 0 });
        let mut q8 = Vec::with_capacity(self.cols);
        for input in activation.chunks_exact(row.encoding().block_width()) {
            if row.encoding() == ActivationEncoding::GgmlQ8K {
                let mut largest = 0f32;
                let mut signed = 0f32;
                for &v in input {
                    if v.abs() > largest {
                        largest = v.abs();
                        signed = v;
                    }
                }
                let inv = if largest == 0.0 { 0.0 } else { -127.0 / signed };
                let d = if largest == 0.0 { 0.0 } else { 1.0 / inv };
                input_scales.push(d);
                if with_bias {
                    // Affine K uses integer group sums in the dot, never a Q8_1 sum.
                    corrections.push(-d);
                }
                for &v in input {
                    q8.push((v * inv).round_ties_even().clamp(-128.0, 127.0) as i32);
                }
            } else {
                let largest = input.iter().map(|v| v.abs()).fold(0f32, f32::max);
                let d = largest / 127.0;
                let inv = if largest == 0.0 { 0.0 } else { 127.0 / largest };
                let mut sum = 0i32;
                for &v in input {
                    let code = (v * inv).round_ties_even().clamp(-128.0, 127.0) as i32;
                    q8.push(code);
                    sum += code;
                }
                input_scales.push(f16_to_f32(f32_to_f16_rne(d)));
                if with_bias {
                    corrections.push(f16_to_f32(f32_to_f16_rne(sum as f32 * d)));
                }
            }
        }
        let scales = self
            .weight_scales
            .iter()
            .enumerate()
            .map(|(idx, &s)| s * input_scales[idx % self.blocks])
            .collect::<Vec<_>>();
        let offsets = self
            .biases
            .iter()
            .enumerate()
            .map(|(idx, &s)| s * corrections[idx % self.blocks])
            .collect::<Vec<_>>();
        if scales.iter().chain(offsets.iter()).any(|s| !s.is_finite()) {
            return Err(Error::Malformed(
                "GPU dynamic source scales nonfinite".into(),
            ));
        }
        Ok(WordInputs {
            scales,
            offsets,
            codes: q8,
        })
    }
}

#[cfg(all(test, feature = "qualification"))]
mod tests {
    use super::*;
    use cubecl::prelude::CubeElement;
    use zerogravity_core::accelerator::{MatVecKernel, RegionExecution};
    use zerogravity_cpu::source::CpuWeights;

    #[test]
    #[ignore = "requires exact pinned Qwen3.5 0.8B and 2B GGUFs"]
    fn all_five_real_tensor_codecs_have_exact_live_preparation() {
        struct Exact;
        impl MatVecKernel for Exact {
            fn try_execute(&self, r: MatVecRegion<'_>) -> Result<RegionExecution> {
                let (static_source, bytes) = StaticSource::from_region(r)?;
                let prepared = static_source.dynamic(r.activation)?;
                match prepared {
                    DynamicStep::Q4(new) => {
                        let old = crate::quantization::q4_0::prepare_source(r)?;
                        assert_eq!(bytes, old.weights);
                        assert!(new.weights.is_empty());
                        assert_eq!(new.scales, old.scales);
                        assert_eq!(new.activations, old.activations);
                    }
                    DynamicStep::Mixed(new) => {
                        let old = crate::quantization::projection::prepare(r)?;
                        let source = if r.kind
                            == StoredTensorEncoding::Scalar(
                                zerogravity_core::encoding::ScalarDType::F32,
                            ) {
                            f32::as_bytes(&old.weights_f32)
                        } else {
                            &old.source
                        };
                        assert_eq!(&bytes, source);
                        assert!(new.source.is_empty() && new.weights_f32.is_empty());
                        assert_eq!(new.scales, old.scales);
                        assert_eq!(new.offsets, old.offsets);
                        assert_eq!(new.activation, old.activation);
                        assert_eq!(new.input_f32, old.input_f32);
                    }
                }
                Ok(RegionExecution::Unsupported)
            }
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("target/models");
        for (model, names) in [
            ("qwen35-0.8b", vec!["blk.0.attn_gate.weight"]),
            (
                "qwen35-2b",
                vec![
                    "blk.0.attn_gate.weight",
                    "blk.0.ffn_down.weight",
                    "blk.0.ssm_out.weight",
                    "blk.11.attn_q.weight",
                    "blk.0.ssm_alpha.weight",
                ],
            ),
        ] {
            let weights = CpuWeights::open(&root.join(model).join("model.gguf")).unwrap();
            for name in names {
                let cols = weights.tensor(name).unwrap().shape[0] as usize;
                for seed in [0usize, 1, 2, 3] {
                    let input = (0..cols)
                        .map(|i| {
                            if seed == 0 {
                                0.0
                            } else {
                                ((i * 31 + seed * 7) % 1031) as f32 / 317.0 - 1.5
                            }
                        })
                        .collect::<Vec<_>>();
                    weights.matvec_with(name, &input, Some(&Exact)).unwrap();
                }
                println!("P07_D_STATIC_DECODE_ONCE_EXACT model={model} tensor={name}");
            }
        }
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    use zerogravity_core::accelerator::SourceIdentity;

    #[test]
    fn prepared_source_extent_matches_each_original_packing_without_a_device() {
        let source = SourceIdentity::for_new_allocation().unwrap();
        for (kind, columns, rows, block_bytes, scale_offset) in [
            (
                StoredTensorEncoding::Quantized(QuantScheme::Q5_0),
                32,
                2,
                22,
                0,
            ),
            (
                StoredTensorEncoding::Quantized(QuantScheme::Q5_1),
                32,
                2,
                24,
                0,
            ),
            (
                StoredTensorEncoding::Quantized(QuantScheme::Tq1_0),
                256,
                2,
                54,
                52,
            ),
            (
                StoredTensorEncoding::Quantized(QuantScheme::Tq2_0),
                256,
                2,
                66,
                64,
            ),
            (
                StoredTensorEncoding::Quantized(QuantScheme::Iq4Nl),
                32,
                2,
                18,
                0,
            ),
            (
                StoredTensorEncoding::Quantized(QuantScheme::Iq4Xs),
                256,
                2,
                136,
                0,
            ),
            (
                StoredTensorEncoding::Quantized(QuantScheme::Q1_0),
                128,
                2,
                18,
                0,
            ),
            (
                StoredTensorEncoding::Quantized(QuantScheme::Q2_0),
                64,
                2,
                18,
                0,
            ),
            (
                StoredTensorEncoding::Quantized(QuantScheme::Q4_0),
                32,
                8,
                18,
                0,
            ),
            (
                StoredTensorEncoding::Quantized(QuantScheme::Q4_1),
                32,
                2,
                20,
                0,
            ),
            (
                StoredTensorEncoding::Quantized(QuantScheme::Q8_0),
                32,
                2,
                34,
                0,
            ),
            (
                StoredTensorEncoding::Quantized(QuantScheme::Q2K),
                256,
                2,
                84,
                80,
            ),
            (
                StoredTensorEncoding::Quantized(QuantScheme::Q3K),
                256,
                2,
                110,
                108,
            ),
            (
                StoredTensorEncoding::Quantized(QuantScheme::Q4K),
                256,
                2,
                144,
                0,
            ),
            (
                StoredTensorEncoding::Quantized(QuantScheme::Q5K),
                256,
                2,
                176,
                0,
            ),
            (
                StoredTensorEncoding::Quantized(QuantScheme::Q6K),
                256,
                2,
                210,
                208,
            ),
        ] {
            let has_min = matches!(
                kind,
                StoredTensorEncoding::Quantized(
                    QuantScheme::Q5_1 | QuantScheme::Q2K | QuantScheme::Q4K | QuantScheme::Q5K
                )
            );
            let mut packed = vec![0u8; block_bytes * rows];
            for block in packed.chunks_exact_mut(block_bytes) {
                block[scale_offset..scale_offset + 2].copy_from_slice(&0x3800u16.to_le_bytes());
                if has_min {
                    block[scale_offset + 2..scale_offset + 4]
                        .copy_from_slice(&0x3400u16.to_le_bytes());
                }
            }
            let input = vec![0.0; columns];
            let region = MatVecRegion {
                source_identity: source,
                tensor_name: "layout.weight",
                kind,
                columns,
                rows,
                packed_weights: &packed,
                activation: &input,
            };
            let (descriptor, bytes) = StaticSource::from_region(region).unwrap();
            assert_eq!(descriptor.rows, rows);
            assert_eq!(descriptor.cols, columns);
            assert_eq!(&*descriptor.weight_scales, vec![0.5; rows].as_slice());
            if kind == StoredTensorEncoding::Quantized(QuantScheme::Q4_0) {
                assert_eq!(bytes, vec![0u8; 16 * rows]);
                assert!(matches!(
                    StaticLayout::new(kind, columns, rows - 1),
                    Err(Error::Unsupported(_))
                ));
            } else {
                assert_eq!(bytes, packed);
            }
            assert_eq!(descriptor.gpu_bytes, bytes.len());
            if crate::quantization::ProjectionFormat::new(kind)
                .unwrap()
                .dot
                .resident_only()
            {
                assert_eq!(
                    descriptor.biases(),
                    if has_min { &[0.25, 0.25][..] } else { &[] }
                );
                assert!(descriptor.dynamic(&input).is_err());
                let step = descriptor.dynamic_device(&input).unwrap();
                assert_eq!(step.layout.weight_count, rows);
                assert_eq!(
                    step.layout.blocks,
                    if columns == 256 { 1 } else { columns / 32 }
                );
                assert_eq!(step.layout.signed_scale, columns == 256);
                assert_eq!(
                    step.layout.row_status_count(),
                    match kind {
                        StoredTensorEncoding::Quantized(
                            QuantScheme::Q1_0 | QuantScheme::Q2_0 | QuantScheme::Iq4Nl,
                        ) => 0,
                        _ => rows,
                    }
                );
                assert_eq!(step.layout.with_bias, has_min);
                let mut invalid = packed.clone();
                let last = block_bytes + scale_offset + if has_min { 2 } else { 0 };
                invalid[last..last + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
                assert!(matches!(
                    StaticSource::from_region(MatVecRegion {
                        packed_weights: &invalid,
                        ..region
                    }),
                    Err(Error::Malformed(_))
                ));
            }
            assert!(matches!(
                StaticSource::from_region(MatVecRegion {
                    packed_weights: &packed[..packed.len() - 1],
                    ..region
                }),
                Err(Error::Malformed(_))
            ));
        }
        let packed = 1.0f32.to_le_bytes().repeat(64);
        let input = vec![0.0; 32];
        let region = MatVecRegion {
            source_identity: source,
            tensor_name: "scalar.weight",
            kind: StoredTensorEncoding::Scalar(ScalarDType::F32),
            columns: 32,
            rows: 2,
            packed_weights: &packed,
            activation: &input,
        };
        let (descriptor, bytes) = StaticSource::from_region(region).unwrap();
        assert_eq!(bytes, packed);
        assert_eq!(descriptor.gpu_elements, 64);
        assert!(descriptor.weight_scales.is_empty());
    }
    #[test]
    fn external_scale_planes_refuse_before_upload() {
        for kind in [
            StoredTensorEncoding::Quantized(QuantScheme::NvFp4),
            StoredTensorEncoding::F8E4M3,
        ] {
            let packed = vec![0; kind.byte_len(64).unwrap() as usize];
            let region = MatVecRegion {
                source_identity: SourceIdentity::for_new_allocation().unwrap(),
                tensor_name: "scaled.weight",
                kind,
                columns: 64,
                rows: 1,
                packed_weights: &packed,
                activation: &[0.; 64],
            };
            assert!(matches!(
                StaticSource::gpu_bytes_for(region),
                Err(Error::Unsupported(_))
            ));
        }
    }

    #[test]
    fn split_iq1_and_e8m0_scales_keep_original_bytes_and_refuse_nonfinite() {
        for scheme in [QuantScheme::Iq1M, QuantScheme::MxFp4] {
            let kind = StoredTensorEncoding::Quantized(scheme);
            let (columns, stride) = kind.block();
            let mut packed = vec![0u8; stride as usize];
            let (expected, invalid) = if scheme == QuantScheme::Iq1M {
                for (at, byte) in [(49, 0x10), (51, 0x20), (53, 0xc0), (55, 0x30)] {
                    packed[at] = byte;
                }
                (f16_to_f32(0x3c21), (55, 0x70))
            } else {
                (f32::from_bits(0x0020_0000), (0, 255))
            };
            let input = vec![0.0; columns as usize];
            let source_identity = SourceIdentity::for_new_allocation().unwrap();
            let prepare = |packed_weights: &[u8]| {
                StaticSource::from_region(MatVecRegion {
                    source_identity,
                    tensor_name: "packed.weight",
                    kind,
                    columns: input.len(),
                    rows: 1,
                    packed_weights,
                    activation: &input,
                })
            };
            let (source, bytes) = prepare(&packed).unwrap();
            assert_eq!(bytes, packed);
            assert_eq!(source.weight_scales(), &[expected]);
            assert!(matches!(source.dynamic(&input), Err(Error::Unsupported(_))));
            packed[invalid.0] = invalid.1;
            assert!(matches!(prepare(&packed), Err(Error::Malformed(_))));
        }
    }
}
