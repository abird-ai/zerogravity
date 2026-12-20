//! Bounded, token-major CPU projections over original GGUF bytes.
use super::{
    ActivationEncoding, Error, MatVecRegion, ProjectionContract, QuantizedActivation, Result,
    SourceCpu, SourceWeights, StoredTensorEncoding, activation_encoding, checked_row_bytes,
    finish_projection, quantization, scaled_projection_region,
};
use crate::ops::GgmlBatch;
use rayon::prelude::*;

const MAX_ROWS: usize = 32;

/// Up to 2 MiB per live F32 plane. Wider matrices can still use GEMV.
pub fn projection_batch_rows(max_width: usize) -> usize {
    (512 * 1024usize)
        .checked_div(max_width)
        .unwrap_or(0)
        .min(MAX_ROWS)
}

/// Project a bounded set of independent rows through one immutable matrix.
/// Returns consecutive output vectors, in input order. No provider fallback.
pub fn matmul_with_source(
    source: &SourceWeights,
    name: &str,
    inputs: &[&[f32]],
) -> Result<Vec<f32>> {
    GgmlBatch::Reference.matmul_with_source(source, name, inputs)
}

impl GgmlBatch {
    /// GGML tiled matmul is selected per dense operation or per expert.
    pub fn uses_block_dot(self, kind: StoredTensorEncoding) -> bool {
        use super::{QuantScheme::*, StoredTensorEncoding::Quantized};
        self == Self::Tiled
            && matches!(
                kind,
                Quantized(
                    Q2K | Q3K
                        | Q4K
                        | Q5K
                        | Q6K
                        | Iq4Xs
                        | Iq2Xxs
                        | Iq2Xs
                        | Iq2S
                        | Iq3Xxs
                        | Iq3S
                        | Iq1S
                        | Iq1M
                )
            )
    }

    /// Haswell tinyBLAS accepts dense float matrices in multiples of
    /// four outputs. MUL_MAT_ID never dispatches to tinyBLAS.
    pub fn uses_matrix_dot(self, kind: StoredTensorEncoding, outputs: usize) -> bool {
        use zerogravity_core::encoding::ScalarDType::{Bf16, F16, F32};
        !self.is_vector()
            && outputs.is_multiple_of(4)
            && matches!(kind, StoredTensorEncoding::Scalar(Bf16 | F16 | F32))
    }

    pub(super) fn projection(
        self,
        kind: StoredTensorEncoding,
        outputs: usize,
        routed: bool,
    ) -> Self {
        if self.uses_block_dot(kind) {
            Self::Tiled
        } else if !routed && self.uses_matrix_dot(kind, outputs) {
            Self::Matrix
        } else {
            self.single()
        }
    }

    /// Execute a bounded slice with the reduction of the full operation.
    pub fn matmul_with_source(
        self,
        source: &SourceWeights,
        name: &str,
        inputs: &[&[f32]],
    ) -> Result<Vec<f32>> {
        let first = inputs
            .first()
            .ok_or_else(|| Error::Malformed("empty projection batch".into()))?;
        let cpu = SourceCpu::new(source);
        let scale = cpu.gguf_projection_scale(name);
        let matrix = cpu.projection(name, first, scale.is_some())?;
        self.matmul_region(matrix, scale, inputs)
    }

    pub fn matmul_gguf_scaled(
        self,
        source: &SourceWeights,
        projection: &zerogravity_core::accelerator::program::GgufScaledProjection,
        inputs: &[&[f32]],
    ) -> Result<Vec<f32>> {
        let first = inputs
            .first()
            .ok_or_else(|| Error::Malformed("empty projection batch".into()))?;
        let (matrix, scale) = scaled_projection_region(source, projection, first)?;
        self.matmul_region(matrix, Some(scale), inputs)
    }

    fn matmul_region(
        self,
        matrix: MatVecRegion<'_>,
        scale: Option<&[[u8; 4]]>,
        inputs: &[&[f32]],
    ) -> Result<Vec<f32>> {
        let encoding =
            activation_encoding(matrix.kind, ProjectionContract::Source, scale.is_some())?;
        let mut packs = None;
        let batch =
            PackedBatch::prepare(inputs, encoding, matrix.columns, matrix.rows, &mut packs)?;
        let mut output = vec![0.; matrix.rows * inputs.len()];
        let reduction = self.projection(matrix.kind, matrix.rows, false);
        // Direct dense scratch holds the activation pack and one striped copy.
        batch.project_into::<true>(matrix, scale, &mut output, reduction)?;
        Ok(output)
    }
}

pub(super) fn compatible<T>(
    slot: &mut Option<(ActivationEncoding, T)>,
    encoding: ActivationEncoding,
    prepare: impl FnOnce() -> Result<T>,
) -> Result<&T> {
    // Release before allocating a different codec, even on error.
    if slot.as_ref().is_some_and(|(have, _)| *have != encoding) {
        *slot = None;
    }
    match slot {
        Some((_, pack)) => Ok(pack),
        None => Ok(&slot.insert((encoding, prepare()?)).1),
    }
}

pub(super) struct PackedBatch<'a> {
    inputs: &'a [&'a [f32]],
    packs: &'a [QuantizedActivation],
    stride: usize,
}

impl<'a> PackedBatch<'a> {
    pub(super) fn prepare(
        inputs: &'a [&'a [f32]],
        encoding: ActivationEncoding,
        columns: usize,
        rows: usize,
        cache: &'a mut Option<(ActivationEncoding, Vec<QuantizedActivation>)>,
    ) -> Result<Self> {
        if inputs.is_empty() || rows == 0 || columns == 0 {
            return Err(Error::Malformed("GGUF projection batch geometry".into()));
        }
        if inputs.len() > projection_batch_rows(rows.max(columns)) {
            return Err(Error::Limit("GGUF projection batch size".into()));
        }
        if inputs.iter().any(|x| x.len() != columns) {
            return Err(Error::Malformed("GGUF projection batch width".into()));
        }
        let packs = compatible(cache, encoding, || {
            inputs
                .iter()
                .map(|input| QuantizedActivation::prepare(encoding, input))
                .collect::<Result<_>>()
        })?;
        Ok(Self {
            inputs,
            packs,
            stride: rows,
        })
    }

    // The caller offsets the destination by the first row in this weight window.
    // Only the legacy Q4_0 reference depends on the physical window.
    pub(super) fn project_into<const STRIPED: bool>(
        &self,
        matrix: MatVecRegion<'_>,
        scale: Option<&[[u8; 4]]>,
        output: &mut [f32],
        batch: GgmlBatch,
    ) -> Result<()> {
        let row_bytes = checked_row_bytes(matrix)?;
        // Select once per window. Any short tail or unsupported activation
        // (including a signed Q8 extreme) retains its ordered row dots.
        #[cfg(target_arch = "x86_64")]
        let (pairs, wide, narrow, paired, wide_len, tiled) = {
            use super::{
                QuantScheme::{Q4K, Q5K, Q6K},
                StoredTensorEncoding::Quantized,
            };
            let mut groups = self.packs.as_chunks::<16>().0.iter();
            let pairs: [_; MAX_ROWS / 16] = std::array::from_fn(|_| {
                if !STRIPED {
                    return None;
                }
                groups
                    .next()
                    .and_then(|p| quantization::sixteen_dot(matrix.kind, p, batch))
            });
            let paired = pairs.iter().take_while(|d| d.is_some()).count() * 16;
            let groups = if batch == GgmlBatch::Tiled
                && (matches!(matrix.kind, Quantized(Q4K | Q5K))
                    || STRIPED && matrix.kind == Quantized(Q6K))
            {
                self.packs[paired..].as_chunks::<8>().0
            } else {
                &[]
            };
            let mut groups = groups.iter();
            let wide: [_; MAX_ROWS / 8] = std::array::from_fn(|_| {
                groups
                    .next()
                    .and_then(|p| quantization::eight_dot::<STRIPED>(matrix.kind, p, batch))
            });
            let wide_len = paired + wide.iter().take_while(|d| d.is_some()).count() * 8;
            let mut groups = self.inputs[wide_len..]
                .as_chunks::<4>()
                .0
                .iter()
                .zip(self.packs[wide_len..].chunks_exact(4));
            let narrow: [_; MAX_ROWS / 4] = std::array::from_fn(|_| {
                groups.next().and_then(|(&inputs, packs)| {
                    quantization::four_dot(matrix.kind, matrix.rows, inputs, packs, batch)
                })
            });
            let tiled = wide_len + narrow.iter().take_while(|d| d.is_some()).count() * 4;
            (pairs, wide, narrow, paired, wide_len, tiled)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let tiled = 0;
        let singles: Vec<_> = self.inputs[tiled..]
            .iter()
            .zip(&self.packs[tiled..])
            .map(|(x, pack)| quantization::row_dot(matrix.kind, matrix.rows, x, pack, batch))
            .collect();

        // Split disjoint output rows across workers, not the prompt.
        // All columns reuse the worker's packed weights before moving on.
        let mut columns = output.chunks_mut(self.stride);
        let columns: [_; MAX_ROWS] = std::array::from_fn(|_| {
            columns
                .next()
                .map(|c| &mut c[..matrix.rows])
                .unwrap_or_default()
        });
        let stripe = (32 * 1024 / row_bytes).clamp(8, 128).min(matrix.rows);
        crate::runtime::record_generic_rayon();
        rayon::iter::split((columns, matrix.packed_weights), |(mut cols, weights)| {
            let mid = cols[0].len() / 2;
            if mid < stripe {
                return ((cols, weights), None);
            }
            let (a, b) = weights.split_at(mid * row_bytes);
            // Unused column slots are empty in both children.
            let right = cols
                .each_mut()
                .map(|c| c.split_off_mut(mid..).unwrap_or_default());
            ((cols, a), Some((right, b)))
        })
        .for_each(|(mut cols, weights)| {
            for (band, rows) in weights.chunks(stripe * row_bytes).enumerate() {
                let start = band * stripe;
                #[cfg(target_arch = "x86_64")]
                {
                    project_tiles(&pairs, &mut cols[..paired], rows, row_bytes, start);
                    project_tiles(&wide, &mut cols[paired..wide_len], rows, row_bytes, start);
                    project_tiles(&narrow, &mut cols[wide_len..tiled], rows, row_bytes, start);
                }
                for (dot, col) in singles.iter().zip(&mut cols[tiled..]) {
                    for (out, row) in col[start..].iter_mut().zip(rows.chunks_exact(row_bytes)) {
                        *out = dot(row);
                    }
                }
            }
        });
        output.chunks_mut(self.stride).try_for_each(|col| {
            finish_projection(matrix.tensor_name, scale, &mut col[..matrix.rows])
        })
    }
}

#[cfg(target_arch = "x86_64")]
fn project_tiles<const N: usize>(
    tiles: &[Option<impl Fn(&[u8]) -> [f32; N]>],
    columns: &mut [&mut [f32]],
    rows: &[u8],
    row_bytes: usize,
    start: usize,
) {
    for (dot, cols) in tiles
        .iter()
        .map_while(Option::as_ref)
        .zip(columns.as_chunks_mut::<N>().0)
    {
        // Scatter short contiguous runs, not a single word per column.
        // Large column strides can map all destinations to one cache set.
        const ROWS: usize = 8;
        for (i, block) in rows.chunks(ROWS * row_bytes).enumerate() {
            let mut tile = [[0.; N]; ROWS];
            for (dst, row) in tile.iter_mut().zip(block.chunks_exact(row_bytes)) {
                *dst = dot(row);
            }
            let a = start + ROWS * i;
            let b = a + block.len() / row_bytes;
            for (j, col) in cols.iter_mut().enumerate() {
                for (out, values) in col[a..b].iter_mut().zip(&tile) {
                    *out = values[j];
                }
            }
        }
    }
}
