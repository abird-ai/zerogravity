//! Bounded, token-major CPU projections over original GGUF bytes.
use super::{
    Error, MatVecRegion, ProjectionContract, QuantizedActivation, Result, SourceCpu, SourceWeights,
    StoredTensorEncoding, activation_encoding, checked_row_bytes, finish_projection, quantization,
};
use rayon::prelude::*;

/// Up to 2 MiB per live F32 plane. Wider matrices can still use GEMV.
pub fn projection_batch_rows(max_width: usize) -> usize {
    (512 * 1024usize)
        .checked_div(max_width)
        .unwrap_or(0)
        .min(32)
}

/// Project a bounded set of independent rows through one immutable matrix.
/// Returns consecutive output vectors, in input order. No provider fallback.
pub fn matmul_with_source(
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
    let batch = PackedBatch::prepare(
        inputs,
        matrix.kind,
        matrix.columns,
        matrix.rows,
        scale.is_some(),
    )?;
    let mut output = vec![0.; matrix.rows * inputs.len()];
    batch.project_into(matrix, scale, &mut output)?;
    Ok(output)
}

pub(super) struct PackedBatch<'a> {
    inputs: &'a [&'a [f32]],
    packs: Vec<QuantizedActivation>,
    stride: usize,
}

impl<'a> PackedBatch<'a> {
    pub(super) fn prepare(
        inputs: &'a [&'a [f32]],
        kind: StoredTensorEncoding,
        columns: usize,
        rows: usize,
        scaled: bool,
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
        let encoding = activation_encoding(kind, ProjectionContract::Source, scaled)?;
        let packs = inputs
            .iter()
            .map(|input| QuantizedActivation::prepare(encoding, input))
            .collect::<Result<_>>()?;
        Ok(Self {
            inputs,
            packs,
            stride: rows,
        })
    }

    // The caller offsets the destination by the first row in this weight window.
    // Preserve the exact row-dot selection for this span, including Q4_0 tails.
    pub(super) fn project_into(
        &self,
        matrix: MatVecRegion<'_>,
        scale: Option<&[[u8; 4]]>,
        output: &mut [f32],
    ) -> Result<()> {
        let row_bytes = checked_row_bytes(matrix)?;
        let dots: Vec<_> = self
            .inputs
            .iter()
            .zip(&self.packs)
            .map(|(x, pack)| quantization::row_dot(matrix.kind, matrix.rows, x, pack))
            .collect();
        // Establish project ownership before querying Rayon's global pool.
        crate::runtime::record_generic_rayon();
        let group = (dots.len() / rayon::current_num_threads()).clamp(1, 8);
        output
            .par_chunks_mut(self.stride * group)
            .zip(dots.par_chunks(group))
            .try_for_each(|(tile, dots)| {
                // Keep each packed weight row hot across local prompt positions.
                for (r, weight) in matrix.packed_weights.chunks_exact(row_bytes).enumerate() {
                    for (col, dot) in dots.iter().enumerate() {
                        tile[col * self.stride + r] = dot(weight);
                    }
                }
                for row in tile.chunks_mut(self.stride) {
                    finish_projection(matrix.tensor_name, scale, &mut row[..matrix.rows])?;
                }
                Ok(())
            })
    }
}
