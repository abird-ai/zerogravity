//! Bounded, token-major CPU projections over original GGUF bytes.
use super::{
    ActivationEncoding, Error, MatVecRegion, ProjectionContract, QuantizedActivation, Result,
    SourceCpu, SourceWeights, activation_encoding, checked_row_bytes, finish_projection,
    quantization,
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
    let encoding = activation_encoding(matrix.kind, ProjectionContract::Source, scale.is_some())?;
    let mut packs = None;
    let batch = PackedBatch::prepare(inputs, encoding, matrix.columns, matrix.rows, &mut packs)?;
    let mut output = vec![0.; matrix.rows * inputs.len()];
    batch.project_into(matrix, scale, &mut output)?;
    Ok(output)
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
    // Preserve the exact row-dot selection for this span, including Q4_0 tails.
    pub(super) fn project_into(
        &self,
        matrix: MatVecRegion<'_>,
        scale: Option<&[[u8; 4]]>,
        output: &mut [f32],
    ) -> Result<()> {
        let row_bytes = checked_row_bytes(matrix)?;
        // Establish project ownership before querying Rayon's global pool.
        crate::runtime::record_generic_rayon();
        let workers = rayon::current_num_threads();
        let group = (self.packs.len() / workers).clamp(1, 8);
        #[cfg(target_arch = "x86_64")]
        let group = if self.packs.len() >= 4
            && quantization::four_dot(matrix.kind, matrix.rows, &self.packs[..4]).is_some()
        {
            4
        } else {
            group
        };
        output
            .par_chunks_mut(self.stride * group)
            .zip(self.packs.par_chunks(group))
            .zip(self.inputs.par_chunks(group))
            .try_for_each(|((tile, packs), inputs)| {
                self.project_group(matrix, row_bytes, packs, inputs, tile);
                for row in tile.chunks_mut(self.stride) {
                    finish_projection(matrix.tensor_name, scale, &mut row[..matrix.rows])?;
                }
                Ok(())
            })
    }

    fn project_group(
        &self,
        matrix: MatVecRegion<'_>,
        row_bytes: usize,
        packs: &[QuantizedActivation],
        inputs: &[&[f32]],
        tile: &mut [f32],
    ) {
        #[cfg(target_arch = "x86_64")]
        if let Some(dot) = quantization::four_dot(matrix.kind, matrix.rows, packs) {
            let mut columns = tile.chunks_mut(self.stride);
            let [a, b, c, d] = std::array::from_fn(|_| &mut columns.next().unwrap()[..matrix.rows]);
            // Split over output rows too when there are fewer tiles than workers.
            let stripes = rayon::current_num_threads().div_ceil(self.packs.len().div_ceil(4));
            (
                a,
                b,
                c,
                d,
                matrix.packed_weights.par_chunks_exact(row_bytes),
            )
                .into_par_iter()
                .with_min_len((matrix.rows / stripes).max(32))
                .for_each(|(a, b, c, d, w)| [*a, *b, *c, *d] = dot(w));
            return;
        }
        // Short tail or another encoding: use the original ordered row dots.
        let dots: Vec<_> = inputs
            .iter()
            .zip(packs)
            .map(|(x, pack)| quantization::row_dot(matrix.kind, matrix.rows, x, pack))
            .collect();
        for (r, weight) in matrix.packed_weights.chunks_exact(row_bytes).enumerate() {
            for (col, dot) in dots.iter().enumerate() {
                tile[col * self.stride + r] = dot(weight);
            }
        }
    }
}
