//! Source-bound GGUF projections over authenticated windows.
use super::{
    ActivationEncoding, Error, MAX_MATRIX_ROWS, MatVecRegion, ProjectionContract,
    QuantizedActivation, Result, activation_encoding, checked_row_bytes, project_into,
    source_reference_projection,
};
use std::sync::atomic::{AtomicBool, Ordering};
use zerogravity_artifacts::source_weights::{
    TensorWindow, VerifiedMatrix, VerifiedProjection, VerifiedTensorSource,
};

/// One immutable row for sibling projections, including routed expert
/// planes. The caller admits each result and one live activation pack.
/// No borrowed window or scale survives a projection.
pub struct GgufInput<'a> {
    source: &'a VerifiedTensorSource,
    input: &'a [f32],
    cancelled: &'a AtomicBool,
    packed: Option<(ActivationEncoding, QuantizedActivation)>,
}

impl<'a> GgufInput<'a> {
    pub fn new(
        source: &'a VerifiedTensorSource,
        input: &'a [f32],
        cancelled: &'a AtomicBool,
    ) -> Self {
        Self {
            source,
            input,
            cancelled,
            packed: None,
        }
    }

    pub fn project(&mut self, projection: &VerifiedProjection) -> Result<Vec<f32>> {
        let rows = projection.tile_rows(self.source)?;
        let count = projection.rows();
        if projection.columns() != self.input.len() || count == 0 || count as u64 > MAX_MATRIX_ROWS
        {
            return Err(Error::Malformed("GGUF projection geometry".into()));
        }
        check_cancelled(self.cancelled)?;
        let tensor = projection.tensor();
        let profile = ProjectionContract::Source;
        let encoding = activation_encoding(tensor.kind, profile, projection.has_scale())?;
        let activation = match &mut self.packed {
            Some((have, pack)) if *have == encoding => pack,
            slot => {
                // Release before allocating a different codec, even on error.
                *slot = None;
                let pack = QuantizedActivation::prepare(encoding, self.input)?;
                &mut slot.insert((encoding, pack)).1
            }
        };
        let mut result = vec![0.; count];
        let mut previous = None;
        for (i, output) in result.chunks_mut(rows).enumerate() {
            let start = i * rows;
            let window = self.source.read_projection_rows(
                projection,
                start..start + output.len(),
                self.cancelled,
                previous,
            )?;
            let (packed_weights, scale) = window.operands();
            // Keep the source reduction selected for this exact row span.
            let region = MatVecRegion {
                source_identity: self.source.source_identity(),
                tensor_name: &tensor.name,
                kind: tensor.kind,
                columns: projection.columns(),
                rows: output.len(),
                packed_weights,
                activation: self.input,
            };
            let row_bytes = checked_row_bytes(region)?;
            project_into(region, row_bytes, profile, scale, activation, output)?;
            check_cancelled(self.cancelled)?;
            previous = Some(window);
        }
        Ok(result)
    }
}

fn check_cancelled(cancelled: &AtomicBool) -> Result<()> {
    if cancelled.load(Ordering::Acquire) {
        return Err(Error::State("GGUF projection cancelled".into()));
    }
    Ok(())
}

/// Project a native matrix or one expert plane without materializing the
/// weight. The caller admits result and activation; authenticated reads
/// remain charged to this issuer. Preserve the packed row arithmetic.
pub fn project_gguf_matrix(
    source: &VerifiedTensorSource,
    matrix: &VerifiedMatrix,
    input: &[f32],
    cancelled: &AtomicBool,
) -> Result<Vec<f32>> {
    let projection = VerifiedProjection::unscaled(matrix.clone())?;
    project_gguf(source, &projection, input, cancelled)
}

/// Project paired GGUF operands without ever exposing a standalone weight
/// window. The caller admits result and activation, as for unscaled matrices.
pub fn project_gguf(
    source: &VerifiedTensorSource,
    projection: &VerifiedProjection,
    input: &[f32],
    cancelled: &AtomicBool,
) -> Result<Vec<f32>> {
    GgufInput::new(source, input, cancelled).project(projection)
}

/// Apply the packed source dot directly to the authenticated row span.
/// The caller admits output and activation scratch. No provider/cache key
/// is minted for a subrange or an expert plane.
pub fn project_gguf_window(window: &TensorWindow, input: &[f32]) -> Result<Vec<f32>> {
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
