//! Source-bound GGUF projections over authenticated windows.
use super::{
    ActivationEncoding, Error, MAX_MATRIX_ROWS, MatVecRegion, ProjectionContract,
    QuantizedActivation, Result, activation_encoding,
    batch::{BatchInputs, StripeBudget, compatible},
    checked_row_bytes, project_into, source_reference_projection,
};
use crate::ops::GgmlBatch;
use std::sync::atomic::{AtomicBool, Ordering};
use zerogravity_artifacts::source_weights::{
    ProjectionPlacement, TensorWindow, VerifiedMatrix, VerifiedProjection, VerifiedTensorSource,
};
use zerogravity_core::numerics::ActivationRow;

/// Immutable rows for sibling projections, including expert planes. Reuse
/// compatible packs, never weight windows or scales. The caller admits the
/// outputs and one live pack per input row.
pub struct GgufInput<'a> {
    source: &'a VerifiedTensorSource,
    cancelled: &'a AtomicBool,
    rows: InputRows<'a>,
    placement: Option<&'a ProjectionPlacement>,
}

enum InputRows<'a> {
    One(
        &'a [f32],
        GgmlBatch,
        Option<(ActivationRow, QuantizedActivation)>,
    ),
    Many(BatchInputs<'a>, GgmlBatch),
    Prompt(BatchInputs<'a>, GgmlBatch),
}

impl<'a> GgufInput<'a> {
    pub fn new(
        source: &'a VerifiedTensorSource,
        input: &'a [f32],
        cancelled: &'a AtomicBool,
    ) -> Self {
        Self {
            source,
            cancelled,
            rows: InputRows::One(input, GgmlBatch::Reference, None),
            placement: None,
        }
    }

    /// Bounded batch, including noncontiguous rows selected by a router.
    pub fn batch(
        source: &'a VerifiedTensorSource,
        inputs: &'a [&'a [f32]],
        cancelled: &'a AtomicBool,
    ) -> Self {
        Self::batch_with(source, inputs, GgmlBatch::Reference, cancelled)
    }

    /// A physical slice of one logical matmul. Even a one-row tail
    /// can require the block reduction of the complete operation.
    pub fn batch_with(
        source: &'a VerifiedTensorSource,
        inputs: &'a [&'a [f32]],
        reduction: GgmlBatch,
        cancelled: &'a AtomicBool,
    ) -> Self {
        Self {
            source,
            cancelled,
            placement: None,
            rows: match inputs {
                [input] if reduction == GgmlBatch::Vector => InputRows::One(input, reduction, None),
                _ => InputRows::Many(BatchInputs::new(inputs), reduction),
            },
        }
    }

    /// One admitted GGML prompt or routed group. In addition to all outputs
    /// and packs, the caller admits one temporary stripe of activation copies.
    /// Ordinary tiles and vector reductions keep their original reader.
    pub fn prompt_with(
        source: &'a VerifiedTensorSource,
        inputs: &'a [&'a [f32]],
        reduction: GgmlBatch,
        cancelled: &'a AtomicBool,
    ) -> Self {
        if reduction.is_vector() || inputs.len() <= 1 {
            return Self::batch_with(source, inputs, reduction, cancelled);
        }
        Self {
            source,
            cancelled,
            rows: InputRows::Prompt(BatchInputs::new(inputs), reduction),
            placement: None,
        }
    }

    /// Resolve eligible prebound matrices against a model-wide host directory.
    pub fn with_placement(mut self, placement: Option<&'a ProjectionPlacement>) -> Self {
        self.placement = placement;
        self
    }

    pub fn row_count(&self) -> usize {
        match &self.rows {
            InputRows::One(..) => 1,
            InputRows::Many(tile, _) | InputRows::Prompt(tile, _) => tile.row_count(),
        }
    }

    pub fn project(&mut self, projection: &VerifiedProjection) -> Result<Vec<f32>> {
        self.project_suffix(projection, 0)
    }

    /// A nonempty suffix of these positions, with the original dense or
    /// routed reduction. Weight windows and scales stay matrix-local.
    pub fn project_suffix(
        &mut self,
        projection: &VerifiedProjection,
        first: usize,
    ) -> Result<Vec<f32>> {
        let source = self.source;
        let cancelled = self.cancelled;
        let projection = match self.placement {
            Some(placement) => placement.resolve(source, projection)?,
            None => projection,
        };
        match &mut self.rows {
            InputRows::One(input, reduction, slot) => {
                let encoding = validate(source, projection, cancelled)?;
                let count = projection.rows();
                let width = projection.columns();
                if first != 0 || width != input.len() {
                    return Err(Error::Malformed("GGUF projection geometry".into()));
                }
                let activation = compatible(slot, encoding.row(width)?, || {
                    QuantizedActivation::prepare(encoding, input)
                })?;
                let mut result = vec![0.; count];
                visit_windows(
                    source,
                    projection,
                    input,
                    cancelled,
                    |matrix, scale, start| {
                        project_into(
                            matrix,
                            checked_row_bytes(matrix)?,
                            ProjectionContract::Source,
                            (*reduction, count),
                            scale,
                            activation,
                            &mut result[start..start + matrix.rows],
                        )
                    },
                )?;
                Ok(result)
            }
            // The prompt caller admitted a striped reader even when this
            // particular expert fits a single tile. Do not demote short groups.
            InputRows::Prompt(tile, reduction) => tile.project_windows::<true>(
                source,
                projection,
                *reduction,
                first,
                StripeBudget::Tile,
                cancelled,
            ),
            InputRows::Many(tile, reduction) => tile.project_windows::<false>(
                source,
                projection,
                *reduction,
                first,
                StripeBudget::Tile,
                cancelled,
            ),
        }
    }

    /// Project two siblings or split a merged matrix into token-major planes.
    /// `split` is the first output width. Admit both results and, for a
    /// merged matrix, the extra suffix while the first plane compacts.
    pub fn project_pair(
        &mut self,
        first: &VerifiedProjection,
        second: Option<&VerifiedProjection>,
        split: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let stride = first.rows();
        if split == 0 || split > stride || (second.is_some() && stride != split) {
            return Err(Error::Malformed("GGUF projection split".into()));
        }
        let a = self.project(first)?;
        if let Some(second) = second {
            return Ok((a, self.project(second)?));
        }
        super::projection::split_projected_rows(a, stride, split)
    }
}

fn validate(
    source: &VerifiedTensorSource,
    projection: &VerifiedProjection,
    cancelled: &AtomicBool,
) -> Result<ActivationEncoding> {
    projection.require_binding(source)?;
    if projection.rows() == 0 || projection.rows() as u64 > MAX_MATRIX_ROWS {
        return Err(Error::Malformed("GGUF projection geometry".into()));
    }
    check_cancelled(cancelled)?;
    activation_encoding(
        projection.tensor().kind,
        ProjectionContract::Source,
        projection.has_scale(),
    )
}

impl BatchInputs<'_> {
    pub(super) fn project_windows<const PROMPT: bool>(
        &mut self,
        source: &VerifiedTensorSource,
        projection: &VerifiedProjection,
        reduction: GgmlBatch,
        first: usize,
        budget: StripeBudget,
        cancelled: &AtomicBool,
    ) -> Result<Vec<f32>> {
        let encoding = validate(source, projection, cancelled)?;
        let count = projection.rows();
        let width = projection.columns();
        let tensor = projection.tensor();
        let reduction = reduction.projection(tensor.kind, count, tensor.shape.len() == 3);
        // A serial multi-tile visitor admits only one temporary transpose.
        // Prompt readers own one per tile, prepared lazily on the same pool.
        let inputs = self.row_count().saturating_sub(first);
        let rows = budget.reader_rows(width.max(count), inputs, PROMPT);
        let readers = (PROMPT && (inputs <= rows || matches!(budget, StripeBudget::Prompt(_))))
            .then_some((tensor.kind, reduction, rows));
        let batch = self.prepare::<PROMPT>(encoding, width, count, first, readers)?;
        let mut result = vec![0.; batch.inputs.len() * count];
        visit_windows(
            source,
            projection,
            batch.inputs[0],
            cancelled,
            |matrix, scale, start| {
                // Only the prompt caller admits the extra striped activation copy.
                batch.project_window::<PROMPT>(
                    matrix,
                    scale,
                    &mut result[start..],
                    reduction,
                    budget,
                    cancelled,
                )
            },
        )?;
        Ok(result)
    }
}

/// Stage each authenticated weight/scale window once for the entire batch.
/// As for project_gguf, the caller admits all result and activation storage.
pub fn project_gguf_batch(
    source: &VerifiedTensorSource,
    projection: &VerifiedProjection,
    inputs: &[&[f32]],
    cancelled: &AtomicBool,
) -> Result<Vec<f32>> {
    GgufInput::batch(source, inputs, cancelled).project(projection)
}

fn visit_windows(
    source: &VerifiedTensorSource,
    projection: &VerifiedProjection,
    input: &[f32],
    cancelled: &AtomicBool,
    mut project: impl FnMut(MatVecRegion<'_>, Option<&[[u8; 4]]>, usize) -> Result<()>,
) -> Result<()> {
    let tensor = projection.tensor();
    projection.visit_tiles(source, cancelled, |rows, window| {
        let (packed_weights, scale) = window.operands();
        let matrix = MatVecRegion {
            source_identity: source.source_identity(),
            tensor_name: &tensor.name,
            kind: tensor.kind,
            columns: projection.columns(),
            rows: rows.len(),
            packed_weights,
            activation: input,
        };
        project(matrix, scale, rows.start)
    })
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
