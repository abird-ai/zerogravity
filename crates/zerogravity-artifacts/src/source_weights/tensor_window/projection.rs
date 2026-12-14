//! Sealed GGUF dot operands. A scaled weight never becomes a standalone
//! matrix, gather, generic transfer or source descriptor.
use super::super::ScaleAxis;
use super::*;

// Leave room for unaligned boundary chunks under the ordinary 32-chunk cap.
pub(super) fn tile_bytes(chunk_bytes: usize) -> usize {
    (16 * chunk_bytes).min(4 << 20)
}

#[derive(Clone)]
pub(super) struct Scale {
    pub(super) companion: Arc<TensorLocation>,
    pub(super) axis: ScaleAxis,
}

pub struct VerifiedProjection {
    matrix: VerifiedMatrix,
    scale: Option<Scale>,
}

/// One authenticated stack, not one binding or read per possible route.
pub struct VerifiedExperts {
    matrix: VerifiedMatrix,
    count: usize,
    scale: Option<Scale>,
}

impl VerifiedExperts {
    pub fn has_scale(&self) -> bool {
        self.scale.is_some()
    }

    pub fn select(&self, expert: usize) -> Result<VerifiedProjection> {
        Ok(VerifiedProjection {
            matrix: self.matrix.clone().at_expert(expert, self.count)?,
            scale: self.scale.clone(),
        })
    }
}

/// Both staging leases and the original source remain live together.
pub struct ProjectionWindow {
    scale: Option<cache::Storage>,
    weights: TensorWindow,
}

impl ProjectionWindow {
    pub fn operands(&self) -> (&[u8], Option<&[[u8; 4]]>) {
        (
            self.weights.as_slice(),
            self.scale.as_ref().map(|s| s.as_slice().as_chunks().0),
        )
    }
}

impl VerifiedTensorSource {
    fn projection_scale(&self, name: &str) -> Result<Option<Scale>> {
        let scale = self.0.scales.projections.get(name).cloned();
        if scale.is_none() {
            self.require_unscaled(name)?;
        }
        Ok(scale)
    }

    pub fn gguf_projection(&self, name: &str) -> Result<VerifiedProjection> {
        let scale = self.projection_scale(name)?;
        let matrix = self.matrix_inner(name, MatrixAxes::InputOutput)?;
        Ok(VerifiedProjection { matrix, scale })
    }

    pub fn gguf_experts(&self, name: &str) -> Result<VerifiedExperts> {
        if self.matrix_axes() != MatrixAxes::InputOutput {
            return Err(Error::Unsupported("expected GGUF expert axes".into()));
        }
        let scale = self.projection_scale(name)?;
        let (matrix, count) = self.expert_geometry(name)?;
        Ok(VerifiedExperts {
            matrix,
            count,
            scale,
        })
    }

    pub fn read_projection_rows(
        &self,
        projection: &VerifiedProjection,
        rows: Range<usize>,
        cancelled: &AtomicBool,
        previous: Option<ProjectionWindow>,
    ) -> Result<ProjectionWindow> {
        let matrix = &projection.matrix;
        let weights =
            self.read_rows_reusing(matrix, rows, Some(cancelled), previous.map(|p| p.weights))?;
        if matrix.tensor().kind.requires_ggml_scale() {
            super::super::validate_gguf_codes(matrix.tensor(), weights.as_slice())?;
        }
        let scale = if let Some(Scale { companion, axis }) = &projection.scale {
            // The sealed matrix already carries the selected ID as a row
            // offset. No independent rank, slot or scale index from callers.
            let (first, count) = match axis {
                ScaleAxis::Scalar => (0, 1),
                ScaleAxis::Expert => ((matrix.first_row / matrix.rows) as u64, 1),
                ScaleAxis::Output => (
                    matrix.first_row as u64 + weights.rows.start as u64,
                    weights.rows.len(),
                ),
            };
            // Complete plane and F32 extent verified at directory closure.
            let start = companion.info.byte_offset + first * 4;
            let bytes = count
                .checked_mul(4)
                .ok_or_else(|| Error::Limit("GGUF scale window length".into()))?;
            source_not_cancelled(Some(cancelled))?;
            Some(self.read_window(companion.shard, start, bytes)?)
        } else {
            None
        };
        source_not_cancelled(Some(cancelled))?;
        Ok(ProjectionWindow { weights, scale })
    }
}

impl VerifiedProjection {
    /// An already exposed GGUF matrix (including an expert plane) cannot
    /// have an external scale. Scaled operands use gguf_projection instead.
    pub fn unscaled(matrix: VerifiedMatrix) -> Result<Self> {
        if matrix.axes() != MatrixAxes::InputOutput {
            return Err(Error::Unsupported(
                "expected native GGUF matrix axes".into(),
            ));
        }
        Ok(Self {
            matrix,
            scale: None,
        })
    }

    pub fn has_scale(&self) -> bool {
        self.scale.is_some()
    }
    pub fn tensor(&self) -> &TensorInfo {
        self.matrix.tensor()
    }
    pub fn rows(&self) -> usize {
        self.matrix.rows()
    }
    pub fn columns(&self) -> usize {
        self.matrix.columns()
    }
    /// Bound both the packed rows and a possible F32 factor per row.
    pub fn tile_rows(&self, source: &VerifiedTensorSource) -> Result<usize> {
        source.require_matrix_binding(&self.matrix)?;
        let stride = self.matrix.row_bytes.max(size_of::<f32>());
        Ok((tile_bytes(source.staging_chunk_bytes()) / stride).max(1))
    }
}
