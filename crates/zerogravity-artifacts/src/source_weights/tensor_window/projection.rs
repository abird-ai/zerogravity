//! Sealed GGUF dot operands. A scaled weight never becomes a standalone
//! matrix, gather, generic transfer or source descriptor.
use super::*;

// Leave room for unaligned boundary chunks under the ordinary 32-chunk cap.
pub(super) fn tile_bytes(chunk_bytes: usize) -> usize {
    (16 * chunk_bytes).min(4 << 20)
}

pub struct VerifiedProjection {
    matrix: VerifiedMatrix,
    scale: Option<Arc<TensorLocation>>,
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
    pub fn gguf_projection(&self, name: &str) -> Result<VerifiedProjection> {
        let scale = self.0.scales.dense.get(name).cloned();
        if scale.is_none() {
            self.require_unscaled(name)?;
        }
        let matrix = self.matrix_inner(name, MatrixAxes::InputOutput)?;
        Ok(VerifiedProjection { matrix, scale })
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
        let scale = if let Some(companion) = &projection.scale {
            let info = &companion.info;
            // Absolute output coordinates, not tile-relative rows. The
            // directory checked the full byte range against this shard.
            let range = if info.shape[0] == 1 {
                0..1
            } else {
                weights.row_range()
            };
            let start = info.byte_offset + range.start as u64 * 4;
            let bytes = range
                .len()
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
