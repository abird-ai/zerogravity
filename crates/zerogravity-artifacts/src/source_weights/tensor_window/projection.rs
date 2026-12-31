//! Sealed projections and expert stacks. A scaled weight never becomes a standalone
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
    retained: std::sync::OnceLock<Box<Retained>>,
}

struct Retained {
    tiles: Vec<ProjectionWindow>,
    _metadata: WindowWorkspace,
}

/// One authenticated stack, not one binding or read per possible route.
/// The private first plane fixes the issuer, axes and scale policy at bind time.
pub struct VerifiedExperts<P = VerifiedProjection> {
    first: P,
    count: usize,
}

impl VerifiedExperts {
    pub fn has_scale(&self) -> bool {
        self.first.has_scale()
    }

    pub fn select(&self, expert: usize) -> Result<VerifiedProjection> {
        let matrix = self.first.matrix.clone().at_expert(expert, self.count)?;
        Ok(VerifiedProjection::new(matrix, self.first.scale.clone()))
    }
}

impl VerifiedExperts<VerifiedMatrix> {
    pub fn select(&self, expert: usize) -> Result<VerifiedMatrix> {
        self.first.clone().at_expert(expert, self.count)
    }
}

/// Both operand leases and the original source remain live together.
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

    fn retain_exact(&self, admission: &TransferAdmission) -> Result<Self> {
        Ok(Self {
            weights: TensorWindow {
                staged: self.weights.staged.retain_exact(admission)?,
                rows: self.weights.rows.clone(),
                matrix: self.weights.matrix.clone(),
            },
            scale: self
                .scale
                .as_ref()
                .map(|s| s.retain_exact(admission))
                .transpose()?,
        })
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
        Ok(VerifiedProjection::new(matrix, scale))
    }

    pub fn gguf_experts(&self, name: &str) -> Result<VerifiedExperts> {
        if self.matrix_axes() != MatrixAxes::InputOutput {
            return Err(Error::Unsupported("expected GGUF expert axes".into()));
        }
        let scale = self.projection_scale(name)?;
        let (matrix, count) = self.expert_geometry(name)?;
        Ok(VerifiedExperts {
            first: VerifiedProjection::new(matrix, scale),
            count,
        })
    }

    /// Unscaled [expert, output, input] only. GGUF planes stay sealed projections.
    pub fn output_first_experts(&self, name: &str) -> Result<VerifiedExperts<VerifiedMatrix>> {
        if self.matrix_axes() != MatrixAxes::OutputInput {
            return Err(Error::Unsupported(
                "expected output-first expert axes".into(),
            ));
        }
        self.require_unscaled(name)?;
        let (first, count) = self.expert_geometry(name)?;
        Ok(VerifiedExperts { first, count })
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
    fn new(matrix: VerifiedMatrix, scale: Option<Scale>) -> Self {
        Self {
            matrix,
            scale,
            retained: Default::default(),
        }
    }

    /// An already exposed GGUF matrix (including an expert plane) cannot
    /// have an external scale. Scaled operands use gguf_projection instead.
    pub fn unscaled(matrix: VerifiedMatrix) -> Result<Self> {
        if matrix.axes() != MatrixAxes::InputOutput {
            return Err(Error::Unsupported(
                "expected native GGUF matrix axes".into(),
            ));
        }
        Ok(Self::new(matrix, None))
    }

    pub fn has_scale(&self) -> bool {
        self.scale.is_some()
    }
    /// Never separate an external scale from the authenticated rows.
    pub fn unscaled_matrix(&self) -> Result<&VerifiedMatrix> {
        if self.has_scale() {
            return Err(Error::Unsupported(
                "scaled projection requires both operands".into(),
            ));
        }
        Ok(&self.matrix)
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
    /// Reject a foreign source before allocating activation or output buffers.
    pub fn require_binding(&self, source: &VerifiedTensorSource) -> Result<()> {
        source.require_matrix_binding(&self.matrix)
    }

    /// Opt in at cold preparation. Keep exact authenticated weights and scales
    /// with their own leases; do not retain the enclosing verification chunks.
    pub fn retain_tiles(
        &self,
        source: &VerifiedTensorSource,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        source_not_cancelled(Some(cancelled))?;
        self.require_current(source)?;
        if self.retained.get().is_some() {
            return Ok(());
        }
        let rows = self.rows_per_tile(source);
        let count = self.rows().div_ceil(rows);
        let bytes = count
            .checked_mul(size_of::<ProjectionWindow>())
            .and_then(|n| n.checked_add(size_of::<Retained>()))
            .ok_or_else(|| Error::Limit("projection tile directory".into()))?;
        let metadata = source.reserve_workspace(bytes)?;
        let mut tiles = Vec::with_capacity(count);
        self.visit_streamed(source, rows, cancelled, |_, window| {
            tiles.push(window.retain_exact(&source.0.admission)?);
            Ok(())
        })?;
        self.require_current(source)?;
        source_not_cancelled(Some(cancelled))?;
        // A racing preparation can only publish the same sealed operands.
        let _ = self.retained.set(Box::new(Retained {
            tiles,
            _metadata: metadata,
        }));
        Ok(())
    }

    fn require_current(&self, source: &VerifiedTensorSource) -> Result<()> {
        source.require_current_matrix(&self.matrix)?;
        if let Some(scale) = &self.scale
            && scale.companion.shard != self.matrix.location.shard
            && !source.0.shards[scale.companion.shard]
                .source
                .cache_stamp_unchanged()?
        {
            return Err(Error::Malformed(
                "cached projection scale source changed".into(),
            ));
        }
        Ok(())
    }

    /// Same bounded tile order for streamed and explicitly retained operands.
    pub fn visit_tiles(
        &self,
        source: &VerifiedTensorSource,
        cancelled: &AtomicBool,
        mut visit: impl FnMut(Range<usize>, &ProjectionWindow) -> Result<()>,
    ) -> Result<()> {
        source_not_cancelled(Some(cancelled))?;
        if let Some(retained) = self.retained.get() {
            self.require_current(source)?;
            for tile in &retained.tiles {
                visit(tile.weights.row_range(), tile)?;
                source_not_cancelled(Some(cancelled))?;
            }
            return self.require_current(source);
        }
        let rows = self.tile_rows(source)?;
        self.visit_streamed(source, rows, cancelled, visit)
    }

    fn visit_streamed(
        &self,
        source: &VerifiedTensorSource,
        rows: usize,
        cancelled: &AtomicBool,
        visit: impl FnMut(Range<usize>, &ProjectionWindow) -> Result<()>,
    ) -> Result<()> {
        visit_row_tiles(
            self.rows(),
            rows,
            Some(cancelled),
            |span, previous| source.read_projection_rows(self, span, cancelled, previous),
            visit,
        )
    }

    /// Bound both the packed rows and a possible F32 factor per row.
    pub fn tile_rows(&self, source: &VerifiedTensorSource) -> Result<usize> {
        self.require_binding(source)?;
        Ok(self.rows_per_tile(source))
    }

    fn rows_per_tile(&self, source: &VerifiedTensorSource) -> usize {
        let stride = self.matrix.row_bytes.max(size_of::<f32>());
        (tile_bytes(source.staging_chunk_bytes()) / stride).max(1)
    }
}
