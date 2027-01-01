//! Sealed projections and expert stacks. A scaled weight never becomes a standalone
//! matrix, gather, generic transfer or source descriptor.
use super::super::ScaleAxis;
use super::*;

// Leave room for unaligned boundary chunks under the ordinary 32-chunk cap.
pub(super) fn tile_bytes(chunk_bytes: usize) -> usize {
    (16 * chunk_bytes).min(4 << 20)
}

impl VerifiedTensorSource {
    /// Target per operand, before rounding to whole rows and scan chunks.
    pub fn projection_tile_bytes(&self) -> usize {
        tile_bytes(self.staging_chunk_bytes())
    }
}

#[derive(Clone)]
pub(super) struct Scale {
    pub(super) companion: Arc<TensorLocation>,
    pub(super) axis: ScaleAxis,
}

/// A model owns the directory, never the issuer retained by each matrix.
#[derive(Default)]
pub struct ProjectionPlacement(std::sync::OnceLock<Box<ProjectionCache>>);

struct ProjectionCache {
    projections: Vec<Placed>,
    bytes: usize,
    directory: WindowWorkspace,
}

// A retained prefix of a stack is indexed by the original expert ID. No
// directory entries or placeholder projections for unplaced planes.
enum Placed {
    Dense(VerifiedProjection),
    Experts {
        planes: Vec<VerifiedProjection>,
        _metadata: WindowWorkspace,
    },
}

impl Placed {
    fn planes(&self) -> &[VerifiedProjection] {
        match self {
            Self::Dense(p) => std::slice::from_ref(p),
            Self::Experts { planes, .. } => planes,
        }
    }

    fn first(&self) -> &VerifiedProjection {
        &self.planes()[0]
    }

    fn name(&self) -> &str {
        &self.first().tensor().name
    }

    // Adjacent tiles share their boundary, but a cold projection still
    // authenticates every chunk it touches. Rank in the paid directory.
    fn order_dense(
        entries: &mut [Self],
        source: &VerifiedTensorSource,
        budget: usize,
    ) -> Result<()> {
        let chunk = source.staging_chunk_bytes() as u64;
        let chunks = |entry: &Self| {
            let t = entry.first().tensor();
            (t.byte_offset % chunk + t.byte_len).div_ceil(chunk)
        };
        let coverage = |order: &[Self]| -> Result<u64> {
            let mut remaining = budget;
            let mut saved = 0;
            for entry in order {
                let cost = entry.first().unscaled_tile_bytes(source)?;
                if cost <= remaining {
                    remaining -= cost;
                    saved += chunks(entry);
                }
            }
            Ok(saved)
        };
        // Fewer packed bytes per chunk first. Whole matrices can leave a
        // hole in the budget, so keep name order unless coverage improves.
        let original = coverage(entries)?;
        entries.sort_unstable_by_key(|entry| {
            let p = entry.first();
            let t = p.tensor();
            let density = t.byte_len / chunks(entry);
            (density, p.matrix.location.shard, t.byte_offset)
        });
        if coverage(entries)? <= original {
            entries.sort_unstable_by(|a, b| a.name().cmp(b.name()));
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl SourceWeights {
    pub fn retain_gguf_projections(
        &self,
        limit: usize,
        cancelled: &AtomicBool,
        select: impl Fn(&TensorInfo) -> bool,
    ) -> Result<usize> {
        let super::super::SourceStorage::GgufWindows(source, placement) = &self.source else {
            return Ok(0);
        };
        placement.retain(source, limit, cancelled, |info| {
            info.shape.len() == 2 && select(info)
        })
    }

    /// Resolve against the same immutable issuer, including after partial placement.
    pub fn with_gguf_projection<T>(
        &self,
        name: &str,
        run: impl FnOnce(&VerifiedProjection) -> Result<T>,
    ) -> Result<T> {
        let super::super::SourceStorage::GgufWindows(source, placement) = &self.source else {
            return Err(Error::State("expected windowed GGUF projection".into()));
        };
        if let Some(p) = placement.find(source, name, 0)? {
            return run(p);
        }
        run(&source.gguf_projection(name)?)
    }
}

impl ProjectionPlacement {
    fn cache(&self, source: &VerifiedTensorSource) -> Result<Option<&ProjectionCache>> {
        let cache = self.0.get().map(Box::as_ref);
        if cache.is_some_and(|c| !c.directory.source().same_issuer(source)) {
            return Err(Error::State("foreign GGUF projection directory".into()));
        }
        Ok(cache)
    }

    /// A published directory remains charged even under new admission pressure.
    pub fn retained_bytes(&self, source: &VerifiedTensorSource) -> Result<usize> {
        Ok(self.cache(source)?.map_or(0, |c| c.bytes))
    }

    /// Place whole unscaled projections first, then complete expert planes
    /// with any remaining budget. Never retry a failed read as a miss.
    pub fn retain(
        &self,
        source: &VerifiedTensorSource,
        limit: usize,
        cancelled: &AtomicBool,
        select: impl Fn(&TensorInfo) -> bool,
    ) -> Result<usize> {
        source_not_cancelled(Some(cancelled))?;
        if let Some(cache) = self.cache(source)? {
            return Ok(cache.bytes);
        }
        if cfg!(windows) || source.gguf_architecture().is_none() {
            return Ok(0);
        }
        let count = source.0.tensors.len();
        let metadata = size_of::<ProjectionCache>() + count * size_of::<Placed>();
        if metadata >= limit || metadata > MAX_OPERATOR_BYTES {
            return Ok(0);
        }
        // Retention is optional even if capacity changes after the cold
        // observation. Drop the whole unpublished set on admission refusal.
        let prepare = || -> Result<usize> {
            source
                .0
                .admission
                .arbiter
                .check_host_cold_allocation(limit as u64)?;
            let directory = source.reserve_workspace(metadata)?;
            let mut projections = Vec::with_capacity(count);
            let mut bytes = metadata;
            for t in source.0.tensors.values() {
                let info = &t.info;
                if info.shape.len() != 2 || info.byte_len > (limit - bytes) as u64 || !select(info)
                {
                    continue;
                }
                source_not_cancelled(Some(cancelled))?;
                let p = source.gguf_projection(&info.name)?;
                if !p.has_scale() {
                    projections.push(Placed::Dense(p));
                }
            }
            Placed::order_dense(&mut projections, source, limit - bytes)?;
            for placed in &projections {
                let p = placed.first();
                let extra = p.unscaled_tile_bytes(source)?;
                if extra <= limit - bytes
                    && source.0.shards[p.matrix.location.shard]
                        .source
                        .cache_stamp_unchanged()?
                {
                    p.retain_tiles(source, cancelled)?;
                    bytes += extra;
                }
            }
            projections.retain(|placed| placed.first().is_retained());
            for t in source.0.tensors.values() {
                let info = &t.info;
                if info.shape.len() != 3 || !select(info) {
                    continue;
                }
                source_not_cancelled(Some(cancelled))?;
                let stack = source.gguf_experts(&info.name)?;
                if stack.has_scale() || !source.0.shards[t.shard].source.cache_stamp_unchanged()? {
                    continue;
                }
                if let Some((placed, extra)) =
                    stack.retain_prefix(source, limit - bytes, cancelled)?
                {
                    projections.push(placed);
                    bytes += extra;
                }
            }
            if projections.is_empty() {
                return Ok(0);
            }
            projections.sort_unstable_by(|a, b| a.name().cmp(b.name()));
            source_not_cancelled(Some(cancelled))?;
            let cache = ProjectionCache {
                projections,
                bytes,
                directory,
            };
            let _ = self.0.set(Box::new(cache));
            Ok(self.cache(source)?.expect("published directory").bytes)
        };
        match prepare() {
            Err(Error::Resource(_)) => {
                source_not_cancelled(Some(cancelled))?;
                Ok(0)
            }
            result => result,
        }
    }

    fn find(
        &self,
        source: &VerifiedTensorSource,
        name: &str,
        plane: usize,
    ) -> Result<Option<&VerifiedProjection>> {
        if let Some(cache) = self.cache(source)?
            && let Ok(index) = cache.projections.binary_search_by(|p| p.name().cmp(name))
            && let Some(p) = cache.projections[index].planes().get(plane)
        {
            // A new hard link also changes ctime. Use the held descriptor's
            // verified reads instead of trusting or refreshing a stale stamp.
            if source.0.shards[p.matrix.location.shard]
                .source
                .cache_stamp_unchanged()?
            {
                return Ok(Some(p));
            }
        }
        Ok(None)
    }

    /// Resolve prebound matrices without rebinding experts or dropping scales.
    pub fn resolve<'a>(
        &'a self,
        source: &VerifiedTensorSource,
        projection: &'a VerifiedProjection,
    ) -> Result<&'a VerifiedProjection> {
        if projection.has_scale() || self.0.get().is_none() {
            return Ok(projection);
        }
        let plane = match projection.tensor().shape.as_slice() {
            [_, _] => 0,
            [_, rows, _] if *rows == projection.rows() as u64 => {
                projection.matrix.first_row / projection.rows()
            }
            _ => return Ok(projection),
        };
        if let Some(p) = self.find(source, &projection.tensor().name, plane)? {
            if !p.matrix.same_binding(&projection.matrix) {
                return Err(Error::State("foreign GGUF projection binding".into()));
            }
            return Ok(p);
        }
        Ok(projection)
    }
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
    // All planes have the same packed geometry. Charge the plane directory
    // before allocating it; retain_tiles owns the tile directories and bytes.
    fn retain_prefix(
        &self,
        source: &VerifiedTensorSource,
        limit: usize,
        cancelled: &AtomicBool,
    ) -> Result<Option<(Placed, usize)>> {
        let slot = size_of::<VerifiedProjection>();
        let cost = self
            .first
            .unscaled_tile_bytes(source)?
            .checked_add(slot)
            .ok_or_else(|| Error::Limit("expert projection extent".into()))?;
        let count = self.count.min(limit / cost).min(MAX_OPERATOR_BYTES / slot);
        if count == 0 {
            return Ok(None);
        }
        let metadata = source.reserve_workspace(count * slot)?;
        let mut planes = Vec::with_capacity(count);
        for id in 0..count {
            let plane = self.select(id)?;
            plane.retain_tiles(source, cancelled)?;
            planes.push(plane);
        }
        Ok(Some((
            Placed::Experts {
                planes,
                _metadata: metadata,
            },
            count * cost,
        )))
    }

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

    fn directory_bytes(&self, count: usize) -> Result<usize> {
        count
            .checked_mul(size_of::<ProjectionWindow>())
            .and_then(|n| n.checked_add(size_of::<Retained>()))
            .ok_or_else(|| Error::Limit("projection tile directory".into()))
    }

    fn unscaled_tile_bytes(&self, source: &VerifiedTensorSource) -> Result<usize> {
        let tiles = self.rows().div_ceil(self.rows_per_tile(source));
        let metadata = self.directory_bytes(tiles)?;
        self.unscaled_matrix()?
            .row_bytes
            .checked_mul(self.rows())
            .and_then(|bytes| bytes.checked_add(metadata))
            .ok_or_else(|| Error::Limit("retained projection extent".into()))
    }

    pub fn is_retained(&self) -> bool {
        self.retained.get().is_some()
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
        let metadata = source.reserve_workspace(self.directory_bytes(count)?)?;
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
        (source.projection_tile_bytes() / stride).max(1)
    }
}
