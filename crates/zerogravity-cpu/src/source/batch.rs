//! Bounded, token-major CPU projections over immutable source bytes.
use super::{
    ActivationEncoding, Error, MatVecRegion, ProjectionContract, QuantizedActivation, Result,
    SourceCpu, SourceWeights, StoredTensorEncoding, activation_encoding, checked_row_bytes,
    finish_projection, quantization, scaled_projection_region,
};
use crate::ops::GgmlBatch;
use rayon::prelude::*;
use zerogravity_core::numerics::ActivationRow;

pub(crate) const MAX_ROWS: usize = 32;
const PLANE_WORDS: usize = 512 * 1024;

/// Up to 2 MiB per live F32 plane. Wider matrices can still use GEMV.
pub fn projection_batch_rows(max_width: usize) -> usize {
    PLANE_WORDS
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

struct VectorProjection<'a> {
    matrix: MatVecRegion<'a>,
    row_bytes: usize,
    scale: Option<&'a [[u8; 4]]>,
    encoding: ActivationEncoding,
    output: Vec<f32>,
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

    /// Haswell tinyBLAS accepts dense IQ4_NL at any output width,
    /// floats at multiples of four. MUL_MAT_ID never uses tinyBLAS.
    pub fn uses_matrix_dot(self, kind: StoredTensorEncoding, outputs: usize) -> bool {
        use zerogravity_core::encoding::{
            QuantScheme::Iq4Nl,
            ScalarDType::{Bf16, F16, F32},
        };
        !self.is_vector()
            && match kind {
                StoredTensorEncoding::Quantized(Iq4Nl) => true,
                StoredTensorEncoding::Scalar(Bf16 | F16 | F32) => outputs.is_multiple_of(4),
                _ => false,
            }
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

    /// Bind all GEMVs on one immutable input, then evaluate in compatible
    /// groups. Return results and report execution errors in matrix order.
    /// Admit all outputs and one live pack. Only consecutive compatible
    /// matrices share it; the dot, scale and finite check are matrix-local.
    pub fn matvec_siblings<const N: usize>(
        self,
        source: &SourceWeights,
        names: [&str; N],
        input: &[f32],
    ) -> Result<[Vec<f32>; N]> {
        self.matvec_siblings_cancellable(source, names, input, None)
    }

    pub fn matvec_siblings_cancellable<const N: usize>(
        self,
        source: &SourceWeights,
        names: [&str; N],
        input: &[f32],
        _cancelled: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<[Vec<f32>; N]> {
        #[cfg(all(feature = "cache", target_os = "linux"))]
        if let Some(windows) = source.gguf_windows() {
            let active = std::sync::atomic::AtomicBool::new(false);
            let inputs = [input];
            let mut tile = super::GgufInput::batch_with(
                windows,
                &inputs,
                self.single(),
                _cancelled.unwrap_or(&active),
            );
            let mut result = [const { Vec::new() }; N];
            for (out, name) in result.iter_mut().zip(names) {
                *out = source.with_gguf_projection(name, |p| tile.project(p))?;
            }
            return Ok(result);
        }
        let cpu = SourceCpu::new(source);
        let mut jobs = [const { None }; N];
        for (job, name) in jobs.iter_mut().zip(names) {
            let scale = cpu.gguf_projection_scale(name);
            let matrix = cpu.projection(name, input, scale.is_some())?;
            let row_bytes = super::validate_projection(matrix, ProjectionContract::Source)?;
            let encoding =
                activation_encoding(matrix.kind, ProjectionContract::Source, scale.is_some())?;
            *job = Some(VectorProjection {
                matrix,
                row_bytes,
                scale,
                encoding,
                output: Vec::new(),
            });
        }
        let mut jobs = jobs.map(Option::unwrap);
        for group in jobs.chunk_by_mut(|a, b| a.encoding == b.encoding) {
            let pack = QuantizedActivation::prepare(group[0].encoding, input)?;
            let run = |job: &mut VectorProjection<'_>| {
                job.output.resize(job.matrix.rows, 0.);
                super::project_into(
                    job.matrix,
                    job.row_bytes,
                    ProjectionContract::Source,
                    (self.single(), job.matrix.rows),
                    job.scale,
                    &pack,
                    &mut job.output,
                )
            };
            // Join siblings only inside a caller's pool. A large standalone
            // matrix can still split its output rows as usual.
            if group.len() == 1 || crate::runtime::current_workers() == 1 {
                group.iter_mut().try_for_each(run)?;
            } else if let Some(error) = group.par_iter_mut().find_map_first(|job| run(job).err()) {
                return Err(error);
            }
        }
        Ok(jobs.map(|job| job.output))
    }

    /// Execute a bounded slice with the reduction of the full operation.
    pub fn matmul_with_source(
        self,
        source: &SourceWeights,
        name: &str,
        inputs: &[&[f32]],
    ) -> Result<Vec<f32>> {
        SourceBatch::new(source, inputs).project(self, name)
    }

    pub fn matmul_gguf_scaled(
        self,
        source: &SourceWeights,
        projection: &zerogravity_core::accelerator::program::GgufScaledProjection,
        inputs: &[&[f32]],
    ) -> Result<Vec<f32>> {
        SourceBatch::new(source, inputs).project_scaled(self, projection)
    }
}

/// One immutable tile for sibling projections over a direct source. Only the
/// activation pack can survive a call. Scale, reduction and output are per
/// matrix; the caller admits the live results and one temporary striped copy.
pub struct SourceBatch<'a> {
    source: &'a SourceWeights,
    tile: BatchInputs<'a>,
    prompt: Option<usize>,
}

impl<'a> SourceBatch<'a> {
    pub fn new(source: &'a SourceWeights, inputs: &'a [&'a [f32]]) -> Self {
        Self {
            source,
            tile: BatchInputs::new(inputs),
            prompt: None,
        }
    }

    /// Map an admitted prompt. Direct matrices can combine two concurrently
    /// admitted bands. A streamed microbatch can project the whole prompt, splitting
    /// into at most `rows` readers inside each authenticated window. Admit all
    /// outputs and a pack plus a striped copy for every input.
    pub fn map_prompt<T: Send>(
        source: &'a SourceWeights,
        inputs: &'a [&'a [f32]],
        rows: usize,
        project: impl Fn(&mut Self, std::ops::Range<usize>) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        #[cfg(all(feature = "cache", target_os = "linux"))]
        let streamed = source.gguf_windows().is_some();
        #[cfg(not(all(feature = "cache", target_os = "linux")))]
        let streamed = false;
        // Both output bands already live until the caller consumes them.
        // Price the pack and stripe, not another copy of the borrowed F32
        // inputs. Keep their combined payload within one 2 MiB plane.
        #[cfg(target_arch = "x86_64")]
        let pair = rows == 16
            && inputs.len() == 32
            && inputs
                .iter()
                .all(|x| x.len() <= PLANE_WORDS * size_of::<f32>() / 32 / quantization::PAIR_BYTES)
            && quantization::vnni();
        #[cfg(not(target_arch = "x86_64"))]
        let pair = false;
        if (1..=MAX_ROWS).contains(&rows)
            && (1..=GgmlBatch::MICROBATCH_ROWS).contains(&inputs.len())
            && (streamed || pair)
        {
            let mut prompt = Self::new(source, inputs);
            prompt.prompt = Some(rows);
            return Ok(vec![project(&mut prompt, 0..inputs.len())?]);
        }
        Self::map_tiles(source, inputs, rows, project)
    }

    /// Project independent tiles on the same pool as their output stripes.
    /// Keep siblings on one tile to reuse its pack. Return in input order.
    pub fn map_tiles<T: Send>(
        source: &'a SourceWeights,
        inputs: &'a [&'a [f32]],
        rows: usize,
        project: impl Fn(&mut Self, std::ops::Range<usize>) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        if !(1..=MAX_ROWS).contains(&rows) {
            return Err(Error::Limit("GGUF projection tile size".into()));
        }
        let run = |(index, tile): (usize, &'a [&'a [f32]])| {
            let start = index * rows;
            project(&mut Self::new(source, tile), start..start + tile.len())
        };
        if inputs.len() <= rows || inputs.iter().any(|x| x.len() > PLANE_WORDS / inputs.len()) {
            return inputs.chunks(rows).enumerate().map(run).collect();
        }
        crate::runtime::record_generic_rayon();
        inputs.par_chunks(rows).enumerate().map(run).collect()
    }

    pub fn project(&mut self, batch: GgmlBatch, name: &str) -> Result<Vec<f32>> {
        self.project_suffix(batch, name, 0)
    }

    /// Crop only the output positions. Preserve the full logical reduction
    /// and reuse compatible packs from wider siblings on this same tile.
    pub fn project_suffix(
        &mut self,
        batch: GgmlBatch,
        name: &str,
        first: usize,
    ) -> Result<Vec<f32>> {
        self.project_suffix_cancellable(batch, name, first, None)
    }

    pub fn project_suffix_cancellable(
        &mut self,
        batch: GgmlBatch,
        name: &str,
        first: usize,
        _cancelled: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Vec<f32>> {
        #[cfg(all(feature = "cache", target_os = "linux"))]
        if let Some(windows) = self.source.gguf_windows() {
            let active = std::sync::atomic::AtomicBool::new(false);
            let cancelled = _cancelled.unwrap_or(&active);
            return self.source.with_gguf_projection(name, |projection| {
                if let Some(rows) = self.prompt {
                    return self.tile.project_windows::<true>(
                        windows,
                        projection,
                        batch,
                        first,
                        StripeBudget::Prompt(rows),
                        cancelled,
                    );
                }
                super::GgufInput::batch_with(windows, self.tile.inputs, batch, cancelled)
                    .project_suffix(projection, first)
            });
        }
        let cpu = SourceCpu::new(self.source);
        let scale = cpu.gguf_projection_scale(name);
        let matrix = cpu.projection(name, self.tile.input(first)?, scale.is_some())?;
        self.tile
            .matmul_region(batch, matrix, scale, first, self.prompt)
    }

    pub fn project_scaled(
        &mut self,
        batch: GgmlBatch,
        projection: &zerogravity_core::accelerator::program::GgufScaledProjection,
    ) -> Result<Vec<f32>> {
        self.project_scaled_suffix(batch, projection, 0)
    }

    pub fn project_scaled_suffix(
        &mut self,
        batch: GgmlBatch,
        projection: &zerogravity_core::accelerator::program::GgufScaledProjection,
        first: usize,
    ) -> Result<Vec<f32>> {
        let (matrix, scale) =
            scaled_projection_region(self.source, projection, self.tile.input(first)?)?;
        self.tile
            .matmul_region(batch, matrix, Some(scale), first, self.prompt)
    }
}

pub(super) fn compatible<T>(
    slot: &mut Option<(ActivationRow, T)>,
    row: ActivationRow,
    prepare: impl FnOnce() -> Result<T>,
) -> Result<&T> {
    // Release before allocating a different codec, even on error.
    if slot.as_ref().is_some_and(|(have, _)| *have != row) {
        *slot = None;
    }
    match slot {
        Some((_, pack)) => Ok(pack),
        None => Ok(&slot.insert((row, prepare()?)).1),
    }
}

// Keep the slot inseparable from the immutable inputs on both direct and
// windowed paths. Equal codecs on a different tile never imply reuse.
pub(super) struct BatchInputs<'a> {
    inputs: &'a [&'a [f32]],
    packs: Option<(ActivationRow, Vec<QuantizedActivation>)>,
    #[cfg(target_arch = "x86_64")]
    panels: quantization::PanelCache,
}

impl<'a> BatchInputs<'a> {
    pub(super) fn new(inputs: &'a [&'a [f32]]) -> Self {
        Self {
            inputs,
            packs: None,
            #[cfg(target_arch = "x86_64")]
            panels: quantization::PanelCache::default(),
        }
    }

    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub(super) fn row_count(&self) -> usize {
        self.inputs.len()
    }

    fn input(&self, index: usize) -> Result<&'a [f32]> {
        self.inputs
            .get(index)
            .copied()
            .ok_or_else(|| Error::Malformed("empty projection suffix".into()))
    }

    fn matmul_region(
        &mut self,
        batch: GgmlBatch,
        matrix: MatVecRegion<'_>,
        scale: Option<&[[u8; 4]]>,
        first: usize,
        prompt: Option<usize>,
    ) -> Result<Vec<f32>> {
        let encoding =
            activation_encoding(matrix.kind, ProjectionContract::Source, scale.is_some())?;
        // Combining output storage must not admit an oversized single band.
        let paired = prompt.is_some_and(|rows| {
            self.inputs.len() <= MAX_ROWS
                && rows <= projection_batch_rows(matrix.columns.max(matrix.rows))
        });
        let reduction = batch.projection(matrix.kind, matrix.rows, false);
        let readers = Some((matrix.kind, reduction, MAX_ROWS));
        let packed = if paired {
            self.prepare::<true>(encoding, matrix.columns, matrix.rows, first, readers)?
        } else {
            self.prepare::<false>(encoding, matrix.columns, matrix.rows, first, readers)?
        };
        let mut output = vec![0.; matrix.rows * packed.inputs.len()];
        packed.project_into::<true>(matrix, scale, &mut output, reduction)?;
        Ok(output)
    }

    pub(super) fn prepare<const PROMPT: bool>(
        &mut self,
        encoding: ActivationEncoding,
        columns: usize,
        rows: usize,
        first: usize,
        _readers: Option<(StoredTensorEncoding, GgmlBatch, usize)>,
    ) -> Result<PackedBatch<'_>> {
        let inputs = self
            .inputs
            .get(first..)
            .ok_or_else(|| Error::Malformed("GGUF projection suffix".into()))?;
        if inputs.is_empty() || rows == 0 || columns == 0 {
            return Err(Error::Malformed("GGUF projection batch geometry".into()));
        }
        let limit = projection_batch_rows(rows.max(columns));
        if limit == 0
            || inputs.len() > GgmlBatch::MICROBATCH_ROWS
            || (!PROMPT && inputs.len() > limit)
        {
            return Err(Error::Limit("GGUF projection batch size".into()));
        }
        if inputs.iter().any(|x| x.len() != columns) {
            return Err(Error::Malformed("GGUF projection batch width".into()));
        }
        // Both ranges end at the same row of this immutable tile. Drop
        // a shorter suffix before widening; only one pack set is admitted.
        let row = encoding.row(columns)?;
        if self
            .packs
            .as_ref()
            .is_some_and(|(have, packs)| *have != row || packs.len() < inputs.len())
        {
            self.packs = None;
            #[cfg(target_arch = "x86_64")]
            {
                self.panels = quantization::PanelCache::default();
            }
        }
        let packs = compatible(&mut self.packs, row, || {
            inputs
                .iter()
                .map(|input| QuantizedActivation::prepare(encoding, input))
                .collect::<Result<_>>()
        })?;
        Ok(PackedBatch {
            inputs,
            packs: &packs[packs.len() - inputs.len()..],
            #[cfg(target_arch = "x86_64")]
            panels: self.panels.select(inputs.len(), _readers),
            stride: rows,
        })
    }
}

pub(super) struct PackedBatch<'a> {
    pub(super) inputs: &'a [&'a [f32]],
    packs: &'a [QuantizedActivation],
    #[cfg(target_arch = "x86_64")]
    panels: &'a [quantization::PanelSlot],
    stride: usize,
}

/// Concurrent input tiles require a striped copy for the entire prompt.
#[cfg(any(
    test,
    all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    )
))]
#[derive(Clone, Copy)]
pub(super) enum StripeBudget {
    Tile,
    Prompt(usize),
}

#[cfg(any(
    test,
    all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    )
))]
impl StripeBudget {
    pub(super) fn reader_rows(self, width: usize, inputs: usize, striped: bool) -> usize {
        let limit = match self {
            Self::Tile => MAX_ROWS,
            Self::Prompt(limit) => limit,
        };
        let rows = limit.min(projection_batch_rows(width));
        if striped && inputs > rows {
            quantization::projection_reader_rows(rows)
        } else {
            rows
        }
    }
}

impl PackedBatch<'_> {
    // Split readers inside the window. Offsetting the destination by the
    // window start leaves the full token stride intact, even on the last tile.
    #[cfg(any(
        test,
        all(
            feature = "cache",
            any(target_os = "linux", target_os = "macos", windows)
        )
    ))]
    pub(super) fn project_window<const STRIPED: bool>(
        &self,
        matrix: MatVecRegion<'_>,
        scale: Option<&[[u8; 4]]>,
        output: &mut [f32],
        batch: GgmlBatch,
        budget: StripeBudget,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<()> {
        let rows = budget.reader_rows(matrix.columns.max(self.stride), self.inputs.len(), STRIPED);
        let project = |(i, out): (usize, &mut [f32])| {
            if cancelled.load(std::sync::atomic::Ordering::Acquire) {
                return Err(Error::State("GGUF projection cancelled".into()));
            }
            let range = i * rows..((i + 1) * rows).min(self.inputs.len());
            let tile = PackedBatch {
                inputs: &self.inputs[range.clone()],
                packs: &self.packs[range],
                #[cfg(target_arch = "x86_64")]
                panels: self.panels.get(i..=i).unwrap_or_default(),
                stride: self.stride,
            };
            tile.project_into::<STRIPED>(matrix, scale, out, batch)
        };
        // One pool entry per window, not per reader group. The last column
        // may be shorter because the caller offset the window destination.
        let words = rows * self.stride;
        if self.inputs.len() > rows && matches!(budget, StripeBudget::Prompt(_)) {
            crate::runtime::record_generic_rayon();
            output
                .par_chunks_mut(words)
                .enumerate()
                .try_for_each(project)
        } else {
            output.chunks_mut(words).enumerate().try_for_each(project)
        }
    }

    // The caller offsets the destination by the first row in this weight window.
    // The stride is the complete matrix height for Reference Q4_0 dispatch.
    fn project_into<const STRIPED: bool>(
        &self,
        matrix: MatVecRegion<'_>,
        scale: Option<&[[u8; 4]]>,
        output: &mut [f32],
        batch: GgmlBatch,
    ) -> Result<()> {
        let row_bytes = checked_row_bytes(matrix)?;
        self.project_dots::<STRIPED>(matrix, scale, output, batch, row_bytes)?;
        output.chunks_mut(self.stride).try_for_each(|col| {
            finish_projection(matrix.tensor_name, scale, &mut col[..matrix.rows])
        })
    }

    fn project_dots<const STRIPED: bool>(
        &self,
        matrix: MatVecRegion<'_>,
        scale: Option<&[[u8; 4]]>,
        output: &mut [f32],
        batch: GgmlBatch,
        row_bytes: usize,
    ) -> Result<()> {
        // Select once per window. Short tails keep the narrower dots,
        // including the single-row fallback for Q8 extremes without VNNI.
        #[cfg(target_arch = "x86_64")]
        let local = quantization::PanelSlot::new();
        #[cfg(target_arch = "x86_64")]
        let (panel, full, pairs, wide, narrow, paired, wide_len, tiled) = {
            use super::{
                QuantScheme::{Q1_0, Q4K, Q5K, Q8_0},
                StoredTensorEncoding::Quantized,
            };
            // A ragged prompt can still share its complete matrix bands.
            // The same weight stripe feeds the remaining vector readers.
            let panel = if STRIPED {
                self.panels
                    .first()
                    .unwrap_or(&local)
                    .get_or_init(|| quantization::matrix_panel(matrix.kind, self.packs, batch))
                    .as_ref()
            } else {
                None
            };
            let full = if STRIPED && panel.is_none() {
                self.packs
                    .first_chunk()
                    .and_then(|p| quantization::grid32_dot(matrix.kind, p, batch))
            } else {
                None
            };
            let covered = panel.map_or(usize::from(full.is_some()) * 32, |p| p.inputs());
            let mut groups = self.packs[covered..].as_chunks::<16>().0.iter();
            let pairs: [_; MAX_ROWS / 16] = std::array::from_fn(|_| {
                if !STRIPED || (scale.is_some() && matches!(matrix.kind, Quantized(Q1_0 | Q8_0))) {
                    return None;
                }
                groups
                    .next()
                    .and_then(|p| quantization::sixteen_dot(matrix.kind, p, batch))
            });
            let paired = covered + pairs.iter().take_while(|d| d.is_some()).count() * 16;
            // Grid readers borrow the original packs, including routed groups
            // without space for striped copies. Affine K stages only metadata.
            let groups = if STRIPED
                || matches!(matrix.kind, Quantized(Q4K | Q5K))
                || quantization::is_grid(matrix.kind)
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
                    quantization::four_dot(matrix.kind, self.stride, inputs, packs, batch)
                })
            });
            let tiled = wide_len + narrow.iter().take_while(|d| d.is_some()).count() * 4;
            (panel, full, pairs, wide, narrow, paired, wide_len, tiled)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let tiled = 0;
        let singles: Vec<_> = self.inputs[tiled..]
            .iter()
            .zip(&self.packs[tiled..])
            .map(|(x, pack)| quantization::row_dot(matrix.kind, self.stride, x, pack, batch))
            .collect();

        project_stripes(
            matrix.packed_weights,
            row_bytes,
            matrix.rows,
            output,
            self.stride,
            |cols, rows, start| {
                #[cfg(target_arch = "x86_64")]
                {
                    if let Some(panel) = panel {
                        panel.project(matrix.kind, &mut cols[..paired], rows, row_bytes, start);
                    } else if full.is_some() {
                        project_tiles(std::slice::from_ref(&full), cols, rows, row_bytes, start);
                    } else {
                        project_tiles(&pairs, &mut cols[..paired], rows, row_bytes, start);
                    }
                    if paired == cols.len() {
                        return Ok(());
                    }
                    project_tiles(&wide, &mut cols[paired..wide_len], rows, row_bytes, start);
                    project_tiles(&narrow, &mut cols[wide_len..tiled], rows, row_bytes, start);
                }
                for (dot, col) in singles.iter().zip(&mut cols[tiled..]) {
                    for (out, row) in col[start..].iter_mut().zip(rows.chunks_exact(row_bytes)) {
                        *out = dot(row);
                    }
                }
                Ok(())
            },
        )
    }
}

/// Split disjoint output rows across workers, not the prompt. Each stripe
/// reuses its weight bytes across all inputs, independent of dot profile.
pub(crate) fn project_stripes(
    weights: &[u8],
    row_bytes: usize,
    rows: usize,
    output: &mut [f32],
    stride: usize,
    project: impl Fn(&mut [&mut [f32]], &[u8], usize) -> Result<()> + Sync,
) -> Result<()> {
    let count = output.len().div_ceil(stride);
    debug_assert!((1..=MAX_ROWS).contains(&count));
    let mut columns = output.chunks_mut(stride);
    let columns: [_; MAX_ROWS] =
        std::array::from_fn(|_| columns.next().map(|c| &mut c[..rows]).unwrap_or_default());
    // Only the final stripe may leave a partial eight-channel panel.
    let stripe = (32 * 1024 / row_bytes)
        .clamp(8, 128)
        .next_multiple_of(8)
        .min(rows);
    crate::runtime::record_generic_rayon();
    rayon::iter::split((columns, weights), |(mut cols, weights)| {
        let mid = (cols[0].len() / 2) & !7;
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
    .try_for_each(|(mut cols, weights)| {
        for (band, rows) in weights.chunks(stripe * row_bytes).enumerate() {
            project(&mut cols[..count], rows, band * stripe)?;
        }
        Ok(())
    })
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
