//! Authenticated source projections and private resident state. No model
//! policy or logical publication authority. Immutable weights belong to the model.
mod gather;
mod kv;
mod mix;
mod ordered;
mod physical;
mod pool;
mod recurrent;
mod rotary;
mod swiglu;
mod tile;
mod weights;
use super::{arg, grid, threads};
use crate::hip::half_rows::HalfLayout;
use crate::resident_leases::{ResidentPhysical, ResidentService, ResidentSource};
use cubecl::{CubeElement, bytes::Bytes};
use std::{
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use weights::{Pages, Weights};
use zerogravity_artifacts::{
    artifact::TensorInfo,
    source_weights::{
        VerifiedMatrix, VerifiedProjection, VerifiedTensorSource, WindowMatrix as Weight,
        WindowMix, WindowModel, WindowProjector, WindowRankedSum, WindowStateImport, WindowSwiGlu,
    },
};
use zerogravity_core::{
    Error, Result,
    accelerator::{MatVecRegion, program::MatrixAxes},
    device_events::{BufferRole, DeviceAccess},
    encoding::{ScalarDType, StoredTensorEncoding},
    resource_arbiter::{AllocationClass, AllocationRequest, PhysicalDeviceKey, ResourceOwner},
};

#[derive(Clone, Copy)]
enum Operand<'a> {
    Window(&'a [u8]),
    Resident(&'a Pages, usize),
}

type TileVisitor<'a> = dyn FnMut(Range<usize>, Operand<'_>) -> Result<()> + 'a;

const MAX_INPUT_ROWS: usize = crate::quantization::activation_fused::MAX_PACKED_ROWS;

/// The same issuer, layout and tile bounds for standalone and chained dots.
#[derive(Clone, Copy)]
struct Matrix<'a> {
    weight: Weight<'a>,
    tensor: &'a TensorInfo,
    columns: usize,
    rows: usize,
    tile: usize,
    pages: Option<&'a Pages>,
    matrix: &'a VerifiedMatrix,
}

impl<'a> Matrix<'a> {
    fn gguf(p: &'a HipWindowProjector, weight: &'a VerifiedProjection) -> Result<Self> {
        let tile = weight.tile_rows(&p.source)?.min(weight.rows());
        let matrix = Self::bind(p, Weight::Gguf(weight), weight.unscaled_matrix()?, tile)?;
        if weight.tensor().kind
            == StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4_0)
            && (!matrix.rows.is_multiple_of(8) || !matrix.tile.is_multiple_of(8))
        {
            return Err(Error::Unsupported(
                "HIP window Q4_0 needs aligned full and tile rows".into(),
            ));
        }
        Ok(matrix)
    }

    fn original(p: &'a HipWindowProjector, weight: &'a VerifiedMatrix) -> Result<Self> {
        let source = &p.source;
        if source.gguf_architecture().is_some()
            || weight.axes() != MatrixAxes::OutputInput
            || !matches!(
                weight.tensor().kind,
                StoredTensorEncoding::Scalar(
                    ScalarDType::Bf16 | ScalarDType::F16 | ScalarDType::F32
                )
            )
        {
            return Err(Error::Unsupported(
                "HIP window original matrix layout".into(),
            ));
        }
        let tile = weight.tile_rows(source.projection_tile_bytes(), weight.rows());
        Self::bind(p, Weight::Original(weight), weight, tile)
    }

    fn bind(
        p: &'a HipWindowProjector,
        weight: Weight<'a>,
        matrix: &'a VerifiedMatrix,
        mut tile: usize,
    ) -> Result<Self> {
        let pages = p.weights.projection(&p.source, matrix)?;
        let rows = matrix.rows();
        if let Some(pages) = pages {
            let first = matrix.first_row();
            let (page, _) = pages.packed(first)?;
            // At a full tile, at most 16 MiB each for output and packed row status.
            // The cap and resident Q4_0 pages both preserve eight-row groups.
            let wide = rows.min(page.len()).min(32 * 1024);
            tile = tile.min(wide);
            if tile < wide && p.fits_resident_tile(matrix, wide)? {
                tile = wide;
            }
            if pages.half == HalfLayout::Bands {
                tile -= tile % HalfLayout::CHANNELS;
                if tile == 0
                    || !first.is_multiple_of(HalfLayout::CHANNELS)
                    || !rows.is_multiple_of(HalfLayout::CHANNELS)
                {
                    return Err(Error::State("resident half tile alignment".into()));
                }
            }
            // A full tile promises SwiGLU one contiguous view, even for an expert.
            if tile == rows {
                tile = tile.min(page.end - first);
            }
        }
        Ok(Self {
            weight,
            pages,
            matrix,
            tensor: matrix.tensor(),
            columns: matrix.columns(),
            rows,
            tile,
        })
    }

    fn visit(
        self,
        source: &VerifiedTensorSource,
        cancelled: &AtomicBool,
        visit: &mut TileVisitor<'_>,
    ) -> Result<()> {
        if let Some(pages) = self.pages {
            let mut first = 0;
            while first < self.rows {
                active(cancelled)?;
                let absolute = self.matrix.first_row() + first;
                let (page, _) = pages.packed(absolute)?;
                let end = first + self.tile.min(self.rows - first).min(page.end - absolute);
                visit(first..end, Operand::Resident(pages, absolute))?;
                first = end;
            }
            source.require_current_matrix(self.matrix)?;
            return active(cancelled);
        }
        match self.weight {
            Weight::Gguf(p) => p.visit_tiles(source, cancelled, |span, window| {
                visit(span, Operand::Window(window.operands().0))
            }),
            Weight::Original(m) => m.visit_tiles(source, self.tile, Some(cancelled), |span, w| {
                visit(span, Operand::Window(w.as_slice()))
            }),
        }
    }
}

/// Bounded HIP offload. The caller owns the state selector and session root.
pub struct HipWindowProjector {
    #[cfg(all(test, feature = "hardware-abort-probe"))]
    pub(crate) interrupt_after_launch: AtomicBool,
    #[cfg(all(test, feature = "hardware-abort-probe"))]
    pub(crate) interrupt_swiglu: AtomicBool,
    #[cfg(all(test, feature = "hardware-abort-probe"))]
    pub(crate) cancel_swiglu: AtomicBool,
    #[cfg(all(test, feature = "hardware-abort-probe"))]
    pub(crate) interrupt_recurrence: AtomicBool,
    #[cfg(all(test, feature = "hardware-abort-probe"))]
    pub(crate) reject_readback: AtomicBool,
    #[cfg(all(test, feature = "hardware-abort-probe"))]
    pub(crate) cancel_pool: AtomicBool,
    #[cfg(all(test, feature = "hardware-abort-probe"))]
    pub(crate) interrupt_pool: AtomicBool,
    #[cfg(all(test, feature = "hardware-abort-probe"))]
    pub(crate) interrupt_kv: AtomicBool,
    #[cfg(all(test, feature = "hardware-abort-probe"))]
    pub(crate) interrupt_convolution: AtomicBool,
    #[cfg(all(test, feature = "hardware-abort-probe"))]
    pub(crate) cancel_recurrence: AtomicBool,
    weights: Weights,
    service: Arc<ResidentService>,
    source: VerifiedTensorSource,
}

fn active(cancelled: &AtomicBool) -> Result<()> {
    if cancelled.load(Ordering::Acquire) {
        return Err(Error::State("window projection cancelled".into()));
    }
    Ok(())
}

impl HipWindowProjector {
    /// Scratch protected beside all session banks for one active window turn.
    pub const TURN_BYTES: usize = 32 << 20;
    /// One traversal tile per turn. Streamed placements also need room for
    /// weight windows; concurrent peers retain the shorter fairness quantum.
    pub fn prefill_rows(&self, active: usize) -> usize {
        if active > 1 {
            8
        } else if self.weights.streamed != 0 {
            32
        } else {
            MAX_INPUT_ROWS
        }
    }

    pub fn attach(
        physical: &Arc<ResidentPhysical>,
        model: &impl WindowModel,
        owner: ResourceOwner,
        device_bytes: usize,
        cancelled: &AtomicBool,
        probe: impl FnOnce(&HipWindowProjector) -> Result<usize>,
    ) -> Result<Self> {
        active(cancelled)?;
        let source = model.weight_source();
        source.require_process_host_workspace(source.workspace_limit_bytes()?)?;
        physical.require_unscoped_hip()?;
        if !crate::hip::gfx1151_wave32(physical.client(), 128) {
            return Err(Error::Unsupported(
                "window projection requires gfx1151 wave32".into(),
            ));
        }
        super::ResidentProgram::ensure_capability(physical.client())?;
        // Legacy HIP compilation, dispatch metadata and binding storage; not
        // the separately admitted native library context or transfer windows.
        let runtime = Box::new(source.reserve_backend_workspace(512 << 20)?);
        let service = physical.attach_model(
            ResidentSource::WindowWorkspace(runtime),
            owner,
            device_bytes,
        )?;
        let mut projector = Self {
            weights: Weights::default(),
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            interrupt_after_launch: AtomicBool::new(false),
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            interrupt_swiglu: AtomicBool::new(false),
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            cancel_swiglu: AtomicBool::new(false),
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            interrupt_recurrence: AtomicBool::new(false),
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            reject_readback: AtomicBool::new(false),
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            cancel_pool: AtomicBool::new(false),
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            interrupt_pool: AtomicBool::new(false),
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            interrupt_kv: AtomicBool::new(false),
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            interrupt_convolution: AtomicBool::new(false),
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            cancel_recurrence: AtomicBool::new(false),
            service,
            source: source.clone(),
        };
        match Weights::prepare(&projector, model, probe, cancelled) {
            Ok(weights) => {
                projector.weights = weights;
                Ok(projector)
            }
            Err(e) => match projector.shutdown() {
                Ok(()) => Err(e),
                Err(retire) => Err(Error::State(format!(
                    "HIP placement: {e}; retirement: {retire}"
                ))),
            },
        }
    }

    pub fn resident_weight_bytes(&self) -> usize {
        self.weights.resident
    }
    pub fn streamed_weight_bytes(&self) -> usize {
        self.weights.streamed
    }
    pub fn resident_bytes(&self) -> Result<usize> {
        self.service.resident_bytes()
    }

    #[cfg(all(test, feature = "qualification"))]
    pub(crate) fn uploaded_bytes(&self) -> u64 {
        self.service.uploaded_value_bytes()
    }

    pub fn shutdown(self) -> Result<()> {
        drop(self.weights);
        self.service.cleanup_and_close_model()
    }

    fn fits_resident_tile(&self, matrix: &VerifiedMatrix, rows: usize) -> Result<bool> {
        let columns = matrix.columns();
        let plan = match tile::Plan::new(
            self.service.client(),
            matrix.tensor().kind,
            columns,
            rows,
            MAX_INPUT_ROWS,
            true,
        ) {
            Ok(plan) => plan,
            Err(Error::Limit(_)) => return Ok(false),
            Err(e) => return Err(e),
        };
        // Input plus scratch also bounds standalone transfer: no weight upload,
        // just input, output and both status planes. Actual flights admit again.
        let fresh = 4 * MAX_INPUT_ROWS * columns + plan.scratch;
        if fresh > self.service.remaining_capacity()? {
            return Ok(false);
        }
        match self.staging(fresh) {
            Ok(_) => Ok(true),
            Err(Error::Resource(_) | Error::Limit(_)) => Ok(false),
            Err(e) => Err(e),
        }
    }

    fn project_matrix(
        &self,
        matrix: Matrix<'_>,
        inputs: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Vec<f32>> {
        self.project(
            matrix.tensor,
            matrix.columns,
            matrix.rows,
            inputs,
            cancelled,
            |visit| matrix.visit(&self.source, cancelled, visit),
        )
    }

    // Output allocation is paid by the caller's operator lease. The authenticated
    // visitor alone supplies bytes and absolute output positions, also for a
    // selected expert with a nonzero offset within its original rank-three tensor.
    fn project(
        &self,
        tensor: &TensorInfo,
        columns: usize,
        rows: usize,
        inputs: &[f32],
        cancelled: &AtomicBool,
        visit: impl FnOnce(&mut TileVisitor<'_>) -> Result<()>,
    ) -> Result<Vec<f32>> {
        active(cancelled)?;
        self.service.ensure_usable()?;
        if columns == 0
            || rows == 0
            || inputs.is_empty()
            || !inputs.len().is_multiple_of(columns)
            || inputs.iter().any(|x| !x.is_finite())
            || self.service.client().is_capturing()
        {
            return Err(Error::Malformed(
                "window projection activation, shape or capture".into(),
            ));
        }
        if columns > u32::MAX as usize / (MAX_INPUT_ROWS * 4) {
            return Err(Error::Limit("window projection input width".into()));
        }
        let count = inputs.len() / columns;
        let len = rows
            .checked_mul(count)
            .filter(|&n| n <= 8 << 20)
            .ok_or_else(|| Error::Limit("window projection result".into()))?;
        let mut output = vec![0.; len];
        visit(&mut |span, data| {
            // Whole independent rows, including an unpadded expert tail.
            let mut start = 0;
            while start < count {
                active(cancelled)?;
                let n = (count - start).min(MAX_INPUT_ROWS);
                let x = &inputs[start * columns..(start + n) * columns];
                let plan = tile::Plan::new(
                    self.service.client(),
                    tensor.kind,
                    columns,
                    span.len(),
                    n,
                    matches!(data, Operand::Resident(..)),
                )?;
                let readout = futures_lite::future::block_on(self.tile(
                    plan,
                    &tensor.name,
                    data,
                    x,
                    cancelled,
                ))?;
                for (dst, src) in output[start * rows..]
                    .chunks_exact_mut(rows)
                    .zip(readout.values.chunks_exact(span.len() * 4))
                {
                    for (y, word) in dst[span.clone()].iter_mut().zip(src.as_chunks::<4>().0) {
                        *y = f32::from_le_bytes(*word);
                    }
                }
                start += n;
            }
            Ok(())
        })?;
        active(cancelled)?;
        Ok(output)
    }
}

impl WindowProjector for HipWindowProjector {
    fn prompt_rows(&self) -> usize {
        if self.weights.streamed == 0 {
            MAX_INPUT_ROWS
        } else {
            1
        }
    }

    fn try_mix(
        &self,
        op: WindowMix<'_>,
        cancelled: &AtomicBool,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        self.mix_rows(op, cancelled)
    }

    fn gather(
        &self,
        batch: zerogravity_artifacts::source_weights::VerifiedGather<'_>,
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        self.gather_rows(batch, output, cancelled)
    }
    fn ngram(
        &self,
        batch: zerogravity_core::accelerator::NgramRows<'_>,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        self.ngram_rows(batch, cancelled)
    }
    fn transform(
        &self,
        op: zerogravity_core::accelerator::WindowTransform<'_>,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        self.transform_rows(op, cancelled)
    }
    fn pool_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        shape: zerogravity_core::accelerator::PoolGeometry,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::PoolBank + '_>> {
        pool::open(self, base, shape, None, cancelled)
    }
    fn kv_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        shape: zerogravity_core::accelerator::KvBankGeometry,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::KvBank + '_>> {
        kv::open(self, base, shape, None, cancelled)
    }
    fn conv_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        channels: usize,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::ConvBank + '_>> {
        recurrent::Bank::open_conv(self, base, channels, None, cancelled)
    }
    fn gdn_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        geometry: zerogravity_core::accelerator::GdnBankGeometry,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::GdnBank + '_>> {
        recurrent::Bank::open(self, base, geometry, None, cancelled)
    }
    fn source(&self) -> &VerifiedTensorSource {
        &self.source
    }
    fn physical_key(&self) -> Result<PhysicalDeviceKey> {
        self.service.ensure_usable()?;
        Ok(self.service.physical_key())
    }
    fn check_publication(&self) -> Result<()> {
        self.service.check_publication()
    }
    fn project_parameter(
        &self,
        weight: &zerogravity_artifacts::source_weights::VerifiedParameter,
        inputs: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Vec<f32>> {
        let tensor = weight.tensor();
        if self.source.gguf_architecture().is_none()
            || tensor.shape.len() != 1
            || !matches!(
                tensor.kind,
                StoredTensorEncoding::Scalar(
                    ScalarDType::F32 | ScalarDType::Bf16 | ScalarDType::F16
                )
            )
        {
            return Err(Error::Unsupported("HIP window scalar vector layout".into()));
        }
        active(cancelled)?;
        let resident = self.weights.vector(&self.source, weight)?;
        let window;
        let data = if let Some(pages) = resident {
            Operand::Resident(pages, 0)
        } else {
            window = self
                .source
                .read_complete_parameter(weight, Some(cancelled))?;
            Operand::Window(window.as_slice())
        };
        let result = if tensor.kind == StoredTensorEncoding::Scalar(ScalarDType::F32) {
            self.project_f32_vector(data, inputs, cancelled)?
        } else {
            self.project(tensor, weight.elements(), 1, inputs, cancelled, |visit| {
                visit(0..1, data)
            })?
        };
        if resident.is_some() {
            self.source.require_current_parameter(weight)?;
        }
        Ok(result)
    }
    fn try_swiglu_batch(
        &self,
        jobs: &[WindowSwiGlu<'_>],
        cancelled: &AtomicBool,
    ) -> Result<Option<Vec<Vec<f32>>>> {
        self.swiglu_chains(jobs, None, cancelled)
    }
    fn ranked_rows(&self, ranks: usize) -> usize {
        // Streamed embeddings do not participate in the expert flight.
        if !self.weights.streamed_experts {
            MAX_INPUT_ROWS.checked_div(ranks).unwrap_or(0)
        } else {
            0
        }
    }
    fn try_swiglu_ranked(
        &self,
        jobs: &[WindowSwiGlu<'_>],
        sum: WindowRankedSum<'_>,
        cancelled: &AtomicBool,
    ) -> Result<Option<Vec<f32>>> {
        Ok(self
            .swiglu_chains(jobs, Some(sum), cancelled)?
            .map(|mut rows| rows.remove(0)))
    }
    fn try_swiglu_gguf(
        &self,
        gate: &VerifiedProjection,
        up: Option<&VerifiedProjection>,
        down: &VerifiedProjection,
        input: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Option<Vec<f32>>> {
        let job = WindowSwiGlu::Gguf {
            gate,
            up,
            down,
            input,
        };
        Ok(self
            .swiglu_chains(&[job], None, cancelled)?
            .map(|mut v| v.remove(0)))
    }
    fn try_swiglu_original(
        &self,
        gate: &VerifiedMatrix,
        up: Option<&VerifiedMatrix>,
        down: &VerifiedMatrix,
        input: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Option<Vec<f32>>> {
        let job = WindowSwiGlu::Original {
            gate,
            up,
            down,
            input,
        };
        Ok(self
            .swiglu_chains(&[job], None, cancelled)?
            .map(|mut v| v.remove(0)))
    }
    fn project_gguf(
        &self,
        weight: &VerifiedProjection,
        inputs: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Vec<f32>> {
        self.project_matrix(Matrix::gguf(self, weight)?, inputs, cancelled)
    }
    fn project_original(
        &self,
        weight: &VerifiedMatrix,
        inputs: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Vec<f32>> {
        self.project_matrix(Matrix::original(self, weight)?, inputs, cancelled)
    }
}

impl WindowStateImport for HipWindowProjector {
    fn import_pool_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        shape: zerogravity_core::accelerator::PoolGeometry,
        seed: (&[f32], &[f32]),
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::PoolBank + '_>> {
        pool::open(self, base, shape, Some(seed), cancelled)
    }
    fn import_kv_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        shape: zerogravity_core::accelerator::KvBankGeometry,
        seed: (&[f32], &[f32]),
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::KvBank + '_>> {
        kv::open(self, base, shape, Some(seed), cancelled)
    }
    fn import_conv_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        channels: usize,
        seed: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::ConvBank + '_>> {
        recurrent::Bank::open_conv(self, base, channels, Some(seed), cancelled)
    }
    fn import_gdn_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        geometry: zerogravity_core::accelerator::GdnBankGeometry,
        seed: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::GdnBank + '_>> {
        recurrent::Bank::open(self, base, geometry, Some(seed), cancelled)
    }
}

struct Readout {
    values: Bytes,
    _host: Arc<zerogravity_artifacts::source_weights::WindowWorkspace>,
}

impl Readout {
    fn copy_to(&self, output: &mut [f32]) {
        debug_assert_eq!(self.values.len(), size_of_val(output));
        for (value, &word) in output.iter_mut().zip(self.values.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(word);
        }
    }
}
