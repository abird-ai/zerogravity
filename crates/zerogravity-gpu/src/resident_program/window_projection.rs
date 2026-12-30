//! Authenticated source projections and private resident state. No model
//! policy, persistent weight cache or logical publication authority.
mod gather;
mod kv;
mod ordered;
mod physical;
mod pool;
mod recurrent;
mod rotary;
mod swiglu;
mod tile;
use super::{arg, grid, threads};
use crate::resident_leases::{ResidentPhysical, ResidentService, ResidentSource};
use cubecl::{CubeElement, bytes::Bytes};
use std::{
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use zerogravity_artifacts::{
    artifact::TensorInfo,
    source_weights::{
        VerifiedMatrix, VerifiedProjection, VerifiedTensorSource, WindowProjector,
        WindowStateImport,
    },
};
use zerogravity_core::{
    Error, Result,
    accelerator::{MatVecRegion, program::MatrixAxes},
    device_events::{BufferRole, DeviceAccess},
    encoding::{ScalarDType, StoredTensorEncoding},
    resource_arbiter::{AllocationClass, AllocationRequest, PhysicalDeviceKey, ResourceOwner},
};

type TileVisitor<'a> = dyn FnMut(Range<usize>, &[u8]) -> Result<()> + 'a;

#[derive(Clone, Copy)]
enum Weight<'a> {
    Gguf(&'a VerifiedProjection),
    Original(&'a VerifiedMatrix),
}

/// The same issuer, layout and tile bounds for standalone and chained dots.
#[derive(Clone, Copy)]
struct Matrix<'a> {
    weight: Weight<'a>,
    tensor: &'a TensorInfo,
    columns: usize,
    rows: usize,
    tile: usize,
}

impl<'a> Matrix<'a> {
    fn gguf(source: &VerifiedTensorSource, weight: &'a VerifiedProjection) -> Result<Self> {
        let rows = weight.rows();
        let tile = weight.tile_rows(source)?.min(rows);
        if weight.has_scale() {
            return Err(Error::Unsupported("HIP window post-dot scales".into()));
        }
        if weight.tensor().kind
            == StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4_0)
            && (!rows.is_multiple_of(8) || !tile.is_multiple_of(8))
        {
            return Err(Error::Unsupported(
                "HIP window Q4_0 needs aligned full and tile rows".into(),
            ));
        }
        Ok(Self {
            weight: Weight::Gguf(weight),
            tensor: weight.tensor(),
            columns: weight.columns(),
            rows,
            tile,
        })
    }

    fn original(source: &VerifiedTensorSource, weight: &'a VerifiedMatrix) -> Result<Self> {
        source.require_matrix_binding(weight)?;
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
        Ok(Self {
            weight: Weight::Original(weight),
            tensor: weight.tensor(),
            columns: weight.columns(),
            rows: weight.rows(),
            tile: weight.tile_rows(
                (16 * source.staging_chunk_bytes()).min(4 << 20),
                weight.rows(),
            ),
        })
    }

    fn visit(
        self,
        source: &VerifiedTensorSource,
        cancelled: &AtomicBool,
        visit: &mut TileVisitor<'_>,
    ) -> Result<()> {
        match self.weight {
            Weight::Gguf(p) => p.visit_tiles(source, cancelled, |span, window| {
                visit(span, window.operands().0)
            }),
            Weight::Original(m) => m.visit_tiles(source, self.tile, Some(cancelled), |span, w| {
                visit(span, w.as_slice())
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
    pub fn attach(
        physical: &Arc<ResidentPhysical>,
        source: &VerifiedTensorSource,
        owner: ResourceOwner,
        device_bytes: usize,
    ) -> Result<Self> {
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
        Ok(Self {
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
        })
    }

    pub fn shutdown(self) -> Result<()> {
        self.service.cleanup_and_close_model()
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
        if columns > u32::MAX as usize / (16 * 4) {
            return Err(Error::Limit("window projection input width".into()));
        }
        let count = inputs.len() / columns;
        let len = rows
            .checked_mul(count)
            .filter(|&n| n <= 8 << 20)
            .ok_or_else(|| Error::Limit("window projection result".into()))?;
        let mut output = vec![0.; len];
        visit(&mut |span, bytes| {
            let matrix = MatVecRegion {
                source_identity: self.source.source_identity(),
                tensor_name: &tensor.name,
                kind: tensor.kind,
                columns,
                rows: span.len(),
                packed_weights: bytes,
                activation: &inputs[..columns],
            };
            // Whole independent rows, including an unpadded expert tail.
            let mut start = 0;
            while start < count {
                active(cancelled)?;
                let n = (count - start).min(16);
                let x = &inputs[start * columns..(start + n) * columns];
                let readout = futures_lite::future::block_on(self.tile(matrix, x, n, cancelled))?;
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
        let window = self
            .source
            .read_complete_parameter(weight, Some(cancelled))?;
        if tensor.kind == StoredTensorEncoding::Scalar(ScalarDType::F32) {
            return self.project_f32_vector(window.as_slice(), inputs, cancelled);
        }
        self.project(tensor, weight.elements(), 1, inputs, cancelled, |visit| {
            visit(0..1, window.as_slice())
        })
    }
    fn try_swiglu_gguf(
        &self,
        gate: &VerifiedProjection,
        up: Option<&VerifiedProjection>,
        down: &VerifiedProjection,
        input: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Option<Vec<f32>>> {
        self.try_swiglu(
            Matrix::gguf(&self.source, gate)?,
            up.map(|p| Matrix::gguf(&self.source, p)).transpose()?,
            Matrix::gguf(&self.source, down)?,
            input,
            cancelled,
        )
    }
    fn try_swiglu_original(
        &self,
        gate: &VerifiedMatrix,
        up: Option<&VerifiedMatrix>,
        down: &VerifiedMatrix,
        input: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Option<Vec<f32>>> {
        self.try_swiglu(
            Matrix::original(&self.source, gate)?,
            up.map(|m| Matrix::original(&self.source, m)).transpose()?,
            Matrix::original(&self.source, down)?,
            input,
            cancelled,
        )
    }
    fn project_gguf(
        &self,
        weight: &VerifiedProjection,
        inputs: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Vec<f32>> {
        self.project_matrix(Matrix::gguf(&self.source, weight)?, inputs, cancelled)
    }
    fn project_original(
        &self,
        weight: &VerifiedMatrix,
        inputs: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Vec<f32>> {
        self.project_matrix(Matrix::original(&self.source, weight)?, inputs, cancelled)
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
