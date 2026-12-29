//! Authenticated source projections and private resident state. No model
//! policy, persistent weight cache or logical publication authority.
mod gather;
mod kv;
mod ordered;
mod physical;
mod pool;
mod recurrent;
mod rotary;
use super::{arg, grid, threads};
use crate::{
    hip::{half_rows::HalfRows, packed_rows::PackedRows},
    host_descriptor::StaticSource,
    quantization::{
        activation::{ActivationLayout, PARAMETER_WORDS},
        activation_fused::{BlockBindings, PreparedBlocks},
    },
    resident_leases::{ResidentPhysical, ResidentService, ResidentSource},
};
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
    source_weights::{VerifiedMatrix, VerifiedProjection, VerifiedTensorSource, WindowProjector},
};
use zerogravity_core::{
    Error, Result,
    accelerator::{MatVecRegion, program::MatrixAxes},
    device_events::{BufferRole, DeviceAccess},
    encoding::{ScalarDType, StoredTensorEncoding},
    resource_arbiter::{AllocationClass, AllocationRequest, PhysicalDeviceKey, ResourceOwner},
};

type TileVisitor<'a> = dyn FnMut(Range<usize>, &[u8]) -> Result<()> + 'a;

/// Bounded HIP offload. The caller owns the state selector and session root.
pub struct HipWindowProjector {
    #[cfg(all(test, feature = "hardware-abort-probe"))]
    pub(crate) interrupt_after_launch: AtomicBool,
    #[cfg(all(test, feature = "hardware-abort-probe"))]
    pub(crate) interrupt_recurrence: AtomicBool,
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
            interrupt_recurrence: AtomicBool::new(false),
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
            // Use only admitted physical pack widths; no padding or cross-request rows.
            let mut start = 0;
            while start < count {
                active(cancelled)?;
                let n = 1usize << (count - start).min(16).ilog2();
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
        pool::open(self, base, shape, cancelled)
    }
    fn kv_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        shape: zerogravity_core::accelerator::KvBankGeometry,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::KvBank + '_>> {
        kv::open(self, base, shape, cancelled)
    }
    fn conv_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        channels: usize,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::ConvBank + '_>> {
        recurrent::Bank::open_conv(self, base, channels, cancelled)
    }
    fn gdn_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        geometry: zerogravity_core::accelerator::GdnBankGeometry,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::GdnBank + '_>> {
        recurrent::Bank::open(self, base, geometry, cancelled)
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
    fn project_gguf(
        &self,
        weight: &VerifiedProjection,
        inputs: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Vec<f32>> {
        weight.require_binding(&self.source)?;
        if weight.has_scale() {
            return Err(Error::Unsupported("HIP window post-dot scales".into()));
        }
        if weight.tensor().kind
            == StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4_0)
            && (!weight.rows().is_multiple_of(8)
                || !weight
                    .tile_rows(&self.source)?
                    .min(weight.rows())
                    .is_multiple_of(8))
        {
            return Err(Error::Unsupported(
                "HIP window Q4_0 needs aligned full and tile rows".into(),
            ));
        }
        self.project(
            weight.tensor(),
            weight.columns(),
            weight.rows(),
            inputs,
            cancelled,
            |visit| {
                weight.visit_tiles(&self.source, cancelled, |span, window| {
                    visit(span, window.operands().0)
                })
            },
        )
    }
    fn project_original(
        &self,
        weight: &VerifiedMatrix,
        inputs: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Vec<f32>> {
        self.source.require_matrix_binding(weight)?;
        if self.source.gguf_architecture().is_some()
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
        let tile = weight.tile_rows(
            (16 * self.source.staging_chunk_bytes()).min(4 << 20),
            weight.rows(),
        );
        self.project(
            weight.tensor(),
            weight.columns(),
            weight.rows(),
            inputs,
            cancelled,
            |visit| {
                weight.visit_tiles(&self.source, tile, Some(cancelled), |span, window| {
                    visit(span, window.as_slice())
                })
            },
        )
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

impl HipWindowProjector {
    async fn tile(
        &self,
        matrix: MatVecRegion<'_>,
        x: &[f32],
        n: usize,
        cancelled: &AtomicBool,
    ) -> Result<Readout> {
        use StoredTensorEncoding::{Quantized, Scalar};
        let service = &self.service;
        let client = service.client();
        let cols = matrix.columns;
        let rows = matrix.rows;
        let len = rows
            .checked_mul(n)
            .filter(|&words| words <= u32::MAX as usize / 4)
            .ok_or_else(|| Error::Limit("window tile output size".into()))?;
        let limits = client.properties();
        if matrix.packed_weights.len() > u32::MAX as usize
            || rows.div_ceil(16) > limits.hardware.max_cube_count.0 as usize
            || n > limits.hardware.max_cube_count.1 as usize
        {
            return Err(Error::Limit("HIP window source extent or grid".into()));
        }
        let (layout, factor_bytes) = match matrix.kind {
            Quantized(_) => {
                let l = ActivationLayout::new(matrix.kind, cols, rows)?;
                if l.blocks * n > limits.hardware.max_cube_count.0 as usize {
                    return Err(Error::Limit("HIP window activation grid".into()));
                }
                let factors = l.weight_count * 4 + if l.with_bias { l.weight_count * 4 } else { 4 };
                (Some(l), factors)
            }
            Scalar(ScalarDType::F32 | ScalarDType::Bf16 | ScalarDType::F16) => (None, 0),
            _ => return Err(Error::Unsupported("HIP window projection encoding".into())),
        };
        // Fixed metadata, original host copies, factor conversion, bounce storage
        // and readback. The authenticated input window is independently charged.
        let input_bytes = size_of_val(x);
        let weight_bytes = matrix.packed_weights.len() + factor_bytes;
        let pack_words = layout.map_or(0, |l| {
            n * (l.blocks * (PARAMETER_WORDS + 1) + 2 * cols + rows)
        });
        let scratch_bytes = input_bytes + (len + pack_words) * 4;
        if (weight_bytes.max(scratch_bytes) as u64) > limits.memory.max_page_size {
            return Err(Error::Limit("HIP window tile page bound".into()));
        }
        let status_words = layout.map_or(0, |l| n * (l.blocks + rows));
        let transfer = weight_bytes + input_bytes + 4 * (len + status_words);
        let host = Arc::new(
            self.source
                .reserve_transfer_workspace(16384 + 4 * transfer)?,
        );
        let prepared = match matrix.kind {
            Scalar(ScalarDType::Bf16 | ScalarDType::F16) => None,
            _ => Some(StaticSource::from_region(matrix)?),
        };
        let packed = prepared
            .as_ref()
            .map_or(matrix.packed_weights, |(_, bytes)| bytes.as_slice());
        let weights = packed.len() + factor_bytes;
        let requests = [
            AllocationRequest {
                kind: AllocationClass::ImmutableWeights,
                bytes: weights as u64,
            },
            AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: scratch_bytes as u64,
            },
        ];
        let values=self.with_slot(&requests,weights+scratch_bytes,Some(cancelled),async {
            let mut init=self.initialize(0,&host)?;
            let weight = init.upload_bytes(packed, BufferRole::ImmutableWeights)?;
            let input = init.upload_bytes(f32::as_bytes(x), BufferRole::Scratch)?;
            let output = init.allocate_empty(4 * len, BufferRole::Scratch)?;
            let mut reads = vec![weight.clone(), input.clone()];
            let mut writes = vec![output.clone()];
            let mut back = vec![output.readback(0, output.bytes())?];
            if let Some(l) = layout {
                let desc = &prepared.as_ref().expect("packed source").0;
                let bias = if l.with_bias { desc.biases() } else { &[0.] };
                for values in [desc.weight_scales(), bias] {
                    reads.push(
                        init.upload_bytes(f32::as_bytes(values), BufferRole::ImmutableWeights)?,
                    );
                }
                // Activation parameters, scaled values, codes and both status arrays.
                for words in [l.blocks * PARAMETER_WORDS, cols, cols, l.blocks, rows] {
                    writes.push(init.allocate_empty(words * n * 4, BufferRole::Scratch)?);
                }
                for status in &writes[4..] {
                    back.push(status.readback(0, status.bytes())?);
                }
            }
            self.settle(init, reads.iter().chain(&writes)).await?;
            active(cancelled)?;
            let arm = || {
                let accesses = reads
                    .iter()
                    .map(|r| (r.clone(), DeviceAccess::Read))
                    .chain(writes.iter().map(|w| (w.clone(), DeviceAccess::Write)))
                    .collect::<Vec<_>>();
                self.arm(0,&accesses,&host)
            };
            let flight = match layout {
                Some(l) => {
                    let pack = PreparedBlocks::prepare(
                        client,
                        &l,
                        n,
                        &BlockBindings {
                            input: &input.handle(),
                            parameters: &writes[1].handle(),
                            scaled: &writes[2].handle(),
                            codes: &writes[3].handle(),
                            block_status: &writes[4].handle(),
                        },
                    )?
                    .for_packed_dot();
                    let dot = PackedRows::prepare(
                        client,
                        &l,
                        n,
                        [
                            &weight.handle(),
                            &reads[2].handle(),
                            &reads[3].handle(),
                            &writes[1].handle(),
                            &writes[3].handle(),
                            &output.handle(),
                            &writes[5].handle(),
                        ],
                    )?;
                    let flight = arm()?;
                    pack.launch(client)?;
                    dot.launch(client)?;
                    flight
                }
                None if matrix.kind == Scalar(ScalarDType::F32) => {
                    let flight = arm()?;
                    // SAFETY: StaticSource checked complete F32 rows with a 32-wide
                    // stride. Exact n*cols input and n*rows output, disjoint leases.
                    unsafe {
                        crate::batch_projection::f32_source_batched_projection::launch_unchecked(
                            client,
                            grid(len),
                            threads(),
                            arg(&weight.handle(), rows * cols),
                            arg(&input.handle(), x.len()),
                            arg(&output.handle(), len),
                            cols,
                            rows,
                            n,
                            true,
                        );
                    }
                    flight
                }
                None => {
                    let dot = HalfRows::prepare(
                        client,
                        matrix.kind,
                        cols,
                        rows,
                        n,
                        [&weight.handle(), &input.handle(), &output.handle()],
                    )?;
                    let flight = arm()?;
                    dot.launch(client)?;
                    flight
                }
            };
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            if self.interrupt_after_launch.swap(false, Ordering::AcqRel) {
                return Err(Error::State("interrupted window dispatch".into()));
            }
            physical::finish(flight,std::slice::from_ref(&output),&back,len,cancelled).await
        }).await?;
        Ok(Readout {
            values,
            _host: host,
        })
    }
}
