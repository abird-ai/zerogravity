//! Exact original row coverage, credited only after the original buffer barrier.
use super::*;
use layout::{CONTROL, Coverage};
#[cfg(feature = "qualification")]
use std::sync::Weak;

#[cfg(feature = "qualification")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Cut {
    Never,
    First,
    Last,
}
pub(super) enum Attempt {
    Complete(PendingResidentMatrix),
    #[cfg(feature = "qualification")]
    Cut(Weak<UploadOwner>),
}
#[cfg(feature = "qualification")]
pub(super) struct Snapshot {
    pub(super) commands: usize,
    pub(super) checkpoints: usize,
    pub(super) pending: bool,
    pub(super) initialized: bool,
    pub(super) source: SourceIdentity,
}
use zerogravity_artifacts::source_weights::{TensorWindow, WindowWorkspace};

/// Optional load-scoped scratch owner for direct bulk uploads.
/// Only completed, uniquely owned windows enter this slot; in-flight
/// allocations remain in UploadOwner. Ordinary loading uses local staging.
#[derive(Default)]
pub(crate) struct UploadScratch {
    source: Option<TensorWindow>,
    packed: Option<PackedBuffer>,
}

struct PackedBuffer {
    bytes: Vec<u8>,
    _charge: WindowWorkspace,
}
impl PackedBuffer {
    fn prepare(
        source: &VerifiedTensorSource,
        previous: Option<Self>,
        geometry: Geometry,
        raw: &[u8],
        physical: usize,
    ) -> Result<Self> {
        let mut packed = match previous {
            Some(p) if p.bytes.capacity() >= physical && p._charge.source().same_issuer(source) => {
                p
            }
            old => {
                drop(old);
                let charge = reserve_staging(source, true, physical, physical)?;
                let mut bytes = Vec::new();
                bytes
                    .try_reserve_exact(physical)
                    .map_err(|_| Error::Limit("BF16 upload packing allocation".into()))?;
                if bytes.capacity() != physical {
                    return Err(Error::Limit("BF16 upload packing capacity".into()));
                }
                Self {
                    bytes,
                    _charge: charge,
                }
            }
        };
        pack_rows(&mut packed.bytes, geometry, raw, physical)?;
        Ok(packed)
    }
}

fn pack_rows(packed: &mut Vec<u8>, geometry: Geometry, raw: &[u8], physical: usize) -> Result<()> {
    if !raw.len().is_multiple_of(geometry.row_bytes())
        || (raw.len() / geometry.row_bytes()).checked_mul(geometry.stride()) != Some(physical)
        || packed.capacity() < physical
    {
        return Err(Error::State("BF16 packed upload extent differs".into()));
    }
    packed.clear();
    for row in raw.chunks_exact(geometry.row_bytes()) {
        packed.extend_from_slice(row);
        packed.resize(packed.len() + geometry.stride() - row.len(), 0);
    }
    Ok(())
}

fn reserve_staging(
    source: &VerifiedTensorSource,
    direct: bool,
    physical: usize,
    charge: usize,
) -> Result<WindowWorkspace> {
    if direct && physical > 8 * layout::WINDOW {
        source.reserve_transfer_workspace(charge)
    } else {
        source.reserve_workspace(charge)
    }
}

enum Payload {
    Source,
    Packed(PackedBuffer),
    Owned(Bytes),
}
struct PendingWindow {
    window: TensorWindow,
    payload: Payload,
    // Runtime bounce, or the original ordinary copy/bounce envelope.
    _staging: WindowWorkspace,
}
impl AsRef<[u8]> for PendingWindow {
    fn as_ref(&self) -> &[u8] {
        match &self.payload {
            Payload::Source => self.window.as_slice(),
            Payload::Packed(packed) => &packed.bytes,
            Payload::Owned(bytes) => &bytes[..],
        }
    }
}

/// Optional direct transport is a view of the existing prepared stream, bound
/// once to this matrix. The ordinary write route keeps its original ownership.
#[derive(Default)]
pub(crate) struct MatrixUpload {
    pub(crate) finite_stride_bytes: Option<usize>,
    #[cfg(feature = "hip-source")]
    pub(crate) direct: Option<cubecl::hip::HipSourcePageActor>,
    #[cfg(feature = "hip-source")]
    pub(crate) window: UploadWindow,
}
impl MatrixUpload {
    fn is_direct(&self) -> bool {
        #[cfg(feature = "hip-source")]
        {
            self.direct.is_some()
        }
        #[cfg(not(feature = "hip-source"))]
        {
            false
        }
    }

    fn write(
        &self,
        lease: &ResidentLease,
        offset: usize,
        window: Arc<PendingWindow>,
    ) -> Result<cubecl::server::Handle> {
        let bytes = window.as_ref().as_ref().len();
        let view = lease.view(offset, bytes)?;
        #[cfg(feature = "hip-source")]
        if let Some(actor) = &self.direct {
            if actor.generation() != lease.service().generation()
                || actor.service() != lease.handle().service
            {
                return Err(Error::State("BF16 native upload actor binding".into()));
            }
            actor
                .upload(lease.handle().binding(), offset, bytes, window)
                .map_err(|e| Error::State(format!("BF16 native weight upload: {e}")))?;
            return Ok(view);
        }
        let Payload::Owned(copied) = &window.payload else {
            return Err(Error::State(
                "BF16 ordinary upload needs owned bytes".into(),
            ));
        };
        lease.service().client().write(&view, copied.clone());
        Ok(view)
    }
}
struct Progress {
    coverage: Coverage,
    pending: Option<Arc<PendingWindow>>,
    commands: usize,
    checkpoints: usize,
}
pub(in crate::resident_leases) struct UploadOwner {
    progress: Mutex<Progress>,
    lease: ResidentLease,
    matrix: Bf16MatrixSource,
    finite: bool,
    _control: WindowWorkspace,
}
impl UploadOwner {
    #[cfg(feature = "qualification")]
    pub(super) fn snapshot(&self) -> Result<Snapshot> {
        let p = self
            .progress
            .lock()
            .map_err(|_| Error::State("BF16 upload progress poisoned".into()))?;
        Ok(Snapshot {
            commands: p.commands,
            checkpoints: p.checkpoints,
            pending: p.pending.is_some(),
            initialized: self.lease.is_initialized(),
            source: self.matrix.source().source_identity(),
        })
    }
    pub(in crate::resident_leases) fn require_complete(&self) -> Result<()> {
        let progress = self
            .progress
            .lock()
            .map_err(|_| Error::State("BF16 upload progress poisoned".into()))?;
        progress.coverage.require_complete()?;
        if progress.pending.is_some()
            || progress.commands != self.matrix.windows()
            || progress.commands != progress.checkpoints
        {
            return Err(Error::State(
                "BF16 actual upload/checkpoint incomplete".into(),
            ));
        }
        Ok(())
    }
}
pub(crate) struct PendingResidentMatrix {
    owner: Arc<UploadOwner>,
}
impl PendingResidentMatrix {
    #[cfg(any(feature = "gemma-bf16-qualification", feature = "hip-source"))]
    pub(crate) fn lease(&self) -> &ResidentLease {
        &self.owner.lease
    }
    #[cfg(feature = "qualification")]
    pub(super) fn counts(&self) -> Result<[usize; 2]> {
        let p = self.owner.snapshot()?;
        Ok([p.commands, p.checkpoints])
    }
    pub(crate) fn bind_initialized(self) -> Result<Arc<ResidentMatrix>> {
        self.owner.require_complete()?;
        ResidentMatrix::from_completed_upload(
            self.owner.lease.clone(),
            self.owner.matrix.source().clone(),
            self.owner.matrix.matrix().clone(),
            self.owner.clone(),
            self.owner.finite,
            self.owner.matrix.geometry(),
        )
    }
}
fn not_cancelled(cancelled: Option<&AtomicBool>) -> Result<()> {
    if cancelled.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Err(Error::State("verified matrix upload cancelled".into()));
    }
    Ok(())
}
impl ResidentInitialization<'_> {
    #[cfg(feature = "qualification")]
    pub(crate) async fn upload_bf16_matrix(
        &mut self,
        source: VerifiedTensorSource,
        matrix: VerifiedMatrix,
        cancelled: Option<&AtomicBool>,
    ) -> Result<PendingResidentMatrix> {
        self.upload_bf16_matrix_placed(source, matrix, cancelled, MatrixUpload::default(), None)
            .await
    }
    pub(crate) async fn upload_bf16_matrix_placed(
        &mut self,
        source: VerifiedTensorSource,
        matrix: VerifiedMatrix,
        cancelled: Option<&AtomicBool>,
        placement: MatrixUpload,
        scratch: Option<&mut UploadScratch>,
    ) -> Result<PendingResidentMatrix> {
        match self
            .upload_bf16_matrix_inner(
                source,
                matrix,
                cancelled,
                placement,
                scratch,
                #[cfg(feature = "qualification")]
                Cut::Never,
            )
            .await?
        {
            Attempt::Complete(pending) => Ok(pending),
            #[cfg(feature = "qualification")]
            Attempt::Cut(_) => Err(Error::State("unexpected BF16 upload cut".into())),
        }
    }
    #[cfg(feature = "qualification")]
    pub(super) async fn upload_bf16_matrix_cut(
        &mut self,
        source: VerifiedTensorSource,
        matrix: VerifiedMatrix,
        cancelled: Option<&AtomicBool>,
        cut: Cut,
    ) -> Result<Attempt> {
        self.upload_bf16_matrix_inner(
            source,
            matrix,
            cancelled,
            MatrixUpload::default(),
            None,
            cut,
        )
        .await
    }
    async fn upload_bf16_matrix_inner(
        &mut self,
        source: VerifiedTensorSource,
        matrix: VerifiedMatrix,
        cancelled: Option<&AtomicBool>,
        placement: MatrixUpload,
        scratch: Option<&mut UploadScratch>,
        #[cfg(feature = "qualification")] cut: Cut,
    ) -> Result<Attempt> {
        not_cancelled(cancelled)?;
        self.service.ensure_usable()?;
        let shared_scratch = scratch.is_some();
        let mut local = UploadScratch::default();
        let scratch = scratch.unwrap_or(&mut local);
        let matrix = Bf16MatrixSource::new(source, matrix)?;
        let finite = placement.finite_stride_bytes.is_some();
        let matrix = match placement.finite_stride_bytes {
            Some(stride) => matrix.with_stride(stride)?,
            None => matrix,
        };
        #[cfg(feature = "hip-source")]
        let (matrix, reuse_staging) = if placement.is_direct() {
            let fit = || -> Result<UploadWindow> {
                Ok(placement.window.fit(
                    matrix.source().staging_chunk_bytes(),
                    matrix
                        .source()
                        .workspace_limit_bytes()?
                        .saturating_sub(matrix.source().workspace_reserved_bytes()?),
                ))
            };
            let mut window = fit()?;
            if shared_scratch && window != placement.window {
                // Retained optional scratch must not force a smaller tier.
                *scratch = UploadScratch::default();
                window = fit()?;
            }
            (
                matrix.with_upload_window(window),
                window.bytes() > UploadWindow::WIDE.bytes(),
            )
        } else {
            (matrix, false)
        };
        #[cfg(not(feature = "hip-source"))]
        let reuse_staging = false;
        let direct_packing = placement.is_direct();
        let geometry = matrix.geometry();
        if !reuse_staging {
            *scratch = UploadScratch::default();
        } else if geometry.stride() == geometry.row_bytes() {
            // Dense route retains its original conservative copy/bounce price.
            scratch.packed = None;
        }
        require_upload(self.service, geometry)?;
        if matrix.source().source_identity() != self.service.source_identity()
            || self.service.client().is_capturing()
        {
            return Err(Error::State("BF16 upload source/service/capture".into()));
        }
        let control = matrix.source().reserve_workspace(CONTROL)?;
        let lease = self.allocate_empty(geometry.bytes(), BufferRole::ImmutableWeights)?;
        let owner = Arc::new(UploadOwner {
            progress: Mutex::new(Progress {
                coverage: Coverage::new(geometry),
                pending: None,
                commands: 0,
                checkpoints: 0,
            }),
            lease,
            matrix,
            finite,
            _control: control,
        });
        self.retain_completion_owner(owner.clone())?;
        self.matrix_source_uploads.push(owner.clone());
        loop {
            not_cancelled(cancelled)?;
            let region = owner
                .progress
                .lock()
                .map_err(|_| Error::State("BF16 upload progress poisoned".into()))?
                .coverage
                .next()?;
            let Some(region) = region else {
                break;
            };
            let window = if reuse_staging {
                owner.matrix.read_region_reusing(
                    region,
                    cancelled,
                    scratch.source.take(),
                    shared_scratch,
                )?
            } else {
                owner.matrix.read_region(region, cancelled)?
            };
            owner.matrix.require_window(&window, region)?;
            if finite && !zerogravity_core::encoding::bf16_bytes_are_finite(window.as_slice()) {
                return Err(Error::State("nonfinite BF16 native GEMM source".into()));
            }
            let physical_bytes = (region.end - region.first) * geometry.stride();
            let source = owner.matrix.source();
            // Separate the reusable packed allocation from the per-copy bounce.
            // Dense and ordinary routes retain their original conservative charge.
            let (payload, staging) = if shared_scratch
                && direct_packing
                && physical_bytes != region.bytes
            {
                let packed = PackedBuffer::prepare(
                    source,
                    scratch.packed.take(),
                    geometry,
                    window.as_slice(),
                    physical_bytes,
                )?;
                let bounce = reserve_staging(source, true, physical_bytes, physical_bytes)?;
                (Payload::Packed(packed), bounce)
            } else {
                let staging =
                    reserve_staging(source, direct_packing, physical_bytes, 2 * physical_bytes)?;
                if direct_packing && physical_bytes == region.bytes {
                    (Payload::Source, staging)
                } else {
                    // Preserve the accepted single-pass packing and combined
                    // copy/bounce reservation when no shared scratch is supplied.
                    let copy = if physical_bytes == region.bytes {
                        window.as_slice().to_vec()
                    } else if direct_packing {
                        let mut packed = Vec::new();
                        packed
                            .try_reserve_exact(physical_bytes)
                            .map_err(|_| Error::Limit("BF16 upload packing allocation".into()))?;
                        if packed.capacity() != physical_bytes {
                            return Err(Error::Limit("BF16 upload packing capacity".into()));
                        }
                        pack_rows(&mut packed, geometry, window.as_slice(), physical_bytes)?;
                        packed
                    } else {
                        let mut packed = vec![0; physical_bytes];
                        for (row, src) in packed
                            .chunks_exact_mut(geometry.stride())
                            .zip(window.as_slice().chunks_exact(geometry.row_bytes()))
                        {
                            row[..src.len()].copy_from_slice(src);
                        }
                        packed
                    };
                    if copy.len() != physical_bytes || copy.capacity() != physical_bytes {
                        return Err(Error::Limit("BF16 upload copy capacity".into()));
                    }
                    let bytes = if direct_packing {
                        Bytes::from_elems(copy)
                    } else {
                        Bytes::from_bytes_vec(copy).shared()
                    };
                    if bytes.capacity() > physical_bytes {
                        return Err(Error::Limit("BF16 upload byte capacity".into()));
                    }
                    (Payload::Owned(bytes), staging)
                }
            };
            let window = Arc::new(PendingWindow {
                window,
                payload,
                _staging: staging,
            });
            {
                let mut progress = owner
                    .progress
                    .lock()
                    .map_err(|_| Error::State("BF16 upload progress poisoned".into()))?;
                progress.coverage.begin(region)?;
                progress.pending = Some(window.clone());
            }
            not_cancelled(cancelled)?;
            let view = placement.write(&owner.lease, region.first * geometry.stride(), window)?;
            owner
                .progress
                .lock()
                .map_err(|_| Error::State("BF16 upload progress poisoned".into()))?
                .commands += 1;
            self.service.record_value_upload(physical_bytes);
            #[cfg(feature = "qualification")]
            if (cut == Cut::First && region.first == 0)
                || (cut == Cut::Last && region.end == geometry.rows())
            {
                return Ok(Attempt::Cut(Arc::downgrade(&owner)));
            }
            self.service
                .client()
                .sync_buffers([&view])
                .await
                .map_err(|e| Error::State(format!("BF16 exact upload barrier: {e}")))?;
            self.service.ensure_usable()?;
            not_cancelled(cancelled)?;
            let retired = {
                let mut progress = owner
                    .progress
                    .lock()
                    .map_err(|_| Error::State("BF16 upload progress poisoned".into()))?;
                progress.coverage.checkpoint(region)?;
                progress.checkpoints += 1;
                progress.pending.take()
            };
            if reuse_staging {
                // Actual barrier + unique ownership before recycling either
                // allocation. The bounce reservation retires with this copy.
                if let Some(retired) = retired.and_then(|window| Arc::try_unwrap(window).ok()) {
                    scratch.source = Some(retired.window);
                    if let Payload::Packed(packed) = retired.payload {
                        scratch.packed = Some(packed);
                    }
                }
            } else {
                drop(retired);
            }
        }
        owner.require_complete()?;
        self.pending_writes.insert(owner.lease.id());
        Ok(Attempt::Complete(PendingResidentMatrix { owner }))
    }
}
