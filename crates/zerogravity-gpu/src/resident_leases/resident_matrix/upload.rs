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

struct PendingWindow {
    window: TensorWindow,
    bytes: Option<Bytes>,
    _staging: WindowWorkspace,
}
impl AsRef<[u8]> for PendingWindow {
    fn as_ref(&self) -> &[u8] {
        self.bytes
            .as_ref()
            .map_or_else(|| self.window.as_slice(), |bytes| &bytes[..])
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
        let copied = window
            .bytes
            .as_ref()
            .ok_or_else(|| Error::State("BF16 ordinary upload needs owned bytes".into()))?;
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
        self.upload_bf16_matrix_placed(source, matrix, cancelled, MatrixUpload::default())
            .await
    }
    pub(crate) async fn upload_bf16_matrix_placed(
        &mut self,
        source: VerifiedTensorSource,
        matrix: VerifiedMatrix,
        cancelled: Option<&AtomicBool>,
        placement: MatrixUpload,
    ) -> Result<PendingResidentMatrix> {
        match self
            .upload_bf16_matrix_inner(
                source,
                matrix,
                cancelled,
                placement,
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
        self.upload_bf16_matrix_inner(source, matrix, cancelled, MatrixUpload::default(), cut)
            .await
    }
    async fn upload_bf16_matrix_inner(
        &mut self,
        source: VerifiedTensorSource,
        matrix: VerifiedMatrix,
        cancelled: Option<&AtomicBool>,
        placement: MatrixUpload,
        #[cfg(feature = "qualification")] cut: Cut,
    ) -> Result<Attempt> {
        not_cancelled(cancelled)?;
        self.service.ensure_usable()?;
        let matrix = Bf16MatrixSource::new(source, matrix)?;
        let finite = placement.finite_stride_bytes.is_some();
        let matrix = match placement.finite_stride_bytes {
            Some(stride) => matrix.with_stride(stride)?,
            None => matrix,
        };
        #[cfg(feature = "hip-source")]
        let (matrix, reuse_staging) = if placement.is_direct() {
            let window = placement.window.fit(
                matrix.source().staging_chunk_bytes(),
                matrix
                    .source()
                    .workspace_limit_bytes()?
                    .saturating_sub(matrix.source().workspace_reserved_bytes()?),
            );
            (
                matrix.with_upload_window(window),
                window.bytes() > UploadWindow::WIDE.bytes(),
            )
        } else {
            (matrix, false)
        };
        let direct_packing = placement.is_direct();
        let geometry = matrix.geometry();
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
        #[cfg(feature = "hip-source")]
        let mut retired_window = None;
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
            #[cfg(feature = "hip-source")]
            let window = if reuse_staging {
                owner
                    .matrix
                    .read_region_reusing(region, cancelled, retired_window.take())?
            } else {
                owner.matrix.read_region(region, cancelled)?
            };
            #[cfg(not(feature = "hip-source"))]
            let window = owner.matrix.read_region(region, cancelled)?;
            owner.matrix.require_window(&window, region)?;
            if finite && !zerogravity_core::encoding::bf16_bytes_are_finite(window.as_slice()) {
                return Err(Error::State("nonfinite BF16 native GEMM source".into()));
            }
            // TensorWindow already owns its exact source staging. This separate
            // ticket prices Bytes plus the runtime pinned/fallback bounce.
            let physical_bytes = (region.end - region.first) * geometry.stride();
            let source = owner.matrix.source();
            let staging = if placement.is_direct() && physical_bytes > 8 * layout::WINDOW {
                source.reserve_transfer_workspace(2 * physical_bytes)?
            } else {
                source.reserve_workspace(2 * physical_bytes)?
            };
            let bytes = if placement.is_direct() && physical_bytes == region.bytes {
                // The original authenticated window is already the retained host owner.
                None
            } else {
                let copy = if physical_bytes == region.bytes {
                    window.as_slice().to_vec()
                } else if direct_packing {
                    // Initialize each payload row once, plus its complete padding.
                    let mut packed = Vec::new();
                    packed
                        .try_reserve_exact(physical_bytes)
                        .map_err(|_| Error::Limit("BF16 upload packing allocation".into()))?;
                    if packed.capacity() != physical_bytes {
                        return Err(Error::Limit("BF16 upload packing capacity".into()));
                    }
                    for row in window.as_slice().chunks_exact(geometry.row_bytes()) {
                        packed.extend_from_slice(row);
                        packed.resize(packed.len() + geometry.stride() - row.len(), 0);
                    }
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
                // The original direct actor consumes bytes, not typed elements.
                // No stricter runtime alignment or additional shared owner.
                let bytes = if direct_packing {
                    Bytes::from_elems(copy)
                } else {
                    Bytes::from_bytes_vec(copy).shared()
                };
                if bytes.capacity() > physical_bytes {
                    return Err(Error::Limit("BF16 upload byte capacity".into()));
                }
                Some(bytes)
            };
            let window = Arc::new(PendingWindow {
                window,
                bytes,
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
            #[cfg(feature = "hip-source")]
            if reuse_staging {
                // Only recover storage after exact completion AND unique
                // ownership. A still-retained actor reference cannot be reused.
                retired_window = retired
                    .and_then(|window| Arc::try_unwrap(window).ok())
                    .map(|window| window.window);
            } else {
                drop(retired);
            }
            #[cfg(not(feature = "hip-source"))]
            drop(retired);
        }
        owner.require_complete()?;
        self.pending_writes.insert(owner.lease.id());
        Ok(Attempt::Complete(PendingResidentMatrix { owner }))
    }
}
