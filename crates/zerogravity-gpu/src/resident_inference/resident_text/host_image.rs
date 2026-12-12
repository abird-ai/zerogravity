//! Explicit same-owner native state transfer, not a cache or portable codec.
//! The serving caller owns canonical-prefix provenance and sharing authority.
use super::*;

#[cfg(target_os = "linux")]
mod ssd;
#[cfg(target_os = "linux")]
pub use ssd::ResidentTextSsdImage;

struct HostPlane {
    layout: ResidentBufferLayout,
    active_elements: usize,
    // Private, immutable admitted native backing. Shared Bytes clones
    // preserve the allocation; backend mutation would copy on write.
    bytes: Bytes,
}

struct HostDomain {
    slot: StateSlot,
    planes: Vec<HostPlane>,
}

struct HostImage {
    identity: ResidentTextStateIdentity,
    frontier: usize,
    domains: Vec<HostDomain>,
    payload_bytes: usize,
    // Retain admitted host backing, but no GPU snapshot, lease or root binding.
    _host: WindowWorkspace,
}

/// Immutable, process-local image of a committed native state. This is not a
/// proof of canonical prefill provenance or authorization for a cache hit.
#[derive(Clone)]
pub struct ResidentTextHostImage(Arc<HostImage>);

impl ResidentTextHostImage {
    pub fn frontier(&self) -> usize {
        self.0.frontier
    }
    /// No other native image handle retains this complete host payload.
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(&self.0) == 1
    }
    pub fn payload_bytes(&self) -> usize {
        self.0.payload_bytes
    }
    pub fn reserved_host_bytes(&self) -> usize {
        self.0._host.bytes()
    }
    pub fn state_identity(&self) -> ResidentTextStateIdentity {
        self.0.identity
    }
}

fn require_geometry(identity: ResidentTextStateIdentity, frontier: usize) -> Result<()> {
    let geometry = identity.geometry();
    if identity.selected()
        != (SelectedMode {
            provider: ProviderKind::Hip,
            mode: ExecutionMode::Native,
        })
        || identity.numerical_profile() != NumericalProfile::HipRocBlasBf16MixedV2
        || identity.state_policy()
            != (ResidentStatePolicy::Paged {
                page_tokens: 128,
                max_append_tokens: 64,
            })
        || geometry.max_rows() != 64
        || geometry.projection_reference_rows() != Some(64)
        || frontier == 0
        || !frontier.is_multiple_of(64)
        || frontier >= geometry.context_capacity()
    {
        return Err(Error::Unsupported(
            "native host image requires admitted HIP Reference64 aligned state".into(),
        ));
    }
    Ok(())
}

// Whole-image admission for the first explicit roundtrip. Retained native
// bytes and transfer peak are distinct charges. The original queue also
// admits the physical transfer staging. No bounded-chunk claim.
fn metadata_bytes(planes: usize) -> Result<usize> {
    planes
        .checked_mul(512)
        .and_then(|n| n.checked_add(CONTROL_BYTES))
        .ok_or_else(|| Error::Limit("native host image metadata extent".into()))
}
fn staging_bytes(payload: usize, planes: usize) -> Result<usize> {
    metadata_bytes(planes)?
        .checked_mul(4)
        .and_then(|meta| payload.checked_mul(2)?.checked_add(meta))
        .ok_or_else(|| Error::Limit("native host image transfer peak".into()))
}

fn copy_bytes(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(bytes.len())
        .map_err(|_| Error::Limit("native host image backing allocation".into()))?;
    copy.extend_from_slice(bytes);
    Ok(copy)
}

fn cancelled(flag: Option<&AtomicBool>) -> Result<()> {
    if flag.is_some_and(|f| f.load(Ordering::Acquire)) {
        return Err(Error::State("native host image transfer cancelled".into()));
    }
    Ok(())
}

impl ResidentTextSnapshot {
    fn host_image_extent(&self) -> Result<(ResidentTextStateIdentity, usize, usize, usize)> {
        let model = &self.0.scope.model;
        let identity = self.state_identity()?;
        let frontier = usize::try_from(self.binding().frontier())
            .map_err(|_| Error::Limit("native host image frontier".into()))?;
        require_geometry(identity, frontier)?;
        model.inner.validate_domains(&self.0.inner.domains, true)?;
        let (count, payload) =
            self.0
                .inner
                .domains
                .iter()
                .try_fold((0usize, 0usize), |(count, bytes), domain| {
                    let count = count
                        .checked_add(domain.leases.len())
                        .ok_or_else(|| Error::Limit("native host image plane count".into()))?;
                    let bytes = domain.leases.iter().try_fold(bytes, |sum, lease| {
                        sum.checked_add(lease.bytes())
                            .ok_or_else(|| Error::Limit("native host image extent".into()))
                    })?;
                    Ok::<_, Error>((count, bytes))
                })?;
        Ok((identity, frontier, count, payload))
    }

    /// Exact retained host admission price; no transfer or reservation.
    pub fn host_image_reserved_bytes(&self) -> Result<usize> {
        let (_, _, count, payload) = self.host_image_extent()?;
        payload
            .checked_add(metadata_bytes(count)?)
            .ok_or_else(|| Error::Limit("native host image retained extent".into()))
    }

    /// Transfer committed native planes to admitted host backing. Only the
    /// trusted serving owner can establish canonical prefix provenance.
    pub async fn export_host_image(&self) -> Result<ResidentTextHostImage> {
        let model = &self.0.scope.model;
        let (identity, frontier, count, payload) = self.host_image_extent()?;
        let retained = payload
            .checked_add(metadata_bytes(count)?)
            .ok_or_else(|| Error::Limit("native host image retained extent".into()))?;
        let host = model
            .prepared
            .model()
            .source()
            .reserve_backend_workspace(retained)?;
        let staging = model.reader_scope(staging_bytes(payload, count)?)?;
        let planes = self.0.inner.snapshot_planes()?;
        if planes.iter().map(Vec::len).sum::<usize>() != count {
            return Err(Error::State("native host image plane count differs".into()));
        }
        let read = self
            .0
            .inner
            .read_snapshot_planes(&planes, Some(staging.clone()))
            .await?;
        let mut read = read.into_iter();
        let mut domains = Vec::with_capacity(planes.len());
        let mut copied = 0usize;
        for (domain, planes) in self.0.inner.domains.iter().zip(planes) {
            let mut packed = Vec::with_capacity(planes.len());
            for plane in planes {
                let raw = read
                    .next()
                    .ok_or_else(|| Error::State("native host image plane missing".into()))?;
                // read_snapshot_planes has already validated the actual
                // typed bytes and inactive page tail. Keep independent
                // host backing, then share it immutably across restores.
                let bytes = Bytes::from_bytes_vec(copy_bytes(&raw)?).shared();
                copied = copied
                    .checked_add(bytes.len())
                    .ok_or_else(|| Error::Limit("native host image copied extent".into()))?;
                packed.push(HostPlane {
                    layout: plane.layout,
                    active_elements: plane.active_elements,
                    bytes,
                });
            }
            domains.push(HostDomain {
                slot: domain.slot,
                planes: packed,
            });
        }
        if read.next().is_some() || copied != payload {
            return Err(Error::State("native host image coverage differs".into()));
        }
        Ok(ResidentTextHostImage(Arc::new(HostImage {
            identity,
            frontier,
            domains,
            payload_bytes: payload,
            _host: host,
        })))
    }
}

/// Physically completed private host-image replacement. Dropping it
/// discards the candidate; it carries the original attempt and Ready only.
#[must_use = "dropping a ready host image discards the private root"]
pub struct ResidentTextHostImageReady {
    candidate: Vec<Domain>,
    attempt: RootAttempt,
    ready: ResidentReady,
    scope: Arc<ReaderScope>,
}

impl ResidentTextSession {
    /// Rehydrate into a pristine destination of the original prepared owner.
    /// No history/scope authorization is inferred from a physical image.
    pub async fn restore_host_image(
        &mut self,
        image: &ResidentTextHostImage,
        cancel: Option<&AtomicBool>,
    ) -> Result<()> {
        let ready = self.prepare_host_image(image, cancel).await?;
        self.commit_host_image(ready, cancel)
    }

    /// Prepare physically complete state without publishing. The caller can
    /// now revalidate the original semantic entry and authorization under its
    /// own lock before the synchronous commit.
    pub async fn prepare_host_image(
        &self,
        image: &ResidentTextHostImage,
        cancel: Option<&AtomicBool>,
    ) -> Result<ResidentTextHostImageReady> {
        self.prepare_host_image_with_policy(image, cancel, false)
            .await
    }

    /// Selected fair-prefill promotion may use complete idle backing only.
    /// Refusal happens before submission and preserves the pristine root.
    pub async fn prepare_host_image_idle(
        &self,
        image: &ResidentTextHostImage,
        cancel: Option<&AtomicBool>,
    ) -> Result<ResidentTextHostImageReady> {
        self.prepare_host_image_with_policy(image, cancel, true)
            .await
    }

    async fn prepare_host_image_with_policy(
        &self,
        image: &ResidentTextHostImage,
        cancel: Option<&AtomicBool>,
        idle_only: bool,
    ) -> Result<ResidentTextHostImageReady> {
        let model = self.model.clone();
        let image = &image.0;
        let identity = model.state_identity()?;
        require_geometry(identity, image.frontier)?;
        let base = self.binding();
        if identity != image.identity
            || base.root() != 0
            || base.session_epoch() != 0
            || base.frontier() != 0
            || image.domains.len() != model.inner.states.len()
        {
            return Err(Error::State(
                "native host image original owner/destination differs".into(),
            ));
        }
        cancelled(cancel)?;
        self.inner.authority.preflight_replacement()?;
        let count = image.domains.iter().map(|d| d.planes.len()).sum();
        let pools = match &model
            .inner
            .state_pool
            .get()
            .ok_or_else(|| Error::State("native host image requires original hybrid pool".into()))?
            .storage
        {
            state_pool::PooledStateStorage::Hybrid(pools) => pools,
            _ => return Err(Error::State("native host image pool differs".into())),
        };
        let _allocation = if idle_only {
            model
                .inner
                .allocation
                .try_lock()
                .ok_or_else(|| Error::Limit("resident pool busy".into()))?
        } else {
            model.inner.allocation.lock().await
        };
        cancelled(cancel)?;
        if idle_only {
            let pages = image
                .frontier
                .div_ceil(pools.plan.page_tokens)
                .checked_mul(pools.plan.staging_layout.len())
                .ok_or_else(|| Error::Limit("native host image page extent".into()))?;
            if pools.page_pool.snapshot()?.idle_pages < pages
                || pools.vector_pool.snapshot()?.idle_sets == 0
            {
                return Err(Error::Limit(
                    "resident pool idle backing unavailable".into(),
                ));
            }
        }
        let staging = model.reader_scope(staging_bytes(image.payload_bytes, count)?)?;
        let (mut candidate, _) =
            state_pool::allocate_hybrid_empty_domains(&model.inner, pools, idle_only)?;
        let mut appends = Vec::with_capacity(candidate.len());
        let mut uploads = Vec::with_capacity(count);
        let mut payload = 0usize;
        // One ordered complete private candidate. Reserve the entire
        // frontier from empty tables, never run append/copy kernels.
        for (domain, stored) in candidate.iter().zip(&image.domains) {
            if domain.slot != stored.slot {
                return Err(Error::State(
                    "native host image domain order differs".into(),
                ));
            }
            let (append, planes) = if let Some(paged) = &domain.paged_kv {
                let append = paged.fork_for_append_with_policy(image.frontier, idle_only)?;
                let planes = append.private_planes()?;
                (Some(append), planes)
            } else {
                let buffers = domain.buffers.buffers();
                if buffers.len() != domain.leases.len() {
                    return Err(Error::State(
                        "native host image vector coverage differs".into(),
                    ));
                }
                (
                    None,
                    domain
                        .leases
                        .iter()
                        .zip(buffers)
                        .map(|(lease, buffer)| {
                            let layout = buffer.physical_layout();
                            (lease.clone(), layout, layout.elements())
                        })
                        .collect(),
                )
            };
            if planes.len() != stored.planes.len() {
                return Err(Error::State(
                    "native host image plane coverage differs".into(),
                ));
            }
            // HostPlane is private and only constructed from validated
            // native readback. Revalidate destination layout and exact
            // extents, not the same immutable numeric payload again.
            for ((lease, layout, active), plane) in planes.into_iter().zip(&stored.planes) {
                if layout != plane.layout
                    || active != plane.active_elements
                    || lease.bytes() != plane.bytes.len()
                    || lease.is_initialized()
                {
                    return Err(Error::State("native host image typed plane differs".into()));
                }
                payload = payload
                    .checked_add(plane.bytes.len())
                    .ok_or_else(|| Error::Limit("native host image import extent".into()))?;
                uploads.push((lease, plane));
            }
            appends.push(append);
        }
        if payload != image.payload_bytes || uploads.len() != count {
            return Err(Error::State(
                "native host image upload coverage differs".into(),
            ));
        }
        let attempt = self
            .inner
            .authority
            .begin_validated_replacement(image.frontier as u64)?;
        let service = &model.inner.service;
        let ticket = service.queue().submit(
            service.budget(),
            ResourceOwner::new(
                &service.owner().model,
                &format!("host-image-{}", base.session().get()),
            )?,
            &[AllocationRequest {
                kind: AllocationClass::TransferStaging,
                bytes: payload as u64,
            }],
            None,
        )?;
        let mut slot = ticket.wait().await?;
        cancelled(cancel)?;
        slot.begin_submission()?;
        let mut init = service.begin_initialization(base.root())?;
        init.retain_completion_owner(staging.clone())?;
        init.retain_completion_owner(image.clone())?;
        #[cfg(feature = "hardware-abort-probe")]
        let launched = uploads.len();
        for (lease, plane) in uploads {
            // A shared controller clone retains the original admitted
            // bytes, without an eager whole-plane host copy. Keep the
            // image and staging owners through actual completion.
            init.upload_owned_into(&lease, plane.bytes.clone())?;
        }
        #[cfg(feature = "hardware-abort-probe")]
        if model
            .inner
            .abort_after_launch
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |remaining| {
                remaining.checked_sub(1)
            })
            .is_ok_and(|remaining| remaining == 1)
        {
            model.inner.launch_seen.store(launched, Ordering::Release);
            std::future::pending::<()>().await;
        }
        let ready = init.complete_sync().await?;
        slot.finish()?;
        cancelled(cancel)?;
        for (domain, append) in candidate.iter_mut().zip(appends) {
            if let Some(append) = append {
                *domain = Domain::from_paged_kv(append.into_candidate(domain.paged_kv()?)?)?;
            }
        }
        Ok(ResidentTextHostImageReady {
            candidate,
            attempt,
            ready,
            scope: staging,
        })
    }

    /// Publish only the original ready replacement into its exact destination.
    pub fn commit_host_image(
        &mut self,
        pending: ResidentTextHostImageReady,
        cancel: Option<&AtomicBool>,
    ) -> Result<()> {
        cancelled(cancel)?;
        if !Arc::ptr_eq(&self.model, &pending.scope.model)
            || self.binding() != pending.attempt.base()
        {
            return Err(Error::State(
                "native host image ready destination differs".into(),
            ));
        }
        self.inner.publish_initialized_replacement(
            pending.candidate,
            pending.attempt,
            pending.ready,
        )
    }
}
