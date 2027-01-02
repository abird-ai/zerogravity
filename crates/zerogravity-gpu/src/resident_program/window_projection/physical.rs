//! One fair slot from admission through positive physical completion. The
//! future owns every temporary lease so drops precede slot retirement. Armed
//! guards quarantine any upload or launch with unknown completion.
use super::*;
use crate::resident_leases::{
    ResidentInitialization, ResidentLease, ResidentReadback, ResidentSubmission,
};
use zerogravity_artifacts::source_weights::WindowWorkspace;
use zerogravity_core::numerics::all_finite_f32;

/// Validate before arming any initialization, including the other plane of a pair.
pub(super) fn checked_seed(seed: Option<&[f32]>, words: usize) -> Result<&[f32]> {
    match seed {
        None => Ok(&[]),
        Some(data) if data.len() == words && all_finite_f32(data) => Ok(data),
        Some(_) => Err(Error::Malformed("invalid HIP bank seed".into())),
    }
}

/// One admitted payload per new plane, including any unused capacity.
pub(super) fn initial_plane(
    init: &mut ResidentInitialization<'_>,
    bytes: usize,
    prefix: &[f32],
) -> Result<ResidentLease> {
    if prefix.is_empty() {
        return init.allocate_zeroed_root(bytes);
    }
    let lease = init.allocate_empty(bytes, BufferRole::RecurrentState)?;
    let mut data = vec![0; bytes];
    data[..size_of_val(prefix)].copy_from_slice(f32::as_bytes(prefix));
    init.upload_owned_into(&lease, Bytes::from_bytes_vec(data))?;
    Ok(lease)
}

/// Turn-local buffers have no readable contents before submission. Stage
/// payloads on the host; the first command for each is a whole-lease Write
/// on the same stream as its consumers and terminal readback.
pub(super) struct Turn<'a> {
    owner: &'a HipWindowProjector,
    root: u64,
    host: &'a Arc<WindowWorkspace>,
    uploads: Vec<(ResidentLease, Bytes)>,
}

impl<'a> Turn<'a> {
    pub(super) fn allocate_empty(&self, bytes: usize, role: BufferRole) -> Result<ResidentLease> {
        self.owner.service.allocate_uninitialized(bytes, role)
    }

    fn stage(
        &mut self,
        bytes: usize,
        role: BufferRole,
        data: impl FnOnce() -> Vec<u8>,
    ) -> Result<ResidentLease> {
        let lease = self.allocate_empty(bytes, role)?;
        self.uploads
            .push((lease.clone(), Bytes::from_bytes_vec(data())));
        Ok(lease)
    }

    pub(super) fn upload_bytes(&mut self, bytes: &[u8], role: BufferRole) -> Result<ResidentLease> {
        self.stage(bytes.len(), role, || bytes.to_vec())
    }

    pub(super) fn upload_zeroed(
        &mut self,
        bytes: usize,
        role: BufferRole,
    ) -> Result<ResidentLease> {
        self.stage(bytes, role, || vec![0; bytes])
    }

    pub(super) fn arm(
        self,
        accesses: &[(ResidentLease, DeviceAccess)],
    ) -> Result<ResidentSubmission<'a>> {
        let flight = self.owner.arm(self.root, accesses, self.host)?;
        flight.require_accesses(
            self.uploads
                .iter()
                .map(|(lease, _)| (lease, DeviceAccess::Write)),
        )?;
        let service = &self.owner.service;
        for (lease, data) in self.uploads {
            service.client().write(&lease.handle(), data);
            service.record_value_upload(lease.bytes());
        }
        flight.check_enqueued()?;
        Ok(flight)
    }
}

impl HipWindowProjector {
    pub(super) fn turn<'a>(&'a self, root: u64, host: &'a Arc<WindowWorkspace>) -> Turn<'a> {
        Turn {
            owner: self,
            root,
            host,
            uploads: Vec::new(),
        }
    }

    pub(super) fn require_fresh(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        imported: bool,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        active(cancelled)?;
        let fresh = if imported {
            base.root() == 1 && base.session_epoch() == 1 && base.frontier() > 0
        } else {
            base.root() == 0 && base.session_epoch() == 0 && base.frontier() == 0
        };
        if !fresh
            || base.source() != self.source.source_identity()
            || base.source() != self.service.source_identity()
        {
            return Err(Error::State(
                "HIP bank requires a fresh bound session".into(),
            ));
        }
        Ok(())
    }

    // Owned plane payloads and the runtime's concurrent upload copies.
    // Uninitialized draft planes have no host allocation.
    pub(super) fn plane_staging(&self, payload: usize) -> Result<Arc<WindowWorkspace>> {
        let bytes = payload
            .checked_mul(2)
            .ok_or_else(|| Error::Limit("HIP bank transfer extent".into()))?;
        Ok(Arc::new(self.source.reserve_transfer_workspace(bytes)?))
    }

    pub(super) fn staging(&self, transfer: usize) -> Result<Arc<WindowWorkspace>> {
        let bytes = transfer
            .checked_mul(4)
            .and_then(|n| n.checked_add(16384))
            .ok_or_else(|| Error::Limit("HIP window transfer extent".into()))?;
        Ok(Arc::new(self.source.reserve_transfer_workspace(bytes)?))
    }

    pub(super) fn check_bank_accesses(
        &self,
        accesses: &[(ResidentLease, DeviceAccess)],
    ) -> Result<()> {
        let leases = accesses.iter().map(|(lease, _)| lease);
        if !self.service.pairwise_disjoint_iter(leases)? {
            return Err(Error::State("overlapping HIP bank leases".into()));
        }
        Self::check_bank_bindings(accesses)
    }

    pub(super) fn check_bank_bindings(accesses: &[(ResidentLease, DeviceAccess)]) -> Result<()> {
        for (lease, _) in accesses {
            let handle = lease.handle();
            crate::resident_program::BufferRange::new(&handle)?.require_exact_len(lease.bytes())?;
            if !handle.offset_start.unwrap_or(0).is_multiple_of(4) {
                return Err(Error::State("unaligned HIP bank binding".into()));
            }
        }
        Ok(())
    }

    /// Resident pages already hold their charge. Only streamed operands
    /// and turn scratch need fresh physical credit.
    pub(super) async fn with_weight_slot<T>(
        &self,
        weights: usize,
        scratch: usize,
        cancelled: &AtomicBool,
        work: impl Future<Output = Result<T>>,
    ) -> Result<T> {
        let requests = [
            AllocationRequest {
                kind: AllocationClass::ImmutableWeights,
                bytes: weights as u64,
            },
            AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: scratch as u64,
            },
        ];
        let fresh = crate::resident_program::checked_sum([weights, scratch])?;
        self.with_slot(
            &requests[usize::from(weights == 0)..],
            fresh,
            Some(cancelled),
            work,
        )
        .await
    }

    pub(super) async fn with_slot<T>(
        &self,
        allocations: &[AllocationRequest],
        fresh: usize,
        cancelled: Option<&AtomicBool>,
        work: impl Future<Output = Result<T>>,
    ) -> Result<T> {
        let service = &self.service;
        service.ensure_usable()?;
        if service.client().is_capturing() {
            return Err(Error::Unsupported("HIP windows during capture".into()));
        }
        if let Some(flag) = cancelled {
            active(flag)?;
        }
        let pressure = |available: usize| {
            Error::resource(
                "HIP memory",
                "window operation within model envelope",
                fresh as u64,
                available as u64,
            )
        };
        // A single oversized bank would otherwise hit the queue's prepaid cap.
        if fresh > service.capacity() {
            return Err(pressure(service.remaining_capacity()?));
        }
        let mut slot = service
            .queue()
            .submit(service.budget(), service.owner().clone(), allocations, None)?
            .wait()
            .await?;
        if let Some(flag) = cancelled {
            active(flag)?;
        }
        // A fair turn does not guarantee room beside other sessions' banks.
        // Refuse before submitting even the first upload; pressure is recoverable.
        let remaining = service.remaining_capacity()?;
        if fresh > remaining {
            return Err(pressure(remaining));
        }
        slot.begin_submission()?;
        let result = work.await;
        slot.finish()?;
        let output = result?;
        service.ensure_usable()?;
        if let Some(flag) = cancelled {
            active(flag)?;
        }
        Ok(output)
    }

    pub(super) fn initialize(
        &self,
        root: u64,
        host: &Arc<WindowWorkspace>,
    ) -> Result<ResidentInitialization<'_>> {
        let mut init = self.service.begin_initialization(root)?;
        init.retain_completion_owner(host.clone())?;
        Ok(init)
    }

    pub(super) async fn settle<'a>(
        &self,
        init: ResidentInitialization<'_>,
        leases: impl Iterator<Item = &'a ResidentLease>,
    ) -> Result<()> {
        init.require_service(&self.service)?;
        init.complete_sync_buffers(leases).await
    }

    pub(super) fn arm(
        &self,
        root: u64,
        accesses: &[(ResidentLease, DeviceAccess)],
        host: &Arc<WindowWorkspace>,
    ) -> Result<ResidentSubmission<'_>> {
        let mut flight = self.service.submit(root, accesses)?;
        flight.retain_completion_owner(host.clone())?;
        Ok(flight)
    }
}

pub(super) fn append_status(read: &[Bytes]) -> Result<()> {
    if read.len() != 1 || read[0][..] != [0; 4] {
        return Err(Error::State("HIP bank append status".into()));
    }
    Ok(())
}

pub(super) fn validate_readout(bytes: &[Bytes], count: usize, len: usize) -> Result<()> {
    if count == 0
        || bytes.len() != count
        || bytes[1..]
            .iter()
            .any(|status| status.iter().any(|&b| b != 0))
        || bytes[0].len() != len * 4
        || bytes[0]
            .as_chunks::<4>()
            .0
            .iter()
            .any(|word| !f32::from_le_bytes(*word).is_finite())
    {
        return Err(Error::State("HIP window status or nonfinite output".into()));
    }
    Ok(())
}

/// First read is the finite result, followed by sticky status planes.
pub(super) async fn finish(
    flight: ResidentSubmission<'_>,
    outputs: &[ResidentLease],
    back: &[ResidentReadback],
    len: usize,
    cancelled: &AtomicBool,
) -> Result<Bytes> {
    finish_checked(flight, outputs, back, cancelled, |bytes| {
        validate_readout(bytes, back.len(), len)
    })
    .await
}

pub(super) async fn finish_checked(
    flight: ResidentSubmission<'_>,
    outputs: &[ResidentLease],
    back: &[ResidentReadback],
    cancelled: &AtomicBool,
    validate: impl FnOnce(&[Bytes]) -> Result<()>,
) -> Result<Bytes> {
    finish_or_discard(flight, outputs, back, cancelled, |bytes| {
        validate(bytes)?;
        Ok(None)
    })
    .await
}

pub(super) async fn finish_or_discard(
    flight: ResidentSubmission<'_>,
    outputs: &[ResidentLease],
    back: &[ResidentReadback],
    cancelled: &AtomicBool,
    validate: impl FnOnce(&[Bytes]) -> Result<Option<Error>>,
) -> Result<Bytes> {
    let mut read = finish_many(flight, outputs, back, cancelled, validate).await?;
    Ok(read.swap_remove(0))
}

/// Finite output planes followed by one sticky word shared by the chain.
pub(super) async fn finish_activated(
    flight: ResidentSubmission<'_>,
    outputs: &[ResidentLease],
    back: &[ResidentReadback],
    cancelled: &AtomicBool,
    vector: bool,
) -> Result<Vec<Bytes>> {
    use crate::program_kernels::OUTSIDE_INTERVAL;
    let mut results = finish_many(flight, outputs, back, cancelled, |read| {
        if read.len() != outputs.len() + 1 {
            return Err(Error::State("HIP activation readback extent".into()));
        }
        // Physical readback checks each exact byte extent. Validate every
        // output even for cancellation or a lone vector interval refusal.
        let (values, status) = read.split_at(outputs.len());
        for (bytes, output) in values.iter().zip(outputs) {
            physical::validate_readout(std::slice::from_ref(bytes), 1, output.bytes() / 4)?;
        }
        if vector && status[0][..] == OUTSIDE_INTERVAL.to_le_bytes() {
            return Ok(Some(Error::Unsupported(
                "HIP vector SiLU outside the qualified interval".into(),
            )));
        }
        if status[0][..] != [0; 4] {
            return Err(Error::State("HIP activation chain status".into()));
        }
        Ok(None)
    })
    .await?;
    results.pop();
    Ok(results)
}

pub(super) async fn finish_many(
    flight: ResidentSubmission<'_>,
    outputs: &[ResidentLease],
    back: &[ResidentReadback],
    cancelled: &AtomicBool,
    validate: impl FnOnce(&[Bytes]) -> Result<Option<Error>>,
) -> Result<Vec<Bytes>> {
    let (_ready, read) = flight
        .complete_or_discard_with_readback(outputs, back, |bytes| {
            // Cancellation must not mask an invalid numerical certificate.
            let refusal = validate(bytes)?;
            if cancelled.load(Ordering::Acquire) {
                return Ok(Some(Error::State("cancelled after window dispatch".into())));
            }
            Ok(refusal)
        })
        .await?;
    Ok(read)
}
