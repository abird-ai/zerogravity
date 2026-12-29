//! One fair slot from admission through positive physical completion. The
//! future owns every temporary lease so drops precede slot retirement. Armed
//! guards quarantine any upload or launch with unknown completion.
use super::*;
use crate::resident_leases::{
    ResidentInitialization, ResidentLease, ResidentReadback, ResidentSubmission,
};
use zerogravity_artifacts::source_weights::WindowWorkspace;

impl HipWindowProjector {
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
        if fresh > service.remaining_capacity()? {
            return Err(Error::Limit(
                "window operation exceeds model envelope".into(),
            ));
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
        let handles = leases.map(ResidentLease::handle).collect::<Vec<_>>();
        self.service
            .client()
            .sync_buffers(&handles)
            .await
            .map_err(|e| Error::State(format!("HIP window allocation or upload: {e}")))?;
        drop(init.complete_sync().await?);
        Ok(())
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
    let validate = |bytes: &[Bytes]| validate_readout(bytes, back.len(), len);
    if cancelled.load(Ordering::Acquire) {
        validate(&flight.retire_cancelled_with_readback(back).await?)?;
        return Err(Error::State("cancelled after window dispatch".into()));
    }
    let (_ready, mut read) = flight
        .complete_with_readback(outputs, back, validate)
        .await?;
    Ok(read.swap_remove(0))
}
