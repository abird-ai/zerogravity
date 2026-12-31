//! A model owns one device namespace. Each active row borrows its projector
//! and source together, and owns its own publication authority and state banks.
use super::{
    AllocationClass, Arc, AtomicBool, Error, GlobalResourceLease, GreedySession, LayerDevice,
    ModelMemory, Native, Result, Service, ServingHost, TextConfig, arc_owner_bytes,
    check_cancelled, execution_error,
};
use crate::{gpu::HipWindowProjector, loading::qwen_source::HipWindowAdmission};
use std::sync::Mutex;
use yoke::{Yoke, Yokeable};
use zerogravity_artifacts::source_weights::WindowProjector;
use zerogravity_core::resource_arbiter::ResourceOwner;
use zerogravity_model_qwen35::qwen4::GreedyStep;

pub(crate) enum HipPlacement {
    Deferred(HipWindowAdmission),
    #[cfg(test)]
    Admitted {
        physical: Arc<crate::gpu::ResidentPhysical>,
        model_bytes: usize,
    },
}

impl From<HipWindowAdmission> for HipPlacement {
    fn from(admission: HipWindowAdmission) -> Self {
        Self::Deferred(admission)
    }
}

struct Execution {
    projector: HipWindowProjector,
    native: Arc<Native>,
    _lease: GlobalResourceLease,
}

pub(super) struct Owner {
    pub(super) prefill: usize,
    execution: Mutex<Option<Arc<Execution>>>,
}

// One worker, one flight at a time. Leave room inside the provider for
// packed tiles, activations and attention scratch beside all live banks.
const TURN_BYTES: usize = HipWindowProjector::TURN_BYTES;

fn protected_bytes(banks: usize, capacity: usize) -> Result<usize> {
    let required = banks
        .checked_add(TURN_BYTES)
        .ok_or_else(|| Error::Limit("Qwen4 HIP active state overflow".into()))?;
    if required > capacity {
        return Err(Error::resource(
            "HIP memory",
            "Qwen4 active banks and one window turn",
            required as u64,
            capacity as u64,
        ));
    }
    Ok(required)
}

impl Owner {
    pub(super) fn attach(
        placement: HipPlacement,
        host: &ServingHost,
        alias: &str,
        native: &Arc<Native>,
        config: &TextConfig,
        cancelled: &AtomicBool,
    ) -> Service<Self> {
        let lease = host.admit(
            alias,
            "hip-adapter",
            AllocationClass::ImmutableWeights,
            arc_owner_bytes::<Execution>()?,
        )?;
        let owner = ResourceOwner::new(alias, "hip")?;
        check_cancelled(cancelled)?;
        HipWindowAdmission::check_context(
            config.max_context,
            native.model().config().indexer_compress_ratio,
        )?;
        let (physical, model_bytes) = match placement {
            HipPlacement::Deferred(admission) => admission
                .open()
                .map_err(|e| execution_error(e, cancelled))?,
            #[cfg(test)]
            HipPlacement::Admitted {
                physical,
                model_bytes,
            } => (physical, model_bytes),
        };
        check_cancelled(cancelled)?;
        // Fill a projection tile for one slot. Keep the existing shorter
        // turn when another request may need the worker.
        let prefill = if config.active_per_worker == 1 { 16 } else { 8 };
        // Measure all banks together, then release the rows before weight placement.
        let probe = |projector: &HipWindowProjector| {
            let active = config.active_per_worker;
            let source = native.model().source();
            let _storage = source.reserve_workspace(active * size_of::<GreedySession<'_>>())?;
            let mut rows = Vec::with_capacity(active);
            for i in 0..active {
                rows.push(native.projected_greedy_session(
                    projector,
                    config.max_context,
                    prefill,
                    cancelled,
                )?);
                if i == 0 && active > 1 {
                    // Refuse an impossible layout before initializing more rows.
                    let banks = projector
                        .resident_bytes()?
                        .checked_mul(active)
                        .ok_or_else(|| Error::Limit("Qwen4 HIP active state overflow".into()))?;
                    protected_bytes(banks, model_bytes)?;
                }
            }
            // One staging/bounce allowance, separate from HIP's retained host workspace.
            let _transfer = source.reserve_transfer_workspace(4 * TURN_BYTES)?;
            protected_bytes(projector.resident_bytes()?, model_bytes)
        };
        let projector = HipWindowProjector::attach(
            &physical,
            native.model(),
            owner,
            model_bytes,
            cancelled,
            probe,
        )
        .map_err(|e| execution_error(e, cancelled))?;
        Ok(Self {
            prefill,
            execution: Mutex::new(Some(Arc::new(Execution {
                projector,
                native: native.clone(),
                _lease: lease,
            }))),
        })
    }

    fn with_execution<T>(&self, f: impl FnOnce(&Arc<Execution>) -> Result<T>) -> Result<T> {
        let slot = self
            .execution
            .lock()
            .map_err(|_| Error::State("HIP owner poisoned".into()))?;
        let execution = slot
            .as_ref()
            .ok_or_else(|| Error::State("HIP owner retired".into()))?;
        f(execution)
    }

    pub(super) fn placement(&self) -> Result<(LayerDevice, ModelMemory)> {
        self.with_execution(|execution| {
            let projector = &execution.projector;
            let device = projector.physical_key()?;
            let memory = ModelMemory::WindowedText {
                device: device.clone(),
                resident_bytes: projector.resident_bytes()?,
                resident_weight_bytes: projector.resident_weight_bytes(),
                streamed_weight_bytes: projector.streamed_weight_bytes(),
            };
            Ok((LayerDevice::Device { device }, memory))
        })
    }

    pub(super) fn open(&self, context: usize, cancelled: &AtomicBool) -> Result<Session> {
        let execution = self.with_execution(|execution| Ok(execution.clone()))?;
        Yoke::<Bound<'static>, _>::try_attach_to_cart(execution, |cart| {
            cart.native
                .projected_greedy_session(&cart.projector, context, self.prefill, cancelled)
                .map(Bound)
        })
        .map(Session)
    }

    pub(super) fn pending(&self) -> bool {
        !self.execution.lock().is_ok_and(|slot| slot.is_none())
    }

    pub(super) fn retire(&self) -> Result<()> {
        let mut slot = self
            .execution
            .lock()
            .map_err(|_| Error::State("HIP owner poisoned".into()))?;
        let Some(owner) = slot.take() else {
            return Ok(());
        };
        let execution = Arc::try_unwrap(owner).map_err(|owner| {
            *slot = Some(owner);
            Error::State("HIP sessions still active after worker join".into())
        })?;
        drop(slot);
        execution.projector.shutdown()
    }
}

#[derive(Yokeable)]
struct Bound<'a>(GreedySession<'a>);

pub(super) struct Session(Yoke<Bound<'static>, Arc<Execution>>);

impl Session {
    pub(super) fn current(&self) -> &GreedySession<'_> {
        &self.0.get().0
    }

    pub(super) fn step(
        &mut self,
        prompt: &mut Vec<u32>,
        cancelled: &Arc<AtomicBool>,
    ) -> Result<GreedyStep> {
        // Yoke requires a 'static closure. Move the prompt in and back, not
        // a second copy of its admitted storage.
        let ids = std::mem::take(prompt);
        let flag = Arc::clone(cancelled);
        let (ids, result) = self.0.with_mut_return(move |state| {
            let result = state.0.step(&ids, &flag);
            (ids, result)
        });
        *prompt = ids;
        result
    }
}

#[test]
fn active_banks_share_one_turn_but_not_state() {
    let bank = 200 << 20;
    let bytes = 2 * bank + TURN_BYTES;
    assert_eq!(protected_bytes(2 * bank, bytes).unwrap(), bytes);
    assert!(matches!(
        protected_bytes(2 * bank, bytes - 1),
        Err(Error::Resource(_))
    ));
    assert!(protected_bytes(usize::MAX, bytes).is_err());
}
