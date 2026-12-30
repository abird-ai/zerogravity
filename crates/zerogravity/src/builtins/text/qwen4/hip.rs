//! A model owns one device namespace. Each active row borrows its projector
//! and source together, and owns its own publication authority and state banks.
use super::{
    AllocationClass, Arc, AtomicBool, Error, GlobalResourceLease, GreedySession, Native, Result,
    Service, ServingHost, arc_owner_bytes, check_cancelled, execution_error,
};
use crate::{gpu::HipWindowProjector, loading::qwen_source::HipWindowAdmission};
use std::sync::Mutex;
use yoke::{Yoke, Yokeable};
use zerogravity_artifacts::source_weights::WindowProjector;
use zerogravity_core::resource_arbiter::{PhysicalDeviceKey, ResourceOwner};
use zerogravity_model_qwen35::qwen4::GreedyStep;

pub(super) const PREFILL: usize = 1;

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

pub(super) struct Owner(Mutex<Option<Arc<Execution>>>);

impl Owner {
    pub(super) fn attach(
        placement: HipPlacement,
        host: &ServingHost,
        alias: &str,
        native: &Arc<Native>,
        context: usize,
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
        let projector =
            HipWindowProjector::attach(&physical, native.model().source(), owner, model_bytes)
                .map_err(|e| execution_error(e, cancelled))?;
        // Probe the actual projected layout, not a CPU root. Admission is
        // repeated on open under the then-current host and device pressure.
        let probe = native
            .model()
            .projected_session(context, &projector, cancelled)
            .map(drop);
        if let Err(e) = probe {
            projector.shutdown()?;
            return Err(execution_error(e, cancelled));
        }
        Ok(Self(Mutex::new(Some(Arc::new(Execution {
            projector,
            native: native.clone(),
            _lease: lease,
        })))))
    }

    fn with_execution<T>(&self, f: impl FnOnce(&Arc<Execution>) -> Result<T>) -> Result<T> {
        let slot = self
            .0
            .lock()
            .map_err(|_| Error::State("HIP owner poisoned".into()))?;
        let execution = slot
            .as_ref()
            .ok_or_else(|| Error::State("HIP owner retired".into()))?;
        f(execution)
    }

    pub(super) fn device(&self) -> Result<PhysicalDeviceKey> {
        self.with_execution(|execution| execution.projector.physical_key())
    }

    pub(super) fn open(&self, context: usize, cancelled: &AtomicBool) -> Result<Session> {
        let execution = self.with_execution(|execution| Ok(execution.clone()))?;
        Yoke::<Bound<'static>, _>::try_attach_to_cart(execution, |cart| {
            cart.native
                .projected_greedy_session(&cart.projector, context, PREFILL, cancelled)
                .map(Bound)
        })
        .map(Session)
    }

    pub(super) fn pending(&self) -> bool {
        !self.0.lock().is_ok_and(|slot| slot.is_none())
    }

    pub(super) fn retire(&self) -> Result<()> {
        let mut slot = self
            .0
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
