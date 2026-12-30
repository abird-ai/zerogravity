//! A model owns one device namespace. Each active row borrows its projector
//! and source together, and owns its own publication authority and state banks.
use super::{
    AllocationClass, Arc, AtomicBool, Error, GlobalResourceLease, GreedySession, Native, Result,
    Service, ServingHost, arc_owner_bytes, execution_error,
};
use crate::gpu::{HipWindowProjector, ResidentPhysical};
use std::sync::Mutex;
use yoke::{Yoke, Yokeable};
use zerogravity_core::resource_arbiter::ResourceOwner;
use zerogravity_model_qwen35::qwen4::GreedyStep;

pub(super) const PREFILL: usize = 1;

pub(crate) struct HipPlacement {
    pub physical: Arc<ResidentPhysical>,
    pub model_bytes: usize,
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
        let projector = HipWindowProjector::attach(
            &placement.physical,
            native.model().source(),
            ResourceOwner::new(alias, "hip")?,
            placement.model_bytes,
        )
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

    pub(super) fn open(&self, context: usize, cancelled: &AtomicBool) -> Result<Session> {
        let execution = self
            .0
            .lock()
            .map_err(|_| Error::State("HIP owner poisoned".into()))?
            .clone()
            .ok_or_else(|| Error::State("HIP owner retired".into()))?;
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
