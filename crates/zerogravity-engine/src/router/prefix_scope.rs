//! One listener-generation producer barrier over the original admitted queue
//! and model registry. It owns neither a model nor a second request registry.
use super::{ServiceError, Work, pending::PendingQueue, registry::Models};
use crate::state_cache::{PrefixCacheEviction, PrefixSharingScope};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::Duration;

/// Trusted request scope. Direct SDK callers retain their explicit semantic
/// key; an HTTP listener carries its separately issued lifetime owner.
#[derive(Clone)]
pub struct PrefixRequestScope(Scope);
#[derive(Clone)]
enum Scope {
    Explicit(PrefixSharingScope),
    Listener(Arc<Inner>),
}
impl From<PrefixSharingScope> for PrefixRequestScope {
    fn from(scope: PrefixSharingScope) -> Self {
        Self(Scope::Explicit(scope))
    }
}
impl PrefixRequestScope {
    pub(super) fn admit(
        self,
        models: &Arc<dyn Models>,
        queue: &Arc<PendingQueue<Work>>,
    ) -> Result<(PrefixSharingScope, Option<ScopedProducer>), ServiceError> {
        match self.0 {
            Scope::Explicit(key) => Ok((key, None)),
            Scope::Listener(scope) => {
                let key = scope.key;
                let producer = scope.admit(models, queue)?;
                Ok((key, Some(producer)))
            }
        }
    }
}

struct Binding {
    models: Weak<dyn Models>,
    queue: Weak<PendingQueue<Work>>,
}
#[derive(Default)]
struct State {
    binding: Option<Binding>,
    active: usize,
    closed: bool,
}
struct Inner {
    key: PrefixSharingScope,
    state: Mutex<State>,
    changed: Condvar,
}
/// Issued exactly once per authenticated listener generation, after its
/// original ingress charge. Clones authorize admission, not producer credit.
/// Never expose this key as a user- or client-selectable reuse namespace.
pub struct ListenerPrefixScope(Arc<Inner>);
impl ListenerPrefixScope {
    pub fn allocation_bytes() -> u64 {
        // Single Arc and its bounded inline state; no per-request allocation.
        (std::mem::size_of::<Inner>() + 2 * std::mem::size_of::<usize>() + 64) as u64
    }
    pub fn fresh() -> crate::Result<Self> {
        Ok(Self(Arc::new(Inner {
            key: PrefixSharingScope::fresh()?,
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
        })))
    }
    pub fn request(&self) -> PrefixRequestScope {
        PrefixRequestScope(Scope::Listener(self.0.clone()))
    }
}
impl Inner {
    fn admit(
        self: Arc<Self>,
        models: &Arc<dyn Models>,
        queue: &Arc<PendingQueue<Work>>,
    ) -> Result<ScopedProducer, ServiceError> {
        let mut state = self.state.lock().expect("listener prefix scope");
        if state.closed {
            return Err(ServiceError::new(
                503,
                "prefix_scope_retired",
                "listener prefix scope is retired",
            ));
        }
        // A listener may survive model reload. Rebind only when the old
        // registry has actually disappeared, never span two live routers.
        let current = Arc::downgrade(models);
        if let Some(binding) = &state.binding
            && binding.models.strong_count() != 0
            && !binding.models.ptr_eq(&current)
        {
            return Err(ServiceError::new(
                409,
                "prefix_scope_owner",
                "listener scope belongs to another live registry",
            ));
        }
        state.active = state.active.checked_add(1).ok_or_else(|| {
            ServiceError::new(
                503,
                "prefix_scope_capacity",
                "listener producer count exhausted",
            )
        })?;
        state.binding = Some(Binding {
            models: current,
            queue: Arc::downgrade(queue),
        });
        drop(state);
        Ok(ScopedProducer(self))
    }
}
impl ListenerPrefixScope {
    /// Sole accept owner calls this after stopping ingress and joining all
    /// protocol tasks (which cancel their receipts). Never hold a runtime,
    /// model, queue or cache lock across the producer wait. The original
    /// registry, even during concurrent unload, owns prefix invalidation.
    /// A synchronous worker callback cannot wait on its own producer.
    /// Leave ownership with the listener so it can still run the barrier.
    pub fn retire(&self) -> Result<PrefixCacheEviction, ServiceError> {
        if super::on_worker_thread() {
            return Err(ServiceError::new(
                409,
                "prefix_scope_worker",
                "cannot retire a listener prefix scope from an engine worker",
            ));
        }
        let mut state = self.0.state.lock().expect("listener prefix scope");
        if state.closed {
            return Err(ServiceError::new(
                409,
                "prefix_scope_retired",
                "listener prefix retirement already started",
            ));
        }
        state.closed = true;
        while state.active != 0 {
            let queue = state
                .binding
                .as_ref()
                .and_then(|binding| binding.queue.upgrade());
            drop(state);
            if let Some(queue) = queue {
                // Dropping a sender can synchronously wake a client while
                // the retired job still holds its model reader. Refuse self-join
                // and selective unload just as on the worker.
                let _worker = super::WorkerScope::enter();
                queue.sweep(Work::is_cancelled)?;
            }
            state = self.0.state.lock().expect("listener prefix scope");
            if state.active != 0 {
                // A simultaneous sweep may briefly own the spare ring. Retry
                // that bounded cancellation operation, not model execution.
                state = self
                    .0
                    .changed
                    .wait_timeout(state, Duration::from_millis(20))
                    .expect("listener prefix retirement")
                    .0;
            }
        }
        let binding = state.binding.take();
        drop(state);
        match binding.and_then(|binding| binding.models.upgrade()) {
            Some(models) => models.invalidate_prefix_scope(self.0.key),
            None => Ok(PrefixCacheEviction::default()), // original registry retired
        }
    }
}

/// Move from Scheduled to Active. Drop only after the row's state and
/// original model reader, including terminal retention and every error path.
pub struct ScopedProducer(Arc<Inner>);
impl Drop for ScopedProducer {
    fn drop(&mut self) {
        let mut state = self
            .0
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.active -= 1;
        if state.active == 0 {
            self.0.changed.notify_all();
        }
    }
}
