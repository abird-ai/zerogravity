//! Response-scoped capabilities only: no run owner, receipt, or output is stored.
use super::super::local_error;
use crate::{
    client::{
        RunCancellation,
        adapter::{ErrorInfo, RunRef},
    },
    native::{CancelToken, MAX_REQUESTS},
};
use std::sync::{Arc, Mutex};

// Deliberately no Debug implementation for capability-bearing containers.
struct Entry {
    reference: RunRef,
    token: CancelToken,
    cancellation: RunCancellation,
}
struct State {
    closed: bool,
    entries: [Option<Entry>; MAX_REQUESTS],
}
pub(in crate::native::server) struct Cancellations {
    state: Mutex<State>,
}
impl Cancellations {
    pub(in crate::native::server) fn new() -> Self {
        Self {
            state: Mutex::new(State {
                closed: false,
                entries: std::array::from_fn(|_| None),
            }),
        }
    }
    pub(super) fn register(
        self: &Arc<Self>,
        reference: RunRef,
        token: CancelToken,
        cancellation: RunCancellation,
    ) -> Result<Registration, ErrorInfo> {
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        if state.closed {
            return Err(local_error(503, "host_closed", "Native host is closing"));
        }
        let Some(slot) = state.entries.iter().position(Option::is_none) else {
            return Err(local_error(
                429,
                "request_capacity",
                "Native request capacity reached",
            ));
        };
        state.entries[slot] = Some(Entry {
            reference,
            token,
            cancellation,
        });
        Ok(Registration {
            registry: self.clone(),
            slot,
        })
    }
    pub(super) fn request(&self, reference: &RunRef, token: CancelToken) -> bool {
        let state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        let Some(entry) = state
            .entries
            .iter()
            .flatten()
            .find(|entry| entry.token.matches(token) && entry.reference == *reference)
        else {
            return false;
        };
        entry.cancellation.request()
    }
    pub(in crate::native::server) fn close(&self) {
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        state.closed = true;
        for entry in &mut state.entries {
            if let Some(entry) = entry.take() {
                entry.cancellation.request();
            }
        }
    }
}

pub(super) struct Registration {
    registry: Arc<Cancellations>,
    slot: usize,
}
impl Drop for Registration {
    fn drop(&mut self) {
        self.registry
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .entries[self.slot] = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::{ModelReference, RunHandle};
    use std::task::Waker;

    fn reference() -> RunRef {
        RunRef {
            service_id: 7,
            request_id: 11,
            model: ModelReference {
                alias: "model".into(),
                registration_id: 5,
                service_id: 7,
            },
            task: None,
        }
    }
    fn token() -> CancelToken {
        serde_json::from_str(r#""0123456789abcdef0123456789abcdef""#).unwrap()
    }
    #[test]
    fn cancellation_is_exact_response_and_host_scoped() {
        let registry = Arc::new(Cancellations::new());
        let other_host = Cancellations::new();
        let (handle, completion) = RunHandle::new(Waker::noop().clone());
        let registration = registry
            .register(reference(), token(), handle.cancel_control())
            .unwrap();
        let mut wrong = reference();
        wrong.model.registration_id += 1;
        assert!(!registry.request(&wrong, token()));
        let wrong_token = serde_json::from_str(r#""00000000000000000000000000000000""#).unwrap();
        assert!(!registry.request(&reference(), wrong_token));
        assert!(!other_host.request(&reference(), token()));
        assert!(!completion.cancel_requested());
        assert!(registry.request(&reference(), token()));
        assert!(completion.cancel_requested());
        drop(registration);
        assert!(!registry.request(&reference(), token()));

        let (next, completion) = RunHandle::new(Waker::noop().clone());
        let _registration = registry
            .register(reference(), token(), next.cancel_control())
            .unwrap();
        registry.close();
        assert!(completion.cancel_requested());
        assert!(!registry.request(&reference(), token()));
        assert!(
            registry
                .register(reference(), token(), next.cancel_control())
                .is_err()
        );
    }
    #[test]
    fn weak_entries_never_retain_a_run_owner_or_invent_terminal_cancellation() {
        let registry = Arc::new(Cancellations::new());
        let (handle, completion) = RunHandle::new(Waker::noop().clone());
        let _registration = registry
            .register(reference(), token(), handle.cancel_control())
            .unwrap();
        completion.publish(Err(crate::runtime::text::ServiceError::new(
            500, "test", "test",
        )));
        assert!(!registry.request(&reference(), token()));
        drop(handle);
        drop(completion);
        assert!(!registry.request(&reference(), token()));
    }
}
