//! Embedded application owner. Management joins independently of client polling.
use crate::{Runtime, RuntimeBuilder, control::ControlError, runtime::text::ServiceError};
use std::{
    future::Future,
    path::PathBuf,
    pin::Pin,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    task::{Context, Poll, Waker},
    thread::{self, JoinHandle},
};

pub(crate) mod activations;
pub use activations::{
    ActivationFailure, ActivationIntent, ActivationRef, ActivationSnapshot, ActivationState,
    ActivationStatus,
};
pub(crate) mod collector;
pub(crate) mod operations;
pub(crate) mod preparations;
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
pub use preparations::PreparationState;
pub use preparations::{
    PreparationFailure, PreparationRef, PreparationSnapshot, PreparationStatus,
};
pub(crate) mod tasks;
pub use operations::{
    CancelStatus, ExpiryReason, OperationId, OperationKind, OperationPage, OperationRetention,
    OperationSnapshot, OperationState, RetainedResult, RetainedValue, TerminalState,
};

pub type Result<T> = std::result::Result<T, ControlError>;
type Work = Box<dyn FnOnce(&Runtime, &Arc<AtomicBool>) + Send>;

enum Command {
    Work(Work, Arc<AtomicBool>),
    Shutdown(Arc<Completion<()>>),
}
struct Admission {
    closed: bool,
    busy: bool,
    active_cancel: Option<Arc<AtomicBool>>,
    sender: mpsc::Sender<Command>,
}
pub(crate) struct Shared {
    pub(crate) id: u64,
    pub(crate) runtime: Runtime,
    admission: Mutex<Admission>,
    pub(crate) collector: collector::Handle,
    pub(crate) operations: Arc<operations::Registry>,
    pub(crate) authoring: crate::authoring::Registry,
    pub(crate) tasks: tasks::PreparedTasks,
    pub(crate) recipes: Option<crate::authoring::RecipeStore>,
    pub(crate) operational: crate::operational::Log,
}
/// One application owner; dropping a client view never closes this owner.
/// Explicit shutdown joins cleanup and returns its outcome. Drop requests
/// cleanup on the management worker without waiting on the caller's executor.
pub struct Service {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
}
pub struct ServiceBuilder {
    runtime: RuntimeBuilder,
    retention: OperationRetention,
    authoring: crate::authoring::AuthoringLimits,
    recipes: Option<(PathBuf, crate::authoring::RecipeStoreLimits)>,
    max_collected_runs: usize,
    operational: Option<crate::operational::Log>,
}
impl Default for ServiceBuilder {
    fn default() -> Self {
        Self {
            runtime: Runtime::builder().limits(crate::runtime::SchedulerLimits {
                max_active: 32 * crate::runtime::text::MAX_ACTIVE_PER_WORKER,
                max_queued: None,
                ..Default::default()
            }),
            retention: OperationRetention::default(),
            authoring: crate::authoring::AuthoringLimits::default(),
            recipes: None,
            max_collected_runs: 256,
            operational: None,
        }
    }
}
impl ServiceBuilder {
    pub fn runtime_builder(mut self, runtime: RuntimeBuilder) -> Self {
        self.runtime = runtime;
        self
    }
    pub fn operational(mut self, log: crate::operational::Log) -> Self {
        self.operational = Some(log);
        self
    }
    pub fn operation_retention(mut self, retention: OperationRetention) -> Self {
        self.retention = retention;
        self
    }
    pub fn authoring_limits(mut self, limits: crate::authoring::AuthoringLimits) -> Self {
        self.authoring = limits;
        self
    }
    /// Explicit durable recipe store. Its parent directory must already exist.
    pub fn recipe_store(
        mut self,
        path: impl Into<PathBuf>,
        limits: crate::authoring::RecipeStoreLimits,
    ) -> Self {
        self.recipes = Some((path.into(), limits));
        self
    }
    pub fn max_collected_runs(mut self, limit: usize) -> Self {
        self.max_collected_runs = limit;
        self
    }
    pub async fn build(self) -> Result<Service> {
        self.build_blocking()
    }
    pub fn build_blocking(self) -> Result<Service> {
        let retention = self.retention.validate()?;
        let recipes = self
            .recipes
            .map(|(path, limits)| crate::authoring::RecipeStore::open(path, limits))
            .transpose()?;
        let builder = match self.operational {
            Some(log) => self.runtime.operational(log),
            None => self.runtime,
        };
        let runtime = builder.build()?;
        let operational = runtime.operational().clone();
        let (sender, receiver) = mpsc::channel();
        let id = new_service_id()?;
        let authoring = crate::authoring::Registry::new(id, self.authoring)?;
        let mut collector = collector::Collector::start(self.max_collected_runs)?;
        let collector_handle = collector.handle();
        let shared = Arc::new(Shared {
            id,
            runtime,
            admission: Mutex::new(Admission {
                closed: false,
                busy: false,
                active_cancel: None,
                sender,
            }),
            collector: collector_handle,
            operations: Arc::new(operations::Registry::new(id, retention)),
            authoring,
            tasks: tasks::PreparedTasks::new(self.authoring),
            recipes,
            operational,
        });
        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("zg-management".into())
            .spawn(move || {
                while let Ok(command) = receiver.recv() {
                    match command {
                        Command::Work(work, cancel) => {
                            work(&worker_shared.runtime, &cancel);
                        }
                        Command::Shutdown(completion) => {
                            worker_shared.authoring.clear();
                            worker_shared.tasks.clear();
                            completion.publish(shutdown_owned(
                                &worker_shared.runtime,
                                &mut collector,
                                &worker_shared.operational,
                            ));
                            return;
                        }
                    }
                }
                worker_shared.authoring.clear();
                worker_shared.tasks.clear();
                let _ = shutdown_owned(
                    &worker_shared.runtime,
                    &mut collector,
                    &worker_shared.operational,
                );
            })
            .map_err(crate::Error::Io)?;
        Ok(Service {
            shared,
            worker: Some(worker),
        })
    }
}
/// A reference namespace, never authorization. OS randomness prevents a process
/// restart from deterministically reissuing old durable command intents. Keep
/// issued values exactly representable by JSON clients using IEEE-754 numbers.
fn new_service_id() -> Result<u64> {
    loop {
        let mut bytes = [0; 8];
        getrandom::fill(&mut bytes)
            .map_err(|error| crate::Error::State(format!("service identity entropy: {error}")))?;
        let id = u64::from_ne_bytes(bytes) & ((1_u64 << 53) - 1);
        if id != 0 {
            return Ok(id);
        }
    }
}
impl Service {
    pub fn builder() -> ServiceBuilder {
        ServiceBuilder::default()
    }
    pub async fn embedded() -> Result<Self> {
        Self::builder().build().await
    }
    pub fn embedded_blocking() -> Result<Self> {
        Self::builder().build_blocking()
    }
    /// Advanced borrowed runtime view; the Service remains the shutdown owner.
    pub fn runtime(&self) -> &Runtime {
        &self.shared.runtime
    }
    pub fn client(&self) -> crate::client::Client {
        crate::client::Client::new(Arc::clone(&self.shared))
    }
    fn begin_shutdown(&mut self) -> Result<Operation<()>> {
        let completion = Arc::new(Completion::default());
        let mut admission = self
            .shared
            .admission
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if admission.closed {
            return Err(closed());
        }
        admission.closed = true;
        self.shared.collector.request_stop();
        if let Some(cancel) = &admission.active_cancel {
            cancel.store(true, Ordering::Release);
        }
        admission
            .sender
            .send(Command::Shutdown(Arc::clone(&completion)))
            .map_err(|_| disconnected())?;
        Ok(Operation {
            completion,
            id: None,
            cancel: None,
        })
    }
    pub async fn shutdown(mut self) -> Result<()> {
        let operation = self.begin_shutdown()?;
        let result = operation.await;
        let joined = self.join();
        result.and(joined)
    }
    pub fn shutdown_blocking(mut self) -> Result<()> {
        let operation = self.begin_shutdown()?;
        let result = operation.wait();
        let joined = self.join();
        result.and(joined)
    }
    fn join(&mut self) -> Result<()> {
        if let Some(worker) = self.worker.take() {
            worker.join().map_err(|_| {
                ControlError::Core(crate::Error::State(
                    "service management worker panicked".into(),
                ))
            })?;
        }
        Ok(())
    }
}
impl Drop for Service {
    fn drop(&mut self) {
        if self.worker.is_some() {
            let _ = self.begin_shutdown();
            // The supervisor retains all owners through cleanup if explicit joining is abandoned.
            self.worker.take();
        }
    }
}
fn shutdown_owned(
    runtime: &Runtime,
    collector: &mut collector::Collector,
    operational: &crate::operational::Log,
) -> Result<()> {
    collector.request_stop();
    let mut failures = Vec::new();
    #[cfg(feature = "serve")]
    match runtime.control().serving() {
        Ok(
            crate::control::ServeSummary::Listening { binding, .. }
            | crate::control::ServeSummary::Finished { binding },
        ) => {
            if let Err(error) = runtime.control().stop_serving(binding.generation) {
                failures.push(error);
            }
        }
        Ok(crate::control::ServeSummary::Transitioning) => failures.push(crate::Error::State(
            "control listener transition active during shutdown".into(),
        )),
        Ok(_) => {}
        Err(error) => failures.push(error),
    }
    if let Err(error) = runtime.shutdown() {
        failures.push(error);
    }
    if let Err(error) = collector.join() {
        failures.push(error.into_core());
    }
    if let Err(error) = operational.flush() {
        failures.push(crate::Error::Io(error));
    }
    match failures.len() {
        0 => Ok(()),
        1 => Err(ControlError::Core(failures.remove(0))),
        _ => Err(ControlError::Core(crate::Error::State(
            failures
                .into_iter()
                .map(|error| error.to_string())
                .collect::<Vec<_>>()
                .join("; cleanup: "),
        ))),
    }
}
impl Shared {
    pub(crate) fn require_open(&self) -> Result<()> {
        let admission = self.admission.lock().unwrap_or_else(|e| e.into_inner());
        if admission.closed {
            Err(closed())
        } else {
            Ok(())
        }
    }
    #[cfg(test)]
    pub(crate) fn submit<T: Send + 'static>(
        self: &Arc<Self>,
        work: impl FnOnce(&Runtime, &Arc<AtomicBool>) -> Result<T> + Send + 'static,
    ) -> Operation<T> {
        self.submit_with(None, None, work, |_| RetainedValue::Done)
    }
    pub(crate) fn submit_recorded<T: Send + 'static>(
        self: &Arc<Self>,
        kind: OperationKind,
        work: impl FnOnce(&Runtime, &Arc<AtomicBool>) -> Result<T> + Send + 'static,
        project: impl FnOnce(&T) -> RetainedValue + Send + 'static,
    ) -> Operation<T> {
        self.submit_with(Some(kind), None, work, project)
    }
    pub(crate) fn submit_with<T: Send + 'static>(
        self: &Arc<Self>,
        kind: Option<OperationKind>,
        cancel: Option<Arc<AtomicBool>>,
        work: impl FnOnce(&Runtime, &Arc<AtomicBool>) -> Result<T> + Send + 'static,
        project: impl FnOnce(&T) -> RetainedValue + Send + 'static,
    ) -> Operation<T> {
        self.submit_reserved_with(None, kind, cancel.unwrap_or_default(), work, project)
            .0
    }
    pub(crate) fn reserve_recorded(
        self: &Arc<Self>,
        kind: OperationKind,
    ) -> Result<ReservedOperation> {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut admission = self
            .admission
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if admission.closed {
            return Err(closed());
        }
        if admission.busy {
            return Err(ServiceError::new(
                409,
                "management_busy",
                "another management operation is active",
            )
            .into());
        }
        let id = self.operations.reserve(kind, Arc::clone(&cancel))?;
        admission.busy = true;
        admission.active_cancel = Some(Arc::clone(&cancel));
        Ok(ReservedOperation {
            shared: Arc::clone(self),
            id,
            kind,
            cancel,
            armed: true,
        })
    }
    fn submit_reserved_with<T: Send + 'static>(
        self: &Arc<Self>,
        reservation: Option<ReservedOperation>,
        kind: Option<OperationKind>,
        cancel: Arc<AtomicBool>,
        work: impl FnOnce(&Runtime, &Arc<AtomicBool>) -> Result<T> + Send + 'static,
        project: impl FnOnce(&T) -> RetainedValue + Send + 'static,
    ) -> (Operation<T>, bool) {
        let completion = Arc::new(Completion::default());
        debug_assert!(
            reservation
                .as_ref()
                .is_none_or(|reservation| Some(reservation.kind) == kind)
        );
        let reserved = reservation.is_some();
        let mut id = reservation.as_ref().map(|reservation| reservation.id);
        let mut sent = false;
        let mut admission = self
            .admission
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let mut disconnected_event = None;
        let refused = if admission.closed {
            Some(closed())
        } else if reserved {
            None
        } else if admission.busy {
            Some(ControlError::Service(ServiceError::new(
                409,
                "management_busy",
                "another management operation is active",
            )))
        } else if let Some(kind) = kind {
            match self.operations.reserve(kind, Arc::clone(&cancel)) {
                Ok(accepted) => {
                    id = Some(accepted);
                    None
                }
                Err(error) => Some(error),
            }
        } else {
            None
        };
        if let Some(mut reservation) = reservation {
            reservation.armed = false;
        }
        if let Some(error) = refused {
            if reserved {
                admission.busy = false;
                admission.active_cancel = None;
                if let Some(id) = id {
                    let native = Arc::new(error);
                    self.operations.finish(id, Err(Arc::clone(&native)));
                    completion.publish(Err(ControlError::Shared(native)));
                }
            } else {
                completion.publish(Err(error));
            }
        } else {
            admission.busy = true;
            admission.active_cancel = Some(Arc::clone(&cancel));
            let output = Arc::clone(&completion);
            let shared = Arc::clone(self);
            let command = Command::Work(
                Box::new(move |runtime, cancel| {
                    if let Some(id) = id {
                        shared.operations.started(id);
                    }
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let value = work(runtime, cancel)?;
                        let retained = kind.map(|_| project(&value));
                        Ok((value, retained))
                    }))
                    .unwrap_or_else(|_| {
                        Err(ControlError::Core(crate::Error::State(
                            "management operation panicked".into(),
                        )))
                    });
                    let result = {
                        let mut admission = shared
                            .admission
                            .lock()
                            .unwrap_or_else(|error| error.into_inner());
                        admission.busy = false;
                        admission.active_cancel = None;
                        // A visible terminal must permit the caller's next management operation.
                        match result {
                            Ok((value, retained)) => {
                                if let (Some(id), Some(retained)) = (id, retained) {
                                    shared.operations.finish(id, Ok(retained));
                                }
                                Ok(value)
                            }
                            Err(error) => {
                                if let Some(id) = id {
                                    let native = Arc::new(error);
                                    let observed = match native.as_ref() {
                                        ControlError::Service(error) => {
                                            ControlError::Service(error.clone())
                                        }
                                        _ => ControlError::Shared(Arc::clone(&native)),
                                    };
                                    shared.operations.finish(id, Err(native));
                                    Err(observed)
                                } else {
                                    Err(error)
                                }
                            }
                        }
                    };
                    if let (Some(id), Some(kind)) = (id, kind) {
                        use crate::operational::{Component, Entry, Level};
                        let (level, details, outcome) = match &result {
                            Ok(_) => (Level::Info, None, "completed"),
                            Err(error) => {
                                let details = match error.original() {
                                    ControlError::Core(error) => {
                                        crate::runtime::text::FailureDetails::core(error)
                                    }
                                    ControlError::Service(error) => error.details(),
                                    ControlError::Shared(_) => unreachable!(),
                                };
                                (Level::Error, Some(details), "failed")
                            }
                        };
                        let mut entry = Entry::new(
                            level,
                            Component::Control,
                            format!("service {} operation {}", id.service_id(), id.sequence()),
                            format!("{kind:?} {outcome}"),
                        );
                        entry.details = details;
                        shared.operational.append(entry);
                        runtime.control().emit(
                            crate::control::ControlEventKind::OperationFinished {
                                id,
                                kind,
                                success: result.is_ok(),
                            },
                        );
                    }
                    output.publish(result);
                }),
                Arc::clone(&cancel),
            );
            if admission.sender.send(command).is_err() {
                admission.busy = false;
                admission.active_cancel = None;
                let error = disconnected();
                if let Some(id) = id {
                    let native = Arc::new(error);
                    self.operations.finish(id, Err(Arc::clone(&native)));
                    disconnected_event = kind.map(|kind| (id, kind));
                    completion.publish(Err(ControlError::Shared(native)));
                } else {
                    completion.publish(Err(error));
                }
            } else {
                sent = true;
            }
        }
        drop(admission);
        if let Some((id, kind)) = disconnected_event {
            self.runtime
                .control()
                .emit(crate::control::ControlEventKind::OperationFinished {
                    id,
                    kind,
                    success: false,
                });
        }
        (
            Operation {
                completion,
                id,
                cancel: Some(cancel),
            },
            sent,
        )
    }
}
/// Owns an admitted management slot until durable publication permits enqueue.
pub(crate) struct ReservedOperation {
    shared: Arc<Shared>,
    id: OperationId,
    kind: OperationKind,
    cancel: Arc<AtomicBool>,
    armed: bool,
}
impl ReservedOperation {
    pub(crate) fn id(&self) -> OperationId {
        self.id
    }
    pub(crate) fn submit<T: Send + 'static>(
        self,
        work: impl FnOnce(&Runtime, &Arc<AtomicBool>) -> Result<T> + Send + 'static,
        project: impl FnOnce(&T) -> RetainedValue + Send + 'static,
    ) -> Result<Operation<T>> {
        let shared = Arc::clone(&self.shared);
        let kind = self.kind;
        let cancel = Arc::clone(&self.cancel);
        let (operation, sent) =
            shared.submit_reserved_with(Some(self), Some(kind), cancel, work, project);
        if sent {
            Ok(operation)
        } else {
            match operation.wait() {
                Err(error) => Err(error),
                Ok(_) => unreachable!("unsubmitted operation succeeded"),
            }
        }
    }
}
impl Drop for ReservedOperation {
    fn drop(&mut self) {
        if self.armed {
            let mut admission = self
                .shared
                .admission
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            admission.busy = false;
            admission.active_cancel = None;
            drop(admission);
            self.shared.operations.finish(
                self.id,
                Err(Arc::new(
                    ServiceError::new(
                        503,
                        "preparation_not_dispatched",
                        "durable preparation was not dispatched",
                    )
                    .into(),
                )),
            );
        }
    }
}
pub(crate) fn closed() -> ControlError {
    ControlError::Service(ServiceError::new(
        503,
        "service_closed",
        "service owner is shutting down",
    ))
}
fn disconnected() -> ControlError {
    ControlError::Service(ServiceError::new(
        500,
        "management_disconnected",
        "service management worker disconnected",
    ))
}
struct CompletionState<T> {
    result: Option<Result<T>>,
    waker: Option<Waker>,
}
struct Completion<T> {
    state: Mutex<CompletionState<T>>,
    ready: Condvar,
    finished: AtomicBool,
}
impl<T> Default for Completion<T> {
    fn default() -> Self {
        Self {
            state: Mutex::new(CompletionState {
                result: None,
                waker: None,
            }),
            ready: Condvar::new(),
            finished: AtomicBool::new(false),
        }
    }
}
impl<T> Completion<T> {
    fn publish(&self, result: Result<T>) {
        let waker = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.result = Some(result);
            state.waker.take()
        };
        self.finished.store(true, Ordering::Release);
        self.ready.notify_all();
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}
/// A result observer for service-owned management work. Dropping it does not
/// cancel work. Recorded operations retain only their native fact projection.
#[must_use]
pub struct Operation<T> {
    completion: Arc<Completion<T>>,
    id: Option<OperationId>,
    cancel: Option<Arc<AtomicBool>>,
}
impl<T> Operation<T> {
    pub fn id(&self) -> Option<OperationId> {
        self.id
    }
    pub fn cancel(&self) -> CancelStatus {
        if self.completion.finished.load(Ordering::Acquire) {
            return CancelStatus::AlreadyFinished;
        }
        if let Some(cancel) = &self.cancel {
            cancel.store(true, Ordering::Release);
        }
        CancelStatus::Requested
    }
    pub fn wait(self) -> Result<T> {
        let mut state = self
            .completion
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(result) = state.result.take() {
                return result;
            }
            state = self
                .completion
                .ready
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
}
impl<T> Future for Operation<T> {
    type Output = Result<T>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = self
            .completion
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(result) = state.result.take() {
            Poll::Ready(result)
        } else {
            if state
                .waker
                .as_ref()
                .is_none_or(|w| !w.will_wake(cx.waker()))
            {
                state.waker = Some(cx.waker().clone());
            }
            Poll::Pending
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    struct SignalOnDrop(mpsc::Sender<()>);
    impl Drop for SignalOnDrop {
        fn drop(&mut self) {
            self.0.send(()).unwrap();
        }
    }
    #[test]
    fn dropped_management_observer_does_not_prevent_completion_or_next_action() {
        let service = Service::embedded_blocking().unwrap();
        let client = service.client();
        assert!((1..=(1_u64 << 53) - 1).contains(&client.shared.id));
        let (release, released) = mpsc::channel();
        let (done, completed) = mpsc::channel();
        let operation = client.shared.submit(move |_, _| {
            released.recv().unwrap();
            Ok(SignalOnDrop(done))
        });
        drop(operation);
        release.send(()).unwrap();
        completed.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(client.shared.submit(|_, _| Ok(17)).wait().unwrap(), 17);
        service.shutdown_blocking().unwrap();
        assert!(client.inspect().unwrap().runtime.status.closed);
        assert!(
            matches!(client.shared.submit(|_, _| Ok(())).wait(), Err(ControlError::Service(error)) if error.code == "service_closed")
        );
    }
    struct WakeCount(AtomicUsize);
    impl std::task::Wake for WakeCount {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    #[test]
    fn management_wait_yields_and_publication_wakes_without_poll_reaping() {
        let service = Service::embedded_blocking().unwrap();
        let (release, released) = mpsc::channel();
        let mut operation = Box::pin(service.client().shared.submit(move |_, _| {
            released.recv().unwrap();
            Ok(23)
        }));
        let wake = Arc::new(WakeCount(AtomicUsize::new(0)));
        let waker = std::task::Waker::from(wake.clone());
        let mut context = Context::from_waker(&waker);
        assert!(operation.as_mut().poll(&mut context).is_pending());
        // The caller remains free to advance independent work on one thread.
        assert_eq!(wake.0.load(Ordering::Relaxed), 0);
        release.send(()).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while wake.0.load(Ordering::Relaxed) == 0 {
            assert!(std::time::Instant::now() < deadline);
            thread::yield_now();
        }
        assert!(matches!(
            operation.as_mut().poll(&mut context),
            Poll::Ready(Ok(23))
        ));
        service.shutdown_blocking().unwrap();
    }
    #[test]
    fn shutdown_requests_cancellation_and_joins_management_before_runtime() {
        let service = Service::embedded_blocking().unwrap();
        let (started, ready) = mpsc::channel();
        let operation = service.client().shared.submit(move |runtime, cancel| {
            started.send(()).unwrap();
            while !cancel.load(Ordering::Acquire) {
                thread::yield_now();
            }
            assert!(!runtime.status().closed);
            Ok(())
        });
        ready.recv_timeout(Duration::from_secs(5)).unwrap();
        service.shutdown_blocking().unwrap();
        operation.wait().unwrap();
    }
    #[test]
    fn recorded_outcome_survives_dropped_observer_without_retaining_client_cycle() {
        let service = Service::embedded_blocking().unwrap();
        let client = service.client();
        let peer = client.clone();
        let weak = Arc::downgrade(&client.shared);
        let owned = client.clone();
        let (release, released) = mpsc::channel();
        let (done, completed) = mpsc::channel();
        let operation = client.shared.submit_recorded(
            OperationKind::Settings,
            move |_, _| {
                released.recv().unwrap();
                Ok((owned, SignalOnDrop(done)))
            },
            |_| RetainedValue::Done,
        );
        let id = operation.id().unwrap();
        drop(operation);
        release.send(()).unwrap();
        completed.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(matches!(peer.shared.operations.get(id).unwrap().state,
            OperationState::Completed(result) if matches!(result.as_ref(), Ok(RetainedValue::Done))));
        service.shutdown_blocking().unwrap();
        drop((client, peer));
        assert!(weak.upgrade().is_none());
    }
    #[test]
    fn retained_core_error_and_observer_share_the_original_native_cause() {
        let service = Service::embedded_blocking().unwrap();
        let client = service.client();
        let operation = client.shared.submit_recorded(
            OperationKind::Load,
            |_, _| Err::<(), _>(crate::Error::InvalidInput("exact native cause".into()).into()),
            |_| RetainedValue::Done,
        );
        let id = operation.id().unwrap();
        let ControlError::Shared(observed) = operation.wait().unwrap_err() else {
            panic!("shared original core error")
        };
        let OperationState::Completed(result) = client.shared.operations.get(id).unwrap().state
        else {
            panic!("retained terminal")
        };
        let Err(retained) = result.as_ref() else {
            panic!("retained error")
        };
        assert!(Arc::ptr_eq(&observed, retained));
        let log = client.operational().snapshot();
        let entry = log.entries().back().unwrap();
        assert_eq!(entry.message, "Load failed");
        assert!(entry.details.is_some());
        assert!(entry.causes.is_empty());
        assert!(!entry.message.contains("exact native cause"));
        assert!(
            matches!(retained.as_ref(), ControlError::Core(crate::Error::InvalidInput(message)) if message == "exact native cause")
        );
        service.shutdown_blocking().unwrap();
    }
    #[cfg(all(
        feature = "cpu",
        feature = "cache",
        any(target_os = "linux", target_os = "macos")
    ))]
    #[test]
    fn durable_reservation_blocks_admission_and_shutdown_refuses_unqueued_work() {
        let mut service = Service::embedded_blocking().unwrap();
        let shared = Arc::clone(&service.shared);
        let reservation = shared
            .reserve_recorded(OperationKind::PrepareMapping)
            .unwrap();
        let dropped_id = reservation.id();
        let error = shared.submit(|_, _| Ok(())).wait().unwrap_err();
        assert!(
            matches!(error.original(), ControlError::Service(error) if error.code == "management_busy")
        );
        drop(reservation);
        assert!(matches!(shared.operations.get(dropped_id).unwrap().state,
            OperationState::Completed(result) if result.is_err()));
        assert_eq!(shared.submit(|_, _| Ok(17)).wait().unwrap(), 17);

        let reservation = shared
            .reserve_recorded(OperationKind::PrepareMapping)
            .unwrap();
        let refused_id = reservation.id();
        let shutdown = service.begin_shutdown().unwrap();
        let executed = Arc::new(AtomicBool::new(false));
        let effect = Arc::clone(&executed);
        let error = reservation
            .submit(
                move |_, _| {
                    effect.store(true, Ordering::Release);
                    Ok(())
                },
                |_| RetainedValue::Done,
            )
            .err()
            .expect("closed reservation refuses enqueue");
        assert!(
            matches!(error.original(), ControlError::Service(error) if error.code == "service_closed")
        );
        assert!(!executed.load(Ordering::Acquire));
        assert!(!shared.admission.lock().unwrap().busy);
        assert!(matches!(shared.operations.get(refused_id).unwrap().state,
            OperationState::Completed(result) if result.is_err()));
        shutdown.wait().unwrap();
        service.join().unwrap();
    }
}
