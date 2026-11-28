//! Embedded application owner. Management joins independently of client polling.
use crate::{Runtime, RuntimeBuilder, control::ControlError, runtime::text::ServiceError};
use std::{
    future::Future,
    pin::Pin,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    task::{Context, Poll, Waker},
    thread::{self, JoinHandle},
};

pub type Result<T> = std::result::Result<T, ControlError>;
type Work = Box<dyn FnOnce(&Runtime, &Arc<AtomicBool>) + Send>;

enum Command {
    Work(Work),
    Shutdown(Arc<Completion<()>>),
}
struct Admission {
    closed: bool,
    busy: bool,
    sender: mpsc::Sender<Command>,
}
pub(crate) struct Shared {
    pub(crate) id: u64,
    pub(crate) runtime: Runtime,
    admission: Mutex<Admission>,
    cancel: Arc<AtomicBool>,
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
}
impl Default for ServiceBuilder {
    fn default() -> Self {
        Self {
            runtime: Runtime::builder().limits(crate::runtime::SchedulerLimits {
                max_active: 32 * crate::runtime::text::MAX_ACTIVE_PER_WORKER,
                max_queued: None,
                ..Default::default()
            }),
        }
    }
}
impl ServiceBuilder {
    pub fn runtime_builder(mut self, runtime: RuntimeBuilder) -> Self {
        self.runtime = runtime;
        self
    }
    pub async fn build(self) -> Result<Service> {
        self.build_blocking()
    }
    pub fn build_blocking(self) -> Result<Service> {
        let runtime = self.runtime.build()?;
        let (sender, receiver) = mpsc::channel();
        static NEXT_SERVICE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = NEXT_SERVICE
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| crate::Error::Limit("service identity exhausted".into()))?;
        let shared = Arc::new(Shared {
            id,
            runtime,
            admission: Mutex::new(Admission {
                closed: false,
                busy: false,
                sender,
            }),
            cancel: Arc::new(AtomicBool::new(false)),
        });
        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("zg-management".into())
            .spawn(move || {
                while let Ok(command) = receiver.recv() {
                    match command {
                        Command::Work(work) => {
                            work(&worker_shared.runtime, &worker_shared.cancel);
                        }
                        Command::Shutdown(completion) => {
                            completion.publish(shutdown_owned(&worker_shared.runtime));
                            return;
                        }
                    }
                }
                let _ = shutdown_owned(&worker_shared.runtime);
            })
            .map_err(crate::Error::Io)?;
        Ok(Service {
            shared,
            worker: Some(worker),
        })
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
        self.shared.cancel.store(true, Ordering::Release);
        admission
            .sender
            .send(Command::Shutdown(Arc::clone(&completion)))
            .map_err(|_| disconnected())?;
        Ok(Operation { completion })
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
fn shutdown_owned(runtime: &Runtime) -> Result<()> {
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
    pub(crate) fn submit<T: Send + 'static>(
        self: &Arc<Self>,
        work: impl FnOnce(&Runtime, &Arc<AtomicBool>) -> Result<T> + Send + 'static,
    ) -> Operation<T> {
        let completion = Arc::new(Completion::default());
        let mut admission = self.admission.lock().unwrap_or_else(|e| e.into_inner());
        let refused = if admission.closed {
            Some(closed())
        } else if admission.busy {
            Some(ControlError::Service(ServiceError::new(
                409,
                "management_busy",
                "another management operation is active",
            )))
        } else {
            None
        };
        if let Some(error) = refused {
            completion.publish(Err(error));
        } else {
            admission.busy = true;
            self.cancel.store(false, Ordering::Release);
            let output = Arc::clone(&completion);
            let shared = Arc::clone(self);
            let command = Command::Work(Box::new(move |runtime, cancel| {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    work(runtime, cancel)
                }))
                .unwrap_or_else(|_| {
                    Err(ControlError::Core(crate::Error::State(
                        "management operation panicked".into(),
                    )))
                });
                shared
                    .admission
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .busy = false;
                output.publish(result);
            }));
            if admission.sender.send(command).is_err() {
                admission.busy = false;
                completion.publish(Err(disconnected()));
            }
        }
        Operation { completion }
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
}
impl<T> Default for Completion<T> {
    fn default() -> Self {
        Self {
            state: Mutex::new(CompletionState {
                result: None,
                waker: None,
            }),
            ready: Condvar::new(),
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
        self.ready.notify_all();
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}
/// A result observer for service-owned management work. Dropping it does not
/// cancel work; this initial API does not retain a queryable result registry.
#[must_use]
pub struct Operation<T> {
    completion: Arc<Completion<T>>,
}
impl<T> Operation<T> {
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
}
