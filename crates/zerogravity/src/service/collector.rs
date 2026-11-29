//! One wake-driven owner of bounded foreground result collectors.
use crate::{
    client::{RunHandle, RunStream},
    control::ControlError,
    runtime::text::ServiceError,
};
use std::{
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex, Weak},
    task::{Context, Wake, Waker},
    thread::{self, JoinHandle},
};

pub(crate) struct Collector {
    driver: Arc<Driver>,
    worker: Option<JoinHandle<super::Result<()>>>,
}
#[derive(Clone)]
pub(crate) struct Handle(Arc<Driver>);
struct Driver {
    state: Mutex<State>,
    ready: Condvar,
}
struct State {
    slots: Vec<Slot>,
    ready: VecDeque<usize>,
    stopping: bool,
}
struct Slot {
    generation: u64,
    occupied: bool,
    ready: bool,
    job: Option<(RunStream, Arc<crate::client::RunCompletion>)>,
}
struct TaskWake {
    driver: Weak<Driver>,
    index: usize,
    generation: u64,
}
impl Wake for TaskWake {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        let Some(driver) = self.driver.upgrade() else {
            return;
        };
        let mut state = driver.state.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &state.slots[self.index];
        if slot.occupied && slot.generation == self.generation {
            state.schedule(self.index);
            driver.ready.notify_one();
        }
    }
}
impl State {
    fn schedule(&mut self, index: usize) {
        let slot = &mut self.slots[index];
        if slot.occupied && !slot.ready {
            slot.ready = true;
            self.ready.push_back(index);
        }
    }
}
impl Collector {
    pub(crate) fn start(limit: usize) -> super::Result<Self> {
        if limit == 0 {
            return Err(ControlError::Service(ServiceError::new(
                400,
                "invalid_config",
                "collector capacity must be positive",
            )));
        }
        let driver = Arc::new(Driver {
            state: Mutex::new(State {
                slots: (0..limit)
                    .map(|_| Slot {
                        generation: 0,
                        occupied: false,
                        ready: false,
                        job: None,
                    })
                    .collect(),
                ready: VecDeque::with_capacity(limit),
                stopping: false,
            }),
            ready: Condvar::new(),
        });
        let owned = Arc::clone(&driver);
        let worker = thread::Builder::new()
            .name("zg-collector".into())
            .spawn(move || {
                let outcome =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| owned.run()));
                if outcome.is_err() {
                    owned.fail_remaining();
                    return Err(ControlError::Core(crate::Error::State(
                        "run collector worker panicked".into(),
                    )));
                }
                Ok(())
            })
            .map_err(crate::Error::Io)?;
        Ok(Self {
            driver,
            worker: Some(worker),
        })
    }
    pub(crate) fn handle(&self) -> Handle {
        Handle(Arc::clone(&self.driver))
    }
    /// Stop admission, request cancellation, and keep draining original receipts.
    pub(crate) fn request_stop(&self) {
        self.driver.request_stop();
    }
    /// Call after original Runtime shutdown; no runtime or driver locks are held.
    pub(crate) fn join(&mut self) -> super::Result<()> {
        if let Some(worker) = self.worker.take() {
            worker.join().map_err(|_| {
                ControlError::Core(crate::Error::State("run collector worker panicked".into()))
            })??;
        }
        Ok(())
    }
}
impl Drop for Collector {
    fn drop(&mut self) {
        self.request_stop();
    }
}
pub(crate) struct Reservation {
    driver: Arc<Driver>,
    index: usize,
    generation: u64,
    committed: bool,
}
impl Handle {
    pub(crate) fn request_stop(&self) {
        self.0.request_stop();
    }
    /// Reserve bounded collector capacity before accepting native inference.
    pub(crate) fn reserve(&self) -> std::result::Result<Reservation, ServiceError> {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.stopping {
            return Err(ServiceError::new(
                503,
                "service_closed",
                "service owner is shutting down",
            ));
        }
        let index = state
            .slots
            .iter()
            .position(|slot| !slot.occupied)
            .ok_or_else(|| {
                ServiceError::new(
                    429,
                    "collector_full",
                    "foreground collector capacity is exhausted",
                )
            })?;
        let slot = &mut state.slots[index];
        let generation = slot.generation.checked_add(1).ok_or_else(|| {
            ServiceError::new(
                503,
                "collector_exhausted",
                "collector slot identity exhausted",
            )
        })?;
        slot.generation = generation;
        slot.occupied = true;
        slot.ready = false;
        Ok(Reservation {
            driver: Arc::clone(&self.0),
            index,
            generation,
            committed: false,
        })
    }
    #[cfg(test)]
    pub(crate) fn start(&self, stream: RunStream) -> std::result::Result<RunHandle, ServiceError> {
        self.reserve()?.start(stream)
    }
}
impl Reservation {
    fn waker(&self) -> Waker {
        Waker::from(Arc::new(TaskWake {
            driver: Arc::downgrade(&self.driver),
            index: self.index,
            generation: self.generation,
        }))
    }
    pub(crate) fn start(
        mut self,
        stream: RunStream,
    ) -> std::result::Result<RunHandle, ServiceError> {
        let (handle, completion) = RunHandle::new(self.waker());
        self.enqueue(stream, completion)?;
        Ok(handle)
    }
    pub(crate) fn start_recorded(
        mut self,
        stream: RunStream,
        registry: Arc<super::operations::Registry>,
        id: super::OperationId,
        cancel: Arc<std::sync::atomic::AtomicBool>,
        owner: Weak<super::Shared>,
    ) -> std::result::Result<(), ServiceError> {
        let completion =
            crate::client::RunCompletion::recorded(self.waker(), registry, id, cancel, owner);
        self.enqueue(stream, completion)
    }
    fn enqueue(
        &mut self,
        stream: RunStream,
        completion: Arc<crate::client::RunCompletion>,
    ) -> std::result::Result<(), ServiceError> {
        let mut state = self.driver.state.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &state.slots[self.index];
        if !slot.occupied || slot.generation != self.generation {
            return Err(ServiceError::new(
                503,
                "collector_disconnected",
                "run collector lost; native physical completion may be unknown",
            ));
        }
        // This reservation predates stop. Enqueue so shutdown cancels and drains
        // the accepted original receipt before publishing its terminal outcome.
        state.slots[self.index].job = Some((stream, completion));
        state.schedule(self.index);
        self.committed = true;
        self.driver.ready.notify_one();
        Ok(())
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let mut state = self.driver.state.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut state.slots[self.index];
        if slot.generation == self.generation {
            slot.occupied = false;
            slot.ready = false;
            state.ready.retain(|index| *index != self.index);
        }
        self.driver.ready.notify_one();
    }
}
impl Driver {
    fn request_stop(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.stopping = true;
        for index in 0..state.slots.len() {
            state.schedule(index);
        }
        self.ready.notify_one();
    }
    fn run(&self) {
        loop {
            let (index, mut stream, completion, stopping) = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(index) = state.ready.pop_front() {
                        let stopping = state.stopping;
                        let slot = &mut state.slots[index];
                        slot.ready = false;
                        if let Some((stream, completion)) = slot.job.take() {
                            break (index, stream, completion, stopping);
                        }
                        continue;
                    }
                    if state.stopping && state.slots.iter().all(|slot| !slot.occupied) {
                        return;
                    }
                    state = self.ready.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            };
            let waker = completion.waker();
            let mut cx = Context::from_waker(&waker);
            let polled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if stopping || completion.cancel_requested() {
                    let _ = stream.cancel();
                }
                stream.poll_result(&mut cx)
            }));
            match polled {
                Ok(std::task::Poll::Pending) => {
                    let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    let stopping_now = state.stopping;
                    let slot = &mut state.slots[index];
                    slot.job = Some((stream, completion));
                    if stopping_now && !stopping {
                        state.schedule(index);
                    }
                }
                outcome => {
                    let result = match outcome {
                        Ok(std::task::Poll::Ready(result)) => result,
                        Err(_) => Err(ServiceError::new(
                            500,
                            "collector_panicked",
                            "run collector lost; native physical completion may be unknown",
                        )),
                        Ok(std::task::Poll::Pending) => unreachable!(),
                    };
                    // Release the original receipt before publishing caller-owned data.
                    let result = if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        drop(stream)
                    }))
                    .is_err()
                    {
                        Err(ServiceError::new(
                            500,
                            "collector_panicked",
                            "run receipt cleanup panicked; native physical completion may be unknown",
                        ))
                    } else {
                        result
                    };
                    {
                        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        let slot = &mut state.slots[index];
                        slot.occupied = false;
                        slot.ready = false;
                        state.ready.retain(|queued| *queued != index);
                    }
                    completion.publish(result);
                }
            }
        }
    }
    fn fail_remaining(&self) {
        let jobs = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.stopping = true;
            state
                .slots
                .iter_mut()
                .filter_map(|slot| {
                    slot.occupied = false;
                    slot.ready = false;
                    slot.job.take()
                })
                .collect::<Vec<_>>()
        };
        for (stream, completion) in jobs {
            drop(stream);
            completion.publish(Err(ServiceError::new(
                500,
                "collector_disconnected",
                "run collector worker lost; native physical completion may be unknown",
            )));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        run::{OutputPoll, OutputStream, ResponseEvent},
        service::{OperationKind, OperationRetention, OperationState, operations::Registry},
    };
    use std::{
        sync::{atomic::AtomicBool, mpsc},
        task::Poll,
        time::Duration,
    };

    type NativeQueue = Arc<Mutex<(Option<ResponseEvent>, Option<Waker>)>>;
    struct Native {
        queue: NativeQueue,
        cancelled: Option<mpsc::Sender<()>>,
        retired: mpsc::Sender<bool>,
        registry: Arc<Registry>,
        id: super::super::OperationId,
    }
    impl Drop for Native {
        fn drop(&mut self) {
            let terminal_already_published =
                self.registry.get(self.id).unwrap().completed_at.is_some();
            let _ = self.retired.send(terminal_already_published);
        }
    }
    impl OutputStream for Native {
        fn next(&mut self) -> crate::Result<Option<ResponseEvent>> {
            unreachable!("collector drains the original async receipt")
        }
        fn cancel(&mut self) -> crate::Result<()> {
            if let Some(cancelled) = self.cancelled.take() {
                let _ = cancelled.send(());
            }
            Ok(())
        }
        fn poll_next_async(
            &mut self,
            cx: &mut Context<'_>,
        ) -> Poll<std::result::Result<OutputPoll, ServiceError>> {
            let mut queue = self.queue.lock().unwrap();
            if let Some(event) = queue.0.take() {
                Poll::Ready(Ok(OutputPoll::Event(event)))
            } else {
                queue.1 = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }
    fn native(
        registry: Arc<Registry>,
        id: super::super::OperationId,
    ) -> (
        RunStream,
        NativeQueue,
        mpsc::Receiver<()>,
        mpsc::Receiver<bool>,
    ) {
        let queue = Arc::new(Mutex::new((None, None)));
        let (cancelled, cancellation) = mpsc::channel();
        let (retired, retirement) = mpsc::channel();
        let stream = RunStream::test_receipt(Box::new(Native {
            queue: queue.clone(),
            cancelled: Some(cancelled),
            retired,
            registry,
            id,
        }));
        (stream, queue, cancellation, retirement)
    }

    #[test]
    fn stop_drains_a_submitted_receipt_from_a_preexisting_reservation_before_recording_terminal() {
        let mut collector = Collector::start(1).unwrap();
        let reservation = collector.handle().reserve().unwrap();
        let registry = Arc::new(Registry::new(1, OperationRetention::default()));
        let cancel = Arc::new(AtomicBool::new(false));
        let id = registry
            .reserve(OperationKind::Run, cancel.clone())
            .unwrap();
        registry.started(id);
        let (stream, queue, cancellation, retirement) = native(registry.clone(), id);
        collector.request_stop();
        let (finished, joined) = mpsc::channel();
        let joining = thread::spawn(move || finished.send(collector.join()).unwrap());
        assert!(matches!(
            joined.recv_timeout(Duration::from_millis(25)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));

        reservation
            .start_recorded(stream, registry.clone(), id, cancel, Weak::new())
            .unwrap();
        cancellation.recv_timeout(Duration::from_secs(5)).unwrap();
        let join_before_terminal = joined.recv_timeout(Duration::from_millis(25));
        let before_terminal = registry.get(id).unwrap();
        let retirement_before_terminal = retirement.try_recv();
        let wake = {
            let mut queue = queue.lock().unwrap();
            queue.0 = Some(ResponseEvent::Error(ServiceError::new(
                499,
                "native_terminal",
                "original execution cancellation outcome",
            )));
            queue.1.take()
        };
        if let Some(wake) = wake {
            wake.wake();
        }
        let terminal_before_retirement = retirement.recv_timeout(Duration::from_secs(5)).unwrap();
        joined
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap();
        joining.join().unwrap();

        assert!(matches!(
            join_before_terminal,
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        assert!(matches!(before_terminal.state, OperationState::Running));
        assert!(matches!(
            retirement_before_terminal,
            Err(mpsc::TryRecvError::Empty)
        ));
        assert!(!terminal_before_retirement);
        let OperationState::Completed(result) = registry.get(id).unwrap().state else {
            panic!("original terminal must be retained after shutdown joins");
        };
        let Err(error) = result.as_ref() else {
            panic!("retain the native cancellation outcome");
        };
        assert!(
            matches!(error.as_ref(), ControlError::Service(error) if error.code == "native_terminal")
        );
    }

    #[test]
    fn worker_loss_refuses_an_invalidated_reservation_without_publishing_a_terminal() {
        let mut collector = Collector::start(1).unwrap();
        let reservation = collector.handle().reserve().unwrap();
        let registry = Arc::new(Registry::new(1, OperationRetention::default()));
        let cancel = Arc::new(AtomicBool::new(false));
        let id = registry
            .reserve(OperationKind::Run, cancel.clone())
            .unwrap();
        registry.started(id);
        let (stream, _, cancellation, retirement) = native(registry.clone(), id);
        collector.driver.fail_remaining();
        let error = reservation
            .start_recorded(stream, registry.clone(), id, cancel, Weak::new())
            .unwrap_err();
        collector.request_stop();
        collector.join().unwrap();

        assert_eq!(error.code, "collector_disconnected");
        assert!(
            error
                .to_string()
                .contains("physical completion may be unknown")
        );
        cancellation.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(!retirement.recv_timeout(Duration::from_secs(5)).unwrap());
        assert!(matches!(
            registry.get(id).unwrap().state,
            OperationState::Running
        ));
    }
}
