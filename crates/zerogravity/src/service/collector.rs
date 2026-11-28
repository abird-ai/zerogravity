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
    pub(crate) fn start(
        mut self,
        stream: RunStream,
    ) -> std::result::Result<RunHandle, ServiceError> {
        let mut state = self.driver.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.stopping {
            return Err(ServiceError::new(
                503,
                "service_closed",
                "service owner is shutting down",
            ));
        }
        let wake = Arc::new(TaskWake {
            driver: Arc::downgrade(&self.driver),
            index: self.index,
            generation: self.generation,
        });
        let (handle, completion) = RunHandle::new(Waker::from(wake));
        state.slots[self.index].job = Some((stream, completion));
        state.schedule(self.index);
        self.committed = true;
        self.driver.ready.notify_one();
        Ok(handle)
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
