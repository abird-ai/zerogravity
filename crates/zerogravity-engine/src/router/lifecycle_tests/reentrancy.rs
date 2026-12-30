//! Worker reentrancy and retirement; no successful inference or device execution.
use super::*;
use crate::router::{WorkerScope, on_worker_thread};
use zerogravity_core::identity::SourceIdentity;

type Observation = (Result<(), String>, RuntimeStatus);

fn probe(runtime: &Runtime) -> Observation {
    (
        runtime.shutdown().map_err(|error| error.to_string()),
        runtime.status(),
    )
}
fn refused(observation: Observation, context: &str, closed: bool) {
    let (result, status) = observation;
    assert!(result.unwrap_err().contains(context));
    assert_eq!(status.closed, closed);
}

#[test]
fn loader_self_shutdown_refuses_before_mutating_or_waiting_on_admission() {
    for racing in [false, true] {
        let runtime = Runtime::builder().build().unwrap();
        let loading_runtime = runtime.clone();
        let (entered_tx, entered_rx) = signals::sync_channel(1);
        let (release_tx, release_rx) = signals::sync_channel(1);
        let (observed_tx, observed_rx) = signals::sync_channel(1);
        let (done_tx, done_rx) = signals::sync_channel(1);
        let loading = thread::spawn(move || {
            let result = loading_runtime.configure_text(|| {
                entered_tx.send(()).unwrap();
                received(&release_rx);
                observed_tx.send(probe(&loading_runtime)).unwrap();
                Err(ServiceError::new(400, "source_refused", "no test source"))
            });
            done_tx.send(result.unwrap_err().code).unwrap();
        });
        received(&entered_rx);
        let shutdown = racing.then(|| shutting_down(runtime.clone()));
        if racing {
            runtime.wait_for_shutdown_waiters(1);
        }
        release_tx.send(()).unwrap();
        refused(received(&observed_rx), "loader/retirement owner", racing);
        assert_eq!(received(&done_rx), "source_refused");
        loading.join().unwrap();
        if let Some((handle, done)) = shutdown {
            received(&done).unwrap();
            handle.join().unwrap();
        } else {
            assert!(!runtime.status().closed);
            let (router, host) = Router::transport_test();
            runtime.configure_text(|| Ok(router)).unwrap();
            runtime.shutdown().unwrap();
            assert_eq!(host.snapshot().unwrap().1, 0);
        }
    }
}

type ShutdownProbe = (Runtime, signals::SyncSender<Observation>);
type Release = signals::SyncSender<()>;
struct WorkerProbe {
    entered: signals::SyncSender<Release>,
    observed: Option<ShutdownProbe>,
}
struct RefusingModel {
    source: SourceIdentity,
    worker: Option<WorkerProbe>,
    dropped: Option<ShutdownProbe>,
    _source_charge: GlobalResourceLease,
}
impl Drop for RefusingModel {
    fn drop(&mut self) {
        if let Some((runtime, observed)) = &self.dropped {
            observed.send(probe(runtime)).unwrap();
        }
    }
}
impl PreparedModel for RefusingModel {
    fn source(&self) -> SourceIdentity {
        self.source
    }
    fn tokenizer(&self) -> Arc<dyn TextTokenizer> {
        Arc::new(super::super::scheduler_tests::MockTokenizer)
    }
    fn max_context(&self) -> usize {
        16
    }

    fn max_token_bytes(&self) -> usize {
        1
    }
    fn vocabulary_size(&self) -> u64 {
        4
    }
}
impl LogitModel for RefusingModel {
    fn max_session_bytes(&self) -> u64 {
        4096
    }
    fn session_scratch_bytes(&self) -> u64 {
        1024
    }
    fn new_session(self: Arc<Self>) -> crate::Result<Box<dyn TextSession>> {
        let probe = self.worker.as_ref().expect("expected worker probe");
        let (release, wait) = signals::sync_channel(1);
        probe.entered.send(release).unwrap();
        received(&wait);
        if let Some((runtime, observed)) = &probe.observed {
            observed.send(self::probe(runtime)).unwrap();
        }
        Err(crate::Error::Unsupported("no test inference".into()))
    }
}
fn model_router(
    workers: usize,
    worker: Option<WorkerProbe>,
    dropped: Option<ShutdownProbe>,
    pending: Option<usize>,
) -> (Router, HostPool) {
    let host = HostPool::isolated(256).unwrap();
    let model: Arc<dyn LogitModel> = Arc::new(RefusingModel {
        source: SourceIdentity::for_new_allocation().unwrap(),
        worker,
        dropped,
        _source_charge: host
            .admit("probe", "source", AllocationClass::ImmutableWeights, 64)
            .unwrap(),
    });
    let router = Router::new(
        BTreeMap::from([("probe".into(), model)]),
        workers,
        1,
        16,
        1,
        host.clone(),
        pending,
    )
    .unwrap();
    (router, host)
}

fn gated_router(
    runtime: &Runtime,
    observed: Option<signals::SyncSender<Observation>>,
) -> (HostPool, signals::Receiver<Release>) {
    let (entered_tx, entered_rx) = signals::sync_channel(1);
    let (router, host) = model_router(
        runtime.limits().max_active,
        Some(WorkerProbe {
            entered: entered_tx,
            observed: observed.map(|tx| (runtime.clone(), tx)),
        }),
        None,
        Some(1),
    );
    runtime.configure_text(|| Ok(router)).unwrap();
    (host, entered_rx)
}
fn gated_request(
    runtime: &Runtime,
    entered: &signals::Receiver<Release>,
) -> (RequestEvents, Release) {
    let receipt = runtime
        .request_text(Request {
            model: "probe".into(),
            input: "x".into(),
            chat: false,
            max_tokens: 1,
            stream: false,
            token_metrics: None,
        })
        .unwrap();
    (receipt, received(entered))
}

#[test]
fn sender_wake_can_drop_last_runtime_without_joining_or_releasing_live_inventory() {
    struct LastRuntime(Runtime, HostPool, signals::SyncSender<()>);
    impl std::task::Wake for LastRuntime {
        fn wake(self: Arc<Self>) {
            assert!(on_worker_thread());
            let LastRuntime(runtime, host, done) = Arc::into_inner(self).unwrap();
            let held = host.serving_bytes();
            drop(runtime);
            assert_eq!(host.serving_bytes(), held);
            done.send(()).unwrap();
        }
    }
    let runtime = Runtime::builder()
        .limits(SchedulerLimits {
            max_active: 2,
            ..Default::default()
        })
        .build()
        .unwrap();
    let (host, entered) = gated_router(&runtime, None);
    let (receipt, release) = gated_request(&runtime, &entered);
    let (peer, release_peer) = gated_request(&runtime, &entered);
    let (done, dropped) = signals::sync_channel(1);
    let waker = std::task::Waker::from(Arc::new(LastRuntime(runtime, host.clone(), done)));
    assert!(
        receipt
            .events
            .poll_recv(&mut std::task::Context::from_waker(&waker))
            .is_pending()
    );
    drop(waker);
    release.send(()).unwrap();
    // Joining even just the peer would wait on this callback.
    received(&dropped);
    release_peer.send(()).unwrap();
    drop((receipt, peer));
    let deadline = Instant::now() + WAIT;
    while host.snapshot().unwrap().1 != 0 {
        assert!(Instant::now() < deadline, "detached worker did not retire");
        thread::yield_now();
    }
}

#[test]
fn actual_worker_self_shutdown_refuses_in_ready_and_joining_phases() {
    for racing in [false, true] {
        let runtime = Runtime::builder().build().unwrap();
        let (observed_tx, observed_rx) = signals::sync_channel(1);
        let (host, entered) = gated_router(&runtime, Some(observed_tx));
        let (receipt, release_tx) = gated_request(&runtime, &entered);
        let shutdown = racing.then(|| shutting_down(runtime.clone()));
        if racing {
            // A second caller proves the first owns Joining and is waiting for
            // this actual model callback; neither may finish before release.
            let (second, second_done) = shutting_down(runtime.clone());
            runtime.wait_for_shutdown_waiters(1);
            release_tx.send(()).unwrap();
            refused(received(&observed_rx), "engine worker", true);
            received(&second_done).unwrap();
            second.join().unwrap();
        } else {
            release_tx.send(()).unwrap();
            refused(received(&observed_rx), "engine worker", false);
        }
        assert!(matches!(
            receipt.events.recv_timeout(WAIT).unwrap(),
            ResponseEvent::Error(_)
        ));
        drop(receipt);
        if let Some((handle, done)) = shutdown {
            received(&done).unwrap();
            handle.join().unwrap();
        }
        runtime.shutdown().unwrap();
        assert_eq!(host.snapshot().unwrap().1, 0);
    }
}

#[test]
fn source_destructor_self_shutdown_refuses_during_load_rejection_and_retirement() {
    for accepted in [false, true] {
        let runtime = Runtime::builder().build().unwrap();
        let (observed_tx, observed_rx) = signals::sync_channel(1);
        // None exceeds the runtime's default count ceiling: rejected load must
        // still retire its real worker/source outside the mutex while Loading.
        let (router, host) = model_router(
            1,
            None,
            Some((runtime.clone(), observed_tx)),
            accepted.then_some(1),
        );
        let owned = runtime.clone();
        let (done_tx, done_rx) = signals::sync_channel(1);
        let operation = thread::spawn(move || {
            let loaded = owned.configure_text(|| Ok(router));
            if accepted {
                loaded.unwrap();
                owned.shutdown().unwrap();
            } else {
                assert_eq!(loaded.unwrap_err().code, "invalid_config");
            }
            done_tx.send(()).unwrap();
        });
        let observation = received(&observed_rx);
        assert_eq!(observation.1.loaded_models, 0);
        refused(observation, "loader/retirement owner", accepted);
        received(&done_rx);
        operation.join().unwrap();
        assert_eq!(host.snapshot().unwrap().1, 0);
        runtime.shutdown().unwrap();
    }
}

#[test]
fn worker_context_is_scoped_through_nested_entries_and_unwind() {
    assert!(!on_worker_thread());
    let result = std::panic::catch_unwind(|| {
        let outer = WorkerScope::enter();
        assert!(on_worker_thread());
        {
            let _inner = WorkerScope::enter();
            assert!(on_worker_thread());
        }
        assert!(on_worker_thread());
        drop(outer);
        assert!(!on_worker_thread());
        let _unwinding = WorkerScope::enter();
        panic!("injected worker unwind");
    });
    assert!(result.is_err());
    assert!(!on_worker_thread());
}
