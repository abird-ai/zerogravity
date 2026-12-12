//! Real scheduler/lifetime test with a deliberately non-executable adapter.
//! No model tensors, logits, committed output or numerical qualification.
use super::*;
use crate::test_support::{self, HostBytes};
use std::{
    sync::{
        Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use zerogravity_core::identity::SourceIdentity;
use zerogravity_engine::{
    model_instance::{LogitModel, PreparedModel, TextSession, TextTokenizer},
    router::{Request, ResponseEvent, Router, ServiceError},
};

struct Gate {
    released: Mutex<bool>,
    ready: Condvar,
    entered: AtomicBool,
}
impl Gate {
    fn release(&self) {
        *self.released.lock().unwrap() = true;
        self.ready.notify_all();
    }
}
struct Release(Arc<Gate>);
impl Drop for Release {
    fn drop(&mut self) {
        self.0.release();
    }
}
struct RefusingModel {
    source: SourceIdentity,
    gate: Arc<Gate>,
}
impl TextTokenizer for RefusingModel {
    fn eos(&self) -> u32 {
        1
    }
    fn decode(&self, _: &[u32], _: bool) -> Result<String> {
        Err(Error::Unsupported("no fixture decoder".into()))
    }
    fn prompt_tokens(&self, _: &str, _: bool) -> Result<Vec<u32>> {
        Ok(vec![0])
    }
    fn prompt_token_bound(&self, _: usize, _: bool) -> usize {
        1
    }
    fn admitted_prompt_scratch_bound(&self, _: usize, _: bool) -> Result<u64> {
        Ok(0)
    }
    fn decode_scratch_bound(&self, _: usize) -> usize {
        0
    }
}
impl PreparedModel for RefusingModel {
    fn source(&self) -> SourceIdentity {
        self.source
    }
    fn tokenizer(&self) -> Arc<dyn TextTokenizer> {
        Arc::new(RefusingModel {
            source: self.source,
            gate: self.gate.clone(),
        })
    }
    fn max_context(&self) -> usize {
        8
    }

    fn max_token_bytes(&self) -> usize {
        1
    }
    fn vocabulary_size(&self) -> u64 {
        2
    }
}
impl LogitModel for RefusingModel {
    fn max_session_bytes(&self) -> u64 {
        16
    }
    fn session_scratch_bytes(&self) -> u64 {
        16
    }
    fn new_session(self: Arc<Self>) -> Result<Box<dyn TextSession>> {
        self.gate.entered.store(true, Ordering::Release);
        let released = self.gate.released.lock().unwrap();
        let _wait = self
            .gate
            .ready
            .wait_timeout_while(released, Duration::from_secs(5), |released| !*released)
            .unwrap();
        Err(Error::Unsupported(
            "transport fixture has no model math".into(),
        ))
    }
}
fn request() -> Request {
    Request {
        model: "fixture".into(),
        input: "x".into(),
        chat: false,
        max_tokens: 1,
        stream: false,
        token_metrics: None,
    }
}

#[test]
fn server_stop_preserves_callers_runtime_active_and_queued_sdk_tasks() {
    let _lock = test_support::lock();
    let host = test_support::host();
    let baseline = host.serving_bytes();
    let gate = Arc::new(Gate {
        released: Mutex::new(false),
        ready: Condvar::new(),
        entered: AtomicBool::new(false),
    });
    let runtime = Runtime::builder().build().unwrap();
    let _release_on_unwind = Release(gate.clone());
    let model: Arc<dyn LogitModel> = Arc::new(RefusingModel {
        source: SourceIdentity::for_new_allocation().unwrap(),
        gate: gate.clone(),
    });
    runtime
        .configure_text(|| {
            Router::new(
                [("fixture".into(), model)].into_iter().collect(),
                1,
                1,
                8,
                1,
                host.clone(),
                Some(4),
            )
        })
        .unwrap();
    let server = Server::builder(runtime.clone())
        .bind("127.0.0.1:0".parse().unwrap())
        .build()
        .unwrap()
        .start()
        .unwrap();
    let active = runtime.request_text(request()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    while !gate.entered.load(Ordering::Acquire) {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
    let queued = runtime.request_text(request()).unwrap();
    server.shutdown().unwrap();
    assert!(!runtime.status().closed);
    assert_eq!(
        runtime
            .with_text_router(|router| Ok(router.queue_snapshot().pending))
            .unwrap(),
        1
    );
    gate.release();
    for events in [active, queued] {
        match events.events.recv_timeout(Duration::from_secs(3)).unwrap() {
            ResponseEvent::Error(error) => {
                assert_eq!((error.status, error.code), (400, "unsupported"));
                assert!(
                    error
                        .message
                        .contains("transport fixture has no model math")
                );
            }
            _ => panic!("non-executable fixture must not produce output"),
        }
    }
    runtime.shutdown().unwrap();
    drop(runtime);
    assert_eq!(host.serving_bytes(), baseline);
}

fn scoped_server(runtime: &Runtime) -> ServerHandle {
    Server::builder(runtime.clone())
        .bind("127.0.0.1:0".parse().unwrap())
        .api_key(Some("secret".into()))
        // Deliberately reuse the compatibility opt-in key, not the actual
        // generation identity. Listeners must never share on that basis.
        .prefix_sharing_scope(Some(PrefixSharingScope::new(7).unwrap()))
        .build()
        .unwrap()
        .start()
        .unwrap()
}
fn post_socket(address: SocketAddr, path: &str, value: serde_json::Value) -> std::net::TcpStream {
    use std::io::Write;
    let body = value.to_string();
    let mut socket = std::net::TcpStream::connect(address).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(4)))
        .unwrap();
    write!(socket,"POST {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
    socket
}
fn post_json(address: SocketAddr, path: &str, value: serde_json::Value) -> serde_json::Value {
    use std::io::Read;
    let mut socket = post_socket(address, path, value);
    let mut raw = String::new();
    socket.read_to_string(&mut raw).unwrap();
    assert!(raw.starts_with("HTTP/1.1 200"), "{raw}");
    serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap()
}
fn wait_for(mut ready: impl FnMut() -> bool) {
    let end = Instant::now() + Duration::from_secs(3);
    while !ready() {
        assert!(
            Instant::now() < end,
            "scope lifecycle boundary not observed"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn scoped_stop_sweeps_queued_producers_without_waiting_for_unrelated_active_work() {
    let _lock = test_support::lock();
    let host = test_support::host();
    let baseline = host.serving_bytes();
    let gate = Arc::new(Gate {
        released: Mutex::new(false),
        ready: Condvar::new(),
        entered: AtomicBool::new(false),
    });
    let runtime = Runtime::builder().build().unwrap();
    let _release = Release(gate.clone());
    let model: Arc<dyn LogitModel> = Arc::new(RefusingModel {
        source: SourceIdentity::for_new_allocation().unwrap(),
        gate: gate.clone(),
    });
    runtime
        .configure_text(|| {
            Router::new(
                [("fixture".into(), model)].into_iter().collect(),
                1,
                1,
                8,
                1,
                host.clone(),
                Some(4),
            )
        })
        .unwrap();
    let active = runtime.request_text(request()).unwrap();
    wait_for(|| gate.entered.load(Ordering::Acquire));
    let peer = runtime.request_text(request()).unwrap();
    let server = scoped_server(&runtime);
    let socket = post_socket(
        server.local_addr(),
        "/v1/completions",
        serde_json::json!({"model":"fixture","prompt":"x","max_tokens":1}),
    );
    wait_for(|| {
        runtime
            .with_text_router(|router| Ok(router.queue_snapshot().pending))
            .unwrap()
            == 2
    });
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        tx.send(server.shutdown()).unwrap();
    });
    let stopped = rx.recv_timeout(Duration::from_secs(2));
    let pending = runtime
        .with_text_router(|router| Ok(router.queue_snapshot().pending))
        .unwrap();
    // Always release the original blocked worker before asserting or joining.
    gate.release();
    worker.join().unwrap();
    stopped
        .expect("scoped queue retirement must not await unrelated worker")
        .unwrap();
    assert_eq!(pending, 1);
    drop(socket);
    for events in [active, peer] {
        assert!(
            matches!(events.events.recv_timeout(Duration::from_secs(3)).unwrap(),ResponseEvent::Error(error) if error.code=="unsupported")
        );
    }
    runtime.shutdown().unwrap();
    drop(runtime);
    assert_eq!(host.serving_bytes(), baseline);
}

// A finite transport/worker lifecycle fixture, not model math. It uses the
// actual semantic cache and delays only the post-terminal publication hook.
use std::collections::BTreeMap;
use zerogravity_engine::{
    model_instance::execution::{
        Completion, Executor, Prefill, Published, SingleCompleted, WorkPolicy, WorkerConfig,
    },
    router::{
        TextInput,
        worker::{Active, SchedulerSnapshot},
    },
    state_cache::{PrefixCache, PrefixCacheEviction, PrefixCompatibility},
};
struct LateModel {
    source: SourceIdentity,
    gate: Arc<Gate>,
    cache: Mutex<PrefixCache<u32, (), SourceIdentity>>,
}
struct TinyTokenizer;
impl TextTokenizer for TinyTokenizer {
    fn eos(&self) -> u32 {
        2
    }
    fn decode(&self, tokens: &[u32], _: bool) -> Result<String> {
        Ok("x".repeat(tokens.len()))
    }
    fn prompt_tokens(&self, input: &str, _: bool) -> Result<Vec<u32>> {
        Ok(vec![u32::from(input == "hold")])
    }
    fn prompt_token_bound(&self, _: usize, _: bool) -> usize {
        1
    }
    fn admitted_prompt_scratch_bound(&self, _: usize, _: bool) -> Result<u64> {
        Ok(0)
    }
    fn decode_scratch_bound(&self, tokens: usize) -> usize {
        tokens
    }
    fn semantic_prompt_bound(
        &self,
        input: &TextInput,
    ) -> Result<zerogravity_engine::model_instance::PromptBounds> {
        Ok(zerogravity_engine::model_instance::PromptBounds {
            input_bytes: input.content_bytes().unwrap(),
            tokens: 1,
            scratch_bytes: 0,
        })
    }
    fn semantic_prompt_tokens(&self, input: &TextInput) -> Result<Vec<u32>> {
        let text = match input {
            TextInput::Raw(text) | TextInput::User(text) => text,
            TextInput::Conversation(turns) => &turns.last().unwrap().text,
        };
        self.prompt_tokens(text, input.is_chat())
    }
}
impl PreparedModel for LateModel {
    fn source(&self) -> SourceIdentity {
        self.source
    }
    fn tokenizer(&self) -> Arc<dyn TextTokenizer> {
        Arc::new(TinyTokenizer)
    }
    fn max_context(&self) -> usize {
        8
    }
    fn max_token_bytes(&self) -> usize {
        1
    }
    fn vocabulary_size(&self) -> u64 {
        3
    }
    fn public_realtime_text(&self) -> bool {
        true
    }
}
struct LateExecutor;
impl Executor for LateExecutor {
    type Model = Arc<LateModel>;
    type State = usize;
    type Lease = ();
    type Ready = std::convert::Infallible;
    fn open(
        _: &Self::Model,
        _: &str,
        _: &Arc<AtomicBool>,
        _: &zerogravity_engine::router::pending::ServingHost,
    ) -> std::result::Result<(usize, ()), ServiceError> {
        Ok((0, ()))
    }
    fn prefill(_: &Self::Model) -> Prefill {
        Prefill::Atomic
    }
    fn group(_: &Self::Model) -> usize {
        0
    }
    fn frontier(state: &usize) -> usize {
        *state
    }
    fn selected(_: &mut usize) -> std::result::Result<u32, ServiceError> {
        Ok(0)
    }
    fn has_feedback(state: &usize) -> bool {
        *state != 0
    }
    fn single(row: &mut Active<Self>) -> std::result::Result<SingleCompleted, ServiceError> {
        assert_eq!(row.cursor, 0);
        row.state = row.prompt.len();
        Ok(SingleCompleted {
            completion: Completion::default(),
            published: Ok(Published {
                consumed: row.prompt.len(),
                readout: true,
                observed_at: Instant::now(),
                observation: None,
            }),
        })
    }
    fn cache_completed(
        model: &Self::Model,
        _: &usize,
        prompt: &[u32],
        _: &[u32],
        scope: Option<PrefixSharingScope>,
    ) -> std::result::Result<(), ServiceError> {
        let key = scope.expect("fixture scoped request");
        if prompt == [1] {
            model.gate.entered.store(true, Ordering::Release);
            let guard = model.gate.released.lock().unwrap();
            let (released, _) = model
                .gate
                .ready
                .wait_timeout_while(guard, Duration::from_secs(5), |released| !*released)
                .unwrap();
            assert!(*released, "test failed to release terminal publication");
        }
        model
            .cache
            .lock()
            .unwrap()
            .insert(
                PrefixCompatibility::new(model.source, key),
                Arc::from(prompt),
                Arc::new(()),
                prompt.len(),
            )
            .unwrap();
        Ok(())
    }
    fn invalidate_prefix_scope(
        models: &BTreeMap<String, Self::Model>,
        scope: PrefixSharingScope,
    ) -> std::result::Result<PrefixCacheEviction, ServiceError> {
        let mut total = PrefixCacheEviction::default();
        for model in models.values() {
            let evicted = model.cache.lock().unwrap().invalidate_scope(scope);
            total.entries += evicted.entries;
            total.weight += evicted.weight;
        }
        Ok(total)
    }
    fn diagnostics(
        _: &BTreeMap<String, Self::Model>,
        _: &SchedulerSnapshot,
    ) -> std::result::Result<serde_json::Value, ServiceError> {
        Ok(serde_json::json!({}))
    }
}

#[test]
fn scoped_stop_waits_for_late_terminal_retention_and_purges_only_its_generation() {
    let _lock = test_support::lock();
    let host = test_support::host();
    let baseline = host.serving_bytes();
    // Exercise every text-producing protocol: ordinary HTTP completion,
    // background Responses and Realtime over the same scheduler seam.
    for route in ["completion", "background", "realtime"] {
        let gate = Arc::new(Gate {
            released: Mutex::new(false),
            ready: Condvar::new(),
            entered: AtomicBool::new(false),
        });
        let runtime = Runtime::builder().build().unwrap();
        let _release = Release(gate.clone());
        let model = Arc::new(LateModel {
            source: SourceIdentity::for_new_allocation().unwrap(),
            gate: gate.clone(),
            cache: Mutex::new(PrefixCache::new(8, 8).unwrap()),
        });
        runtime
            .configure_text(|| {
                Router::with_executor::<LateExecutor>(
                    [("fixture".into(), model.clone())].into_iter().collect(),
                    host.clone(),
                    WorkerConfig {
                        workers: 1,
                        active: 1,
                        context: 8,
                        output: 1,
                        max_pending: Some(4),
                        policy: WorkPolicy::Sequential,
                    },
                )
            })
            .unwrap();
        let b = scoped_server(&runtime);
        let warm = serde_json::json!({"model":"fixture","prompt":"warm","max_tokens":1});
        assert_eq!(
            post_json(b.local_addr(), "/v1/completions", warm.clone())["choices"][0]["text"],
            "x"
        );
        wait_for(|| model.cache.lock().unwrap().len() == 1);
        let a = scoped_server(&runtime);
        let address = a.local_addr();
        let mut socket = None;
        let mut realtime = None;
        match route {
            "completion" => {
                socket = Some(post_socket(
                    address,
                    "/v1/completions",
                    serde_json::json!({"model":"fixture","prompt":"hold","max_tokens":1}),
                ));
            }
            "background" => {
                let response = post_json(
                    address,
                    "/v1/responses",
                    serde_json::json!({"model":"fixture","input":"hold","max_output_tokens":1,"background":true,"store":true}),
                );
                assert!(response["id"].is_string());
            }
            "realtime" => {
                use super::websocket_tests::{
                    realtime::{read, respond, user},
                    upgrade,
                };
                let mut ws = upgrade(address);
                read(&mut ws, "session.created");
                user(&mut ws, "hold");
                respond(&mut ws);
                realtime = Some(ws);
            }
            _ => unreachable!(),
        }
        wait_for(|| gate.entered.load(Ordering::Acquire));
        if let Some(socket) = &mut socket {
            use std::io::Read;
            let mut raw = String::new();
            socket.read_to_string(&mut raw).unwrap();
            assert!(raw.starts_with("HTTP/1.1 200"), "{raw}");
        }
        if let Some(ws) = &mut realtime {
            let done = super::websocket_tests::realtime::read(ws, "response.done");
            assert_eq!(done["response"]["usage"]["output_tokens"], 1);
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            tx.send(a.shutdown()).unwrap();
        });
        // Wait for ingress to close, then check that the producer barrier
        // has not incorrectly reported stop complete after terminal delivery.
        wait_for(|| std::net::TcpStream::connect(address).is_err());
        let early = rx.recv_timeout(Duration::from_millis(100));
        let before = model.cache.lock().unwrap().len();
        gate.release();
        worker.join().unwrap();
        assert!(
            matches!(early, Err(std::sync::mpsc::RecvTimeoutError::Timeout)),
            "{route}: stop preceded terminal producer retirement"
        );
        rx.recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
        assert_eq!(before, 1);
        assert_eq!(
            model.cache.lock().unwrap().len(),
            1,
            "{route}: late A retention must be purged, B kept"
        );
        drop((socket, realtime));
        let replacement = scoped_server(&runtime);
        post_json(replacement.local_addr(), "/v1/completions", warm.clone());
        wait_for(|| model.cache.lock().unwrap().len() == 2);
        replacement.shutdown().unwrap();
        assert_eq!(model.cache.lock().unwrap().len(), 1);
        b.shutdown().unwrap();
        assert!(model.cache.lock().unwrap().is_empty());
        runtime.shutdown().unwrap();
        drop((model, runtime));
        assert_eq!(host.serving_bytes(), baseline);
    }
}
