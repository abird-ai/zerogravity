//! Explicit existing-source embedded acceptance; never acquires weights.
#[cfg(all(
    feature = "cpu",
    feature = "text",
    feature = "cache",
    feature = "serve"
))]
#[allow(dead_code)]
#[path = "support/language_pipeline.rs"]
mod language_pipeline;

use std::{
    future::Future,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
};

struct ThreadWake(std::thread::Thread);
impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}
fn block_on<T>(future: impl Future<Output = T>) -> T {
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        if let Poll::Ready(result) = Pin::as_mut(&mut future).poll(&mut context) {
            return result;
        }
        std::thread::park_timeout(std::time::Duration::from_secs(30));
    }
}
#[test]
fn ordinary_load_rejects_multiple_aliases_before_source_io() {
    block_on(async {
        let service = zerogravity::Service::embedded().await.unwrap();
        let error = service
            .client()
            .load(zerogravity::models::ModelLoadRequest::CpuText {
                declared: vec![
                    ("first".into(), "/source-not-opened".into()),
                    ("second".into(), "/source-not-opened".into()),
                ],
                config: Default::default(),
            })
            .await
            .err()
            .expect("explicit route-set API required");
        assert!(
            matches!(error, zerogravity::control::ControlError::Service(error) if error.code == "route_set_required")
        );
        assert_eq!(service.runtime().status().loaded_models, 0);
        service.shutdown().await.unwrap();
    });
}
#[cfg(all(
    feature = "cpu",
    feature = "text",
    feature = "cache",
    feature = "serve"
))]
#[test]
#[ignore = "existing authorized local Qwen 0.8B GGUF; no download"]
fn embedded_load_run_stream_exact_http_and_joined_shutdown() {
    use std::{
        io::{Read, Write},
        net::TcpStream,
        time::Duration,
    };
    use zerogravity::{Service, models::ModelLoadRequest, runtime::TextConfig};
    fn http(
        address: std::net::SocketAddr,
        path: &str,
        body: Option<&str>,
    ) -> (u16, serde_json::Value) {
        let mut connection = TcpStream::connect(address).unwrap();
        connection
            .set_read_timeout(Some(Duration::from_secs(90)))
            .unwrap();
        let body = body.unwrap_or("");
        let request = format!(
            "{} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            if body.is_empty() { "GET" } else { "POST" },
            body.len()
        );
        connection.write_all(request.as_bytes()).unwrap();
        let mut response = String::new();
        connection.read_to_string(&mut response).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").expect("HTTP response");
        let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        (status, serde_json::from_str(body).unwrap())
    }
    block_on(async {
        let source = std::path::PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/models/qwen35-0.8b/model.gguf"
        ));
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let loading = client.load_routes(ModelLoadRequest::CpuText {
            declared: vec![("sdk".into(), source.clone()), ("private".into(), source)],
            config: TextConfig {
                max_context: 64,
                max_output: 3,
                host_mib: 8192,
                ..Default::default()
            },
        });
        let load_id = loading.id().expect("accepted load identity");
        let mut models = loading.await.unwrap();
        let record = client.operations().get(load_id).unwrap();
        let zerogravity::service::OperationState::Completed(result) = record.state else {
            panic!("load outcome was not retained");
        };
        let zerogravity::service::RetainedValue::Models(references) =
            result.as_ref().as_ref().unwrap()
        else {
            panic!("load outcome must contain exact model references");
        };
        assert_eq!(references.len(), 2);
        let model = models.swap_remove(
            models
                .iter()
                .position(|model| model.reference().alias == "sdk")
                .unwrap(),
        );
        let input = "Continue: 1, 2, 3,";
        let answer = model.run(input).chat(false).max_tokens(2).await.unwrap();
        assert!(answer.usage().prompt_tokens > 0);
        assert!(answer.usage().completion_tokens <= 2);
        assert_eq!(
            answer.model.registration_id,
            model.inspect().unwrap().registration_id
        );
        assert!(answer.request_id.is_some());
        let mut stream = model
            .run(input)
            .chat(false)
            .max_tokens(2)
            .stream()
            .await
            .unwrap();
        let mut delivered = String::new();
        while let Some(event) = stream.try_next().await.unwrap() {
            if let Some(delta) = event.text_delta() {
                delivered.push_str(delta);
            }
        }
        let streamed = stream.result().await.unwrap();
        assert_eq!(streamed.text(), answer.text());
        assert_eq!(streamed.usage(), answer.usage());
        assert_eq!(streamed.finish_reason, answer.finish_reason);
        assert_eq!(delivered, answer.text());
        // No result future is polled while the collector drives this request.
        let mut started = model
            .run(input)
            .chat(false)
            .max_tokens(2)
            .observe_tokens(true)
            .start()
            .await
            .unwrap();
        let listener = client.serve(&model).await.unwrap();
        let address = listener.local_addr();
        assert!(
            matches!(client.inspect().unwrap().serving, zerogravity::control::ServeSummary::Listening { binding, .. } if binding == listener.binding)
        );
        drop(listener);
        let (status, models) = http(address, "/v1/models", None);
        assert_eq!(status, 200);
        let ids: Vec<_> = models["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|model| model["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["sdk"]);
        let (status, health) = http(address, "/health", None);
        assert_eq!(status, 200);
        let catalog = health["admission"]["catalog"].as_array().unwrap();
        assert_eq!(catalog.len(), 1);
        assert_eq!(
            catalog[0]["registration_id"],
            model.reference().registration_id
        );
        assert_eq!(catalog[0]["aliases"], serde_json::json!(["sdk"]));
        assert!(health["admission"].get("scheduler").is_none());
        assert!(!health.to_string().contains("private"));
        let body = serde_json::json!({ "model": "sdk", "prompt": input, "max_tokens": 2, "stream": false }).to_string();
        let (status, response) = http(address, "/v1/completions", Some(&body));
        assert_eq!(status, 200, "{response}");
        assert_eq!(response["choices"][0]["text"], answer.text());
        assert_eq!(
            response["choices"][0]["finish_reason"],
            answer.finish_reason
        );
        assert_eq!(
            response["usage"]["prompt_tokens"],
            answer.usage().prompt_tokens
        );
        assert_eq!(
            response["usage"]["completion_tokens"],
            answer.usage().completion_tokens
        );
        let collected = started.result().await.unwrap();
        assert_eq!(collected.text(), answer.text());
        assert_eq!(collected.usage(), answer.usage());
        assert_eq!(collected.finish_reason, answer.finish_reason);
        drop(started);
        let refused =
            serde_json::json!({ "model": "private", "prompt": input, "max_tokens": 2 }).to_string();
        assert_eq!(http(address, "/v1/completions", Some(&refused)).0, 404);
        let peer = Service::embedded().await.unwrap();
        let error = peer.client().unload(model.reference()).await.unwrap_err();
        assert!(
            matches!(error, zerogravity::control::ControlError::Service(error) if error.code == "wrong_service")
        );
        peer.shutdown().await.unwrap();
        service.shutdown().await.unwrap();
        assert!(client.inspect().unwrap().runtime.status.closed);
        assert!(TcpStream::connect(address).is_err());
    });
}

#[cfg(all(feature = "cpu", feature = "text", feature = "cache"))]
#[test]
#[ignore = "existing authorized local Qwen 0.8B GGUF; no download"]
fn embedded_local_path_load_run_and_joined_shutdown() {
    block_on(async {
        let source = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/models/qwen35-0.8b/model.gguf"
        ));
        let service = zerogravity::Service::embedded().await.unwrap();
        let client = service.client();
        let result: zerogravity::service::Result<_> = async {
            let model = client.load(source).await?;
            let observed = model.inspect()?;
            let answer = model
                .run("Continue: 1, 2, 3,")
                .chat(false)
                .max_tokens(2)
                .await?;
            Ok((observed, answer))
        }
        .await;
        // Always join the original owners before reporting a load/run refusal.
        let cleanup = service.shutdown().await;
        let (observed, answer) = result.unwrap();
        cleanup.unwrap();
        assert_eq!(answer.model.registration_id, observed.registration_id);
        assert!(answer.request_id.is_some());
        assert!(answer.usage().prompt_tokens > 0);
        assert!(answer.usage().completion_tokens <= 2);
        assert!(client.inspect().unwrap().runtime.status.closed);
    });
}

#[cfg(all(feature = "cpu", feature = "model-qwen35", feature = "text"))]
#[test]
#[ignore = "existing authorized local Qwen 0.8B GGUF; run alone with --exact; no download"]
fn embedded_cpu_planned_run_stream_http_and_joined_shutdown() {
    use zerogravity::{
        Service,
        models::ModelLoadRequest,
        run::{
            config::{RunOverrides, resolve},
            cpu::Plan,
        },
        run_policy::{Backend, Origin},
    };
    #[cfg(feature = "serve")]
    fn completion(address: std::net::SocketAddr, body: &str) -> (u16, serde_json::Value) {
        use std::io::{Read, Write};
        let mut connection = std::net::TcpStream::connect(address).unwrap();
        connection
            .set_read_timeout(Some(std::time::Duration::from_secs(90)))
            .unwrap();
        write!(connection, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        let mut response = String::new();
        connection.read_to_string(&mut response).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").unwrap();
        (
            head.split_whitespace().nth(1).unwrap().parse().unwrap(),
            serde_json::from_str(body).unwrap(),
        )
    }
    block_on(async {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let source = root.join("../../target/models/qwen35-0.8b/model.gguf");
        let input = "Continue: 1, 2, 3,";
        let mut overrides = RunOverrides {
            model: Some(source.to_string_lossy().into_owned()),
            backend: Some(Backend::Cpu),
            task: zerogravity::pipelines::TaskDoc {
                prompt: Some(input.into()),
                context: Some(64),
                max_tokens: Some(2),
                raw: Some(true),
                ..Default::default()
            },
            ..Default::default()
        };
        let default = resolve(None, overrides.clone(), root, Origin::Caller).unwrap();
        assert_eq!(default.task.prefill_chunk, 128);
        overrides.task.prefill_chunk = Some(7);
        let request = resolve(None, overrides, root, Origin::Caller).unwrap();
        let plan = Plan::new(request, zerogravity::devices::discover().unwrap()).unwrap();
        plan.require_proposal().unwrap();
        assert_eq!(plan.task().prefill_chunk, 7);
        assert_eq!(plan.decision()["prefill_chunk"], 7);
        let alias = plan.model_alias().to_owned();
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let result: zerogravity::service::Result<_> = async {
            let loading = client.load_routes(ModelLoadRequest::CpuPlanned(plan));
            let load_id = loading.id().expect("accepted native load operation");
            let mut models = loading.await?;
            assert_eq!(models.len(), 1);
            let model = models.remove(0);
            let observed = model.inspect()?;
            let answer = model.run(input).chat(false).max_tokens(2).await?;
            let mut stream = model.run(input).chat(false).max_tokens(2).stream().await?;
            let mut delivered = String::new();
            while let Some(event) = stream.try_next().await? {
                if let Some(delta) = event.text_delta() { delivered.push_str(delta); }
            }
            let streamed = stream.result().await?;
            #[cfg(not(feature = "serve"))]
            let http = None::<(std::net::SocketAddr, (u16, serde_json::Value))>;
            #[cfg(feature = "serve")]
            let http = Some({
                let listener = client.serve(&model).await?;
                let address = listener.local_addr();
                let body = serde_json::json!({"model": alias, "prompt": input, "max_tokens": 2, "stream": false}).to_string();
                (address, completion(address, &body))
            });
            Ok((load_id, model.reference().clone(), observed, answer, streamed, delivered, http))
        }.await;
        let cleanup = service.shutdown().await;
        let (_load_id, reference, observed, answer, streamed, delivered, _http) = result.unwrap();
        cleanup.unwrap();
        assert_eq!(reference.alias, alias);
        assert_eq!(reference.registration_id, observed.registration_id);
        assert_eq!(answer.model.registration_id, reference.registration_id);
        assert!(answer.request_id.is_some());
        assert!(answer.usage().prompt_tokens > 7);
        assert!(answer.usage().completion_tokens <= 2);
        assert_eq!(streamed.text(), answer.text());
        assert_eq!(streamed.usage(), answer.usage());
        assert_eq!(streamed.finish_reason, answer.finish_reason);
        assert_eq!(delivered, answer.text());
        assert!(client.inspect().unwrap().runtime.status.closed);
        #[cfg(feature = "serve")]
        {
            let (address, (status, response)) = _http.unwrap();
            assert_eq!(status, 200, "{response}");
            assert_eq!(response["choices"][0]["text"], answer.text());
            assert_eq!(
                response["choices"][0]["finish_reason"],
                answer.finish_reason
            );
            assert_eq!(
                response["usage"]["prompt_tokens"],
                answer.usage().prompt_tokens
            );
            assert_eq!(
                response["usage"]["completion_tokens"],
                answer.usage().completion_tokens
            );
            assert!(std::net::TcpStream::connect(address).is_err());
        }
    });
}

#[cfg(all(
    feature = "cpu",
    feature = "text",
    feature = "cache",
    feature = "serve"
))]
#[test]
#[ignore = "existing authorized local Qwen 0.8B GGUF; run alone with --exact; no download"]
fn cached_cpu_live_registration_retains_admitted_chain_and_retires_original_owners() {
    use std::{
        io::{Read, Write},
        net::{SocketAddr, TcpStream},
        time::{Duration, Instant},
    };
    use zerogravity::{
        Client, Service,
        authoring::{TaskBinding, TaskDefinition},
        client::{
            UsageScope,
            adapter::{Command, CommandResult, Grants, Query, QueryResult, TaskOperationState},
        },
        models::{ModelLifecycle, ModelLoadRequest},
        pipelines::ModelInstance,
        runtime::TextConfig,
        service::{ActivationRef, ActivationSnapshot, ActivationStatus, OperationState},
    };
    struct StoreDirectory(std::path::PathBuf);
    impl Drop for StoreDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn published(client: &Client, reference: ActivationRef) -> ActivationSnapshot {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let snapshot = client.activation(reference).unwrap();
            match &snapshot.state {
                ActivationStatus::Published(_) => {
                    let operation = snapshot.current_operation.expect("original live operation");
                    if let OperationState::Completed(outcome) =
                        client.operations().get(operation).unwrap().state
                    {
                        outcome.as_ref().as_ref().unwrap();
                        return snapshot;
                    }
                }
                ActivationStatus::Accepted | ActivationStatus::Started => {}
                other => panic!("unexpected durable activation outcome: {other:?}"),
            }
            assert!(Instant::now() < deadline, "durable activation deadline");
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    fn completion(address: SocketAddr, body: &str) -> (u16, serde_json::Value) {
        let mut connection = TcpStream::connect(address).unwrap();
        connection
            .set_read_timeout(Some(Duration::from_secs(90)))
            .unwrap();
        write!(connection, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        let mut response = String::new();
        connection.read_to_string(&mut response).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").unwrap();
        (
            head.split_whitespace().nth(1).unwrap().parse().unwrap(),
            serde_json::from_str(body).unwrap(),
        )
    }
    let source = std::path::PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/models/qwen35-0.8b/model.gguf"
    ));
    let config = TextConfig {
        max_context: 64,
        max_output: 3,
        host_mib: 8192,
        ..Default::default()
    };
    let request = |alias: &str, path: std::path::PathBuf, config| ModelLoadRequest::CpuText {
        declared: vec![(alias.into(), path)],
        config,
    };
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let directory = StoreDirectory(
        std::env::temp_dir().join(format!("zg-live-activation-{}-{stamp}", std::process::id())),
    );
    std::fs::create_dir(&directory.0).unwrap();
    let store_path = directory.0.join("commands.json");
    let service = Service::builder()
        .recipe_store(&store_path, Default::default())
        .build_blocking()
        .unwrap();
    let client = service.client();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut first = client
            .load_routes(request("live-a", source.clone(), config))
            .wait()
            .unwrap();
        assert_eq!(first.len(), 1);
        let a = first.remove(0);
        let input = "Continue: 1, 2, 3,";
        let answer = a.run(input).chat(false).max_tokens(2).wait().unwrap();
        let a_before = a.inspect().unwrap();
        let a_owner = client.runtime().models().resolve("live-a").unwrap();
        let a_weak = Arc::downgrade(a_owner.prepared());
        let pending_a = a
            .run(input)
            .chat(false)
            .max_tokens(2)
            .submit_blocking()
            .unwrap();

        let mut added = client
            .load_routes(request("live-b", source.clone(), config))
            .wait()
            .unwrap();
        assert_eq!(added.len(), 1, "live add returns only its new registration");
        let b = added.remove(0);
        let b_before = b.inspect().unwrap();
        assert_ne!(a.reference().registration_id, b.reference().registration_id);
        assert_eq!(client.inspect().unwrap().runtime.status.loaded_owners, 2);
        let a_after = client.runtime().models().resolve("live-a").unwrap();
        assert!(a_owner.shares_source(&a_after));
        assert_eq!(a.inspect().unwrap().source, a_before.source);
        assert_eq!(a.reference().registration_id, a_before.registration_id);
        drop((a_owner, a_after));
        let resumed_a = pending_a.wait().unwrap();
        assert_eq!(resumed_a.text(), answer.text());
        assert_eq!(resumed_a.usage(), answer.usage());
        assert_eq!(resumed_a.finish_reason, answer.finish_reason);
        let b_owner = client.runtime().models().resolve("live-b").unwrap();
        let b_weak = Arc::downgrade(b_owner.prepared());
        drop(b_owner);

        let missing = source.with_file_name("not-an-authorized-source.gguf");
        assert!(
            client
                .load_routes(request("failed", missing, config))
                .wait()
                .is_err()
        );
        assert!(
            client
                .load_routes(request(
                    "mismatch",
                    source.clone(),
                    TextConfig {
                        max_context: config.max_context + 1,
                        ..config
                    }
                ))
                .wait()
                .is_err()
        );
        let after_refusal = a.inspect().unwrap();
        assert_eq!(after_refusal.registration_id, a_before.registration_id);
        assert_eq!(after_refusal.source, a_before.source);
        assert!(client.resolve("failed").is_err());
        assert!(client.resolve("mismatch").is_err());
        assert_eq!(client.inspect().unwrap().runtime.status.loaded_owners, 2);

        let b_direct = b.run(input).chat(false).max_tokens(2).wait().unwrap();
        assert_eq!(b_direct.text(), answer.text());
        assert_eq!(b_direct.usage(), answer.usage());
        let baseline = b
            .run(answer.text())
            .chat(false)
            .max_tokens(2)
            .wait()
            .unwrap();
        let graph = language_pipeline::graph(
            ["writer", "reviewer"]
                .into_iter()
                .map(|id| ModelInstance {
                    id: id.into(),
                    target: "qwen3.5-0.8b".into(),
                    source: None,
                    model_config: None,
                    tokenizer: None,
                    snapshot: None,
                    native_artifacts: None,
                })
                .collect(),
        );
        let draft = client
            .drafts()
            .create(TaskDefinition {
                graph,
                pipeline: "chain".into(),
                bindings: vec![
                    TaskBinding {
                        model: "writer".into(),
                        reference: a.reference(),
                    },
                    TaskBinding {
                        model: "reviewer".into(),
                        reference: b.reference(),
                    },
                ],
            })
            .unwrap();
        let revision = client.drafts().freeze(draft).unwrap();
        let recipe = client.drafts().revision(revision).unwrap().recipe();
        let saved_recipe = client
            .recipes()
            .save("chain-recipe", recipe.clone())
            .unwrap();
        let task = client.prepare_task(revision).wait().unwrap();
        let snapshot = task.inspect().unwrap();
        assert_eq!(snapshot.stages.len(), 2);
        assert_eq!(snapshot.stages[0].model, a.reference());
        assert_eq!(snapshot.stages[1].model, b.reference());
        let second_client = service.client();
        assert_eq!(
            serde_json::to_value(second_client.recipes().get(saved_recipe).unwrap()).unwrap(),
            serde_json::to_value(&recipe).unwrap()
        );
        assert_eq!(
            second_client
                .task(snapshot.reference)
                .unwrap()
                .inspect()
                .unwrap(),
            snapshot
        );

        let next_draft = client
            .drafts()
            .create(TaskDefinition {
                graph: language_pipeline::graph(vec![ModelInstance {
                    id: "writer".into(),
                    target: "qwen3.5-0.8b".into(),
                    source: None,
                    model_config: None,
                    tokenizer: None,
                    snapshot: None,
                    native_artifacts: None,
                }]),
                pipeline: "chain".into(),
                bindings: vec![TaskBinding {
                    model: "writer".into(),
                    reference: a.reference(),
                }],
            })
            .unwrap();
        let next_revision = client.drafts().freeze(next_draft).unwrap();
        let next_task = client.prepare_task(next_revision).wait().unwrap();
        let inactive = client.task_binding("assistant").unwrap();
        assert_eq!(inactive.reference.generation, 0);
        assert!(inactive.task.is_none());
        let activation = client
            .activate_task_keyed("activate-chain", "assistant", task.reference(), 0)
            .unwrap();
        let activated = published(&client, activation.reference);
        let ActivationStatus::Published(active) = &activated.state else {
            panic!("published task binding");
        };
        assert_eq!(active.reference.generation, 1);
        assert_eq!(active.task, Some(snapshot.reference));
        assert_eq!(client.task_binding("assistant").unwrap(), *active);
        assert_eq!(activated.current_binding, Some(active.reference.clone()));
        assert_eq!(
            client
                .activate_task_keyed("activate-chain", "assistant", task.reference(), 0)
                .unwrap(),
            activated
        );
        assert!(
            client
                .activate_task_keyed("activate-chain", "assistant", next_task.reference(), 0)
                .is_err()
        );
        assert_eq!(
            client
                .forget_task(task.reference())
                .unwrap_err()
                .into_service()
                .code,
            "active_task_binding"
        );

        let mut cancelled = task.run(input).max_tokens(2).submit_blocking().unwrap();
        cancelled.cancel().unwrap();
        assert_eq!(cancelled.wait().unwrap_err().code, "cancelled");
        let listener = client.serve(&a).start().wait().unwrap();
        let address = listener.local_addr();
        let body = serde_json::json!({ "model": "live-a", "prompt": input, "max_tokens": 2, "stream": false }).to_string();
        let (status, response) = completion(address, &body);
        assert_eq!(status, 200, "{response}");
        assert_eq!(response["choices"][0]["text"], answer.text());
        assert_eq!(
            response["choices"][0]["finish_reason"],
            answer.finish_reason
        );
        assert_eq!(
            response["usage"]["prompt_tokens"],
            answer.usage().prompt_tokens
        );
        assert_eq!(
            response["usage"]["completion_tokens"],
            answer.usage().completion_tokens
        );
        let private =
            serde_json::json!({ "model": "live-b", "prompt": input, "max_tokens": 2 }).to_string();
        assert_eq!(completion(address, &private).0, 404);

        let b_completed = b.inspect().unwrap().performance.completed_requests;
        let old_binding = client.bound_task(active.reference.clone()).unwrap();
        let stale_builder = old_binding.run(input).max_tokens(2);
        let admitted = old_binding
            .run(input)
            .max_tokens(2)
            .submit_blocking()
            .unwrap();
        let pinned = b.inspect().unwrap();
        assert!(pinned.admitted_requests > 0);
        assert_eq!(pinned.performance.completed_requests, b_completed);

        let replacement_command = Command::ActivateTaskKeyed {
            key: "activate-writer".into(),
            name: "assistant".into(),
            reference: next_task.reference(),
            expected_generation: active.reference.generation,
        };
        let prepare_only = client.restricted(Grants {
            prepare: true,
            ..Default::default()
        });
        assert_eq!(
            prepare_only
                .command(replacement_command.clone())
                .unwrap_err()
                .code
                .as_ref(),
            "permission_denied"
        );
        assert_eq!(client.task_binding("assistant").unwrap(), *active);
        let adapter = client.restricted(Grants {
            activate: true,
            observe: true,
            ..Default::default()
        });
        let CommandResult::Activation(replacement) = adapter.command(replacement_command).unwrap()
        else {
            panic!("adapter accepted durable activation");
        };
        let replaced = published(&client, replacement.reference);
        let ActivationStatus::Published(current) = &replaced.state else {
            panic!("replacement task binding");
        };
        assert_eq!(current.reference.generation, 2);
        assert_eq!(current.task, Some(next_task.reference()));
        assert_eq!(client.task_binding("assistant").unwrap(), *current);
        let QueryResult::TaskBinding(observed) = adapter
            .query(Query::TaskBinding {
                name: "assistant".into(),
            })
            .unwrap()
        else {
            panic!("adapter current task binding");
        };
        assert_eq!(observed, *current);
        let QueryResult::Operation(operation) = adapter
            .query(Query::Operation {
                id: replaced.current_operation.unwrap(),
            })
            .unwrap()
        else {
            panic!("adapter activation operation");
        };
        let TaskOperationState::BindingSucceeded(terminal_binding) = operation.state else {
            panic!("adapter activation terminal");
        };
        assert_eq!(terminal_binding, *current);
        let QueryResult::Activation(observed) = adapter
            .query(Query::Activation {
                reference: replaced.reference,
            })
            .unwrap()
        else {
            panic!("adapter durable activation");
        };
        assert_eq!(observed, replaced);
        assert_eq!(stale_builder.wait().unwrap_err().code, "stale_task_binding");
        assert_eq!(
            client
                .activate_task("assistant", task.reference(), 0)
                .wait()
                .unwrap_err()
                .into_service()
                .code,
            "stale_task_binding"
        );
        assert_eq!(
            client
                .deactivate_task(active.reference.clone())
                .wait()
                .unwrap_err()
                .into_service()
                .code,
            "stale_task_binding"
        );
        let mut foreign = task.reference();
        foreign.service_id += 1;
        assert_eq!(
            client
                .activate_task("assistant", foreign, current.reference.generation)
                .wait()
                .unwrap_err()
                .into_service()
                .code,
            "wrong_service"
        );
        let forgotten = client.prepare_task(next_revision).wait().unwrap();
        client.forget_task(forgotten.reference()).unwrap();
        assert_eq!(
            client
                .activate_task(
                    "assistant",
                    forgotten.reference(),
                    current.reference.generation,
                )
                .wait()
                .unwrap_err()
                .into_service()
                .code,
            "prepared_task_unavailable"
        );
        assert_eq!(client.task_binding("assistant").unwrap(), *current);
        let new_output = client
            .bound_task(current.reference.clone())
            .unwrap()
            .run(input)
            .max_tokens(2)
            .wait()
            .unwrap();
        assert_eq!(new_output.text(), answer.text());
        assert_eq!(new_output.finish_reason, answer.finish_reason);
        assert_eq!(new_output.usage().scope, UsageScope::FinalStage);
        assert_eq!(
            new_output.usage().prompt_tokens,
            answer.usage().prompt_tokens
        );
        assert_eq!(
            new_output.usage().completion_tokens,
            answer.usage().completion_tokens
        );
        assert_eq!(new_output.model, a.reference());
        assert_eq!(new_output.task, Some(next_task.reference()));
        client.forget_task(snapshot.reference).unwrap();
        let retirement = second_client.unload(b.reference());
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let state = client
                .inspect()
                .unwrap()
                .runtime
                .catalog
                .into_iter()
                .find(|model| model.registration_id == b_before.registration_id)
                .unwrap();
            if state.lifecycle == ModelLifecycle::Draining {
                assert!(state.admitted_requests > 0);
                break;
            }
            assert!(
                Instant::now() < deadline,
                "later-stage retirement did not enter drain"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(b_weak.upgrade().is_some());
        assert!(b.run(input).chat(false).max_tokens(2).wait().is_err());
        assert!(task.run(input).max_tokens(2).wait().is_err());
        let completed = admitted.wait().unwrap();
        retirement.wait().unwrap();
        assert_eq!(completed.text(), baseline.text());
        assert_eq!(completed.finish_reason, baseline.finish_reason);
        assert_eq!(completed.usage().scope, UsageScope::FinalStage);
        assert_eq!(
            completed.usage().prompt_tokens,
            baseline.usage().prompt_tokens
        );
        assert_eq!(
            completed.usage().completion_tokens,
            baseline.usage().completion_tokens
        );
        assert_eq!(completed.model, b.reference());
        assert_eq!(completed.task, Some(snapshot.reference));
        assert!(
            b_weak.upgrade().is_none(),
            "joined B retirement retains no executable source"
        );
        let rerun = a.run(input).chat(false).max_tokens(2).wait().unwrap();
        assert_eq!(rerun.text(), answer.text());
        assert_eq!(rerun.usage(), answer.usage());
        let replay = client
            .activate_task_keyed("activate-chain", "assistant", task.reference(), 0)
            .unwrap();
        assert_eq!(replay.reference, activated.reference);
        assert_eq!(replay.state, activated.state);
        assert!(replay.current_binding.is_none());
        assert_eq!(client.task_binding("assistant").unwrap(), *current);

        let deactivation = client
            .deactivate_task_keyed("retire-assistant", current.reference.clone())
            .unwrap();
        let deactivated = published(&client, deactivation.reference);
        let ActivationStatus::Published(retired) = &deactivated.state else {
            panic!("retired task binding");
        };
        assert_eq!(retired.reference.generation, 3);
        assert!(retired.task.is_none());
        assert_eq!(client.task_binding("assistant").unwrap(), *retired);
        assert!(client.bound_task(current.reference.clone()).is_err());
        client.forget_task(next_task.reference()).unwrap();
        drop(task);
        drop(next_task);
        client.unload(a.reference()).wait().unwrap();
        assert!(
            a_weak.upgrade().is_none(),
            "joined A retirement retains no executable source"
        );
        assert_eq!(client.inspect().unwrap().runtime.status.loaded_owners, 0);
        (
            address,
            activated,
            replaced,
            deactivated,
            saved_recipe,
            recipe,
        )
    }));
    let cleanup = service.shutdown_blocking();
    cleanup.unwrap();
    let (address, activated, replaced, deactivated, saved_recipe, recipe) = match result {
        Ok(result) => result,
        Err(panic) => std::panic::resume_unwind(panic),
    };
    assert!(client.inspect().unwrap().runtime.status.closed);
    assert!(TcpStream::connect(address).is_err());

    let reopened = Service::builder()
        .recipe_store(&store_path, Default::default())
        .build_blocking()
        .unwrap();
    let fresh = reopened.client();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        assert_eq!(
            fresh.recipes().lookup("chain-recipe").unwrap(),
            saved_recipe
        );
        let recovered_recipe = fresh.recipes().get(saved_recipe).unwrap();
        assert_eq!(recovered_recipe.validate().unwrap(), 2);
        assert_eq!(
            serde_json::to_value(recovered_recipe).unwrap(),
            serde_json::to_value(&recipe).unwrap()
        );
        for (key, expected) in [
            ("activate-chain", &activated),
            ("activate-writer", &replaced),
            ("retire-assistant", &deactivated),
        ] {
            let historical = fresh.activation_command(key).unwrap();
            assert_eq!(historical.reference, expected.reference);
            assert_eq!(historical.state, expected.state);
            assert!(historical.current_operation.is_none());
            assert!(historical.current_binding.is_none());
            assert_eq!(
                fresh.reconcile_activation(historical.reference).unwrap(),
                historical
            );
        }
        let ActivationStatus::Published(original) = &activated.state else {
            panic!("historical activation");
        };
        let historical = fresh
            .activate_task_keyed("activate-chain", "assistant", original.task.unwrap(), 0)
            .unwrap();
        assert_eq!(historical.reference, activated.reference);
        assert_eq!(historical.state, activated.state);
        assert!(historical.current_binding.is_none());
        assert!(fresh.bound_task(original.reference.clone()).is_err());
        assert!(fresh.task(original.task.unwrap()).is_err());
        let inactive = fresh.task_binding("assistant").unwrap();
        assert_eq!(inactive.reference.generation, 0);
        assert!(inactive.task.is_none());
        assert!(fresh.tasks().unwrap().is_empty());
        assert_eq!(fresh.inspect().unwrap().runtime.status.loaded_owners, 0);
    }));
    reopened.shutdown_blocking().unwrap();
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    assert!(fresh.inspect().unwrap().runtime.status.closed);
}
