//! Foreground requests retain one original receipt and exact Service identity.
use super::support::*;
#[cfg(all(feature = "cpu", feature = "text", feature = "cache"))]
#[allow(dead_code)]
#[path = "../support/language_pipeline.rs"]
mod language_pipeline;
use serde_json::{Value, json};
use zerogravity::{
    Client, Service,
    client::{
        ControlClient, ControlError, ModelReference,
        adapter::{
            ErrorInfo, Grants, MAX_RUN_INPUT_BYTES, MAX_RUN_RESULT_BYTES, MAX_RUN_TOKENS,
            RunRequest, RunTarget,
        },
    },
    native::Server,
};

fn request(reference: ModelReference) -> RunRequest {
    RunRequest {
        target: RunTarget::Model { reference },
        input: "Continue: 1, 2, 3,".into(),
        max_tokens: 2,
        max_result_bytes: 1024,
        chat: false,
    }
}

fn missing(service_id: u64) -> ModelReference {
    serde_json::from_value(json!({
        "service_id": service_id,
        "registration_id": u64::MAX,
        "alias": "missing",
    }))
    .unwrap()
}

fn exact(mut value: Value) -> Value {
    match &mut value {
        Value::Number(number) => value = number.to_string().into(),
        Value::Array(values) => {
            for value in values {
                *value = exact(value.take());
            }
        }
        Value::Object(values) => {
            for value in values.values_mut() {
                *value = exact(value.take());
            }
        }
        _ => {}
    }
    value
}

fn native_refusal<T>(result: Result<T, ControlError>) -> ErrorInfo {
    match result {
        Err(ControlError::Native(error)) => error,
        Err(error) => panic!("original native refusal expected: {error}"),
        Ok(_) => panic!("refused control request was accepted"),
    }
}

async fn refusal(client: &ControlClient, request: RunRequest) -> ErrorInfo {
    native_refusal(bounded(client.run(request)).await)
}

#[tokio::test]
async fn foreground_refusals_preserve_native_grants_bounds_and_exact_targets() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let fixture = Fixture::new();
    let endpoint = fixture.endpoint();

    for grants in [
        Grants::default(),
        Grants {
            observe: true,
            run: true,
            ..Default::default()
        },
        Grants {
            observe: true,
            private_details: true,
            ..Default::default()
        },
        Grants {
            run: true,
            private_details: true,
            ..Default::default()
        },
    ] {
        let adapter = client.restricted(grants);
        let direct = ControlClient::from(adapter.clone());
        let host = start(Server::from_adapter(adapter), &endpoint).await;
        let attached: ControlClient = bounded(Client::connect(&endpoint)).await.unwrap();
        // Eager lookup needs observe, independently of run/private_details.
        let lookup = native_refusal(bounded(direct.model(missing(direct.service_id()))).await);
        assert_eq!(
            lookup.code.as_ref(),
            if grants.observe {
                "stale_registration"
            } else {
                "permission_denied"
            }
        );
        assert!(lookup.operation.is_none());
        assert_eq!(
            native_refusal(bounded(attached.model(missing(direct.service_id()))).await),
            lookup
        );
        let original = refusal(&direct, request(missing(direct.service_id()))).await;
        assert_eq!(
            refusal(&attached, request(missing(direct.service_id()))).await,
            original
        );
        assert!(original.operation.is_none());
        if !grants.run || !grants.private_details {
            assert_eq!(original.code.as_ref(), "permission_denied");
        } else {
            let base = request(missing(direct.service_id()));
            let mut invalid = Vec::new();
            for max_tokens in [0, MAX_RUN_TOKENS + 1] {
                invalid.push(RunRequest {
                    max_tokens,
                    ..base.clone()
                });
            }
            for max_result_bytes in [0, MAX_RUN_RESULT_BYTES + 1] {
                invalid.push(RunRequest {
                    max_result_bytes,
                    ..base.clone()
                });
            }
            invalid.push(RunRequest {
                input: "x".repeat(MAX_RUN_INPUT_BYTES + 1),
                ..base.clone()
            });
            for request in invalid {
                let original = refusal(&direct, request.clone()).await;
                assert_eq!(original.code.as_ref(), "invalid_run_bounds");
                assert_eq!(refusal(&attached, request).await, original);
            }
            let foreign = request(missing(direct.service_id().wrapping_add(1)));
            let foreign_original = refusal(&direct, foreign.clone()).await;
            assert_eq!(foreign_original.code.as_ref(), "wrong_service");
            assert_eq!(refusal(&attached, foreign).await, foreign_original);

            let mut canonical = serde_json::to_value(&base).unwrap();
            canonical["target"]["reference"] = exact(canonical["target"]["reference"].take());
            let response = post(
                &endpoint,
                "/zg/v1/runs",
                super::support::request(direct.service_id(), canonical.clone()),
            )
            .await;
            assert_eq!(
                decode::<ErrorInfo>(response.json()["error"].clone()),
                original
            );
            let mut malformed = canonical.clone();
            malformed["unrecognized_mutation"] = json!(true);
            for body in [
                json!({"context":{"service_id":direct.service_id().to_string()},"request":malformed}),
                json!({"context":{"service_id":direct.service_id().to_string(),"unknown":true},"request":canonical}),
                json!({"context":{"service_id":direct.service_id().to_string()},"request":canonical,"unknown":true}),
            ] {
                let response = post(&endpoint, "/zg/v1/runs", body).await;
                assert_eq!(response.status, 400, "{}", response.json());
                assert!(response.json()["result"].is_null());
            }
            let response = post(
                &endpoint,
                "/zg/v1/runs",
                super::support::request(direct.service_id().wrapping_add(1), canonical.clone()),
            )
            .await;
            assert_eq!(response.status, 409);
            assert_eq!(response.json()["error"]["code"], "stale_service_context");
            let response = post(&endpoint, "/zg/v1/runs", json!({
                "context":{"service_id":direct.service_id().to_string(),"grants":Grants::default()},
                "request":canonical,
            })).await;
            assert_eq!(response.status, 409);
            assert_eq!(response.json()["error"]["code"], "stale_grant_context");
            let body = serde_json::to_vec(&super::support::request(
                direct.service_id(),
                canonical.clone(),
            ))
            .unwrap();
            let mut bytes =
                headers("POST", "/zg/v1/runs", "Last-Event-ID: 1.0\r\n", body.len()).into_bytes();
            bytes.extend(body);
            let response = raw(&endpoint, &bytes).await;
            assert_eq!(response.status, 400);
            assert!(response.json()["result"].is_null());
        }
        bounded(host.shutdown()).await.unwrap();
    }
    assert!(
        client
            .operations()
            .list(None, 64)
            .unwrap()
            .entries
            .is_empty()
    );
    assert_eq!(client.inspect().unwrap().runtime.status.loaded_models, 0);
    bounded(service.shutdown()).await.unwrap();
}

#[cfg(all(feature = "cpu", feature = "text", feature = "cache"))]
#[tokio::test]
#[ignore = "existing authorized local Qwen 0.8B GGUF; run alone with --exact; no download"]
async fn learned_foreground_streams_match_original_output_and_cancel_on_owner_loss() {
    use std::{os::unix::fs::PermissionsExt, time::Duration};
    use zerogravity::{
        authoring::{TaskBinding, TaskDefinition},
        client::{
            ControlModelHandle, ControlRunBuilder, ControlRunEvent, ControlRunStream,
            adapter::{ModelView, RunOutput},
        },
        models::ModelLoadRequest,
        pipelines::ModelInstance,
        runtime::TextConfig,
    };

    fn owned_run(model: &ControlModelHandle) -> ControlRunBuilder {
        model
            .run("Continue: 1, 2, 3,")
            .chat(false)
            .max_tokens(2)
            .max_result_bytes(1024)
    }
    async fn inference<T>(future: impl std::future::Future<Output = T>) -> T {
        tokio::time::timeout(Duration::from_secs(180), future)
            .await
            .expect("existing-source native inference deadline")
    }
    async fn complete(
        mut stream: ControlRunStream,
    ) -> Result<
        (
            zerogravity::client::RunRef,
            String,
            zerogravity::client::adapter::RunOutput,
        ),
        ControlError,
    > {
        let reference = stream.reference().clone();
        let mut delivered = String::new();
        let mut terminals = 0;
        while let Some(event) = inference(stream.next()).await? {
            match event {
                ControlRunEvent::Text(text) => delivered.push_str(&text),
                ControlRunEvent::Done(output) => {
                    terminals += 1;
                    assert_eq!(delivered, output.text);
                    assert_eq!(output.request_id, Some(reference.request_id));
                    assert_eq!(output.model, reference.model);
                    assert_eq!(output.task, reference.task);
                }
            }
        }
        assert_eq!(terminals, 1, "EOF requires one original terminal");
        let result = inference(stream.result()).await?;
        assert_eq!(
            serde_json::to_value(inference(stream.result()).await?).unwrap(),
            serde_json::to_value(&result).unwrap(),
            "terminal result is cached without resubmission",
        );
        assert!(inference(stream.next()).await?.is_none());
        Ok((reference, delivered, result))
    }
    async fn active(service: &Service) {
        inference(async {
            loop {
                if service
                    .runtime()
                    .scheduler_snapshot()
                    .unwrap()
                    .unwrap()
                    .counters
                    .active
                    > 0
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await;
    }
    async fn retired(service: &Service) {
        inference(async {
            loop {
                let snapshot = service.runtime().scheduler_snapshot().unwrap().unwrap();
                if snapshot.counters.active == 0
                    && snapshot.queue.pending == 0
                    && snapshot.queue.in_progress == 0
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
    }

    let source = std::path::PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/models/qwen35-0.8b/model.gguf"
    ));
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let fixture = Fixture::new();
    let attached_example = std::env::var_os("ZG_ATTACHED_RUN_EXAMPLE");
    let endpoint = if attached_example.is_some() {
        for directory in ["abird", "abird/zerogravity"] {
            let directory = fixture.root.join(directory);
            std::fs::create_dir(&directory).unwrap();
            std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        zerogravity::native::Endpoint::new(fixture.root.join("abird/zerogravity/default.sock"))
            .unwrap()
    } else {
        fixture.endpoint()
    };
    let adapter = client.restricted(Grants {
        observe: true,
        run: true,
        private_details: true,
        ..Default::default()
    });
    let direct = ControlClient::from(adapter.clone());
    let mut host = Some(start(Server::from_adapter(adapter.clone()), &endpoint).await);
    let attached: ControlClient = bounded(Client::connect(&endpoint)).await.unwrap();
    let exercise: Result<(), Box<dyn std::error::Error>> = async {
        let model = inference(client.load(ModelLoadRequest::CpuText {
            declared: vec![("foreground".into(), source)],
            config: TextConfig {
                max_context: 64,
                max_output: 32,
                host_mib: 8192,
                ..Default::default()
            },
        }))
        .await?;
        let reference = model.reference();
        // Borrowed direct inspection and inference keep their original native APIs.
        assert_eq!(model.inspect()?.registration_id, reference.registration_id);
        let expected = inference(model.run("Continue: 1, 2, 3,").chat(false).max_tokens(2)).await?;
        let direct_model: ControlModelHandle = bounded(direct.model(reference.clone())).await?;
        assert_eq!(direct_model.reference(), reference);
        let first = complete(inference(owned_run(&direct_model).stream()).await?).await?;
        drop(direct_model);
        retired(&service).await;

        let bound: ControlModelHandle = bounded(attached.model(reference.clone())).await?;
        assert_eq!(bound.reference(), reference);
        let view: ModelView = bounded(bound.inspect()).await?;
        assert_eq!(view.references, vec![reference.clone()]);
        assert!(view.ready);
        assert_eq!(view.admitted_requests, 0);
        // Constructing/dropping a builder or its unpolled future submits nothing.
        let before_cold = service.runtime().scheduler_snapshot()?.unwrap();
        drop(owned_run(&bound));
        drop(owned_run(&bound).stream());
        tokio::task::yield_now().await;
        let after_cold = service.runtime().scheduler_snapshot()?.unwrap();
        assert_eq!(before_cold.counters, after_cold.counters);
        assert_eq!(before_cold.queue, after_cold.queue);
        let pending = owned_run(&bound).stream();
        drop(bound);
        drop(attached);
        // The builder owns its control view after both parent handles are gone.
        let second = complete(inference(pending).await?).await?;
        assert_eq!(client.inspect()?.runtime.status.loaded_models, 1);
        for (run, delivered, output) in [&first, &second] {
            assert_eq!(run.service_id, direct.service_id());
            assert_eq!(run.model, reference);
            assert_eq!(*delivered, expected.text());
            assert_eq!(output.text, expected.text());
            assert_eq!(output.usage, *expected.usage());
            assert_eq!(output.finish_reason, expected.finish_reason);
            assert_eq!(output.model, reference);
            assert!(output.task.is_none());
        }
        let attached: ControlClient = bounded(Client::connect(&endpoint)).await?;
        let bound: ControlModelHandle = bounded(attached.model(reference.clone())).await?;
        let mut foreign = serde_json::to_value(&reference)?;
        foreign["service_id"] = json!(direct.service_id().wrapping_add(1));
        let foreign: ModelReference = serde_json::from_value(foreign)?;
        let original = native_refusal(bounded(direct.model(foreign.clone())).await);
        assert_eq!(original.code.as_ref(), "wrong_service");
        assert!(original.operation.is_none());
        assert_eq!(
            native_refusal(bounded(attached.model(foreign)).await),
            original
        );

        // Observe can bind the live model without granting output/inference.
        let observer = client.restricted(Grants {
            observe: true,
            ..Default::default()
        });
        let observer_endpoint =
            zerogravity::native::Endpoint::new(fixture.root.join("observer.sock"))?;
        let observer_host = start(Server::from_adapter(observer), &observer_endpoint).await;
        let denial = async {
            let control = bounded(Client::connect(&observer_endpoint)).await?;
            let observed = bounded(control.model(reference.clone())).await?;
            Ok::<_, ControlError>(native_refusal(bounded(owned_run(&observed).stream()).await))
        }
        .await;
        bounded(observer_host.shutdown()).await?;
        let denial = denial?;
        assert_eq!(denial.code.as_ref(), "permission_denied");
        assert!(denial.operation.is_none());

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
        let draft = client.drafts().create(TaskDefinition {
            graph,
            pipeline: "chain".into(),
            bindings: ["writer", "reviewer"]
                .into_iter()
                .map(|id| TaskBinding {
                    model: id.into(),
                    reference: reference.clone(),
                })
                .collect(),
        })?;
        let revision = client.drafts().freeze(draft)?;
        let task = inference(client.prepare_task(revision)).await?;
        let task_expected = inference(task.run("Continue: 1, 2, 3,").max_tokens(2)).await?;
        let task_request = RunRequest {
            target: RunTarget::Task {
                reference: task.reference(),
            },
            ..request(reference.clone())
        };
        let task_run = complete(inference(attached.run(task_request)).await?).await?;
        assert_eq!(task_run.0.task, Some(task.reference()));
        assert_eq!(task_run.2.text, task_expected.text());
        assert_eq!(task_run.2.usage, *task_expected.usage());
        assert_eq!(task_run.2.finish_reason, task_expected.finish_reason);
        assert_eq!(task_run.2.model, reference);
        client.forget_task(task.reference())?;
        drop(task);

        let before = service
            .runtime()
            .scheduler_snapshot()?
            .unwrap()
            .counters
            .cancelled;
        let longer = RunRequest {
            max_tokens: 32,
            ..request(reference.clone())
        };
        let abandoned = inference(direct.run(longer)).await?;
        active(&service).await;
        abandoned.close();
        retired(&service).await;
        let after_close = service
            .runtime()
            .scheduler_snapshot()?
            .unwrap()
            .counters
            .cancelled;
        assert!(
            after_close > before,
            "explicit close cancels the original receipt"
        );
        let abandoned = inference(owned_run(&bound).max_tokens(32).stream()).await?;
        active(&service).await;
        // Control remains independently usable while the original request is live.
        bounded(attached.capabilities()).await?;
        drop(abandoned);
        retired(&service).await;
        let after = service
            .runtime()
            .scheduler_snapshot()?
            .unwrap()
            .counters
            .cancelled;
        assert!(
            after > after_close,
            "owned-builder stream drop reaches original scheduler cancellation"
        );
        let view: ModelView = bounded(bound.inspect()).await?;
        assert!(view.ready);
        assert_eq!(view.references, vec![reference.clone()]);
        assert_eq!(view.admitted_requests, 0);
        assert_eq!(client.inspect()?.runtime.status.loaded_models, 1);

        // Reuse the existing retry for IntoFuture, optionally through the public
        // connect_local example in a separate process with no config or cache.
        let retry: RunOutput = if let Some(executable) = attached_example {
            let executable = std::fs::canonicalize(executable)?;
            let reference_json = serde_json::to_string(&reference)?;
            let root = fixture.root.clone();
            let output = inference(tokio::task::spawn_blocking(move || {
                use std::{
                    io,
                    process::{Command, Stdio},
                    time::Instant,
                };
                let mut child = Command::new(executable)
                    .args([reference_json.as_str(), "Continue: 1, 2, 3,", "2"])
                    .env_clear()
                    .env("XDG_RUNTIME_DIR", &root)
                    .current_dir(root.join("abird/zerogravity"))
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()?;
                // Kill and reap inside the blocking task before the outer
                // inference deadline; timing out a JoinHandle cannot stop it.
                let deadline = Instant::now() + Duration::from_secs(170);
                loop {
                    match child.try_wait() {
                        Ok(Some(_)) => return child.wait_with_output(),
                        Ok(None) if Instant::now() < deadline => {
                            std::thread::sleep(Duration::from_millis(10));
                        }
                        status => {
                            let _ = child.kill();
                            let _ = child.wait();
                            return Err(match status {
                                Err(error) => error,
                                _ => io::Error::new(
                                    io::ErrorKind::TimedOut,
                                    "attached_run example deadline",
                                ),
                            });
                        }
                    }
                }
            }))
            .await??;
            assert!(
                output.status.success(),
                "attached_run example failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                output.stdout.len() <= BODY_LIMIT,
                "bounded example JSON output"
            );
            serde_json::from_slice(&output.stdout)?
        } else {
            inference(async { owned_run(&bound).await }).await?
        };
        let mut request_ids = [
            expected.request_id.expect("original borrowed request ID"),
            first.0.request_id,
            second.0.request_id,
            retry.request_id.expect("original collected request ID"),
        ];
        request_ids.sort_unstable();
        assert!(request_ids.windows(2).all(|ids| ids[0] != ids[1]));
        assert_eq!(retry.text, expected.text());
        assert_eq!(retry.usage, *expected.usage());
        assert_eq!(retry.finish_reason, expected.finish_reason);
        assert_eq!(retry.model, reference);
        assert!(retry.task.is_none());
        assert_eq!(
            bounded(attached.capabilities()).await?.service_id,
            direct.service_id()
        );
        assert!(bounded(bound.inspect()).await?.ready);
        assert!(
            !client.inspect()?.runtime.status.closed,
            "child/client exit cannot shut down its host"
        );
        let mut interrupted = inference(owned_run(&bound).max_tokens(32).stream()).await?;
        active(&service).await;
        bounded(host.take().unwrap().shutdown()).await?;
        let mut failed = false;
        while let Some(event) = match inference(interrupted.next()).await {
            Ok(event) => event,
            Err(_) => {
                failed = true;
                None
            }
        } {
            assert!(
                !matches!(event, ControlRunEvent::Done(_)),
                "host shutdown cannot invent completion"
            );
        }
        assert!(failed, "active transport close remains an error");
        retired(&service).await;
        assert!(!client.inspect()?.runtime.status.closed);
        assert_eq!(client.inspect()?.runtime.status.loaded_models, 1);
        inference(client.unload(reference.clone())).await?;
        assert_eq!(client.inspect()?.runtime.status.loaded_models, 0);
        assert!(
            model.inspect().is_err(),
            "the original borrowed handle is stale too"
        );

        // Restore only the endpoint, not the Service or model. The old bound
        // handle must now report native staleness rather than transport failure.
        host = Some(start(Server::from_adapter(adapter), &endpoint).await);
        let original = refusal(&direct, request(reference.clone())).await;
        assert_eq!(original.code.as_ref(), "stale_registration");
        assert!(original.operation.is_none());
        assert_eq!(
            native_refusal(bounded(attached.model(reference.clone())).await),
            original
        );
        assert_eq!(bound.reference(), reference);
        assert_eq!(
            native_refusal(bounded(owned_run(&bound).stream()).await),
            original
        );
        drop(bound);
        drop(attached);
        assert!(!client.inspect()?.runtime.status.closed);
        assert_eq!(client.inspect()?.runtime.status.loaded_models, 0);
        assert!(
            client
                .operations()
                .list(None, 64)?
                .entries
                .iter()
                .all(|operation| {
                    !matches!(operation.kind, zerogravity::service::OperationKind::Run)
                }),
            "foreground, stale and denied builders never retain Run operations"
        );
        Ok(())
    }
    .await;
    let host_cleanup = match host {
        Some(host) => bounded(host.shutdown()).await,
        None => Ok(()),
    };
    let service_cleanup = inference(service.shutdown()).await;
    exercise.unwrap();
    host_cleanup.unwrap();
    service_cleanup.unwrap();
    assert!(client.inspect().unwrap().runtime.status.closed);
}

mod protocol {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::{UnixListener, UnixStream},
        task::JoinHandle,
    };
    use zerogravity::{client::ControlRunEvent, native::Endpoint};

    fn event(name: &str, data: &Value) -> String {
        format!("event: {name}\ndata: {data}\n\n")
    }

    fn acceptance(service_id: u64) -> Value {
        json!({
            "service_id":service_id.to_string(),
            "request_id":u64::MAX.to_string(),
            "model":exact(serde_json::to_value(missing(service_id)).unwrap()),
            "task":null,
        })
    }

    fn output(reference: &Value, text: &str) -> Value {
        json!({
            "request_id":reference["request_id"],"model":reference["model"],"task":null,
            "text":text,"finish_reason":"length",
            "usage":{"prompt_tokens":"9","cached_prompt_tokens":"0","completion_tokens":"2","scope":"model"},
        })
    }

    async fn read_request(socket: &mut UnixStream) -> String {
        let mut head = Vec::new();
        while !head.ends_with(b"\r\n\r\n") {
            head.push(bounded(socket.read_u8()).await.unwrap());
            assert!(head.len() < 8 * 1024);
        }
        let head = String::from_utf8(head).unwrap();
        let length = head
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().unwrap())
            })
            .unwrap_or(0);
        assert!(length < BODY_LIMIT);
        let mut body = vec![0; length];
        bounded(socket.read_exact(&mut body)).await.unwrap();
        head
    }

    async fn peer(
        fixture: &Fixture,
        discovery: Value,
        prefix: String,
        suffix: String,
        release: Option<tokio::sync::oneshot::Receiver<()>>,
    ) -> (Endpoint, JoinHandle<()>) {
        let endpoint = Endpoint::new(fixture.root.join("peer.sock")).unwrap();
        let listener = UnixListener::bind(endpoint.path()).unwrap();
        std::fs::set_permissions(endpoint.path(), std::fs::Permissions::from_mode(0o600)).unwrap();
        let task = tokio::spawn(async move {
            let (mut socket, _) = bounded(listener.accept()).await.unwrap();
            assert!(
                read_request(&mut socket)
                    .await
                    .starts_with("GET /zg/v1/info HTTP/1.1")
            );
            let discovery = discovery.to_string();
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                discovery.len()
            );
            bounded(socket.write_all(head.as_bytes())).await.unwrap();
            bounded(socket.write_all(discovery.as_bytes()))
                .await
                .unwrap();
            drop(socket);
            let (mut socket, _) = bounded(listener.accept()).await.unwrap();
            assert!(
                read_request(&mut socket)
                    .await
                    .starts_with("POST /zg/v1/runs HTTP/1.1")
            );
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                prefix.len() + suffix.len()
            );
            bounded(socket.write_all(head.as_bytes())).await.unwrap();
            bounded(socket.write_all(prefix.as_bytes())).await.unwrap();
            if let Some(release) = release {
                bounded(release).await.unwrap();
            }
            // Rejection may close the peer before any remaining bytes are written.
            let _ = bounded(socket.write_all(suffix.as_bytes())).await;
        });
        (endpoint, task)
    }

    async fn discovery(service: &Service, fixture: &Fixture) -> Value {
        let adapter = service.client().restricted(Grants {
            run: true,
            private_details: true,
            ..Default::default()
        });
        let host = start(Server::from_adapter(adapter), &fixture.endpoint()).await;
        let discovery = info(&fixture.endpoint()).await;
        bounded(host.shutdown()).await.unwrap();
        discovery
    }

    #[tokio::test]
    async fn malformed_foreground_acceptance_and_terminal_never_establish_success() {
        let service = Service::embedded().await.unwrap();
        let discovery_fixture = Fixture::new();
        let discovery = discovery(&service, &discovery_fixture).await;
        let service_id = discovery["service_id"].as_str().unwrap().parse().unwrap();
        let accepted = acceptance(service_id);
        let mut wrong_service = accepted.clone();
        wrong_service["service_id"] = json!(service_id.wrapping_add(1).to_string());
        let mut numeric = accepted.clone();
        numeric["request_id"] = json!(u64::MAX);
        let mut wrong_model = accepted.clone();
        wrong_model["model"]["registration_id"] = json!("7");
        let mut wrong_done = output(&accepted, "");
        wrong_done["request_id"] = json!("7");
        let mut wrong_done_model = output(&accepted, "");
        wrong_done_model["model"]["registration_id"] = json!("7");
        let valid_acceptance = event("accepted", &accepted);
        for (name, body, opens) in [
            ("EOF before acceptance", String::new(), false),
            (
                "text before acceptance",
                event("text", &json!("lost")),
                false,
            ),
            (
                "foreign acceptance",
                event("accepted", &wrong_service),
                false,
            ),
            (
                "retargeted acceptance",
                event("accepted", &wrong_model),
                false,
            ),
            ("numeric acceptance ID", event("accepted", &numeric), false),
            ("EOF before terminal", valid_acceptance.clone(), true),
            (
                "repeated acceptance",
                format!("{valid_acceptance}{valid_acceptance}"),
                true,
            ),
            (
                "wrong terminal request",
                format!("{valid_acceptance}{}", event("done", &wrong_done)),
                true,
            ),
            (
                "wrong terminal model",
                format!("{valid_acceptance}{}", event("done", &wrong_done_model)),
                true,
            ),
            (
                "malformed output",
                format!("{valid_acceptance}event: text\ndata: {{\n\n"),
                true,
            ),
            (
                "unfinished terminal",
                format!("{valid_acceptance}event: done\ndata: {{"),
                true,
            ),
        ] {
            let fixture = Fixture::new();
            let (endpoint, peer) =
                peer(&fixture, discovery.clone(), body, String::new(), None).await;
            let attached = bounded(ControlClient::connect(&endpoint)).await.unwrap();
            match bounded(attached.run(request(missing(service_id)))).await {
                Ok(mut stream) if opens => {
                    assert!(
                        matches!(
                            bounded(stream.next()).await,
                            Err(ControlError::Transport(_))
                        ),
                        "{name}"
                    );
                    assert!(stream.next().await.unwrap().is_none(), "{name}");
                    assert!(
                        stream.result().await.is_err(),
                        "EOF cannot cache success: {name}"
                    );
                }
                Err(ControlError::Transport(_)) if !opens => {}
                _ => panic!("invalid foreground frame was accepted: {name}"),
            }
            bounded(peer).await.unwrap();
        }
        bounded(service.shutdown()).await.unwrap();
    }

    #[tokio::test]
    async fn cancelled_partial_read_resumes_utf8_and_output_above_control_frame_limit() {
        let service = Service::embedded().await.unwrap();
        let discovery_fixture = Fixture::new();
        let discovery = discovery(&service, &discovery_fixture).await;
        let service_id = discovery["service_id"].as_str().unwrap().parse().unwrap();
        let accepted = acceptance(service_id);
        let text = "λ🦀".repeat(16 * 1024);
        assert!(text.len() > 64 * 1024);
        let encoded_text = event("text", &json!(text));
        let split = encoded_text.find("λ").unwrap();
        let (release, wait) = tokio::sync::oneshot::channel();
        let fixture = Fixture::new();
        // A cancelled read must retain the unfinished text frame.
        let prefix = format!("{}{}", event("accepted", &accepted), &encoded_text[..split]);
        let suffix = format!(
            "{}{}",
            &encoded_text[split..],
            event("done", &output(&accepted, &text))
        );
        let (endpoint, peer) = peer(&fixture, discovery, prefix, suffix, Some(wait)).await;
        let attached = bounded(ControlClient::connect(&endpoint)).await.unwrap();
        let mut stream = bounded(attached.run(RunRequest {
            max_result_bytes: MAX_RUN_RESULT_BYTES,
            ..request(missing(service_id))
        }))
        .await
        .unwrap();
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(20), stream.next())
                .await
                .is_err()
        );
        release.send(()).unwrap();
        assert!(
            matches!(bounded(stream.next()).await.unwrap(), Some(ControlRunEvent::Text(delivered)) if delivered == text)
        );
        let result = bounded(stream.result()).await.unwrap();
        assert_eq!(result.text, text);
        assert_eq!(result.request_id, Some(u64::MAX));
        assert_eq!(result.usage.completion_tokens, 2);
        assert!(stream.next().await.unwrap().is_none());
        bounded(peer).await.unwrap();
        bounded(service.shutdown()).await.unwrap();
    }
}
