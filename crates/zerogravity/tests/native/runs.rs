//! Streamed and collected foreground runs retain their original receipt and identity.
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
        assert_eq!(
            native_refusal(bounded(direct.start_run(request(missing(direct.service_id())))).await),
            original
        );
        assert_eq!(
            native_refusal(
                bounded(attached.start_run(request(missing(direct.service_id())))).await
            ),
            original
        );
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
                assert_eq!(refusal(&attached, request.clone()).await, original);
                assert_eq!(
                    native_refusal(bounded(direct.start_run(request.clone())).await),
                    original
                );
                assert_eq!(
                    native_refusal(bounded(attached.start_run(request)).await),
                    original
                );
            }
            let foreign = request(missing(direct.service_id().wrapping_add(1)));
            let foreign_original = refusal(&direct, foreign.clone()).await;
            assert_eq!(foreign_original.code.as_ref(), "wrong_service");
            assert_eq!(refusal(&attached, foreign.clone()).await, foreign_original);
            assert_eq!(
                native_refusal(bounded(direct.start_run(foreign.clone())).await),
                foreign_original
            );
            assert_eq!(
                native_refusal(bounded(attached.start_run(foreign)).await),
                foreign_original
            );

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
            ControlModelHandle, ControlRunBuilder, ControlRunEvent, ControlRunHandle,
            ControlRunStream, RunRef, RunResult,
            adapter::{Command, CommandResult, ModelView, RunOutput, TaskOperationState},
        },
        models::ModelLoadRequest,
        pipelines::ModelInstance,
        runtime::{TextConfig, text::worker::SchedulerSnapshot},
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
    async fn start_idle(
        client: &ControlClient,
        request: RunRequest,
    ) -> Result<ControlRunHandle, ControlError> {
        inference(async {
            loop {
                match client.start_run(request.clone()).await {
                    Err(ControlError::Native(error)) if error.code.as_ref() == "collector_full" => {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    result => break result, // never retry an uncertain acceptance
                }
            }
        })
        .await
    }
    async fn complete(
        mut stream: ControlRunStream,
    ) -> Result<(RunRef, String, RunOutput), ControlError> {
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
    fn same_ref(run: &RunRef, model: &ModelReference) {
        assert_eq!(run.service_id, model.service_id());
        assert_eq!(&run.model, model);
        assert!(run.task.is_none());
    }
    fn same_output(output: &RunOutput, original: &RunResult) {
        assert_eq!(output.text, original.text());
        assert_eq!(output.usage, *original.usage());
        assert_eq!(output.finish_reason, original.finish_reason);
        assert_eq!(output.model, original.model);
        assert_eq!(output.task, original.task);
    }
    async fn collected(
        service: &Service,
        mut handle: ControlRunHandle,
    ) -> Result<(RunRef, RunOutput), ControlError> {
        let reference = handle.reference().clone();
        // Scheduler inactivity is not a terminal outcome: admission can still
        // be handing work to the worker. Wait on the original inference receipt.
        let output = inference(handle.result()).await?;
        retired(service).await;
        let idle = scheduler(service);
        assert_eq!(output.request_id, Some(reference.request_id));
        assert_eq!(output.model, reference.model);
        assert_eq!(output.task, reference.task);
        assert_eq!(
            serde_json::to_value(bounded(handle.result()).await?).unwrap(),
            serde_json::to_value(&output).unwrap(),
            "collected terminal is cached without resubmission",
        );
        assert!(
            !bounded(handle.cancel()).await?,
            "completed is no longer live"
        );
        assert_eq!(handle.reference(), &reference);
        let cached = scheduler(service);
        assert_eq!(cached.counters, idle.counters);
        assert_eq!(cached.queue, idle.queue);
        Ok((reference, output))
    }
    fn scheduler(service: &Service) -> SchedulerSnapshot {
        service.runtime().scheduler_snapshot().unwrap().unwrap()
    }
    async fn active(service: &Service) {
        inference(async {
            loop {
                if scheduler(service).counters.active > 0 {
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
                let snapshot = scheduler(service);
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
    let service = Service::builder()
        .max_collected_runs(1)
        .build()
        .await
        .unwrap();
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
        drop(owned_run(&bound).start());
        drop(attached.start_run(request(reference.clone())));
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
            same_ref(run, &reference);
            assert_eq!(*delivered, expected.text());
            same_output(output, &expected);
        }
        let attached: ControlClient = bounded(Client::connect(&endpoint)).await?;
        let bound: ControlModelHandle = bounded(attached.model(reference.clone())).await?;
        let attached_idle = inference(owned_run(&bound).start()).await?;
        retired(&service).await;
        // Reuse the single collector slot before polling/dropping the idle
        // attached handle: collection progresses independently of its owner.
        let direct_idle = start_idle(&direct, request(reference.clone())).await?;
        let direct_collected = collected(&service, direct_idle).await?;
        let attached_collected = collected(&service, attached_idle).await?;
        for (run, output) in [&direct_collected, &attached_collected] {
            same_ref(run, &reference);
            same_output(output, &expected);
        }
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
            let denied = native_refusal(bounded(owned_run(&observed).stream()).await);
            assert_eq!(
                native_refusal(bounded(owned_run(&observed).start()).await),
                denied
            );
            Ok::<_, ControlError>(denied)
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
        same_output(&task_run.2, &task_expected);
        client.forget_task(task.reference())?;
        drop(task);

        let mut request_ids = vec![
            expected.request_id.expect("original borrowed request ID"),
            first.0.request_id,
            second.0.request_id,
            direct_collected.0.request_id,
            attached_collected.0.request_id,
        ];
        // Command::Run remains the explicit background opt-in: dropping its
        // submitting control view does not cancel the retained original result.
        let background = bounded(Client::connect(&endpoint)).await?;
        let CommandResult::Accepted(background_id) = bounded(background.command(Command::Run {
            request: request(reference.clone()),
        }))
        .await?
        else {
            panic!("background operation receipt");
        };
        drop(background);
        let background_output = inference(async {
            loop {
                match bounded(direct.operation(background_id)).await?.state {
                    TaskOperationState::Queued | TaskOperationState::Running => {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    TaskOperationState::RunSucceeded(output) => {
                        break Ok::<_, ControlError>(output);
                    }
                    state => panic!("expected original background result, got {state:?}"),
                }
            }
        })
        .await?;
        same_output(&background_output, &expected);
        retired(&service).await;

        // Qualify cancellation by observing a live original receipt, not by
        // running a separate long baseline or trusting a cancellation ack.
        let longer = RunRequest {
            max_tokens: 32,
            ..request(reference.clone())
        };
        let mut saw_cancelled = false;
        for (owner, other) in [(&direct, &attached), (&attached, &direct)] {
            let mut handle = start_idle(owner, longer.clone()).await?;
            let run = handle.reference().clone();
            same_ref(&run, &reference);
            request_ids.push(run.request_id);
            active(&service).await;
            let occupied = scheduler(&service);
            assert_eq!(bounded(bound.inspect()).await?.admitted_requests, 1);
            let full = native_refusal(bounded(other.start_run(request(reference.clone()))).await);
            assert_eq!(full.code.as_ref(), "collector_full");
            assert_eq!(full.status, 429);
            assert!(full.operation.is_none());
            let refused = scheduler(&service);
            assert_eq!(
                refused.queue, occupied.queue,
                "refused before scheduler admission"
            );
            assert_eq!(refused.counters.active, 1);
            assert_eq!(bounded(bound.inspect()).await?.admitted_requests, 1);
            assert!(
                bounded(handle.cancel()).await?,
                "cancel the live original receipt"
            );
            match inference(handle.result()).await {
                Err(ControlError::Native(error)) => {
                    assert_eq!(error.code.as_ref(), "cancelled");
                    assert_eq!(error.status, 499);
                    assert!(error.operation.is_none());
                    assert_eq!(native_refusal(bounded(handle.result()).await), error);
                    saw_cancelled = true;
                }
                Ok(output) => {
                    // A genuine worker finish may race cancellation; it still
                    // belongs to this receipt and obeys its original bounds.
                    assert_eq!(output.request_id, Some(run.request_id));
                    assert_eq!(output.model, run.model);
                    assert_eq!(output.task, run.task);
                    assert!(output.text.len() <= longer.max_result_bytes);
                    assert_eq!(output.usage.prompt_tokens, expected.usage().prompt_tokens);
                    assert!(output.usage.cached_prompt_tokens <= output.usage.prompt_tokens);
                    assert!(output.usage.completion_tokens <= longer.max_tokens);
                    assert_eq!(output.usage.scope, expected.usage().scope);
                    match output.finish_reason.as_str() {
                        "length" => assert_eq!(output.usage.completion_tokens, longer.max_tokens),
                        "stop" => {}
                        finish => panic!("not an original native finish: {finish}"),
                    }
                    assert_eq!(
                        serde_json::to_value(bounded(handle.result()).await?)?,
                        serde_json::to_value(output)?,
                    );
                }
                Err(error) => return Err(error.into()),
            }
            assert_eq!(handle.reference(), &run);
            assert!(!bounded(handle.cancel()).await?);
            retired(&service).await;

            let before = scheduler(&service).counters.cancelled;
            let abandoned = inference(owner.start_run(longer.clone())).await?;
            same_ref(abandoned.reference(), &reference);
            request_ids.push(abandoned.reference().request_id);
            active(&service).await;
            // No result/cancel call: dropping the idle owner alone cancels.
            drop(abandoned);
            retired(&service).await;
            let after_drop = scheduler(&service).counters.cancelled;
            assert!(
                after_drop > before,
                "collected owner drop cancels while active"
            );
        }

        assert!(
            saw_cancelled,
            "at least one live run must return its native cancellation"
        );

        let before = scheduler(&service).counters.cancelled;
        let abandoned = inference(direct.run(RunRequest {
            max_tokens: 32,
            ..request(reference.clone())
        }))
        .await?;
        active(&service).await;
        abandoned.close();
        retired(&service).await;
        let after_close = scheduler(&service).counters.cancelled;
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
        let after = scheduler(&service).counters.cancelled;
        assert!(
            after > after_close,
            "owned-builder stream drop reaches original scheduler cancellation"
        );
        let view: ModelView = bounded(bound.inspect()).await?;
        assert!(view.ready);
        assert_eq!(view.references, vec![reference.clone()]);
        assert_eq!(view.admitted_requests, 0);
        assert_eq!(client.inspect()?.runtime.status.loaded_models, 1);

        // Reuse the existing retry for IntoFuture, or exercise minimal-client
        // start/result via connect_local in a process with no config or cache.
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
                    .args([
                        reference_json.as_str(),
                        "Continue: 1, 2, 3,",
                        "2",
                        "--start",
                    ])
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
        request_ids.extend([
            background_output
                .request_id
                .expect("original background request ID"),
            retry.request_id.expect("original awaited request ID"),
        ]);
        request_ids.sort_unstable();
        assert!(request_ids.windows(2).all(|ids| ids[0] != ids[1]));
        same_output(&retry, &expected);
        assert_eq!(
            bounded(attached.capabilities()).await?.service_id,
            direct.service_id()
        );
        assert!(bounded(bound.inspect()).await?.ready);
        assert!(
            !client.inspect()?.runtime.status.closed,
            "child/client exit cannot shut down its host"
        );
        // Host loss ends this response, not the Service. A cached terminal or
        // transport interruption cannot turn into success when the endpoint returns.
        let mut stopped = inference(owned_run(&bound).max_tokens(32).start()).await?;
        active(&service).await;
        bounded(host.take().unwrap().shutdown()).await?;
        let stopped_error = bounded(stopped.result()).await.unwrap_err();
        if let ControlError::Native(ref error) = stopped_error {
            assert!(matches!(error.code.as_ref(), "host_closed" | "cancelled"));
        }
        retired(&service).await;
        host = Some(start(Server::from_adapter(adapter.clone()), &endpoint).await);
        assert_eq!(
            bounded(stopped.result()).await.unwrap_err().to_string(),
            stopped_error.to_string()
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
        assert_eq!(
            native_refusal(bounded(owned_run(&bound).start()).await),
            original
        );
        assert_eq!(
            native_refusal(bounded(direct.start_run(request(reference.clone()))).await),
            original
        );
        drop(bound);
        drop(attached);
        assert!(!client.inspect()?.runtime.status.closed);
        assert_eq!(client.inspect()?.runtime.status.loaded_models, 0);
        assert_eq!(
            client
                .operations()
                .list(None, 64)?
                .entries
                .iter()
                .filter(|operation| matches!(
                    operation.kind,
                    zerogravity::service::OperationKind::Run
                ))
                .map(|operation| operation.id)
                .collect::<Vec<_>>(),
            vec![background_id],
            "only explicit background execution retains a Run operation",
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
    use std::{os::unix::fs::PermissionsExt, time::Duration};
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::{UnixListener, UnixStream},
        task::JoinHandle,
    };
    use zerogravity::{
        client::ControlRunEvent,
        native::{CollectedRun, Connection, Endpoint, Error},
    };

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

    async fn read_request(socket: &mut UnixStream) -> (String, Value) {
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
        let body = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&body).unwrap()
        };
        (head, body)
    }

    fn bind_peer(fixture: &Fixture) -> (Endpoint, UnixListener) {
        let endpoint = Endpoint::new(fixture.root.join("peer.sock")).unwrap();
        let listener = UnixListener::bind(endpoint.path()).unwrap();
        std::fs::set_permissions(endpoint.path(), std::fs::Permissions::from_mode(0o600)).unwrap();
        (endpoint, listener)
    }

    async fn receive(listener: &UnixListener, method: &str, path: &str) -> (UnixStream, Value) {
        let (mut socket, _) = bounded(listener.accept()).await.unwrap();
        let (head, body) = read_request(&mut socket).await;
        assert!(head.starts_with(&format!("{method} {path} HTTP/1.1")));
        (socket, body)
    }

    async fn reply_json(socket: &mut UnixStream, status: u16, value: &Value) {
        let body = value.to_string();
        let head = format!(
            "HTTP/1.1 {status} Reply\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        bounded(socket.write_all(head.as_bytes())).await.unwrap();
        bounded(socket.write_all(body.as_bytes())).await.unwrap();
    }

    async fn serve_discovery(listener: &UnixListener, discovery: &Value) {
        let (mut socket, body) = receive(listener, "GET", "/zg/v1/info").await;
        assert!(body.is_null());
        reply_json(&mut socket, 200, discovery).await;
    }

    async fn open_peer(
        listener: &UnixListener,
        discovery: &Value,
        path: &str,
        prefix: &[u8],
        length: usize,
    ) -> (UnixStream, Value) {
        serve_discovery(listener, discovery).await;
        let (mut socket, body) = receive(listener, "POST", path).await;
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n",
        );
        bounded(socket.write_all(head.as_bytes())).await.unwrap();
        bounded(socket.write_all(prefix)).await.unwrap();
        (socket, body)
    }

    async fn peer(
        fixture: &Fixture,
        discovery: Value,
        prefix: String,
        suffix: String,
        release: Option<tokio::sync::oneshot::Receiver<()>>,
    ) -> (Endpoint, JoinHandle<()>) {
        let (endpoint, listener) = bind_peer(fixture);
        let task = tokio::spawn(async move {
            let (mut socket, _) = open_peer(
                &listener,
                &discovery,
                "/zg/v1/runs",
                prefix.as_bytes(),
                prefix.len() + suffix.len(),
            )
            .await;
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

    include!("runs/protocol_collected.rs");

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
        let mut inconsistent_reasoning = output(&accepted, "");
        inconsistent_reasoning["usage"]["reasoning_tokens"] = json!("3");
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
                "reasoning exceeds completion",
                format!(
                    "{valid_acceptance}{}",
                    event("done", &inconsistent_reasoning)
                ),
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
        assert_eq!(result.usage.reasoning_tokens, 0);
        assert!(stream.next().await.unwrap().is_none());
        bounded(peer).await.unwrap();
        bounded(service.shutdown()).await.unwrap();
    }
}
