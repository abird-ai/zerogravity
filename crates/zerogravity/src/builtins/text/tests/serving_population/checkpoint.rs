//! One original tiny GGUF/Qwen CPU path, not trained-checkpoint qualification.
//! All successful text comes from the real fixture and approved tokenizer.
use super::{HOST_MIB, MAX_CONTEXT, MAX_OUTPUT, fixture, reexec, request};
use crate::{
    Runtime,
    run::{OutputStream, TaskInput, TaskRequest},
    runtime::{
        TextConfig,
        text::{RequestEvents, ResponseEvent, event_channel::mpsc},
    },
};
use std::{sync::Arc, time::Duration};

const WAIT: Duration = Duration::from_secs(30);
type Outcome = (String, usize, usize, &'static str);

fn terminal(event: ResponseEvent) -> Outcome {
    match event {
        ResponseEvent::Done {
            output,
            prompt_tokens,
            completion_tokens,
            finish_reason,
            ..
        } => (output, prompt_tokens, completion_tokens, finish_reason),
        ResponseEvent::Error(error) => panic!("real fixture failed: {error}"),
        _ => panic!("expected one terminal event"),
    }
}

fn direct(runtime: &Runtime, alias: &str) -> Outcome {
    let mut request = request();
    request.model = alias.into();
    let receipt: RequestEvents = runtime.request_text(request).expect("SDK request_text");
    assert!(receipt.id > 0);
    assert_eq!(receipt.model, alias);
    let outcome = terminal(
        receipt
            .events
            .recv_timeout(WAIT)
            .expect("direct completion"),
    );
    assert!(
        matches!(
            receipt.events.recv_timeout(WAIT),
            Err(mpsc::RecvTimeoutError::Disconnected)
        ),
        "non-streaming receipt has exactly one terminal and no deltas"
    );
    outcome
}

fn streamed(mut stream: Box<dyn OutputStream>) -> Outcome {
    let mut deltas = String::new();
    let mut done = None;
    while let Some(event) = stream.next().expect("SDK stream event") {
        assert!(done.is_none(), "event after terminal");
        match event {
            ResponseEvent::Text(text) => deltas.push_str(&text),
            event => done = Some(terminal(event)),
        }
    }
    let outcome = done.expect("stream terminal");
    assert_eq!(
        deltas, outcome.0,
        "actual decoded deltas match terminal output"
    );
    outcome
}

#[test]
#[ignore = "requires ZG_APPROVED_TOKENIZER; serve additionally requires private loopback"]
fn source_bound_sdk_http_lifecycle() {
    const TEST: &str =
        "builtins::text::tests::serving_population::checkpoint::source_bound_sdk_http_lifecycle";
    const DONE: &str = "SDK_CHECKPOINT_CHILD_OK";
    if reexec("ZG_SDK_CHECKPOINT_CHILD", TEST, DONE) {
        return;
    }
    // OutputStream::next and lifecycle joins have no caller deadline. Bound
    // the entire isolated child (including teardown) without installing signals.
    let (finished, deadline) = std::sync::mpsc::channel::<()>();
    let watchdog = std::thread::spawn(move || {
        if matches!(
            deadline.recv_timeout(Duration::from_secs(180)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ) {
            eprintln!("SDK checkpoint child exceeded 180 seconds");
            std::process::exit(124);
        }
    });
    let root = fixture("sdk-checkpoint");
    let runtime = Runtime::builder().build().unwrap();
    let clone = runtime.clone();
    let model = root.join("model.gguf");
    let declared = vec![("tiny".into(), model.clone()), ("alias".into(), model)];
    #[cfg(not(feature = "serve"))]
    let load = |declared| crate::models::ModelLoadRequest::CpuText {
        declared,
        config: TextConfig {
            workers: 1,
            active_per_worker: 1,
            max_context: MAX_CONTEXT,
            max_output: MAX_OUTPUT,
            host_mib: 2 * HOST_MIB,
            max_pending: Some(4),
        },
    };
    #[cfg(feature = "serve")]
    let load = |declared| crate::models::ModelLoadRequest::ServingText {
        declared,
        profile: crate::serving::TextProfile {
            workers: 1,
            active_per_worker: 1,
            max_context: MAX_CONTEXT,
            max_output: MAX_OUTPUT,
            host_mib: 2 * HOST_MIB,
            max_pending_requests: Some(4),
            backend: "cpu".into(),
            source_profile: "gguf".into(),
            native_artifacts: None,
            provider_mib: 2048,
            device_mib: 4096,
            batch_mode: "interleaved".into(),
            batch_rows: 2,
            native_batch_rows: 0,
        },
    };
    runtime
        .models()
        .load(load(declared.clone()))
        .expect("public source-bound CPU load");
    #[cfg(feature = "serve")]
    {
        use crate::serving::TextService;
        let signal = runtime.charge_ingress("caller-signal", 64).unwrap();
        assert_eq!(runtime.model_ids().unwrap(), vec!["alias", "tiny"]);
        assert_eq!(runtime.max_output().unwrap(), MAX_OUTPUT);
        runtime.require_open().unwrap();
        drop(signal);
    }
    assert_eq!(clone.status().loaded_models, 2);
    assert_eq!(clone.status().execution_adapters, 1);
    use crate::{
        diagnostics::RuntimePhase,
        models::{ModelLifecycle, ModelMemory},
        provider::ProviderKind,
    };
    let description = clone.snapshot().unwrap();
    assert_eq!(description.status.phase, RuntimePhase::Ready);
    assert_eq!(description.status.loaded_owners, 1);
    assert_eq!(description.catalog.len(), 1);
    let model_description = &description.catalog[0];
    assert_eq!(model_description.aliases, ["alias", "tiny"]);
    assert_eq!(model_description.lifecycle, ModelLifecycle::Ready);
    assert!(model_description.independent_retirement);
    let capabilities = model_description.capabilities.as_ref().unwrap();
    assert_eq!(capabilities.max_context, MAX_CONTEXT);
    assert_eq!(
        capabilities.details.artifact.as_ref().unwrap().format,
        zerogravity_artifacts::artifact::ArtifactFormat::Gguf
    );
    let execution = capabilities.details.execution.as_ref().unwrap();
    assert_eq!(execution.selected.provider, ProviderKind::Cpu);
    assert!(execution.text_calls.is_none());
    assert!(capabilities.details.source_host_reserved_bytes.unwrap() > 0);
    assert!(
        matches!(capabilities.details.memory, Some(ModelMemory::Host { session_state_bytes, session_scratch_bytes }) if session_state_bytes > 0 && session_scratch_bytes > 0)
    );
    let scheduler = description.scheduler.as_ref().unwrap();
    assert_eq!(scheduler.config.context, MAX_CONTEXT);
    assert_eq!(scheduler.config.output, MAX_OUTPUT);
    let host = scheduler.host.as_ref().unwrap();
    assert_eq!(host.limit_bytes, 2 * HOST_MIB as u64 * 1024 * 1024);
    assert!(
        description
            .resources
            .iter()
            .any(|resource| resource.key == host.key && resource.budget.limit == host.limit_bytes)
    );
    // A metadata snapshot does not retain the original source past unload.

    let models = clone.models().list().unwrap();
    assert_eq!(models.len(), 2);
    assert!(models[0].shares_source(&models[1]));
    {
        let named = clone.models().resolve("tiny").unwrap();
        let alias = clone.models().resolve("alias").unwrap();
        assert!(named.shares_source(&alias));
        assert!(named.shares_source(&models[0]));
        assert!(clone.models().resolve("absent").is_err());
        let error = clone
            .models()
            .load(crate::models::ModelLoadRequest::CpuText {
                declared: vec![(
                    "never-opened".into(),
                    "/source-must-not-open-on-reload".into(),
                )],
                config: TextConfig::default(),
            })
            .unwrap_err();
        // Live additions must preserve this scheduler's limits before opening a path.
        assert_eq!((error.status, error.code), (409, "live_config_conflict"));
    }
    let source = Arc::downgrade(models[0].prepared());
    let owner = models[0].prepared().tokenizer();
    assert!(Arc::ptr_eq(&owner, &models[1].prepared().tokenizer()));
    let prompt = owner.prompt_tokens("!", false).unwrap();
    assert_eq!(prompt, vec![0], "approved tokenizer's actual fixture input");
    assert_eq!(owner.decode(&[0], true).unwrap(), "!");
    let tokenizer = Arc::downgrade(&owner);
    drop((owner, models));
    // Keep only weak observations: test-held source/tokenizer owners must not
    // mask a runtime lifetime bug during cancellation, server stop or shutdown.
    let check_source = || {
        let models = clone.models().list().unwrap();
        assert_eq!(models.len(), 2);
        assert!(models[0].shares_source(&models[1]));
        assert!(Arc::ptr_eq(
            models[0].prepared(),
            &source.upgrade().expect("live source")
        ));
        let owner = tokenizer.upgrade().expect("live admitted tokenizer");
        assert!(Arc::ptr_eq(&owner, &models[0].prepared().tokenizer()));
        assert_eq!(owner.prompt_tokens("!", false).unwrap(), prompt);
    };
    let expected = ("!".to_owned(), prompt.len(), 1, "length");
    assert_eq!(direct(&runtime, "tiny"), expected);
    let task = TaskRequest {
        model: "alias".into(),
        input: TaskInput::Text("!".into()),
        max_output: MAX_OUTPUT.try_into().unwrap(),
    };
    assert_eq!(streamed(clone.run(&task).unwrap()), expected);

    let graph = crate::pipelines::parse_document(
        br#"
schema: zerogravity.pipeline.v1
model:
  - id: first
    target: qwen3.5-0.8b
  - id: second
    target: qwen3.5-0.8b
pipeline:
  - name: chain
    input: text
    output: text
    step:
      - id: finish
        kind: llm
        model: second
      - id: start
        kind: llm
        model: first
    link:
      - from: start.text
        to: finish.text
      - from: finish.text
        to: output.value
      - from: input.value
        to: start.text
"#,
    )
    .unwrap()
    .check()
    .unwrap()
    .config;
    let prepare = |first: &str, second: &str| {
        let a = clone.models().resolve(first).unwrap();
        let b = clone.models().resolve(second).unwrap();
        clone
            .prepare_pipeline(
                &graph,
                "chain",
                &[
                    crate::pipelines::LanguageBinding {
                        model: "first",
                        alias: first,
                        owner: &a,
                    },
                    crate::pipelines::LanguageBinding {
                        model: "second",
                        alias: second,
                        owner: &b,
                    },
                ],
            )
            .unwrap()
    };
    let plan = prepare("tiny", "alias");
    assert_eq!(plan.stages()[0].source(), plan.stages()[1].source());
    assert_eq!(
        streamed(
            clone
                .run_pipeline(&plan, "!", MAX_OUTPUT.try_into().unwrap())
                .unwrap()
        ),
        expected
    );

    // Phase timing is deliberately not claimed: these may be queued, active
    // or already finished. One active slot makes later completion meaningful.
    drop(runtime.request_text(request()).unwrap());
    let mut cancelled = clone.run(&task).unwrap();
    cancelled.cancel().unwrap();
    // Cancellation requests retirement; it does not discard the original terminal.
    loop {
        match cancelled.next().unwrap() {
            Some(ResponseEvent::Text(_)) => continue,
            Some(ResponseEvent::Error(e)) => assert_eq!((e.status, e.code), (499, "cancelled")),
            Some(done @ ResponseEvent::Done { .. }) => assert_eq!(terminal(done), expected),
            _ => panic!("missing cancellation or already completed result"),
        }
        break;
    }
    assert!(cancelled.next().unwrap().is_none());
    drop(cancelled);
    drop(clone.run(&task).unwrap());
    check_source();
    assert_eq!(direct(&clone, "alias"), expected);

    #[cfg(feature = "serve")]
    http_checkpoint(&runtime, &task, &expected);
    check_source();
    assert!(!clone.status().closed);
    assert_eq!(
        direct(&clone, "tiny"),
        expected,
        "later SDK request (after server stop when serve is enabled)"
    );

    let instance = runtime.models().resolve("alias").unwrap();
    let final_reader = instance.prepared().tokenizer();
    assert_eq!(
        runtime.models().aliases(&instance).unwrap(),
        ["alias", "tiny"]
    );
    runtime.models().unload(&instance).unwrap();
    assert!(!runtime.status().closed);
    assert!(clone.models().list().unwrap().is_empty());
    assert_eq!(runtime.status().execution_adapters, 0);
    assert_eq!(
        runtime.request_text(request()).err().unwrap().code,
        "runtime_unconfigured"
    );
    assert_eq!(final_reader.prompt_tokens("!", false).unwrap(), prompt);
    drop(instance);
    assert!(source.upgrade().is_none());
    drop(final_reader);
    assert!(tokenizer.upgrade().is_none());

    // Same immutable GGUF bytes at a distinct canonical path mean two actual
    // source allocations, not aliases. Hard-link avoids a second disk copy.
    let other_path = root.join("other.gguf");
    std::fs::hard_link(root.join("model.gguf"), &other_path).unwrap();
    let mut declared = declared;
    declared.push(("other".into(), other_path));
    runtime.models().load(load(declared)).unwrap();
    assert!(matches!(
        clone.run_pipeline(&plan, "!", MAX_OUTPUT.try_into().unwrap()),
        Err(crate::Error::State(_))
    ));
    drop(plan);
    let mixed = prepare("tiny", "other");
    assert_ne!(mixed.stages()[0].source(), mixed.stages()[1].source());
    assert_eq!(
        streamed(
            clone
                .run_pipeline(&mixed, "!", MAX_OUTPUT.try_into().unwrap())
                .unwrap()
        ),
        expected
    );
    assert_eq!(direct(&clone, "tiny"), expected);
    let target = runtime.models().resolve("tiny").unwrap();
    let other = runtime.models().resolve("other").unwrap();
    assert!(!target.shares_source(&other));
    assert_eq!(
        runtime.models().aliases(&target).unwrap(),
        ["alias", "tiny"]
    );
    let target_weak = Arc::downgrade(target.prepared());
    let source = Arc::downgrade(other.prepared());
    let tokenizer = Arc::downgrade(&other.prepared().tokenizer());
    let first = runtime.request_text(request()).unwrap();
    let mut survivor_request = request();
    survivor_request.model = "other".into();
    let survivor = runtime.request_text(survivor_request).unwrap();
    runtime.models().unload(&target).unwrap();
    assert_eq!(terminal(first.events.recv_timeout(WAIT).unwrap()), expected);
    assert_eq!(
        terminal(survivor.events.recv_timeout(WAIT).unwrap()),
        expected
    );
    drop((first, survivor, target));
    assert!(target_weak.upgrade().is_none());
    assert!(
        clone
            .run_pipeline(&mixed, "!", MAX_OUTPUT.try_into().unwrap())
            .is_err()
    );
    drop(mixed);

    assert!(runtime.models().resolve("alias").is_err());
    assert!(runtime.models().resolve("tiny").is_err());
    assert_eq!(runtime.status().loaded_models, 1);
    assert_eq!(runtime.status().execution_adapters, 1);
    let catalog = runtime.models().snapshot().unwrap();
    assert_eq!(catalog.len(), 2);
    assert_eq!(catalog[0].lifecycle, ModelLifecycle::Retired);
    assert!(catalog[0].capabilities.is_none());
    assert_eq!(catalog[1].lifecycle, ModelLifecycle::Ready);
    assert_eq!(catalog[1].source, other.source());
    assert_eq!(runtime.status().loaded_owners, 1);

    assert!(
        runtime
            .models()
            .resolve("other")
            .unwrap()
            .shares_source(&other)
    );
    assert_eq!(direct(&clone, "other"), expected);
    drop(other);
    runtime.shutdown().unwrap();
    for handle in [&runtime, &clone] {
        assert!(handle.status().closed);
        assert_eq!(handle.status().loaded_models, 0);
        assert_eq!(handle.status().execution_adapters, 0);
        let error = handle
            .request_text(request())
            .err()
            .expect("closed admission");
        assert_eq!((error.status, error.code), (503, "runtime_closed"));
        assert!(matches!(handle.run(&task), Err(crate::Error::State(_))));
        assert!(handle.models().list().is_err());
        #[cfg(feature = "serve")]
        assert!(handle.server().build().is_err());
        handle.shutdown().unwrap();
    }
    assert!(
        source.upgrade().is_none(),
        "runtime retired the shared source"
    );
    assert!(
        tokenizer.upgrade().is_none(),
        "original tokenizer owner retired"
    );
    drop((runtime, clone));
    std::fs::remove_dir_all(root).unwrap();
    finished.send(()).unwrap();
    watchdog.join().unwrap();
    println!("{DONE}");
}

#[cfg(feature = "serve")]
fn http_checkpoint(runtime: &Runtime, task: &TaskRequest, expected: &Outcome) {
    use crate::serving::{ServerBuilder, ingress::IngressLimits};
    use std::{
        io::{Read, Write},
        net::{SocketAddr, TcpStream},
    };

    const WIRE_LIMIT: usize = 16 * 1024;
    fn exchange(address: SocketAddr, alias: &str, streaming: bool) -> String {
        let mut body = serde_json::json!({
            "model": alias, "prompt": "!", "max_tokens": MAX_OUTPUT, "stream": streaming,
        });
        if streaming {
            body["stream_options"] = serde_json::json!({"include_usage": true});
        }
        let body = body.to_string();
        let mut socket = TcpStream::connect_timeout(&address, WAIT).unwrap();
        socket.set_read_timeout(Some(WAIT)).unwrap();
        socket.set_write_timeout(Some(WAIT)).unwrap();
        write!(
            socket,
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len(),
        )
        .unwrap();
        let mut raw = String::new();
        socket
            .take((WIRE_LIMIT + 1) as u64)
            .read_to_string(&mut raw)
            .unwrap();
        assert!(raw.len() <= WIRE_LIMIT);
        assert!(raw.starts_with("HTTP/1.1 200 OK\r\n"), "{raw}");
        raw
    }

    let builder: ServerBuilder = runtime.server();
    let server = builder
        .bind("127.0.0.1:0".parse().unwrap())
        .limits(IngressLimits {
            connections: 4,
            body_bytes: 1024,
            output_bytes: WIRE_LIMIT,
        })
        .build()
        .unwrap()
        .start()
        .unwrap();
    let address = server.local_addr();
    assert!(address.ip().is_loopback());
    assert_ne!(address.port(), 0);
    let mut health = TcpStream::connect_timeout(&address, WAIT).unwrap();
    health.set_read_timeout(Some(WAIT)).unwrap();
    health
        .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut raw = String::new();
    health
        .take((WIRE_LIMIT + 1) as u64)
        .read_to_string(&mut raw)
        .unwrap();
    assert!(raw.starts_with("HTTP/1.1 200 OK\r\n"), "{raw}");
    let health: serde_json::Value =
        serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap();
    let catalog = runtime.models().snapshot().unwrap();
    let expected_catalog = serde_json::to_value(catalog).unwrap();
    assert_eq!(
        health["admission"]["catalog"][0]["aliases"],
        expected_catalog[0]["aliases"]
    );
    assert_eq!(
        health["admission"]["catalog"][0]["capabilities"],
        expected_catalog[0]["capabilities"]
    );
    assert_eq!(
        health["admission"]["scheduler"]["config"]["context"],
        MAX_CONTEXT
    );
    assert!(
        health["admission"].get("resources").is_none(),
        "process-wide owner names stay local to the SDK"
    );
    let usage = super::super::uncached_usage(expected.1, expected.2);
    let raw = exchange(address, "tiny", false);
    let (headers, body) = raw.split_once("\r\n\r\n").unwrap();
    assert!(headers.contains("Content-Type: application/json"));
    let json: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(json["model"], "tiny");
    assert_eq!(json["choices"].as_array().unwrap().len(), 1);
    assert_eq!(json["choices"][0]["text"], expected.0);
    assert_eq!(json["choices"][0]["finish_reason"], expected.3);
    assert_eq!(json["usage"], usage);

    let raw = exchange(address, "alias", true);
    let (headers, mut chunks) = raw.split_once("\r\n\r\n").unwrap();
    assert!(headers.contains("Content-Type: text/event-stream"));
    assert!(headers.contains("Transfer-Encoding: chunked"));
    let mut payload = String::new();
    while chunks != "0\r\n\r\n" {
        let (size, rest) = chunks.split_once("\r\n").unwrap();
        let size = usize::from_str_radix(size, 16).unwrap();
        assert!(size > 0, "exactly one final HTTP chunk, no trailers");
        let (data, rest) = rest.split_at(size);
        payload.push_str(data);
        chunks = rest.strip_prefix("\r\n").expect("chunk boundary");
    }
    let frames: Vec<_> = payload
        .split_terminator("\n\n")
        // Keep-alive comments depend on CPU scheduling, not model output.
        .filter(|frame| !frame.starts_with(':'))
        .map(|frame| frame.strip_prefix("data: ").expect("SSE data frame"))
        .collect();
    assert_eq!(frames.len(), 4, "one delta, terminal, usage, and DONE");
    assert_eq!(frames[3], "[DONE]");
    let events: Vec<serde_json::Value> = frames[..3]
        .iter()
        .map(|frame| serde_json::from_str(frame).unwrap())
        .collect();
    assert!(events.iter().all(|event| event["model"] == "alias"));
    assert_eq!(events[0]["choices"][0]["text"], expected.0);
    assert!(events[0]["choices"][0]["finish_reason"].is_null());
    assert_eq!(events[1]["choices"][0]["text"], "");
    assert_eq!(events[1]["choices"][0]["finish_reason"], expected.3);
    assert_eq!(events[2]["choices"], serde_json::json!([]));
    assert_eq!(events[2]["usage"], usage);

    // A caller-owned SDK stream survives stopping/joining only HTTP ingress.
    // It may already have completed; no race-dependent active-phase assertion.
    let held = runtime.run(task).unwrap();
    server.stop();
    server.join().unwrap();
    assert!(!runtime.status().closed);
    assert_eq!(&streamed(held), expected);
}
