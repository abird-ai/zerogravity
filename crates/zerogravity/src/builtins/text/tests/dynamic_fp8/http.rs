//! Private listener on the loaded SDK runtime. No public model or CLI registration.
use super::{
    ALIAS, Control, LENGTH, Observed, STOP, TestResult, bootstrap, check_long_control,
    check_short_control, leave_headroom, load, load_with_context, submit_raw, workload,
};
use crate::{
    Runtime,
    serving::{ServerBuilder, ingress::IngressLimits},
};
use serde_json::{Value, json};
use std::{
    io::{BufReader, Read, Write},
    net::{Shutdown, SocketAddr, TcpStream},
    time::Duration,
};

// Share the source-backed wire client, not its GPU observation assertions.
#[allow(dead_code)]
#[path = "../../../../../tests/support/qwen_source_http.rs"]
mod wire;

const LIMIT: usize = 64 * 1024;
type Reader = BufReader<TcpStream>;

fn document(mut reader: Reader, status: &str) -> Value {
    let head = wire::headers(&mut reader);
    assert!(
        head.starts_with(status) && head.contains("Content-Type: application/json"),
        "{head}"
    );
    let mut raw = Vec::new();
    reader.take(LIMIT as u64 + 1).read_to_end(&mut raw).unwrap();
    assert!(raw.len() <= LIMIT);
    serde_json::from_slice(&raw).unwrap()
}

fn get(address: SocketAddr, path: &str, headers: &str, status: &str) -> Value {
    let timeout = Some(Duration::from_secs(10));
    let mut socket = TcpStream::connect(address).unwrap();
    socket.set_read_timeout(timeout).unwrap();
    socket.set_write_timeout(timeout).unwrap();
    write!(
        socket,
        "GET {path} HTTP/1.1\r\nHost: localhost\r\n{headers}\r\nContent-Length: 0\r\n\r\n"
    )
    .unwrap();
    document(BufReader::new(socket), status)
}

enum Delivery {
    Json,
    Stream,
    TokenStream,
}

fn request(address: SocketAddr, input: &str, max: usize, delivery: Delivery, id: &str) -> Reader {
    let mut body = json!({"model":ALIAS, "prompt":input, "max_tokens":max});
    if !matches!(delivery, Delivery::Json) {
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage":true});
        if matches!(delivery, Delivery::TokenStream) {
            body["return_token_ids"] = json!(true);
        }
    }
    BufReader::new(wire::connect(address, "/v1/completions", &body, id))
}

fn stream(address: SocketAddr, input: &str, max: usize, id: &str) -> Reader {
    opened(request(address, input, max, Delivery::TokenStream, id))
}

fn opened(mut reader: Reader) -> Reader {
    let head = wire::headers(&mut reader);
    assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
    assert!(head.contains("Content-Type: text/event-stream"));
    assert!(head.contains("Transfer-Encoding: chunked"));
    reader
}

fn event(reader: &mut Reader) -> Value {
    let frame = loop {
        let data = wire::chunk(reader).expect("missing SSE frame");
        if !data.starts_with(':') {
            break data;
        }
    };
    let body = frame
        .strip_prefix("data: ")
        .unwrap()
        .strip_suffix("\n\n")
        .unwrap();
    serde_json::from_str(body).unwrap()
}

fn done(reader: &mut Reader) {
    assert_eq!(wire::chunk(reader).as_deref(), Some("data: [DONE]\n\n"));
    assert!(wire::chunk(reader).is_none());
}

fn read_stream(mut reader: Reader, prompt: usize, count: usize, reason: &str) -> Observed {
    let mut trace = Observed::default();
    // Unobserved streams emit only visible text. With observations the
    // hidden delimiter still has its own token frame.
    let mut deltas = 0;
    loop {
        let frame = event(&mut reader);
        assert_eq!(frame["model"], ALIAS, "{frame}");
        assert_eq!(frame["choices"].as_array().unwrap().len(), 1);
        let choice = &frame["choices"][0];
        if !choice["finish_reason"].is_null() {
            assert_eq!(choice, &json!({"index":0,"text":"","finish_reason":reason}));
            break;
        }
        deltas += 1;
        assert!(deltas <= count);
        let delta = choice["text"].as_str().unwrap();
        if let Some(ids) = choice.get("token_ids") {
            let [id] = ids.as_array().unwrap().as_slice() else {
                panic!("expected one token per observation");
            };
            let id = u32::try_from(id.as_u64().unwrap()).unwrap();
            if id == 248046 {
                assert!(delta.is_empty());
            }
            trace.ids.push(id);
        } else {
            assert!(!delta.is_empty());
        }
        trace.text.push_str(delta);
    }
    let totals = event(&mut reader);
    assert_eq!(totals["model"], ALIAS);
    assert_eq!(totals["choices"], json!([]));
    assert_eq!(totals["usage"], super::super::uncached_usage(prompt, count));
    done(&mut reader);
    trace
}

fn check_stream(reader: Reader, control: &Control) {
    let trace = read_stream(reader, control.prompt, control.ids.len(), control.reason);
    assert_eq!(trace.ids, control.ids);
    assert_eq!(trace.text, control.text);
}

fn check_complete(reader: Reader, control: &Control) {
    let complete = document(reader, "HTTP/1.1 200 OK");
    assert_eq!(complete["model"], ALIAS);
    assert_eq!(complete["choices"][0]["text"], control.text);
    assert_eq!(complete["choices"][0]["finish_reason"], control.reason);
    assert_eq!(
        complete["usage"],
        super::super::uncached_usage(control.prompt, control.ids.len())
    );
}

fn listener(runtime: &Runtime) -> ServerBuilder {
    runtime
        .server()
        .bind(([127, 0, 0, 1], 0).into())
        .limits(IngressLimits {
            connections: 4,
            body_bytes: 8192,
            output_bytes: LIMIT,
        })
        .enable_per_request_metrics(true)
}

fn check_discovery(fixture: &super::Fixture, address: SocketAddr) -> TestResult {
    use zerogravity_artifacts::artifact::ArtifactFormat;
    use zerogravity_core::provider::{ExecutionMode, ProviderKind};
    use zerogravity_engine::diagnostics::{LayerDevice, LayerPlacement};

    let snapshot = fixture.runtime.snapshot()?;
    let [model] = snapshot.catalog.as_slice() else {
        panic!("expected one loaded model");
    };
    assert_eq!(model.aliases, [ALIAS]);
    assert_eq!(model.source, fixture.owner.upgrade().unwrap().source());
    let caps = model.capabilities.as_ref().unwrap();
    assert_eq!(caps.max_context, super::CONTEXT);
    assert_eq!(caps.vocabulary_size, 248_320);
    assert!(!caps.chat_allowed && !caps.realtime_text);
    let details = &caps.details;
    let artifact = details.artifact.as_ref().unwrap();
    assert_eq!(artifact.family, "qwen35");
    assert_eq!(artifact.format, ArtifactFormat::Safetensors);
    assert_eq!(artifact.cache_snapshot.as_deref(), Some(super::SNAPSHOT));
    assert!(artifact.revision.is_none());
    let execution = details.execution.as_ref().unwrap();
    assert_eq!(execution.selected.provider, ProviderKind::Cpu);
    assert_eq!(execution.selected.mode, ExecutionMode::Native);
    assert!(execution.numerical_profile.is_none() && execution.program.is_none());
    assert!(execution.text_calls.is_none() && execution.region.is_none());
    assert_eq!(
        details.layer_placement,
        LayerPlacement::single(24, LayerDevice::HostCpu)
    );
    assert_eq!(details.prefix_sharing, Some(false));
    assert!(details.memory.is_none() && details.state_policy.is_none());
    let reserved = details.source_host_reserved_bytes.unwrap();
    assert!(reserved > 0);

    let fetch = |path| get(address, path, "Connection: close", "HTTP/1.1 200 OK");
    let health = fetch("/health");
    assert_eq!(health["status"], "ok");
    let admission = &health["admission"];
    let [reported] = admission["catalog"].as_array().unwrap().as_slice() else {
        panic!("expected one model in health");
    };
    assert_eq!(reported["registration_id"], model.registration_id);
    assert_eq!(reported["source"], json!(model.source));
    assert_eq!(reported["aliases"], json!(model.aliases));
    assert_eq!(reported["lifecycle"], json!(model.lifecycle));
    assert_eq!(reported["capabilities"], json!(caps));
    // The two observations do not share a clock instant.
    assert!(reported["performance"]["loaded_ms"].as_u64().unwrap() >= model.performance.loaded_ms);
    let config = &snapshot.scheduler.unwrap().config;
    assert_eq!((config.context, config.output), (super::CONTEXT, 6));
    assert_eq!(admission["scheduler"]["config"], json!(config));
    let list = fetch("/v1/models");
    let detail = fetch(&format!("/v1/models/{ALIAS}"));
    assert_eq!(list["data"], json!([detail]));
    assert_eq!(detail["id"], ALIAS);
    assert_eq!(detail["context_length"], config.context);
    assert_eq!(detail["max_output_tokens"], config.output);
    assert_eq!(detail["input_modalities"], json!(["text"]));
    assert_eq!(detail["reasoning"], false);
    eprintln!("SDK and HTTP: {reserved} source bytes reserved, {detail}");
    Ok(())
}

fn check_raw_only(address: SocketAddr) {
    let user = json!([{"role":"user","content":"hi"}]);
    for (path, body) in [
        (
            "/v1/chat/completions",
            json!({"model":ALIAS,"messages":user,"max_tokens":3}),
        ),
        (
            "/v1/responses",
            json!({"model":ALIAS,"input":user,"max_output_tokens":3,"store":false}),
        ),
        (
            "/v1/responses/input_tokens",
            json!({"model":ALIAS,"input":user}),
        ),
    ] {
        let socket = wire::connect(address, path, &body, "conversation");
        let refusal = document(BufReader::new(socket), "HTTP/1.1 400");
        assert_eq!(refusal["error"]["code"], "raw_only", "{path}: {refusal}");
    }
    let refusal = get(
        address,
        &format!("/v1/realtime?model={ALIAS}"),
        "Connection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==",
        "HTTP/1.1 404",
    );
    assert_eq!(refusal["error"]["code"], "model_not_found", "{refusal}");
}

#[test]
#[ignore = "managed Surogate FP8 and isolated loopback; run alone in release"]
fn private_fp8_http() -> TestResult {
    let fixture = load(bootstrap(2048)?, 2, 6)?;
    let runtime = &fixture.runtime;
    let counters = || runtime.scheduler_snapshot().unwrap().unwrap().counters;
    let server = listener(runtime).build()?.start()?;
    let address = server.local_addr();
    assert!(address.ip().is_loopback());
    check_discovery(&fixture, address)?;
    check_raw_only(address);
    assert_eq!(counters().attempted, 0);

    for control in [LENGTH, STOP] {
        let before = counters();
        check_complete(
            request(address, control.input, 6, Delivery::Json, "complete"),
            &control,
        );
        check_stream(stream(address, control.input, 6, "stream"), &control);
        let consumed = control.prompt + control.ids.len() - usize::from(control.reason == "length");
        assert_eq!(
            counters().committed_roots - before.committed_roots,
            2 * consumed as u64
        );
        eprintln!(
            "{}: {:?}, {} prompt, {} completion",
            control.reason,
            control.text,
            control.prompt,
            control.ids.len()
        );
    }

    // Read real feedback from the shorter prompt while the peer is still
    // prefilling. Disconnect one client, then stop the listener itself.
    let interrupted = || {
        let mut reader = stream(address, LENGTH.input, 6, "interrupted");
        assert_eq!(
            event(&mut reader)["choices"][0]["token_ids"],
            json!([LENGTH.ids[0]])
        );
        assert_eq!(counters().active, 2);
        reader
    };
    let peer = stream(address, STOP.input, 6, "survivor");
    interrupted().get_ref().shutdown(Shutdown::Both)?;
    check_stream(peer, &STOP);
    assert_eq!(counters().cancelled, 1);

    let held = submit_raw(runtime, STOP.input, 6)?;
    let socket = interrupted();
    server.shutdown()?;
    drop(socket);
    assert!(!runtime.status().closed);
    let output = Observed::default().finish(held, STOP.prompt, STOP.ids.len(), STOP.reason)?;
    assert_eq!(output.ids, STOP.ids);
    assert_eq!(output.text, STOP.text);
    let after = counters();
    assert_eq!((after.cancelled, after.failed), (2, 0));
    eprintln!("Two active pairs, {} cancellations", after.cancelled);
    // A terminal event can precede worker retirement. Join before checking release.
    fixture.close()
}

#[test]
#[ignore = "managed Surogate FP8, ZEROGRAVITY_FP8_WORKLOADS and isolated loopback; run alone in release"]
fn private_fp8_http_longer_prompt() -> TestResult {
    let inputs = workload("1024-128")?;
    let input = inputs["requests"][4]["prompt"]
        .as_str()
        .ok_or("missing prompt")?;
    let fixture = load(bootstrap(2048)?, 1, 12)?;
    let server = listener(&fixture.runtime).build()?.start()?;
    let response = stream(server.local_addr(), input, 12, "longer");
    let trace = read_stream(response, 1005, 12, "length");
    check_long_control(&trace);
    server.shutdown()?;
    let after = fixture.runtime.scheduler_snapshot()?.unwrap().counters;
    assert_eq!((after.model_tokens, after.committed_roots), (1016, 1016));
    assert_eq!((after.failed, after.cancelled), (0, 0));
    eprintln!("HTTP 1005 prompt, 12 completion, 1016 committed: {trace:?}");
    fixture.close()
}

#[test]
#[ignore = "managed Surogate FP8, ZEROGRAVITY_FP8_WORKLOADS and isolated loopback; run alone on four or eight cores in release"]
fn private_fp8_http_pressure() -> TestResult {
    let inputs = workload("128-128")?;
    let input = inputs["requests"][0]["prompt"]
        .as_str()
        .ok_or("missing prompt")?;
    // A valid larger output cap prices more transport storage even though
    // this prompt stops after just three generated tokens.
    const LARGE: usize = 7680;
    let fixture = load_with_context(bootstrap(2048)?, 2, LARGE, 8192)?;
    let runtime = &fixture.runtime;
    let counters = || runtime.scheduler_snapshot().unwrap().unwrap().counters;
    let (report, failures) = std::sync::mpsc::sync_channel(2);
    let server = listener(runtime)
        .observe_errors(move |failure| report.try_send(failure).unwrap())
        .build()?
        .start()?;
    let address = server.local_addr();

    // Leave room for two prefills including HTTP ingress, but not the
    // shorter prompt's first readout alongside the other live root.
    let pressure = leave_headroom(&fixture.host, 70 << 20)?;
    let survivor = stream(address, input, 12, "peer");
    let mut refused = stream(address, STOP.input, 6, "readout");
    let error = event(&mut refused);
    assert_eq!(error["error"]["code"], "resource_exhausted", "{error}");
    assert!(error.get("choices").is_none() && error.get("usage").is_none());
    done(&mut refused);
    drop(refused);

    // The surviving request is still active. This one must be rejected
    // by admission, with an HTTP error rather than a successful stream.
    let large = || request(address, STOP.input, LARGE, Delivery::Stream, "large");
    let refusal = document(large(), "HTTP/1.1 503");
    assert_eq!(refusal["error"]["code"], "host_budget", "{refusal}");
    let live = counters();
    assert!(live.active > 0 && live.committed_roots < 133);
    for code in ["resource_exhausted", "host_budget"] {
        let failure = failures.try_recv()?;
        assert_eq!((failure.status, failure.code), (Some(503), code));
        assert!(failure.requested_bytes.unwrap() > failure.available_bytes.unwrap());
        eprintln!("{failure:?}");
    }
    check_short_control(&read_stream(survivor, 122, 12, "length"));
    let after = counters();
    assert_eq!((after.peak, after.failed, after.cancelled), (2, 1, 0));
    // Only 18 state-only steps on the refused stream; no commit for the
    // failed readout or the admission refusal.
    assert_eq!(
        (after.model_tokens, after.committed_roots),
        (133 + 18, 133 + 18)
    );

    // Peer retirement alone permits retrying the failed stream. Release
    // the pressure lease only for the larger transport reservation.
    check_stream(stream(address, STOP.input, 6, "retry"), &STOP);
    drop(pressure);
    let retry = match crate::tokenize::approved_plan()?.pool_stacks {
        4 => large(),
        8 => {
            // Eight retained regex pools leave too little room for the
            // full output transport even without the pressure lease.
            let refusal = document(large(), "HTTP/1.1 503");
            assert_eq!(refusal["error"]["code"], "host_budget", "{refusal}");
            let failure = failures.try_recv()?;
            assert_eq!((failure.status, failure.code), (Some(503), "host_budget"));
            assert!(failure.requested_bytes.unwrap() > failure.available_bytes.unwrap());
            eprintln!("Unpressured large cap: {failure:?}");
            request(address, STOP.input, 3072, Delivery::Stream, "smaller")
        }
        _ => return Err("expected four or eight regex pool stacks".into()),
    };
    let plain = read_stream(opened(retry), STOP.prompt, STOP.ids.len(), STOP.reason);
    assert!(plain.ids.is_empty());
    assert_eq!(plain.text, STOP.text);
    server.shutdown()?;
    let end = counters();
    assert_eq!(end.committed_roots - after.committed_roots, 2 * 22);
    assert_eq!((end.failed, end.cancelled), (1, 0));
    eprintln!(
        "HTTP survivor and both successful streams matched: {} commits",
        end.committed_roots
    );
    fixture.close()
}
