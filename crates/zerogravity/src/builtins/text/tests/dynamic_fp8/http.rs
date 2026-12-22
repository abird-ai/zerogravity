//! Private listener on the loaded SDK runtime. No catalog or CLI registration.
use super::{ALIAS, Control, LENGTH, Observed, STOP, TestResult, bootstrap, load, submit_raw};
use crate::serving::ingress::IngressLimits;
use serde_json::{Value, json};
use std::{
    io::{BufReader, Read},
    net::{Shutdown, SocketAddr, TcpStream},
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

fn request(address: SocketAddr, input: &str, stream: bool, id: &str) -> Reader {
    let mut body = json!({"model":ALIAS, "prompt":input, "max_tokens":6, "stream":stream});
    if stream {
        body["stream_options"] = json!({"include_usage":true});
        body["return_token_ids"] = json!(true);
    }
    let mut reader = BufReader::new(wire::connect(address, "/v1/completions", &body, id));
    if stream {
        let head = wire::headers(&mut reader);
        assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
        assert!(head.contains("Content-Type: text/event-stream"));
        assert!(head.contains("Transfer-Encoding: chunked"));
    }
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
    let value: Value = serde_json::from_str(body).unwrap();
    assert_eq!(value["model"], ALIAS, "{value}");
    value
}

fn usage(control: &Control) -> Value {
    super::super::uncached_usage(control.prompt, control.ids.len())
}

fn check_stream(mut reader: Reader, control: &Control) {
    let mut text = String::new();
    for &id in control.ids {
        let frame = event(&mut reader);
        assert_eq!(frame["choices"].as_array().unwrap().len(), 1);
        let choice = &frame["choices"][0];
        assert_eq!(choice["token_ids"], json!([id]));
        assert!(choice["finish_reason"].is_null());
        let delta = choice["text"].as_str().unwrap();
        if id == 248046 {
            assert!(delta.is_empty());
        }
        text.push_str(delta);
    }
    assert_eq!(text, control.text);
    let finish = event(&mut reader);
    assert_eq!(
        finish["choices"],
        json!([{"index":0,"text":"","finish_reason":control.reason}])
    );
    let totals = event(&mut reader);
    assert_eq!(totals["choices"], json!([]));
    assert_eq!(totals["usage"], usage(control));
    assert_eq!(
        wire::chunk(&mut reader).as_deref(),
        Some("data: [DONE]\n\n")
    );
    assert!(wire::chunk(&mut reader).is_none());
}

#[test]
#[ignore = "managed Surogate FP8 and isolated loopback; run alone in release"]
fn private_fp8_http() -> TestResult {
    let fixture = load(bootstrap(2048)?, 2, 6)?;
    let runtime = &fixture.runtime;
    let counters = || runtime.scheduler_snapshot().unwrap().unwrap().counters;
    let server = runtime
        .server()
        .bind("127.0.0.1:0".parse()?)
        .limits(IngressLimits {
            connections: 4,
            body_bytes: 1024,
            output_bytes: LIMIT,
        })
        .enable_per_request_metrics(true)
        .build()?
        .start()?;
    let address = server.local_addr();
    assert!(address.ip().is_loopback());
    let chat = wire::connect(
        address,
        "/v1/chat/completions",
        &json!({"model":ALIAS,"messages":[{"role":"user","content":"hi"}],"max_tokens":3}),
        "chat",
    );
    let refusal = document(BufReader::new(chat), "HTTP/1.1 400");
    assert_eq!(refusal["error"]["code"], "raw_only");
    assert_eq!(counters().attempted, 0);

    for control in [LENGTH, STOP] {
        let before = counters();
        let complete = document(
            request(address, control.input, false, "complete"),
            "HTTP/1.1 200 OK",
        );
        assert_eq!(complete["model"], ALIAS);
        assert_eq!(complete["choices"][0]["text"], control.text);
        assert_eq!(complete["choices"][0]["finish_reason"], control.reason);
        assert_eq!(complete["usage"], usage(&control));
        check_stream(request(address, control.input, true, "stream"), &control);
        let consumed = control.prompt + control.ids.len() - usize::from(control.reason == "length");
        assert_eq!(
            counters().committed_roots - before.committed_roots,
            2 * consumed as u64
        );
        eprintln!("{}: {:?} {}", control.reason, control.text, usage(&control));
    }

    // Read real feedback from the shorter prompt while the peer is still
    // prefilling. Disconnect one client, then stop the listener itself.
    let interrupted = || {
        let mut reader = request(address, LENGTH.input, true, "interrupted");
        assert_eq!(
            event(&mut reader)["choices"][0]["token_ids"],
            json!([LENGTH.ids[0]])
        );
        assert_eq!(counters().active, 2);
        reader
    };
    let peer = request(address, STOP.input, true, "survivor");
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
