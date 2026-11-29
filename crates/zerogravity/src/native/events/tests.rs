use super::*;
use serde_json::json;
use std::collections::VecDeque;

struct Chunks(VecDeque<Bytes>);
impl Body for Chunks {
    type Data = Bytes;
    type Error = io::Error;
    fn poll_frame(
        mut self: Pin<&mut Self>,
        _: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, io::Error>>> {
        Poll::Ready(self.0.pop_front().map(|bytes| Ok(Frame::data(bytes))))
    }
}

#[tokio::test]
async fn bounded_library_parser_handles_fragmentation_and_keeps_following_frame_budget() {
    let raw = "event: observations\r\ndata: {\"name\":\"λ\"}\r\nid: 1.0\r\n\r\n";
    let chunks = raw
        .as_bytes()
        .iter()
        .map(|byte| Bytes::copy_from_slice(&[*byte]))
        .collect();
    let mut parser = SseStream::new(BoundedBody::new(Chunks(chunks)));
    let event = poll_fn(|cx| Pin::new(&mut parser).poll_next(cx))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(event.event.as_deref(), Some("observations"));
    assert_eq!(event.data.as_deref(), Some("{\"name\":\"λ\"}"));
    assert_eq!(event.id.as_deref(), Some("1.0"));

    // A complete event and a partial following event can share a raw read.
    // Consuming the first event must not forget already retained following bytes.
    let first = b"data: {}\n\n";
    let mut combined = first.to_vec();
    combined.extend(b"data: ");
    combined.extend(vec![b'x'; MAX_EVENT_BYTES - 7]);
    let chunks = VecDeque::from([Bytes::from(combined), Bytes::from_static(b"xx")]);
    let mut parser = SseStream::new(BoundedBody::new(Chunks(chunks)));
    assert_eq!(
        poll_fn(|cx| Pin::new(&mut parser).poll_next(cx))
            .await
            .unwrap()
            .unwrap()
            .data
            .as_deref(),
        Some("{}")
    );
    assert!(
        poll_fn(|cx| Pin::new(&mut parser).poll_next(cx))
            .await
            .unwrap()
            .is_err()
    );
    assert!(
        poll_fn(|cx| Pin::new(&mut parser).poll_next(cx))
            .await
            .is_none()
    );

    // A structurally valid future event cannot advance a typed consumer's cursor.
    let cursor = ObservationCursor {
        service_id: 1,
        next_sequence: 0,
    };
    let next = ObservationCursor {
        next_sequence: 1,
        ..cursor
    };
    let mut stream = ObservationStream {
        session: None,
        cursor,
        first: Some((
            json!({"events":[{"kind":"future_invalidation","sequence":"0","timestamp_unix_ms":"0"}],
            "next":{"service_id":"1","next_sequence":"1"},"missed":"0","more":false}),
            next,
        )),
    };
    assert!(matches!(
        stream.next_page().await,
        Err(Error::Protocol("unsupported_native_observations"))
    ));
    assert_eq!(stream.cursor(), cursor);
    assert!(stream.next_page().await.unwrap().is_none());
}

#[test]
fn raw_frame_limit_counts_all_line_endings_and_multiline_payloads() {
    for newline in [b"\n".as_slice(), b"\r".as_slice(), b"\r\n".as_slice()] {
        let mut frame = b"data: ".to_vec();
        frame.extend(vec![b'x'; MAX_EVENT_BYTES - 6 - 2 * newline.len()]);
        frame.extend(newline);
        frame.extend(newline);
        assert_eq!(frame.len(), MAX_EVENT_BYTES);
        let mut budget = FrameBudget::default();
        for part in frame.chunks(3) {
            budget.observe(part).unwrap();
        }
        // A second frame starts from zero even if the prior delimiter was split.
        budget.observe(&frame).unwrap();
        frame.insert(6, b'x');
        assert!(FrameBudget::default().observe(&frame).is_err());
    }
    let mut budget = FrameBudget::default();
    let line = b"data: small\n";
    for _ in 0..(MAX_EVENT_BYTES / line.len()) {
        budget.observe(line).unwrap();
    }
    assert!(budget.observe(line).is_err());
    let mut comment = b":".to_vec();
    comment.extend(vec![b'x'; MAX_EVENT_BYTES]);
    assert!(FrameBudget::default().observe(&comment).is_err());
}

fn observation(cursor: ObservationCursor, missed: u64, sequences: &[u64]) -> Sse {
    let next = ObservationCursor {
        service_id: cursor.service_id,
        next_sequence: cursor.next_sequence + missed + sequences.len() as u64,
    };
    Sse::default().event("observations").id(cursor_token(next))
        .data(serde_json::to_string(&json!({
            "events": sequences.iter().map(|sequence| json!({
                "sequence": sequence.to_string(), "timestamp_unix_ms": u64::MAX.to_string(),
                "kind": "model_load_finished", "success": true
            })).collect::<Vec<_>>(),
            "next": {"service_id":next.service_id.to_string(),"next_sequence":next.next_sequence.to_string()},
            "missed":missed.to_string(), "more":false, "optional_metadata":"retained"
        })).unwrap())
}

#[test]
fn complete_pages_preserve_exact_cursor_gaps_and_refuse_inconsistent_delivery() {
    let cursor = ObservationCursor {
        service_id: u64::MAX,
        next_sequence: u64::MAX - 3,
    };
    assert_eq!(parse_cursor(&cursor_token(cursor)).unwrap(), cursor);
    for invalid in [
        "0.0",
        "01.0",
        "1.00",
        "+1.0",
        "1.+0",
        "1.0.1",
        "1.",
        ".0",
        "18446744073709551616.0",
    ] {
        assert!(parse_cursor(invalid).is_err(), "{invalid}");
    }
    let valid = observation(cursor, 2, &[u64::MAX - 1]);
    let (value, next) = page(valid.clone(), cursor).unwrap();
    assert_eq!(next.next_sequence, u64::MAX);
    assert_eq!(value["missed"], "2");
    assert_eq!(value["optional_metadata"], "retained");
    for change in [
        ("missed", json!(2)),
        ("missed", json!("02")),
        ("more", json!(true)),
    ] {
        let mut event = observation(cursor, 0, &[]);
        let mut value: Value = serde_json::from_str(event.data.as_deref().unwrap()).unwrap();
        value[change.0] = change.1;
        event.data = Some(value.to_string());
        assert!(page(event, cursor).is_err());
    }
    let mut wrong_id = valid.clone();
    wrong_id.id = Some("1.0".into());
    assert!(page(wrong_id, cursor).is_err());
    let mut wrong_sequence = valid.clone();
    let mut value: Value = serde_json::from_str(wrong_sequence.data.as_deref().unwrap()).unwrap();
    value["events"][0]["sequence"] = json!((u64::MAX - 2).to_string());
    wrong_sequence.data = Some(value.to_string());
    assert!(page(wrong_sequence, cursor).is_err());
    let mut retry = valid;
    retry.retry = Some(0);
    assert!(page(retry, cursor).is_err());

    let error = crate::client::adapter::ErrorInfo {
        status: 503,
        code: "closed".into(),
        message: "Closed".into(),
        operation: None,
        requested_bytes: Some(u64::MAX),
        available_bytes: None,
        private_detail: None,
    };
    let event = Sse::default()
        .event("error")
        .data(String::from_utf8(wire::response(&error).unwrap()).unwrap());
    let Error::Remote(actual) = page(event, cursor).unwrap_err() else {
        panic!("native error");
    };
    assert_eq!(actual, error);
}

#[test]
fn older_info_remains_connectable_without_claiming_event_support() {
    let value = json!({
        "version":1,"service_id":"1","capabilities":{"service_id":"1"},
        "limits":super::super::Limits::default()
    });
    let info: super::super::Info = serde_json::from_value(value).unwrap();
    assert!(info.events.is_none());
    assert!(!info.grant_context);
}

#[tokio::test]
async fn run_frame_budget_is_independent_and_accepts_worst_case_escaped_result() {
    let value = "\0".repeat(crate::client::adapter::MAX_RUN_RESULT_BYTES);
    let raw = format!(
        "event: text\r\ndata: {}\r\n\r\n",
        serde_json::to_string(&value).unwrap()
    );
    assert!(raw.len() > 6 * 1024 * 1024);
    assert!(FrameBudget::default().observe(raw.as_bytes()).is_err());
    let chunks = raw
        .as_bytes()
        .chunks(37 * 1024)
        .map(Bytes::copy_from_slice)
        .collect();
    let mut parser = SseStream::new(BoundedBody::with_limit(
        Chunks(chunks),
        crate::native::MAX_RUN_FRAME_BYTES,
    ));
    let event = poll_fn(|cx| Pin::new(&mut parser).poll_next(cx))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        serde_json::from_str::<String>(event.data.as_deref().unwrap()).unwrap(),
        value
    );
    assert!(
        poll_fn(|cx| Pin::new(&mut parser).poll_next(cx))
            .await
            .is_none()
    );
}

#[test]
fn configured_frame_budget_retains_split_boundary_and_following_frame_bytes() {
    let mut budget = FrameBudget {
        limit: 12,
        ..FrameBudget::default()
    };
    budget.observe(b"data: x\r\n\r").unwrap();
    budget.observe(b"\ndata: y").unwrap();
    assert!(budget.observe(b"yyyyyy").is_err());
    let mut budget = FrameBudget {
        limit: 12,
        ..FrameBudget::default()
    };
    budget.observe(b"data: x\n\ndata: y\n\n").unwrap();
}
