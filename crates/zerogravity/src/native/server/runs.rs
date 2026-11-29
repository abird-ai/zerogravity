//! Pull-driven original foreground receipt. Socket/body drop cancels that receipt.
use super::{Host, Lease, ResponseBody, local_error, native_error, native_scope};
use crate::{
    client::{
        RunEvent,
        adapter::{ErrorInfo, RunOutput, RunRequest},
    },
    native::{EVENT_HEARTBEAT, MAX_RUN_FRAME_BYTES},
};
use http::{Response, StatusCode, header};
use http_body_util::BodyExt;
use serde::Serialize;
use serde_json::Value;
use sse_stream::{Sse, SseBody};
use std::{convert::Infallible, sync::Arc};

pub(super) async fn open(host: Arc<Host>, lease: Lease, value: Value) -> Response<ResponseBody> {
    let request: RunRequest = match crate::wire::decode_value(value) {
        Ok(request) => request,
        Err(_) => {
            return native_error(local_error(
                400,
                "invalid_run_request",
                "Invalid native run request",
            ));
        }
    };
    let max_result_bytes = request.max_result_bytes;
    let (reference, mut receipt) = match native_scope(host.clone(), lease.clone(), move |adapter| {
        adapter.foreground_receipt(request)
    })
    .await
    {
        Ok(receipt) => receipt,
        Err(error) => return native_error(error),
    };
    // Encode acceptance completely before 200, without polling the original output.
    let first = match event("accepted", &reference) {
        Ok(first) => first,
        Err(error) => return native_error(error),
    };
    let stop = host.stop.clone();
    let stream = async_stream::stream! {
        // Captures keep request admission and original cancellation ownership live
        // even when the caller pauses before the body's first or subsequent poll.
        let _lease = lease;
        let mut text_bytes = 0usize;
        yield Ok::<Sse, Infallible>(first);
        loop {
            let next = tokio::select! {
                biased;
                _ = stop.cancelled() => {
                    let _ = receipt.cancel();
                    yield Ok(error_event(local_error(503, "host_closed", "Native host is closing")));
                    break;
                }
                event = receipt.try_next() => event,
                _ = tokio::time::sleep(EVENT_HEARTBEAT) => {
                    yield Ok(event("heartbeat", &serde_json::json!({})).expect("fixed heartbeat"));
                    continue;
                }
            };
            let current = match next {
                Ok(Some(RunEvent::Output(crate::run::ResponseEvent::Text(text)
                    | crate::run::ResponseEvent::TokenText { text, .. }))) => {
                    text_bytes = text_bytes.saturating_add(text.len());
                    if text_bytes > max_result_bytes {
                        let _ = receipt.cancel();
                        yield Ok(error_event(local_error(413, "result_limit", "Complete native output exceeds the selected result budget")));
                        break;
                    }
                    event("text", &text)
                }
                Ok(Some(RunEvent::Done(result))) => {
                    match event("done", &RunOutput::from(&result)) {
                        Ok(event) => yield Ok(event),
                        Err(error) => yield Ok(error_event(error)),
                    }
                    break;
                }
                Err(error) => {
                    yield Ok(error_event(host.adapter.run_error(error)));
                    break;
                }
                _ => {
                    yield Ok(error_event(local_error(500, "worker_disconnected", "Original run receipt ended without a terminal result")));
                    break;
                }
            };
            match current {
                Ok(event) => yield Ok(event),
                Err(error) => { let _ = receipt.cancel(); yield Ok(error_event(error)); break; }
            }
        }
    };
    let mut response = Response::new(SseBody::new(stream).boxed_unsync());
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/event-stream"),
    );
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        http::HeaderValue::from_static("no-store"),
    );
    response
        .headers_mut()
        .insert(header::CONNECTION, http::HeaderValue::from_static("close"));
    response
}
fn too_large() -> ErrorInfo {
    local_error(500, "run_frame_too_large", "Native run frame exceeds limit")
}
fn error_event(error: ErrorInfo) -> Sse {
    event("error", &error)
        .unwrap_or_else(|_| event("error", &too_large()).expect("fixed run error"))
}
fn event<T: Serialize>(name: &str, value: &T) -> Result<Sse, ErrorInfo> {
    let limit = MAX_RUN_FRAME_BYTES - "event: \ndata: \n\n".len() - name.len();
    if !crate::wire::fits(value, limit) {
        return Err(too_large());
    }
    let value = crate::wire::encode(value).map_err(|_| too_large())?;
    let bytes = crate::native::wire::json(&value, limit).map_err(|_| too_large())?;
    let data = String::from_utf8(bytes).map_err(|_| too_large())?;
    Ok(Sse {
        event: Some(name.into()),
        data: Some(data),
        id: None,
        retry: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn terminal_frame_preserves_one_mib_worst_case_json_escaping() {
        let output = RunOutput {
            text: "\0".repeat(crate::client::adapter::MAX_RUN_RESULT_BYTES),
            request_id: Some(u64::MAX),
            model: crate::client::ModelReference {
                alias: "model".into(),
                registration_id: u64::MAX,
                service_id: 7,
            },
            task: None,
            finish_reason: "length".into(),
            usage: crate::client::Usage {
                prompt_tokens: 5,
                cached_prompt_tokens: 2,
                completion_tokens: 8,
                scope: crate::client::UsageScope::Model,
            },
        };
        let frame = event("done", &output).unwrap();
        let data = frame.data.unwrap();
        assert!(data.len() > 6 * 1024 * 1024);
        assert!(data.len() + "event: done\ndata: \n\n".len() <= MAX_RUN_FRAME_BYTES);
        let decoded: RunOutput =
            crate::wire::decode_response(serde_json::from_str(&data).unwrap()).unwrap();
        assert_eq!(decoded.text, output.text);
        assert_eq!(decoded.request_id, output.request_id);
        assert_eq!(decoded.usage, output.usage);
        assert_eq!(decoded.finish_reason, output.finish_reason);
    }
}
