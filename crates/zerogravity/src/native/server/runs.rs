//! Original foreground receipts and collector-backed, response-owned runs.
use super::{Host, Lease, ResponseBody, local_error, native_error, native_result, native_scope};
use crate::{
    client::{
        RunEvent, RunHandle,
        adapter::{AdapterClient, ErrorInfo, RunOutput, RunRef, RunRequest},
    },
    native::{CancelToken, EVENT_HEARTBEAT, MAX_RUN_FRAME_BYTES, RunCapability},
};
use http::{Response, StatusCode, header};
use http_body_util::BodyExt;
use serde::Serialize;
use serde_json::Value;
use sse_stream::{Sse, SseBody};
use std::{convert::Infallible, sync::Arc};
use tokio_util::sync::CancellationToken;

mod cancellation;
pub(super) use cancellation::Cancellations;
use cancellation::Registration;

pub(super) async fn start(host: Arc<Host>, lease: Lease, value: Value) -> Response<ResponseBody> {
    let request = match decode_run(value) {
        Ok(request) => request,
        Err(error) => return native_error(error),
    };
    // Generate the complete capability before accepting any original work. No
    // heap allocation, fallback entropy, token Debug, or token logging is used.
    let token = match CancelToken::random() {
        Ok(token) => token,
        Err(_) => {
            return native_error(local_error(
                500,
                "run_token_unavailable",
                "Native run capability is unavailable",
            ));
        }
    };
    let (reference, handle) = match native_scope(host.clone(), lease.clone(), move |adapter| {
        adapter.collected_receipt(request)
    })
    .await
    {
        Ok(receipt) => receipt,
        Err(error) => return native_error(error),
    };
    let registration =
        match host
            .cancellations
            .register(reference.clone(), token, handle.cancel_control())
        {
            Ok(registration) => registration,
            Err(error) => return native_error(error), // handle drop cancels the original
        };
    let run = CollectedRun {
        handle,
        _registration: registration,
    };
    let first = match event(
        "started",
        &RunCapability {
            reference,
            cancel_token: token,
        },
    ) {
        Ok(first) => first,
        Err(error) => return native_error(error), // run drop also unregisters
    };
    collected_response(host.adapter.clone(), host.stop.clone(), lease, run, first)
}

pub(super) async fn cancel(host: Arc<Host>, lease: Lease, value: Value) -> Response<ResponseBody> {
    let request: RunCapability = match crate::wire::decode_value(value) {
        Ok(request) => request,
        Err(_) => {
            return native_error(local_error(
                400,
                "invalid_run_request",
                "Invalid native run capability request",
            ));
        }
    };
    let registry = host.cancellations.clone();
    let acknowledged = native_scope(host, lease, move |adapter| {
        adapter.require_foreground()?;
        // A canonical but foreign/mismatched reference has the same false ack as
        // an expired capability. Never query a result/operation/model registry.
        Ok(original_service(&request.reference, adapter.service_id())
            && registry.request(&request.reference, request.cancel_token))
    })
    .await;
    match acknowledged {
        Ok(acknowledged) => native_result(StatusCode::OK, acknowledged),
        Err(error) => native_error(error),
    }
}
fn original_service(reference: &RunRef, service_id: u64) -> bool {
    reference.service_id == service_id
        && reference.model.service_id() == service_id
        && reference.task.is_none_or(|task| {
            task.service_id == service_id && task.revision.service_id == service_id
        })
}
fn decode_run(value: Value) -> Result<RunRequest, ErrorInfo> {
    crate::wire::decode_value(value)
        .map_err(|_| local_error(400, "invalid_run_request", "Invalid native run request"))
}

// Dropping the body unregisters the capability and drops the original request owner.
struct CollectedRun {
    _registration: Registration,
    handle: RunHandle,
}
fn collected_response(
    adapter: AdapterClient,
    stop: CancellationToken,
    lease: Lease,
    mut run: CollectedRun,
    first: Sse,
) -> Response<ResponseBody> {
    let stream = async_stream::stream! {
        // Both are captured before the first body poll. Dropping even an
        // unpolled response cancels, unregisters, and releases admission.
        let _lease = lease;
        yield Ok::<Sse, Infallible>(first);
        let result = loop {
            tokio::select! {
                biased;
                result = run.handle.result() => break result.map_err(|error| adapter.run_error(error)),
                _ = stop.cancelled() => break Err(local_error(503, "host_closed", "Native host is closing")),
                _ = tokio::time::sleep(EVENT_HEARTBEAT) => yield Ok(heartbeat()),
            }
        };
        drop(run); // Release the owner and weak capability before the terminal write.
        yield Ok(match result {
            Ok(result) => event("done", &RunOutput::from(&result)).unwrap_or_else(error_event),
            Err(error) => error_event(error),
        });
    };
    sse_response(stream)
}

pub(super) async fn open(host: Arc<Host>, lease: Lease, value: Value) -> Response<ResponseBody> {
    let request = match decode_run(value) {
        Ok(request) => request,
        Err(error) => return native_error(error),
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
                    yield Ok(heartbeat());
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
    sse_response(stream)
}
fn heartbeat() -> Sse {
    event("heartbeat", &serde_json::json!({})).expect("fixed heartbeat")
}
fn sse_response(
    stream: impl futures_core::Stream<Item = Result<Sse, Infallible>> + Send + 'static,
) -> Response<ResponseBody> {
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
    use crate::{
        client::{RunCompletion, adapter::Grants},
        runtime::text::ServiceError,
    };
    use std::{sync::OnceLock, task::Waker};
    use tokio::sync::Semaphore;

    fn owned_run() -> (
        CollectedRun,
        Arc<Cancellations>,
        Arc<RunCompletion>,
        RunRef,
        CancelToken,
    ) {
        let registry = Arc::new(Cancellations::new());
        let reference = RunRef {
            service_id: 7,
            request_id: u64::MAX,
            model: crate::client::ModelReference {
                alias: "model".into(),
                registration_id: 5,
                service_id: 7,
            },
            task: None,
        };
        let token =
            serde_json::from_str::<CancelToken>(r#""0123456789abcdef0123456789abcdef""#).unwrap();
        let (handle, completion) = RunHandle::new(Waker::noop().clone());
        let registration = registry
            .register(reference.clone(), token, handle.cancel_control())
            .unwrap();
        (
            CollectedRun {
                handle,
                _registration: registration,
            },
            registry,
            completion,
            reference,
            token,
        )
    }

    #[tokio::test]
    async fn unpolled_body_drop_cancels_unregisters_and_releases_lease() {
        let service = crate::Service::embedded().await.unwrap();
        let adapter = service.client().restricted(Grants::default());
        let (run, registry, completion, reference, token) = owned_run();
        let requests = Arc::new(Semaphore::new(1));
        let lease = Arc::new(OnceLock::new());
        lease
            .set(requests.clone().try_acquire_owned().unwrap())
            .unwrap();
        let first = event(
            "started",
            &RunCapability {
                reference: reference.clone(),
                cancel_token: token,
            },
        )
        .unwrap();
        let response = collected_response(adapter, CancellationToken::new(), lease, run, first);
        assert_eq!(requests.available_permits(), 0);
        drop(response);
        assert!(completion.cancel_requested());
        assert_eq!(requests.available_permits(), 1);
        assert!(!registry.request(&reference, token));
        service.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn body_starts_before_one_safe_terminal_and_expires_capability() {
        let service = crate::Service::embedded().await.unwrap();
        let adapter = service.client().restricted(Grants::default());
        let (run, registry, completion, reference, token) = owned_run();
        completion.publish(Err(ServiceError::new(
            500,
            "test_run_failure",
            "Test run failure",
        )));
        let first = event(
            "started",
            &RunCapability {
                reference: reference.clone(),
                cancel_token: token,
            },
        )
        .unwrap();
        let mut body = collected_response(
            adapter,
            CancellationToken::new(),
            Arc::new(OnceLock::new()),
            run,
            first,
        )
        .into_body();
        let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
        assert!(first.starts_with(b"event: started\n"));
        let terminal = body.frame().await.unwrap().unwrap().into_data().unwrap();
        assert!(terminal.starts_with(b"event: error\n"));
        assert!(
            std::str::from_utf8(&terminal)
                .unwrap()
                .contains("test_run_failure")
        );
        assert!(!registry.request(&reference, token));
        assert!(body.frame().await.is_none());
        service.shutdown().await.unwrap();
    }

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
                reasoning_tokens: 6,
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
