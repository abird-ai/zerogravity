//! Pull-driven pages from the original bounded native observation ring.
use super::{Host, Lease, ResponseBody, local_error, native_error, native_scope, refusal};
use crate::{
    client::{
        MAX_OBSERVATION_PAGE, ObservationCursor, ObservationPage,
        adapter::{ErrorInfo, Query, QueryResult},
    },
    native::{
        EVENT_HEARTBEAT, EVENT_POLL_INTERVAL, MAX_EVENT_BYTES,
        events::{cursor_token, parse_cursor},
        wire,
    },
};
use http::{Request, Response, StatusCode, header};
use http_body::Body;
use http_body_util::BodyExt;
use hyper::body::Incoming;
use serde::Serialize;
use sse_stream::{Sse, SseBody};
use std::{convert::Infallible, sync::Arc};
use tokio::time::Instant;

pub(super) async fn open(
    host: Arc<Host>,
    lease: Lease,
    request: Request<Incoming>,
) -> Response<ResponseBody> {
    if request.headers().contains_key("last-event-id") {
        return refusal(
            400,
            "unsupported_event_headers",
            "Use the explicit native observation cursor",
        );
    }
    if request.body().size_hint().upper() != Some(0) {
        return refusal(400, "unexpected_body", "Event requests have no body");
    }
    // The canonical cursor alphabet needs no escaping. Requiring exactly this
    // one parameter rejects unknown/duplicate keys and ambiguous URL encodings.
    let Some(after) = request
        .uri()
        .query()
        .and_then(|query| query.strip_prefix("after="))
    else {
        return refusal(
            400,
            "invalid_event_cursor",
            "One native observation cursor is required",
        );
    };
    let cursor = match parse_cursor(after) {
        Ok(cursor) => cursor,
        Err(_) => {
            return refusal(
                400,
                "invalid_event_cursor",
                "Invalid native observation cursor",
            );
        }
    };
    // Authentication/grants, Service identity and future cursors retain native
    // refusal semantics. Validate and encode the first page before HTTP 200.
    let initial = match page(host.clone(), lease.clone(), cursor).await {
        Ok(page) => page,
        Err(error) => return native_error(error),
    };
    let first = match observations(&initial) {
        Ok(event) => event,
        Err(error) => return native_error(error),
    };
    let mut cursor = initial.next;
    let mut more = initial.more;
    drop(initial);
    let stop = host.stop.clone();
    let stream = async_stream::stream! {
        let mut sent = Instant::now();
        yield Ok::<Sse, Infallible>(first);
        loop {
            let closing = if more {
                // Drain an original backlog only when the body is pulled again.
                stop.is_cancelled()
            } else {
                tokio::select! {
                    biased;
                    _ = stop.cancelled() => true,
                    _ = tokio::time::sleep(EVENT_POLL_INTERVAL) => false,
                }
            };
            if closing {
                yield Ok(error_event(local_error(503, "host_closed", "Native host is closing")));
                break;
            }
            let current = match page(host.clone(), lease.clone(), cursor).await {
                Ok(page) => page,
                Err(error) => {
                    yield Ok(error_event(error));
                    break;
                }
            };
            more = current.more;
            if current.missed != 0 || !current.events.is_empty() || sent.elapsed() >= EVENT_HEARTBEAT {
                match observations(&current) {
                    Ok(event) => {
                        // Advance only with the exact original page being emitted.
                        cursor = current.next;
                        drop(current);
                        sent = Instant::now();
                        yield Ok(event);
                    }
                    Err(error) => {
                        yield Ok(error_event(error));
                        break;
                    }
                }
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

async fn page(
    host: Arc<Host>,
    lease: Lease,
    cursor: ObservationCursor,
) -> Result<ObservationPage, ErrorInfo> {
    native_scope(host, lease, move |adapter| {
        match adapter.query(Query::Observations {
            cursor,
            limit: MAX_OBSERVATION_PAGE,
        })? {
            QueryResult::Observations(page) => Ok(page),
            _ => Err(local_error(
                500,
                "invalid_native_observations",
                "Native observation result is unavailable",
            )),
        }
    })
    .await
}

fn observations(page: &ObservationPage) -> Result<Sse, ErrorInfo> {
    event("observations", page, Some(cursor_token(page.next)))
}
fn error_event(error: ErrorInfo) -> Sse {
    event("error", &error, None).unwrap_or_else(|_| {
        event("error", &too_large(), None).expect("fixed bounded native event error")
    })
}
fn too_large() -> ErrorInfo {
    local_error(
        500,
        "event_too_large",
        "Native observation event exceeds limit",
    )
}
fn event<T: Serialize>(name: &str, value: &T, id: Option<String>) -> Result<Sse, ErrorInfo> {
    // sse-stream writes one compact JSON data line and one optional id line.
    let overhead = "event: \ndata: \n\n".len()
        + name.len()
        + id.as_ref().map_or(0, |id| "id: \n".len() + id.len());
    let limit = MAX_EVENT_BYTES.saturating_sub(overhead);
    if !crate::wire::fits(value, limit) {
        return Err(too_large());
    }
    let bytes = wire::response(value).map_err(|_| too_large())?;
    if bytes.len() > limit {
        return Err(too_large());
    }
    let data = String::from_utf8(bytes).map_err(|_| {
        local_error(
            500,
            "invalid_native_event",
            "Native observation event is unavailable",
        )
    })?;
    Ok(Sse {
        event: Some(name.into()),
        data: Some(data),
        id,
        retry: None,
    })
}
