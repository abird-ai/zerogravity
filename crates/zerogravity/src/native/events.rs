//! Caller-owned native SSE. The library parses framing; this layer bounds bytes
//! and validates original cursor continuity without a replay queue or event store.
use super::{
    Connection, EVENT_IDLE_TIMEOUT, Endpoint, Error, HOST, MAX_EVENT_BYTES, MAX_RESPONSE_BYTES,
    connection::{http_error, remote_error},
    endpoint::ClientStream,
    wire,
};
use crate::client::{MAX_OBSERVATION_PAGE, ObservationCursor};
use bytes::Bytes;
use futures_core::Stream;
use http::{Method, StatusCode, header};
use http_body::{Body, Frame};
use http_body_util::{BodyExt, Full, Limited};
use hyper::{body::Incoming, client::conn::http1};
use hyper_util::rt::TokioIo;
use serde_json::Value;
use sse_stream::{Sse, SseStream};
use std::{
    fmt,
    future::{Future, poll_fn},
    io,
    pin::Pin,
    task::{Context, Poll, ready},
    time::Duration,
};

type Driver =
    http1::Connection<TokioIo<crate::transport::BoundedIo<ClientStream, ()>>, Full<Bytes>>;
const OPEN_TIMEOUT: Duration = Duration::from_secs(30);

/// Independent bounded control pages from the original Service ring.
/// Empty pages are heartbeats. A nonzero `missed` requires fresh owner snapshots.
/// Drop/close releases only local IO; accepted operations keep their native owners.
pub struct ObservationStream {
    session: Option<Session>,
    first: Option<(Value, ObservationCursor)>,
    cursor: ObservationCursor,
}
impl fmt::Debug for ObservationStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ObservationStream")
            .field("cursor", &self.cursor)
            .field("closed", &self.session.is_none())
            .finish_non_exhaustive()
    }
}
impl Connection {
    /// Register the original cursor before reading authoritative owner snapshots.
    pub async fn observation_start(&self) -> Result<ObservationCursor, Error> {
        let value = self
            .query(crate::client::adapter::Query::ObservationStart)
            .await?;
        if value.get("kind").and_then(Value::as_str) != Some("observation_start") {
            return Err(Error::Protocol("invalid_observation_start"));
        }
        let cursor = crate::wire::decode_value::<ObservationCursor>(
            value
                .get("value")
                .cloned()
                .ok_or(Error::Protocol("invalid_observation_start"))?,
        )
        .map_err(|_| Error::Protocol("invalid_observation_start"))?;
        if cursor.service_id.to_string() != self.info().service_id {
            return Err(Error::Protocol("inconsistent_event_cursor"));
        }
        Ok(cursor)
    }

    /// Resume explicitly from a cursor registered before authoritative snapshots.
    /// No automatic reconnect, replacement Service or request resubmission occurs.
    pub async fn events(&self, cursor: ObservationCursor) -> Result<ObservationStream, Error> {
        if self.info().events.is_none() {
            return Err(Error::Protocol("native_events_unavailable"));
        }
        if cursor.service_id.to_string() != self.info().service_id {
            return Err(Error::Protocol("wrong_service"));
        }
        tokio::time::timeout(OPEN_TIMEOUT, async {
            let mut session = Session::open(
                self.endpoint(),
                Method::GET,
                format!("/zg/v1/events?after={}", cursor_token(cursor)),
                Vec::new(),
                MAX_EVENT_BYTES,
            )
            .await?;
            // Include the initial page in the opening deadline, but deliver its
            // cursor only when the caller actually receives that complete page.
            let first = page(session.read().await?, cursor)?;
            Ok(ObservationStream {
                session: Some(session),
                first: Some(first),
                cursor,
            })
        })
        .await
        .map_err(|_| Error::Protocol("event_open_timeout"))?
    }
}
impl ObservationStream {
    /// Last fully delivered page position, suitable for an explicit reconnect.
    pub fn cursor(&self) -> ObservationCursor {
        self.cursor
    }

    /// Canonical original ObservationPage JSON; full-width integers are strings.
    /// A terminal error is returned once, followed by None. Unexplained EOF is an
    /// interruption, not successful completion of an observation subscription.
    pub async fn next(&mut self) -> Result<Option<Value>, Error> {
        if let Some((value, cursor)) = self.first.take() {
            self.cursor = cursor;
            return Ok(Some(value));
        }
        let Some(session) = self.session.as_mut() else {
            return Ok(None);
        };
        let result = match tokio::time::timeout(EVENT_IDLE_TIMEOUT, session.read()).await {
            Ok(result) => result.and_then(|event| page(event, self.cursor)),
            Err(_) => Err(Error::Protocol("event_frame_timeout")),
        };
        match result {
            Ok((value, cursor)) => {
                self.cursor = cursor;
                Ok(Some(value))
            }
            Err(error) => {
                self.session = None;
                Err(error)
            }
        }
    }

    /// Typed original page. Unsupported result vocabulary ends this reader without
    /// advancing its delivered cursor, so the caller can explicitly resnapshot.
    pub async fn next_page(&mut self) -> Result<Option<crate::client::ObservationPage>, Error> {
        let previous = self.cursor;
        let Some(value) = self.next().await? else {
            return Ok(None);
        };
        match crate::wire::decode_response(value) {
            Ok(page) => Ok(Some(page)),
            Err(_) => {
                self.cursor = previous;
                self.session = None;
                Err(Error::Protocol("unsupported_native_observations"))
            }
        }
    }

    /// Release the caller-owned body and HTTP driver immediately.
    pub fn close(self) {}
}

pub(super) struct Session {
    parser: SseStream<BoundedBody<Incoming>>,
    driver: Option<Pin<Box<Driver>>>,
    driver_error: Option<hyper::Error>,
}
impl Session {
    pub(super) async fn open(
        endpoint: &Endpoint,
        method: Method,
        path: String,
        bytes: Vec<u8>,
        max_frame_bytes: usize,
    ) -> Result<Self, Error> {
        let socket = endpoint.connect().await?;
        let io = crate::transport::BoundedIo::new(socket, Duration::from_secs(5), ());
        let mut builder = http1::Builder::new();
        builder.max_headers(32).max_buf_size(8 * 1024);
        let (mut sender, connection) = builder
            .handshake(TokioIo::new(io))
            .await
            .map_err(http_error)?;
        let mut driver = Some(Box::pin(connection));
        let mut driver_error = None;
        let mut request = http::Request::builder()
            .method(method.clone())
            .uri(path)
            .header(header::HOST, HOST)
            .header(header::ACCEPT, "text/event-stream")
            .header(header::CONNECTION, "close");
        if method == Method::POST {
            request = request.header(header::CONTENT_TYPE, "application/json");
        }
        let request = request
            .body(Full::new(Bytes::from(bytes)))
            .map_err(|_| Error::Protocol("invalid_event_request"))?;
        let response = {
            let send = sender.send_request(request);
            tokio::pin!(send);
            poll_fn(|cx| {
                drive(&mut driver, &mut driver_error, cx);
                send.as_mut().poll(cx)
            })
            .await
            .map_err(http_error)?
        };
        drop(sender);
        let (parts, body) = response.into_parts();
        if parts.status != StatusCode::OK {
            if parts
                .headers
                .get(header::CONTENT_TYPE)
                .is_none_or(|value| value != "application/json")
            {
                return Err(Error::Protocol("invalid_response_content_type"));
            }
            let receive = async {
                let bytes = Limited::new(body, MAX_RESPONSE_BYTES)
                    .collect()
                    .await
                    .map_err(|_| Error::Protocol("invalid_or_oversized_response"))?
                    .to_bytes();
                let value = serde_json::from_slice(&bytes)
                    .map_err(|_| Error::Protocol("invalid_response"))?;
                remote_error(parts.status, value)
            };
            tokio::pin!(receive);
            let received = poll_fn(|cx| {
                drive(&mut driver, &mut driver_error, cx);
                receive.as_mut().poll(cx)
            })
            .await;
            return Err(received?);
        }
        if parts
            .headers
            .get(header::CONTENT_TYPE)
            .is_none_or(|value| value != "text/event-stream")
        {
            return Err(Error::Protocol("invalid_response_content_type"));
        }
        Ok(Self {
            parser: SseStream::new(BoundedBody::with_limit(body, max_frame_bytes)),
            driver,
            driver_error,
        })
    }

    pub(super) async fn read(&mut self) -> Result<Sse, Error> {
        let event = poll_fn(|cx| {
            drive(&mut self.driver, &mut self.driver_error, cx);
            Pin::new(&mut self.parser).poll_next(cx)
        })
        .await;
        match event {
            Some(Ok(event)) => Ok(event),
            Some(Err(_)) => Err(Error::Protocol("invalid_or_oversized_event")),
            None => Err(self
                .driver_error
                .take()
                .map(http_error)
                .unwrap_or(Error::Protocol("event_stream_closed"))),
        }
    }
}

fn drive(
    driver: &mut Option<Pin<Box<Driver>>>,
    error: &mut Option<hyper::Error>,
    cx: &mut Context<'_>,
) {
    // As in exchange(), drop the owned IO once HTTP finishes; no half-close.
    if let Some(connection) = driver.as_mut()
        && let Poll::Ready(result) = connection.poll_without_shutdown(cx)
    {
        *driver = None;
        *error = result.err();
    }
}

pub(super) fn cursor_token(cursor: ObservationCursor) -> String {
    format!("{}.{}", cursor.service_id, cursor.next_sequence)
}
pub(super) fn parse_cursor(value: &str) -> Result<ObservationCursor, Error> {
    let (service, sequence) = value
        .split_once('.')
        .ok_or(Error::Protocol("invalid_observation_cursor"))?;
    let service_id = decimal(service)?;
    if service_id == 0 {
        return Err(Error::Protocol("invalid_observation_cursor"));
    }
    Ok(ObservationCursor {
        service_id,
        next_sequence: decimal(sequence)?,
    })
}
fn decimal(value: &str) -> Result<u64, Error> {
    value
        .parse::<u64>()
        .ok()
        .filter(|n| n.to_string() == value)
        .ok_or(Error::Protocol("invalid_observation_cursor"))
}
fn field(value: &Value, name: &str) -> Result<u64, Error> {
    decimal(
        value
            .get(name)
            .and_then(Value::as_str)
            .ok_or(Error::Protocol("invalid_observation_page"))?,
    )
}

fn page(event: Sse, cursor: ObservationCursor) -> Result<(Value, ObservationCursor), Error> {
    if event.retry.is_some() {
        return Err(Error::Protocol("unsupported_event_retry"));
    }
    let value: Value = serde_json::from_str(
        event
            .data
            .as_deref()
            .ok_or(Error::Protocol("missing_event_data"))?,
    )
    .map_err(|_| Error::Protocol("invalid_event_json"))?;
    if event.event.as_deref() == Some("error") && event.id.is_none() {
        let error = wire::error(value)?;
        if !(400..600).contains(&error.status) {
            return Err(Error::Protocol("invalid_event_error_status"));
        }
        return Err(Error::Remote(error));
    }
    if event.event.as_deref() != Some("observations") {
        return Err(Error::Protocol("unknown_native_event"));
    }
    let next = crate::wire::decode_value::<ObservationCursor>(
        value
            .get("next")
            .cloned()
            .ok_or(Error::Protocol("missing_event_cursor"))?,
    )
    .map_err(|_| Error::Protocol("invalid_event_cursor"))?;
    if next.service_id != cursor.service_id
        || event.id.as_deref() != Some(cursor_token(next).as_str())
    {
        return Err(Error::Protocol("inconsistent_event_cursor"));
    }
    let events = value
        .get("events")
        .and_then(Value::as_array)
        .filter(|events| events.len() <= MAX_OBSERVATION_PAGE)
        .ok_or(Error::Protocol("invalid_observation_page"))?;
    let more = value
        .get("more")
        .and_then(Value::as_bool)
        .ok_or(Error::Protocol("invalid_observation_page"))?;
    let mut sequence = cursor
        .next_sequence
        .checked_add(field(&value, "missed")?)
        .ok_or(Error::Protocol("observation_sequence_overflow"))?;
    for event in events {
        if field(event, "sequence")? != sequence
            || event
                .get("kind")
                .and_then(Value::as_str)
                .is_none_or(str::is_empty)
        {
            return Err(Error::Protocol("invalid_observation_sequence"));
        }
        field(event, "timestamp_unix_ms")?;
        sequence = sequence
            .checked_add(1)
            .ok_or(Error::Protocol("observation_sequence_overflow"))?;
    }
    if next.next_sequence != sequence || (more && events.is_empty()) {
        return Err(Error::Protocol("inconsistent_observation_page"));
    }
    Ok((value, next))
}

/// Raw frame byte accounting only. SSE field parsing remains in sse-stream.
/// Keep boundary state across raw chunks, including an unfinished following frame.
struct FrameBudget {
    limit: usize,
    bytes: usize,
    line: usize,
    cr: bool,
    boundary: bool,
}
impl Default for FrameBudget {
    fn default() -> Self {
        Self {
            limit: MAX_EVENT_BYTES,
            bytes: 0,
            line: 0,
            cr: false,
            boundary: false,
        }
    }
}
impl FrameBudget {
    fn observe(&mut self, chunk: &[u8]) -> io::Result<()> {
        for &byte in chunk {
            if self.cr {
                self.cr = false;
                if byte == b'\n' {
                    self.charge()?;
                    if self.boundary {
                        self.bytes = 0;
                    }
                    self.boundary = false;
                    continue;
                }
                if self.boundary {
                    self.bytes = 0;
                }
                self.boundary = false;
            }
            self.charge()?;
            match byte {
                b'\r' => {
                    self.cr = true;
                    self.boundary = self.line == 0;
                    self.line = 0;
                }
                b'\n' => {
                    if self.line == 0 {
                        self.bytes = 0;
                    }
                    self.line = 0;
                }
                _ => self.line += 1,
            }
        }
        Ok(())
    }
    fn charge(&mut self) -> io::Result<()> {
        self.bytes += 1;
        if self.bytes > self.limit {
            return Err(io::Error::other("native observation frame exceeds limit"));
        }
        Ok(())
    }
}
struct BoundedBody<B> {
    inner: B,
    budget: FrameBudget,
    failed: bool,
}
impl<B> BoundedBody<B> {
    #[cfg(test)]
    fn new(inner: B) -> Self {
        Self::with_limit(inner, MAX_EVENT_BYTES)
    }
    fn with_limit(inner: B, limit: usize) -> Self {
        Self {
            inner,
            budget: FrameBudget {
                limit,
                ..FrameBudget::default()
            },
            failed: false,
        }
    }
}
impl<B> Body for BoundedBody<B>
where
    B: Body<Data = Bytes> + Unpin,
    B::Error: std::error::Error + Send + Sync + 'static,
{
    type Data = Bytes;
    type Error = io::Error;
    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, io::Error>>> {
        if self.failed {
            return Poll::Ready(None);
        }
        let frame = match ready!(Pin::new(&mut self.inner).poll_frame(cx)) {
            Some(Ok(frame)) => frame,
            Some(Err(error)) => {
                self.failed = true;
                return Poll::Ready(Some(Err(io::Error::other(error))));
            }
            None => return Poll::Ready(None),
        };
        let bytes = match frame.into_data() {
            Ok(bytes) => bytes,
            Err(_) => {
                self.failed = true;
                return Poll::Ready(Some(Err(io::Error::other("unexpected event trailers"))));
            }
        };
        if let Err(error) = self.budget.observe(&bytes) {
            self.failed = true;
            return Poll::Ready(Some(Err(error)));
        }
        Poll::Ready(Some(Ok(Frame::data(bytes))))
    }
}

#[cfg(test)]
mod tests;
