//! Bounded HTTP/1 host over an authenticated private Unix endpoint.
use super::{
    Endpoint, Error, HOST, Info, MAX_BODY_BYTES, MAX_CONNECTIONS, MAX_REQUESTS, MAX_RESPONSE_BYTES,
    Reply, Request as NativeRequest,
    endpoint::{BoundEndpoint, EndpointOwnership, authenticate},
    io_error, wire,
};
use crate::{
    Client,
    client::adapter::{AdapterClient, Command, CommandResult, ErrorInfo, Grants, Query},
};
use bytes::Bytes;
use http::{Method, Request, Response, StatusCode, Version, header};
use http_body::Body;
use http_body_util::{BodyExt, Full, LengthLimitError, Limited, combinators::UnsyncBoxBody};
use hyper::{body::Incoming, server::conn::http1, service::service_fn};
use hyper_util::rt::{TokioIo, TokioTimer};
use std::{
    convert::Infallible,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    net::{UnixListener, UnixStream},
    sync::{OwnedSemaphorePermit, RwLock, Semaphore, TryAcquireError},
    task::{JoinHandle, JoinSet},
};
use tokio_util::sync::CancellationToken;

mod events;
mod runs;

const MAX_HEADERS: usize = 32;
const MAX_HEADER_BYTES: usize = 8 * 1024;
const READ_TIMEOUT: Duration = Duration::from_secs(15);
const WRITE_TIMEOUT: Duration = Duration::from_secs(5);
const CLOSE_TIMEOUT: Duration = Duration::from_secs(6);
type ResponseBody = UnsyncBoxBody<Bytes, Infallible>;
type Lease = Arc<OnceLock<OwnedSemaphorePermit>>;

/// An explicit native host with immutable adapter grants.
#[derive(Clone)]
pub struct Server {
    adapter: AdapterClient,
}
impl Server {
    /// Observation-only host; trusted callers explicitly grant mutations.
    pub fn new(client: Client) -> Self {
        Self::from_adapter(client.restricted(Grants {
            observe: true,
            ..Grants::default()
        }))
    }
    pub fn from_adapter(adapter: AdapterClient) -> Self {
        Self { adapter }
    }

    /// Publish the endpoint while holding its exclusive original lifetime lock.
    pub async fn serve(self, endpoint: Endpoint) -> Result<RunningServer, Error> {
        self.serve_bound(endpoint.bind().await?).await
    }

    /// Consume a reserved listener after revalidating its original named owners.
    pub async fn serve_bound(self, mut bound: BoundEndpoint) -> Result<RunningServer, Error> {
        let listener = bound.take_listener()?;
        let endpoint = bound.endpoint().clone();
        let ownership = bound.ownership();
        let info = wire::info(&Info::new(&self.adapter)?)?;
        if info.len() > MAX_RESPONSE_BYTES {
            return Err(Error::Protocol("response_too_large"));
        }
        let stop = CancellationToken::new();
        let host = Arc::new(Host {
            service_id: self.adapter.service_id().to_string(),
            adapter: self.adapter,
            info,
            closed: AtomicBool::new(false),
            dispatch: Mutex::new(()),
            workers: Arc::new(RwLock::new(())),
            requests: Arc::new(Semaphore::new(MAX_REQUESTS)),
            cancel_requests: Arc::new(Semaphore::new(1)),
            cancellations: Arc::new(runs::Cancellations::new()),
            stop: stop.clone(),
        });
        let task = tokio::spawn(serve(listener, bound, host, stop.clone()));
        Ok(RunningServer {
            _ownership: ownership,
            endpoint,
            stop,
            task: Some(task),
        })
    }
}

/// Owns native attachment admission independently of the original Service.
/// Drop requests cleanup; shutdown/waiting join the original IO/native scopes.
pub struct RunningServer {
    _ownership: EndpointOwnership,
    endpoint: Endpoint,
    stop: CancellationToken,
    task: Option<JoinHandle<Result<(), Error>>>,
}
impl RunningServer {
    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }
    /// Close admission while retaining endpoint ownership until this handle drops.
    pub fn request_shutdown(&self) {
        self.stop.cancel();
    }
    pub async fn shutdown(mut self) -> Result<(), Error> {
        self.request_shutdown();
        self.join().await
    }
    /// Cancellation-safe borrowed wait; endpoint ownership stays with this handle.
    pub async fn stopped(&mut self) -> Result<(), Error> {
        self.join().await
    }
    pub async fn waiting(mut self) -> Result<(), Error> {
        self.join().await
    }
    async fn join(&mut self) -> Result<(), Error> {
        let Some(task) = self.task.as_mut() else {
            return Ok(());
        };
        let result = task.await.map_err(Error::Join);
        self.task.take();
        result?
    }
}
impl Drop for RunningServer {
    fn drop(&mut self) {
        self.stop.cancel();
    }
}

struct Host {
    adapter: AdapterClient,
    service_id: String,
    info: Vec<u8>,
    closed: AtomicBool,
    dispatch: Mutex<()>,
    // Read guards belong to blocking native scopes, even after HTTP cancellation.
    workers: Arc<RwLock<()>>,
    requests: Arc<Semaphore>,
    // Only /runs/cancel may borrow this extra permit when shared admission is full.
    // Its lease still lasts through the final socket write under MAX_CONNECTIONS.
    cancel_requests: Arc<Semaphore>,
    cancellations: Arc<runs::Cancellations>,
    stop: CancellationToken,
}

async fn serve(
    listener: UnixListener,
    mut bound: BoundEndpoint,
    host: Arc<Host>,
    stop: CancellationToken,
) -> Result<(), Error> {
    let mut connections = JoinSet::new();
    let mut result = loop {
        tokio::select! {
            biased;
            _ = stop.cancelled() => break Ok(()),
            joined = connections.join_next(), if !connections.is_empty() => {
                if let Some(Err(error)) = joined { break Err(Error::Join(error)); }
            }
            accepted = listener.accept(), if connections.len() < MAX_CONNECTIONS => {
                match accepted {
                    Ok((socket, _)) => { connections.spawn(connection(socket, host.clone(), stop.clone())); }
                    Err(error) => break Err(io_error(error)),
                }
            }
        }
    };
    host.closed.store(true, Ordering::Release);
    host.requests.close();
    host.cancel_requests.close();
    host.cancellations.close();
    stop.cancel();
    drop(listener);
    while let Some(joined) = connections.join_next().await {
        if let Err(error) = joined
            && result.is_ok()
        {
            result = Err(Error::Join(error));
        }
    }
    // A cancelled HTTP future never cancels or detaches accepted native dispatch.
    let _joined = host.workers.write().await;
    let cleanup = bound.cleanup();
    result.and(cleanup)
}

async fn connection(socket: UnixStream, host: Arc<Host>, stop: CancellationToken) {
    // Peer credentials precede HTTP parsing, body collection and native dispatch.
    if authenticate(&socket).is_err() {
        return;
    }
    let lease = Arc::new(OnceLock::new());
    let service_lease = lease.clone();
    let service = service_fn(move |request| {
        let host = host.clone();
        let lease = service_lease.clone();
        async move { Ok::<_, Infallible>(handle(host, lease, request).await) }
    });
    let socket = crate::transport::BoundedIo::new(socket, WRITE_TIMEOUT, ());
    let mut builder = http1::Builder::new();
    builder
        .timer(TokioTimer::new())
        .header_read_timeout(READ_TIMEOUT)
        .max_headers(MAX_HEADERS)
        .max_buf_size(MAX_HEADER_BYTES)
        .keep_alive(false);
    let connection = builder.serve_connection(TokioIo::new(socket), service);
    tokio::pin!(connection);
    tokio::select! {
        biased;
        _ = stop.cancelled() => {
            connection.as_mut().graceful_shutdown();
            let _ = tokio::time::timeout(CLOSE_TIMEOUT, connection).await;
        }
        _ = &mut connection => {}
    }
    // The request lease outlives the final socket write/close, not just body polls.
    drop(lease);
}

async fn handle(
    host: Arc<Host>,
    lease: Lease,
    request: Request<Incoming>,
) -> Response<ResponseBody> {
    if request.version() != Version::HTTP_11 {
        return refusal(505, "unsupported_http_version", "HTTP/1.1 is required");
    }
    let mut hosts = request.headers().get_all(header::HOST).iter();
    if hosts
        .next()
        .is_none_or(|value| value.as_bytes() != HOST.as_bytes())
        || hosts.next().is_some()
        || request.headers().contains_key(header::ORIGIN)
    {
        return refusal(403, "forbidden_host_or_origin", "Forbidden host or origin");
    }
    if request.uri().authority().is_some() || request.uri().scheme().is_some() {
        return refusal(404, "unknown_route", "Unknown native route");
    }
    let path = request.uri().path();
    let info = path == "/zg/v1/info";
    let query = path == "/zg/v1/queries";
    let command = path == "/zg/v1/commands";
    let events = path == "/zg/v1/events";
    let run = path == "/zg/v1/runs";
    let run_start = path == "/zg/v1/runs/start";
    let run_cancel = path == "/zg/v1/runs/cancel";
    if (!info && !query && !command && !events && !run && !run_start && !run_cancel)
        || (!events && request.uri().query().is_some())
    {
        return refusal(404, "unknown_route", "Unknown native route");
    }
    if (run || run_start || run_cancel) && request.headers().contains_key("last-event-id") {
        return refusal(
            400,
            "unsupported_run_headers",
            "Foreground runs cannot resume",
        );
    }
    let get = info || events;
    if (get && request.method() != Method::GET) || (!get && request.method() != Method::POST) {
        let mut response = refusal(405, "unsupported_method", "Unsupported native method");
        response.headers_mut().insert(
            header::ALLOW,
            http::HeaderValue::from_static(if get { "GET" } else { "POST" }),
        );
        return response;
    }
    if request
        .headers()
        .keys()
        .any(|name| request.headers().get_all(name).iter().count() != 1)
        || ["expect", "trailer", "upgrade", "proxy-connection"]
            .iter()
            .any(|name| request.headers().contains_key(*name))
        || request
            .headers()
            .get(header::CONNECTION)
            .is_some_and(|value| !value.as_bytes().eq_ignore_ascii_case(b"close"))
    {
        return refusal(
            400,
            "ambiguous_headers",
            "Unsupported or ambiguous HTTP headers",
        );
    }
    if host.closed.load(Ordering::Acquire) {
        return refusal(503, "host_closed", "Native host is closing");
    }
    let Ok(permit) = request_permit(&host.requests, run_cancel.then_some(&host.cancel_requests))
    else {
        return refusal(429, "request_capacity", "Native request capacity reached");
    };
    if lease.set(permit).is_err() {
        return refusal(
            400,
            "multiple_requests",
            "One request per connection is required",
        );
    }
    if events {
        return events::open(host, lease, request).await;
    }
    if info {
        if request.body().size_hint().upper() != Some(0) {
            return refusal(400, "unexpected_body", "Info requests have no body");
        }
        return response(StatusCode::OK, host.info.clone());
    }
    if !request
        .headers()
        .get(header::CONTENT_TYPE)
        .is_some_and(|value| {
            value.to_str().ok().is_some_and(|value| {
                value
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .eq_ignore_ascii_case("application/json")
            })
        })
    {
        return refusal(
            415,
            "unsupported_media_type",
            "Native requests require application/json",
        );
    }
    if request.body().size_hint().lower() > MAX_BODY_BYTES as u64 {
        return refusal(413, "request_too_large", "Native request exceeds limit");
    }
    let body = match tokio::time::timeout(
        READ_TIMEOUT,
        Limited::new(request.into_body(), MAX_BODY_BYTES).collect(),
    )
    .await
    {
        Ok(Ok(body)) => body.to_bytes(),
        Ok(Err(error)) if error.is::<LengthLimitError>() => {
            return refusal(413, "request_too_large", "Native request exceeds limit");
        }
        Ok(Err(_)) => return refusal(400, "invalid_body", "Could not read native request body"),
        Err(_) => return refusal(408, "request_timeout", "Native request body timed out"),
    };
    let request: NativeRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(_) => return refusal(400, "invalid_request", "Invalid native request envelope"),
    };
    if request.context.service_id != host.service_id {
        return refusal(
            409,
            "stale_service_context",
            "Native Service context is stale",
        );
    }
    if request
        .context
        .grants
        .is_some_and(|grants| grants != host.adapter.grants())
        || ((run_start || run_cancel) && request.context.grants.is_none())
    {
        return refusal(
            409,
            "stale_grant_context",
            "Native grant context changed; reconnect explicitly",
        );
    }
    if run {
        return runs::open(host, lease, request.request).await;
    }
    if run_start {
        return runs::start(host, lease, request.request).await;
    }
    if run_cancel {
        return runs::cancel(host, lease, request.request).await;
    }
    let request = if query {
        wire::decode_query(request.request).map(Dispatch::Query)
    } else {
        wire::decode_command(request.request).map(Dispatch::Command)
    };
    let request = match request {
        Ok(request) => request,
        Err(Error::Remote(error)) => return native_error(error),
        Err(_) => return refusal(400, "invalid_request", "Invalid native request"),
    };
    let dispatched = native_scope(host, lease, move |adapter| match request {
        Dispatch::Query(query) => adapter
            .query(query)
            .map(|result| native_result(StatusCode::OK, result)),
        Dispatch::Command(command) => adapter.command(command).map(|result| {
            let status = if matches!(result, CommandResult::Accepted(_)) {
                StatusCode::ACCEPTED
            } else {
                StatusCode::OK
            };
            native_result(status, result)
        }),
    })
    .await;
    match dispatched {
        Ok(response) => response,
        Err(error) => native_error(error),
    }
}

// A cancel request uses ordinary capacity first. The extra bounded lane cannot
// admit any other route, nor reopen admission after shared requests are closed.
fn request_permit(
    requests: &Arc<Semaphore>,
    cancel_lane: Option<&Arc<Semaphore>>,
) -> Result<OwnedSemaphorePermit, TryAcquireError> {
    match (requests.clone().try_acquire_owned(), cancel_lane) {
        (Err(TryAcquireError::NoPermits), Some(lane)) => lane.clone().try_acquire_owned(),
        (result, _) => result,
    }
}

// Every blocking scope owns its native-worker guard and request lease even when
// the HTTP future is cancelled. Host shutdown joins these guards after IO ends.
async fn native_scope<T, F>(host: Arc<Host>, lease: Lease, dispatch: F) -> Result<T, ErrorInfo>
where
    T: Send + 'static,
    F: FnOnce(&AdapterClient) -> Result<T, ErrorInfo> + Send + 'static,
{
    let worker = host.workers.clone().read_owned().await;
    tokio::task::spawn_blocking(move || {
        let _worker = worker;
        let _lease = lease;
        let Ok(_serialized) = host.dispatch.lock() else {
            return Err(local_error(
                500,
                "dispatch_failed",
                "Native dispatch is unavailable",
            ));
        };
        if host.closed.load(Ordering::Acquire) {
            return Err(local_error(503, "host_closed", "Native host is closing"));
        }
        dispatch(&host.adapter)
    })
    .await
    .unwrap_or_else(|_| {
        Err(local_error(
            500,
            "dispatch_failed",
            "Native dispatch failed",
        ))
    })
}

enum Dispatch {
    Query(Query),
    Command(Command),
}
fn native_result<T: serde::Serialize>(status: StatusCode, result: T) -> Response<ResponseBody> {
    match wire::response(&Reply {
        result: Some(result),
        error: None,
    }) {
        Ok(bytes) if bytes.len() <= MAX_RESPONSE_BYTES => response(status, bytes),
        _ => refusal(500, "response_too_large", "Native response exceeds limit"),
    }
}
fn native_error(error: ErrorInfo) -> Response<ResponseBody> {
    let status = StatusCode::from_u16(error.status)
        .ok()
        .filter(|status| status.is_client_error() || status.is_server_error())
        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    match wire::response(&Reply::<serde_json::Value> {
        result: None,
        error: Some(error),
    }) {
        Ok(bytes) if bytes.len() <= MAX_RESPONSE_BYTES => response(status, bytes),
        _ => refusal(500, "response_too_large", "Native response exceeds limit"),
    }
}
fn local_error(status: u16, code: &'static str, message: &'static str) -> ErrorInfo {
    ErrorInfo {
        status,
        code: code.into(),
        message: message.into(),
        operation: None,
        requested_bytes: None,
        available_bytes: None,
        private_detail: None,
    }
}
fn refusal(status: u16, code: &'static str, message: &'static str) -> Response<ResponseBody> {
    let error = local_error(status, code, message);
    // These fixed small fields have no integer precision or serialization failure.
    let bytes = serde_json::to_vec(&Reply::<serde_json::Value> {
        result: None,
        error: Some(error),
    })
    .expect("fixed native refusal");
    response(
        StatusCode::from_u16(status).expect("fixed native status"),
        bytes,
    )
}
fn response(status: StatusCode, bytes: Vec<u8>) -> Response<ResponseBody> {
    let mut response = Response::new(Full::new(Bytes::from(bytes)).boxed_unsync());
    *response.status_mut() = status;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancel_lane_cannot_reopen_closed_shared_admission() {
        let requests = Arc::new(Semaphore::new(0));
        let lane = Arc::new(Semaphore::new(1));
        requests.close();
        assert!(matches!(
            request_permit(&requests, Some(&lane)),
            Err(TryAcquireError::Closed)
        ));
        assert_eq!(lane.available_permits(), 1);
    }
}
