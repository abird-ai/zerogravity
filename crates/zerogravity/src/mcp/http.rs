//! Authenticated local HTTP/1 hosting; rmcp owns MCP framing and dispatch.
use super::{
    Error, Handler, MAX_FRAME_BYTES, MAX_IN_FLIGHT_REQUESTS, MAX_OUTPUT_FRAME_BYTES, Server,
    finish,
    transport::{BoundedWrite, State},
};
use crate::client::{ControlClient, adapter::Capabilities};
use bytes::Bytes;
use http::{Method, Request, Response, StatusCode, header};
use http_body::{Body, Frame, SizeHint};
use http_body_util::{BodyExt, Full, LengthLimitError, Limited, combinators::BoxBody};
use hyper::{body::Incoming, server::conn::http1, service::service_fn};
use hyper_util::rt::{TokioIo, TokioTimer};
use rmcp::{
    model::Tool,
    transport::streamable_http_server::{
        StreamableHttpServerConfig, StreamableHttpService, session::never::NeverSessionManager,
    },
};
use std::{
    convert::Infallible,
    fmt, io,
    net::SocketAddr,
    pin::Pin,
    sync::{Arc, atomic::Ordering},
    task::{Context, Poll},
    time::Duration,
};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::{OwnedRwLockReadGuard, OwnedSemaphorePermit, RwLock, Semaphore},
    task::{JoinHandle, JoinSet},
};
use tokio_util::sync::CancellationToken;

/// Maximum simultaneously accepted HTTP connections, including header reads.
pub const MAX_HTTP_CONNECTIONS: usize = 32;
const MAX_HTTP_HEADERS: usize = 32;
const MAX_HTTP_BUFFER_BYTES: usize = 8 * 1024;
const READ_TIMEOUT: Duration = Duration::from_secs(15);
const CLOSE_TIMEOUT: Duration = Duration::from_secs(6);
const MAX_BEARER_BYTES: usize = 1024;

/// One preconfigured local bearer credential; native grants remain on [`Server`].
///
/// The token must be 1–1024 ASCII bytes using RFC 6750's `b64token` grammar.
/// Supply it separately to trusted local clients. This host rejects browser
/// Origins and supplies no OAuth, remote TLS, session or replay service.
#[derive(Clone)]
pub struct HttpConfig {
    bearer: Arc<str>,
}
impl HttpConfig {
    pub fn new(bearer: impl Into<String>) -> Result<Self, Error> {
        let bearer = bearer.into();
        let mut padding = false;
        let valid = !bearer.is_empty()
            && bearer.len() <= MAX_BEARER_BYTES
            && !bearer.starts_with('=')
            && bearer.bytes().all(|byte| {
                if byte == b'=' {
                    padding = true;
                    true
                } else {
                    !padding
                        && (byte.is_ascii_alphanumeric()
                            || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'+' | b'/'))
                }
            });
        if !valid {
            return Err(Error::Protocol("invalid_http_bearer"));
        }
        Ok(Self {
            bearer: bearer.into(),
        })
    }
}
impl fmt::Debug for HttpConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HttpConfig")
            .field("bearer", &"[REDACTED]")
            .finish()
    }
}

impl Server {
    /// Host `/mcp` on a caller-bound loopback listener using fixed native grants.
    ///
    /// Only the listener's exact numeric `Host` authority is accepted. Each
    /// connection carries one request; GET/DELETE and every present Origin are
    /// rejected. Ordinary responses use JSON; subscriptions use rmcp's SSE.
    /// Sixteen requests may retain bodies or protocol workers simultaneously.
    /// Header/body reads have 15-second deadlines and stalled writes five seconds;
    /// an idle valid subscription has no lifetime deadline.
    pub async fn serve_http(
        self,
        listener: TcpListener,
        config: HttpConfig,
    ) -> Result<RunningHttpServer, Error> {
        let local_addr = listener.local_addr().map_err(io_error)?;
        if !local_addr.ip().is_loopback() {
            return Err(Error::Protocol("http_listener_not_loopback"));
        }
        let stop = CancellationToken::new();
        let sdk_config = StreamableHttpServerConfig::default()
            .with_legacy_session_mode(false)
            .with_json_response(true)
            .with_stateless_protocol_metadata_required(true)
            .with_max_request_body_bytes(MAX_FRAME_BYTES)
            .with_allowed_hosts([local_addr.to_string()])
            .enforce_origin_validation()
            .with_sse_retry(None)
            .with_cancellation_token(stop.clone());
        let capabilities = self.capabilities().await?;
        let host = Arc::new(Host {
            catalogue: super::tools(self.adapter.grants(), &capabilities),
            capabilities,
            adapter: self.adapter,
            state: Arc::new(State::default()),
            dispatch: Arc::new(RwLock::new(())),
            workers: Arc::new(RwLock::new(())),
            requests: Arc::new(Semaphore::new(MAX_IN_FLIGHT_REQUESTS)),
            authority: local_addr.to_string(),
            config,
            sdk_config,
        });
        let task = tokio::spawn(serve(listener, host, stop.clone()));
        Ok(RunningHttpServer {
            local_addr,
            stop,
            task: Some(task),
        })
    }
}

/// One HTTP adapter owner, independent of the original Service and accepted work.
pub struct RunningHttpServer {
    local_addr: SocketAddr,
    stop: CancellationToken,
    task: Option<JoinHandle<Result<(), Error>>>,
}
impl RunningHttpServer {
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }
    /// Close HTTP admission and join connections, protocol workers and native scopes.
    pub async fn shutdown(mut self) -> Result<(), Error> {
        self.stop.cancel();
        self.join().await
    }
    /// Wait for host closure and join its original protocol/native scopes.
    pub async fn waiting(mut self) -> Result<(), Error> {
        self.join().await
    }
    async fn join(&mut self) -> Result<(), Error> {
        self.task
            .take()
            .expect("running HTTP adapter")
            .await
            .map_err(Error::Join)?
    }
}
impl Drop for RunningHttpServer {
    fn drop(&mut self) {
        self.stop.cancel();
    }
}

struct Host {
    adapter: ControlClient,
    capabilities: Capabilities,
    catalogue: Vec<Tool>,
    state: Arc<State>,
    dispatch: Arc<RwLock<()>>,
    workers: Arc<RwLock<()>>,
    requests: Arc<Semaphore>,
    authority: String,
    config: HttpConfig,
    sdk_config: StreamableHttpServerConfig,
}

// rmcp owns detached protocol/request tasks. The final Handler drop proves that
// all their native scopes ended; the lease also bounds disconnect churn.
pub(super) struct HandlerScope {
    _worker: OwnedRwLockReadGuard<()>,
    _request: Arc<OwnedSemaphorePermit>,
}

async fn serve(
    listener: TcpListener,
    host: Arc<Host>,
    stop: CancellationToken,
) -> Result<(), Error> {
    let mut connections = JoinSet::new();
    let result = loop {
        tokio::select! {
            biased;
            _ = stop.cancelled() => break Ok(()),
            joined = connections.join_next(), if !connections.is_empty() => {
                if let Some(Err(error)) = joined {
                    break Err(Error::Join(error));
                }
            }
            accepted = listener.accept(), if connections.len() < MAX_HTTP_CONNECTIONS => {
                match accepted {
                    Ok((socket, _)) => {
                        connections.spawn(connection(socket, host.clone(), stop.clone()));
                    }
                    Err(error) => break Err(io_error(error)),
                }
            }
        }
    };
    host.state.close();
    stop.cancel();
    drop(listener);
    let mut result = result;
    while let Some(joined) = connections.join_next().await {
        if let Err(error) = joined
            && result.is_ok()
        {
            result = Err(Error::Join(error));
        }
    }
    let result = finish(&host.state, &host.dispatch, result).await;
    let _joined = host.workers.write().await;
    result
}

async fn connection(socket: TcpStream, host: Arc<Host>, stop: CancellationToken) {
    let service = service_fn(move |request| {
        let host = host.clone();
        async move { Ok::<_, Infallible>(handle(host, request).await) }
    });
    // A peer IO failure belongs to its own transport, never the host-wide State.
    let socket = BoundedWrite::new(socket, Duration::from_secs(5), Arc::new(State::default()));
    let mut builder = http1::Builder::new();
    builder
        .timer(TokioTimer::new())
        .header_read_timeout(READ_TIMEOUT)
        .max_headers(MAX_HTTP_HEADERS)
        .max_buf_size(MAX_HTTP_BUFFER_BYTES)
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
}

async fn handle(host: Arc<Host>, mut request: Request<Incoming>) -> Response<ResponseBody> {
    // Authenticate before collecting a body or constructing any native handler.
    let mut authorization = request.headers().get_all(header::AUTHORIZATION).iter();
    let authenticated = authorization.next().is_some_and(|value| {
        let value = value.as_bytes();
        let Some(separator) = value.iter().position(|byte| *byte == b' ') else {
            return false;
        };
        let (scheme, credential) = value.split_at(separator);
        let first = credential
            .iter()
            .position(|byte| *byte != b' ')
            .unwrap_or(credential.len());
        scheme.eq_ignore_ascii_case(b"Bearer")
            && constant_time_equal(&credential[first..], host.config.bearer.as_bytes())
    }) && authorization.next().is_none();
    if !authenticated {
        let mut response = refusal(StatusCode::UNAUTHORIZED, "Unauthorized");
        response.headers_mut().insert(
            header::WWW_AUTHENTICATE,
            http::HeaderValue::from_static("Bearer"),
        );
        return response;
    }
    request.headers_mut().remove(header::AUTHORIZATION);
    let mut hosts = request.headers().get_all(header::HOST).iter();
    if hosts
        .next()
        .is_none_or(|value| value.as_bytes() != host.authority.as_bytes())
        || hosts.next().is_some()
        || request.headers().contains_key(header::ORIGIN)
    {
        return refusal(StatusCode::FORBIDDEN, "Forbidden host or origin");
    }
    if request.uri().path() != "/mcp"
        || request.uri().query().is_some()
        || request.uri().authority().is_some()
        || request.uri().scheme().is_some()
    {
        return refusal(StatusCode::NOT_FOUND, "Not Found");
    }
    if request.headers().contains_key("mcp-session-id")
        || request.headers().contains_key("last-event-id")
        || request
            .headers()
            .get_all("mcp-protocol-version")
            .iter()
            .count()
            > 1
        || request.headers().get_all("mcp-method").iter().count() > 1
        || request.headers().get_all("mcp-name").iter().count() > 1
    {
        return refusal(
            StatusCode::BAD_REQUEST,
            "Unsupported or ambiguous MCP headers",
        );
    }
    if request.method() != Method::POST {
        let mut response = refusal(StatusCode::METHOD_NOT_ALLOWED, "Method Not Allowed");
        response
            .headers_mut()
            .insert(header::ALLOW, http::HeaderValue::from_static("POST"));
        return response;
    }
    if host.state.closed.load(Ordering::Acquire) {
        return refusal(StatusCode::SERVICE_UNAVAILABLE, "HTTP adapter is closed");
    }
    let Ok(permit) = host.requests.clone().try_acquire_owned() else {
        return refusal(
            StatusCode::TOO_MANY_REQUESTS,
            "MCP request capacity reached",
        );
    };
    let lease = Arc::new(permit);
    let (parts, body) = request.into_parts();
    if body.size_hint().lower() > MAX_FRAME_BYTES as u64 {
        return refusal(
            StatusCode::PAYLOAD_TOO_LARGE,
            "MCP request body exceeds limit",
        );
    }
    let body =
        match tokio::time::timeout(READ_TIMEOUT, Limited::new(body, MAX_FRAME_BYTES).collect())
            .await
        {
            Ok(Ok(body)) => body.to_bytes(),
            Ok(Err(error)) if error.is::<LengthLimitError>() => {
                return refusal(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "MCP request body exceeds limit",
                );
            }
            Ok(Err(_)) => {
                return refusal(StatusCode::BAD_REQUEST, "Could not read MCP request body");
            }
            Err(_) => return refusal(StatusCode::REQUEST_TIMEOUT, "MCP request body timed out"),
        };
    let factory_host = host.clone();
    let factory_lease = lease.clone();
    // A fresh stateless SDK host shares the immutable grants and global scopes.
    // NeverSessionManager has neither sessions nor an EventStore.
    let sdk = StreamableHttpService::new(
        move || {
            if factory_host.state.closed.load(Ordering::Acquire) {
                return Err(io::Error::other("HTTP adapter is closed"));
            }
            let worker = factory_host
                .workers
                .clone()
                .try_read_owned()
                .map_err(|_| io::Error::other("HTTP adapter is closing"))?;
            Ok(Handler {
                adapter: factory_host.adapter.clone(),
                tools: factory_host.catalogue.clone(),
                capabilities: factory_host.capabilities.clone(),
                state: factory_host.state.clone(),
                dispatch: factory_host.dispatch.clone(),
                _http_scope: Some(HandlerScope {
                    _worker: worker,
                    _request: factory_lease.clone(),
                }),
            })
        },
        Arc::new(NeverSessionManager::default()),
        host.sdk_config.clone(),
    );
    let mut response = sdk
        .handle(Request::from_parts(parts, Full::new(body)))
        .await;
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        http::HeaderValue::from_static("no-store"),
    );
    response.map(|body| ResponseBody::new(body, Some(lease)))
}

// Length is public protocol overhead; compare every expected credential byte.
fn constant_time_equal(actual: &[u8], expected: &[u8]) -> bool {
    let mut difference = actual.len() ^ expected.len();
    for (index, expected) in expected.iter().enumerate() {
        difference |= usize::from(actual.get(index).copied().unwrap_or(0) ^ expected);
    }
    difference == 0
}

fn refusal(status: StatusCode, message: &'static str) -> Response<ResponseBody> {
    let mut response = Response::new(ResponseBody::new(
        Full::new(Bytes::from_static(message.as_bytes())).boxed(),
        None,
    ));
    *response.status_mut() = status;
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        http::HeaderValue::from_static("no-store"),
    );
    response
}

struct ResponseBody {
    inner: Option<BoxBody<Bytes, Infallible>>,
    lease: Option<Arc<OwnedSemaphorePermit>>,
}
impl ResponseBody {
    fn new(body: BoxBody<Bytes, Infallible>, lease: Option<Arc<OwnedSemaphorePermit>>) -> Self {
        Self {
            inner: Some(body),
            lease,
        }
    }
    fn close(&mut self) {
        self.inner = None;
        self.lease = None;
    }
}
impl Body for ResponseBody {
    type Data = Bytes;
    type Error = io::Error;
    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, io::Error>>> {
        let Some(inner) = &mut self.inner else {
            return Poll::Ready(None);
        };
        match Pin::new(inner).poll_frame(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(None) => {
                self.close();
                Poll::Ready(None)
            }
            Poll::Ready(Some(Ok(frame))) => {
                // rmcp emits one JSON body or complete SSE event per data frame.
                if frame
                    .data_ref()
                    .is_some_and(|data| data.len() > MAX_OUTPUT_FRAME_BYTES)
                {
                    self.close();
                    return Poll::Ready(Some(Err(io::Error::other(
                        "MCP output frame exceeds limit",
                    ))));
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(Some(Err(error))) => match error {},
        }
    }
    fn is_end_stream(&self) -> bool {
        self.inner.as_ref().is_none_or(Body::is_end_stream)
    }
    fn size_hint(&self) -> SizeHint {
        self.inner
            .as_ref()
            .map_or_else(|| SizeHint::with_exact(0), Body::size_hint)
    }
}

fn io_error(error: io::Error) -> Error {
    Error::Io {
        kind: error.kind(),
        message: error.to_string(),
    }
}
