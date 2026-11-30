//! Optional SDK-hosted MCP projection of the restricted native Service API.
//!
//! The host supplies a Tokio runtime; the application owns the [`crate::Service`]
//! lifetime. [`Server::from_control`] also hosts an authenticated attached
//! [`ControlClient`], without owning or constructing its remote Service.
//! [`Server::new`] grants observation only. To authorize mutations, construct an
//! [`AdapterClient`] through [`Client::restricted`](crate::Client::restricted) or
//! [`Client::restricted_scoped`](crate::Client::restricted_scoped), then use
//! [`Server::from_adapter`]. Request arguments cannot change those grants.
//!
//! Three tools project existing native types: `capabilities` takes `{}`, `query`
//! takes a tagged [`Query`], and `command` takes a tagged
//! [`Command`](crate::client::adapter::Command). Discovery
//! is deterministic and filters tools/schema variants by the fixed grants.
//! Service-bound `zg://` resources project the same native queries with fixed
//! catalogues and typed reference templates. Discovery intersects fixed grants,
//! native host capabilities and locally available DTOs. Portable reads do not need
//! local execution features; reading a URI rechecks native permissions, redaction
//! and retention.
//! JSON resources preserve the same tagged query result and exact integers.
//! With observation authority, `subscriptions/listen` accepts only the canonical
//! `control-observations` resource. URI-only hints coalesce original native control
//! invalidations; keep a native cursor and resnapshot on native observation gaps.
//! Each listen sends an initial hint after acknowledgment, then polls at 100 ms.
//! These hints are not a complete activity stream or resource-counter updates.
//! Tool results preserve native tagged outcomes; domain failures return
//! `{"error": ErrorInfo}` with `isError: true`. Resource failures carry bounded
//! native `ErrorInfo` in JSON-RPC error data. Invalid arguments and unknown
//! tool names are JSON-RPC errors. Full-width unsigned IDs use decimal strings;
//! bounded input sizes and indices remain JSON numbers as specified by schemas.
//!
//! ```no_run
//! # async fn host() -> Result<(), Box<dyn std::error::Error>> {
//! let service = zerogravity::Service::embedded().await?;
//! let result = zerogravity::mcp::Server::new(service.client())
//!     .serve_stdio().await;
//! service.shutdown().await?;
//! result?;
//! # Ok(()) }
//! ```
//!
//! [`Server::serve`] accepts host-owned asynchronous byte streams. It returns
//! after discovery and the first ordinary request with current protocol metadata.
//! [`RunningServer::shutdown`]
//! closes the adapter and joins its protocol worker/native dispatch scopes;
//! [`RunningServer::waiting`] joins on peer EOF. Dropping the handle requests
//! asynchronous adapter cleanup; use either method for joined cleanup. Neither
//! closes the Service nor cancels accepted native work. Explicit native operation
//! cancellation is a separate command; keyed operations retain native replay.
//!
//! The supported MCP revision is 2026-07-28; rmcp handles discovery, per-request
//! version/capability validation and framing. Legacy compatibility is disabled.
//!
//! Byte-stream input frames, arguments, structured results and concurrent requests
//! have the public limits below. Oversized frames, duplicate IDs and excess concurrent
//! requests close the adapter. Capacity is released after a response is sent.
//! Cancelled requests without a response retain their slot and cannot reuse their
//! ID until connection closure; reconnecting clears those slots. Oversized tool
//! results return a bounded domain error. A stalled write has a five-second
//! deadline. Successful requests have no session byte or request-count lifetime
//! limit. stdout is reserved for MCP with stdio.
//!
//! Bounded runs and management commands reuse the original Service owners and
//! retained operation results. Result text requires the private-detail grant.
//! Optional `mcp-http` adds `Server::serve_http` on a caller-bound loopback
//! listener. `HttpConfig` fixes one private bearer credential; the native grants
//! remain immutable. Browser Origins, sessions and replay are rejected. Joined
//! HTTP shutdown drains the adapter without closing the original Service.
//! No OAuth service, MCP Tasks or additional scheduler/store is supplied.

#[cfg(feature = "mcp-http")]
mod http;
#[cfg(feature = "mcp-http")]
pub use http::{HttpConfig, MAX_HTTP_CONNECTIONS, RunningHttpServer};

mod resources;
mod schema;
mod subscriptions;
mod transport;

use crate::Client;
use crate::client::{
    ControlClient, ControlError,
    adapter::{
        AdapterClient, Capabilities, Command, CommandResult, ErrorInfo, Grants, Query, QueryResult,
    },
};
use rmcp::{
    ErrorData, RoleServer, ServerHandler, ServiceExt,
    model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, ErrorCode, Implementation,
        ListResourceTemplatesResult, ListResourcesResult, ListToolsResult, PaginatedRequestParams,
        ProtocolVersion, ReadResourceRequestParams, ReadResourceResponse, ServerCapabilities,
        ServerConfig, SubscriptionFilter, Tool, ToolAnnotations,
    },
    service::{RequestContext, RunningService, ServerInitializeError, SubscriptionContext},
};
use serde::Serialize;
use std::{
    borrow::Cow,
    fmt, io,
    sync::{Arc, atomic::Ordering},
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncWrite},
    sync::{RwLock, RwLockReadGuard},
};
use tokio_util::sync::CancellationToken;
use transport::{BoundedTransport, State};

/// Serialized tool arguments, matching the native authoring envelope.
pub const MAX_ARGUMENT_BYTES: usize = 4 * 1024 * 1024;
/// One input JSON-RPC line, including bounded metadata overhead.
pub const MAX_FRAME_BYTES: usize = MAX_ARGUMENT_BYTES + 64 * 1024;
/// Serialized native tool/resource result before its envelope or text fallback.
pub const MAX_RESULT_BYTES: usize = 4 * 1024 * 1024;
/// One canonical Service-bound resource URI, including its namespace and reference.
pub const MAX_RESOURCE_URI_BYTES: usize = 256;
/// Structured result plus escaped text fallback and protocol overhead.
pub const MAX_OUTPUT_FRAME_BYTES: usize = 3 * MAX_RESULT_BYTES + 64 * 1024;
/// Maximum outstanding protocol requests across one adapter host.
pub const MAX_IN_FLIGHT_REQUESTS: usize = 16;
/// Raw resource URI entries per listen filter, before SDK intersection.
pub const MAX_SUBSCRIPTION_RESOURCES: usize = 1;
const INITIALIZATION_TIMEOUT: Duration = Duration::from_secs(15);

/// Adapter hosting failures; native tool failures remain structured results.
#[derive(Debug)]
pub enum Error {
    Initialize(Box<ServerInitializeError>),
    Join(tokio::task::JoinError),
    /// Stable local host failure code, e.g. `input_frame_too_large`.
    Protocol(&'static str),
    Io {
        kind: io::ErrorKind,
        message: String,
    },
}
impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Initialize(error) => write!(formatter, "MCP negotiation failed: {error}"),
            Self::Join(error) => write!(formatter, "MCP host worker failed: {error}"),
            Self::Protocol(code) => write!(formatter, "MCP host: {code}"),
            Self::Io { message, .. } => write!(formatter, "MCP transport: {message}"),
        }
    }
}
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Initialize(error) => Some(error.as_ref()),
            Self::Join(error) => Some(error),
            _ => None,
        }
    }
}

/// A thin host over a fixed restricted native Client.
#[derive(Clone)]
pub struct Server {
    adapter: ControlClient,
}
impl Server {
    /// Observation-only host; mutation/private-detail grants require an explicit view.
    pub fn new(client: Client) -> Self {
        Self::from_adapter(client.restricted(Grants {
            observe: true,
            ..Grants::default()
        }))
    }
    pub fn from_adapter(adapter: AdapterClient) -> Self {
        Self::from_control(adapter.into())
    }
    /// Host a direct or attached native control view without owning its Service.
    pub fn from_control(adapter: ControlClient) -> Self {
        Self { adapter }
    }
    async fn capabilities(&self) -> Result<Capabilities, Error> {
        match self.adapter.remote_capabilities() {
            Some(capabilities) => Ok(capabilities.clone()),
            None => self
                .adapter
                .capabilities()
                .await
                .map_err(|_| Error::Protocol("native_capabilities_unavailable")),
        }
    }
    #[cfg(test)]
    async fn tool_catalogue(&self) -> Result<Vec<Tool>, Error> {
        Ok(tools(self.adapter.grants(), &self.capabilities().await?))
    }
    /// Negotiate and start one bounded standard MCP byte-stream connection.
    pub async fn serve<R, W>(self, read: R, write: W) -> Result<RunningServer, Error>
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let state = Arc::new(State::default());
        let dispatch = Arc::new(RwLock::new(()));
        let capabilities = self.capabilities().await?;
        let handler = Handler {
            tools: tools(self.adapter.grants(), &capabilities),
            capabilities,
            adapter: self.adapter,
            state: state.clone(),
            dispatch: dispatch.clone(),
            #[cfg(feature = "mcp-http")]
            _http_scope: None,
        };
        let transport = BoundedTransport::new(read, write, state.clone());
        let result = tokio::time::timeout(INITIALIZATION_TIMEOUT, handler.serve(transport)).await;
        let running = match result {
            Ok(Ok(running)) => running,
            Ok(Err(error)) => {
                let error = state
                    .take_error()
                    .unwrap_or_else(|| Error::Initialize(Box::new(error)));
                return finish(&state, &dispatch, Err(error)).await;
            }
            Err(_) => {
                return finish(
                    &state,
                    &dispatch,
                    Err(Error::Protocol("initialization_timeout")),
                )
                .await;
            }
        };
        Ok(RunningServer {
            running: Some(running),
            state,
            dispatch,
        })
    }
    /// Serve protocol-only stdin/stdout until the peer closes the connection.
    pub async fn serve_stdio(self) -> Result<(), Error> {
        self.serve(tokio::io::stdin(), tokio::io::stdout())
            .await?
            .waiting()
            .await
    }
}

/// One adapter connection, independent of Service/model/accepted-job lifetimes.
pub struct RunningServer {
    running: Option<RunningService<RoleServer, Handler>>,
    state: Arc<State>,
    dispatch: Arc<RwLock<()>>,
}
impl RunningServer {
    /// Wait for peer EOF and join the adapter, preserving service-owned work.
    pub async fn waiting(mut self) -> Result<(), Error> {
        let result = self
            .running
            .take()
            .expect("running adapter")
            .waiting()
            .await
            .map_err(Error::Join);
        finish(&self.state, &self.dispatch, result)
            .await
            .map(|_| ())
    }
    /// Close only this adapter and join its original protocol/native scopes.
    pub async fn shutdown(mut self) -> Result<(), Error> {
        self.state.close();
        let result = self
            .running
            .take()
            .expect("running adapter")
            .cancel()
            .await
            .map_err(Error::Join);
        finish(&self.state, &self.dispatch, result)
            .await
            .map(|_| ())
    }
}
impl Drop for RunningServer {
    fn drop(&mut self) {
        self.state.close();
    }
}
async fn finish<T>(
    state: &State,
    dispatch: &RwLock<()>,
    result: Result<T, Error>,
) -> Result<T, Error> {
    state.close();
    {
        let _joined = dispatch.write().await;
    }
    // rmcp detaches request handlers; drain their entire native listen scopes.
    let _joined = state.listeners.write().await;
    if let Some(error) = state.take_error() {
        return Err(error);
    }
    result
}

struct Handler {
    adapter: ControlClient,
    // One native snapshot drives all discovery, including direct hosts. Local
    // decoding support alone must never promise execution or configured storage.
    capabilities: Capabilities,
    tools: Vec<Tool>,
    state: Arc<State>,
    dispatch: Arc<RwLock<()>>,
    #[cfg(feature = "mcp-http")]
    _http_scope: Option<http::HandlerScope>,
}
fn tools(grants: Grants, capabilities: &Capabilities) -> Vec<Tool> {
    let mut tools = vec![
        Tool::new(
            "capabilities",
            "Inspect the native Service capabilities and this host's immutable grants.",
            serde_json::json!({"type":"object","additionalProperties":false})
                .as_object()
                .expect("object schema")
                .clone(),
        )
        .annotate(ToolAnnotations::new().read_only(true).open_world(false)),
    ];
    if grants.observe {
        tools.push(Tool::new("query", "Read supported native authoring, operation, resource and observation views. Use the tagged native query schema.", schema::query_for(grants, capabilities))
            .annotate(ToolAnnotations::new().read_only(true).open_world(false)));
    }
    let command = schema::command_for(grants, Some(capabilities));
    if !command.contains_key("not") {
        tools.push(Tool::new("command", "Submit an authorized native authoring, management, bounded inference or cancellation command. Accepted operations remain Service-owned. Inputs refer to the Service host.", command)
            .annotate(ToolAnnotations::new().read_only(false).open_world(grants.online_sources)));
    }
    tools
}
impl Handler {
    async fn admit(
        &self,
        cancelled: &CancellationToken,
    ) -> Result<RwLockReadGuard<'_, ()>, ErrorInfo> {
        let lease = tokio::select! {
            biased;
            _ = self.state.wait_closed() => return Err(closed()),
            _ = cancelled.cancelled() => return Err(closed()),
            lease = self.dispatch.read() => lease,
        };
        if self.state.closed.load(Ordering::Acquire) || cancelled.is_cancelled() {
            return Err(closed());
        }
        Ok(lease)
    }
    async fn scoped_query(
        &self,
        query: Query,
        cancelled: &CancellationToken,
    ) -> Result<QueryResult, ErrorInfo> {
        let _lease = self.admit(cancelled).await?;
        self.query(query, cancelled).await
    }
    async fn query(
        &self,
        query: Query,
        cancelled: &CancellationToken,
    ) -> Result<QueryResult, ErrorInfo> {
        tokio::select! {
            biased;
            _ = self.state.wait_closed() => Err(closed()),
            _ = cancelled.cancelled() => Err(closed()),
            result = self.adapter.query(query) => result.map_err(ControlError::into_info),
        }
    }
    async fn command(
        &self,
        command: Command,
        cancelled: &CancellationToken,
    ) -> Result<CommandResult, ErrorInfo> {
        // Ending this exchange never cancels work accepted by the native Service.
        tokio::select! {
            biased;
            _ = self.state.wait_closed() => Err(closed()),
            _ = cancelled.cancelled() => Err(closed()),
            result = self.adapter.command(command) => result.map_err(ControlError::into_info),
        }
    }
}
fn closed() -> ErrorInfo {
    host_error(503, "mcp_closed", "MCP request scope is closed")
}
impl ServerHandler for Handler {
    fn supported_protocol_versions(&self) -> Cow<'static, [ProtocolVersion]> {
        static SUPPORTED: [ProtocolVersion; 1] = [ProtocolVersion::V_2026_07_28];
        Cow::Borrowed(&SUPPORTED)
    }
    fn get_info(&self) -> ServerConfig {
        let capabilities = ServerCapabilities::builder()
            .enable_tools()
            .enable_resources();
        let capabilities = if self.adapter.grants().observe
            && schema::query_supported("observations", &self.capabilities)
        {
            capabilities.enable_resources_subscribe()
        } else {
            capabilities
        };
        ServerConfig::new(capabilities.build())
            .with_server_info(Implementation::new("zerogravity", env!("CARGO_PKG_VERSION")))
            .with_instructions("Native service IDs and full-width unsigned fields use decimal strings. Inspect capabilities before commands. The Service owns accepted operations; closing MCP does not cancel them.")
    }
    fn get_tool(&self, name: &str) -> Option<Tool> {
        self.tools.iter().find(|tool| tool.name == name).cloned()
    }
    fn accepted_subscription_filter(
        &self,
        requested: &SubscriptionFilter,
    ) -> Option<SubscriptionFilter> {
        Some(subscriptions::accepted(
            &self.adapter,
            &self.capabilities,
            requested,
        ))
    }
    async fn listen(&self, context: SubscriptionContext) -> Result<(), ErrorData> {
        subscriptions::listen(self, context).await
    }
    async fn list_tools(
        &self,
        request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        if request.is_some_and(|request| request.cursor.is_some()) {
            return Err(ErrorData::invalid_params(
                "This bounded tool catalogue has no continuation cursor",
                None,
            ));
        }
        Ok(ListToolsResult::with_all_items(self.tools.clone()))
    }
    async fn list_resources(
        &self,
        request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, ErrorData> {
        resource_cursor(request)?;
        Ok(ListResourcesResult::with_all_items(resources::list(
            &self.adapter,
            &self.capabilities,
        )))
    }
    async fn list_resource_templates(
        &self,
        request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourceTemplatesResult, ErrorData> {
        resource_cursor(request)?;
        Ok(ListResourceTemplatesResult::with_all_items(
            resources::templates(&self.adapter, &self.capabilities),
        ))
    }
    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, ErrorData> {
        let _scope = self.admit(&context.ct).await.map_err(resources::error)?;
        resources::read(self, &request.uri, &context.ct).await
    }
    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let _scope = match self.admit(&context.ct).await {
            Ok(scope) => scope,
            Err(error) => return domain_error(error),
        };
        let arguments = request.arguments.unwrap_or_default();
        if !transport::fits(&arguments, MAX_ARGUMENT_BYTES) {
            return Err(ErrorData::invalid_params(
                "MCP tool arguments exceed limit",
                None,
            ));
        }
        match request.name.as_ref() {
            "capabilities" => {
                if !arguments.is_empty() {
                    return Err(ErrorData::invalid_params(
                        "capabilities takes an empty object",
                        None,
                    ));
                }
                outcome(self.query(Query::Capabilities, &context.ct).await)
            }
            "query" => {
                let query = schema::decode_query(arguments)
                    .map_err(|error| ErrorData::invalid_params(error, None))?;
                outcome(self.query(query, &context.ct).await)
            }
            "command" => {
                let command = schema::decode_command(arguments)
                    .map_err(|error| ErrorData::invalid_params(error, None))?;
                let result = self.command(command, &context.ct).await;
                let link = match &result {
                    Ok(CommandResult::Accepted(id)) if self.adapter.grants().observe => {
                        Some(resources::operation_link(*id))
                    }
                    _ => None,
                };
                let mut response = outcome(result)?;
                if let (Some(link), CallToolResponse::Complete(result)) = (link, &mut response) {
                    result.content.push(link);
                }
                Ok(response)
            }
            _ => Err(ErrorData::new(
                ErrorCode::METHOD_NOT_FOUND,
                "Unknown ZeroGravity tool",
                None,
            )),
        }
    }
}
fn resource_cursor(request: Option<PaginatedRequestParams>) -> Result<(), ErrorData> {
    if request.is_some_and(|request| request.cursor.is_some()) {
        return Err(ErrorData::invalid_params(
            "This bounded resource catalogue has no continuation cursor",
            None,
        ));
    }
    Ok(())
}
fn host_error(status: u16, code: &str, message: &str) -> ErrorInfo {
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
fn domain_error(error: ErrorInfo) -> Result<CallToolResponse, ErrorData> {
    let error = if schema::fits(&error, MAX_RESULT_BYTES - 16) {
        error
    } else {
        result_too_large()
    };
    let value = schema::encode(&error)
        .map_err(|_| ErrorData::internal_error("Could not encode native error", None))?;
    Ok(CallToolResult::structured_error(serde_json::json!({"error":value})).into())
}
fn result_too_large() -> ErrorInfo {
    host_error(
        413,
        "mcp_result_too_large",
        "Native result exceeds MCP result limit",
    )
}
fn outcome<T: Serialize>(
    result: crate::client::adapter::Result<T>,
) -> Result<CallToolResponse, ErrorData> {
    let value = match result {
        Ok(result) => {
            if !schema::fits(&result, MAX_RESULT_BYTES) {
                return domain_error(result_too_large());
            }
            schema::encode(&result)
                .map_err(|_| ErrorData::internal_error("Could not encode native result", None))?
        }
        Err(error) => return domain_error(error),
    };
    Ok(CallToolResult::structured(value).into())
}
