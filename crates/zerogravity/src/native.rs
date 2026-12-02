//! Authenticated local control attachment over the original owned adapter contracts.
//!
//! Connection accepts native requests and returns canonical JSON or typed owned
//! results. Full-width wire integers are decimal strings, as in MCP. The owned
//! ControlClient shares direct/attached dispatch without a Runtime or run store.
//! Direct borrowed Client handles and foreground runs keep their native owners.
use crate::client::adapter::{AdapterClient, ErrorInfo, Grants, Query, QueryResult};
use serde::{Deserialize, Serialize};
use std::{fmt, io, time::Duration};

mod connection;
#[cfg_attr(windows, path = "native/endpoint/windows.rs")]
mod endpoint;
mod events;
mod run_capability;
use run_capability::{CancelToken, RunCapability};
mod runs;
mod server;
mod wire;
pub use connection::Connection;
pub use endpoint::{BoundEndpoint, Endpoint, EndpointOwnership};
pub use events::ObservationStream;
pub use runs::{CollectedRun, RunStream};
pub use server::{RunningServer, Server};

pub const VERSION: u32 = 1;
pub const HOST: &str = "zerogravity.local";
pub const MAX_BODY_BYTES: usize = 4 * 1024 * 1024 + 64 * 1024;
pub const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024 + 64 * 1024;
pub const MAX_CONNECTIONS: usize = 32;
pub const MAX_REQUESTS: usize = 16;
pub const MAX_EVENT_BYTES: usize = 64 * 1024;
/// Includes worst-case JSON escaping of the complete 1 MiB native output.
pub const MAX_RUN_FRAME_BYTES: usize = 8 * 1024 * 1024;
pub(super) const EVENT_POLL_INTERVAL: Duration = Duration::from_millis(100);
pub(super) const EVENT_HEARTBEAT: Duration = Duration::from_secs(5);
pub(super) const EVENT_IDLE_TIMEOUT: Duration = Duration::from_secs(15);

/// Bounds for the original control-observation stream, independently of runs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventLimits {
    pub max_frame_bytes: u32,
    pub max_page: u32,
    pub heartbeat_millis: u32,
    pub idle_timeout_millis: u32,
}
impl Default for EventLimits {
    fn default() -> Self {
        Self {
            max_frame_bytes: MAX_EVENT_BYTES as u32,
            max_page: crate::client::MAX_OBSERVATION_PAGE as u32,
            heartbeat_millis: EVENT_HEARTBEAT.as_millis() as u32,
            idle_timeout_millis: EVENT_IDLE_TIMEOUT.as_millis() as u32,
        }
    }
}

/// Request-scoped foreground transport bounds; absent on older control hosts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunLimits {
    /// Terminal-only, request-owned collection and explicit drainable cancellation.
    /// Older streaming hosts omit this; it is transport support, not a run grant.
    #[serde(default)]
    pub collected: bool,
    pub max_frame_bytes: u32,
    pub max_result_bytes: u32,
    pub heartbeat_millis: u32,
    pub idle_timeout_millis: u32,
}
impl Default for RunLimits {
    fn default() -> Self {
        Self {
            collected: true,
            max_frame_bytes: MAX_RUN_FRAME_BYTES as u32,
            max_result_bytes: crate::client::adapter::MAX_RUN_RESULT_BYTES as u32,
            heartbeat_millis: EVENT_HEARTBEAT.as_millis() as u32,
            idle_timeout_millis: EVENT_IDLE_TIMEOUT.as_millis() as u32,
        }
    }
}

/// Configured control limits, not native physical resource admission.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    pub max_connections: u32,
    /// Shared request permits. Collected runs have one additional cancel-only
    /// permit under the same global connection ceiling.
    pub max_requests: u32,
    pub max_body_bytes: u32,
    pub max_response_bytes: u32,
    pub read_timeout_millis: u32,
    pub write_timeout_millis: u32,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_connections: MAX_CONNECTIONS as u32,
            max_requests: MAX_REQUESTS as u32,
            max_body_bytes: MAX_BODY_BYTES as u32,
            max_response_bytes: MAX_RESPONSE_BYTES as u32,
            read_timeout_millis: 15_000,
            write_timeout_millis: 5_000,
        }
    }
}

/// Authenticated description of one original live Service namespace.
/// The id changes with a new Service; it is not a persistent endpoint identity.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Info {
    pub version: u32,
    pub service_id: String,
    /// Original capabilities in the exact integer wire representation.
    pub capabilities: serde_json::Value,
    pub limits: Limits,
    /// Absent on older version-1 control hosts; connecting never implies SSE support.
    #[serde(default)]
    pub events: Option<EventLimits>,
    #[serde(default)]
    pub runs: Option<RunLimits>,
    /// Typed attached control pins these grants on every request.
    #[serde(default)]
    pub grant_context: bool,
}
impl Info {
    fn new(adapter: &AdapterClient) -> Result<Self, Error> {
        let QueryResult::Capabilities(capabilities) =
            adapter.query(Query::Capabilities).map_err(Error::Remote)?
        else {
            return Err(Error::Protocol("invalid_native_capabilities"));
        };
        if !crate::wire::fits(&capabilities, MAX_RESPONSE_BYTES) {
            return Err(Error::Protocol("response_too_large"));
        }
        Ok(Self {
            version: VERSION,
            service_id: adapter.service_id().to_string(),
            capabilities: crate::wire::encode(&capabilities)
                .map_err(|_| Error::Protocol("invalid_native_capabilities"))?,
            limits: Limits::default(),
            events: Some(EventLimits::default()),
            runs: Some(RunLimits::default()),
            grant_context: true,
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Context {
    service_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    grants: Option<Grants>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    context: Context,
    request: serde_json::Value,
}
#[derive(Serialize)]
struct Reply<T> {
    result: Option<T>,
    error: Option<ErrorInfo>,
}

/// Transport failures do not establish whether a submitted command was accepted.
/// Reconcile original native outcomes; the connection never retries mutations.
#[derive(Debug)]
pub enum Error {
    Protocol(&'static str),
    Io {
        kind: io::ErrorKind,
        message: String,
    },
    Remote(ErrorInfo),
    Join(tokio::task::JoinError),
}
impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Protocol(code) => write!(formatter, "native attachment: {code}"),
            Self::Io { message, .. } => write!(formatter, "native attachment IO: {message}"),
            Self::Remote(error) => error.fmt(formatter),
            Self::Join(error) => write!(formatter, "native attachment worker: {error}"),
        }
    }
}
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Remote(error) => Some(error),
            Self::Join(error) => Some(error),
            _ => None,
        }
    }
}
impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        io_error(error)
    }
}
fn io_error(error: io::Error) -> Error {
    Error::Io {
        kind: error.kind(),
        message: error.to_string(),
    }
}
