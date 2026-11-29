//! Authenticated local control attachment over the original owned adapter contracts.
//!
//! A Connection is a transport view: typed requests and canonical JSON results.
//! Full-width result integers are decimal strings, as in the MCP projection.
//! It creates no Runtime, run store, or implicit Service. Direct borrowed Client
//! handles remain direct; attached high-level handles are a separate consumer.
use crate::client::adapter::{AdapterClient, ErrorInfo, Query, QueryResult};
use serde::{Deserialize, Serialize};
use std::{fmt, io};

mod connection;
mod endpoint;
mod server;
mod wire;
pub use connection::Connection;
pub use endpoint::Endpoint;
pub use server::{RunningServer, Server};

pub const VERSION: u32 = 1;
pub const HOST: &str = "zerogravity.local";
pub const MAX_BODY_BYTES: usize = 4 * 1024 * 1024 + 64 * 1024;
pub const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024 + 64 * 1024;
pub const MAX_CONNECTIONS: usize = 32;
pub const MAX_REQUESTS: usize = 16;

/// Configured control limits, not native physical resource admission.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    pub max_connections: u32,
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
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Context {
    service_id: String,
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
