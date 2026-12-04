//! One authenticated HTTP exchange per call; no detached client driver or retries.
use super::{
    Context, Endpoint, Error, HOST, Info, MAX_BODY_BYTES, MAX_RESPONSE_BYTES, Request, VERSION,
    io_error, wire,
};
use crate::{
    client::adapter::{Command, CommandResult, Grants, Query, QueryResult},
    service::OperationId,
};
use bytes::Bytes;
use http::{Method, StatusCode, header};
use http_body::Body;
use http_body_util::{BodyExt, Full, Limited};
use hyper_util::rt::TokioIo;
use serde_json::Value;
use std::{io, sync::Arc, time::Duration};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Low-level owned native control connection, pinned to the observed live Service.
/// Clones share no transport queue or result store; each request authenticates its
/// actual local peer and carries this original namespace. No failure embeds a Service.
#[derive(Clone, Debug)]
pub struct Connection {
    endpoint: Endpoint,
    info: Arc<Info>,
}
impl Connection {
    pub async fn connect(endpoint: &Endpoint) -> Result<Self, Error> {
        let (status, value) = exchange(endpoint, Method::GET, "/zg/v1/info", Vec::new()).await?;
        if status != StatusCode::OK {
            return Err(remote_error(status, value)?);
        }
        let info: Info =
            serde_json::from_value(value).map_err(|_| Error::Protocol("invalid_service_info"))?;
        if info.version != VERSION {
            return Err(Error::Protocol("unsupported_native_version"));
        }
        let id = info
            .service_id
            .parse::<u64>()
            .ok()
            .filter(|id| *id != 0 && id.to_string() == info.service_id)
            .ok_or(Error::Protocol("invalid_service_identity"))?;
        if info.capabilities.get("service_id").and_then(Value::as_str)
            != Some(info.service_id.as_str())
            || !info.capabilities.is_object()
            || id == 0
        {
            return Err(Error::Protocol("inconsistent_service_identity"));
        }
        Ok(Self {
            endpoint: endpoint.clone(),
            info: Arc::new(info),
        })
    }
    pub fn info(&self) -> &Info {
        &self.info
    }
    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    /// Exact tagged native query result; full-width integers are decimal strings.
    pub async fn query(&self, query: Query) -> Result<Value, Error> {
        self.request("/zg/v1/queries", wire::query(&query)?, None)
            .await
    }
    /// Original tagged command result. Acceptance retains the original OperationId.
    pub async fn command(&self, command: Command) -> Result<Value, Error> {
        self.request("/zg/v1/commands", wire::command(&command)?, None)
            .await
    }
    pub async fn operation(&self, id: OperationId) -> Result<Value, Error> {
        self.query(Query::Operation { id }).await
    }
    pub async fn cancel(&self, id: OperationId) -> Result<Value, Error> {
        self.command(Command::CancelOperation { id }).await
    }
    /// Decode the original owned result using the response integer contract.
    /// Pin grants as well as Service identity; a regranted host needs reconnect.
    pub async fn query_typed(&self, query: Query) -> Result<QueryResult, Error> {
        let value = self
            .request(
                "/zg/v1/queries",
                wire::query(&query)?,
                Some(self.pinned_grants()?),
            )
            .await?;
        crate::wire::decode_response(value)
            .map_err(|_| Error::Protocol("unsupported_native_result"))
    }
    pub async fn command_typed(&self, command: Command) -> Result<CommandResult, Error> {
        let value = self
            .request(
                "/zg/v1/commands",
                wire::command(&command)?,
                Some(self.pinned_grants()?),
            )
            .await?;
        crate::wire::decode_response(value)
            .map_err(|_| Error::Protocol("unsupported_native_result"))
    }
    pub(super) fn pinned_grants(&self) -> Result<Grants, Error> {
        if !self.info.grant_context {
            return Err(Error::Protocol("native_grant_context_unavailable"));
        }
        serde_json::from_value(
            self.info
                .capabilities
                .get("grants")
                .cloned()
                .ok_or(Error::Protocol("invalid_native_grants"))?,
        )
        .map_err(|_| Error::Protocol("invalid_native_grants"))
    }
    // Shared pinned envelope and standard Reply validation for native run signals.
    pub(super) async fn request(
        &self,
        path: &'static str,
        request: Value,
        grants: Option<Grants>,
    ) -> Result<Value, Error> {
        let bytes = wire::json(
            &Request {
                context: Context {
                    service_id: self.info.service_id.clone(),
                    grants,
                },
                request,
            },
            MAX_BODY_BYTES,
        )?;
        let (status, mut value) = exchange(&self.endpoint, Method::POST, path, bytes).await?;
        if !status.is_success() {
            return Err(remote_error(status, value)?);
        }
        let object = value
            .as_object_mut()
            .ok_or(Error::Protocol("invalid_reply"))?;
        if object.get("error") != Some(&Value::Null) {
            return Err(Error::Protocol("invalid_reply"));
        }
        let result = object
            .remove("result")
            .filter(|value| !value.is_null())
            .ok_or(Error::Protocol("invalid_reply"))?;
        let accepted = result.get("kind").and_then(Value::as_str) == Some("accepted");
        if status
            != if accepted {
                StatusCode::ACCEPTED
            } else {
                StatusCode::OK
            }
        {
            return Err(Error::Protocol("inconsistent_reply_status"));
        }
        Ok(result)
    }
}

pub(super) fn remote_error(status: StatusCode, mut value: Value) -> Result<Error, Error> {
    let object = value
        .as_object_mut()
        .ok_or(Error::Protocol("invalid_reply"))?;
    if object.get("result") != Some(&Value::Null) {
        return Err(Error::Protocol("invalid_reply"));
    }
    let error = wire::error(
        object
            .remove("error")
            .ok_or(Error::Protocol("invalid_reply"))?,
    )?;
    if error.status != status.as_u16() {
        return Err(Error::Protocol("inconsistent_reply_status"));
    }
    Ok(Error::Remote(error))
}

async fn exchange(
    endpoint: &Endpoint,
    method: Method,
    path: &'static str,
    bytes: Vec<u8>,
) -> Result<(StatusCode, Value), Error> {
    tokio::time::timeout(REQUEST_TIMEOUT, async {
        let socket = endpoint.connect().await?;
        let io = crate::transport::BoundedIo::new(socket, Duration::from_secs(5), ());
        let mut builder = hyper::client::conn::http1::Builder::new();
        builder.max_headers(32).max_buf_size(8 * 1024);
        let (mut sender, connection) = builder
            .handshake(TokioIo::new(io))
            .await
            .map_err(http_error)?;
        let mut request = http::Request::builder()
            .method(method.clone())
            .uri(path)
            .header(header::HOST, HOST)
            .header(header::ACCEPT, "application/json")
            .header(header::CONNECTION, "close");
        if method == Method::POST {
            request = request.header(header::CONTENT_TYPE, "application/json");
        }
        let request = request
            .body(Full::new(Bytes::from(bytes)))
            .map_err(|_| Error::Protocol("invalid_request"))?;
        let receive = async {
            let response = sender.send_request(request).await.map_err(http_error)?;
            let (parts, body) = response.into_parts();
            if parts
                .headers
                .get(header::CONTENT_TYPE)
                .is_none_or(|value| value != "application/json")
            {
                return Err(Error::Protocol("invalid_response_content_type"));
            }
            if body.size_hint().lower() > MAX_RESPONSE_BYTES as u64 {
                return Err(Error::Protocol("response_too_large"));
            }
            let body = Limited::new(body, MAX_RESPONSE_BYTES)
                .collect()
                .await
                .map_err(|_| Error::Protocol("invalid_or_oversized_response"))?
                .to_bytes();
            let value =
                serde_json::from_slice(&body).map_err(|_| Error::Protocol("invalid_response"))?;
            drop(sender);
            Ok((parts.status, value))
        };
        // Drive HTTP to completion, then close the owned one-shot socket by drop.
        // A redundant SHUT_WR can fail on Darwin after the peer has closed.
        let (received, driven) = tokio::join!(receive, connection.without_shutdown());
        let result = received?;
        driven.map_err(http_error)?;
        Ok(result)
    })
    .await
    .map_err(|_| Error::Protocol("request_timeout"))?
}
pub(super) fn http_error(error: hyper::Error) -> Error {
    io_error(io::Error::other(error))
}
