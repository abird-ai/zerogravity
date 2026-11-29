//! Native framing reuses the shared exact integer codec and native DTO schemas.
use super::{Error, Info, MAX_BODY_BYTES, MAX_RESPONSE_BYTES};
use crate::client::adapter::{Command, ErrorInfo, Query};
use serde::Serialize;
use serde_json::Value;

pub(super) fn decode_query(value: Value) -> Result<Query, Error> {
    let Value::Object(arguments) = value else {
        return Err(Error::Protocol("invalid_query"));
    };
    crate::wire::decode_query(arguments).map_err(|_| Error::Protocol("invalid_query"))
}
pub(super) fn decode_command(value: Value) -> Result<Command, Error> {
    let Value::Object(arguments) = value else {
        return Err(Error::Protocol("invalid_command"));
    };
    crate::wire::decode_command(arguments).map_err(|_| Error::Protocol("invalid_command"))
}
pub(super) fn query(value: &Query) -> Result<Value, Error> {
    if !crate::wire::fits_native(value, MAX_BODY_BYTES) {
        return Err(Error::Protocol("request_too_large"));
    }
    crate::wire::request_query(value).map_err(|_| Error::Protocol("invalid_query"))
}
pub(super) fn command(value: &Command) -> Result<Value, Error> {
    if !crate::wire::fits_native(value, MAX_BODY_BYTES) {
        return Err(Error::Protocol("request_too_large"));
    }
    crate::wire::request_command(value).map_err(|_| Error::Protocol("invalid_command"))
}
pub(super) fn response<T: Serialize>(value: &T) -> Result<Vec<u8>, Error> {
    if !crate::wire::fits(value, MAX_RESPONSE_BYTES) {
        return Err(Error::Protocol("response_too_large"));
    }
    let encoded = crate::wire::encode(value).map_err(|_| Error::Protocol("invalid_response"))?;
    json(&encoded, MAX_RESPONSE_BYTES)
}
pub(super) fn info(value: &Info) -> Result<Vec<u8>, Error> {
    // Capabilities have already been projected once; preserve their scalar types.
    json(value, MAX_RESPONSE_BYTES)
}
pub(super) fn json<T: Serialize>(value: &T, limit: usize) -> Result<Vec<u8>, Error> {
    if !crate::wire::fits_native(value, limit) {
        return Err(Error::Protocol("message_too_large"));
    }
    let bytes = serde_json::to_vec(value).map_err(|_| Error::Protocol("invalid_json"))?;
    if bytes.len() > limit {
        return Err(Error::Protocol("message_too_large"));
    }
    Ok(bytes)
}
pub(super) fn error(value: Value) -> Result<ErrorInfo, Error> {
    crate::wire::decode_value(value).map_err(|_| Error::Protocol("invalid_remote_error"))
}
