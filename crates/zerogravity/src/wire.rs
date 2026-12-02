//! Shared owned control DTO encoding; persistence serde remains unchanged.
use crate::client::adapter::{Command, Query};
use serde::Serialize;
use serde_json::{Map, Value};
use std::sync::OnceLock;
mod exact;
pub(crate) use exact::{encode, fits};
type JsonObject = Map<String, Value>;

#[cfg(all(
    test,
    feature = "native",
    any(target_os = "linux", target_os = "macos", windows)
))]
mod response_tests;

pub(crate) fn query_native() -> &'static Value {
    static SCHEMA: OnceLock<Value> = OnceLock::new();
    SCHEMA.get_or_init(|| serde_json::to_value(schemars::schema_for!(Query)).expect("query schema"))
}
pub(crate) fn command_native() -> &'static Value {
    static SCHEMA: OnceLock<Value> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        serde_json::to_value(schemars::schema_for!(Command)).expect("command schema")
    })
}

fn kind(schema: &Value) -> Option<&str> {
    let tag = schema.get("properties")?.get("kind")?;
    tag.get("const")
        .and_then(Value::as_str)
        .or_else(|| tag.get("enum")?.as_array()?.first()?.as_str())
}
pub(crate) fn decode_query(arguments: JsonObject) -> Result<Query, String> {
    decode(arguments, query_native())
}
pub(crate) fn decode_command(arguments: JsonObject) -> Result<Command, String> {
    decode(arguments, command_native())
}
pub(crate) fn decode<T: serde::de::DeserializeOwned>(
    arguments: JsonObject,
    schema: &Value,
) -> Result<T, String> {
    let mut value = Value::Object(arguments);
    normalize(&mut value, schema, schema, false)?;
    serde_json::from_value(value).map_err(|error| error.to_string())
}

// Walk the derived schema, never field names: u64 becomes exact decimal text,
// while page limits, node indices and other usize inputs remain JSON integers.
fn normalize(value: &mut Value, schema: &Value, root: &Value, to_wire: bool) -> Result<(), String> {
    normalize_mode(value, schema, root, to_wire, false)
}

fn normalize_mode(
    value: &mut Value,
    schema: &Value,
    root: &Value,
    to_wire: bool,
    response: bool,
) -> Result<(), String> {
    if schema == &Value::Bool(false) {
        return Err("unsupported value".into());
    }
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        let referenced = reference
            .strip_prefix('#')
            .and_then(|path| root.pointer(path))
            .ok_or_else(|| "invalid native schema reference".to_string())?;
        return normalize_mode(value, referenced, root, to_wire, response);
    }
    let format = schema.get("format").and_then(Value::as_str);
    if format == Some("uint64") || (response && format == Some("uint")) {
        if value.is_null()
            && schema
                .get("type")
                .and_then(Value::as_array)
                .is_some_and(|types| types.iter().any(|ty| ty == "null"))
        {
            return Ok(());
        }
        if to_wire {
            let number = value
                .as_u64()
                .ok_or_else(|| "u64 requires an integer".to_string())?;
            *value = Value::String(number.to_string());
            return Ok(());
        }
        let text = value
            .as_str()
            .ok_or_else(|| "u64 requires a decimal string".to_string())?;
        if text.is_empty()
            || (text.len() > 1 && text.starts_with('0'))
            || !text.bytes().all(|b| b.is_ascii_digit())
        {
            return Err("u64 requires a canonical decimal string".into());
        }
        let number = text
            .parse::<u64>()
            .map_err(|_| "decimal integer exceeds u64".to_string())?;
        *value = Value::from(number);
        return Ok(());
    }
    if let Some(expected) = schema.get("const")
        && value != expected
    {
        return Err("unknown variant".into());
    }
    if let Some(variants) = schema.get("enum").and_then(Value::as_array)
        && !variants.contains(value)
    {
        return Err("unknown enum value".into());
    }
    for keyword in ["oneOf", "anyOf"] {
        if let Some(variants) = schema.get(keyword).and_then(Value::as_array) {
            let mut last_error = "unsupported request variant".to_string();
            let mut selected = false;
            for variant in variants {
                if let (Some(actual), Some(expected)) =
                    (value.get("kind").and_then(Value::as_str), kind(variant))
                    && actual != expected
                {
                    continue;
                }
                let mut candidate = value.clone();
                match normalize_mode(&mut candidate, variant, root, to_wire, response) {
                    Ok(()) => {
                        *value = candidate;
                        if !response {
                            return Ok(());
                        }
                        // Flattened enums keep their shared fields beside oneOf.
                        selected = true;
                        break;
                    }
                    Err(error) => last_error = error,
                }
            }
            if !selected {
                return Err(last_error);
            }
        }
    }
    if let Some(all) = schema.get("allOf").and_then(Value::as_array) {
        for part in all {
            normalize_mode(value, part, root, to_wire, response)?;
        }
    }
    if let Some(expected) = schema.get("type") {
        let matches = |name: &str| match name {
            "object" => value.is_object(),
            "array" => value.is_array(),
            "string" => value.is_string(),
            "integer" => value.as_u64().is_some() || value.as_i64().is_some(),
            "number" => value.is_number(),
            "boolean" => value.is_boolean(),
            "null" => value.is_null(),
            _ => false,
        };
        let valid = expected.as_str().is_some_and(matches)
            || expected
                .as_array()
                .is_some_and(|types| types.iter().filter_map(Value::as_str).any(matches));
        if !valid {
            return Err("incorrect JSON value type".into());
        }
    }
    if let Some(object) = value.as_object_mut() {
        if let Some(required) = schema.get("required").and_then(Value::as_array) {
            for name in required.iter().filter_map(Value::as_str) {
                if !object.contains_key(name) {
                    return Err(format!("missing field `{name}`"));
                }
            }
        }
        let properties = schema.get("properties").and_then(Value::as_object);
        for (name, child) in object {
            if let Some(property) = properties.and_then(|properties| properties.get(name)) {
                normalize_mode(child, property, root, to_wire, response)
                    .map_err(|error| format!("{name}: {error}"))?;
            } else if let Some(additional) = schema.get("additionalProperties") {
                if additional == &Value::Bool(false) {
                    return Err(format!("unknown field `{name}`"));
                }
                if additional.is_object() {
                    normalize_mode(child, additional, root, to_wire, response)?;
                }
            }
        }
    }
    if let Some(array) = value.as_array_mut() {
        if let Some(items) = schema.get("items") {
            for child in array.iter_mut() {
                normalize_mode(child, items, root, to_wire, response)?;
            }
        }
        if let Some(prefix) = schema.get("prefixItems").and_then(Value::as_array) {
            for (child, item_schema) in array.iter_mut().zip(prefix) {
                normalize_mode(child, item_schema, root, to_wire, response)?;
            }
        }
    }
    Ok(())
}

#[cfg(all(
    feature = "native",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub(crate) fn request_query(query: &Query) -> Result<Value, String> {
    request(query, query_native())
}
#[cfg(all(
    feature = "native",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub(crate) fn request_command(command: &Command) -> Result<Value, String> {
    request(command, command_native())
}
#[cfg(all(
    feature = "native",
    any(target_os = "linux", target_os = "macos", windows)
))]
fn request<T: Serialize>(request: &T, schema: &Value) -> Result<Value, String> {
    let mut value = serde_json::to_value(request).map_err(|error| error.to_string())?;
    normalize(&mut value, schema, schema, true)?;
    Ok(value)
}
#[cfg(all(
    feature = "native",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub(crate) fn decode_value<T: serde::de::DeserializeOwned + schemars::JsonSchema>(
    mut value: Value,
) -> Result<T, String> {
    let schema =
        serde_json::to_value(schemars::schema_for!(T)).map_err(|error| error.to_string())?;
    normalize(&mut value, &schema, &schema, false)?;
    serde_json::from_value(value).map_err(|error| error.to_string())
}

/// Invert exact response encoding using the original result DTO schema.
/// Unlike requests, serde encodes usize through serialize_u64 as well.
#[cfg(all(
    feature = "native",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub(crate) fn decode_response<T: serde::de::DeserializeOwned + schemars::JsonSchema>(
    mut value: Value,
) -> Result<T, String> {
    let schema =
        serde_json::to_value(schemars::schema_for!(T)).map_err(|error| error.to_string())?;
    normalize_mode(&mut value, &schema, &schema, false, true)?;
    serde_json::from_value(value).map_err(|error| error.to_string())
}

/// Count serialized bytes before allocating a transport output.
pub(crate) fn fits_native<T: Serialize + ?Sized>(value: &T, limit: usize) -> bool {
    struct Budget(usize);
    impl std::io::Write for Budget {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_sub(bytes.len())
                .ok_or_else(|| std::io::Error::other("serialized output exceeds limit"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    serde_json::to_writer(Budget(limit), value).is_ok()
}
