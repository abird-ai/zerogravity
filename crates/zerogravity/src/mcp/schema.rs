//! Schemas reuse the native request DTOs; only exact integer representation differs.
use crate::client::adapter::{Command, Grants, ManagementCommand, Query};
use serde::{Serialize, Serializer, ser};
use serde_json::{Map, Value};
use std::sync::OnceLock;

type JsonObject = Map<String, Value>;

fn query_native() -> &'static Value {
    static SCHEMA: OnceLock<Value> = OnceLock::new();
    SCHEMA.get_or_init(|| serde_json::to_value(schemars::schema_for!(Query)).expect("query schema"))
}
fn command_native() -> &'static Value {
    static SCHEMA: OnceLock<Value> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        serde_json::to_value(schemars::schema_for!(Command)).expect("command schema")
    })
}

pub(super) fn query(grants: Grants) -> JsonObject {
    scoped(query_native(), |kind| {
        kind == "capabilities"
            || (grants.observe
                && (grants.private_details
                    || !matches!(
                        kind,
                        "model_nodes"
                            | "model_region"
                            | "mapping_region"
                            | "checkpoint"
                            | "checkpoints"
                            | "saved_recipe"
                            | "saved_record"
                            | "saved_model_recipe"
                            | "saved_mapping_recipe"
                            | "draft"
                            | "revision"
                    )))
    })
}
pub(super) fn command(grants: Grants) -> JsonObject {
    let mut schema = scoped(command_native(), |kind| match kind {
        "run" => grants.run,
        "management" => has_management(grants),
        "activate_task"
        | "deactivate_task"
        | "activate_task_keyed"
        | "deactivate_task_keyed"
        | "reconcile_activation" => grants.activate,
        "cancel_operation" => {
            grants.prepare || grants.activate || grants.run || has_management(grants)
        }
        "prepare_mapping"
        | "prepare_mapping_keyed"
        | "reconcile_preparation"
        | "forget_region"
        | "prepare_task"
        | "forget_task" => grants.prepare,
        _ => grants.author,
    });
    if let Some(definition) = schema
        .get_mut("$defs")
        .and_then(|defs| defs.get_mut("ManagementCommand"))
    {
        for keyword in ["oneOf", "anyOf"] {
            if let Some(variants) = definition.get_mut(keyword).and_then(Value::as_array_mut) {
                variants.retain(|variant| {
                    kind(variant).is_some_and(|kind| ManagementCommand::kind_allowed(kind, grants))
                });
                if variants.is_empty() {
                    *definition = Value::Bool(false);
                }
                break;
            }
        }
    }
    schema
}
pub(super) fn has_management(grants: Grants) -> bool {
    ((grants.preview_acquisition || grants.acquire)
        && cfg!(all(feature = "acquisition", target_os = "linux")))
        || grants.manage_models
        || grants.manage_sources
        || grants.manage_settings
        || (grants.manage_listeners && cfg!(feature = "serve"))
        || (grants.maintain_cache && cfg!(all(feature = "cache", target_os = "linux")))
}

fn scoped(native: &Value, allowed: impl Fn(&str) -> bool) -> JsonObject {
    let mut schema = native.clone();
    for keyword in ["oneOf", "anyOf"] {
        if let Some(variants) = schema.get_mut(keyword).and_then(Value::as_array_mut) {
            variants.retain(|variant| kind(variant).is_some_and(&allowed));
            if variants.is_empty() {
                schema
                    .as_object_mut()
                    .expect("schema object")
                    .insert("not".into(), serde_json::json!({}));
                schema
                    .as_object_mut()
                    .expect("schema object")
                    .remove(keyword);
            }
            break;
        }
    }
    exact_integer_schema(&mut schema);
    let mut object = schema.as_object().expect("native schema object").clone();
    object.insert("type".into(), Value::String("object".into()));
    object
}
fn kind(schema: &Value) -> Option<&str> {
    let tag = schema.get("properties")?.get("kind")?;
    tag.get("const")
        .and_then(Value::as_str)
        .or_else(|| tag.get("enum")?.as_array()?.first()?.as_str())
}
fn exact_integer_schema(schema: &mut Value) {
    match schema {
        Value::Object(object) => {
            if object.get("format").and_then(Value::as_str) == Some("uint64") {
                object.remove("minimum");
                object.remove("maximum");
                let nullable = object
                    .get("type")
                    .and_then(Value::as_array)
                    .is_some_and(|types| types.iter().any(|ty| ty == "null"));
                object.insert(
                    "type".into(),
                    if nullable {
                        serde_json::json!(["string", "null"])
                    } else {
                        Value::String("string".into())
                    },
                );
                object.insert("format".into(), Value::String("uint64-decimal".into()));
                object.insert(
                    "pattern".into(),
                    Value::String("^(0|[1-9][0-9]{0,19})$".into()),
                );
                object.insert("maxLength".into(), Value::from(20));
                object.insert("description".into(), Value::String("Exact unsigned 64-bit integer as a canonical decimal string (0..18446744073709551615).".into()));
            }
            for child in object.values_mut() {
                exact_integer_schema(child);
            }
        }
        Value::Array(array) => {
            for child in array {
                exact_integer_schema(child);
            }
        }
        _ => {}
    }
}

pub(super) fn decode_query(arguments: JsonObject) -> Result<Query, String> {
    decode(arguments, query_native())
}
pub(super) fn decode_command(arguments: JsonObject) -> Result<Command, String> {
    decode(arguments, command_native())
}
fn decode<T: serde::de::DeserializeOwned>(
    arguments: JsonObject,
    schema: &Value,
) -> Result<T, String> {
    let mut value = Value::Object(arguments);
    normalize(&mut value, schema, schema)?;
    serde_json::from_value(value).map_err(|error| error.to_string())
}

// Walk the derived schema, never field names: u64 becomes exact decimal text,
// while page limits, node indices and other usize inputs remain JSON integers.
fn normalize(value: &mut Value, schema: &Value, root: &Value) -> Result<(), String> {
    if schema == &Value::Bool(false) {
        return Err("unsupported value".into());
    }
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        let referenced = reference
            .strip_prefix('#')
            .and_then(|path| root.pointer(path))
            .ok_or_else(|| "invalid native schema reference".to_string())?;
        return normalize(value, referenced, root);
    }
    if schema.get("format").and_then(Value::as_str) == Some("uint64") {
        if value.is_null()
            && schema
                .get("type")
                .and_then(Value::as_array)
                .is_some_and(|types| types.iter().any(|ty| ty == "null"))
        {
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
            for variant in variants {
                if let (Some(actual), Some(expected)) =
                    (value.get("kind").and_then(Value::as_str), kind(variant))
                    && actual != expected
                {
                    continue;
                }
                let mut candidate = value.clone();
                match normalize(&mut candidate, variant, root) {
                    Ok(()) => {
                        *value = candidate;
                        return Ok(());
                    }
                    Err(error) => last_error = error,
                }
            }
            return Err(last_error);
        }
    }
    if let Some(all) = schema.get("allOf").and_then(Value::as_array) {
        for part in all {
            normalize(value, part, root)?;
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
                normalize(child, property, root).map_err(|error| format!("{name}: {error}"))?;
            } else if let Some(additional) = schema.get("additionalProperties") {
                if additional == &Value::Bool(false) {
                    return Err(format!("unknown field `{name}`"));
                }
                if additional.is_object() {
                    normalize(child, additional, root)?;
                }
            }
        }
    }
    if let Some(array) = value.as_array_mut() {
        if let Some(items) = schema.get("items") {
            for child in array.iter_mut() {
                normalize(child, items, root)?;
            }
        }
        if let Some(prefix) = schema.get("prefixItems").and_then(Value::as_array) {
            for (child, item_schema) in array.iter_mut().zip(prefix) {
                normalize(child, item_schema, root)?;
            }
        }
    }
    Ok(())
}

/// All native u64 values (including serde's usize representation) stay exact.
/// Narrow counters such as u32/u8 keep their ordinary JSON number shape.
pub(super) fn encode<T: Serialize + ?Sized>(value: &T) -> serde_json::Result<Value> {
    serde_json::to_value(Exact(value))
}
/// Measure the exact wire representation before allocating its owned JSON value.
pub(super) fn fits<T: Serialize + ?Sized>(value: &T, limit: usize) -> bool {
    super::transport::fits(&Exact(value), limit)
}
struct Exact<'a, T: ?Sized>(&'a T);
impl<T: Serialize + ?Sized> Serialize for Exact<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(Decimal(serializer))
    }
}
struct Decimal<S>(S);
struct Compound<S>(S);

macro_rules! scalar {
    ($($method:ident($value:ident: $ty:ty);)*) => {
        $(fn $method(self, $value: $ty) -> Result<Self::Ok, Self::Error> { self.0.$method($value) })*
    };
}
impl<S: Serializer> Serializer for Decimal<S> {
    type Ok = S::Ok;
    type Error = S::Error;
    type SerializeSeq = Compound<S::SerializeSeq>;
    type SerializeTuple = Compound<S::SerializeTuple>;
    type SerializeTupleStruct = Compound<S::SerializeTupleStruct>;
    type SerializeTupleVariant = Compound<S::SerializeTupleVariant>;
    type SerializeMap = Compound<S::SerializeMap>;
    type SerializeStruct = Compound<S::SerializeStruct>;
    type SerializeStructVariant = Compound<S::SerializeStructVariant>;
    scalar! {
        serialize_bool(v: bool); serialize_i8(v: i8); serialize_i16(v: i16);
        serialize_i32(v: i32); serialize_i64(v: i64); serialize_i128(v: i128);
        serialize_u8(v: u8); serialize_u16(v: u16); serialize_u32(v: u32);
        serialize_f32(v: f32); serialize_f64(v: f64); serialize_char(v: char);
        serialize_str(v: &str); serialize_bytes(v: &[u8]);
    }
    fn serialize_u64(self, value: u64) -> Result<Self::Ok, Self::Error> {
        self.0.serialize_str(&value.to_string())
    }
    fn serialize_u128(self, value: u128) -> Result<Self::Ok, Self::Error> {
        self.0.serialize_str(&value.to_string())
    }
    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        self.0.serialize_none()
    }
    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        self.0.serialize_some(&Exact(value))
    }
    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        self.0.serialize_unit()
    }
    fn serialize_unit_struct(self, name: &'static str) -> Result<Self::Ok, Self::Error> {
        self.0.serialize_unit_struct(name)
    }
    fn serialize_unit_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        self.0.serialize_unit_variant(name, index, variant)
    }
    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        self.0.serialize_newtype_struct(name, &Exact(value))
    }
    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        self.0
            .serialize_newtype_variant(name, index, variant, &Exact(value))
    }
    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        self.0.serialize_seq(len).map(Compound)
    }
    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        self.0.serialize_tuple(len).map(Compound)
    }
    fn serialize_tuple_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        self.0.serialize_tuple_struct(name, len).map(Compound)
    }
    fn serialize_tuple_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        self.0
            .serialize_tuple_variant(name, index, variant, len)
            .map(Compound)
    }
    fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        self.0.serialize_map(len).map(Compound)
    }
    fn serialize_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        self.0.serialize_struct(name, len).map(Compound)
    }
    fn serialize_struct_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        self.0
            .serialize_struct_variant(name, index, variant, len)
            .map(Compound)
    }
    fn collect_str<T: std::fmt::Display + ?Sized>(
        self,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        self.0.collect_str(value)
    }
    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }
}
macro_rules! sequence {
    ($trait:ident, $method:ident) => {
        impl<S: ser::$trait> ser::$trait for Compound<S> {
            type Ok = S::Ok;
            type Error = S::Error;
            fn $method<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
                self.0.$method(&Exact(value))
            }
            fn end(self) -> Result<Self::Ok, Self::Error> {
                self.0.end()
            }
        }
    };
}
sequence!(SerializeSeq, serialize_element);
sequence!(SerializeTuple, serialize_element);
sequence!(SerializeTupleStruct, serialize_field);
sequence!(SerializeTupleVariant, serialize_field);
impl<S: ser::SerializeMap> ser::SerializeMap for Compound<S> {
    type Ok = S::Ok;
    type Error = S::Error;
    fn serialize_key<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.0.serialize_key(&Exact(value))
    }
    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.0.serialize_value(&Exact(value))
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        self.0.end()
    }
}
macro_rules! structure {
    ($trait:ident) => {
        impl<S: ser::$trait> ser::$trait for Compound<S> {
            type Ok = S::Ok;
            type Error = S::Error;
            fn serialize_field<T: Serialize + ?Sized>(
                &mut self,
                key: &'static str,
                value: &T,
            ) -> Result<(), Self::Error> {
                self.0.serialize_field(key, &Exact(value))
            }
            fn skip_field(&mut self, key: &'static str) -> Result<(), Self::Error> {
                self.0.skip_field(key)
            }
            fn end(self) -> Result<Self::Ok, Self::Error> {
                self.0.end()
            }
        }
    };
}
structure!(SerializeStruct);
structure!(SerializeStructVariant);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authoring::{DraftRef, TaskDefinition};

    fn arguments(value: Value) -> JsonObject {
        value.as_object().unwrap().clone()
    }
    fn variants(schema: &JsonObject) -> Vec<&str> {
        schema
            .get("oneOf")
            .or_else(|| schema.get("anyOf"))
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .filter_map(kind)
            .collect()
    }
    #[test]
    fn discovery_omits_unavailable_domains_and_never_emits_an_empty_union() {
        for grants in [
            Grants {
                author: true,
                ..Default::default()
            },
            Grants {
                manage_listeners: true,
                ..Default::default()
            },
            Grants {
                maintain_cache: true,
                ..Default::default()
            },
        ] {
            let schema = command(grants);
            let definition = &schema["$defs"]["ManagementCommand"];
            for keyword in ["oneOf", "anyOf"] {
                assert!(
                    definition
                        .get(keyword)
                        .and_then(Value::as_array)
                        .is_none_or(|variants| !variants.is_empty())
                );
            }
        }
        assert_eq!(
            has_management(Grants {
                manage_listeners: true,
                ..Default::default()
            }),
            cfg!(feature = "serve")
        );
        assert_eq!(
            has_management(Grants {
                maintain_cache: true,
                ..Default::default()
            }),
            cfg!(all(feature = "cache", target_os = "linux"))
        );
    }
    #[test]
    fn discovery_reuses_native_nested_types_and_scopes_permissions() {
        let none = query(Grants::default());
        assert_eq!(variants(&none), ["capabilities"]);
        let observer = query(Grants {
            observe: true,
            ..Grants::default()
        });
        assert!(variants(&observer).contains(&"resource_inspection"));
        assert!(!variants(&observer).contains(&"draft"));
        let author = command(Grants {
            author: true,
            ..Grants::default()
        });
        assert!(variants(&author).contains(&"create_draft"));
        assert!(!variants(&author).contains(&"prepare_task"));
        let definitions = author.get("$defs").unwrap();
        assert!(
            definitions
                .get("Config")
                .unwrap()
                .get("properties")
                .unwrap()
                .get("pipelines")
                .is_some()
        );
        assert_eq!(
            definitions.pointer("/DraftRef/properties/id/type"),
            Some(&Value::String("string".into()))
        );
        assert!(
            definitions
                .pointer("/PipelinePatch/properties/name")
                .is_some()
        );
    }
    #[test]
    fn input_preserves_full_u64_and_rejects_lossy_or_noncanonical_ids() {
        let value = serde_json::json!({"kind":"draft", "reference": {
            "service_id": u64::MAX.to_string(), "id":"1", "version":"2"
        }});
        let Query::Draft { reference } = decode_query(arguments(value)).unwrap() else {
            panic!()
        };
        assert_eq!(
            reference,
            DraftRef {
                service_id: u64::MAX,
                id: 1,
                version: 2
            }
        );
        for invalid in [
            serde_json::json!(1),
            serde_json::json!("01"),
            serde_json::json!("18446744073709551616"),
            serde_json::json!("-1"),
        ] {
            let value = serde_json::json!({"kind":"draft", "reference": {"service_id":invalid,"id":"1","version":"1"}});
            assert!(decode_query(arguments(value)).is_err());
        }
        let value = serde_json::json!({"kind":"observations","cursor":{"service_id":"1","next_sequence":"2"},"limit":1});
        assert!(decode_query(arguments(value)).is_ok());
        let value = serde_json::json!({"kind":"observations","cursor":{"service_id":"1","next_sequence":"2"},"limit":"1"});
        assert!(decode_query(arguments(value)).is_err());
    }
    #[test]
    fn nested_unknown_fields_are_rejected_before_native_dispatch() {
        let value = serde_json::json!({"kind":"create_draft", "definition": {
            "graph":{"models":[],"pipelines":[],"routes":[],"surprise":true},
            "pipeline":"example","bindings":[]
        }});
        assert!(
            decode_command(arguments(value))
                .unwrap_err()
                .contains("unknown field")
        );
        let value = serde_json::json!({"kind":"operation", "id":{"service":"1","sequence":"2","grants":true}});
        assert!(
            decode_query(arguments(value))
                .unwrap_err()
                .contains("unknown field")
        );
        let definition: TaskDefinition = serde_json::from_value(serde_json::json!({
            "graph":{"models":[],"pipelines":[],"routes":[]},"pipeline":"example","bindings":[]
        }))
        .unwrap();
        let mut value = serde_json::to_value(Command::CreateDraft { definition }).unwrap();
        value["unexpected"] = Value::Bool(true);
        assert!(decode_command(arguments(value)).is_err());
    }
    #[test]
    fn nullable_u64_keeps_its_declared_null_shape() {
        #[derive(serde::Deserialize, schemars::JsonSchema)]
        struct Maybe {
            id: Option<u64>,
        }
        let native = serde_json::to_value(schemars::schema_for!(Maybe)).unwrap();
        let mut wire = native.clone();
        exact_integer_schema(&mut wire);
        let types = wire
            .pointer("/properties/id/type")
            .unwrap()
            .as_array()
            .unwrap();
        assert!(types.contains(&Value::String("string".into())));
        assert!(types.contains(&Value::String("null".into())));
        let none: Maybe = decode(arguments(serde_json::json!({"id":null})), &native).unwrap();
        assert_eq!(none.id, None);
        let some: Maybe = decode(
            arguments(serde_json::json!({"id":u64::MAX.to_string()})),
            &native,
        )
        .unwrap();
        assert_eq!(some.id, Some(u64::MAX));
    }
    #[test]
    fn output_budget_measures_the_exact_decimal_wire_representation() {
        let value = vec![u64::MAX, 7];
        let encoded = encode(&value).unwrap();
        let size = serde_json::to_vec(&encoded).unwrap().len();
        assert!(fits(&value, size));
        assert!(!fits(&value, size - 1));
        assert!(!fits(&"large".repeat(1024), 32));
    }
    #[test]
    fn output_keeps_full_width_integer_precision_inside_every_container() {
        #[derive(Serialize)]
        struct Counters {
            full: u64,
            page: usize,
            narrow: u32,
            nested: Vec<Option<u64>>,
            bytes: [u8; 2],
        }
        let output = encode(&Counters {
            full: u64::MAX,
            page: 64,
            narrow: 7,
            nested: vec![Some(u64::MAX), None],
            bytes: [1, 2],
        })
        .unwrap();
        assert_eq!(
            output,
            serde_json::json!({"full":"18446744073709551615","page":"64","narrow":7,"nested":["18446744073709551615",null],"bytes":[1,2]})
        );
    }
}
