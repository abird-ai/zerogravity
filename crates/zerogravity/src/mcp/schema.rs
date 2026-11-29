//! Schemas reuse the native request DTOs; only exact integer representation differs.
#[cfg(test)]
use crate::client::adapter::{Command, Query};
use crate::client::adapter::{Grants, ManagementCommand};
use serde_json::{Map, Value};

#[cfg(test)]
use crate::wire::decode;
use crate::wire::{command_native, query_native};
pub(super) use crate::wire::{decode_command, decode_query, encode, fits};
type JsonObject = Map<String, Value>;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authoring::{DraftRef, TaskDefinition};
    use serde::Serialize;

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
