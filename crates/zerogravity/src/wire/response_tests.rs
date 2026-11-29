use super::*;
use crate::client::adapter::{
    CommandResult, Durability, DurableCommand, ManagementOutcome, QueryResult, ResourceOperation,
    TaskOperation, TaskOperationState,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
struct Scalars {
    wide: u64,
    size: usize,
    narrow: u32,
    text: String,
}

#[derive(Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Internal {
    Scalars { value: Scalars },
}

#[derive(Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
enum Adjacent {
    Internal(Internal),
}

fn scalars() -> Scalars {
    Scalars {
        wide: u64::MAX,
        size: usize::MAX,
        narrow: u32::MAX,
        text: u64::MAX.to_string(),
    }
}

#[test]
fn response_decodes_nested_tagged_values_without_coercing_text() {
    let original = Adjacent::Internal(Internal::Scalars { value: scalars() });
    let encoded = encode(&original).unwrap();
    let values = &encoded["value"]["value"];
    assert_eq!(values["wide"], u64::MAX.to_string());
    assert_eq!(values["size"], usize::MAX.to_string());
    assert_eq!(values["narrow"], u32::MAX);
    assert_eq!(values["text"], u64::MAX.to_string());
    assert_eq!(decode_response::<Adjacent>(encoded).unwrap(), original);
}

#[test]
fn response_rejects_noncanonical_full_width_and_narrow_values() {
    let encoded = encode(&scalars()).unwrap();
    let invalid = [
        json!(""),
        json!("00"),
        json!("01"),
        json!("+1"),
        json!("-1"),
        json!(" 1"),
        json!("1.0"),
        json!("18446744073709551616"),
        json!(true),
        json!(1),
    ];
    for field in ["wide", "size"] {
        for value in &invalid {
            let mut candidate = encoded.clone();
            candidate[field] = value.clone();
            assert!(
                decode_response::<Scalars>(candidate).is_err(),
                "{field}: {value}"
            );
        }
    }
    for value in [json!("1"), json!(true), json!(u64::MAX)] {
        let mut candidate = encoded.clone();
        candidate["narrow"] = value;
        assert!(decode_response::<Scalars>(candidate).is_err());
    }
    let mut zero = encoded;
    zero["wide"] = json!("0");
    zero["size"] = json!("0");
    let decoded: Scalars = decode_response(zero).unwrap();
    assert_eq!((decoded.wide, decoded.size), (0, 0));
}

#[test]
fn response_round_trips_original_operation_and_command_results() {
    let id = serde_json::from_value(json!({"service": u64::MAX, "sequence": u64::MAX})).unwrap();
    let original = QueryResult::Operation(TaskOperation {
        id,
        durability: Durability::Ephemeral,
        cancellation_requested: false,
        state: TaskOperationState::ManagementSucceeded(ManagementOutcome::Cached {
            snapshot: "001234".into(),
            bytes: u64::MAX,
            files: usize::MAX,
            payload_verified: false,
        }),
    });
    let decoded: QueryResult = decode_response(encode(&original).unwrap()).unwrap();
    assert_eq!(
        serde_json::to_value(decoded).unwrap(),
        serde_json::to_value(original).unwrap()
    );
    let original = CommandResult::Accepted(id);
    let decoded: CommandResult = decode_response(encode(&original).unwrap()).unwrap();
    assert_eq!(
        serde_json::to_value(decoded).unwrap(),
        serde_json::to_value(original).unwrap()
    );
}

#[test]
fn capabilities_decode_richer_host_metadata_vocabulary() {
    let service = crate::Service::embedded_blocking().unwrap();
    let adapter = service.client().restricted(Default::default());
    let QueryResult::Capabilities(mut capabilities) = adapter.query(Query::Capabilities).unwrap()
    else {
        panic!("capabilities result expected");
    };
    capabilities.durable_commands.extend([
        DurableCommand::SaveModelRecipe,
        DurableCommand::SaveMappingRecipe,
        DurableCommand::PrepareMapping,
    ]);
    capabilities
        .resource_operations
        .push(ResourceOperation::EstimatePreparedRegion);
    let encoded = encode(&QueryResult::Capabilities(capabilities)).unwrap();
    let decoded: QueryResult = decode_response(encoded.clone()).unwrap();
    assert_eq!(encode(&decoded).unwrap(), encoded);
}

#[test]
fn response_mode_preserves_request_integer_policy() {
    let request = Query::Models {
        after: Some(u64::MAX),
        limit: usize::MAX,
    };
    let encoded = request_query(&request).unwrap();
    assert_eq!(encoded["after"], u64::MAX.to_string());
    assert_eq!(encoded["limit"], json!(usize::MAX));
    decode_query(encoded.as_object().unwrap().clone()).unwrap();
    let mut invalid = encoded;
    invalid["limit"] = json!(usize::MAX.to_string());
    assert!(decode_query(invalid.as_object().unwrap().clone()).is_err());
}

#[test]
fn response_round_trips_original_flattened_observation_pages() {
    use crate::client::{ObservationCursor, ObservationEvent, ObservationKind, ObservationPage};
    use crate::service::OperationKind;

    let id = serde_json::from_value(json!({"service": u64::MAX, "sequence": u64::MAX})).unwrap();
    let original = ObservationPage {
        events: vec![
            ObservationEvent {
                sequence: 5,
                timestamp_unix_ms: u64::MAX,
                kind: ObservationKind::OperationFinished {
                    id,
                    kind: OperationKind::Settings,
                    success: true,
                },
            },
            ObservationEvent {
                sequence: 6,
                timestamp_unix_ms: u64::MAX - 1,
                kind: ObservationKind::RequestAccepted {
                    registration_id: u64::MAX,
                },
            },
        ],
        next: ObservationCursor {
            service_id: u64::MAX,
            next_sequence: 7,
        },
        missed: 3,
        more: false,
    };
    let schema = serde_json::to_value(schemars::schema_for!(ObservationPage)).unwrap();
    let items = &schema["properties"]["events"]["items"];
    let event_schema = items
        .get("$ref")
        .and_then(Value::as_str)
        .and_then(|reference| reference.strip_prefix('#'))
        .and_then(|pointer| schema.pointer(pointer))
        .unwrap_or(items);
    assert!(
        event_schema
            .get("oneOf")
            .or_else(|| event_schema.get("anyOf"))
            .is_some()
    );
    assert_eq!(event_schema["properties"]["sequence"]["format"], "uint64");
    assert_eq!(
        event_schema["properties"]["timestamp_unix_ms"]["format"],
        "uint64"
    );

    let encoded = encode(&original).unwrap();
    assert_eq!(encoded["events"][0]["sequence"], "5");
    assert_eq!(
        encoded["events"][0]["timestamp_unix_ms"],
        u64::MAX.to_string()
    );
    assert_eq!(encoded["events"][0]["kind"], "operation_finished");
    let decoded: ObservationPage = decode_response(encoded.clone())
        .unwrap_or_else(|error| panic!("ObservationPage response: {error}"));
    assert_eq!(decoded, original);
    let query = QueryResult::Observations(original);
    let decoded: QueryResult = decode_response(encode(&query).unwrap())
        .unwrap_or_else(|error| panic!("QueryResult observation response: {error}"));
    assert_eq!(
        serde_json::to_value(decoded).unwrap(),
        serde_json::to_value(query).unwrap()
    );

    for field in ["sequence", "timestamp_unix_ms"] {
        let mut malformed = encoded.clone();
        malformed["events"][0][field] = json!("01");
        assert!(
            decode_response::<ObservationPage>(malformed).is_err(),
            "{field}"
        );
    }
}
