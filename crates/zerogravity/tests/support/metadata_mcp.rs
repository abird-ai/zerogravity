//! Called by the separately built metadata observer against the real rich host.
use rmcp::{
    ClientLifecycleMode, ClientServiceExt, RoleClient,
    model::{ProtocolVersion, ReadResourceRequestParams},
    service::RunningService,
};
use serde_json::Value;
use std::time::Duration;
use zerogravity::{
    authoring::RevisionRef,
    client::{
        ControlClient,
        adapter::{Query, QueryResult, TaskOperationState},
    },
    mcp::Server,
    service::OperationId,
};

async fn bounded<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(10), future)
        .await
        .expect("unequal-build MCP metadata deadline")
}

// Compare with the typed oracle without coercing text fields or losing integer
// precision. Every string-encoded integer must have canonical decimal spelling.
fn same(actual: &Value, expected: &Value) {
    match (actual, expected) {
        (Value::Object(actual), Value::Object(expected)) => {
            assert_eq!(actual.len(), expected.len());
            for (key, value) in expected {
                same(actual.get(key).expect("native field"), value);
            }
        }
        (Value::Array(actual), Value::Array(expected)) => {
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(expected) {
                same(actual, expected);
            }
        }
        (Value::String(actual), Value::Number(expected)) => {
            assert_eq!(
                Some(actual.as_str()),
                expected.as_u64().map(|n| n.to_string()).as_deref()
            );
        }
        _ => assert_eq!(actual, expected),
    }
}

async fn read(remote: &RunningService<RoleClient, ()>, uri: String) -> Value {
    let response = bounded(remote.read_resource(ReadResourceRequestParams::new(uri.clone())))
        .await
        .unwrap();
    let response = serde_json::to_value(response).unwrap();
    assert_eq!(response["contents"][0]["uri"], uri);
    serde_json::from_str(response["contents"][0]["text"].as_str().unwrap()).unwrap()
}

fn id(actual: &Value, expected: u64) {
    assert_eq!(actual.as_str(), Some(expected.to_string().as_str()));
}

pub async fn verify(
    control: ControlClient,
    region_operation_id: OperationId,
    model_revision: RevisionRef,
) {
    let operation = bounded(control.operation(region_operation_id))
        .await
        .unwrap();
    assert!(matches!(
        &operation.state,
        TaskOperationState::RegionSucceeded(_)
    ));
    let revision = bounded(control.query(Query::ModelRevision {
        reference: model_revision,
    }))
    .await
    .unwrap();
    let (wire, transport) = tokio::io::duplex(4096);
    let (read_half, write_half) = tokio::io::split(transport);
    let host = tokio::spawn(Server::from_control(control.clone()).serve(read_half, write_half));
    let remote = bounded(().serve_with_lifecycle(
        wire,
        ClientLifecycleMode::Discover {
            preferred_versions: vec![ProtocolVersion::V_2026_07_28],
        },
    ))
    .await
    .unwrap();
    let tools = bounded(remote.list_tools(None)).await.unwrap();
    let host = bounded(host).await.unwrap().unwrap();
    assert_eq!(
        tools
            .tools
            .iter()
            .map(|tool| tool.name.as_ref())
            .collect::<Vec<_>>(),
        ["capabilities", "query"]
    );
    let query = tools
        .tools
        .iter()
        .find(|tool| tool.name == "query")
        .unwrap();
    let variants = query
        .input_schema
        .get("oneOf")
        .or_else(|| query.input_schema.get("anyOf"))
        .and_then(Value::as_array)
        .expect("native query union");
    for kind in ["model_revision", "region"] {
        assert!(
            variants
                .iter()
                .any(|variant| variant["properties"]["kind"]["const"] == kind),
            "portable {kind}"
        );
    }
    let prefix = format!("zg://{}/", control.service_id());
    let resources = bounded(remote.list_resources(None)).await.unwrap();
    assert!(
        resources
            .resources
            .iter()
            .any(|resource| resource.uri == format!("{prefix}model-revisions"))
    );
    let templates = bounded(remote.list_resource_templates(None)).await.unwrap();
    for path in ["operations/{sequence}", "model-revisions/{id}"] {
        assert!(
            templates
                .resource_templates
                .iter()
                .any(|template| template.uri_template == format!("{prefix}{path}"))
        );
    }
    let actual = read(
        &remote,
        format!("{prefix}operations/{}", region_operation_id.sequence()),
    )
    .await;
    id(
        &actual["value"]["id"]["service"],
        region_operation_id.service_id(),
    );
    id(
        &actual["value"]["id"]["sequence"],
        region_operation_id.sequence(),
    );
    same(
        &actual,
        &serde_json::to_value(QueryResult::Operation(operation)).unwrap(),
    );
    let actual = read(
        &remote,
        format!("{prefix}model-revisions/{}", model_revision.id),
    )
    .await;
    id(
        &actual["value"]["reference"]["service_id"],
        model_revision.service_id,
    );
    id(&actual["value"]["reference"]["id"], model_revision.id);
    same(&actual, &serde_json::to_value(revision).unwrap());
    bounded(remote.cancel()).await.unwrap();
    bounded(host.waiting()).await.unwrap();
}
