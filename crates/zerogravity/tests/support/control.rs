//! Attached-control qualification over existing native and MCP transports.
use super::*;

pub fn same<T: serde::Serialize>(actual: &T, expected: &T) {
    assert_eq!(
        serde_json::to_value(actual).unwrap(),
        serde_json::to_value(expected).unwrap()
    );
}

pub fn accepted(result: CommandResult) -> OperationId {
    let CommandResult::Accepted(id) = result else {
        panic!("accepted original native operation")
    };
    id
}

pub fn read_settings() -> Command {
    Command::Management {
        command: ManagementCommand::ReadSettings,
    }
}

pub async fn terminal(control: &ControlClient, id: OperationId) -> TaskOperation {
    bounded(async {
        loop {
            let operation = control.operation(id).await.unwrap();
            if !matches!(
                operation.state,
                TaskOperationState::Queued | TaskOperationState::Running
            ) {
                return operation;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
}

pub fn definition(service_id: u64) -> zerogravity::authoring::TaskDefinition {
    serde_json::from_value(json!({
        "graph": {
            "models": [{
                "id":"writer", "target":"qwen3.5-0.8b", "source":null,
                "model_config":null, "tokenizer":null, "snapshot":null, "native_artifacts":null
            }],
            "pipelines": [{
                "name":"chat", "input":"text", "output":"text", "realtime":false,
                "chat_context":null,
                "steps":[{"id":"answer","kind":"llm","model":"writer"}],
                "links":[
                    {"from":"input.value","to":"answer.text"},
                    {"from":"answer.text","to":"output.value"}
                ]
            }],
            "routes":[]
        },
        "pipeline":"chat",
        "bindings":[{
            "model":"writer",
            "reference":{"service_id":service_id,"registration_id":u64::MAX,"alias":"unavailable"}
        }]
    }))
    .unwrap()
}

#[cfg(feature = "mcp")]
pub type Remote = rmcp::service::RunningService<rmcp::RoleClient, ()>;

#[cfg(feature = "mcp")]
pub async fn connect_mcp(
    server: zerogravity::mcp::Server,
) -> (Remote, zerogravity::mcp::RunningServer) {
    use rmcp::{ClientLifecycleMode, ClientServiceExt};
    let (wire, transport) = tokio::io::duplex(4096);
    let (read, write) = tokio::io::split(transport);
    let opening = tokio::spawn(server.serve(read, write));
    let remote = bounded(().serve_with_lifecycle(
        wire,
        ClientLifecycleMode::Discover {
            preferred_versions: vec![rmcp::model::ProtocolVersion::V_2026_07_28],
        },
    ))
    .await
    .unwrap();
    bounded(remote.list_tools(None)).await.unwrap();
    let host = bounded(opening).await.unwrap().unwrap();
    (remote, host)
}

#[cfg(feature = "mcp")]
pub async fn mcp_tool(remote: &Remote, name: &'static str, arguments: Value) -> Value {
    let result = bounded(
        remote.call_tool(
            rmcp::model::CallToolRequestParams::new(name)
                .with_arguments(arguments.as_object().unwrap().clone()),
        ),
    )
    .await
    .unwrap();
    assert_ne!(result.is_error, Some(true), "{result:?}");
    result.structured_content.unwrap()
}

#[cfg(feature = "mcp-http")]
pub fn wire(mut value: Value) -> Value {
    match &mut value {
        Value::Number(number) => value = number.as_u64().unwrap().to_string().into(),
        Value::Array(values) => {
            for child in values {
                *child = wire(child.take());
            }
        }
        Value::Object(values) => {
            for child in values.values_mut() {
                *child = wire(child.take());
            }
        }
        _ => {}
    }
    value
}

// The existing HTTP helper imports its parent's concrete MCP host types.
#[cfg(feature = "mcp-http")]
use zerogravity::mcp::{HttpConfig, RunningHttpServer, Server};
#[cfg(feature = "mcp-http")]
#[path = "mcp_http.rs"]
pub mod http_support;
