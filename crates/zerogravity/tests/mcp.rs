//! Actual rmcp client over the newline-framed SDK transport; no subprocess or weights acquired.
#![cfg(feature = "mcp")]

use std::time::Duration;

#[cfg(all(feature = "acquisition", target_os = "linux"))]
#[path = "support/mcp_acquisition.rs"]
mod acquisition;
#[path = "support/mcp_notifications.rs"]
mod notifications;
#[path = "support/mcp_resources.rs"]
mod resources;

use rmcp::{
    ClientLifecycleMode, ClientServiceExt, RoleClient,
    model::{CallToolRequestParams, CallToolResult},
    service::RunningService,
};
use serde_json::{Value, json};
use zerogravity::{
    Service,
    authoring::{DraftRef, RevisionRef, TaskBinding, TaskDefinition, TaskEdit},
    client::{
        ModelReference,
        adapter::{
            Command, Grants, ManagementCommand, ManagementContext, ManagementOutcome, Query,
            SettingsChange, TaskOperationState,
        },
    },
    mcp::{RunningServer, Server},
    pipelines::{Config, ModelInstance, Pipeline, PipelineEdge, PipelineNode, ValueKind},
};

type Remote = RunningService<RoleClient, ()>;

struct GateWrite<W> {
    write: W,
    blocked: std::sync::Arc<std::sync::atomic::AtomicBool>,
    observed: std::sync::Arc<tokio::sync::Notify>,
}

impl<W: tokio::io::AsyncWrite + Unpin> tokio::io::AsyncWrite for GateWrite<W> {
    fn poll_write(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        bytes: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        if self.blocked.load(std::sync::atomic::Ordering::Acquire) {
            self.observed.notify_one();
            return std::task::Poll::Pending;
        }
        std::pin::Pin::new(&mut self.write).poll_write(cx, bytes)
    }

    fn poll_flush(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        if self.blocked.load(std::sync::atomic::Ordering::Acquire) {
            return std::task::Poll::Pending;
        }
        std::pin::Pin::new(&mut self.write).poll_flush(cx)
    }

    fn poll_shutdown(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        if self.blocked.load(std::sync::atomic::Ordering::Acquire) {
            return std::task::Poll::Pending;
        }
        std::pin::Pin::new(&mut self.write).poll_shutdown(cx)
    }
}

async fn connect(server: Server) -> (Remote, RunningServer) {
    // Small duplex capacity also exercises partial reads/writes and backpressure.
    let (wire, transport) = tokio::io::duplex(4096);
    let (read, write) = tokio::io::split(transport);
    let host = tokio::spawn(server.serve(read, write));
    let remote = tokio::time::timeout(
        Duration::from_secs(10),
        ().serve_with_lifecycle(
            wire,
            ClientLifecycleMode::Discover {
                preferred_versions: vec![rmcp::model::ProtocolVersion::V_2026_07_28],
            },
        ),
    )
    .await
    .expect("MCP initialization deadline")
    .expect("rmcp initialized client");
    // Current MCP discovery completes before the server's first ordinary request.
    tokio::time::timeout(Duration::from_secs(10), remote.list_tools(None))
        .await
        .expect("first current-protocol request deadline")
        .expect("current-protocol tool discovery");
    let host = host.await.unwrap().expect("SDK host initialized");
    assert_eq!(
        remote
            .peer_info()
            .expect("MCP server discovery")
            .protocol_version,
        rmcp::model::ProtocolVersion::V_2026_07_28
    );
    (remote, host)
}

fn full_grants() -> Grants {
    Grants {
        observe: true,
        author: true,
        prepare: true,
        activate: true,
        private_details: true,
        run: true,
        manage_models: true,
        manage_sources: true,
        manage_settings: true,
        manage_listeners: true,
        maintain_cache: true,
        ..Grants::default()
    }
}

fn fixture_reference(service_id: u64, registration_id: u64, alias: String) -> ModelReference {
    serde_json::from_value(json!({
        "service_id": service_id,
        "registration_id": registration_id,
        "alias": alias,
    }))
    .unwrap()
}

fn definition(reference: ModelReference) -> TaskDefinition {
    TaskDefinition {
        graph: Config {
            models: vec![ModelInstance {
                id: "writer".into(),
                target: "qwen3.5-0.8b".into(),
                source: None,
                model_config: None,
                tokenizer: None,
                snapshot: None,
                native_artifacts: None,
            }],
            pipelines: vec![Pipeline {
                name: "chat".into(),
                input: ValueKind::Text,
                output: ValueKind::Text,
                realtime: false,
                chat_context: None,
                steps: vec![PipelineNode {
                    id: "answer".into(),
                    kind: "llm".into(),
                    model: Some("writer".into()),
                }],
                links: vec![
                    PipelineEdge {
                        from: "input.value".into(),
                        to: "answer.text".into(),
                    },
                    PipelineEdge {
                        from: "answer.text".into(),
                        to: "output.value".into(),
                    },
                ],
            }],
            routes: vec![],
        },
        pipeline: "chat".into(),
        bindings: vec![TaskBinding {
            model: "writer".into(),
            reference,
        }],
    }
}

// These controlled fixture requests contain only unsigned reference/generation numbers.
// Their wire spelling is asserted independently of the production MCP serializer.
fn wire(mut value: Value) -> Value {
    match &mut value {
        Value::Number(number) => {
            value = Value::String(number.as_u64().expect("unsigned fixture field").to_string());
        }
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

fn native(mut value: Value) -> Value {
    match &mut value {
        Value::String(text) => {
            if let Ok(number) = text.parse::<u64>() {
                assert_eq!(*text, number.to_string(), "canonical decimal");
                value = number.into();
            }
        }
        Value::Array(values) => {
            for child in values {
                *child = native(child.take());
            }
        }
        Value::Object(values) => {
            for child in values.values_mut() {
                *child = native(child.take());
            }
        }
        _ => {}
    }
    value
}

async fn call(remote: &Remote, name: &'static str, arguments: Value) -> CallToolResult {
    tokio::time::timeout(
        Duration::from_secs(10),
        remote.call_tool(
            CallToolRequestParams::new(name)
                .with_arguments(arguments.as_object().expect("tool arguments").clone()),
        ),
    )
    .await
    .expect("MCP tool response deadline")
    .expect("valid protocol tool request")
}

async fn success(remote: &Remote, name: &'static str, arguments: Value) -> Value {
    let result = call(remote, name, arguments).await;
    assert_ne!(result.is_error, Some(true), "{result:?}");
    result.structured_content.expect("owned structured result")
}

async fn command(remote: &Remote, request: Command) -> Value {
    success(
        remote,
        "command",
        wire(serde_json::to_value(request).unwrap()),
    )
    .await
}

async fn query(remote: &Remote, request: Query) -> Value {
    success(
        remote,
        "query",
        wire(serde_json::to_value(request).unwrap()),
    )
    .await
}

async fn terminal(remote: &Remote, id: Value) -> TaskOperationState {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    loop {
        let result = success(remote, "query", json!({"kind": "operation", "id": id})).await;
        let operation: zerogravity::client::adapter::TaskOperation =
            serde_json::from_value(native(result["value"].clone())).unwrap();
        match operation.state {
            TaskOperationState::Queued | TaskOperationState::Running => {}
            state => return state,
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "original operation deadline"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn protocol_code(error: rmcp::ServiceError) -> i32 {
    match error {
        rmcp::ServiceError::McpError(error) => error.code.0,
        other => panic!("expected JSON-RPC protocol error: {other:?}"),
    }
}

#[tokio::test]
async fn sdk_mcp_authoring_permissions_exact_wire_and_disconnected_operation_continuity() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let adapter = client.restricted_scoped(full_grants(), "mcp-qualification");
    let (remote, host) = connect(Server::from_adapter(adapter.clone())).await;
    let first = remote.list_tools(None).await.unwrap();
    assert_eq!(
        first
            .tools
            .iter()
            .map(|tool| tool.name.as_ref())
            .collect::<Vec<_>>(),
        ["capabilities", "query", "command"]
    );
    assert_eq!(
        serde_json::to_value(&first).unwrap(),
        serde_json::to_value(remote.list_tools(None).await.unwrap()).unwrap()
    );
    let capabilities = success(&remote, "capabilities", json!({})).await;
    let service_id = capabilities["value"]["service_id"]
        .as_str()
        .expect("lossless service ID")
        .parse()
        .unwrap();
    assert!(
        capabilities["value"]["grants"]["activate"]
            .as_bool()
            .unwrap()
    );

    // A valid native recipe with an unavailable registration: authoring succeeds,
    // preparation retains the real native refusal in the original operation store.
    let original = definition(fixture_reference(
        service_id,
        u64::MAX,
        "unavailable".into(),
    ));
    let created = command(
        &remote,
        Command::CreateDraft {
            definition: original.clone(),
        },
    )
    .await;
    assert_eq!(created["kind"], "draft");
    let draft: DraftRef = serde_json::from_value(native(created["value"].clone())).unwrap();
    assert_eq!(created["value"]["id"], draft.id.to_string());
    let observed = query(&remote, Query::Draft { reference: draft }).await;
    assert_eq!(
        observed,
        json!({"kind": "draft", "value": wire(serde_json::to_value(&original).unwrap())})
    );
    assert_eq!(
        observed["value"]["bindings"][0]["reference"]["registration_id"],
        u64::MAX.to_string()
    );

    let edited = command(
        &remote,
        Command::EditDraft {
            reference: draft,
            edits: vec![TaskEdit::Bindings(original.bindings.clone())],
        },
    )
    .await;
    let edited: DraftRef = serde_json::from_value(native(edited["value"].clone())).unwrap();
    assert_eq!(edited.version, draft.version + 1);
    let stale = call(
        &remote,
        "command",
        wire(serde_json::to_value(Command::FreezeDraft { reference: draft }).unwrap()),
    )
    .await;
    assert_eq!(stale.is_error, Some(true));
    assert_eq!(stale.structured_content.unwrap()["error"]["status"], 409);
    let frozen = command(&remote, Command::FreezeDraft { reference: edited }).await;
    let revision: RevisionRef = serde_json::from_value(native(frozen["value"].clone())).unwrap();
    let accepted = command(
        &remote,
        Command::PrepareTask {
            reference: revision,
        },
    )
    .await;
    assert_eq!(accepted["kind"], "accepted");
    let id = accepted["value"].clone();

    // Disconnecting the adapter does not cancel an already accepted Service operation.
    remote.cancel().await.unwrap();
    tokio::time::timeout(Duration::from_secs(10), host.waiting())
        .await
        .unwrap()
        .unwrap();
    assert!(!client.inspect().unwrap().runtime.status.closed);
    let (remote, host) = connect(Server::from_adapter(adapter)).await;
    let TaskOperationState::Failed(error) = terminal(&remote, id.clone()).await else {
        panic!("unavailable original registration must fail preparation");
    };
    assert_ne!(error.code.as_ref(), "permission_denied");
    let native_id = serde_json::from_value(native(id)).unwrap();
    assert!(matches!(
        client.operations().get(native_id).unwrap().state,
        zerogravity::service::OperationState::Completed(_)
    ));
    let binding = query(
        &remote,
        Query::TaskBinding {
            name: "assistant".into(),
        },
    )
    .await;
    assert_eq!(binding["value"]["reference"]["generation"], "0");
    assert!(binding["value"]["task"].is_null());

    let (observer, observer_host) = connect(Server::new(client.clone())).await;
    assert_eq!(
        observer
            .list_tools(None)
            .await
            .unwrap()
            .tools
            .iter()
            .map(|tool| tool.name.as_ref())
            .collect::<Vec<_>>(),
        ["capabilities", "query"]
    );
    let denied = call(
        &observer,
        "command",
        wire(
            serde_json::to_value(Command::CreateDraft {
                definition: original,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_eq!(denied.is_error, Some(true));
    let denied = denied.structured_content.unwrap();
    assert_eq!(denied["error"]["code"], "permission_denied");
    assert!(denied["error"].get("private_detail").is_none());
    assert!(!denied.to_string().contains("unavailable"));
    observer.cancel().await.unwrap();
    observer_host.waiting().await.unwrap();

    let (preparer, preparer_host) = connect(Server::from_adapter(client.restricted(Grants {
        observe: true,
        prepare: true,
        ..Default::default()
    })))
    .await;
    let denied = call(
        &preparer,
        "command",
        json!({
            "kind": "activate_task",
            "name": "assistant",
            "reference": {
                "service_id": service_id.to_string(),
                "preparation_id": u64::MAX.to_string(),
                "revision": frozen["value"],
            },
            "expected_generation": "0",
        }),
    )
    .await;
    assert_eq!(denied.is_error, Some(true));
    assert_eq!(
        denied.structured_content.unwrap()["error"]["code"],
        "permission_denied"
    );
    // Dropping a host also preserves the original Service and its authoring state.
    drop(preparer_host);
    tokio::time::timeout(Duration::from_secs(10), preparer.waiting())
        .await
        .unwrap()
        .unwrap();
    assert!(client.drafts().revision(revision).is_ok());
    for _ in 0..20 {
        assert_eq!(
            query(&remote, Query::TaskBindings).await["kind"],
            "task_bindings"
        );
    }

    for (name, arguments, code) in [
        ("query", json!({"kind": "future_unknown_query"}), -32602),
        (
            "query",
            json!({"kind": "draft", "reference": {"service_id": service_id, "id": "1", "version": "1"}}),
            -32602,
        ),
        (
            "command",
            json!({"kind": "prepare_task", "reference": frozen["value"], "grants": {"prepare": true}}),
            -32602,
        ),
        ("future_tool", json!({}), -32601),
    ] {
        let error = remote
            .call_tool(
                CallToolRequestParams::new(name)
                    .with_arguments(arguments.as_object().unwrap().clone()),
            )
            .await
            .unwrap_err();
        assert_eq!(protocol_code(error), code);
    }
    remote.cancel().await.unwrap();
    host.waiting().await.unwrap();
    service.shutdown().await.unwrap();
    assert!(client.inspect().unwrap().runtime.status.closed);
}

#[tokio::test]
async fn sdk_mcp_bounded_arguments_results_and_joined_host_close() {
    let service = Service::builder()
        .authoring_limits(zerogravity::authoring::AuthoringLimits {
            max_count: 64,
            max_bytes: 8 * 1024 * 1024,
        })
        .build()
        .await
        .unwrap();
    let client = service.client();
    let adapter = client.restricted(full_grants());
    let (remote, host) = connect(Server::from_adapter(adapter.clone())).await;
    let capabilities = success(&remote, "capabilities", json!({})).await;
    let service_id = capabilities["value"]["service_id"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    let error = remote
        .call_tool(
            CallToolRequestParams::new("query").with_arguments(
                json!({"kind": "task_binding", "name": "x".repeat(4 * 1024 * 1024 + 1)})
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
        )
        .await
        .unwrap_err();
    assert_eq!(protocol_code(error), -32602);
    assert_eq!(
        query(&remote, Query::TaskBindings).await["kind"],
        "task_bindings"
    );

    // Native storage can hold more than the MCP output budget. The projection
    // refuses the oversized result without losing the stored native definition.
    let big = definition(fixture_reference(
        service_id,
        1,
        "x".repeat(4 * 1024 * 1024 + 1024),
    ));
    let draft = client.drafts().create(big).unwrap();
    let oversized = remote
        .call_tool(
            CallToolRequestParams::new("query").with_arguments(
                wire(serde_json::to_value(Query::Draft { reference: draft }).unwrap())
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
        )
        .await;
    let oversized = oversized.unwrap();
    assert_eq!(oversized.is_error, Some(true));
    assert!(serde_json::to_vec(&oversized).unwrap().len() < 4096);
    assert_eq!(
        oversized.structured_content.unwrap()["error"]["code"],
        "mcp_result_too_large"
    );
    assert!(client.drafts().get(draft).is_ok());
    assert_eq!(
        query(&remote, Query::TaskBindings).await["kind"],
        "task_bindings"
    );
    tokio::time::timeout(Duration::from_secs(10), host.shutdown())
        .await
        .unwrap()
        .unwrap();
    assert!(!client.inspect().unwrap().runtime.status.closed);
    drop(remote);
    client.drafts().remove(draft).unwrap();

    // A peer that stops reading cannot keep explicit adapter shutdown waiting forever.
    let (wire, transport) = tokio::io::duplex(4096);
    let (read, write) = tokio::io::split(transport);
    let blocked = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let observed = std::sync::Arc::new(tokio::sync::Notify::new());
    let gated = GateWrite {
        write,
        blocked: blocked.clone(),
        observed: observed.clone(),
    };
    let starting = tokio::spawn(Server::from_adapter(adapter.clone()).serve(read, gated));
    let remote = tokio::time::timeout(
        Duration::from_secs(10),
        ().serve_with_lifecycle(
            wire,
            ClientLifecycleMode::Discover {
                preferred_versions: vec![rmcp::model::ProtocolVersion::V_2026_07_28],
            },
        ),
    )
    .await
    .unwrap()
    .unwrap();
    tokio::time::timeout(Duration::from_secs(10), remote.list_tools(None))
        .await
        .unwrap()
        .unwrap();
    let host = starting.await.unwrap().unwrap();
    blocked.store(true, std::sync::atomic::Ordering::Release);
    let peer = remote.peer().clone();
    let pending = tokio::spawn(async move {
        peer.call_tool(CallToolRequestParams::new("capabilities"))
            .await
    });
    tokio::time::timeout(Duration::from_secs(2), observed.notified())
        .await
        .expect("actual response reached the stalled writer");
    let closed = tokio::time::timeout(Duration::from_secs(9), host.shutdown())
        .await
        .expect("bounded adapter shutdown");
    assert!(
        matches!(
            closed,
            Err(zerogravity::mcp::Error::Io {
                kind: std::io::ErrorKind::TimedOut,
                ..
            })
        ),
        "{closed:?}"
    );
    remote.cancel().await.unwrap();
    assert!(
        tokio::time::timeout(Duration::from_secs(2), pending)
            .await
            .unwrap()
            .unwrap()
            .is_err()
    );
    assert!(!client.inspect().unwrap().runtime.status.closed);

    // An oversized newline frame before initialization must terminate promptly.
    let (mut wire, transport) = tokio::io::duplex(4096);
    let (read, write) = tokio::io::split(transport);
    let host = tokio::spawn(Server::from_adapter(adapter).serve(read, write));
    use tokio::io::AsyncWriteExt;
    let send = tokio::spawn(async move {
        let _ = wire
            .write_all(&vec![b' '; 4 * 1024 * 1024 + 64 * 1024 + 1])
            .await;
        let _ = wire.shutdown().await;
    });
    assert!(
        tokio::time::timeout(Duration::from_secs(10), host)
            .await
            .unwrap()
            .unwrap()
            .is_err()
    );
    send.await.unwrap();
    service.shutdown().await.unwrap();
}

#[cfg(all(feature = "cpu", feature = "text", feature = "cache"))]
#[tokio::test]
#[ignore = "existing authorized local Qwen 0.8B GGUF; run alone with --exact; no download"]
async fn cached_cpu_mcp_preparation_activation_and_original_model_retirement() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let source = std::path::PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/models/qwen35-0.8b/model.gguf"
    ));
    let (remote, host) = connect(Server::from_adapter(client.restricted(full_grants()))).await;
    let loaded = command(
        &remote,
        Command::Management {
            command: ManagementCommand::LoadModel {
                source: source.to_string_lossy().into(),
            },
        },
    )
    .await;
    let TaskOperationState::ManagementSucceeded(ManagementOutcome::Models(models)) =
        terminal(&remote, loaded["value"].clone()).await
    else {
        panic!("MCP load should retain exact original registration");
    };
    assert_eq!(models.len(), 1);
    let model = client.model(models[0].clone()).unwrap();
    let owner = client.runtime().models().resolve(&models[0].alias).unwrap();
    let weak = std::sync::Arc::downgrade(owner.prepared());
    drop(owner);
    let input = "Continue: 1, 2, 3,";
    let baseline = model.run(input).chat(false).max_tokens(2).await.unwrap();
    let created = command(
        &remote,
        Command::CreateDraft {
            definition: definition(model.reference()),
        },
    )
    .await;
    let draft = serde_json::from_value(native(created["value"].clone())).unwrap();
    let frozen = command(&remote, Command::FreezeDraft { reference: draft }).await;
    let revision = serde_json::from_value(native(frozen["value"].clone())).unwrap();
    let accepted = command(
        &remote,
        Command::PrepareTask {
            reference: revision,
        },
    )
    .await;
    let TaskOperationState::Succeeded(snapshot) =
        terminal(&remote, accepted["value"].clone()).await
    else {
        panic!("actual prepared task");
    };
    assert_eq!(snapshot.stages[0].model, model.reference());
    assert_eq!(
        query(
            &remote,
            Query::Task {
                reference: snapshot.reference
            }
        )
        .await["value"]["reference"],
        wire(serde_json::to_value(snapshot.reference).unwrap())
    );
    let activation = command(
        &remote,
        Command::ActivateTask {
            name: "assistant".into(),
            reference: snapshot.reference,
            expected_generation: 0,
        },
    )
    .await;
    assert_eq!(activation["kind"], "accepted");
    // Drop the MCP connection immediately after acceptance, before observing completion.
    remote.cancel().await.unwrap();
    host.waiting().await.unwrap();
    let (remote, host) = connect(Server::from_adapter(client.restricted(full_grants()))).await;
    let TaskOperationState::BindingSucceeded(active) =
        terminal(&remote, activation["value"].clone()).await
    else {
        panic!("original native activation retained after MCP disconnect");
    };
    assert_eq!(active.task, Some(snapshot.reference));
    assert_eq!(active.reference.generation, 1);
    let task = client.task(snapshot.reference).unwrap();
    let accepted_run = success(&remote, "command", json!({
        "kind":"run", "request": {
            "target": {"kind":"task", "reference": wire(serde_json::to_value(snapshot.reference).unwrap())},
            "input": input, "max_tokens": 2, "max_result_bytes": 65536, "chat": false
        }
    })).await;
    // Disconnect without a public foreground handle; Service keeps the native receipt.
    remote.cancel().await.unwrap();
    host.waiting().await.unwrap();
    let (remote, host) = connect(Server::from_adapter(client.restricted(full_grants()))).await;
    let TaskOperationState::RunSucceeded(remote_run) =
        terminal(&remote, accepted_run["value"].clone()).await
    else {
        panic!("accepted Service-owned run must survive MCP disconnect");
    };
    let actual = task.run(input).max_tokens(2).await.unwrap();
    assert_eq!(remote_run.text, actual.text());
    assert_eq!(remote_run.usage, *actual.usage());
    assert_eq!(remote_run.finish_reason, actual.finish_reason);
    let private_denied = client.restricted(Grants {
        observe: true,
        run: true,
        ..Default::default()
    });
    let run_id = serde_json::from_value(native(accepted_run["value"].clone())).unwrap();
    assert_eq!(
        private_denied
            .query(Query::Operation { id: run_id })
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );
    #[cfg(feature = "serve")]
    {
        let listening = command(
            &remote,
            Command::Management {
                command: ManagementCommand::StartListener {
                    reference: model.reference(),
                    address: "127.0.0.1:0".parse().unwrap(),
                },
            },
        )
        .await;
        let TaskOperationState::ManagementSucceeded(ManagementOutcome::Listener {
            reference, ..
        }) = terminal(&remote, listening["value"].clone()).await
        else {
            panic!("original listener")
        };
        assert_ne!(reference.address.port(), 0);
        let stopped = command(
            &remote,
            Command::Management {
                command: ManagementCommand::StopListener { reference },
            },
        )
        .await;
        assert!(matches!(
            terminal(&remote, stopped["value"].clone()).await,
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Done)
        ));
    }
    assert_eq!(actual.text(), baseline.text());
    assert_eq!(
        baseline.usage().scope,
        zerogravity::client::UsageScope::Model
    );
    let mut expected_usage = baseline.usage().clone();
    expected_usage.scope = zerogravity::client::UsageScope::FinalStage;
    assert_eq!(actual.usage(), &expected_usage);
    assert_eq!(actual.finish_reason, baseline.finish_reason);
    assert_eq!(
        model.reference(),
        client
            .resolve(&model.reference().alias)
            .unwrap()
            .reference()
    );
    assert!(weak.upgrade().is_some());
    let deactivation = command(
        &remote,
        Command::DeactivateTask {
            reference: active.reference,
        },
    )
    .await;
    assert!(matches!(
        terminal(&remote, deactivation["value"].clone()).await,
        TaskOperationState::BindingSucceeded(_)
    ));
    command(
        &remote,
        Command::ForgetTask {
            reference: snapshot.reference,
        },
    )
    .await;
    drop(task);
    let unloaded = command(
        &remote,
        Command::Management {
            command: ManagementCommand::UnloadModel {
                reference: model.reference(),
            },
        },
    )
    .await;
    assert!(matches!(
        terminal(&remote, unloaded["value"].clone()).await,
        TaskOperationState::ManagementSucceeded(ManagementOutcome::Done)
    ));
    remote.cancel().await.unwrap();
    host.waiting().await.unwrap();
    drop(model);
    assert!(weak.upgrade().is_none(), "original prepared owner retired");
    service.shutdown().await.unwrap();
    assert!(client.inspect().unwrap().runtime.status.closed);
}

#[tokio::test]
async fn sdk_mcp_management_schema_and_native_configuration_reconnect() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let root = std::env::temp_dir().join(format!("zg-mcp-config-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let path = root.join("config.yaml");
    std::fs::write(&path, zerogravity::configuration::INITIAL).unwrap();
    let grants = Grants {
        observe: true,
        manage_settings: true,
        ..Default::default()
    };
    let adapter = client
        .restricted(grants)
        .with_management(ManagementContext {
            configuration: Some(
                zerogravity::client::ConfigurationTarget::new(path.clone(), true).unwrap(),
            ),
            cache_root: None,
        });
    let (remote, host) = connect(Server::from_adapter(adapter.clone())).await;
    let tools = remote.list_tools(None).await.unwrap();
    let schema = &tools
        .tools
        .iter()
        .find(|t| t.name == "command")
        .unwrap()
        .input_schema;
    let management = schema["$defs"]["ManagementCommand"].to_string();
    assert!(management.contains("read_settings") && management.contains("update_settings"));
    assert!(!management.contains("load_model") && !management.contains("reclaim_cache"));
    #[cfg(not(feature = "acquisition"))]
    {
        let schema_json = serde_json::to_string(schema.as_ref()).unwrap();
        assert!(!schema_json.contains("preview_pull") && !schema_json.contains("load_acquired"));
    }
    let denied = call(
        &remote,
        "command",
        json!({"kind":"management", "command":{"kind":"load_model", "source":"private.gguf"}}),
    )
    .await;
    assert_eq!(denied.is_error, Some(true));
    let observed = command(
        &remote,
        Command::Management {
            command: ManagementCommand::ReadSettings,
        },
    )
    .await;
    remote.cancel().await.unwrap();
    host.waiting().await.unwrap();
    let (remote, host) = connect(Server::from_adapter(adapter)).await;
    assert!(matches!(
        terminal(&remote, observed["value"].clone()).await,
        TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings {
            exists: true,
            contents: None
        })
    ));
    let observed_id = serde_json::from_value(native(observed["value"].clone())).unwrap();
    let updated = command(
        &remote,
        Command::Management {
            command: ManagementCommand::UpdateSettings {
                observed: observed_id,
                change: SettingsChange::Set {
                    path: "ui.theme".into(),
                    yaml: "dark".into(),
                },
            },
        },
    )
    .await;
    assert!(matches!(
        terminal(&remote, updated["value"].clone()).await,
        TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings { .. })
    ));
    assert!(std::fs::read_to_string(&path).unwrap().contains("dark"));
    remote.cancel().await.unwrap();
    host.waiting().await.unwrap();
    service.shutdown().await.unwrap();
    std::fs::remove_dir_all(root).unwrap();
}
