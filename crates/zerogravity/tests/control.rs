//! Typed attached control and MCP share the original Service; no model weights.
#![cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]

#[allow(dead_code)]
#[path = "support/native.rs"]
mod native_support;
#[allow(dead_code)]
#[path = "support/control.rs"]
mod support;

use native_support::{Fixture, bounded, start};
use serde_json::{Value, json};
use std::time::Duration;
use support::*;
use zerogravity::{
    Service,
    client::{
        ControlClient, ControlError,
        adapter::{
            AdapterClient, Command, CommandResult, Grants, ManagementCommand, ManagementContext,
            ManagementOutcome, Query, QueryResult, SettingsChange, TaskOperation,
            TaskOperationState,
        },
    },
    native::{Connection, Endpoint, RunningServer, Server},
    service::OperationId,
};

#[tokio::test]
async fn typed_control_preserves_native_values_outcomes_and_pinned_grants_across_reopen() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let fixture = Fixture::new();
    let grants = Grants {
        author: true,
        prepare: true,
        ..fixture.adapter(&client).grants()
    };
    let adapter = client
        .restricted(grants)
        .with_management(ManagementContext {
            configuration: Some(fixture.target.clone()),
            cache_root: None,
        });
    let direct = ControlClient::from(adapter.clone());
    let endpoint = fixture.endpoint();
    let host = start(Server::from_adapter(adapter.clone()), &endpoint).await;
    let attached = bounded(ControlClient::connect(&endpoint)).await.unwrap();
    assert_eq!(attached.service_id(), direct.service_id());
    assert_eq!(attached.grants(), grants);
    assert!(direct.remote_capabilities().is_none());
    assert_eq!(attached.remote_capabilities().unwrap().grants, grants);
    for query in [Query::Capabilities, Query::Tasks, Query::ObservationStart] {
        same(
            &attached.query(query.clone()).await.unwrap(),
            &direct.query(query).await.unwrap(),
        );
    }
    same(
        &attached.capabilities().await.unwrap(),
        &direct.capabilities().await.unwrap(),
    );

    let definition = definition(attached.service_id());
    let CommandResult::Draft(draft) = attached
        .command(Command::CreateDraft {
            definition: definition.clone(),
        })
        .await
        .unwrap()
    else {
        panic!("native draft")
    };
    same(
        &attached
            .query(Query::Draft { reference: draft })
            .await
            .unwrap(),
        &adapter.query(Query::Draft { reference: draft }).unwrap(),
    );
    let CommandResult::Revision(revision) = direct
        .command(Command::FreezeDraft { reference: draft })
        .await
        .unwrap()
    else {
        panic!("native immutable revision")
    };
    same(
        &attached
            .query(Query::Revision {
                reference: revision,
            })
            .await
            .unwrap(),
        &adapter
            .query(Query::Revision {
                reference: revision,
            })
            .unwrap(),
    );
    let prepare = accepted(
        attached
            .command(Command::PrepareTask {
                reference: revision,
            })
            .await
            .unwrap(),
    );
    let preparation = terminal(&attached, prepare).await;
    assert!(matches!(preparation.state, TaskOperationState::Failed(_)));
    same(&preparation, &terminal(&direct, prepare).await);

    let stream_cursor = attached.observation_start().await.unwrap();
    let read = accepted(attached.command(read_settings()).await.unwrap());
    let original = terminal(&direct, read).await;
    assert!(
        matches!(&original.state, TaskOperationState::ManagementSucceeded(
        ManagementOutcome::Settings { exists: true, contents: Some(contents) }
    ) if contents.contains(native_support::PRIVATE))
    );
    same(&original, &terminal(&attached, read).await);
    let connection = bounded(Connection::connect(&endpoint)).await.unwrap();
    let mut stream = bounded(connection.events(stream_cursor)).await.unwrap();
    assert_eq!(stream.cursor(), stream_cursor);
    let page = bounded(stream.next_page()).await.unwrap().unwrap();
    same(
        &page,
        &direct.observations(stream_cursor, 64).await.unwrap(),
    );
    assert_eq!(stream.cursor(), page.next);
    assert!(
        tokio::time::timeout(Duration::from_millis(20), stream.next_page())
            .await
            .is_err()
    );
    assert_eq!(
        stream.cursor(),
        page.next,
        "cancelling idle delivery preserves cursor"
    );
    stream.close();
    let update = accepted(
        direct
            .command(Command::Management {
                command: ManagementCommand::UpdateSettings {
                    observed: read,
                    change: SettingsChange::Set {
                        path: "ui.theme".into(),
                        yaml: "dark".into(),
                    },
                },
            })
            .await
            .unwrap(),
    );
    let updated = terminal(&attached, update).await;
    assert!(matches!(
        updated.state,
        TaskOperationState::ManagementSucceeded(_)
    ));
    same(&updated, &terminal(&direct, update).await);
    same(
        &attached.cancel(update).await.unwrap(),
        &direct.cancel(update).await.unwrap(),
    );
    let cursor = attached.observation_start().await.unwrap();
    same(
        &attached.observations(cursor, 64).await.unwrap(),
        &direct.observations(cursor, 64).await.unwrap(),
    );

    let missing: OperationId = serde_json::from_value(json!({
        "service": attached.service_id(), "sequence": u64::MAX,
    }))
    .unwrap();
    let expected = adapter.query(Query::Operation { id: missing }).unwrap_err();
    match attached.operation(missing).await.unwrap_err() {
        ControlError::Native(error) => assert_eq!(error, expected),
        error => panic!("native refusal remains distinct: {error:?}"),
    }
    let count = client.operations().list(None, 64).unwrap().entries.len();
    bounded(host.shutdown()).await.unwrap();
    assert!(matches!(
        attached.command(read_settings()).await.unwrap_err(),
        ControlError::Transport(_)
    ));
    assert_eq!(
        client.operations().list(None, 64).unwrap().entries.len(),
        count
    );

    // Same Service/socket, changed authority: old views cannot silently adopt it.
    let changed = Grants {
        author: false,
        prepare: false,
        ..grants
    };
    let new_adapter = client
        .restricted(changed)
        .with_management(ManagementContext {
            configuration: Some(fixture.target.clone()),
            cache_root: None,
        });
    let host = start(Server::from_adapter(new_adapter), &endpoint).await;
    assert!(matches!(
        attached.command(read_settings()).await.unwrap_err(),
        ControlError::Native(_)
    ));
    assert_eq!(
        client.operations().list(None, 64).unwrap().entries.len(),
        count
    );
    let reconnected = bounded(ControlClient::connect(&endpoint)).await.unwrap();
    assert_eq!(reconnected.service_id(), attached.service_id());
    assert_eq!(reconnected.grants(), changed);
    same(&reconnected.operation(read).await.unwrap(), &original);
    let fresh = accepted(reconnected.command(read_settings()).await.unwrap());
    assert_ne!(fresh, read);
    assert!(matches!(
        terminal(&reconnected, fresh).await.state,
        TaskOperationState::ManagementSucceeded(_)
    ));
    assert_eq!(
        client.operations().list(None, 64).unwrap().entries.len(),
        count + 1
    );
    bounded(host.shutdown()).await.unwrap();
    bounded(service.shutdown()).await.unwrap();
}

#[tokio::test]
async fn attached_legacy_quant_is_refused_before_dispatch_but_files_still_reach_host() {
    use zerogravity::client::adapter::{AcquisitionProvider, AcquisitionRequest};
    let service = Service::embedded().await.unwrap();
    let fixture = Fixture::new();
    let endpoint = fixture.endpoint();
    let adapter = service.client().restricted(Grants {
        observe: true,
        preview_acquisition: true,
        acquire: true,
        ..Default::default()
    });
    #[cfg(feature = "acquisition")]
    let adapter = adapter.with_acquisition(zerogravity::client::adapter::AcquisitionContext::new(
        zerogravity::cache::CacheOptions::new(Some(fixture.root.join("cache")), 64 * 1024 * 1024),
    ));
    let host = start(Server::from_adapter(adapter.clone()), &endpoint).await;
    let mut discovery = native_support::info(&endpoint).await;
    bounded(host.shutdown()).await.unwrap();
    discovery["capabilities"]
        .as_object_mut()
        .unwrap()
        .remove("acquisition_quant");
    discovery["capabilities"]["management_commands"] = json!(["preview_pull", "pull"]);
    let peer = native_support::discovery_peer(&endpoint, discovery);
    let attached = bounded(ControlClient::connect(&endpoint)).await.unwrap();
    let listener = bounded(peer).await.unwrap();
    assert!(!attached.remote_capabilities().unwrap().acquisition_quant);
    let quant = AcquisitionRequest::Quant {
        provider: AcquisitionProvider::Github,
        repository: "owner/repo".into(),
        revision: "a".repeat(40),
        tag: "Q4_K_M".into(),
        subfolder: None,
    };
    let preview = |request, offline| Command::Management {
        command: ManagementCommand::PreviewPull { request, offline },
    };
    let pull = |consent| Command::Management {
        command: ManagementCommand::Pull {
            request: quant.clone(),
            consent,
        },
    };
    let refusals = async {
        for (command, code) in [
            (preview(quant.clone(), false), "permission_denied"),
            (
                preview(quant.clone(), true),
                "acquisition_quant_unsupported",
            ),
            (pull(false), "invalid_management_request"),
            (pull(true), "acquisition_quant_unsupported"),
        ] {
            assert!(
                matches!(attached.command(command).await, Err(ControlError::Native(error)) if error.code.as_ref() == code && error.operation.is_none())
            );
        }
        #[cfg(feature = "mcp")]
        {
            let (remote, bridge) =
                connect_mcp(zerogravity::mcp::Server::from_control(attached.clone())).await;
            let arguments = serde_json::to_value(pull(true)).unwrap();
            let result = bounded(
                remote.call_tool(
                    rmcp::model::CallToolRequestParams::new("command")
                        .with_arguments(arguments.as_object().unwrap().clone()),
                ),
            )
            .await
            .unwrap();
            assert_eq!(result.is_error, Some(true));
            assert_eq!(
                result.structured_content.unwrap()["error"]["code"],
                "acquisition_quant_unsupported"
            );
            bounded(remote.cancel()).await.unwrap();
            bounded(bridge.waiting()).await.unwrap();
        }
    };
    tokio::select! {
        biased;
        _ = listener.accept() => panic!("unexpected native exchange for unsupported quant"),
        () = bounded(refusals) => {}
    }
    drop(listener);
    std::fs::remove_file(endpoint.path()).unwrap();
    // Same authenticated Service and grants; the connected client still has the legacy snapshot.
    let host = start(Server::from_adapter(adapter), &endpoint).await;
    let files = AcquisitionRequest::Files {
        provider: AcquisitionProvider::Github,
        repository: "owner/repo".into(),
        revision: "main".into(),
        paths: vec!["LICENSE".into()],
        subfolder: None,
    };
    let result = bounded(attached.command(preview(files, true))).await;
    #[cfg(feature = "acquisition")]
    assert!(matches!(
        terminal(&attached, accepted(result.unwrap())).await.state,
        TaskOperationState::ManagementSucceeded(ManagementOutcome::PullPreview(
            zerogravity::client::adapter::AcquisitionPreview::UnresolvedOffline
        ))
    ));
    #[cfg(not(feature = "acquisition"))]
    assert!(
        matches!(result, Err(ControlError::Native(error)) if error.code.as_ref() == "acquisition_not_compiled")
    );
    bounded(host.shutdown()).await.unwrap();
    bounded(service.shutdown()).await.unwrap();
}

#[cfg(feature = "mcp")]
#[tokio::test]
async fn attached_stdio_tools_resources_subscriptions_and_accepted_work_keep_original_owner() {
    use rmcp::model::{ReadResourceRequestParams, SubscriptionFilter};
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let fixture = Fixture::new();
    let adapter = fixture.adapter(&client);
    let endpoint = fixture.endpoint();
    let native_host = start(Server::from_adapter(adapter.clone()), &endpoint).await;
    let attached = bounded(ControlClient::connect(&endpoint)).await.unwrap();
    let id = attached.service_id();
    let bridge = zerogravity::mcp::Server::from_control(attached.clone());
    let (remote, host) = connect_mcp(bridge).await;
    let tools = bounded(remote.list_tools(None)).await.unwrap();
    assert_eq!(
        tools
            .tools
            .iter()
            .map(|tool| tool.name.as_ref())
            .collect::<Vec<_>>(),
        ["capabilities", "query", "command"]
    );
    let schema = serde_json::to_value(tools).unwrap().to_string();
    assert!(schema.contains("read_settings"));
    assert!(!schema.contains("load_model"));
    let capabilities = mcp_tool(&remote, "capabilities", json!({})).await;
    same(
        &native_support::native(capabilities.clone()),
        &serde_json::to_value(adapter.query(Query::Capabilities).unwrap()).unwrap(),
    );
    let resource_uri = format!("zg://{id}/capabilities");
    let resource =
        bounded(remote.read_resource(ReadResourceRequestParams::new(resource_uri.clone())))
            .await
            .unwrap();
    let resource = serde_json::to_value(resource).unwrap();
    assert_eq!(resource["cacheScope"], "private");
    let contents: Value =
        serde_json::from_str(resource["contents"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(contents, capabilities);
    let uri = format!("zg://{id}/control-observations");
    let filter = SubscriptionFilter::builder()
        .resource_subscriptions([uri.clone()])
        .build();
    let mut subscription = bounded(remote.listen(filter.clone())).await.unwrap();
    assert_eq!(subscription.acknowledged(), &filter);
    assert!(bounded(subscription.next()).await.unwrap().is_some());
    let result = mcp_tool(
        &remote,
        "command",
        json!({"kind":"management","command":{"kind":"read_settings"}}),
    )
    .await;
    let accepted = accepted(native_support::decode(result));
    assert!(bounded(subscription.next()).await.unwrap().is_some());
    bounded(subscription.cancel()).await.unwrap();
    assert_eq!(
        subscription.end(),
        Some(&rmcp::service::SubscriptionEnd::Cancelled)
    );
    bounded(remote.cancel()).await.unwrap();
    bounded(host.waiting()).await.unwrap();
    let retained = terminal(&attached, accepted).await;
    assert!(matches!(
        retained.state,
        TaskOperationState::ManagementSucceeded(_)
    ));
    assert!(!client.inspect().unwrap().runtime.status.closed);
    bounded(native_host.shutdown()).await.unwrap();
    let native_host = start(Server::from_adapter(adapter.clone()), &endpoint).await;
    let reconnected = bounded(ControlClient::connect(&endpoint)).await.unwrap();
    same(&reconnected.operation(accepted).await.unwrap(), &retained);
    same(
        &adapter.query(Query::Operation { id: accepted }).unwrap(),
        &QueryResult::Operation(retained),
    );
    let (remote, host) = connect_mcp(zerogravity::mcp::Server::from_control(reconnected)).await;
    bounded(service.shutdown()).await.unwrap();
    let closed = bounded(
        remote.call_tool(
            rmcp::model::CallToolRequestParams::new("command").with_arguments(
                json!({"kind":"management","command":{"kind":"read_settings"}})
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
        ),
    )
    .await
    .unwrap();
    assert_eq!(closed.is_error, Some(true));
    bounded(remote.cancel()).await.unwrap();
    bounded(host.waiting()).await.unwrap();
    bounded(native_host.shutdown()).await.unwrap();
}

#[cfg(feature = "mcp-http")]
#[tokio::test]
async fn authenticated_http_attachment_cancels_streams_and_retains_native_operations() {
    use support::http_support as http;
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let fixture = Fixture::new();
    let adapter = fixture.adapter(&client);
    let endpoint = fixture.endpoint();
    let native_host = start(Server::from_adapter(adapter.clone()), &endpoint).await;
    let attached = bounded(ControlClient::connect(&endpoint)).await.unwrap();
    let id = attached.service_id();
    let bridge = http::start(zerogravity::mcp::Server::from_control(attached.clone())).await;
    let address = bridge.local_addr();
    let (status, _) = http::raw_headers(address, format!(
        "POST /mcp HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nContent-Length: 1024\r\n\r\n"
    )).await;
    assert_eq!(status, 401);
    assert!(
        client
            .operations()
            .list(None, 64)
            .unwrap()
            .entries
            .is_empty()
    );
    let tools = http::rpc(address, http::message(1, "tools/list", json!({}))).await;
    let schema = tools["result"].to_string();
    assert!(schema.contains("read_settings"));
    assert!(!schema.contains("load_model"));
    let capabilities = http::tool(address, "capabilities", json!({})).await;
    assert_eq!(
        http::read(address, &format!("zg://{id}/capabilities")).await,
        capabilities
    );
    let uri = format!("zg://{id}/control-observations");
    let mut subscription = http::listen(address, 91, &uri).await;
    let result = http::tool(
        address,
        "command",
        json!({"kind":"management","command":{"kind":"read_settings"}}),
    )
    .await;
    let accepted = accepted(native_support::decode(result));
    http::hint(&mut subscription, 91, &uri).await;
    let retained = terminal(&attached, accepted).await;
    let cancellation = Command::CancelOperation { id: accepted };
    let cancel = http::tool(
        address,
        "command",
        wire(serde_json::to_value(&cancellation).unwrap()),
    )
    .await;
    same(
        &native_support::native(cancel),
        &serde_json::to_value(adapter.command(cancellation).unwrap()).unwrap(),
    );
    bounded(bridge.shutdown()).await.unwrap();
    subscription.closed().await;
    assert!(!client.inspect().unwrap().runtime.status.closed);
    let bridge = http::start(zerogravity::mcp::Server::from_control(attached.clone())).await;
    assert_eq!(attached.service_id(), id);
    same(&attached.operation(accepted).await.unwrap(), &retained);
    let operations = client.operations().list(None, 64).unwrap();
    assert_eq!(operations.entries.len(), 1);
    assert_eq!(operations.entries[0].id, accepted);
    bounded(bridge.shutdown()).await.unwrap();
    bounded(native_host.shutdown()).await.unwrap();
    bounded(service.shutdown()).await.unwrap();
}
