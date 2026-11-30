//! Authorized resource views over the actual rmcp connection; no model bytes required.
use super::*;
use rmcp::model::ReadResourceRequestParams;

async fn read(remote: &Remote, uri: &str) -> Value {
    let result = tokio::time::timeout(
        Duration::from_secs(10),
        remote.read_resource(ReadResourceRequestParams::new(uri)),
    )
    .await
    .expect("MCP resource response deadline")
    .expect("authorized resource read");
    let result = serde_json::to_value(result).unwrap();
    assert_eq!(result["ttlMs"], 0);
    assert_eq!(result["cacheScope"], "private");
    let contents = result["contents"].as_array().unwrap();
    assert_eq!(contents.len(), 1);
    assert_eq!(contents[0]["uri"], uri);
    assert_eq!(contents[0]["mimeType"], "application/json");
    assert!(contents[0].get("blob").is_none());
    serde_json::from_str(contents[0]["text"].as_str().unwrap()).unwrap()
}

async fn read_error(remote: &Remote, uri: &str) -> (i32, Value) {
    let error = tokio::time::timeout(
        Duration::from_secs(10),
        remote.read_resource(ReadResourceRequestParams::new(uri)),
    )
    .await
    .expect("MCP resource refusal deadline")
    .unwrap_err();
    match error {
        rmcp::ServiceError::McpError(error) => {
            (error.code.0, error.data.expect("native error data"))
        }
        other => panic!("expected resource protocol error: {other:?}"),
    }
}

async fn same_error(remote: &Remote, uri: &str, request: Query, code: i32) -> Value {
    let (actual_code, actual) = read_error(remote, uri).await;
    assert_eq!(actual_code, code, "{actual}");
    let tool = call(
        remote,
        "query",
        wire(serde_json::to_value(request).unwrap()),
    )
    .await;
    assert_eq!(tool.is_error, Some(true));
    assert_eq!(actual, tool.structured_content.unwrap());
    actual
}

fn operation_link(result: &CallToolResult) -> Option<String> {
    let contents = serde_json::to_value(&result.content).unwrap();
    let contents = contents.as_array().unwrap();
    let links = contents
        .iter()
        .filter(|content| content["type"] == "resource_link")
        .collect::<Vec<_>>();
    assert!(links.len() <= 1, "one accepted native operation reference");
    assert_eq!(
        contents
            .iter()
            .filter(|content| content["type"] == "text")
            .count(),
        1,
        "existing text fallback remains available"
    );
    links.first().map(|link| {
        assert_eq!(link["mimeType"], "application/json");
        link["uri"].as_str().unwrap().to_owned()
    })
}

#[tokio::test]
async fn sdk_mcp_resource_discovery_grants_features_and_native_views() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    for grants in [
        full_grants(),
        Grants {
            observe: true,
            ..Default::default()
        },
        Grants::default(),
    ] {
        let (remote, host) = connect(Server::from_adapter(client.restricted(grants))).await;
        let capabilities = success(&remote, "capabilities", json!({})).await;
        let service_id = capabilities["value"]["service_id"].as_str().unwrap();
        let prefix = format!("zg://{service_id}/");
        let peer = serde_json::to_value(remote.peer_info().unwrap()).unwrap();
        assert_eq!(
            peer["capabilities"]["resources"],
            if grants.observe {
                json!({"subscribe":true})
            } else {
                json!({})
            }
        );
        assert!(peer["capabilities"].get("tasks").is_none());

        let listed = remote.list_resources(None).await.unwrap();
        assert_eq!(
            serde_json::to_value(&listed).unwrap(),
            serde_json::to_value(remote.list_resources(None).await.unwrap()).unwrap()
        );
        assert!(listed.next_cursor.is_none());
        let mut paths = vec!["capabilities"];
        if grants.observe {
            paths.extend([
                "models",
                "tasks",
                "task-bindings",
                "resources",
                "control-observations",
            ]);
            #[cfg(all(feature = "cache", target_os = "linux"))]
            paths.extend(["model-revisions", "mapping-revisions"]);
        }
        assert_eq!(
            listed
                .resources
                .iter()
                .map(|resource| resource.uri.as_str())
                .collect::<Vec<_>>(),
            paths
                .iter()
                .map(|path| format!("{prefix}{path}"))
                .collect::<Vec<_>>()
        );
        assert!(
            listed
                .resources
                .iter()
                .all(|resource| resource.mime_type.as_deref() == Some("application/json"))
        );
        let templates = remote.list_resource_templates(None).await.unwrap();
        assert_eq!(
            serde_json::to_value(&templates).unwrap(),
            serde_json::to_value(remote.list_resource_templates(None).await.unwrap()).unwrap()
        );
        assert!(templates.next_cursor.is_none());
        let mut paths = Vec::new();
        if grants.observe {
            paths.push("operations/{sequence}");
            if grants.private_details {
                paths.push("task-revisions/{id}");
            }
            #[cfg(all(feature = "cache", target_os = "linux"))]
            paths.extend(["model-revisions/{id}", "mapping-revisions/{id}"]);
        }
        assert_eq!(
            templates
                .resource_templates
                .iter()
                .map(|template| template.uri_template.as_str())
                .collect::<Vec<_>>(),
            paths
                .iter()
                .map(|path| format!("{prefix}{path}"))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            read(&remote, &format!("{prefix}capabilities")).await,
            capabilities
        );
        if grants.observe {
            assert_eq!(
                read(&remote, &format!("{prefix}models")).await,
                success(
                    &remote,
                    "query",
                    json!({"kind":"models", "after":null, "limit":64})
                )
                .await
            );
            for (path, request) in [
                ("tasks", Query::Tasks),
                ("task-bindings", Query::TaskBindings),
                #[cfg(all(feature = "cache", target_os = "linux"))]
                ("model-revisions", Query::ModelRevisions),
                #[cfg(all(feature = "cache", target_os = "linux"))]
                ("mapping-revisions", Query::MappingRevisions),
            ] {
                assert_eq!(
                    read(&remote, &format!("{prefix}{path}")).await,
                    query(&remote, request).await
                );
            }
            let resource = read(&remote, &format!("{prefix}resources")).await;
            assert_eq!(resource["kind"], "resource_inspection");
            assert_eq!(resource["value"]["service_id"], service_id);
            assert!(resource["value"]["sample"]["elapsed_nanos"].is_string());
            assert!(
                resource["value"]["ledger"]["entries"]
                    .as_array()
                    .unwrap()
                    .len()
                    <= 64
            );
        } else {
            let denied = same_error(&remote, &format!("{prefix}tasks"), Query::Tasks, -32000).await;
            assert_eq!(denied["error"]["code"], "permission_denied");
        }
        if !cfg!(all(feature = "cache", target_os = "linux")) {
            for path in ["model-revisions/1", "mapping-revisions"] {
                let (code, error) = read_error(&remote, &format!("{prefix}{path}")).await;
                assert_eq!(code, -32602);
                assert_eq!(error["error"]["code"], "mcp_resource_not_found");
            }
        }
        let cursor = serde_json::from_value(json!({"cursor":"not-a-resource-page"})).unwrap();
        assert_eq!(
            protocol_code(remote.list_resources(Some(cursor)).await.unwrap_err()),
            -32602
        );
        let cursor = serde_json::from_value(json!({"cursor":"not-a-template-page"})).unwrap();
        assert_eq!(
            protocol_code(
                remote
                    .list_resource_templates(Some(cursor))
                    .await
                    .unwrap_err()
            ),
            -32602
        );
        remote.cancel().await.unwrap();
        host.waiting().await.unwrap();
    }
    assert!(
        client
            .operations()
            .list(None, 64)
            .unwrap()
            .entries
            .is_empty(),
        "discovery and reads submit no native work"
    );
    service.shutdown().await.unwrap();
    assert!(client.inspect().unwrap().runtime.status.closed);
}

#[tokio::test]
async fn sdk_mcp_resource_references_reconnect_permissions_and_bounds() {
    let service = Service::builder()
        .operation_retention(zerogravity::service::OperationRetention {
            max_count: 2,
            ..Default::default()
        })
        .authoring_limits(zerogravity::authoring::AuthoringLimits {
            max_count: 64,
            max_bytes: 16 * 1024 * 1024,
        })
        .build()
        .await
        .unwrap();
    let client = service.client();
    let zerogravity::client::adapter::QueryResult::Capabilities(capabilities) = client
        .restricted(full_grants())
        .query(Query::Capabilities)
        .unwrap()
    else {
        panic!("native capabilities");
    };
    let service_id = capabilities.service_id;
    let prefix = format!("zg://{service_id}/");
    let root = std::env::temp_dir().join(format!(
        "zg-mcp-resources-{}-{service_id}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root).unwrap();
    let path = root.join("config.yaml");
    const PRIVATE: &str = "PRIVATE_RESOURCE_SETTING";
    std::fs::write(
        &path,
        format!("{}\n# {PRIVATE}\n", zerogravity::configuration::INITIAL),
    )
    .unwrap();
    let context = ManagementContext {
        configuration: Some(zerogravity::client::ConfigurationTarget::new(path, true).unwrap()),
        cache_root: None,
    };
    let adapter = client
        .restricted(full_grants())
        .with_management(context.clone());
    let (remote, host) = connect(Server::from_adapter(adapter.clone())).await;
    let original = definition(fixture_reference(
        service_id,
        u64::MAX,
        "unavailable".into(),
    ));
    let draft = client.drafts().create(original).unwrap();
    let revision = client.drafts().freeze(draft).unwrap();
    let revision_uri = format!("{prefix}task-revisions/{}", revision.id);
    let observed = read(&remote, &revision_uri).await;
    assert_eq!(
        observed,
        query(
            &remote,
            Query::Revision {
                reference: revision
            }
        )
        .await
    );
    assert_eq!(
        observed["value"]["bindings"][0]["reference"]["registration_id"],
        u64::MAX.to_string()
    );

    let accepted = call(
        &remote,
        "command",
        wire(
            serde_json::to_value(Command::PrepareTask {
                reference: revision,
            })
            .unwrap(),
        ),
    )
    .await;
    assert_ne!(accepted.is_error, Some(true));
    let id = accepted.structured_content.as_ref().unwrap()["value"].clone();
    let operation_uri = operation_link(&accepted).expect("accepted operation is discoverable");
    assert_eq!(
        operation_uri,
        format!("{prefix}operations/{}", id["sequence"].as_str().unwrap())
    );
    remote.cancel().await.unwrap();
    host.waiting().await.unwrap();
    let (remote, host) = connect(Server::from_adapter(adapter)).await;
    assert!(matches!(
        terminal(&remote, id.clone()).await,
        TaskOperationState::Failed(_)
    ));
    let native_id = serde_json::from_value(native(id.clone())).unwrap();
    assert_eq!(
        read(&remote, &operation_uri).await,
        query(&remote, Query::Operation { id: native_id }).await
    );
    assert_eq!(read(&remote, &revision_uri).await, observed);

    let settings = command(
        &remote,
        Command::Management {
            command: ManagementCommand::ReadSettings,
        },
    )
    .await;
    let settings_id = serde_json::from_value(native(settings["value"].clone())).unwrap();
    assert!(matches!(
        terminal(&remote, settings["value"].clone()).await,
        TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings { .. })
    ));
    let settings_uri = format!(
        "{prefix}operations/{}",
        settings["value"]["sequence"].as_str().unwrap()
    );
    let settings_view = read(&remote, &settings_uri).await;
    assert_eq!(
        settings_view,
        query(&remote, Query::Operation { id: settings_id }).await
    );
    assert!(settings_view.to_string().contains(PRIVATE));

    // URI possession does not grant native operation access or private recipe/settings contents.
    let (observer, observer_host) = connect(Server::new(client.clone())).await;
    let denied = same_error(
        &observer,
        &settings_uri,
        Query::Operation { id: settings_id },
        -32000,
    )
    .await;
    assert_eq!(denied["error"]["code"], "permission_denied");
    assert!(!denied.to_string().contains(PRIVATE));
    let denied = same_error(
        &observer,
        &revision_uri,
        Query::Revision {
            reference: revision,
        },
        -32000,
    )
    .await;
    assert_eq!(denied["error"]["code"], "permission_denied");
    observer.cancel().await.unwrap();
    observer_host.waiting().await.unwrap();
    let (redacted, redacted_host) = connect(Server::from_adapter(
        client
            .restricted(Grants {
                observe: true,
                manage_settings: true,
                ..Default::default()
            })
            .with_management(context.clone()),
    ))
    .await;
    let redacted_view = read(&redacted, &settings_uri).await;
    assert_eq!(
        redacted_view,
        query(&redacted, Query::Operation { id: settings_id }).await
    );
    assert!(!redacted_view.to_string().contains(PRIVATE));
    let redacted_operation: zerogravity::client::adapter::TaskOperation =
        serde_json::from_value(native(redacted_view["value"].clone())).unwrap();
    assert!(matches!(
        redacted_operation.state,
        TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings {
            exists: true,
            contents: None
        })
    ));
    redacted.cancel().await.unwrap();
    redacted_host.waiting().await.unwrap();

    let fake_id =
        serde_json::from_value(json!({"service":service_id, "sequence":u64::MAX})).unwrap();
    let missing = same_error(
        &remote,
        &format!("{prefix}operations/{}", u64::MAX),
        Query::Operation { id: fake_id },
        -32602,
    )
    .await;
    assert_eq!(
        missing["error"]["operation"]["sequence"],
        u64::MAX.to_string()
    );
    let foreign_service = Service::embedded().await.unwrap();
    let (foreign, foreign_host) = connect(Server::new(foreign_service.client())).await;
    let (code, error) = read_error(&foreign, &operation_uri).await;
    assert_eq!(code, -32602);
    assert_eq!(error["error"]["code"], "mcp_resource_not_found");
    foreign.cancel().await.unwrap();
    foreign_host.waiting().await.unwrap();
    foreign_service.shutdown().await.unwrap();

    for uri in [
        format!("zg://0{service_id}/capabilities"),
        format!("zg://{service_id}:1/capabilities"),
        format!("{prefix}operations/01"),
        format!("{prefix}operations/18446744073709551616"),
        format!("{prefix}operations/%31"),
        format!("{prefix}operations/1?grants=all"),
        format!("{prefix}operations/1#private"),
        format!("{prefix}operations/../1"),
    ] {
        let (code, error) = read_error(&remote, &uri).await;
        assert_eq!(code, -32602, "{uri}: {error}");
        assert_eq!(error["error"]["code"], "mcp_invalid_resource_uri", "{uri}");
    }
    let maximum = format!(
        "{prefix}{}",
        "x".repeat(zerogravity::mcp::MAX_RESOURCE_URI_BYTES - prefix.len())
    );
    let (code, error) = read_error(&remote, &maximum).await;
    assert_eq!(code, -32602);
    assert_eq!(error["error"]["code"], "mcp_resource_not_found");
    let (code, error) = read_error(&remote, &format!("{maximum}x")).await;
    assert_eq!(code, -32602);
    assert_eq!(error["error"]["code"], "mcp_invalid_resource_uri");

    // A host without observation can submit authorized work but advertises no operation link.
    let (submitter, submitter_host) = connect(Server::from_adapter(
        client
            .restricted(Grants {
                manage_settings: true,
                ..Default::default()
            })
            .with_management(context),
    ))
    .await;
    let accepted = call(
        &submitter,
        "command",
        json!({"kind":"management", "command":{"kind":"read_settings"}}),
    )
    .await;
    assert_ne!(accepted.is_error, Some(true));
    assert!(operation_link(&accepted).is_none());
    let id = accepted.structured_content.unwrap()["value"].clone();
    assert!(matches!(
        terminal(&remote, id).await,
        TaskOperationState::ManagementSucceeded(_)
    ));
    submitter.cancel().await.unwrap();
    submitter_host.waiting().await.unwrap();
    let expired = same_error(
        &remote,
        &operation_uri,
        Query::Operation { id: native_id },
        -32602,
    )
    .await;
    assert_eq!(expired["error"]["code"], "operation_expired");
    client.drafts().remove_revision(revision).unwrap();
    same_error(
        &remote,
        &revision_uri,
        Query::Revision {
            reference: revision,
        },
        -32602,
    )
    .await;

    let big = client
        .drafts()
        .create(definition(fixture_reference(
            service_id,
            1,
            "x".repeat(zerogravity::mcp::MAX_RESULT_BYTES + 1024),
        )))
        .unwrap();
    let big_revision = client.drafts().freeze(big).unwrap();
    let (code, error) = read_error(
        &remote,
        &format!("{prefix}task-revisions/{}", big_revision.id),
    )
    .await;
    assert_eq!(code, -32000);
    assert_eq!(error["error"]["code"], "mcp_result_too_large");
    assert!(serde_json::to_vec(&error).unwrap().len() < 4096);
    assert!(client.drafts().revision(big_revision).is_ok());
    assert_eq!(
        query(&remote, Query::TaskBindings).await["kind"],
        "task_bindings"
    );
    client.drafts().remove_revision(big_revision).unwrap();
    client.drafts().remove(big).unwrap();
    client.drafts().remove(draft).unwrap();
    let retained = read(&remote, &settings_uri).await;
    service.shutdown().await.unwrap();
    assert!(client.inspect().unwrap().runtime.status.closed);
    assert_eq!(read(&remote, &settings_uri).await, retained);
    assert_eq!(
        retained,
        query(&remote, Query::Operation { id: settings_id }).await
    );
    remote.cancel().await.unwrap();
    host.waiting().await.unwrap();
    std::fs::remove_dir_all(root).unwrap();
}
