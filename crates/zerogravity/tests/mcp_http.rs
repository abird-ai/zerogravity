//! SDK projection over actual private Streamable HTTP; no models or downloads.
#![cfg(feature = "mcp-http")]

#[path = "support/mcp_http.rs"]
mod support;

use http::{HeaderValue, StatusCode};
use rmcp::{ClientLifecycleMode, ClientServiceExt};
use serde_json::{Value, json};
use std::time::Duration;
use support::*;
use zerogravity::{
    Service,
    client::{
        ObservationKind,
        adapter::{
            AdapterClient, Grants, ManagementContext, ManagementOutcome, Query, TaskOperation,
            TaskOperationState,
        },
    },
    mcp::{HttpConfig, RunningHttpServer, Server},
};

#[tokio::test]
async fn http_discovery_fixed_grants_and_native_resource_parity() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let id = client.observations().start().unwrap().service_id;
    let configuration = Configuration::new(id);
    let adapter = configuration.adapter(&client);
    let server = Server::from_adapter(adapter.clone());
    let host = start(server.clone()).await;
    let address = host.local_addr();

    let discovery = rpc(address, message(1, "server/discover", json!({}))).await;
    assert_eq!(
        discovery["result"]["supportedVersions"],
        json!(["2026-07-28"])
    );
    assert_eq!(
        discovery["result"]["capabilities"]["resources"],
        json!({"subscribe":true})
    );
    assert!(discovery["result"]["capabilities"].get("tasks").is_none());

    // The official byte-stream client observes the same schemas and result projection.
    let (wire, transport) = tokio::io::duplex(4096);
    let (read_wire, write_wire) = tokio::io::split(transport);
    let opening = tokio::spawn(server.serve(read_wire, write_wire));
    let remote = bounded(().serve_with_lifecycle(
        wire,
        ClientLifecycleMode::Discover {
            preferred_versions: vec![rmcp::model::ProtocolVersion::V_2026_07_28],
        },
    ))
    .await
    .unwrap();
    let tools = bounded(remote.list_tools(None)).await.unwrap();
    let stream_host = bounded(opening).await.unwrap().unwrap();
    let http_tools = rpc(address, message(2, "tools/list", json!({}))).await;
    assert_eq!(http_tools["result"], serde_json::to_value(tools).unwrap());
    let command_schema = http_tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "command")
        .unwrap()["inputSchema"]
        .to_string();
    assert!(command_schema.contains("read_settings"));
    assert!(!command_schema.contains("load_model"));
    assert!(!command_schema.contains("reclaim_cache"));

    let capabilities = tool(address, "capabilities", json!({})).await;
    assert_eq!(
        native(capabilities.clone()),
        serde_json::to_value(adapter.query(Query::Capabilities).unwrap()).unwrap()
    );
    assert_eq!(capabilities["value"]["service_id"], id.to_string());
    assert_eq!(capabilities["value"]["grants"]["manage_settings"], true);
    assert_eq!(capabilities["value"]["grants"]["manage_models"], false);
    assert_eq!(
        read(address, &format!("zg://{id}/capabilities")).await,
        capabilities
    );
    let query = tool(address, "query", json!({"kind":"observation_start"})).await;
    assert_eq!(
        native(query.clone()),
        serde_json::to_value(adapter.query(Query::ObservationStart).unwrap()).unwrap()
    );
    assert_eq!(
        read(address, &format!("zg://{id}/control-observations")).await,
        query
    );
    let listed = rpc(address, message(3, "resources/list", json!({}))).await;
    assert!(
        listed["result"]["resources"]
            .as_array()
            .unwrap()
            .iter()
            .any(|resource| resource["uri"] == format!("zg://{id}/control-observations"))
    );

    // A request cannot replace the embedder's fixed grant set.
    let denied = rpc(
        address,
        message(
            4,
            "tools/call",
            json!({
                "name":"command",
                "arguments":{
                    "kind":"management",
                    "command":{"kind":"load_model","source":"private.gguf"},
                    "grants":{"manage_models":true}
                }
            }),
        ),
    )
    .await;
    assert_eq!(denied["error"]["code"], -32602);
    let denied = rpc(
        address,
        message(
            5,
            "tools/call",
            json!({
                "name":"command",
                "arguments":{
                    "kind":"management",
                    "command":{"kind":"load_model","source":"private.gguf"}
                }
            }),
        ),
    )
    .await;
    assert_eq!(denied["result"]["isError"], true);
    assert_eq!(
        denied["result"]["structuredContent"]["error"]["code"],
        "permission_denied"
    );
    assert!(
        client
            .operations()
            .list(None, 64)
            .unwrap()
            .entries
            .is_empty()
    );

    bounded(remote.cancel()).await.unwrap();
    bounded(stream_host.waiting()).await.unwrap();
    bounded(host.shutdown()).await.unwrap();
    assert!(!client.inspect().unwrap().runtime.status.closed);
    bounded(service.shutdown()).await.unwrap();
}

#[tokio::test]
async fn http_authorization_and_protocol_bounds_precede_native_effects() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let id = client.observations().start().unwrap().service_id;
    let configuration = Configuration::new(id);
    let host = start(Server::from_adapter(configuration.adapter(&client))).await;
    let address = host.local_addr();
    let command = message(
        1,
        "tools/call",
        json!({
            "name":"command",
            "arguments":{"kind":"management","command":{"kind":"read_settings"}}
        }),
    );

    // Authenticate headers before waiting for any body or admitting native work.
    for authorization in ["", "Authorization: Bearer native-attachment-credential\r\n"] {
        let (status, headers) = raw_headers(
            address,
            format!(
                "POST /mcp HTTP/1.1\r\nHost: {address}\r\n{authorization}Content-Type: application/json\r\nContent-Length: 1024\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(status, 401);
        assert!(headers.contains_key("www-authenticate"));
        assert!(!headers.contains_key("access-control-allow-origin"));
    }
    for (extra, status) in [
        ("Origin: http://localhost\r\n".to_owned(), 403),
        (
            "Authorization: Bearer mcp-test-private-bearer\r\n".to_owned(),
            401,
        ),
        (format!("Host: {address}\r\n"), 403),
        ("Origin: null\r\nOrigin: null\r\n".to_owned(), 403),
    ] {
        let (actual, _) = raw_headers(
            address,
            format!(
                "POST /mcp HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {BEARER}\r\n{extra}Content-Type: application/json\r\nContent-Length: 1024\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(actual, status, "{extra}");
    }
    let mut foreign = request(address, &command);
    foreign
        .headers_mut()
        .insert("host", HeaderValue::from_static("localhost"));
    assert_eq!(send(address, foreign).await.status, StatusCode::FORBIDDEN);

    for (method, path, status) in [
        (http::Method::GET, "/mcp", StatusCode::METHOD_NOT_ALLOWED),
        (http::Method::DELETE, "/mcp", StatusCode::METHOD_NOT_ALLOWED),
        (http::Method::POST, "/events", StatusCode::NOT_FOUND),
    ] {
        let mut invalid = request(address, &command);
        *invalid.method_mut() = method;
        *invalid.uri_mut() = path.parse().unwrap();
        assert_eq!(send(address, invalid).await.status, status);
    }
    for (header, body_version) in [
        (None, "2026-07-28"),
        (Some("2025-11-25"), "2025-11-25"),
        (Some("2026-07-28"), "2025-11-25"),
    ] {
        let mut invalid = command.clone();
        invalid["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"] = body_version.into();
        let mut invalid = request(address, &invalid);
        if let Some(header) = header {
            invalid
                .headers_mut()
                .insert("mcp-protocol-version", HeaderValue::from_static(header));
        } else {
            invalid.headers_mut().remove("mcp-protocol-version");
        }
        let rejected = send(address, invalid).await;
        assert_eq!(rejected.status, StatusCode::BAD_REQUEST);
        assert!(rejected.json().await.get("error").is_some());
    }

    for (header, value) in [("mcp-method", "resources/read"), ("mcp-name", "query")] {
        let mut mismatch = request(address, &command);
        mismatch
            .headers_mut()
            .insert(header, HeaderValue::from_static(value));
        let response = send(address, mismatch).await;
        assert_eq!(response.status, StatusCode::BAD_REQUEST);
        assert!(response.json().await.get("error").is_some());
    }
    let (status, _) = raw_headers(
        address,
        format!(
            "POST /mcp HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {BEARER}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            zerogravity::mcp::MAX_FRAME_BYTES + 1
        ),
    )
    .await;
    assert_eq!(
        status, 413,
        "oversized declaration rejected before body read"
    );

    // Hyper sends a chunked body with no declared length; the running byte bound still applies.
    let mut oversized = command.clone();
    oversized["params"]["arguments"]["padding"] =
        "x".repeat(zerogravity::mcp::MAX_FRAME_BYTES).into();
    let mut chunked = request(address, &oversized);
    chunked
        .headers_mut()
        .insert("transfer-encoding", HeaderValue::from_static("chunked"));
    assert_eq!(
        send(address, chunked).await.status,
        StatusCode::PAYLOAD_TOO_LARGE
    );
    assert!(
        client
            .operations()
            .list(None, 64)
            .unwrap()
            .entries
            .is_empty()
    );

    // Independent header and body deadlines bound partial peers. Run them together.
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut partial_header = tokio::net::TcpStream::connect(address).await.unwrap();
    let mut partial_body = tokio::net::TcpStream::connect(address).await.unwrap();
    partial_header
        .write_all(b"POST /mcp HTTP/1.1\r\nHost: ")
        .await
        .unwrap();
    partial_body.write_all(
        format!(
            "POST /mcp HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {BEARER}\r\nContent-Type: application/json\r\nContent-Length: 1024\r\n\r\n"
        ).as_bytes()
    ).await.unwrap();
    let (header_result, body_result) = tokio::join!(
        tokio::time::timeout(Duration::from_secs(20), async {
            let mut output = Vec::new();
            partial_header.read_to_end(&mut output).await.unwrap();
            output
        }),
        tokio::time::timeout(Duration::from_secs(20), async {
            let mut output = Vec::new();
            partial_body.read_to_end(&mut output).await.unwrap();
            output
        })
    );
    let header_result = header_result.expect("partial header closed within its deadline");
    assert!(
        header_result.is_empty() || header_result.starts_with(b"HTTP/1.1 408"),
        "partial header closes or returns the HTTP timeout"
    );
    assert!(
        body_result
            .expect("partial body deadline")
            .starts_with(b"HTTP/1.1 408"),
        "a partial authorized body returns request timeout"
    );
    assert!(
        client
            .operations()
            .list(None, 64)
            .unwrap()
            .entries
            .is_empty()
    );
    assert_eq!(
        tool(address, "query", json!({"kind":"tasks"})).await["kind"],
        "tasks",
        "rejected requests do not poison subsequent authorized requests"
    );
    bounded(host.shutdown()).await.unwrap();
    bounded(service.shutdown()).await.unwrap();
}

#[tokio::test]
async fn http_subscription_disconnect_reconnect_and_accepted_work_lifetimes() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let start_cursor = client.observations().start().unwrap();
    let id = start_cursor.service_id;
    let configuration = Configuration::new(id);
    let adapter = configuration.adapter(&client);
    let host = start(Server::from_adapter(adapter.clone())).await;
    let address = host.local_addr();
    let uri = format!("zg://{id}/control-observations");
    let first = listen(address, 10, &uri).await;
    let mut second = listen(address, 11, &uri).await;
    assert!(
        client
            .observations()
            .page(start_cursor, 64)
            .unwrap()
            .events
            .is_empty()
    );
    drop(first);

    let accepted = tool(
        address,
        "command",
        json!({"kind":"management","command":{"kind":"read_settings"}}),
    )
    .await;
    assert_eq!(accepted["kind"], "accepted");
    let operation_id: zerogravity::service::OperationId =
        serde_json::from_value(native(accepted["value"].clone())).unwrap();
    hint(&mut second, 11, &uri).await;
    let page = client.observations().page(start_cursor, 64).unwrap();
    assert_eq!(page.missed, 0);
    assert!(page.events.iter().any(|event| matches!(
        event.kind,
        ObservationKind::OperationFinished { id, success: true, .. } if id == operation_id
    )));
    assert_eq!(client.observations().page(start_cursor, 64).unwrap(), page);

    let operation_uri = format!(
        "zg://{id}/operations/{}",
        accepted["value"]["sequence"].as_str().unwrap()
    );
    let retained = read(address, &operation_uri).await;
    assert!(retained.to_string().contains(PRIVATE));
    let operation: TaskOperation =
        serde_json::from_value(native(retained["value"].clone())).unwrap();
    assert!(matches!(
        operation.state,
        TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings {
            exists: true,
            contents: Some(_)
        })
    ));

    // Close a response before reading its acceptance receipt. The original native
    // operation remains queryable; reconnection never resubmits it.
    let lost_receipt = message(
        20,
        "tools/call",
        json!({
            "name":"command",
            "arguments":{"kind":"management","command":{"kind":"read_settings"}}
        }),
    );
    let response = send(address, request(address, &lost_receipt)).await;
    assert_eq!(response.status, StatusCode::OK);
    drop(response);
    let original = client.operations().list(None, 64).unwrap();
    assert_eq!(original.entries.len(), 2);
    let lost_id = original
        .entries
        .iter()
        .find(|entry| entry.id != operation_id)
        .unwrap()
        .id;
    bounded(host.shutdown()).await.unwrap();
    second.closed().await;
    assert!(!client.inspect().unwrap().runtime.status.closed);

    let host = start(Server::from_adapter(adapter.clone())).await;
    let address = host.local_addr();
    assert_eq!(read(address, &operation_uri).await, retained);
    let recovered = bounded(async {
        loop {
            let recovered = tool(
                address,
                "query",
                json!({
                    "kind":"operation",
                    "id":{"service":lost_id.service_id().to_string(),"sequence":lost_id.sequence().to_string()}
                }),
            )
            .await;
            let recovered: TaskOperation =
                serde_json::from_value(native(recovered["value"].clone())).unwrap();
            if !matches!(recovered.state, TaskOperationState::Queued | TaskOperationState::Running) {
                break recovered;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    assert!(matches!(
        recovered.state,
        TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings { .. })
    ));
    assert_eq!(client.operations().list(None, 64).unwrap().entries.len(), 2);
    let mut reconnected = listen(address, 30, &uri).await;
    configuration.read(&client).await;
    hint(&mut reconnected, 30, &uri).await;

    bounded(service.shutdown()).await.unwrap();
    let native_error = adapter.query(Query::ObservationStart).unwrap_err();
    let error = bounded(async {
        loop {
            let frame = reconnected
                .event()
                .await
                .unwrap()
                .expect("native closure error");
            if frame.get("error").is_some() {
                break frame;
            }
            assert_eq!(frame["method"], "notifications/resources/updated");
        }
    })
    .await;
    assert_eq!(
        native(error["error"]["data"].clone()),
        json!({"error":serde_json::to_value(native_error).unwrap()})
    );
    assert_eq!(read(address, &operation_uri).await, retained);
    bounded(host.shutdown()).await.unwrap();
    reconnected.closed().await;
}

#[tokio::test]
async fn http_pending_stream_capacity_is_global_and_drop_joins_cleanup() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let id = client.observations().start().unwrap().service_id;
    let uri = format!("zg://{id}/control-observations");
    let host = start(Server::new(client.clone())).await;
    let address = host.local_addr();
    let mut streams = Vec::new();
    for index in 0..zerogravity::mcp::MAX_IN_FLIGHT_REQUESTS {
        streams.push(listen(address, index as u64 + 100, &uri).await);
    }
    // These bodies remain live while consumers stop polling; idle subscriptions
    // have no five-second total lifetime deadline.
    tokio::time::sleep(Duration::from_millis(5100)).await;
    let overflow = send(
        address,
        request(address, &message(1, "tools/list", json!({}))),
    )
    .await;
    assert_eq!(overflow.status, StatusCode::TOO_MANY_REQUESTS);
    drop(overflow);
    drop(streams.pop().unwrap());
    bounded(async {
        loop {
            let response = send(
                address,
                request(address, &message(1, "tools/list", json!({}))),
            )
            .await;
            if response.status == StatusCode::OK {
                assert!(response.json().await["result"]["tools"].is_array());
                break;
            }
            assert_eq!(response.status, StatusCode::TOO_MANY_REQUESTS);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    drop(host);
    for mut stream in streams {
        stream.closed().await;
    }
    bounded(async {
        loop {
            if tokio::net::TcpStream::connect(address).await.is_err() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    assert!(!client.inspect().unwrap().runtime.status.closed);
    let replacement = start(Server::new(client.clone())).await;
    assert_eq!(
        tool(replacement.local_addr(), "query", json!({"kind":"tasks"})).await["kind"],
        "tasks"
    );
    bounded(replacement.shutdown()).await.unwrap();
    bounded(service.shutdown()).await.unwrap();
}
