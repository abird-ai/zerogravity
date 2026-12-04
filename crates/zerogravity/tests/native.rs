//! Restricted native attachment over actual Unix HTTP; no models or downloads.
#![cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]

#[path = "support/native_events.rs"]
mod event_support;
#[path = "native/events.rs"]
mod events;
#[path = "native/runs.rs"]
mod runs;
#[path = "support/native.rs"]
mod support;

use serde_json::{Value, json};
use std::{
    os::unix::{
        fs::{MetadataExt, PermissionsExt, symlink},
        net::UnixListener,
    },
    time::Duration,
};
use support::*;
use zerogravity::{
    Service,
    client::{
        ObservationKind,
        adapter::{
            AdapterClient, Command, CommandResult, Grants, ManagementCommand, ManagementContext,
            ManagementOutcome, Query, QueryResult, TaskOperation, TaskOperationState,
        },
    },
    native::{Connection, Endpoint, Error, RunningServer, Server},
    service::OperationId,
};

#[tokio::test]
async fn endpoint_ownership_stale_recovery_and_replacement_cleanup() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let fixture = Fixture::new();
    let endpoint = fixture.endpoint();
    assert!(Endpoint::new("relative.sock").is_err());
    let host = start(Server::new(client.clone()), &endpoint).await;
    assert_eq!(host.endpoint().path(), endpoint.path());
    assert_eq!(mode(&fixture.root), 0o700);
    assert_eq!(mode(endpoint.path()), 0o600);
    assert_eq!(mode(&fixture.root.join("service.sock.lock")), 0o600);
    assert!(
        Server::new(client.clone())
            .serve(endpoint.clone())
            .await
            .is_err()
    );
    let connection = bounded(Connection::connect(&endpoint)).await.unwrap();
    assert!(matches!(
        decode(connection.query(Query::Tasks).await.unwrap()),
        QueryResult::Tasks(_)
    ));
    bounded(host.shutdown()).await.unwrap();
    assert!(!endpoint.path().exists());

    // Never repair another directory or replace a symlink/non-private socket.
    std::fs::set_permissions(&fixture.root, std::fs::Permissions::from_mode(0o755)).unwrap();
    if let Ok(unsafe_endpoint) = Endpoint::new(endpoint.path()) {
        assert!(
            Server::new(client.clone())
                .serve(unsafe_endpoint)
                .await
                .is_err()
        );
    }
    assert_eq!(mode(&fixture.root), 0o755);
    std::fs::set_permissions(&fixture.root, std::fs::Permissions::from_mode(0o700)).unwrap();
    let guard = fixture.root.join("guard");
    std::fs::write(&guard, b"untouched").unwrap();
    symlink(&guard, endpoint.path()).unwrap();
    if let Ok(unsafe_endpoint) = Endpoint::new(endpoint.path()) {
        assert!(
            Server::new(client.clone())
                .serve(unsafe_endpoint)
                .await
                .is_err()
        );
    }
    assert!(
        std::fs::symlink_metadata(endpoint.path())
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(std::fs::read(&guard).unwrap(), b"untouched");
    std::fs::remove_file(endpoint.path()).unwrap();
    let alias = fixture.root.join("alias");
    symlink(&fixture.root, &alias).unwrap();
    if let Ok(unsafe_endpoint) = Endpoint::new(alias.join("service.sock")) {
        assert!(
            Server::new(client.clone())
                .serve(unsafe_endpoint)
                .await
                .is_err()
        );
    }

    let stale = UnixListener::bind(endpoint.path()).unwrap();
    std::fs::set_permissions(endpoint.path(), std::fs::Permissions::from_mode(0o600)).unwrap();
    let live_inode = std::fs::metadata(endpoint.path()).unwrap().ino();
    assert!(
        Server::new(client.clone())
            .serve(endpoint.clone())
            .await
            .is_err()
    );
    assert_eq!(
        std::fs::metadata(endpoint.path()).unwrap().ino(),
        live_inode
    );
    drop(stale);
    std::fs::set_permissions(endpoint.path(), std::fs::Permissions::from_mode(0o666)).unwrap();
    assert!(
        Server::new(client.clone())
            .serve(endpoint.clone())
            .await
            .is_err()
    );
    assert_eq!(mode(endpoint.path()), 0o666);
    std::fs::set_permissions(endpoint.path(), std::fs::Permissions::from_mode(0o600)).unwrap();
    let host = start(Server::new(client.clone()), &endpoint).await;
    bounded(Connection::connect(&endpoint)).await.unwrap();

    // Shutdown may unlink only the socket inode this host actually published.
    std::fs::remove_file(endpoint.path()).unwrap();
    let replacement = UnixListener::bind(endpoint.path()).unwrap();
    std::fs::set_permissions(endpoint.path(), std::fs::Permissions::from_mode(0o600)).unwrap();
    bounded(host.shutdown()).await.unwrap();
    assert!(endpoint.path().exists());
    drop(replacement);
    std::fs::remove_file(endpoint.path()).unwrap();
    assert!(!client.inspect().unwrap().runtime.status.closed);
    bounded(service.shutdown()).await.unwrap();
}

#[tokio::test]
async fn discovery_fixed_grants_and_exact_native_query_command_parity() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let fixture = Fixture::new();
    let adapter = fixture.adapter(&client);
    let id = adapter.service_id();
    let endpoint = fixture.endpoint();
    let host = start(Server::from_adapter(adapter.clone()), &endpoint).await;
    let connection = bounded(Connection::connect(&endpoint)).await.unwrap();
    let discovery = info(&endpoint).await;
    assert_eq!(discovery["version"], 1);
    assert_eq!(discovery["service_id"], id.to_string());
    assert_eq!(serde_json::to_value(connection.info()).unwrap(), discovery);

    for query in [
        Query::Capabilities,
        Query::Tasks,
        Query::Models {
            after: None,
            limit: 1,
        },
        Query::ObservationStart,
    ] {
        assert_eq!(
            native(connection.query(query.clone()).await.unwrap()),
            serde_json::to_value(adapter.query(query).unwrap()).unwrap()
        );
    }
    let wire_capabilities = connection.query(Query::Capabilities).await.unwrap();
    assert_eq!(wire_capabilities["value"]["service_id"], id.to_string());
    assert!(wire_capabilities["value"]["operation_ttl_millis"].is_string());
    let capabilities = decode(wire_capabilities);
    let QueryResult::Capabilities(capabilities) = capabilities else {
        panic!("capabilities")
    };
    assert_eq!(capabilities.grants, adapter.grants());
    assert!(capabilities.grants.manage_settings);
    assert!(!capabilities.grants.manage_models);
    assert!(
        capabilities
            .management_commands
            .iter()
            .any(|command| command == "read_settings")
    );
    assert!(
        !capabilities
            .management_commands
            .iter()
            .any(|command| command == "load_model")
    );

    // Knowing a reply shape must not make an unsupported host return an empty
    // inventory or advertise a new producer. Check the actual pinned transport.
    use zerogravity::client::adapter::{DefinitionDomain, PreparationKind};
    for (supported, query) in [
        (
            capabilities
                .definition_domains
                .contains(&DefinitionDomain::ImportedModel),
            Query::ModelRevisions,
        ),
        (
            capabilities
                .preparation_kinds
                .contains(&PreparationKind::MappingRegion),
            Query::Regions,
        ),
        (capabilities.checkpoint_inspection, Query::Checkpoints {}),
    ] {
        if !supported {
            let expected = adapter.query(query.clone()).unwrap_err();
            assert_eq!(expected.code.as_ref(), "inspection_not_compiled");
            assert!(
                matches!(bounded(connection.query_typed(query)).await, Err(Error::Remote(error)) if error == expected)
            );
        }
    }
    let public = client.restricted(Grants {
        observe: true,
        ..Default::default()
    });
    assert_eq!(
        public
            .query(Query::Checkpoints {})
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );

    // Exact full-width identities survive both client and raw HTTP projections.
    let missing: OperationId = serde_json::from_value(json!({
        "service":id, "sequence":u64::MAX
    }))
    .unwrap();
    let query = Query::Operation { id: missing };
    match connection.query(query.clone()).await.unwrap_err() {
        Error::Remote(error) => assert_eq!(error, adapter.query(query.clone()).unwrap_err()),
        error => panic!("original native error: {error:?}"),
    }
    let response = post(
        &endpoint,
        "/zg/v1/queries",
        request(
            id,
            json!({
                "kind":"operation", "id":{"service":id.to_string(),"sequence":u64::MAX.to_string()}
            }),
        ),
    )
    .await;
    let expected = adapter.query(query).unwrap_err();
    assert_eq!(response.status, expected.status);
    assert_eq!(
        native(response.json()["error"].clone()),
        serde_json::to_value(expected).unwrap()
    );
    for invalid in [
        json!({"kind":"operation","id":{"service":id,"sequence":u64::MAX.to_string()}}),
        json!({"kind":"operation","id":{"service":id.to_string(),"sequence":"01"}}),
        json!({"kind":"models","after":null,"limit":"1"}),
    ] {
        let response = post(&endpoint, "/zg/v1/queries", request(id, invalid)).await;
        assert_eq!(response.status, 400, "{}", response.json());
    }

    let denied = Command::Management {
        command: ManagementCommand::LoadModel {
            source: "never-load-this.gguf".into(),
        },
    };
    let expected = adapter.command(denied.clone()).unwrap_err();
    let response = post(
        &endpoint,
        "/zg/v1/commands",
        request(
            id,
            json!({
                "kind":"management","command":{"kind":"load_model","source":"never-load-this.gguf"}
            }),
        ),
    )
    .await;
    assert_eq!(response.status, expected.status);
    assert_eq!(
        native(response.json()["error"].clone()),
        serde_json::to_value(expected).unwrap()
    );
    assert!(connection.command(denied).await.is_err());
    assert!(
        client
            .operations()
            .list(None, 64)
            .unwrap()
            .entries
            .is_empty()
    );

    // A default host exposes only its fixed observation view.
    bounded(host.shutdown()).await.unwrap();
    let host = start(Server::new(client.clone()), &endpoint).await;
    let observer = bounded(Connection::connect(&endpoint)).await.unwrap();
    let QueryResult::Capabilities(capabilities) =
        decode(observer.query(Query::Capabilities).await.unwrap())
    else {
        panic!("observer capabilities")
    };
    assert_eq!(
        capabilities.grants,
        Grants {
            observe: true,
            ..Default::default()
        }
    );
    assert!(
        observer
            .command(Command::Management {
                command: ManagementCommand::ReadSettings
            })
            .await
            .is_err()
    );
    assert!(
        client
            .operations()
            .list(None, 64)
            .unwrap()
            .entries
            .is_empty()
    );
    bounded(host.shutdown()).await.unwrap();
    bounded(service.shutdown()).await.unwrap();
}

#[tokio::test]
async fn protocol_authorization_context_and_bounds_precede_native_effects() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let fixture = Fixture::new();
    let adapter = fixture.adapter(&client);
    let id = adapter.service_id();
    let endpoint = fixture.endpoint();
    let grants = adapter.grants();
    let host = start(Server::from_adapter(adapter), &endpoint).await;
    incompatible_version(&fixture, info(&endpoint).await).await;
    let chunked_body = serde_json::to_vec(&request(id, json!({"kind":"tasks"}))).unwrap();
    let mut chunked = b"POST /zg/v1/queries HTTP/1.1\r\nHost: zerogravity.local\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
    for part in chunked_body.chunks(chunked_body.len() / 2) {
        chunked.extend(format!("{:x}\r\n", part.len()).as_bytes());
        chunked.extend(part);
        chunked.extend(b"\r\n");
    }
    chunked.extend(b"0\r\n\r\n");
    let response = raw(&endpoint, &chunked).await;
    assert_eq!(response.status, 200);
    assert_eq!(response.json()["result"]["kind"], "tasks");
    let command = request(
        id,
        json!({"kind":"management","command":{"kind":"read_settings"}}),
    );

    // Refuse unsafe browser headers before reading the promised command body.
    for (host_header, extra, status) in [
        ("localhost", "", 403),
        ("zerogravity.local:80", "", 403),
        ("zerogravity.local", "Origin: null\r\n", 403),
        ("zerogravity.local", "Origin: http://localhost\r\n", 403),
    ] {
        let bytes = format!(
            "POST /zg/v1/commands HTTP/1.1\r\nHost: {host_header}\r\nContent-Type: application/json\r\nContent-Length: 1024\r\n{extra}\r\n"
        );
        let response = raw(&endpoint, bytes.as_bytes()).await;
        assert_eq!(response.status, status);
        assert!(!response.headers.contains_key("access-control-allow-origin"));
    }
    let mut stale = command.clone();
    stale["context"]["service_id"] = id.wrapping_add(1).to_string().into();
    let response = post(&endpoint, "/zg/v1/commands", stale).await;
    assert_eq!(response.status, 409);
    assert_eq!(response.json()["error"]["code"], "stale_service_context");
    for invalid in [
        json!({"request":command["request"]}),
        json!({"context":{"service_id":id},"request":command["request"]}),
        json!({"context":{"service_id":id.to_string(),"grants":{"manage_models":true}},"request":command["request"]}),
        json!({"context":{"service_id":id.to_string()},"request":{
            "kind":"management","command":{"kind":"read_settings","typo":true}
        }}),
    ] {
        let response = post(&endpoint, "/zg/v1/commands", invalid).await;
        assert_eq!(response.status, 400, "{}", response.json());
    }
    let response = post(&endpoint, "/zg/v2/commands", command).await;
    assert_eq!(response.status, 404);
    let response = raw(
        &endpoint,
        headers("POST", "/zg/v1/commands", "", BODY_LIMIT + 1).as_bytes(),
    )
    .await;
    assert_eq!(response.status, 413);
    // At the 8 KiB limit the unfinished header must be refused without another
    // byte. Don't race a larger write against the server's legitimate close.
    let mut oversized =
        b"GET /zg/v1/info HTTP/1.1\r\nHost: zerogravity.local\r\nX-Padding: ".to_vec();
    oversized.resize(8 * 1024, b'x');
    let response = raw(&endpoint, &oversized).await;
    assert_eq!(response.status, 431);
    assert!(
        client
            .operations()
            .list(None, 64)
            .unwrap()
            .entries
            .is_empty()
    );

    request_capacity(&endpoint, id, grants).await;
    // A refused request does not close admission for a valid peer.
    let connection = bounded(Connection::connect(&endpoint)).await.unwrap();
    assert!(matches!(
        decode(connection.query(Query::Tasks).await.unwrap()),
        QueryResult::Tasks(_)
    ));
    bounded(host.shutdown()).await.unwrap();
    assert!(!client.inspect().unwrap().runtime.status.closed);
    bounded(service.shutdown()).await.unwrap();
}

#[tokio::test]
async fn accepted_work_results_and_original_cursors_survive_peer_and_host_loss() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let fixture = Fixture::new();
    let adapter = fixture.adapter(&client);
    let id = adapter.service_id();
    let endpoint = fixture.endpoint();
    let host = start(Server::from_adapter(adapter.clone()), &endpoint).await;
    let first = bounded(Connection::connect(&endpoint)).await.unwrap();
    let second = bounded(Connection::connect(&endpoint)).await.unwrap();
    let wire_cursor = first.query(Query::ObservationStart).await.unwrap();
    assert_eq!(wire_cursor["value"]["service_id"], id.to_string());
    assert!(wire_cursor["value"]["next_sequence"].is_string());
    let QueryResult::ObservationStart(cursor) = decode(wire_cursor) else {
        panic!("original observation cursor")
    };
    let QueryResult::ObservationStart(second_cursor) =
        decode(second.query(Query::ObservationStart).await.unwrap())
    else {
        panic!("independent observation cursor")
    };
    assert_eq!(cursor, second_cursor);

    let wire_accepted = first
        .command(Command::Management {
            command: ManagementCommand::ReadSettings,
        })
        .await
        .unwrap();
    assert_eq!(wire_accepted["kind"], "accepted");
    assert_eq!(wire_accepted["value"]["service"], id.to_string());
    assert!(wire_accepted["value"]["sequence"].is_string());
    let CommandResult::Accepted(accepted) = decode(wire_accepted) else {
        panic!("accepted original operation")
    };
    let retained = terminal(&first, accepted).await;
    assert!(matches!(
        &retained.state,
        TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings {
            exists:true, contents:Some(contents)
        }) if contents.contains(PRIVATE)
    ));
    assert_eq!(
        native(first.cancel(accepted).await.unwrap()),
        serde_json::to_value(
            adapter
                .command(Command::CancelOperation { id: accepted })
                .unwrap()
        )
        .unwrap()
    );
    drop(first);

    lose_receipt(
        &endpoint,
        request(
            id,
            json!({
                "kind":"management","command":{"kind":"read_settings"}
            }),
        ),
    )
    .await;
    let originals = client.operations().list(None, 64).unwrap();
    assert_eq!(originals.entries.len(), 2);
    let lost = originals
        .entries
        .iter()
        .find(|entry| entry.id != accepted)
        .unwrap()
        .id;
    drop(second);
    bounded(host.shutdown()).await.unwrap();
    assert!(!client.inspect().unwrap().runtime.status.closed);

    let host = start(Server::from_adapter(adapter.clone()), &endpoint).await;
    let first = bounded(Connection::connect(&endpoint)).await.unwrap();
    let second = bounded(Connection::connect(&endpoint)).await.unwrap();
    assert_eq!(
        serde_json::to_value(terminal(&first, accepted).await).unwrap(),
        serde_json::to_value(&retained).unwrap()
    );
    let recovered = terminal(&second, lost).await;
    assert!(
        serde_json::to_value(recovered)
            .unwrap()
            .to_string()
            .contains(PRIVATE)
    );
    assert_eq!(client.operations().list(None, 64).unwrap().entries.len(), 2);

    // Each client pages the same original Service cursor; neither consumes the ring.
    fixture.read(&client).await;
    let query = Query::Observations { cursor, limit: 1 };
    let (first_page, second_page) = tokio::join!(
        first.query(query.clone()),
        second.query(Query::Observations {
            cursor: second_cursor,
            limit: 1
        })
    );
    let QueryResult::Observations(page) = decode(first_page.unwrap()) else {
        panic!("original page")
    };
    assert_eq!(
        serde_json::to_value(&page).unwrap(),
        serde_json::to_value(match decode(second_page.unwrap()) {
            QueryResult::Observations(page) => page,
            _ => panic!("second original page"),
        })
        .unwrap()
    );
    assert_eq!(page, client.observations().page(cursor, 1).unwrap());
    assert_eq!(page.events.len(), 1);
    assert_eq!(page.missed, 0);
    assert!(page.more);
    assert!(matches!(
        page.events[0].kind,
        ObservationKind::OperationFinished { .. }
    ));
    let QueryResult::Observations(rest) = decode(
        second
            .query(Query::Observations {
                cursor: page.next,
                limit: 64,
            })
            .await
            .unwrap(),
    ) else {
        panic!("continued native page")
    };
    assert_eq!(rest, client.observations().page(page.next, 64).unwrap());
    assert!(!rest.more);

    drop(host);
    removed(endpoint.path()).await;
    assert!(!client.inspect().unwrap().runtime.status.closed);
    // Host Drop releases its lock and joins peer dispatch without owning the Service.
    let replacement = start(Server::from_adapter(adapter), &endpoint).await;
    let connection = bounded(Connection::connect(&endpoint)).await.unwrap();
    assert_eq!(
        serde_json::to_value(terminal(&connection, accepted).await).unwrap(),
        serde_json::to_value(retained).unwrap()
    );
    bounded(replacement.shutdown()).await.unwrap();
    bounded(service.shutdown()).await.unwrap();
}

#[cfg(target_os = "macos")]
#[tokio::test]
async fn darwin_relative_endpoint_keeps_exact_names_and_process_cwd() {
    let fixture = Fixture::new();
    let directory = fixture.root.join("long".repeat(35));
    std::fs::create_dir(&directory).unwrap();
    std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o700)).unwrap();
    let endpoint = Endpoint::new(directory.join("service.sock")).unwrap();
    let cwd = std::env::current_dir().unwrap();
    let service = Service::embedded().await.unwrap();
    let host = start(Server::new(service.client()), &endpoint).await;
    let connection = bounded(Connection::connect(&endpoint)).await.unwrap();
    assert!(matches!(
        decode(connection.query(Query::Tasks).await.unwrap()),
        QueryResult::Tasks(_)
    ));
    let alias = Endpoint::new(directory.join("SERVICE.sock")).unwrap();
    if alias.path().exists() {
        assert!(Connection::connect(&alias).await.is_err());
        assert!(alias.bind().await.is_err());
        assert!(Connection::connect(&endpoint).await.is_ok());
    }
    assert_eq!(std::env::current_dir().unwrap(), cwd);
    bounded(host.shutdown()).await.unwrap();
    assert!(!endpoint.path().exists());
    service.shutdown().await.unwrap();
}
