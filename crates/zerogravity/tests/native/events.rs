//! Native SSE keeps the original ring, identities, grants and operation lifetimes.
use super::{event_support::*, support::*};
use std::time::Duration;
use tokio::{io::AsyncWriteExt, net::UnixStream};
use zerogravity::{
    Service,
    client::{
        MAX_OBSERVATION_PAGE, OBSERVATION_CAPACITY, ObservationCursor, ObservationKind,
        ObservationPage,
        adapter::{Command, CommandResult, ErrorInfo, Grants, ManagementCommand, Query},
    },
    native::{Connection, Error, Server},
};

#[tokio::test]
async fn observation_pages_preserve_wire_cursors_independent_readers_and_gap_handoff() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let fixture = Fixture::new();
    let endpoint = fixture.endpoint();
    let host = start(Server::new(client.clone()), &endpoint).await;
    let connection = bounded(Connection::connect(&endpoint)).await.unwrap();
    let discovery = serde_json::to_value(connection.info()).unwrap();
    assert_eq!(discovery["events"]["max_frame_bytes"], 64 * 1024);
    assert_eq!(discovery["events"]["max_page"], 64);
    assert_eq!(discovery["events"]["heartbeat_millis"], 5_000);
    assert_eq!(discovery["events"]["idle_timeout_millis"], 15_000);

    // Register before inspecting owners. A publication reflected in the snapshot
    // must still invalidate that snapshot when attachment begins afterwards.
    let cursor = bounded(connection.observation_start()).await.unwrap();
    assert_eq!(cursor, client.observations().start().unwrap());
    let operation = fixture.read(&client).await;
    assert!(
        client
            .operations()
            .list(None, 64)
            .unwrap()
            .entries
            .iter()
            .any(|entry| entry.id == operation)
    );
    let original = client
        .observations()
        .page(cursor, MAX_OBSERVATION_PAGE)
        .unwrap();
    assert_eq!(original.events.len(), 1);
    assert!(
        matches!(original.events[0].kind, ObservationKind::OperationFinished { id, success: true, .. } if id == operation)
    );
    let query = connection
        .query(Query::Observations {
            cursor,
            limit: MAX_OBSERVATION_PAGE,
        })
        .await
        .unwrap();
    let expected = query["value"].clone();

    let mut first = bounded(connection.events(cursor)).await.unwrap();
    let mut second = bounded(connection.events(cursor)).await.unwrap();
    assert_eq!(
        first.cursor(),
        cursor,
        "opening does not commit the retained first page"
    );
    let first_page = bounded(first.next()).await.unwrap().unwrap();
    assert_eq!(first_page, expected);
    assert_eq!(bounded(second.next()).await.unwrap().unwrap(), expected);
    assert_eq!(decode::<ObservationPage>(first_page), original);
    assert_eq!(first.cursor(), original.next);
    assert_eq!(second.cursor(), original.next);
    assert!(expected["events"][0]["sequence"].is_string());
    assert!(expected["events"][0]["timestamp_unix_ms"].is_string());
    assert_eq!(
        expected["events"][0]["id"]["service"],
        operation.service_id().to_string()
    );
    assert!(expected["events"][0]["id"]["sequence"].is_string());
    assert!(expected["missed"].is_string());
    assert!(expected["more"].is_boolean());

    let mut wire = WireStream::open(&endpoint, cursor).await;
    let event = wire.next().await.unwrap();
    assert_eq!(event.name, "observations");
    assert_eq!(event.id.as_deref(), Some(token(original.next).as_str()));
    assert_eq!(event.data, expected);
    assert!(!event.encoded.contains(PRIVATE));
    assert!(!event.encoded.contains(fixture.root.to_str().unwrap()));
    assert!(!event.encoded.contains("contents"));
    drop(wire);

    let reconnect = first.cursor();
    first.close();
    assert!(
        tokio::time::timeout(Duration::from_millis(20), second.next())
            .await
            .is_err()
    );
    assert_eq!(
        second.cursor(),
        reconnect,
        "cancelling an idle next preserves the cursor"
    );
    fixture.read(&client).await;
    let continued = bounded(second.next()).await.unwrap().unwrap();
    assert_eq!(
        decode::<ObservationPage>(continued.clone()),
        client
            .observations()
            .page(reconnect, MAX_OBSERVATION_PAGE)
            .unwrap()
    );
    let mut resumed = bounded(connection.events(reconnect)).await.unwrap();
    assert_eq!(resumed.cursor(), reconnect);
    assert_eq!(bounded(resumed.next()).await.unwrap().unwrap(), continued);
    assert_eq!(resumed.cursor(), second.cursor());
    second.close();
    resumed.close();

    let lagging = client.observations().start().unwrap();
    for _ in 0..OBSERVATION_CAPACITY + 3 {
        fixture.read(&client).await;
    }
    let original = client
        .observations()
        .page(lagging, MAX_OBSERVATION_PAGE)
        .unwrap();
    assert_eq!(original.missed, 3);
    assert_eq!(original.events.len(), OBSERVATION_CAPACITY);
    assert_eq!(original.events[0].sequence, lagging.next_sequence + 3);
    assert!(!original.more);
    let mut stream = bounded(connection.events(lagging)).await.unwrap();
    assert_eq!(stream.cursor(), lagging);
    assert_eq!(
        decode::<ObservationPage>(bounded(stream.next()).await.unwrap().unwrap()),
        original
    );
    assert_eq!(stream.cursor(), original.next);
    stream.close();

    // A gap requires another owner snapshot and a fresh cursor, not replay of
    // evicted notifications or replacement operation outcomes.
    let fresh = client.observations().start().unwrap();
    let operation = fixture.read(&client).await;
    assert!(
        client
            .operations()
            .list(None, 64)
            .unwrap()
            .entries
            .iter()
            .any(|entry| entry.id == operation)
    );
    let mut stream = bounded(connection.events(fresh)).await.unwrap();
    let page: ObservationPage = decode(bounded(stream.next()).await.unwrap().unwrap());
    assert_eq!(
        page,
        client
            .observations()
            .page(fresh, MAX_OBSERVATION_PAGE)
            .unwrap()
    );
    assert_eq!(page.missed, 0);
    assert!(
        matches!(page.events[0].kind, ObservationKind::OperationFinished { id, .. } if id == operation)
    );
    stream.close();
    bounded(host.shutdown()).await.unwrap();
    bounded(service.shutdown()).await.unwrap();
}

#[tokio::test]
async fn stream_opening_refuses_unsafe_protocol_grants_and_cursors_before_effects() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let fixture = Fixture::new();
    let adapter = fixture.adapter(&client);
    let cursor = client.observations().start().unwrap();
    let endpoint = fixture.endpoint();
    let host = start(Server::from_adapter(adapter.clone()), &endpoint).await;
    let connection = bounded(Connection::connect(&endpoint)).await.unwrap();
    let route = format!("/zg/v1/events?after={}", token(cursor));

    for invalid in [
        "/zg/v1/events".to_owned(),
        "/zg/v1/events?after=".to_owned(),
        format!("/zg/v1/events?after={}.00", cursor.service_id),
        "/zg/v1/events?after=18446744073709551616.0".to_owned(),
        format!("{route}&after={}", token(cursor)),
        format!("{route}&limit=1"),
        format!(
            "/zg/v1/events?after={}%2E{}",
            cursor.service_id, cursor.next_sequence
        ),
    ] {
        let response = raw(&endpoint, headers("GET", &invalid, "", 0).as_bytes()).await;
        assert_eq!(response.status, 400, "{invalid}: {}", response.json());
        assert_eq!(response.json()["error"]["code"], "invalid_event_cursor");
        assert!(response.json()["result"].is_null());
    }
    for extra in [
        "Last-Event-ID: ignored\r\n",
        "Transfer-Encoding: chunked\r\n",
    ] {
        let bytes = if extra.starts_with("Transfer-Encoding") {
            format!("GET {route} HTTP/1.1\r\nHost: zerogravity.local\r\n{extra}\r\n0\r\n\r\n")
        } else {
            headers("GET", &route, extra, 0)
        };
        let response = raw(&endpoint, bytes.as_bytes()).await;
        assert_eq!(response.status, 400, "{}", response.json());
    }
    // Promised input is not read for a route which cannot have a body.
    let response = raw(&endpoint, headers("GET", &route, "", 1024).as_bytes()).await;
    assert_eq!(response.status, 400);
    for (request, status) in [
        (
            format!("GET {route} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1024\r\n\r\n"),
            403,
        ),
        (headers("GET", &route, "Origin: null\r\n", 1024), 403),
        (
            format!("GET {route} HTTP/1.0\r\nHost: zerogravity.local\r\n\r\n"),
            505,
        ),
        (headers("GET", "/zg/v2/events?after=1.0", "", 0), 404),
        (headers("POST", &route, "", 0), 405),
    ] {
        assert_eq!(raw(&endpoint, request.as_bytes()).await.status, status);
    }

    for invalid in [
        ObservationCursor {
            service_id: cursor.service_id.wrapping_add(1),
            ..cursor
        },
        ObservationCursor {
            next_sequence: cursor.next_sequence + 1,
            ..cursor
        },
    ] {
        let expected = adapter
            .query(Query::Observations {
                cursor: invalid,
                limit: MAX_OBSERVATION_PAGE,
            })
            .unwrap_err();
        let response = raw(
            &endpoint,
            headers(
                "GET",
                &format!("/zg/v1/events?after={}", token(invalid)),
                "",
                0,
            )
            .as_bytes(),
        )
        .await;
        assert_eq!(response.status, expected.status);
        assert_eq!(
            decode::<ErrorInfo>(response.json()["error"].clone()),
            expected
        );
    }
    assert!(matches!(
        connection
            .events(ObservationCursor {
                service_id: cursor.service_id.wrapping_add(1),
                ..cursor
            })
            .await,
        Err(Error::Protocol("wrong_service"))
    ));
    let future = ObservationCursor {
        next_sequence: cursor.next_sequence + 1,
        ..cursor
    };
    match bounded(connection.events(future)).await {
        Err(Error::Remote(error)) => assert_eq!(
            error,
            adapter
                .query(Query::Observations {
                    cursor: future,
                    limit: MAX_OBSERVATION_PAGE
                })
                .unwrap_err()
        ),
        _ => panic!("original future-cursor refusal before stream acceptance"),
    }
    assert!(
        client
            .operations()
            .list(None, 64)
            .unwrap()
            .entries
            .is_empty()
    );
    assert!(
        client
            .observations()
            .page(cursor, MAX_OBSERVATION_PAGE)
            .unwrap()
            .events
            .is_empty()
    );
    bounded(host.shutdown()).await.unwrap();

    let denied = client.restricted(Grants::default());
    let expected = denied
        .query(Query::Observations {
            cursor,
            limit: MAX_OBSERVATION_PAGE,
        })
        .unwrap_err();
    let host = start(Server::from_adapter(denied), &endpoint).await;
    let response = raw(&endpoint, headers("GET", &route, "", 0).as_bytes()).await;
    assert_eq!(response.status, expected.status);
    assert_eq!(
        decode::<ErrorInfo>(response.json()["error"].clone()),
        expected
    );
    bounded(host.shutdown()).await.unwrap();
    let host = start(Server::new(client.clone()), &endpoint).await;
    let mut stream = bounded(connection.events(cursor)).await.unwrap();
    assert!(
        decode::<ObservationPage>(bounded(stream.next()).await.unwrap().unwrap())
            .events
            .is_empty()
    );
    stream.close();
    bounded(host.shutdown()).await.unwrap();
    bounded(service.shutdown()).await.unwrap();
}

#[tokio::test]
async fn idle_streams_outlive_exchange_timeout_and_close_with_original_lifetimes() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let fixture = Fixture::new();
    let adapter = fixture.adapter(&client);
    let endpoint = fixture.endpoint();
    let host = start(Server::from_adapter(adapter.clone()), &endpoint).await;
    let connection = bounded(Connection::connect(&endpoint)).await.unwrap();
    let cursor = client.observations().start().unwrap();
    let mut stream = bounded(connection.events(cursor)).await.unwrap();
    let initial: ObservationPage = decode(bounded(stream.next()).await.unwrap().unwrap());
    assert!(initial.events.is_empty());
    let began = tokio::time::Instant::now();
    for _ in 0..7 {
        let heartbeat: ObservationPage = decode(bounded(stream.next()).await.unwrap().unwrap());
        assert_eq!(heartbeat, initial);
        assert_eq!(stream.cursor(), cursor);
    }
    assert!(
        began.elapsed() >= Duration::from_secs(30),
        "valid idle stream has no 30-second exchange lifetime"
    );

    let accepted = connection
        .command(Command::Management {
            command: ManagementCommand::ReadSettings,
        })
        .await
        .unwrap();
    let CommandResult::Accepted(id) = decode(accepted) else {
        panic!("original accepted operation")
    };
    drop(stream);
    let retained = terminal(&connection, id).await;
    assert!(
        serde_json::to_value(&retained)
            .unwrap()
            .to_string()
            .contains(PRIVATE)
    );

    let cursor = client.observations().start().unwrap();
    let mut stream = bounded(connection.events(cursor)).await.unwrap();
    bounded(stream.next()).await.unwrap().unwrap();
    let mut wire = WireStream::open(&endpoint, cursor).await;
    assert_eq!(wire.next().await.unwrap().name, "observations");
    bounded(host.shutdown()).await.unwrap();
    match bounded(stream.next()).await {
        Err(Error::Remote(error)) => assert_eq!(error.code.as_ref(), "host_closed"),
        _ => panic!("explicit host terminal error"),
    }
    assert_eq!(stream.cursor(), cursor);
    assert!(bounded(stream.next()).await.unwrap().is_none());
    let event = wire.next().await.unwrap();
    assert_eq!(event.name, "error");
    assert!(event.id.is_none());
    assert_eq!(event.data["code"], "host_closed");
    assert!(wire.next().await.is_none());
    drop(wire);
    assert!(!client.inspect().unwrap().runtime.status.closed);

    let host = start(Server::from_adapter(adapter.clone()), &endpoint).await;
    assert_eq!(
        serde_json::to_value(terminal(&connection, id).await).unwrap(),
        serde_json::to_value(retained).unwrap()
    );
    let mut stream = bounded(connection.events(cursor)).await.unwrap();
    bounded(stream.next()).await.unwrap().unwrap();
    let mut wire = WireStream::open(&endpoint, cursor).await;
    wire.next().await.unwrap();
    bounded(service.shutdown()).await.unwrap();
    let expected = adapter
        .query(Query::Observations {
            cursor,
            limit: MAX_OBSERVATION_PAGE,
        })
        .unwrap_err();
    match bounded(stream.next()).await {
        Err(Error::Remote(error)) => assert_eq!(error, expected),
        _ => panic!("original Service closure error"),
    }
    assert_eq!(stream.cursor(), cursor);
    assert!(bounded(stream.next()).await.unwrap().is_none());
    let event = wire.next().await.unwrap();
    assert_eq!(event.name, "error");
    assert!(event.id.is_none());
    assert_eq!(decode::<ErrorInfo>(event.data), expected);
    assert!(wire.next().await.is_none());
    bounded(host.shutdown()).await.unwrap();
}

#[tokio::test]
async fn streams_share_request_capacity_and_release_leases_on_close_and_drop() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let fixture = Fixture::new();
    let endpoint = fixture.endpoint();
    let host = start(Server::from_adapter(fixture.adapter(&client)), &endpoint).await;
    let connection = bounded(Connection::connect(&endpoint)).await.unwrap();
    let cursor = client.observations().start().unwrap();
    let mut streams = Vec::new();
    for _ in 0..15 {
        let mut stream = bounded(connection.events(cursor)).await.unwrap();
        assert!(
            decode::<ObservationPage>(bounded(stream.next()).await.unwrap().unwrap())
                .events
                .is_empty()
        );
        streams.push(stream);
    }
    let mut stalled = bounded(UnixStream::connect(endpoint.path())).await.unwrap();
    bounded(stalled.write_all(headers("POST", "/zg/v1/commands", "", 1024).as_bytes()))
        .await
        .unwrap();
    bounded(async {
        loop {
            let response = raw(
                &endpoint,
                b"GET /zg/v1/info HTTP/1.1\r\nHost: zerogravity.local\r\n\r\n",
            )
            .await;
            if response.status == 429 {
                assert_eq!(response.json()["error"]["code"], "request_capacity");
                break;
            }
            assert_eq!(response.status, 200);
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(
        matches!(bounded(connection.events(cursor)).await, Err(Error::Remote(error)) if error.status == 429 && error.code.as_ref() == "request_capacity")
    );
    assert!(
        matches!(connection.query(Query::Tasks).await, Err(Error::Remote(error)) if error.status == 429 && error.code.as_ref() == "request_capacity")
    );
    assert!(
        matches!(connection.command(Command::Management { command: ManagementCommand::ReadSettings }).await, Err(Error::Remote(error)) if error.status == 429 && error.code.as_ref() == "request_capacity")
    );
    assert!(
        client
            .operations()
            .list(None, 64)
            .unwrap()
            .entries
            .is_empty()
    );
    drop(stalled);
    tasks_after_release(&connection).await;
    let mut stream = bounded(connection.events(cursor)).await.unwrap();
    bounded(stream.next()).await.unwrap().unwrap();
    streams.push(stream);
    assert!(
        matches!(connection.query(Query::Tasks).await, Err(Error::Remote(error)) if error.status == 429)
    );
    streams.pop().unwrap().close();
    tasks_after_release(&connection).await;
    let mut stream = bounded(connection.events(cursor)).await.unwrap();
    bounded(stream.next()).await.unwrap().unwrap();
    drop(stream);
    tasks_after_release(&connection).await;

    let mut survivor = streams.remove(0);
    drop(streams);
    fixture.read(&client).await;
    let page: ObservationPage = decode(bounded(survivor.next()).await.unwrap().unwrap());
    assert_eq!(
        page,
        client
            .observations()
            .page(cursor, MAX_OBSERVATION_PAGE)
            .unwrap()
    );
    survivor.close();
    bounded(host.shutdown()).await.unwrap();
    bounded(service.shutdown()).await.unwrap();
}
