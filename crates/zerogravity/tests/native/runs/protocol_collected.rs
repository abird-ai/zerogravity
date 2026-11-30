// Included in `protocol` to share the real Fixture, discovery and Unix peer helpers.
const CANCEL_TOKEN: &str = "0123456789abcdef0123456789abcdef";

fn pinned(discovery: &Value, request: Value) -> Value {
    json!({
        "context": {"service_id": discovery["service_id"], "grants": discovery["capabilities"]["grants"]},
        "request": request,
    })
}

fn collected_input(discovery: &Value) -> (RunRequest, Value) {
    let service_id = discovery["service_id"].as_str().unwrap().parse().unwrap();
    let input = RunRequest {
        max_result_bytes: MAX_RUN_RESULT_BYTES,
        ..request(missing(service_id))
    };
    let mut wire = serde_json::to_value(&input).unwrap();
    wire["target"]["reference"] = exact(wire["target"]["reference"].take());
    (input, wire)
}

#[tokio::test]
async fn deferred_hostile_terminal_drains_after_cancelled_wait_and_cancel_errors_then_caches() {
    fn assert_send<T: Send>() {}
    assert_send::<CollectedRun>();
    let service = Service::embedded().await.unwrap();
    let fixture = Fixture::new();
    let discovery = discovery(&service, &fixture).await;
    bounded(service.shutdown()).await.unwrap();
    let service_id = discovery["service_id"].as_str().unwrap().parse().unwrap();
    let reference = acceptance(service_id);
    let capability = json!({"reference": reference, "cancel_token": CANCEL_TOKEN});
    let (input, wire) = collected_input(&discovery);
    let expected_start = pinned(&discovery, wire);
    let expected_cancel = pinned(&discovery, capability.clone());
    let text = format!("λ{}", "\0".repeat(MAX_RUN_RESULT_BYTES - 2));
    let expected = output(&reference, &text);
    let done = event("done", &expected);
    assert!(done.len() > 6 * 1024 * 1024);
    let split = done.find('λ').unwrap() + 1;
    let mut prefix = event("started", &capability).into_bytes();
    prefix.extend_from_slice(&done.as_bytes()[..split]);
    let suffix = done.as_bytes()[split..].to_vec();
    let (endpoint, listener) = bind_peer(&fixture);
    let peer = tokio::spawn(async move {
        let (mut socket, posted) = open_peer(
            &listener,
            &discovery,
            "/zg/v1/runs/start",
            &prefix,
            prefix.len() + suffix.len(),
        )
        .await;
        assert_eq!(posted, expected_start);
        for remote in [false, true] {
            let (mut cancel, posted) = receive(&listener, "POST", "/zg/v1/runs/cancel").await;
            assert_eq!(posted, expected_cancel);
            if remote {
                reply_json(&mut cancel, 403, &json!({
                    "result": null,
                    "error": {"status": 403, "code": "permission_denied", "message": "Original refusal"},
                })).await;
            }
        }
        // The caller is not polling result(): completing this >6 MiB write and
        // observing closure proves that the owned transport reader drains alone.
        bounded(socket.write_all(&suffix)).await.unwrap();
        assert_eq!(bounded(socket.read(&mut [0])).await.unwrap(), 0);
    });
    let connection = bounded(Connection::connect(&endpoint)).await.unwrap();
    let mut run = bounded(connection.start_run(input)).await.unwrap();
    drop(connection);
    assert_eq!(
        serde_json::to_value(run.reference()).unwrap(),
        native(reference)
    );
    assert!(!format!("{run:?}").contains(CANCEL_TOKEN));
    assert!(!format!("{run:?}").contains("cancel_token"));
    assert!(
        tokio::time::timeout(Duration::from_millis(20), run.result())
            .await
            .is_err()
    );
    assert!(bounded(run.cancel()).await.is_err());
    assert!(
        matches!(bounded(run.cancel()).await, Err(Error::Remote(error))
        if error.code.as_ref() == "permission_denied" && error.message.as_ref() == "Original refusal")
    );
    bounded(peer).await.unwrap();
    let expected = native(expected);
    assert_eq!(
        serde_json::to_value(bounded(run.result()).await.unwrap()).unwrap(),
        expected
    );
    assert_eq!(
        serde_json::to_value(run.result().await.unwrap()).unwrap(),
        expected
    );
    assert!(!run.cancel().await.unwrap());
}

#[tokio::test]
async fn older_host_is_refused_before_submission_without_fallback() {
    let service = Service::embedded().await.unwrap();
    let fixture = Fixture::new();
    let mut discovery = discovery(&service, &fixture).await;
    bounded(service.shutdown()).await.unwrap();
    let (input, _) = collected_input(&discovery);
    discovery["runs"]
        .as_object_mut()
        .unwrap()
        .remove("collected");
    let (endpoint, listener) = bind_peer(&fixture);
    let peer = tokio::spawn(async move {
        serve_discovery(&listener, &discovery).await;
        assert!(
            tokio::time::timeout(Duration::from_millis(30), listener.accept())
                .await
                .is_err()
        );
    });
    let connection = bounded(Connection::connect(&endpoint)).await.unwrap();
    assert!(matches!(
        bounded(connection.start_run(input)).await,
        Err(Error::Protocol("native_collected_runs_unavailable"))
    ));
    bounded(peer).await.unwrap();
}

async fn idle_collected_pair(
    fixture: &Fixture,
    discovery: &Value,
) -> (CollectedRun, std::os::unix::net::UnixStream) {
    let service_id = discovery["service_id"].as_str().unwrap().parse().unwrap();
    let capability = json!({"reference": acceptance(service_id), "cancel_token": CANCEL_TOKEN});
    let prefix = event("started", &capability);
    let (input, wire) = collected_input(discovery);
    let (endpoint, listener) = bind_peer(fixture);
    let client = async {
        let connection = bounded(Connection::connect(&endpoint)).await.unwrap();
        bounded(connection.start_run(input)).await.unwrap()
    };
    let server = async {
        let (socket, posted) = open_peer(
            &listener,
            discovery,
            "/zg/v1/runs/start",
            prefix.as_bytes(),
            prefix.len() + 1,
        )
        .await;
        assert_eq!(posted, pinned(discovery, wire));
        socket.into_std().unwrap()
    };
    bounded(async { tokio::join!(client, server) }).await
}

#[test]
fn runtime_shutdown_and_drop_release_original_io_with_public_retained_handles() {
    let fixture = Fixture::new();
    let (mut retained, mut socket, discovery) = {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let service = Service::embedded().await.unwrap();
            let discovery = discovery(&service, &fixture).await;
            bounded(service.shutdown()).await.unwrap();
            let (run, socket) = idle_collected_pair(&fixture, &discovery).await;
            (run, socket, discovery)
        })
    }; // Runtime destruction must release even an unpolled reader, not the handle.
    assert_eq!(std::io::Read::read(&mut socket, &mut [0]).unwrap(), 0);
    {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            assert!(matches!(
                bounded(retained.result()).await,
                Err(Error::Io { .. })
            ));
            let fixture = Fixture::new();
            let (run, mut socket) = idle_collected_pair(&fixture, &discovery).await;
            drop(run);
            // No intervening runtime yield: owner drop synchronously closes IO.
            assert_eq!(std::io::Read::read(&mut socket, &mut [0]).unwrap(), 0);
        });
    }
}
