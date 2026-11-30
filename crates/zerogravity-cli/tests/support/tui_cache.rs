//! Controlled original cache owners; no executable model or model-weight input.
use super::*;
use zerogravity::{
    cache::{CacheOptions, CacheStore, ManifestSource},
    client::adapter::{AdapterClient, ManagementContext, ManagementOutcome, TaskOperationState},
    service::{OperationId, OperationKind, OperationState},
};

const ALIAS: &str = "tui-observed-host";

fn controlled_cache(fixture: &Fixture, count: usize) -> (PathBuf, Vec<String>, u64) {
    let input = fixture.root.join("controlled-input");
    std::fs::create_dir(&input).unwrap();
    for (name, bytes) in [
        ("model.gguf", b"no executable model\n".as_slice()),
        ("config.json", b"{}\n".as_slice()),
        ("tokenizer.json", b"{}\n".as_slice()),
    ] {
        std::fs::write(input.join(name), bytes).unwrap();
    }
    let (store, memory) = cache_fixture::cache_store(&fixture.root);
    let mut digests = Vec::new();
    for index in 0..count {
        digests.push(cache_fixture::commit_snapshot(
            &input,
            &store,
            &memory,
            ManifestSource::new("local", "/private/tui-cache-input", format!("v{index}")).unwrap(),
            &[],
            None,
        ));
    }
    let bytes = store
        .open_snapshot_descriptors(&digests[0])
        .unwrap()
        .manifest()
        .total_bytes();
    digests.sort();
    if count > 1 {
        // Human aliases are disposable naming; only canonical refs retain snapshots.
        let source = store
            .open_snapshot_descriptors(&digests[1])
            .unwrap()
            .manifest()
            .source()
            .clone();
        let protected = cache_fixture::commit_snapshot(
            &input,
            &store,
            &memory,
            source,
            &[],
            Some("tui-protected"),
        );
        assert_eq!(
            protected, digests[1],
            "canonical reference substituted a snapshot"
        );
        assert_eq!(
            store
                .resolve_ref("tui-protected")
                .unwrap()
                .manifest()
                .digest()
                .unwrap(),
            digests[1]
        );
    }
    drop(store);
    drop(memory);
    (
        fixture.root.join("cache/abird/zerogravity/models"),
        digests,
        bytes,
    )
}

fn operations(client: &zerogravity::Client) -> Vec<zerogravity::service::OperationSnapshot> {
    client.operations().list(None, 64).unwrap().entries
}

fn last_operation(client: &zerogravity::Client, kind: OperationKind) -> OperationId {
    operations(client)
        .into_iter()
        .filter(|entry| entry.kind == kind)
        .max_by_key(|entry| entry.id.sequence())
        .expect("original native operation")
        .id
}

fn outcome(adapter: &AdapterClient, id: OperationId) -> ManagementOutcome {
    let deadline = Instant::now() + LIMIT;
    loop {
        let QueryResult::Operation(operation) = adapter.query(Query::Operation { id }).unwrap()
        else {
            panic!("original operation result");
        };
        match operation.state {
            TaskOperationState::ManagementSucceeded(outcome) => return outcome,
            TaskOperationState::Running | TaskOperationState::Queued => {}
            state => panic!("unexpected original operation state: {state:?}"),
        }
        assert!(
            Instant::now() < deadline,
            "original operation did not finish"
        );
        thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn attached_models_devices_and_cache_actions_preserve_exact_original_owners() {
    let fixture = Arc::new(Fixture::new());
    fixture.poison_local_cache();
    let (cache_root, digests, bytes) = controlled_cache(&fixture, 34);
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let adapter = client.restricted(Grants {
            observe: true, maintain_cache: true, ..Default::default()
        }).with_management(ManagementContext {
            configuration: None, cache_root: Some(cache_root.clone()),
        });
        let QueryResult::CacheInventory(first) = adapter.query(Query::CacheInventory { after: None, limit: 32 }).unwrap() else {
            panic!("original first page");
        };
        assert_eq!(first.entries.len(), 32);
        assert_eq!(first.next.as_deref(), Some(digests[31].as_str()));
        assert_eq!(first.entries.iter().map(|row| row.digest.as_str()).collect::<Vec<_>>(),
            digests[..32].iter().map(String::as_str).collect::<Vec<_>>());
        let QueryResult::DeviceInventory(devices) = adapter.query(Query::DeviceInventory {}).unwrap() else {
            panic!("original device facts");
        };
        assert!(devices.observed_unix_ms > 0);
        let cpu_index = devices.devices.iter().position(|device| device.id == "cpu:0").unwrap();
        let expected = fixture.root.join("cache-expected.json");
        std::fs::write(&expected, serde_json::to_vec(&serde_json::json!({
            "scenario": "cache", "digests": digests, "bytes": bytes, "alias": ALIAS,
            "cpu_index": cpu_index, "device": devices.devices[cpu_index],
            "private": [fixture.client, cache_root, "/private/tui-cache-input"],
        })).unwrap()).unwrap();
        let service_id = adapter.service_id();
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();
        let host = Server::from_adapter(adapter.clone()).serve(endpoint.clone()).await.unwrap();
        let test_fixture = Arc::clone(&fixture);
        let test_client = client.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let store = CacheStore::open_existing(CacheOptions::new(Some(cache_root.clone()), 16 * 1024u64.pow(3))).unwrap();
            let mut driver = test_fixture.driver(service_id, Some(&expected));
            driver.step("cache_pages", Duration::from_secs(30));
            assert!(operations(&test_client).is_empty(), "observation created native work");
            driver.proceed();

            driver.step("cache_verified", LIMIT);
            let inspected = last_operation(&test_client, OperationKind::CacheInspection);
            assert!(matches!(outcome(&adapter, inspected), ManagementOutcome::Cached {
                snapshot, bytes: seen, files: 3, payload_verified: false,
            } if snapshot == digests[0] && seen == bytes));
            let verified = last_operation(&test_client, OperationKind::CacheVerification);
            assert!(matches!(outcome(&adapter, verified), ManagementOutcome::Cached {
                snapshot, bytes: seen, files: 3, payload_verified: true,
            } if snapshot == digests[0] && seen == bytes));
            driver.proceed();

            driver.step("cache_preview", LIMIT);
            assert!(matches!(outcome(&adapter, last_operation(&test_client, OperationKind::CacheReclamation)),
                ManagementOutcome::Reclaimed { status, report: Some(report), .. }
                    if status == "dry_run" && report.snapshot == digests[0] && !report.retired));
            let held = store.open_snapshot_descriptors(&digests[0]).unwrap();
            driver.proceed();
            driver.step("cache_busy", LIMIT);
            assert!(matches!(outcome(&adapter, last_operation(&test_client, OperationKind::CacheReclamation)),
                ManagementOutcome::Reclaimed { status, .. } if status == "busy"));
            assert!(store.list_snapshots().unwrap().contains(&digests[0]));
            drop(held);
            driver.proceed();

            driver.step("cache_removed", LIMIT);
            assert!(matches!(outcome(&adapter, last_operation(&test_client, OperationKind::CacheReclamation)),
                ManagementOutcome::Reclaimed { status, report: Some(report), .. }
                    if status == "durable" && report.snapshot == digests[0] && report.retired));
            assert!(!store.list_snapshots().unwrap().contains(&digests[0]));
            driver.proceed();

            driver.step("cache_alias_form", LIMIT);
            let publication = File::options().read(true).write(true)
                .open(cache_root.join("locks/publication")).unwrap();
            rustix::fs::flock(&publication, rustix::fs::FlockOperation::NonBlockingLockExclusive).unwrap();
            driver.proceed();
            driver.step("cache_alias_submitted", LIMIT);
            let deadline = Instant::now() + LIMIT;
            let original = loop {
                if let Some(operation) = operations(&test_client).into_iter()
                    .find(|operation| operation.kind == OperationKind::CacheAlias
                        && matches!(operation.state, OperationState::Running)) {
                    break operation.id;
                }
                assert!(Instant::now() < deadline, "alias was never accepted by the original owner");
                thread::sleep(Duration::from_millis(5));
            };
            driver.proceed();
            driver.step("cache_alias_detached", Duration::from_secs(3));
            let retained = test_client.operations().get(original).unwrap();
            assert!(matches!(retained.state, OperationState::Running));
            assert!(!retained.cancellation_requested, "observer exit cancelled accepted native work");
            drop(publication);
            assert!(matches!(outcome(&adapter, original),
                ManagementOutcome::CacheAlias { name, snapshot: Some(snapshot), changed: true, .. }
                    if name == ALIAS && snapshot == digests[1]));
            let before_reconnect = operations(&test_client).into_iter().map(|entry| entry.id).collect::<Vec<_>>();
            driver.proceed();

            driver.step("cache_reconnected", LIMIT);
            assert_eq!(operations(&test_client).into_iter().map(|entry| entry.id).collect::<Vec<_>>(),
                before_reconnect, "reconnect replayed accepted management");
            assert_eq!(store.list_by_name().unwrap().into_iter()
                .find(|entry| entry.name() == ALIAS).unwrap().snapshot(), digests[1]);
            driver.proceed();

            driver.step("cache_referenced", LIMIT);
            assert!(matches!(outcome(&adapter, last_operation(&test_client, OperationKind::CacheReclamation)),
                ManagementOutcome::Reclaimed { status, references: Some(references), .. }
                    if status == "referenced" && references > 0));
            assert!(store.list_snapshots().unwrap().contains(&digests[1]));
            driver.proceed();

            driver.step("cache_devices", LIMIT);
            assert_eq!(test_client.inspect().unwrap().runtime.status.loaded_models, 0);
            test_fixture.local_untouched();
            driver.proceed();

            driver.step("cache_before_failure", LIMIT);
            let backup = cache_root.with_file_name("models-hidden");
            std::fs::rename(&cache_root, &backup).unwrap();
            std::fs::write(&cache_root, b"owned fixture makes cache observation fail").unwrap();
            let before_failure = operations(&test_client).len();
            driver.proceed();
            driver.step("cache_failed_blocked", LIMIT);
            assert_eq!(operations(&test_client).len(), before_failure, "failed observation admitted a stale action");
            std::fs::remove_file(&cache_root).unwrap();
            std::fs::rename(backup, &cache_root).unwrap();
            driver.proceed();
            driver.step("cache_restored", LIMIT);
            driver.finish();
            assert_eq!(operations(&test_client).iter().filter(|entry| entry.kind == OperationKind::CacheAlias).count(), 1);
            assert!(!test_client.inspect().unwrap().runtime.status.closed);
            test_fixture.local_untouched();
            (original, digests[1].clone())
        }).await;
        let retained = if let Ok((id, _)) = &exercise {
            match ControlClient::connect(&endpoint).await {
                Ok(control) => control.operation(*id).await.map_err(|error| error.to_string()),
                Err(error) => Err(error.to_string()),
            }
        } else { Err("cache exercise failed".into()) };
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        drop(client);
        let service_cleanup = tokio::time::timeout(LIMIT, service.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok());
        assert!(service_cleanup.unwrap().is_ok());
        assert!(exercise.is_ok(), "PTY cache exercise failed; see driver diagnostics");
        let (_, digest) = exercise.unwrap();
        assert!(matches!(retained.unwrap().state,
            TaskOperationState::ManagementSucceeded(ManagementOutcome::CacheAlias {
                snapshot: Some(snapshot), changed: true, ..
            }) if snapshot == digest));
        fixture.local_untouched();
    });
}

#[test]
fn attached_cold_cache_reader_cancels_withheld_query_before_terminal_restore() {
    use std::os::unix::{fs::MetadataExt as _, net::UnixListener};
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let fixture = Arc::new(Fixture::new());
    fixture.poison_local_cache();
    let (cache_root, digests, bytes) = controlled_cache(&fixture, 1);
    let expected = fixture.root.join("stalled-cache.json");
    std::fs::write(
        &expected,
        serde_json::to_vec(&serde_json::json!({
            "scenario": "cache_stalled", "digests": digests, "bytes": bytes,
        }))
        .unwrap(),
    )
    .unwrap();
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let adapter = client.restricted(Grants {
            observe: true, maintain_cache: true, ..Default::default()
        }).with_management(ManagementContext { configuration: None, cache_root: Some(cache_root) });
        let service_id = adapter.service_id();
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();
        let host = Server::from_adapter(adapter).serve(endpoint.clone()).await.unwrap();
        // Replay only this exact original read-only snapshot while the cold query stalls.
        let connection = zerogravity::native::Connection::connect(&endpoint).await.unwrap();
        let snapshot = connection.query(Query::ControlSnapshot {}).await.unwrap();
        drop(connection);
        let test_fixture = Arc::clone(&fixture);
        let started = tokio::task::spawn_blocking(move || {
            let mut driver = test_fixture.driver(service_id, Some(&expected));
            driver.step("cache_stalled_ready", Duration::from_secs(30));
            driver
        }).await;
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok());
        let mut driver = match started {
            Ok(driver) => driver,
            Err(error) => {
                assert!(tokio::time::timeout(LIMIT, service.shutdown()).await.unwrap().is_ok());
                panic!("initial cache PTY failed: {error}");
            }
        };
        assert!(!fixture.endpoint.exists());
        let listener = UnixListener::bind(&fixture.endpoint).unwrap();
        std::fs::set_permissions(&fixture.endpoint, Permissions::from_mode(0o600)).unwrap();
        let inode = std::fs::metadata(&fixture.endpoint).unwrap().ino();
        listener.set_nonblocking(true).unwrap();
        let listener = tokio::net::UnixListener::from_std(listener).unwrap();
        driver.proceed();
        let mut peer = tokio::time::timeout(LIMIT, async {
            loop {
                let (mut peer, _) = listener.accept().await.unwrap();
                let mut head = Vec::new();
                while !head.ends_with(b"\r\n\r\n") {
                    head.push(peer.read_u8().await.unwrap());
                    assert!(head.len() < 8192);
                }
                let head = std::str::from_utf8(&head).unwrap();
                assert!(head.starts_with("POST /zg/v1/queries HTTP/1.1\r\n"));
                let length = head.lines().find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length").then(|| value.trim().parse::<usize>().unwrap())
                }).unwrap();
                assert!(length < 4096);
                let mut body = vec![0; length];
                peer.read_exact(&mut body).await.unwrap();
                let query: serde_json::Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(query["context"]["service_id"], service_id.to_string());
                match query["request"]["kind"].as_str().unwrap() {
                    "cache_inventory" => {
                        assert_eq!(query["request"]["limit"], 32);
                        assert!(query["request"]["after"].is_null());
                        break peer;
                    }
                    "control_snapshot" => {
                        let body = serde_json::to_vec(&serde_json::json!({"result": snapshot, "error": null})).unwrap();
                        peer.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).as_bytes()).await.unwrap();
                        peer.write_all(&body).await.unwrap();
                        peer.shutdown().await.unwrap();
                    }
                    kind => panic!("unexpected request while observing cache: {kind}"),
                }
            }
        }).await.unwrap();
        let test_fixture = Arc::clone(&fixture);
        let exercise = tokio::task::spawn_blocking(move || {
            let started = Instant::now();
            driver.proceed();
            driver.step("cache_stalled_restored", Duration::from_secs(3));
            driver.finish();
            assert!(started.elapsed() < Duration::from_secs(3));
            test_fixture.local_untouched();
        }).await;
        let was_closed = client.inspect().unwrap().runtime.status.closed;
        let mut byte = [0];
        let closed = tokio::time::timeout(LIMIT, peer.read(&mut byte)).await;
        drop(peer);
        drop(listener);
        assert_eq!(std::fs::metadata(&fixture.endpoint).unwrap().ino(), inode);
        std::fs::remove_file(&fixture.endpoint).unwrap();
        assert!(operations(&client).is_empty());
        drop(client);
        let cleanup = tokio::time::timeout(LIMIT, service.shutdown()).await;
        assert!(cleanup.unwrap().is_ok());
        assert!(exercise.is_ok(), "stalled cache PTY failed; see driver diagnostics");
        assert!(!was_closed);
        assert_eq!(closed.unwrap().unwrap(), 0);
        fixture.local_untouched();
    });
}
