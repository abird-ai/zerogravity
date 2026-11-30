//! Attached controls retain the original live transfer, checkpoint and publication.
use super::*;
use std::sync::{Arc, atomic::AtomicUsize};
#[path = "controlled_transfer.rs"]
mod controlled;
use controlled::*;
use zerogravity::{
    Service,
    artifacts::cache::{CacheOptions, CacheStore},
    client::adapter::{
        AcquisitionContext, AdapterClient, Command as NativeCommand, DownloadView, Grants,
    },
    control::{DownloadCommand, DownloadStatus},
    native::{Endpoint, Server},
    service::{OperationState, RetainedValue},
};

fn command(row: &DownloadView, command: &str) -> Value {
    json!({"kind":"download","service_id":row.reference.service_id.to_string(),
        "operation_id":row.reference.id.to_string(),"command":command})
}
fn pull(repository: &str) -> Value {
    json!({"kind":"acquire","consent":true,"request":{"kind":"files",
        "provider":"hugging_face","repository":repository,"revision":PIN,
        "paths":["LICENSE"],"subfolder":null}})
}
fn web(fixture: &Fixture) -> Process {
    let binary = std::env::var_os("ZG_TRANSFER_WEB_BINARY")
        .unwrap_or_else(|| env!("CARGO_BIN_EXE_zerogravity").into());
    fixture.spawn_binary(
        &binary,
        &fixture.client,
        &[
            "web",
            "--connect",
            fixture.endpoint.to_str().unwrap(),
            "--listen",
            "127.0.0.1:0",
        ],
    )
}
fn pause(browser: &Browser, adapter: &AdapterClient, gate: &Gate, through: usize) -> DownloadView {
    wait_blocked(gate, through - 128);
    let row = observed(adapter).unwrap();
    assert_eq!(browser.post(&command(&row, "pause")).status, 202);
    assert_eq!(
        observed(adapter).unwrap().status,
        DownloadStatus::PauseRequested
    );
    gate.allowed.store(through, Ordering::Release);
    let row = wait_view(adapter, |row| row.status == DownloadStatus::Paused);
    assert_eq!(row.checkpoint_bytes, through as u64);
    assert_eq!(
        gate.active.load(Ordering::Acquire),
        0,
        "paused owner retained a response body"
    );
    row
}

#[test]
fn attached_transfer_controls_preserve_original_pause_resume_cancel_and_reconnect() {
    let _staging = ACQUISITION_STAGING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = Arc::new(Fixture::new());
    let gate = Arc::new(Gate::default());
    let cache = CacheOptions::new(
        Some(fixture.host.join("PRIVATE_TRANSFER_CACHE")),
        64 * 1024 * 1024,
    );
    let mut acquisition = AcquisitionContext::new(cache.clone());
    acquisition.transport = Some(Arc::new(Transport(gate.clone())));
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let observer = client.restricted(Grants {
            observe: true,
            ..Default::default()
        });
        let controller = client.restricted(Grants {
            observe: true,
            control_download: true,
            ..Default::default()
        });
        let host = Server::from_adapter(
            client
                .restricted(Grants {
                    observe: true,
                    acquire: true,
                    control_download: true,
                    ..Default::default()
                })
                .with_acquisition(acquisition),
        )
        .serve(Endpoint::new(fixture.endpoint.clone()).unwrap())
        .await
        .unwrap();
        let test_fixture = fixture.clone();
        let test_gate = gate.clone();
        let test_cache = cache.clone();
        let test_client = client.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let _stop = Stop(test_gate.clone());
            let mut process = web(&test_fixture);
            let mut browser = process.browser();
            let initial = browser.snapshot();
            assert_eq!(initial["capabilities"]["download_observation"], true);
            assert_eq!(initial["capabilities"]["control_download"], true);
            assert!(initial["download"].is_null());
            let response = browser.post(&pull("fixture/live"));
            assert_eq!(response.status, 202);
            let action = response.json()["id"].as_str().unwrap().to_owned();
            let row = wait_view(&observer, |row| row.total_bytes == 128);
            assert!(row.source.is_none() && row.path.is_none());
            assert!(
                observer
                    .command(NativeCommand::ControlDownload {
                        reference: row.reference,
                        command: DownloadCommand::Pause,
                    })
                    .is_err()
            );
            let mut foreign = command(&row, "pause");
            foreign["service_id"] = json!((row.reference.service_id + 1).to_string());
            assert_ne!(browser.post(&foreign).status, 202);
            let mut stale = command(&row, "pause");
            stale["operation_id"] = json!((row.reference.id + 1).to_string());
            assert_eq!(browser.post(&stale).status, 409);
            let mut missing = command(&row, "pause");
            missing.as_object_mut().unwrap().remove("service_id");
            assert_ne!(browser.post(&missing).status, 202);
            assert_eq!(observed(&observer).unwrap().status, DownloadStatus::Running);
            let first = pause(&browser, &observer, &test_gate, 256);
            let snapshot = browser.snapshot();
            assert_eq!(snapshot["download"]["id"], first.reference.id.to_string());
            assert_eq!(
                snapshot["download"]["service_id"],
                first.reference.service_id.to_string()
            );
            assert_eq!(snapshot["download"]["total_bytes"], "256");
            assert_eq!(snapshot["download"]["checkpoint_bytes"], "256");
            for secret in [
                "fixture/live",
                "LICENSE",
                VALIDATOR,
                "PRIVATE_TRANSFER_CACHE",
                &browser.key,
            ] {
                assert!(!snapshot.to_string().contains(secret));
            }
            let before = test_client.operations().list(None, 64).unwrap().entries;
            assert_eq!(before.len(), 1);
            let native_id = before[0].id;
            assert!(matches!(
                before[0].state,
                OperationState::Running | OperationState::Queued
            ));

            let second_checkpoint = Arc::new(AtomicUsize::new(640));
            if std::env::var_os("ZG_TRANSFER_BROWSER_SMOKE").is_some() {
                let driver_gate = test_gate.clone();
                let driver_checkpoint = second_checkpoint.clone();
                let driver = thread::spawn(move || {
                    let deadline = Instant::now() + Duration::from_secs(40);
                    let mut step = 0;
                    while step < 4 && !driver_gate.stopped.load(Ordering::Acquire) {
                        let row = observed(&controller).unwrap();
                        match (step, row.status) {
                            (0, DownloadStatus::Running) => {
                                driver_gate.allowed.store(512, Ordering::Release);
                                step = 1;
                            }
                            (1, DownloadStatus::PauseRequested) => {
                                driver_gate.allowed.store(640, Ordering::Release);
                                step = 2;
                            }
                            (1 | 2, DownloadStatus::Paused) => {
                                assert!(row.checkpoint_bytes > 256 && row.checkpoint_bytes <= 640);
                                driver_checkpoint
                                    .store(row.checkpoint_bytes as usize, Ordering::Release);
                                step = 3;
                            }
                            (3, DownloadStatus::Running) => {
                                driver_gate.allowed.store(SIZE, Ordering::Release);
                                step = 4;
                            }
                            _ => {}
                        }
                        assert!(
                            Instant::now() < deadline,
                            "browser transfer control deadline"
                        );
                        thread::sleep(Duration::from_millis(2));
                    }
                });
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    browser_smoke(
                        &browser,
                        &test_fixture.root,
                        "--attached-transfers",
                        "transfer-browser-done",
                    );
                }));
                if result.is_err() {
                    test_gate.stopped.store(true, Ordering::Release);
                }
                let driven = driver.join();
                result.unwrap();
                driven.unwrap();
            } else {
                assert_eq!(browser.post(&command(&first, "resume")).status, 202);
                test_gate.allowed.store(512, Ordering::Release);
                wait_view(&observer, |row| row.total_bytes == 512);
                let parked = pause(&browser, &observer, &test_gate, 640);
                process.signal();
                assert_eq!(observed(&observer).unwrap().status, DownloadStatus::Paused);
                process = web(&test_fixture);
                let reconnected = process.browser();
                assert_eq!(
                    reconnected.snapshot()["download"]["id"],
                    parked.reference.id.to_string()
                );
                assert_eq!(
                    test_client
                        .operations()
                        .list(None, 64)
                        .unwrap()
                        .entries
                        .len(),
                    1
                );
                assert_eq!(reconnected.post(&command(&parked, "resume")).status, 202);
                browser = reconnected;
                test_gate.allowed.store(SIZE, Ordering::Release);
            }
            let done = wait_view(&observer, |row| row.status.terminal());
            assert_eq!(done.reference, first.reference);
            assert_eq!(done.status, DownloadStatus::Durable);
            assert_eq!(done.total_bytes, SIZE as u64);
            // Live pause reopens the same transaction; this counter records cold recovery.
            assert_eq!(done.resumed_bytes, 0);
            assert_eq!(
                *test_gate.ranges.lock().unwrap(),
                vec![0, 256, second_checkpoint.load(Ordering::Acquire) as u64]
            );
            let deadline = Instant::now() + LIMIT;
            let retained = loop {
                if let OperationState::Completed(value) =
                    test_client.operations().get(native_id).unwrap().state
                {
                    break value;
                }
                assert!(Instant::now() < deadline);
                thread::sleep(Duration::from_millis(2));
            };
            let RetainedValue::Pulled(source) = retained.as_ref().as_ref().unwrap() else {
                panic!("original acquired source")
            };
            assert_eq!(source.cache_options().root, test_cache.root);
            assert_eq!(source.snapshot(), done.snapshot.as_deref().unwrap());
            let store = CacheStore::open_existing(test_cache.clone()).unwrap();
            let verified = store.verify_snapshot(source.snapshot()).unwrap();
            let mut contents = Vec::new();
            verified
                .file("LICENSE")
                .unwrap()
                .read_to_end(&mut contents)
                .unwrap();
            assert_eq!(contents, vec![b'x'; SIZE]);
            drop(verified);
            assert_eq!(store.list_snapshots().unwrap().len(), 1);
            drop(store);
            assert_eq!(
                test_client.inspect().unwrap().runtime.status.loaded_models,
                0
            );
            if std::env::var_os("ZG_TRANSFER_BROWSER_SMOKE").is_some() {
                assert_eq!(browser.terminal(&action)["state"], "completed");
            }
            assert_eq!(browser.post(&command(&done, "resume")).status, 409);
            assert_eq!(
                test_client
                    .operations()
                    .list(None, 64)
                    .unwrap()
                    .entries
                    .len(),
                1
            );

            test_gate.allowed.store(128, Ordering::Release);
            let response = browser.post(&pull("fixture/cancel"));
            assert_eq!(response.status, 202);
            let cancel_action = response.json()["id"].as_str().unwrap().to_owned();
            let next = wait_view(&observer, |row| {
                row.reference != first.reference && row.total_bytes == 128
            });
            assert_eq!(browser.post(&command(&first, "cancel")).status, 409);
            assert!(!observed(&observer).unwrap().cancel_requested);
            let parked = pause(&browser, &observer, &test_gate, 256);
            assert_eq!(browser.post(&command(&parked, "cancel")).status, 202);
            assert_eq!(
                wait_view(&observer, |row| row.status.terminal()).status,
                DownloadStatus::Cancelled
            );
            assert_ne!(browser.terminal(&cancel_action)["state"], "completed");
            assert_eq!(observed(&observer).unwrap().reference, next.reference);

            test_gate.allowed.store(128, Ordering::Release);
            assert_eq!(browser.post(&pull("fixture/shutdown")).status, 202);
            wait_view(&observer, |row| {
                row.reference != next.reference && row.total_bytes == 128
            });
            pause(&browser, &observer, &test_gate, 256);
            process.signal();
            assert_eq!(observed(&observer).unwrap().status, DownloadStatus::Paused);
            test_fixture.local_untouched();
        })
        .await;
        let native_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        let service_cleanup = tokio::time::timeout(LIMIT, service.shutdown()).await;
        assert!(native_cleanup.unwrap().is_ok());
        assert!(service_cleanup.unwrap().is_ok());
        exercise.unwrap();
        assert_eq!(gate.active.load(Ordering::Acquire), 0);
        let closed = client.inspect().unwrap();
        assert!(closed.runtime.status.closed);
        let download = closed.download.unwrap();
        assert_eq!(download.status, DownloadStatus::Cancelled);
        assert!(download.cancel_requested);
        assert!(!fixture.endpoint.exists());
        assert_eq!(
            CacheStore::open_existing(cache)
                .unwrap()
                .list_snapshots()
                .unwrap()
                .len(),
            1
        );
    });
}
