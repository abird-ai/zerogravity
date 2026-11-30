//! One original 1 KiB LICENSE operation, two attached grant contexts, no replay.
use super::*;
#[path = "controlled_transfer.rs"]
mod controlled;
use controlled::*;
use zerogravity::{
    cache::{CacheOptions, CacheStore},
    client::adapter::{
        AcquisitionContext, AcquisitionProvider, AcquisitionRequest, Command as NativeCommand,
        CommandResult, ManagementCommand,
    },
    control::DownloadStatus,
    service::OperationState,
};

#[test]
fn attached_downloads_preserve_exact_original_pause_denied_resume_cancel_and_detach() {
    let _staging = ACQUISITION_STAGING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = Arc::new(Fixture::new());
    fixture.poison_local_cache();
    let gate = Arc::new(Gate::default());
    let cache = CacheOptions::new(
        Some(fixture.root.join("PRIVATE_TRANSFER_CACHE")),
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
        // Only the original host acquires; neither attached endpoint has that authority.
        let original = client.restricted(Grants {
            observe: true, acquire: true, ..Default::default()
        }).with_acquisition(acquisition);
        let allowed = client.restricted(Grants {
            observe: true, control_download: true, ..Default::default()
        });
        let denied = client.restricted(Grants { observe: true, ..Default::default() });
        let service_id = allowed.service_id();
        assert_eq!(denied.service_id(), service_id);
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();
        let denied_endpoint = fixture.root.join("denied.sock");
        let host = Server::from_adapter(allowed).serve(endpoint.clone()).await.unwrap();
        let denied_host = Server::from_adapter(denied)
            .serve(Endpoint::new(denied_endpoint.clone()).unwrap()).await.unwrap();
        let test_fixture = fixture.clone();
        let test_gate = gate.clone();
        let test_cache = cache.clone();
        let test_client = client.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let _stop = Stop(test_gate.clone());
            let CommandResult::Accepted(id) = original.command(NativeCommand::Management {
                command: ManagementCommand::Pull {
                    request: AcquisitionRequest::Files {
                        provider: AcquisitionProvider::HuggingFace,
                        repository: "fixture/tui-live".into(), revision: PIN.into(),
                        paths: vec!["LICENSE".into()], subfolder: None,
                    }, consent: true,
                },
            }).unwrap() else { panic!("original pull acceptance") };
            let first = wait_view(&original, |row| row.total_bytes == 128);
            wait_blocked(&test_gate, 128);
            assert!(first.source.is_none() && first.path.is_none());
            let unchanged = || {
                let operations = test_client.operations().list(None, 64).unwrap().entries;
                assert_eq!(operations.len(), 1, "PTY acquired or replayed native work");
                assert_eq!(operations[0].id, id);
                assert!(!operations[0].cancellation_requested, "detach or denied shortcut cancelled generic work");
                let row = observed(&original).unwrap();
                assert_eq!(row.reference, first.reference);
                assert_eq!(row.status, DownloadStatus::Paused);
                assert_eq!((row.total_bytes, row.checkpoint_bytes), (256, 256));
                assert!(!row.cancel_requested);
                assert_eq!(test_gate.active.load(Ordering::Acquire), 0);
                assert_eq!(*test_gate.ranges.lock().unwrap(), vec![0]);
            };
            let expected = test_fixture.root.join("transfer-expected.json");
            std::fs::write(&expected, serde_json::to_vec(&serde_json::json!({
                "scenario": "transfers", "id": first.reference.id.to_string(),
                "service_id": first.reference.service_id.to_string(),
                "denied_endpoint": denied_endpoint,
                "private": [test_fixture.client, test_cache.root, "fixture/tui-live", "LICENSE", VALIDATOR],
            })).unwrap()).unwrap();
            let mut driver = test_fixture.transfer_driver_at(&test_fixture.endpoint, service_id, &expected);
            driver.step("transfer_running", Duration::from_secs(30));
            assert_eq!(observed(&original).unwrap().reference, first.reference);
            assert_eq!(observed(&original).unwrap().status, DownloadStatus::Running);
            driver.proceed();
            driver.step("transfer_pause_requested", LIMIT);
            assert_eq!(wait_view(&original, |row| row.status == DownloadStatus::PauseRequested).reference, first.reference);
            test_gate.allowed.store(256, Ordering::Release);
            wait_view(&original, |row| row.status == DownloadStatus::Paused);
            unchanged();
            driver.proceed();
            driver.step("transfer_detached", LIMIT);
            unchanged();
            driver.proceed();
            driver.step("transfer_denied", LIMIT);
            unchanged();
            driver.proceed();
            driver.step("transfer_reconnected", LIMIT);
            unchanged();
            driver.proceed();
            driver.step("transfer_resumed", LIMIT);
            assert_eq!(wait_view(&original, |row| row.status == DownloadStatus::Running).reference, first.reference);
            wait_blocked(&test_gate, 256);
            assert_eq!(*test_gate.ranges.lock().unwrap(), vec![0, 256]);
            driver.proceed();
            driver.step("transfer_cancel_requested", LIMIT);
            assert_eq!(wait_view(&original, |row| row.cancel_requested).reference, first.reference);
            test_gate.allowed.store(384, Ordering::Release);
            let cancelled = wait_view(&original, |row| row.status.terminal());
            assert_eq!(cancelled.reference, first.reference);
            assert_eq!(cancelled.status, DownloadStatus::Cancelled);
            let deadline = Instant::now() + LIMIT;
            loop {
                if let OperationState::Completed(outcome) = test_client.operations().get(id).unwrap().state {
                    let Err(error) = outcome.as_ref() else { panic!("original cancellation became success") };
                    assert!(error.to_string().to_ascii_lowercase().contains("cancel"), "original retained outcome was not cancellation: {error}");
                    break;
                }
                assert!(Instant::now() < deadline, "original cancellation did not retire");
                thread::sleep(Duration::from_millis(2));
            }
            driver.proceed();
            driver.step("transfers_restored", LIMIT);
            driver.finish();
            assert_eq!(test_client.operations().list(None, 64).unwrap().entries.len(), 1);
            assert_eq!(*test_gate.ranges.lock().unwrap(), vec![0, 256]);
            assert_eq!(test_gate.active.load(Ordering::Acquire), 0);
            assert!(CacheStore::open_existing(test_cache).unwrap().list_snapshots().unwrap().is_empty(), "cancelled transfer published payload");
            assert!(!test_client.inspect().unwrap().runtime.status.closed);
            assert_eq!(test_client.inspect().unwrap().runtime.status.loaded_models, 0);
            test_fixture.local_untouched();
        }).await;
        let original = original_snapshot(&endpoint).await;
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        let denied_cleanup = tokio::time::timeout(LIMIT, denied_host.shutdown()).await;
        let service_cleanup = tokio::time::timeout(LIMIT, service.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok());
        assert!(denied_cleanup.unwrap().is_ok());
        assert!(service_cleanup.unwrap().is_ok());
        exercise.unwrap();
        assert_eq!(original.unwrap().0, service_id);
        assert_eq!(gate.active.load(Ordering::Acquire), 0);
        assert!(!fixture.endpoint.exists());
        assert!(!fixture.root.join("denied.sock").exists());
        fixture.local_untouched();
    });
}
