//! One explicit attached acquisition: YAML intent, metadata, consent, original receipt.
use super::{controlled::*, *};
use std::io::Read;
use zerogravity::{
    cache::{CacheOptions, CacheStore},
    client::adapter::{AcquisitionContext, AcquisitionProvider, AcquisitionRequest},
    loading::pull::PullPreview,
    service::{OperationKind, OperationSnapshot, OperationState, RetainedValue},
};

#[path = "tui_quant.rs"]
mod quant;

const REPOSITORY: &str = "fixture/tui-acquisition";
const PREVIEW: &str = "fixture/preview-only";

fn selection(repository: &str, revision: &str) -> AcquisitionRequest {
    AcquisitionRequest::Files {
        provider: AcquisitionProvider::HuggingFace,
        repository: repository.into(),
        revision: revision.into(),
        paths: vec!["LICENSE".into()],
        subfolder: None,
    }
}
fn draft(request: &AcquisitionRequest) -> String {
    let yaml = format!(
        "# UTF-8 acquisition — café 雪\n{}",
        serde_yaml::to_string(request).unwrap()
    );
    assert_eq!(
        serde_yaml::from_str::<AcquisitionRequest>(&yaml).unwrap(),
        *request
    );
    yaml
}
fn history(client: &zerogravity::Client, kinds: &[OperationKind]) -> Vec<OperationSnapshot> {
    let page = client.operations().list(None, 64).unwrap();
    assert!(!page.more);
    let mut rows = page.entries;
    rows.sort_by_key(|row| row.id.sequence());
    assert_eq!(
        rows.iter().map(|row| row.kind).collect::<Vec<_>>(),
        kinds,
        "drafts, denied actions, navigation or attachment admitted/replayed work"
    );
    assert!(
        rows.iter().all(|row| !row.cancellation_requested),
        "observer detachment cancelled original work"
    );
    rows
}
fn metadata(repository: &str, revision: &str) -> Vec<String> {
    vec![
        format!("https://huggingface.co/api/models/{repository}/revision/{revision}"),
        format!(
            "https://huggingface.co/api/models/{repository}/tree/{PIN}?recursive=true&expand=false&limit=1000"
        ),
    ]
}

#[test]
fn attached_acquisition_yaml_previews_and_exact_consent_publish_without_inventory_or_replay() {
    let _staging = ACQUISITION_STAGING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = Arc::new(Fixture::new());
    fixture.poison_local_cache();
    let gate = Arc::new(Gate::default());
    let cache = CacheOptions::new(
        Some(fixture.root.join("PRIVATE_ACQUISITION_CACHE")),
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
        let original = client
            .restricted(Grants {
                observe: true,
                private_details: true,
                preview_acquisition: true,
                online_sources: true,
                acquire: true,
                // Even with these grants, acquiring LICENSE must not attempt a load/run.
                manage_models: true,
                run: true,
                // No source/cache inventory or host configuration context.
                ..Default::default()
            })
            .with_acquisition(acquisition.clone());
        let service_id = original.service_id();
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();
        let host = Server::from_adapter(original.clone())
            .serve(endpoint.clone())
            .await
            .unwrap();
        let offline_endpoint = fixture.root.join("offline-preview.sock");
        let pull_endpoint = fixture.root.join("pull-only.sock");
        let mut restricted_hosts = Vec::new();
        for (path, grants) in [
            (
                &offline_endpoint,
                Grants {
                    observe: true,
                    preview_acquisition: true,
                    ..Default::default()
                },
            ),
            (
                &pull_endpoint,
                Grants {
                    observe: true,
                    acquire: true,
                    online_sources: true,
                    ..Default::default()
                },
            ),
        ] {
            restricted_hosts.push(
                Server::from_adapter(
                    client
                        .restricted(grants)
                        .with_acquisition(acquisition.clone()),
                )
                .serve(Endpoint::new(path.clone()).unwrap())
                .await
                .unwrap(),
            );
        }
        let test_fixture = fixture.clone();
        let test_gate = gate.clone();
        let test_cache = cache.clone();
        let test_client = client.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let _stop = Stop(test_gate.clone());
            let pinned = selection(REPOSITORY, PIN);
            let state_file = test_fixture.root.join("acquisition-state.json");
            let expected = test_fixture.root.join("acquisition-expected.json");
            std::fs::write(
                &expected,
                serde_json::to_vec(&serde_json::json!({
                    "scenario": "acquisition", "service_id": service_id.to_string(), "pin": PIN,
                    "repository": REPOSITORY, "preview_repository": PREVIEW,
                    "pinned": draft(&pinned), "preview": draft(&selection(PREVIEW, "main")),
                    "offline_endpoint": offline_endpoint, "pull_endpoint": pull_endpoint,
                    "state_file": state_file,
                    "log_file": test_fixture.root.join("acquisition-tui.jsonl"),
                    "private": [test_fixture.client, test_cache.root, VALIDATOR],
                }))
                .unwrap(),
            )
            .unwrap();
            let local_untouched = || {
                test_fixture.local_untouched();
                assert!(!test_fixture.client.join("state").exists());
                assert_eq!(
                    std::fs::read_dir(&test_fixture.client).unwrap().count(),
                    2,
                    "attached acquisition wrote outside the poisoned config/cache roots"
                );
            };
            let no_pull = |kinds: &[OperationKind], requests: &[String]| {
                let rows = history(&test_client, kinds);
                assert!(rows.iter().all(|row| matches!(&row.state,
                    OperationState::Completed(value) if value.as_ref().is_ok())));
                assert_eq!(*test_gate.requests.lock().unwrap(), requests);
                assert!(test_gate.ranges.lock().unwrap().is_empty());
                assert_eq!(test_gate.active.load(Ordering::Acquire), 0);
                assert!(observed(&original).is_none());
                assert!(
                    !test_cache.root.as_ref().unwrap().exists(),
                    "preview created a cache"
                );
                local_untouched();
            };
            let mut driver =
                test_fixture.transfer_driver_at(&test_fixture.endpoint, service_id, &expected);
            driver.step("acquisition_denied", Duration::from_secs(30));
            no_pull(&[], &[]);
            driver.proceed();
            driver.step("acquisition_drafts", LIMIT);
            no_pull(&[], &[]);
            driver.proceed();
            driver.step("acquisition_offline", LIMIT);
            no_pull(&[OperationKind::PullPreview], &[]);
            let rows = history(&test_client, &[OperationKind::PullPreview]);
            let OperationState::Completed(value) = &rows[0].state else {
                panic!("offline terminal")
            };
            assert!(
                matches!(value.as_ref().as_ref().unwrap(), RetainedValue::PullPreview(value)
                if matches!(value.as_ref(), PullPreview::UnresolvedOffline))
            );
            driver.proceed();
            driver.step("acquisition_online", LIMIT);
            let previews = [OperationKind::PullPreview; 2];
            let preview_requests = metadata(PREVIEW, "main");
            no_pull(&previews, &preview_requests);
            let rows = history(&test_client, &previews);
            let OperationState::Completed(value) = &rows[1].state else {
                panic!("online terminal")
            };
            let RetainedValue::PullPreview(value) = value.as_ref().as_ref().unwrap() else {
                panic!("online preview")
            };
            let PullPreview::Resolved {
                revision,
                total_bytes,
                files,
                ..
            } = value.as_ref()
            else {
                panic!("resolved metadata")
            };
            assert_eq!(revision, PIN);
            assert_eq!(*total_bytes, Some(SIZE as u64));
            assert_eq!(files, &vec!["LICENSE".to_owned()]);
            driver.proceed();
            driver.step("acquisition_invalidated", LIMIT);
            // Even editing and undoing the same bytes must invalidate the online pin.
            no_pull(&previews, &preview_requests);
            driver.proceed();
            driver.step("acquisition_review", LIMIT);
            let previews = [OperationKind::PullPreview; 3];
            let preview_requests = [preview_requests.clone(), preview_requests].concat();
            no_pull(&previews, &preview_requests);
            let rows = history(&test_client, &previews);
            std::fs::write(
                &state_file,
                serde_json::to_vec(&serde_json::json!({
                    "preview_operation": rows[2].id.sequence().to_string(),
                }))
                .unwrap(),
            )
            .unwrap();
            driver.proceed();
            driver.step("acquisition_consent_ready", LIMIT);
            no_pull(&previews, &preview_requests);
            driver.proceed();
            driver.step("acquisition_admitted", LIMIT);
            let first = wait_view(&original, |row| row.total_bytes == 128);
            wait_blocked(&test_gate, 128);
            let kinds = [
                OperationKind::PullPreview,
                OperationKind::PullPreview,
                OperationKind::PullPreview,
                OperationKind::Pull,
            ];
            let rows = history(&test_client, &kinds);
            let id = rows[3].id;
            assert_eq!(id.service_id(), service_id);
            let requests = [
                preview_requests,
                metadata(PREVIEW, PIN),
                vec![format!(
                    "https://huggingface.co/{PREVIEW}/resolve/{PIN}/LICENSE"
                )],
            ]
            .concat();
            let held = || {
                let rows = history(&test_client, &kinds);
                assert_eq!(rows[3].id, id);
                assert!(matches!(
                    rows[3].state,
                    OperationState::Queued | OperationState::Running
                ));
                let row = observed(&original).unwrap();
                assert_eq!(row.reference, first.reference);
                assert_eq!(row.status, zerogravity::control::DownloadStatus::Running);
                assert_eq!(row.total_bytes, 128);
                assert!(!row.cancel_requested);
                assert_eq!(*test_gate.requests.lock().unwrap(), requests);
                assert_eq!(*test_gate.ranges.lock().unwrap(), vec![0]);
                assert_eq!(test_gate.active.load(Ordering::Acquire), 1);
                local_untouched();
            };
            held();
            test_gate.allowed.store(SIZE, Ordering::Release);
            let published = wait_view(&original, |row| row.status.terminal());
            assert_eq!(published.reference, first.reference);
            assert_eq!(
                published.status,
                zerogravity::control::DownloadStatus::Durable
            );
            let deadline = Instant::now() + LIMIT;
            let result = loop {
                if let OperationState::Completed(value) =
                    test_client.operations().get(id).unwrap().state
                {
                    break value;
                }
                assert!(
                    Instant::now() < deadline,
                    "original acquisition did not retire"
                );
                thread::sleep(Duration::from_millis(2));
            };
            let RetainedValue::Pulled(source) = result.as_ref().as_ref().unwrap() else {
                panic!("original receipt")
            };
            assert_eq!(source.cache_options().root, test_cache.root);
            let receipt = source.shared_receipt();
            assert!(Arc::ptr_eq(&receipt, &source.shared_receipt()));
            assert_eq!(receipt.manifest().source().provider(), "huggingface");
            assert_eq!(receipt.manifest().source().repository(), PREVIEW);
            assert_eq!(receipt.manifest().source().revision(), PIN);
            assert_eq!(receipt.manifest().total_bytes(), SIZE as u64);
            assert_eq!(receipt.manifest().entries().len(), 1);
            assert_eq!(published.snapshot.as_deref(), Some(source.snapshot()));
            let store = CacheStore::open_existing(test_cache.clone()).unwrap();
            assert_eq!(store.list_snapshots().unwrap().len(), 1);
            let snapshot = store.verify_snapshot(source.snapshot()).unwrap();
            let mut bytes = Vec::new();
            snapshot
                .file("LICENSE")
                .unwrap()
                .read_to_end(&mut bytes)
                .unwrap();
            assert_eq!(bytes, vec![b'x'; SIZE]);
            std::fs::write(
                &state_file,
                serde_json::to_vec(&serde_json::json!({
                    "snapshot": source.snapshot(), "operation": id.sequence().to_string(),
                    "preview_operation": rows[2].id.sequence().to_string(),
                    "download_id": first.reference.id.to_string(),
                }))
                .unwrap(),
            )
            .unwrap();
            driver.proceed();
            driver.step("acquisition_published", LIMIT);
            history(&test_client, &kinds);
            assert_eq!(*test_gate.requests.lock().unwrap(), requests);
            assert_eq!(*test_gate.ranges.lock().unwrap(), vec![0]);
            assert_eq!(test_gate.active.load(Ordering::Acquire), 0);
            let OperationState::Completed(again) = test_client.operations().get(id).unwrap().state
            else {
                panic!("original receipt lost")
            };
            assert!(Arc::ptr_eq(&result, &again));
            driver.proceed();
            driver.step("acquisition_detached", LIMIT);
            history(&test_client, &kinds);
            driver.proceed();
            driver.step("acquisition_restored", LIMIT);
            driver.finish();
            history(&test_client, &kinds);
            assert_eq!(*test_gate.requests.lock().unwrap(), requests);
            let state = test_client.inspect().unwrap();
            assert!(!state.runtime.status.closed);
            assert_eq!(state.runtime.status.loaded_models, 0);
            local_untouched();
        })
        .await;
        let original = original_snapshot(&endpoint).await;
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        for host in restricted_hosts {
            assert!(
                tokio::time::timeout(LIMIT, host.shutdown())
                    .await
                    .unwrap()
                    .is_ok()
            );
        }
        let service_cleanup = tokio::time::timeout(LIMIT, service.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok());
        assert!(service_cleanup.unwrap().is_ok());
        exercise.unwrap();
        assert_eq!(original.unwrap().0, service_id);
        assert_eq!(gate.active.load(Ordering::Acquire), 0);
        assert!(!fixture.endpoint.exists());
        fixture.local_untouched();
    });
}
