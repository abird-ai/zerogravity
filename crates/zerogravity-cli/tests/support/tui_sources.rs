//! One attached Discover/edit journey through the original fixed-host source owners.
#[cfg(feature = "acquisition")]
use super::repository_metadata::Metadata;
use super::*;
use zerogravity::{
    client::{ConfigurationTarget, adapter::ManagementContext},
    discovery::{Kind, Source},
    service::{OperationKind, OperationState},
};

#[test]
fn attached_discover_preserves_fixed_host_observations_without_automatic_or_payload_work() {
    #[cfg(feature = "acquisition")]
    let _staging = ACQUISITION_STAGING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = Arc::new(Fixture::new());
    #[cfg(feature = "cache")]
    fixture.poison_local_cache();
    let input = fixture.root.join("PRIVATE_DISCOVERY_ROOT");
    std::fs::create_dir(&input).unwrap();
    for index in 0..31 {
        let directory = input.join(format!("model-{index:02}"));
        std::fs::create_dir(&directory).unwrap();
        std::fs::write(directory.join("config.json"), b"{}\n").unwrap();
    }
    let configuration = fixture.root.join("PRIVATE_HOST_POLICY.yaml");
    let mut document: serde_yaml::Value =
        serde_yaml::from_str(zerogravity::configuration::INITIAL).unwrap();
    document["sources"] = serde_yaml::to_value([
        Source {
            name: "host-hf".into(),
            kind: Kind::HuggingFace,
            scope: Some("fixture/blocked".into()),
            enabled: true,
        },
        Source {
            name: "host-local".into(),
            kind: Kind::Local,
            scope: Some(input.to_str().unwrap().into()),
            enabled: true,
        },
    ])
    .unwrap();
    let configured = serde_yaml::to_string(&document).unwrap();
    std::fs::write(&configuration, &configured).unwrap();
    let mut updated = document.clone();
    updated["sources"][0]["scope"] = "fixture/updated".into();
    let mut draft = updated["sources"].clone();
    draft[1].as_mapping_mut().unwrap().remove("scope");
    let draft = serde_yaml::to_string(&draft).unwrap().trim_end().to_owned();
    let unused_cache = fixture.root.join("PRIVATE_UNUSED_CACHE");
    let expected = fixture.root.join("sources-expected.json");
    let denied_expected = fixture.root.join("sources-denied.json");
    let mut expectation = serde_json::json!({
        "scenario": "sources", "metadata": cfg!(feature = "acquisition"),
        "editable": true, "draft": draft,
        "root_rows": 2 + zerogravity::targets::MODEL_TARGETS.len(),
        "private": [fixture.client, input, configuration, unused_cache],
    });
    std::fs::write(&expected, serde_json::to_vec(&expectation).unwrap()).unwrap();
    expectation["editable"] = false.into();
    std::fs::write(&denied_expected, serde_json::to_vec(&expectation).unwrap()).unwrap();
    #[cfg(feature = "acquisition")]
    let metadata = Arc::new(Metadata::default());
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let adapter = client
            .restricted(Grants {
                observe: true,
                manage_sources: true,
                private_details: true,
                online_sources: cfg!(feature = "acquisition"),
                preview_acquisition: cfg!(feature = "acquisition"), // no acquire grant
                // Private local observations are not selectors, even with execution grants.
                run: true,
                manage_models: true,
                ..Default::default()
            })
            .with_management(ManagementContext {
                configuration: Some(
                    ConfigurationTarget::new(configuration.clone(), false).unwrap(),
                ),
                cache_root: None,
            });
        #[cfg(feature = "acquisition")]
        let adapter = {
            metadata.released.store(true, Ordering::Release);
            let mut acquisition = zerogravity::client::adapter::AcquisitionContext::new(
                zerogravity::cache::CacheOptions::new(Some(unused_cache.clone()), 64 * 1024 * 1024),
            );
            acquisition.transport = Some(metadata.clone());
            adapter.with_acquisition(acquisition)
        };
        let service_id = adapter.service_id();
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();
        let host = Server::from_adapter(adapter).serve(endpoint).await.unwrap();
        // Same source-management target and grant, but no private_details.
        let denied_endpoint = fixture.root.join("sources-denied.sock");
        let denied_host = Server::from_adapter(
            client
                .restricted(Grants {
                    observe: true,
                    manage_sources: true,
                    ..Default::default()
                })
                .with_management(ManagementContext {
                    configuration: Some(
                        ConfigurationTarget::new(configuration.clone(), false).unwrap(),
                    ),
                    cache_root: None,
                }),
        )
        .serve(Endpoint::new(denied_endpoint.clone()).unwrap())
        .await
        .unwrap();
        let test_fixture = fixture.clone();
        let test_client = client.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let mut driver = test_fixture.driver(service_id, Some(&expected));
            driver.step("sources_curated", Duration::from_secs(30));
            #[cfg(feature = "acquisition")]
            assert_eq!(
                metadata.count(),
                0,
                "inventory/curated browse contacted a provider"
            );
            driver.proceed();
            driver.step("sources_local_draft", LIMIT);
            // The filtered history was restored and the local query is visible,
            // but Enter has not been pressed. Only the curated Browse and
            // explicit inspect/original/GGUF metadata actions may have reached the owner.
            let operations = || test_client.operations().list(None, 64).unwrap().entries;
            let admitted = operations();
            assert_eq!(
                admitted.len(),
                1 + 3 * usize::from(cfg!(feature = "acquisition"))
            );
            assert_eq!(
                admitted
                    .iter()
                    .filter(|e| e.kind == OperationKind::Browse)
                    .count(),
                1
            );
            #[cfg(feature = "acquisition")]
            assert_eq!(metadata.count(), 6);
            driver.proceed();
            driver.step("sources_local_blocked", LIMIT);
            #[cfg(feature = "acquisition")]
            {
                assert_eq!(
                    metadata.count(),
                    6,
                    "inspect and the two explicit download choices need pin/tree only"
                );
                metadata.released.store(false, Ordering::Release);
            }
            #[cfg(feature = "acquisition")]
            let before_draft: Vec<_> = operations().into_iter().map(|e| e.id).collect();
            driver.proceed();
            #[cfg(feature = "acquisition")]
            {
                driver.step("sources_online_draft", LIMIT);
                assert_eq!(
                    operations().into_iter().map(|e| e.id).collect::<Vec<_>>(),
                    before_draft,
                    "Back, typing or discarding a provider query admitted host work"
                );
                assert_eq!(
                    metadata.count(),
                    6,
                    "draft contacted the repository transport"
                );
                assert_eq!(metadata.unexpected.load(Ordering::Acquire), 0);
                driver.proceed();
                driver.step("sources_late_submitted", LIMIT);
                metadata.wait_entered(4);
                driver.proceed();
                driver.step("sources_late_refreshed", LIMIT);
                metadata.released.store(true, Ordering::Release);
                driver.proceed();
            }
            driver.step("sources_discarded", LIMIT);
            assert_eq!(std::fs::read_to_string(&configuration).unwrap(), configured);
            test_fixture.local_untouched();
            driver.proceed();
            driver.step("sources_saved", LIMIT);
            let saved = std::fs::read(&configuration).unwrap();
            assert_eq!(
                serde_yaml::from_slice::<serde_yaml::Value>(&saved).unwrap(),
                updated,
                "remote edit changed the original local root or other host settings"
            );
            driver.proceed();
            driver.step("sources_conflict_ready", LIMIT);
            // Even an unrelated exact-byte edit invalidates the editor's observation.
            let external = [
                saved,
                b"\n# concurrent host edit; preserve these exact bytes\n".to_vec(),
            ]
            .concat();
            std::fs::write(&configuration, &external).unwrap();
            driver.proceed();
            driver.step("sources_restored", LIMIT);
            driver.finish();
            let mut denied =
                test_fixture.driver_at(&denied_endpoint, service_id, Some(&denied_expected));
            denied.step("sources_denied_restored", Duration::from_secs(30));
            denied.finish();
            let mut operations = test_client.operations().list(None, 64).unwrap().entries;
            operations.sort_by_key(|entry| entry.id.sequence());
            let expected = if cfg!(feature = "acquisition") {
                vec![
                    OperationKind::Browse,
                    OperationKind::Repository,
                    OperationKind::Repository,
                    OperationKind::Repository,
                    OperationKind::Browse,
                    OperationKind::Browse,
                    OperationKind::Browse,
                    OperationKind::Repository,
                ]
            } else {
                vec![OperationKind::Browse; 3]
            };
            assert_eq!(
                operations
                    .iter()
                    .map(|entry| match &entry.state {
                        OperationState::Completed(value) => (entry.kind, value.is_ok()),
                        state => panic!("unexpected original operation state: {state:?}"),
                    })
                    .collect::<Vec<_>>(),
                expected
                    .into_iter()
                    .map(|kind| (kind, true))
                    .chain(
                        [true, true, true, true, false]
                            .into_iter()
                            .map(|ok| (OperationKind::Sources, ok)),
                    )
                    .collect::<Vec<_>>(),
                "navigation, drafts or blocked actions created/replayed native work"
            );
            #[cfg(feature = "acquisition")]
            {
                assert_eq!(metadata.count(), 8);
                assert_eq!(
                    metadata.unexpected.load(Ordering::Acquire),
                    0,
                    "payload or undeclared HTTP request"
                );
            }
            assert!(
                !unused_cache.exists(),
                "metadata browsing published a cache"
            );
            assert_eq!(std::fs::read(configuration).unwrap(), external);
            assert_eq!(
                test_client.inspect().unwrap().runtime.status.loaded_models,
                0
            );
            assert!(!test_client.inspect().unwrap().runtime.status.closed);
            test_fixture.local_untouched();
        })
        .await;
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        let denied_cleanup = tokio::time::timeout(LIMIT, denied_host.shutdown()).await;
        drop(client);
        let service_cleanup = tokio::time::timeout(LIMIT, service.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok(), "native host cleanup failed");
        assert!(
            denied_cleanup.unwrap().is_ok(),
            "restricted host cleanup failed"
        );
        assert!(
            service_cleanup.unwrap().is_ok(),
            "original Service cleanup failed"
        );
        exercise.unwrap();
        fixture.local_untouched();
    });
}
