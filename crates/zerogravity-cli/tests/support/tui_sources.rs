//! One attached Discover journey through the original fixed-host source owners.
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
    let unused_cache = fixture.root.join("PRIVATE_UNUSED_CACHE");
    let expected = fixture.root.join("sources-expected.json");
    std::fs::write(
        &expected,
        serde_json::to_vec(&serde_json::json!({
            "scenario": "sources", "metadata": cfg!(feature = "acquisition"),
            "private": [fixture.client, input, configuration, unused_cache],
        }))
        .unwrap(),
    )
    .unwrap();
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
            driver.step("sources_local_blocked", LIMIT);
            #[cfg(feature = "acquisition")]
            {
                assert_eq!(
                    metadata.count(),
                    2,
                    "explicit repository inspection needs pin/tree only"
                );
                metadata.released.store(false, Ordering::Release);
            }
            driver.proceed();
            #[cfg(feature = "acquisition")]
            {
                driver.step("sources_late_submitted", LIMIT);
                metadata.wait_entered(2);
                driver.proceed();
                driver.step("sources_late_refreshed", LIMIT);
                metadata.released.store(true, Ordering::Release);
                driver.proceed();
            }
            driver.step("sources_restored", LIMIT);
            driver.finish();
            let mut operations = test_client.operations().list(None, 64).unwrap().entries;
            operations.sort_by_key(|entry| entry.id.sequence());
            let expected = if cfg!(feature = "acquisition") {
                vec![
                    OperationKind::Browse,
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
                    .map(|entry| (
                        entry.kind,
                        matches!(&entry.state, OperationState::Completed(value) if value.is_ok())
                    ))
                    .collect::<Vec<_>>(),
                expected
                    .into_iter()
                    .map(|kind| (kind, true))
                    .collect::<Vec<_>>(),
                "navigation, refresh or blocked local actions created/replayed native work"
            );
            #[cfg(feature = "acquisition")]
            {
                assert_eq!(metadata.count(), 4);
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
            assert_eq!(std::fs::read_to_string(configuration).unwrap(), configured);
            assert_eq!(
                test_client.inspect().unwrap().runtime.status.loaded_models,
                0
            );
            assert!(!test_client.inspect().unwrap().runtime.status.closed);
            test_fixture.local_untouched();
        })
        .await;
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        drop(client);
        let service_cleanup = tokio::time::timeout(LIMIT, service.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok(), "native host cleanup failed");
        assert!(
            service_cleanup.unwrap().is_ok(),
            "original Service cleanup failed"
        );
        exercise.unwrap();
        fixture.local_untouched();
    });
}
