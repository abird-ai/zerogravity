//! One attached PTY reads the original duplicate/wide cold records; no recovery.
use super::*;
#[path = "partial_fixture.rs"]
mod partial_fixture;
use partial_fixture::cold_records;
use zerogravity::client::adapter::ManagementContext;

#[test]
fn attached_partial_pages_preserve_original_duplicates_exact_bytes_and_read_only_authority() {
    let fixture = Arc::new(Fixture::new());
    fixture.poison_local_cache();
    let (store, memory) = cache_fixture::cache_store(&fixture.root);
    drop(store);
    drop(memory);
    let cache_root = fixture.root.join("cache/abird/zerogravity/models");
    let (duplicate, wide_key, _) = cold_records(&cache_root);
    let records = std::fs::read_dir(cache_root.join("staging"))
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path().join("partial-0.json");
            let bytes = std::fs::read(&path).unwrap();
            (path, bytes)
        })
        .collect::<Vec<_>>();
    assert_eq!(records.len(), 35);
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let original = client
            .runtime()
            .control()
            .cached_partials(&cache_root)
            .unwrap();
        assert_eq!(original.len(), 35);
        assert_eq!(
            original
                .iter()
                .filter(|row| row.key == duplicate && row.bytes == 4)
                .count(),
            33
        );
        let wide = original.iter().find(|row| row.key == wide_key).unwrap();
        assert_eq!((wide.bytes, wide.total), ((1_u64 << 53) + 1, u64::MAX));
        let rows = original
            .iter()
            .map(|row| {
                serde_json::json!({
                    "key": row.key, "bytes": row.bytes.to_string(), "total": row.total.to_string(),
                })
            })
            .collect::<Vec<_>>();
        let expected = fixture.root.join("partials-expected.json");
        std::fs::write(
            &expected,
            serde_json::to_vec(&serde_json::json!({
                "scenario": "partials", "rows": rows,
                "private": [fixture.client, cache_root, "PRIVATE_HOST_VALIDATOR"],
            }))
            .unwrap(),
        )
        .unwrap();
        let adapter = client
            .restricted(Grants {
                observe: true,
                maintain_cache: true,
                ..Default::default()
            })
            .with_management(ManagementContext {
                cache_root: Some(cache_root.clone()),
                configuration: None,
            });
        let QueryResult::PartialInventory(first) = adapter
            .query(Query::PartialInventory {
                offset: 0,
                limit: 32,
            })
            .unwrap()
        else {
            panic!("original partial page");
        };
        assert_eq!(first.entries.len(), 32);
        assert_eq!(first.next, Some(32));
        let service_id = adapter.service_id();
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();
        let host = Server::from_adapter(adapter)
            .serve(endpoint.clone())
            .await
            .unwrap();
        let test_fixture = Arc::clone(&fixture);
        let test_client = client.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let mut driver =
                test_fixture.transfer_driver_at(&test_fixture.endpoint, service_id, &expected);
            driver.step("partials_restored", Duration::from_secs(30));
            driver.finish();
            for (path, bytes) in records {
                assert_eq!(
                    std::fs::read(path).unwrap(),
                    bytes,
                    "cold observation changed a record"
                );
            }
            assert_eq!(
                std::fs::read_dir(cache_root.join("staging"))
                    .unwrap()
                    .count(),
                35
            );
            assert!(
                test_client
                    .operations()
                    .list(None, 64)
                    .unwrap()
                    .entries
                    .is_empty(),
                "partial selection admitted native work"
            );
            #[cfg(feature = "acquisition")]
            assert!(test_client.inspect().unwrap().download.is_none());
            assert_eq!(
                test_client.inspect().unwrap().runtime.status.loaded_models,
                0
            );
            assert!(!test_client.inspect().unwrap().runtime.status.closed);
            test_fixture.local_untouched();
        })
        .await;
        let original = original_snapshot(&endpoint).await;
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        drop(client);
        let service_cleanup = tokio::time::timeout(LIMIT, service.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok());
        assert!(service_cleanup.unwrap().is_ok());
        exercise.unwrap();
        assert_eq!(original.unwrap().0, service_id);
        assert!(!fixture.endpoint.exists());
        fixture.local_untouched();
    });
}
