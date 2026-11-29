//! Cold checkpoint observations through actual attached Web/native IO.
use super::*;
use std::{collections::BTreeMap, sync::Arc};
use zerogravity::{
    Service,
    cache::{DiscoveredEntry, FileRole, ManifestSource},
    client::adapter::{Grants, ManagementContext},
    native::{Endpoint, Server},
};

/// Controlled metadata fixtures intentionally have no payload backing. They
/// exercise cold observations, not recovery or verified byte availability.
fn checkpoint(root: &Path, index: usize, key: &str, bytes: u64, total: u64) -> PathBuf {
    let directory = root.join("staging").join(format!("observation-{index:03}"));
    std::fs::create_dir(&directory).unwrap();
    std::fs::set_permissions(&directory, Permissions::from_mode(0o700)).unwrap();
    let path = directory.join("partial-0.json");
    std::fs::write(
        &path,
        serde_json::to_vec(&json!({
            "schema": "zerogravity.cache.partial.v1",
            "key": key,
            "ordinal": 0,
            "bytes": bytes,
            "total": total,
            "sha256": "b".repeat(64),
            "validator": "\"PRIVATE_HOST_VALIDATOR\"",
            "device": 0,
            "inode": 0
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::set_permissions(&path, Permissions::from_mode(0o600)).unwrap();
    path
}

/// Compare content, inode bindings, permissions and write timestamps. Reads
/// may update atime, which does not imply a cache mutation.
fn cache_tree(root: &Path) -> BTreeMap<PathBuf, Value> {
    fn walk(root: &Path, path: &Path, result: &mut BTreeMap<PathBuf, Value>) {
        let metadata = std::fs::symlink_metadata(path).unwrap();
        assert!(
            metadata.is_dir() || metadata.is_file() || metadata.is_symlink(),
            "unexpected cache node: {}",
            path.display()
        );
        let bytes = metadata.is_file().then(|| std::fs::read(path).unwrap());
        // Original by-name links are disposable projections. Observe their
        // targets without following them or changing canonical-reader policy.
        let link = metadata
            .is_symlink()
            .then(|| std::fs::read_link(path).unwrap());
        result.insert(
            path.strip_prefix(root).unwrap().to_owned(),
            json!({
                "mode": metadata.mode(),
                "device": metadata.dev(),
                "inode": metadata.ino(),
                "mtime": metadata.mtime(),
                "mtime_ns": metadata.mtime_nsec(),
                "ctime": metadata.ctime(),
                "ctime_ns": metadata.ctime_nsec(),
                "bytes": bytes,
                "link": link
            }),
        );
        if metadata.is_dir() {
            for entry in std::fs::read_dir(path).unwrap() {
                walk(root, &entry.unwrap().path(), result);
            }
        }
    }
    let mut result = BTreeMap::new();
    walk(root, root, &mut result);
    result
}

#[test]
fn attached_partial_inventory_preserves_duplicates_precision_owners_and_failure_isolation() {
    let fixture = Arc::new(Fixture::new());
    let input = fixture.root.join("controlled-input");
    std::fs::create_dir(&input).unwrap();
    std::fs::write(input.join("payload.bin"), b"completed metadata fixture").unwrap();
    let (store, memory) = cache_fixture::cache_store(&fixture.root);
    let digest = cache_fixture::commit_components(
        &input,
        &store,
        &memory,
        ManifestSource::new("local", "controlled-fixture", "complete").unwrap(),
        &[("payload.bin", FileRole::Auxiliary)],
        None,
    );
    let cache_root = fixture.root.join("cache/abird/zerogravity/models");
    let mut transaction = store
        .begin_discovered(
            ManifestSource::new("local", "controlled-fixture", "active").unwrap(),
            vec![DiscoveredEntry::new("active.bin", 64, FileRole::Auxiliary, None).unwrap()],
            &memory,
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
        )
        .unwrap();
    let mut active = transaction
        .partial_object("active.bin", "controlled:immutable:active")
        .unwrap();
    active.set_validator("\"strong-active\"").unwrap();
    active.write_chunk(b"active").unwrap();
    active.checkpoint().unwrap();
    let duplicate = "0".repeat(64);
    for index in 0..33 {
        checkpoint(&cache_root, index, &duplicate, 4, 20);
    }
    checkpoint(&cache_root, 33, &duplicate, 5, 20);
    let wide_key = "f".repeat(64);
    let wide = checkpoint(&cache_root, 34, &wide_key, (1_u64 << 53) + 1, u64::MAX);
    let owner_before = memory.arbiter.snapshot(&memory.resource).unwrap();
    assert!(owner_before.reservations > 0);
    let tree_before = cache_tree(&cache_root);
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
        assert_eq!(original.len(), 36);
        let expected: Vec<_> = original
            .iter()
            .map(|row| {
                json!({
                    "key": row.key,
                    "bytes": row.bytes.to_string(),
                    "total": row.total.to_string()
                })
            })
            .collect();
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
        let host = Server::from_adapter(adapter)
            .serve(Endpoint::new(fixture.endpoint.clone()).unwrap())
            .await
            .unwrap();
        let test_fixture = Arc::clone(&fixture);
        let test_client = client.clone();
        let test_cache = cache_root.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let mut web = test_fixture.web();
            let browser = web.browser();
            let snapshot = browser.snapshot();
            let service_id = snapshot["service_id"].clone();
            assert_eq!(snapshot["capabilities"]["partial_inventory"], true);
            assert_eq!(snapshot["capabilities"]["model_inventory"], true);
            assert_eq!(snapshot["capabilities"]["acquisition"], false);
            assert_eq!(snapshot["capabilities"]["load"], false);
            let first = browser.get("/zg/control/inventory/models").json();
            assert_eq!(first["partial_available"], true);
            assert_eq!(first["partial_offset"], "0");
            assert_eq!(first["partial_next"], "32");
            assert!(first["partial_warning"].is_null());
            assert_eq!(first["partial"], json!(expected[..32]));
            assert_eq!(first["cached"][0]["digest"], digest);
            let second = browser
                .get(&format!(
                    "/zg/control/inventory/models?after={digest}&partial_offset=32"
                ))
                .json();
            assert_eq!(second["cached"], json!([]));
            assert_eq!(second["partial_offset"], "32");
            assert!(second["partial_next"].is_null());
            assert_eq!(second["partial"], json!(expected[32..]));
            let rows: Vec<_> = first["partial"]
                .as_array()
                .unwrap()
                .iter()
                .chain(second["partial"].as_array().unwrap())
                .collect();
            assert_eq!(rows.len(), 36);
            assert_eq!(
                rows.iter()
                    .filter(|row| row["key"] == duplicate && row["bytes"] == "4")
                    .count(),
                33
            );
            let wide_row = rows.iter().find(|row| row["key"] == wide_key).unwrap();
            assert_eq!(wide_row["bytes"], "9007199254740993");
            assert_eq!(wide_row["total"], "18446744073709551615");
            for row in rows {
                assert_eq!(row.as_object().unwrap().len(), 3);
            }
            for page in [&first, &second] {
                let rendered = page.to_string();
                assert!(!rendered.contains("PRIVATE_HOST_VALIDATOR"));
                assert!(!rendered.contains("strong-active"));
                assert!(!rendered.contains(test_cache.to_str().unwrap()));
                assert!(!rendered.contains("active.bin"));
            }
            for suffix in [
                "?partial_offset=",
                "?partial_offset=-1",
                "?partial_offset=01",
                "?partial_offset=+1",
                "?partial_offset=4097",
                "?partial_offset=18446744073709551616",
                "?partial_offset=0&partial_offset=0",
                "?partial_offset=0&unknown=1",
                "?after=../private&partial_offset=0",
            ] {
                assert_eq!(
                    browser
                        .get(&format!("/zg/control/inventory/models{suffix}"))
                        .status,
                    400,
                    "{suffix}"
                );
            }
            let exhausted = browser
                .get("/zg/control/inventory/models?partial_offset=4096")
                .json();
            assert_eq!(exhausted["partial"], json!([]));
            assert!(exhausted["partial_next"].is_null());
            let route = "/zg/control/inventory/models?partial_offset=32";
            assert_eq!(browser.request(route, None, false, "").status, 401);
            assert_eq!(
                browser
                    .request(route, None, true, "http://127.0.0.1:1")
                    .status,
                403
            );
            assert_eq!(cache_tree(&test_cache), tree_before);

            // Failure outside page zero must not silently truncate the full
            // original observation or poison an independent completed snapshot.
            let original_record = std::fs::read(&wide).unwrap();
            std::fs::write(&wide, b"PRIVATE_MALFORMED_PARTIAL_RECORD").unwrap();
            let refused_tree = cache_tree(&test_cache);
            let refused = browser.get("/zg/control/inventory/models");
            assert_eq!(refused.status, 200);
            let refused = refused.json();
            assert_eq!(refused["partial"], json!([]));
            assert!(refused["partial_next"].is_null());
            assert_eq!(refused["partial_available"], true);
            assert!(refused["partial_warning"].is_string());
            assert_eq!(refused["cached"][0]["digest"], digest);
            assert!(!refused.to_string().contains("PRIVATE_MALFORMED"));
            assert!(!refused.to_string().contains(test_cache.to_str().unwrap()));
            assert_eq!(cache_tree(&test_cache), refused_tree);
            std::fs::write(&wide, original_record).unwrap();
            let restored_tree = cache_tree(&test_cache);
            assert_eq!(
                browser.get("/zg/control/inventory/models").json()["partial"],
                first["partial"]
            );

            // A cold key grants no live transfer or acquisition authority.
            for request in [
                json!({"kind":"download","operation_id":duplicate,"command":"resume"}),
                json!({"kind":"download","operation_id":duplicate,"command":"cancel"}),
            ] {
                assert_eq!(browser.post(&request).status, 400);
            }
            web.signal();
            assert_eq!(
                native(&test_fixture.endpoint).unwrap().json()["service_id"],
                service_id
            );
            let mut reconnected = test_fixture.web();
            let reconnect = reconnected.browser();
            assert_eq!(reconnect.snapshot()["service_id"], service_id);
            assert_eq!(
                reconnect
                    .get("/zg/control/inventory/models?partial_offset=32")
                    .json()["partial"],
                second["partial"]
            );
            assert!(
                test_client
                    .operations()
                    .list(None, 64)
                    .unwrap()
                    .entries
                    .is_empty()
            );
            assert_eq!(
                test_client.inspect().unwrap().runtime.status.loaded_models,
                0
            );
            assert_eq!(cache_tree(&test_cache), restored_tree);
            test_fixture.local_untouched();
            reconnected.signal();
            assert_eq!(native(&test_fixture.endpoint).unwrap().status, 200);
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
    });
    let owner_after = memory.arbiter.snapshot(&memory.resource).unwrap();
    assert_eq!(owner_after.reservations, owner_before.reservations);
    assert_eq!(owner_after.reserved, owner_before.reserved);
    assert!(!owner_after.fenced);
    // The original live writer still owns its checkpoint and can continue.
    active.write_chunk(b"-continued").unwrap();
    active.checkpoint().unwrap();
}
