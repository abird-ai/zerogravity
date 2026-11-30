//! One attached Profiles → Config PTY; original Settings owns every file effect.
use super::*;
use zerogravity::{
    client::{ConfigurationTarget, adapter::ManagementContext},
    discovery::{Kind, Source},
    service::{OperationKind, OperationSnapshot, OperationState, RetainedValue},
};

const PRIVATE: &str = "PRIVATE_PROFILE_PROMPT_DO_NOT_DISPLAY";

fn document(path: &Path) -> serde_yaml::Value {
    serde_yaml::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn operations(client: &zerogravity::Client) -> Vec<OperationSnapshot> {
    let page = client.operations().list(None, 64).unwrap();
    assert!(
        !page.more,
        "bounded PTY exceeded retained operation assertions"
    );
    let mut entries = page.entries;
    entries.sort_by_key(|entry| entry.id.sequence());
    for entry in &entries {
        assert_eq!(entry.kind, OperationKind::Settings, "unrelated native work");
        assert!(matches!(entry.state, OperationState::Completed(_)));
        assert!(!entry.cancellation_requested);
    }
    entries
}

fn since(client: &zerogravity::Client, seen: &mut usize) -> Vec<OperationSnapshot> {
    let entries = operations(client);
    let new = entries[*seen..].to_vec();
    *seen = entries.len();
    new
}

pub(super) fn snapshot(entry: &OperationSnapshot, target: &ConfigurationTarget, bytes: &[u8]) {
    let OperationState::Completed(result) = &entry.state else {
        panic!("original Settings operation is not terminal");
    };
    let Ok(RetainedValue::Settings(file)) = result.as_ref() else {
        panic!("expected original Settings snapshot: {entry:?}");
    };
    assert_eq!(file.target(), target);
    assert_eq!(file.bytes(), bytes);
}

#[test]
fn attached_profiles_keep_named_selection_private_fields_and_original_settings_ownership() {
    let fixture = Arc::new(Fixture::new());
    // Poison both even for the minimal tui,native frontend (no cache feature needed).
    fixture.poison_local_cache();
    let root = fixture.root.join("PRIVATE_PROFILE_CONFIGURATION");
    let profiles = root.join("profiles");
    std::fs::create_dir_all(&profiles).unwrap();
    let private_root = fixture.root.join("PRIVATE_PROFILE_SOURCE_ROOT");
    std::fs::create_dir(&private_root).unwrap();
    let mut node: serde_yaml::Value =
        serde_yaml::from_str(zerogravity::configuration::INITIAL).unwrap();
    node["ui"] = serde_yaml::from_str("theme: light").unwrap();
    node["run"] = serde_yaml::from_str(&format!(
        "backend: cpu\ntask: {{prompt: {PRIVATE}, raw: false}}"
    ))
    .unwrap();
    node["sources"] = serde_yaml::to_value([Source {
        name: "private-local".into(),
        kind: Kind::Local,
        scope: Some(private_root.to_str().unwrap().into()),
        enabled: true,
    }])
    .unwrap();
    node["model"] =
        serde_yaml::from_str("- id: main\n  target: qwen3.5-0.8b\n  source: ./PRIVATE_MODEL.gguf")
            .unwrap();
    let original = format!(
        "# PRIVATE_PROFILE_COMMENT\n{}",
        serde_yaml::to_string(&node).unwrap()
    )
    .into_bytes();
    let default = ConfigurationTarget::profile_in(&root, "default").unwrap();
    let selected = ConfigurationTarget::profile_in(&root, "selected-runner").unwrap();
    let seed = ConfigurationTarget::profile_in(&root, "seed").unwrap();
    let scratch = ConfigurationTarget::profile_in(&root, "scratch").unwrap();
    let copied = ConfigurationTarget::profile_in(&root, "copied").unwrap();
    for target in [&default, &selected, &seed] {
        std::fs::write(target.path(), &original).unwrap();
    }
    // Both protected identities are beyond the first 32-name page.
    for index in 0..34 {
        std::fs::write(
            profiles.join(format!("000-page-{index:02}.yaml")),
            zerogravity::configuration::INITIAL,
        )
        .unwrap();
    }
    let expected = fixture.root.join("profiles-expected.json");
    let denied_expected = fixture.root.join("profiles-denied.json");
    let mut expectation = serde_json::json!({
        "scenario": "profiles",
        "private": [
            PRIVATE, "PRIVATE_PROFILE", "PRIVATE_MODEL", fixture.root.to_str().unwrap(),
            fixture.client.to_str().unwrap(), root.to_str().unwrap(), private_root.to_str().unwrap(),
        ],
    });
    std::fs::write(&expected, serde_json::to_vec(&expectation).unwrap()).unwrap();
    expectation["denied"] = true.into();
    std::fs::write(&denied_expected, serde_json::to_vec(&expectation).unwrap()).unwrap();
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
                manage_settings: true,
                private_details: true,
                ..Default::default()
            })
            .with_management(ManagementContext {
                configuration: Some(selected.clone()),
                cache_root: None,
            });
        let service_id = adapter.service_id();
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();
        let host = Server::from_adapter(adapter.clone())
            .serve(endpoint.clone())
            .await
            .unwrap();
        let mut denied_hosts = Vec::new();
        let mut denied_endpoints = Vec::new();
        for (name, target, manage_settings) in [
            ("no-grant", selected.clone(), false),
            (
                "portable",
                ConfigurationTarget::new(selected.path().to_owned(), false).unwrap(),
                true,
            ),
        ] {
            let path = fixture.root.join(format!("{name}.sock"));
            let denied = client
                .restricted(Grants {
                    observe: true,
                    manage_settings,
                    private_details: true,
                    ..Default::default()
                })
                .with_management(ManagementContext {
                    configuration: Some(target),
                    cache_root: None,
                });
            denied_hosts.push(
                Server::from_adapter(denied)
                    .serve(Endpoint::new(path.clone()).unwrap())
                    .await
                    .unwrap(),
            );
            denied_endpoints.push(path);
        }
        let test_fixture = Arc::clone(&fixture);
        let test_client = client.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let mut driver = test_fixture.driver(service_id, Some(&expected));
            let unchanged = || {
                assert_eq!(std::fs::read(selected.path()).unwrap(), original);
                assert_eq!(std::fs::read(default.path()).unwrap(), original);
                let QueryResult::ProfileInventory(page) = adapter
                    .query(Query::ProfileInventory {
                        after: None,
                        limit: 32,
                    })
                    .unwrap()
                else {
                    panic!("original named profile inventory");
                };
                assert_eq!(
                    page.active, "selected-runner",
                    "editor silently activated a profile"
                );
                assert_eq!(page.entries.len(), 32);
                assert_eq!(page.next.as_deref(), Some("000-page-31"));
                test_fixture.local_untouched();
            };
            let mut seen = 0;
            driver.step("profiles_paged", Duration::from_secs(30));
            assert!(
                operations(&test_client).is_empty(),
                "paging submitted Settings work"
            );
            unchanged();
            driver.proceed();

            driver.step("profiles_protected", LIMIT);
            let reads = since(&test_client, &mut seen);
            assert_eq!(reads.len(), 2, "protected remove submitted work");
            snapshot(&reads[0], &default, &original);
            snapshot(&reads[1], &selected, &original);
            unchanged();
            driver.proceed();

            driver.step("profiles_created", LIMIT);
            let created = since(&test_client, &mut seen);
            assert_eq!(created.len(), 2, "create/open replayed or skipped Settings");
            for entry in &created {
                snapshot(
                    entry,
                    &scratch,
                    zerogravity::configuration::INITIAL.as_bytes(),
                );
            }
            assert_eq!(
                std::fs::read(scratch.path()).unwrap(),
                zerogravity::configuration::INITIAL.as_bytes()
            );
            unchanged();
            driver.proceed();

            driver.step("profiles_saved", LIMIT);
            let saved = std::fs::read(seed.path()).unwrap();
            let mut edited = node.clone();
            edited["ui"]["theme"] = "dark".into();
            assert_eq!(
                document(seed.path()),
                edited,
                "safe scalar edit dropped hidden fields"
            );
            let writes = since(&test_client, &mut seen);
            assert_eq!(writes.len(), 2, "open/update replayed or skipped Settings");
            snapshot(&writes[0], &seed, &original);
            for write in &writes[1..] {
                snapshot(write, &seed, &saved);
            }
            unchanged();
            driver.proceed();

            driver.step("profiles_validated", LIMIT);
            let validation = since(&test_client, &mut seen);
            assert_eq!(validation.len(), 2, "explicit reread/validate Settings");
            for entry in &validation {
                snapshot(entry, &seed, &saved);
            }
            driver.proceed();

            driver.step("profiles_copied", LIMIT);
            let copied_bytes = std::fs::read(copied.path()).unwrap();
            assert_eq!(
                document(copied.path()),
                edited,
                "copy lost hidden source identities"
            );
            let copies = since(&test_client, &mut seen);
            assert_eq!(copies.len(), 2, "copy/open replayed or skipped Settings");
            snapshot(&copies[0], &copied, &copied_bytes);
            snapshot(copies.last().unwrap(), &copied, &copied_bytes);
            assert_eq!(std::fs::read(seed.path()).unwrap(), saved);
            unchanged();
            driver.proceed();

            driver.step("profiles_unset", LIMIT);
            // Empty parent mappings may be pruned by the original unset owner.
            let unset = document(copied.path());
            assert!(unset["ui"].get("theme").is_none());
            assert_eq!(unset["sources"], node["sources"]);
            assert_eq!(unset["run"], node["run"]);
            assert_eq!(unset["model"], node["model"]);
            let unset_bytes = std::fs::read(copied.path()).unwrap();
            let updates = since(&test_client, &mut seen);
            assert_eq!(updates.len(), 2, "unset/explicit reread Settings");
            for entry in &updates {
                snapshot(entry, &copied, &unset_bytes);
            }
            driver.proceed();

            driver.step("profiles_conflict_ready", LIMIT);
            assert!(
                since(&test_client, &mut seen).is_empty(),
                "editing submitted a draft"
            );
            let external = [
                unset_bytes,
                b"\n# PRIVATE_PROFILE_CONCURRENT_EDIT\n".to_vec(),
            ]
            .concat();
            std::fs::write(copied.path(), &external).unwrap();
            driver.proceed();
            driver.step("profiles_conflicted", LIMIT);
            let failures = since(&test_client, &mut seen);
            assert_eq!(
                failures.len(),
                1,
                "stale save retried/rebased automatically"
            );
            let OperationState::Completed(result) = &failures[0].state else {
                unreachable!()
            };
            assert!(result.is_err(), "stale observation was accepted");
            assert_eq!(std::fs::read(copied.path()).unwrap(), external);
            unchanged();
            driver.proceed();

            driver.step("profiles_reread", LIMIT);
            let reread = since(&test_client, &mut seen);
            assert_eq!(
                reread.len(),
                1,
                "r must explicitly reread the same named target"
            );
            snapshot(&reread[0], &copied, &external);
            driver.proceed();
            driver.step("profiles_remove_cancelled", LIMIT);
            assert!(
                since(&test_client, &mut seen).is_empty(),
                "cancelled remove submitted Settings work"
            );
            assert_eq!(std::fs::read(copied.path()).unwrap(), external);
            driver.proceed();
            driver.step("profiles_removed", LIMIT);
            let removed = since(&test_client, &mut seen);
            assert_eq!(removed.len(), 1, "remove was replayed or implicitly read");
            let OperationState::Completed(result) = &removed[0].state else {
                unreachable!()
            };
            assert!(matches!(result.as_ref(), Ok(RetainedValue::Done)));
            assert!(!copied.path().exists());
            assert_eq!(std::fs::read(seed.path()).unwrap(), saved);
            unchanged();
            driver.proceed();

            driver.step("profiles_detach_ready", LIMIT);
            let before = operations(&test_client);
            assert_eq!(before.len(), seen, "navigation replayed Settings work");
            assert_eq!(
                before
                    .iter()
                    .filter(|entry| matches!(&entry.state,
                        OperationState::Completed(result) if result.is_err()))
                    .count(),
                1
            );
            let ids: Vec<_> = before.iter().map(|entry| entry.id).collect();
            driver.proceed();
            driver.step("profiles_restored", LIMIT);
            driver.finish();
            for endpoint in denied_endpoints {
                let mut denied =
                    test_fixture.driver_at(&endpoint, service_id, Some(&denied_expected));
                denied.step("profiles_denied_restored", Duration::from_secs(30));
                denied.finish();
            }
            assert_eq!(
                operations(&test_client)
                    .iter()
                    .map(|entry| entry.id)
                    .collect::<Vec<_>>(),
                ids,
                "detach/reconnect or denied profiles replayed/submitted Settings"
            );
            assert_eq!(
                zerogravity::configuration::profiles(&root).unwrap().len(),
                38
            );
            assert!(!profiles.join("PRIVATE_MODEL.gguf").exists());
            assert_eq!(
                test_client.inspect().unwrap().runtime.status.loaded_models,
                0
            );
            assert!(!test_client.inspect().unwrap().runtime.status.closed);
            unchanged();
        })
        .await;
        let original = original_snapshot(&endpoint).await;
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        for denied in denied_hosts {
            assert!(
                tokio::time::timeout(LIMIT, denied.shutdown())
                    .await
                    .unwrap()
                    .is_ok(),
                "denied native host cleanup failed"
            );
        }
        drop(client);
        let service_cleanup = tokio::time::timeout(LIMIT, service.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok(), "native host cleanup failed");
        assert!(
            service_cleanup.unwrap().is_ok(),
            "original Service cleanup failed"
        );
        exercise.unwrap();
        assert_eq!(
            original.unwrap().0,
            service_id,
            "detach retired/replaced the original Service"
        );
        fixture.local_untouched();
    });
}
