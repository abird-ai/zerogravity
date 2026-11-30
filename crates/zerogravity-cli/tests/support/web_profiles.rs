//! Host profile lifecycle over actual attached Web/native IO; no model execution.
use super::*;
use std::sync::Arc;
use zerogravity::{
    Service,
    client::{
        ConfigurationTarget,
        adapter::{Grants, ManagementContext},
    },
    native::{Endpoint, Server},
    service::OperationRetention,
};

fn settings_request(action: Value) -> Value {
    json!({"kind":"settings","action":action})
}

// Well-formed exact owner, deliberately absent from this model-free Service.
fn run_profile(service: &Value, target: &str, snapshot: &Value) -> Value {
    json!({"kind":"run_profile", "service_id":service, "alias":"absent", "registration_id":"1",
           "target":target, "snapshot":snapshot, "prompt":"fresh input"})
}

fn document(path: &Path) -> serde_yaml::Value {
    serde_yaml::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn attached_profiles_preserve_namespace_observations_private_fields_and_host_selection() {
    let fixture = Arc::new(Fixture::new());
    let root = fixture.host.join("configuration");
    let profiles = root.join("profiles");
    std::fs::create_dir_all(&profiles).unwrap();
    let private_root = fixture.host.join("PRIVATE_PROFILE_SOURCE_ROOT");
    std::fs::create_dir(&private_root).unwrap();
    let mut node: serde_yaml::Value =
        serde_yaml::from_str(zerogravity::configuration::INITIAL).unwrap();
    node["ui"] = serde_yaml::from_str("theme: light").unwrap();
    node["run"] = serde_yaml::from_str(&format!(
        "backend: cpu\ntask: {{prompt: {PRIVATE}, raw: true, max_tokens: 1}}"
    ))
    .unwrap();
    node["sources"] = serde_yaml::to_value(vec![zerogravity::discovery::Source {
        name: "private-local".into(),
        kind: zerogravity::discovery::Kind::Local,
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
    let selected = ConfigurationTarget::profile_in(&root, "host").unwrap();
    for path in [default.path(), selected.path()] {
        std::fs::write(path, &original).unwrap();
    }
    for name in ["same-a", "same-b"] {
        std::fs::write(profiles.join(format!("{name}.yaml")), &original).unwrap();
    }
    for index in 0..34 {
        std::fs::write(
            profiles.join(format!("000-page-{index:02}.yaml")),
            zerogravity::configuration::INITIAL,
        )
        .unwrap();
    }
    std::fs::write(
        profiles.join("invalid.yaml"),
        b"PRIVATE_INVALID_PROFILE: [\n",
    )
    .unwrap();
    std::fs::create_dir(profiles.join("not-a-file.yaml")).unwrap();
    std::os::unix::fs::symlink(selected.path(), profiles.join("not-a-profile.yaml")).unwrap();
    let mut names = zerogravity::configuration::profiles(&root).unwrap();
    names.sort();
    assert_eq!(names.len(), 39);
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let service = Service::builder()
            .operation_retention(OperationRetention {
                max_count: 8,
                max_bytes: 4 * 1024 * 1024,
                ttl: Duration::from_secs(600),
            })
            .build()
            .await
            .unwrap();
        let client = service.client();
        let grants = Grants {
            observe: true,
            manage_settings: true,
            private_details: true,
            ..Default::default()
        };
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();

        // Even the identical path carries no sibling authority when selected
        // as a portable document rather than a trusted named profile.
        let portable = ConfigurationTarget::new(default.path().to_owned(), false).unwrap();
        let host = Server::from_adapter(client.restricted(Grants { run: true, ..grants }).with_management(
            ManagementContext {
                configuration: Some(portable),
                cache_root: None,
            },
        ))
        .serve(endpoint.clone())
        .await
        .unwrap();
        let test_fixture = Arc::clone(&fixture);
        let portable_exercise = tokio::task::spawn_blocking(move || {
            let mut web = test_fixture.web();
            let browser = web.browser();
            let snapshot = browser.snapshot();
            assert_eq!(snapshot["capabilities"]["settings"], true);
            assert_eq!(snapshot["capabilities"]["profiles"], false);
            let fixed = browser.config();
            assert!(fixed["run_defaults"].is_null());
            assert_eq!(browser.post(&run_profile(&snapshot["service_id"], "default", &fixed["snapshot"])).status, 403);
            assert_eq!(browser.snapshot()["web_action"], snapshot["web_action"]);
            for route in [
                "/zg/control/inventory/profiles",
                "/zg/control/config/default",
                "/zg/control/config/host",
            ] {
                assert_eq!(browser.get(route).status, 403, "{route}");
            }
            assert_eq!(
                browser
                    .post(&settings_request(json!({"command":"create","name":"refused"})))
                    .status,
                403
            );
            test_fixture.local_untouched();
            web.signal();
        })
        .await;
        assert!(tokio::time::timeout(LIMIT, host.shutdown()).await.unwrap().is_ok());
        portable_exercise.unwrap();
        assert!(!profiles.join("refused.yaml").exists());

        // A failed sibling inventory must not block the existing fixed-host
        // document. The default lives outside the named-profile directory.
        let saved_profiles = root.join("saved-profiles");
        std::fs::rename(&profiles, &saved_profiles).unwrap();
        std::fs::write(&profiles, b"controlled non-directory inventory refusal").unwrap();
        let host = Server::from_adapter(client.restricted(grants).with_management(
            ManagementContext {
                configuration: Some(default.clone()),
                cache_root: None,
            },
        ))
        .serve(endpoint.clone())
        .await
        .unwrap();
        let test_fixture = Arc::clone(&fixture);
        let independent_settings = tokio::task::spawn_blocking(move || {
            let mut web = test_fixture.web();
            let browser = web.browser();
            assert_eq!(browser.snapshot()["capabilities"]["profiles"], true);
            assert_eq!(browser.get("/zg/control/inventory/profiles").status, 503);
            let active = browser.config();
            let snapshot = browser.snapshot();
            assert_eq!(snapshot["capabilities"]["invoke"], false);
            assert_eq!(browser.post(&run_profile(&snapshot["service_id"], "default", &active["snapshot"])).status, 403);
            assert_eq!(browser.snapshot()["web_action"], snapshot["web_action"]);
            assert_eq!(theme(&active), "light");
            let response = browser.post(&set(&active["snapshot"], "dark"));
            assert_eq!(response.status, 202);
            assert_eq!(
                browser.terminal(response.json()["id"].as_str().unwrap())["state"],
                "completed"
            );
            assert_eq!(theme(&browser.config()), "dark");
            test_fixture.local_untouched();
            web.signal();
        })
        .await;
        assert!(tokio::time::timeout(LIMIT, host.shutdown()).await.unwrap().is_ok());
        independent_settings.unwrap();
        std::fs::remove_file(&profiles).unwrap();
        std::fs::rename(saved_profiles, &profiles).unwrap();
        std::fs::write(default.path(), &original).unwrap();

        let host = Server::from_adapter(client.restricted(Grants { run: true, ..grants }).with_management(
            ManagementContext {
                configuration: Some(selected.clone()),
                cache_root: None,
            },
        ))
        .serve(endpoint)
        .await
        .unwrap();
        let test_fixture = Arc::clone(&fixture);
        let test_client = client.clone();
        let test_selected = selected.clone();
        let test_default = default.clone();
        let test_root = root.clone();
        let test_profiles = profiles.clone();
        let test_original = original.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let mut web = test_fixture.web();
            let browser = web.browser();
            let snapshot = browser.snapshot();
            let service_id = snapshot["service_id"].clone();
            assert_eq!(snapshot["capabilities"]["profiles"], true);
            assert_eq!(snapshot["capabilities"]["settings"], true);
            assert_eq!(snapshot["capabilities"]["load"], false);
            assert_eq!(snapshot["capabilities"]["acquisition"], false);
            let safe = |value: &Value| {
                let text = value.to_string();
                for private in [
                    PRIVATE,
                    "PRIVATE_PROFILE",
                    "PRIVATE_MODEL",
                    "PRIVATE_INVALID",
                    test_root.to_str().unwrap(),
                    test_fixture.client.to_str().unwrap(),
                ] {
                    assert!(!text.contains(private), "private profile detail in browser: {value}");
                }
            };
            let read = |browser: &Browser, name: &str| {
                let response = browser.get(&format!("/zg/control/config/{name}"));
                assert_eq!(response.status, 200, "{name}: {:?}", response.body);
                let value = response.json();
                safe(&value);
                assert!(value["raw"].is_null());
                value
            };
            let perform = |browser: &Browser, action: Value| {
                let response = browser.post(&settings_request(action.clone()));
                assert_eq!(response.status, 202, "{action}: {:?}", response.body);
                let value = browser.terminal(response.json()["id"].as_str().unwrap());
                safe(&value);
                value
            };
            let refuse = |browser: &Browser, action: Value| {
                let response = browser.post(&settings_request(action));
                if response.status == 202 {
                    let value = browser.terminal(response.json()["id"].as_str().unwrap());
                    safe(&value);
                    assert_eq!(value["state"], "failed", "{value}");
                } else {
                    assert!(matches!(response.status, 400 | 403 | 409), "{:?}", response.body);
                }
            };

            let before = test_client.operations().list(None, 8).unwrap().entries.len();
            let first = browser.get("/zg/control/inventory/profiles");
            assert_eq!(first.status, 200);
            let first = first.json();
            safe(&first);
            assert_eq!(first["active"], "host");
            assert!(first["after"].is_null());
            assert_eq!(first["profiles"], json!(names[..32]));
            assert_eq!(first["next"], names[31]);
            let second = browser
                .get(&format!("/zg/control/inventory/profiles?after={}", names[31]))
                .json();
            safe(&second);
            assert_eq!(second["profiles"], json!(names[32..]));
            assert!(second["next"].is_null());
            assert_eq!(test_client.operations().list(None, 8).unwrap().entries.len(), before);
            for suffix in [
                "?after=", "?after=..", "?after=../outside", "?after=UPPER",
                "?after=host&after=host", "?limit=100", "?unknown=x",
            ] {
                assert_eq!(
                    browser.get(&format!("/zg/control/inventory/profiles{suffix}")).status,
                    400,
                    "{suffix}"
                );
            }
            for route in ["/zg/control/inventory/profiles", "/zg/control/config/host"] {
                assert_eq!(browser.request(route, None, false, "").status, 401);
                assert_eq!(
                    browser.request(route, None, true, "http://127.0.0.1:1").status,
                    403
                );
            }

            let active = read(&browser, "@active");
            assert_eq!(active["active"], true);
            assert_eq!(active["removable"], false);
            let host_presentation = browser.snapshot()["configuration"].clone();
            let source = read(&browser, "default");
            assert_eq!(source["profile"], "default");
            assert_eq!(source["active"], false);
            assert_eq!(source["removable"], false);
            assert_ne!(source["snapshot"], active["snapshot"]);
            refuse(&browser, json!({"command":"remove","snapshot":source["snapshot"],"confirm":true}));
            assert_eq!(
                perform(&browser, json!({"command":"copy","snapshot":source["snapshot"],"name":"copied"}))["state"],
                "completed"
            );
            let copied_path = test_profiles.join("copied.yaml");
            let copied = document(&copied_path);
            assert_eq!(
                Path::new(copied["model"][0]["source"].as_str().unwrap()),
                test_root.join("./PRIVATE_MODEL.gguf")
            );
            assert_eq!(copied["sources"], node["sources"]);
            assert_eq!(copied["run"]["task"]["prompt"].as_str(), Some(PRIVATE));

            let one = read(&browser, "same-a");
            let two = read(&browser, "same-b");
            assert_ne!(one["snapshot"], two["snapshot"]);
            let previous = browser.snapshot()["web_action"].clone();
            let reread = read(&browser, "same-b"); // Same bytes; new original Settings read.
            let run = &reread["run_defaults"]["snapshot"];
            assert_eq!(reread["snapshot"], two["snapshot"]);
            assert_ne!(run, &two["run_defaults"]["snapshot"]);
            assert_ne!(run, &reread["snapshot"]);
            assert_eq!(reread["run_defaults"], json!({"chat":false,"max_tokens":1,"snapshot":run}));
            for (target, token) in [
                ("same-a", &one["run_defaults"]["snapshot"]), ("same-a", run),
                ("same-b", &two["run_defaults"]["snapshot"]), ("same-b", &reread["snapshot"]),
                ("same-b", &json!("f".repeat(32))),
            ] {
                assert_eq!(browser.post(&run_profile(&service_id, target, token)).status, 409);
            }
            assert_eq!(browser.snapshot()["web_action"], previous, "unreviewed tokens started Web work");
            let missing = browser.post(&run_profile(&service_id, "same-b", run));
            assert_eq!(missing.status, 202, "accepted Web ticket, not a run admission");
            let failure = browser.terminal(missing.json()["id"].as_str().unwrap());
            assert_eq!(failure["state"], "failed");
            assert!(failure["response"]["owner"].is_null());
            assert!(failure["response"]["usage"].is_null());
            safe(&failure);
            let original = test_client.inspect().unwrap().runtime;
            assert!(original.catalog.is_empty() && original.scheduler.is_none());
            assert!(test_client.operations().list(None, 8).unwrap().entries.iter().all(|op| op.kind == zerogravity::service::OperationKind::Settings));
            assert_eq!(browser.post(&set(&one["snapshot"], "dark")).status, 409);
            assert_eq!(std::fs::read(test_profiles.join("same-a.yaml")).unwrap(), test_original);
            assert_eq!(std::fs::read(test_profiles.join("same-b.yaml")).unwrap(), test_original);

            let copied = read(&browser, "copied");
            assert_eq!(copied["active"], false);
            assert_eq!(copied["removable"], true);
            assert_eq!(
                perform(&browser, json!({"command":"set","snapshot":copied["snapshot"],"key":"ui.theme","value":"dark"}))["state"],
                "completed"
            );
            assert_eq!(document(&copied_path)["ui"]["theme"], "dark");
            assert_eq!(document(&copied_path)["sources"], node["sources"]);
            assert_eq!(browser.snapshot()["configuration"], host_presentation);
            let current = read(&browser, "copied");
            assert_eq!(theme(&current), "dark");
            assert_eq!(browser.snapshot()["configuration"], host_presentation);
            for action in [
                json!({"command":"activate","snapshot":current["snapshot"]}),
                json!({"command":"replace","snapshot":current["snapshot"],"yaml":zerogravity::configuration::INITIAL}),
                json!({"command":"set","snapshot":current["snapshot"],"key":"sources","value":"[]"}),
                json!({"command":"set","snapshot":current["snapshot"],"key":"run.task.prompt","value":"changed"}),
                json!({"command":"remove","snapshot":current["snapshot"],"confirm":false}),
            ] {
                refuse(&browser, action);
            }
            assert_eq!(
                perform(&browser, json!({"command":"validate","snapshot":current["snapshot"]}))["state"],
                "completed"
            );

            // Exact-byte staleness remains authoritative beneath the browser token.
            let before_external = current["snapshot"].clone();
            let changed = [std::fs::read(&copied_path).unwrap(), b"\n# external edit\n".to_vec()].concat();
            std::fs::write(&copied_path, &changed).unwrap();
            refuse(&browser, json!({"command":"set","snapshot":current["snapshot"],"key":"ui.theme","value":"light"}));
            assert_eq!(std::fs::read(&copied_path).unwrap(), changed);
            let current = read(&browser, "copied");
            assert_ne!(current["snapshot"], before_external);
            assert_eq!(
                perform(&browser, json!({"command":"remove","snapshot":current["snapshot"],"confirm":true}))["state"],
                "completed"
            );
            assert!(!copied_path.exists());

            // A bounded native result can expire independently of the Web token.
            let expired = read(&browser, "same-a");
            for _ in 0..10 {
                test_client.settings(test_default.clone()).read().wait().unwrap();
            }
            refuse(&browser, json!({"command":"validate","snapshot":expired["snapshot"]}));
            assert_eq!(std::fs::read(test_profiles.join("same-a.yaml")).unwrap(), test_original);
            let fresh = read(&browser, "same-a");
            assert_eq!(
                perform(&browser, json!({"command":"validate","snapshot":fresh["snapshot"]}))["state"],
                "completed"
            );

            let invalid = read(&browser, "invalid");
            assert_eq!(invalid["valid"], false);
            assert_eq!(invalid["rows"], json!([]));
            assert!(invalid["warning"].is_string());
            assert_eq!(invalid["removable"], true);
            refuse(&browser, json!({"command":"validate","snapshot":invalid["snapshot"]}));
            assert_eq!(
                perform(&browser, json!({"command":"remove","snapshot":invalid["snapshot"],"confirm":true}))["state"],
                "completed"
            );
            assert!(!test_profiles.join("invalid.yaml").exists());

            let active = read(&browser, "host");
            assert_eq!(active["active"], true);
            assert_eq!(active["removable"], false);
            refuse(&browser, json!({"command":"remove","snapshot":active["snapshot"],"confirm":true}));
            for name in ["default", "host", "../outside"] {
                refuse(&browser, json!({"command":"create","name":name}));
            }
            assert_eq!(
                perform(&browser, json!({"command":"create","name":"created"}))["state"],
                "completed"
            );
            assert_eq!(
                std::fs::read(test_profiles.join("created.yaml")).unwrap(),
                zerogravity::configuration::INITIAL.as_bytes()
            );

            let previous = browser.snapshot()["web_action"].clone();
            browser.lose_receipt(&settings_request(json!({"command":"create","name":"lost-receipt"})));
            let deadline = Instant::now() + LIMIT;
            loop {
                let snapshot = browser.snapshot();
                if snapshot["web_action"] != previous {
                    let result = browser.terminal(snapshot["web_action"].as_str().unwrap());
                    safe(&result);
                    assert_eq!(result["state"], "completed", "{result}");
                    break;
                }
                assert!(Instant::now() < deadline);
                thread::sleep(Duration::from_millis(5));
            }
            let retained = test_client.operations().list(None, 8).unwrap().entries;
            let retained_ids: Vec<_> = retained.iter().map(|entry| entry.id).collect();
            assert!(retained.len() <= 8);
            web.signal();
            assert_eq!(native(&test_fixture.endpoint).unwrap().json()["service_id"], service_id);
            let mut reconnected = test_fixture.web();
            let reconnect = reconnected.browser();
            assert_eq!(reconnect.snapshot()["service_id"], service_id);
            assert_eq!(
                reconnect.get("/zg/control/inventory/profiles?after=host").json()["profiles"]
                    .as_array().unwrap().iter().filter(|name| *name == "lost-receipt").count(),
                1
            );
            assert_eq!(
                test_client.operations().list(None, 8).unwrap().entries.iter().map(|entry| entry.id).collect::<Vec<_>>(),
                retained_ids
            );
            assert_eq!(std::fs::read(test_selected.path()).unwrap(), test_original);
            assert_eq!(std::fs::read(test_default.path()).unwrap(), test_original);
            assert_eq!(test_client.inspect().unwrap().runtime.status.loaded_models, 0);
            assert!(!test_root.join("PRIVATE_MODEL.gguf").exists());
            assert!(!test_fixture.host.join("cache").exists());
            test_fixture.local_untouched();
            reconnected.signal();
        })
        .await;
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        drop(client);
        let service_cleanup = tokio::time::timeout(LIMIT, service.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok(), "native host cleanup failed");
        assert!(service_cleanup.unwrap().is_ok(), "original Service cleanup failed");
        exercise.unwrap();
    });
}
