//! Original listener identity and ownership through actual attached Web/native IO.
use super::*;
use std::sync::Arc;
use zerogravity::{
    Service,
    client::adapter::Grants,
    native::{Endpoint, Server},
};

fn start(alias: &str, registration: u64) -> Value {
    json!({"kind":"start_listener","alias":alias,"registration_id":registration.to_string(),"address":"127.0.0.1:0"})
}
fn stop(serving: &Value) -> Value {
    json!({"kind":"stop_listener","service_id":serving["service_id"],
        "generation":serving["generation"],"address":serving["address"],"confirm":true})
}
fn safe(browser: &Browser, value: &Value) {
    let text = value.to_string();
    assert!(!text.contains(PRIVATE));
    assert!(!text.contains(&browser.key));
}
fn perform(browser: &Browser, action: &Value) -> Value {
    let response = browser.post(action);
    assert_eq!(response.status, 202, "{action}: {:?}", response.body);
    let value = browser.terminal(response.json()["id"].as_str().unwrap());
    safe(browser, &value);
    value
}
fn refuse(browser: &Browser, action: &Value) {
    let response = browser.post(action);
    if response.status == 202 {
        let value = browser.terminal(response.json()["id"].as_str().unwrap());
        safe(browser, &value);
        assert_eq!(value["state"], "failed", "{value}");
    } else {
        assert!(
            matches!(response.status, 400 | 403 | 409),
            "{:?}",
            response.body
        );
    }
}

#[test]
fn attached_listener_controls_follow_actual_host_support_and_fixed_grants() {
    let fixture = Arc::new(Fixture::new());
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        for manage_listeners in [false, true] {
            let host = Server::from_adapter(client.restricted(Grants {
                observe: true, manage_listeners, ..Default::default()
            })).serve(Endpoint::new(fixture.endpoint.clone()).unwrap()).await.unwrap();
            let test_fixture = Arc::clone(&fixture);
            let test_client = client.clone();
            let exercise = tokio::task::spawn_blocking(move || {
                let mut web = test_fixture.web();
                let browser = web.browser();
                let value = browser.snapshot();
                let supported = cfg!(feature = "serve");
                assert_eq!(value["capabilities"]["listener_inspection"], supported);
                assert_eq!(value["capabilities"]["start_listener"], supported && manage_listeners);
                assert_eq!(value["capabilities"]["stop_listener"], supported && manage_listeners);
                assert_eq!(value["capabilities"]["invoke"], false);
                assert_eq!(value["serving"]["state"], if supported { "idle" } else { "unavailable" });
                let before = test_client.operations().list(None, 64).unwrap().entries.len();
                let request = start("missing", 1);
                if supported && manage_listeners {
                    assert_eq!(perform(&browser, &request)["state"], "failed");
                } else {
                    assert_eq!(browser.post(&request).status, 403);
                }
                for action in [
                    json!({"kind":"start_listener","alias":"missing","registration_id":"01","address":"127.0.0.1:0"}),
                    json!({"kind":"start_listener","alias":"missing","registration_id":"1","address":"0.0.0.0:8000"}),
                    json!({"kind":"start_listener","alias":"missing","registration_id":"1","address":"localhost:8000"}),
                    json!({"kind":"start_listener","alias":"missing","registration_id":"1","address":"127.0.0.1:0","api_key":"secret"}),
                    json!({"kind":"stop_listener","service_id":"01","generation":"1","address":"127.0.0.1:1","confirm":true}),
                    json!({"kind":"stop_listener","service_id":"1","generation":"1","address":"127.0.0.1:1","confirm":false}),
                ] {
                    assert_eq!(browser.post(&action).status, 400, "{action}");
                }
                refuse(&browser, &stop(&json!({"service_id":value["service_id"],"generation":"1","address":"127.0.0.1:1"})));
                refuse(&browser, &json!({"kind":"start","address":"127.0.0.1:0"}));
                refuse(&browser, &json!({"kind":"stop","generation":"1","confirm":true}));
                assert_eq!(test_client.operations().list(None, 64).unwrap().entries.len(), before);
                test_fixture.local_untouched();
                web.signal();
                assert_eq!(native(&test_fixture.endpoint).unwrap().json()["service_id"], value["service_id"]);
            }).await;
            let cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
            assert!(cleanup.unwrap().is_ok());
            exercise.unwrap();
        }
        drop(client);
        assert!(tokio::time::timeout(LIMIT, service.shutdown()).await.unwrap().is_ok());
    });
}

#[cfg(all(feature = "cpu", feature = "model-qwen35", feature = "serve"))]
mod learned {
    use super::*;
    use zerogravity::{
        client::{ConfigurationTarget, adapter::ManagementContext},
        models::ModelLoadRequest,
        runtime::TextConfig,
    };

    const INFERENCE: Duration = Duration::from_secs(180);
    const ALIAS: &str = "listener-model";
    const OTHER: &str = "private-listener-alias";
    const PROMPT: &str = "Continue: 1, 2, 3,";

    fn web(fixture: &Fixture) -> Process {
        let binary = std::env::var_os("ZG_LISTENER_WEB_BINARY")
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

    fn inference(address: SocketAddr, path: &str, body: Option<Value>) -> Response {
        let mut stream = TcpStream::connect(address).unwrap();
        stream.set_read_timeout(Some(INFERENCE)).unwrap();
        stream.set_write_timeout(Some(LIMIT)).unwrap();
        let bytes = body
            .as_ref()
            .map(serde_json::to_vec)
            .transpose()
            .unwrap()
            .unwrap_or_default();
        write!(stream, "{} {path} HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            if body.is_some() { "POST" } else { "GET" }, bytes.len()).unwrap();
        stream.write_all(&bytes).unwrap();
        response(stream).unwrap()
    }

    fn browser_smoke(browser: &Browser, fixture_root: &Path) {
        use std::os::unix::process::CommandExt;
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("web/src/browser-smoke.mjs");
        let mut child = Command::new("node")
            .arg(script)
            .arg(env!("CARGO_BIN_EXE_zerogravity"))
            .arg("--attached-listeners")
            .process_group(0)
            .env("TMPDIR", fixture_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(
            child.stdin.take().unwrap(),
            "http://{}/ui/#control={}",
            browser.address,
            browser.key
        )
        .unwrap();
        let deadline = Instant::now() + INFERENCE;
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            if Instant::now() >= deadline {
                // Node and Firefox share this disposable group; SIGKILL cannot
                // run the JS finally. Fixture Drop also owns its temporary profile.
                assert!(Command::new("python3").args([
                    "-B", "-c",
                    "import os,signal,sys\ntry: os.killpg(int(sys.argv[1]),signal.SIGKILL)\nexcept ProcessLookupError: pass",
                    &child.id().to_string(),
                ]).status().unwrap().success());
                child.wait().unwrap();
                panic!("rendered listener browser exceeded deadline");
            }
            thread::sleep(Duration::from_millis(20));
        };
        let output = child.wait_with_output().unwrap();
        let stdout = String::from_utf8(output.stdout).unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(!stdout.contains(&browser.key) && !stderr.contains(&browser.key));
        assert!(status.success(), "{stdout}\n{stderr}");
        assert!(stdout.contains("listener-browser-done"), "{stdout}");
        println!("{stdout}");
    }

    #[test]
    #[ignore = "existing authorized local Qwen 0.8B GGUF; run alone with --exact; no download"]
    fn attached_listener_retains_exact_scope_receipts_reconnect_and_joined_retirement() {
        let source = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/models/qwen35-0.8b/model.gguf"
        ));
        assert!(
            source.is_file(),
            "existing authorized model required; no acquisition"
        );
        let source_path = std::fs::canonicalize(&source).unwrap();
        let fixture = Arc::new(Fixture::new());
        let original_config = std::fs::read(&fixture.config).unwrap();
        let reactor = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        reactor.block_on(async {
            let service = Service::embedded().await.unwrap();
            let client = service.client();
            let models = tokio::time::timeout(
                INFERENCE,
                client.load_routes(ModelLoadRequest::CpuText {
                    declared: vec![(ALIAS.into(), source.clone()), (OTHER.into(), source)],
                    config: TextConfig {
                        max_context: 64,
                        max_output: 2,
                        host_mib: 8192,
                        ..Default::default()
                    },
                }),
            )
            .await
            .unwrap()
            .unwrap();
            let model = models
                .iter()
                .find(|model| model.reference().alias == ALIAS)
                .unwrap();
            let reference = model.reference();
            let expected =
                tokio::time::timeout(INFERENCE, model.run(PROMPT).chat(false).max_tokens(2))
                    .await
                    .unwrap()
                    .unwrap();
            let initial_owners = client.inspect().unwrap().runtime.status.loaded_models;
            let target = ConfigurationTarget::new(fixture.config.clone(), false).unwrap();
            let host = Server::from_adapter(
                client
                    .restricted(Grants {
                        observe: true,
                        manage_listeners: true,
                        ..Default::default()
                    })
                    .with_management(ManagementContext {
                        configuration: Some(target),
                        cache_root: None,
                    }),
            )
            .serve(Endpoint::new(fixture.endpoint.clone()).unwrap())
            .await
            .unwrap();
            let test_fixture = Arc::clone(&fixture);
            let test_client = client.clone();
            let exercise = tokio::task::spawn_blocking(move || {
                let mut observer = web(&test_fixture);
                let browser = observer.browser();
                let initial = browser.snapshot();
                let service_id = initial["service_id"].clone();
                assert_eq!(initial["capabilities"]["listener_inspection"], true);
                assert_eq!(initial["capabilities"]["start_listener"], true);
                assert_eq!(initial["capabilities"]["stop_listener"], true);
                for name in ["invoke", "unload", "settings", "load"] {
                    assert_eq!(initial["capabilities"][name], false, "{name}");
                }
                assert_eq!(initial["serving"]["state"], "idle");
                assert!(!initial.to_string().contains(source_path.to_str().unwrap()));
                let request = start(ALIAS, reference.registration_id);
                let before = test_client
                    .operations()
                    .list(None, 64)
                    .unwrap()
                    .entries
                    .len();
                refuse(
                    &browser,
                    &start(ALIAS, reference.registration_id.wrapping_add(1)),
                );
                assert_eq!(
                    test_client
                        .operations()
                        .list(None, 64)
                        .unwrap()
                        .entries
                        .len(),
                    before
                );
                assert_eq!(
                    browser
                        .request(
                            "/zg/control/actions",
                            Some(&request),
                            false,
                            &format!("http://{}", browser.address),
                        )
                        .status,
                    401
                );
                assert_eq!(
                    browser
                        .request(
                            "/zg/control/actions",
                            Some(&request),
                            true,
                            "http://127.0.0.1:1"
                        )
                        .status,
                    403
                );

                // Lose only the browser receipt; the original action and listener survive.
                let previous = browser.snapshot()["web_action"].clone();
                browser.lose_receipt(&request);
                let deadline = Instant::now() + LIMIT;
                loop {
                    let value = browser.snapshot();
                    if value["web_action"] != previous {
                        let completed = browser.terminal(value["web_action"].as_str().unwrap());
                        safe(&browser, &completed);
                        assert_eq!(completed["state"], "completed", "{completed}");
                        break;
                    }
                    assert!(Instant::now() < deadline);
                    thread::sleep(Duration::from_millis(5));
                }
                let first = browser.snapshot()["serving"].clone();
                assert_eq!(first["state"], "listening");
                assert_eq!(first["service_id"], service_id);
                let address: SocketAddr = first["address"].as_str().unwrap().parse().unwrap();
                assert!(address.ip().is_loopback() && address.port() != 0);
                let listed = inference(address, "/v1/models", None);
                assert_eq!(listed.status, 200);
                assert_eq!(
                    listed.json()["data"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|row| row["id"].as_str().unwrap())
                        .collect::<Vec<_>>(),
                    vec![ALIAS]
                );
                let health = inference(address, "/health", None);
                assert_eq!(health.status, 200);
                assert_eq!(
                    health.json()["admission"]["catalog"][0]["aliases"],
                    json!([ALIAS])
                );
                assert!(!health.json().to_string().contains(OTHER));
                let completed = inference(
                    address,
                    "/v1/completions",
                    Some(json!({"model":ALIAS,"prompt":PROMPT,"max_tokens":2,"stream":false})),
                );
                assert_eq!(completed.status, 200);
                let completed = completed.json();
                assert_eq!(completed["choices"][0]["text"], expected.text());
                assert_eq!(
                    completed["choices"][0]["finish_reason"],
                    expected.finish_reason
                );
                assert_eq!(
                    completed["usage"]["prompt_tokens"],
                    expected.usage().prompt_tokens
                );
                assert_eq!(
                    completed["usage"]["completion_tokens"],
                    expected.usage().completion_tokens
                );
                assert_eq!(
                    inference(
                        address,
                        "/v1/completions",
                        Some(json!({"model":OTHER,"prompt":PROMPT,"max_tokens":2}))
                    )
                    .status,
                    404
                );

                for field in ["service_id", "generation", "address"] {
                    let mut wrong = stop(&first);
                    wrong[field] = if field == "address" {
                        json!("127.0.0.1:0")
                    } else {
                        json!("18446744073709551615")
                    };
                    refuse(&browser, &wrong);
                    assert_eq!(browser.snapshot()["serving"], first);
                }
                let mut unconfirmed = stop(&first);
                unconfirmed["confirm"] = json!(false);
                assert_eq!(browser.post(&unconfirmed).status, 400);
                assert_eq!(browser.snapshot()["serving"], first);
                refuse(&browser, &request);
                assert_eq!(browser.snapshot()["serving"], first);

                let retained = test_client
                    .operations()
                    .list(None, 64)
                    .unwrap()
                    .entries
                    .iter()
                    .map(|row| row.id)
                    .collect::<Vec<_>>();
                observer.signal();
                assert_eq!(inference(address, "/v1/models", None).status, 200);
                assert_eq!(
                    native(&test_fixture.endpoint).unwrap().json()["service_id"],
                    service_id
                );
                let mut observer = web(&test_fixture);
                let browser = observer.browser();
                assert_eq!(browser.snapshot()["serving"], first);
                assert_eq!(
                    test_client
                        .operations()
                        .list(None, 64)
                        .unwrap()
                        .entries
                        .iter()
                        .map(|row| row.id)
                        .collect::<Vec<_>>(),
                    retained
                );
                assert_eq!(perform(&browser, &stop(&first))["state"], "completed");
                assert!(TcpStream::connect(address).is_err());
                assert_eq!(browser.snapshot()["serving"]["state"], "idle");
                assert_eq!(
                    test_client.inspect().unwrap().runtime.status.loaded_models,
                    initial_owners
                );

                assert_eq!(perform(&browser, &request)["state"], "completed");
                let second = browser.snapshot()["serving"].clone();
                assert_ne!(second["generation"], first["generation"]);
                refuse(&browser, &stop(&first));
                assert_eq!(browser.snapshot()["serving"], second);
                assert_eq!(perform(&browser, &stop(&second))["state"], "completed");

                if std::env::var_os("ZG_LISTENER_BROWSER_SMOKE").is_some() {
                    browser_smoke(&browser, &test_fixture.root);
                    assert_eq!(browser.snapshot()["serving"]["state"], "idle");
                }
                assert_eq!(perform(&browser, &request)["state"], "completed");
                let last: SocketAddr = browser.snapshot()["serving"]["address"]
                    .as_str()
                    .unwrap()
                    .parse()
                    .unwrap();
                observer.signal();
                assert_eq!(inference(last, "/v1/models", None).status, 200);
                assert_eq!(
                    std::fs::read(&test_fixture.config).unwrap(),
                    original_config
                );
                assert!(test_client.model(reference).is_ok());
                test_fixture.local_untouched();
                last
            })
            .await;
            let native_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
            drop(models);
            let service_cleanup = tokio::time::timeout(INFERENCE, service.shutdown()).await;
            assert!(native_cleanup.unwrap().is_ok());
            assert!(service_cleanup.unwrap().is_ok());
            let address = exercise.unwrap();
            assert!(
                TcpStream::connect(address).is_err(),
                "Service shutdown must join listener"
            );
            assert!(client.inspect().unwrap().runtime.status.closed);
            assert!(!fixture.endpoint.exists());
        });
    }
}
