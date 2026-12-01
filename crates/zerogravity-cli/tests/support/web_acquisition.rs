//! Explicit acquisition through original native owners and controlled provider bytes.
use super::*;
use std::sync::Arc;
use zerogravity::{
    Service,
    client::adapter::Grants,
    native::{Endpoint, Server},
};

#[cfg(feature = "acquisition")]
use zerogravity::client::OperationId;

const PIN: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn selection(repository: &str, revision: &str) -> Value {
    json!({"kind":"files","provider":"hugging_face","repository":repository,
        "revision":revision,"paths":["LICENSE"],"subfolder":null})
}
fn preview(request: Value, offline: bool) -> Value {
    json!({"kind":"preview_acquisition","request":request,"offline":offline})
}
fn pull(request: Value) -> Value {
    json!({"kind":"acquire","request":request,"consent":true})
}
#[cfg(feature = "acquisition")]
fn perform(browser: &Browser, request: &Value) -> Value {
    let response = browser.post(request);
    assert_eq!(
        response.status,
        202,
        "{}",
        String::from_utf8_lossy(&response.body)
    );
    let value = browser.terminal(response.json()["id"].as_str().unwrap());
    safe(browser, &value);
    value
}
#[cfg(feature = "acquisition")]
fn safe(browser: &Browser, value: &Value) {
    let text = value.to_string();
    for hidden in [
        PRIVATE,
        "PRIVATE_ACQUISITION_CACHE",
        "PRIVATE_ACQUISITION_FAILURE",
        &browser.key,
    ] {
        assert!(
            !text.contains(hidden),
            "private acquisition detail: {value}"
        );
    }
}
#[cfg(feature = "acquisition")]
fn refuse(browser: &Browser, request: &Value) {
    let response = browser.post(request);
    safe(browser, &json!(String::from_utf8_lossy(&response.body)));
    if response.status == 202 {
        let value = browser.terminal(response.json()["id"].as_str().unwrap());
        safe(browser, &value);
        assert_ne!(value["state"], "completed", "{value}");
    } else {
        assert!(
            matches!(response.status, 400 | 403 | 409),
            "{}",
            response.status
        );
    }
}
#[cfg(feature = "acquisition")]
fn operation(value: &Value) -> OperationId {
    let id = &value["acquisition"]["operation_id"];
    serde_json::from_value(json!({
        "service":id["service"].as_str().unwrap().parse::<u64>().unwrap(),
        "sequence":id["sequence"].as_str().unwrap().parse::<u64>().unwrap(),
    }))
    .unwrap()
}

#[test]
fn attached_acquisition_refuses_ungranted_actions_without_local_effects() {
    let fixture = Arc::new(Fixture::new());
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let host = Server::from_adapter(client.restricted(Grants {
            observe: true,
            ..Default::default()
        }))
        .serve(Endpoint::new(fixture.endpoint.clone()).unwrap())
        .await
        .unwrap();
        let test_fixture = Arc::clone(&fixture);
        let exercise = tokio::task::spawn_blocking(move || {
            let mut web = test_fixture.web();
            let browser = web.browser();
            let snapshot = browser.snapshot();
            for name in [
                "acquisition_preview",
                "acquisition_online",
                "acquisition_pull",
                "acquisition_quant",
                "acquisition",
            ] {
                assert_eq!(snapshot["capabilities"][name], false, "{name}");
            }
            for request in [
                preview(selection("fixture/repo", "main"), true),
                preview(selection("fixture/repo", "main"), false),
                pull(selection("fixture/repo", PIN)),
                preview(json!({"kind":"quant","provider":"github","repository":"fixture/repo","revision":"main","tag":"Q4_K_M"}), true),
            ] {
                assert_eq!(browser.post(&request).status, 403);
            }
            test_fixture.local_untouched();
            web.signal();
        })
        .await;
        assert!(
            client
                .operations()
                .list(None, 64)
                .unwrap()
                .entries
                .is_empty()
        );
        assert!(
            tokio::time::timeout(LIMIT, host.shutdown())
                .await
                .unwrap()
                .is_ok()
        );
        assert!(
            tokio::time::timeout(LIMIT, service.shutdown())
                .await
                .unwrap()
                .is_ok()
        );
        exercise.unwrap();
    });
}

#[cfg(feature = "acquisition")]
mod controlled {
    use super::*;
    use std::{
        collections::BTreeMap,
        io::Cursor,
        sync::atomic::{AtomicBool, AtomicUsize},
    };
    use zerogravity::{
        artifacts::{
            acquisition::http::{HttpRequest, HttpResponse, HttpTransport},
            cache::{CacheOptions, CacheStore},
        },
        client::{
            ConfigurationTarget,
            adapter::{AcquisitionContext, ManagementContext},
        },
        service::{OperationKind, OperationState, RetainedValue},
    };

    #[derive(Default)]
    struct Transport {
        metadata: AtomicUsize,
        payload: AtomicUsize,
        cancelled: AtomicUsize,
        unexpected: AtomicUsize,
        released: AtomicBool,
    }
    impl Transport {
        fn wait_payload(&self, count: usize) {
            let deadline = Instant::now() + LIMIT;
            while self.payload.load(Ordering::Acquire) < count {
                assert!(Instant::now() < deadline, "fixture payload was not reached");
                thread::sleep(Duration::from_millis(2));
            }
        }
    }
    impl HttpTransport for Transport {
        fn get(
            &self,
            request: &HttpRequest,
            cancel: &AtomicBool,
        ) -> zerogravity::Result<HttpResponse> {
            let bytes = if let Some(rest) = request
                .url
                .strip_prefix("https://huggingface.co/api/models/fixture/")
            {
                self.metadata.fetch_add(1, Ordering::Relaxed);
                if rest.starts_with("private-error/") {
                    return Err(zerogravity::Error::State(
                        "PRIVATE_ACQUISITION_FAILURE/host/token".into(),
                    ));
                }
                if rest.contains("/revision/") {
                    serde_json::to_vec(&json!({"sha":PIN})).unwrap()
                } else if rest.ends_with(&format!(
                    "/tree/{PIN}?recursive=true&expand=false&limit=1000"
                )) {
                    let mut files = vec![json!({"type":"file","path":"LICENSE","size":3})];
                    if rest.starts_with("browser/") {
                        for path in [
                            "vendor:variant-Q4_K_M.gguf",
                            "variant-Q8_0.gguf",
                            "config.json",
                            "tokenizer.json",
                        ] {
                            files.push(json!({"type":"file","path":path,"size":3}));
                        }
                    }
                    serde_json::to_vec(&files).unwrap()
                } else {
                    self.unexpected.fetch_add(1, Ordering::Relaxed);
                    return Err(zerogravity::Error::State(
                        "unexpected fixture metadata".into(),
                    ));
                }
            } else if let Some(rest) = request.url.strip_prefix("https://huggingface.co/fixture/") {
                if !rest.ends_with(&format!("/resolve/{PIN}/LICENSE")) {
                    self.unexpected.fetch_add(1, Ordering::Relaxed);
                    return Err(zerogravity::Error::State(
                        "unexpected fixture payload".into(),
                    ));
                }
                self.payload.fetch_add(1, Ordering::Release);
                if ["held/", "cancel/", "shutdown/"]
                    .iter()
                    .any(|prefix| rest.starts_with(prefix))
                {
                    let deadline = Instant::now() + Duration::from_secs(30);
                    while !self.released.load(Ordering::Acquire) {
                        if cancel.load(Ordering::Acquire) {
                            self.cancelled.fetch_add(1, Ordering::Release);
                            return Err(zerogravity::Error::State(
                                "controlled acquisition cancelled".into(),
                            ));
                        }
                        if Instant::now() >= deadline {
                            return Err(zerogravity::Error::State(
                                "controlled payload deadline".into(),
                            ));
                        }
                        thread::sleep(Duration::from_millis(2));
                    }
                }
                b"abc".to_vec()
            } else {
                self.unexpected.fetch_add(1, Ordering::Relaxed);
                return Err(zerogravity::Error::State(
                    "undeclared fixture request".into(),
                ));
            };
            Ok(HttpResponse {
                status: 200,
                headers: BTreeMap::new(),
                body: Box::new(Cursor::new(bytes)),
            })
        }
    }
    fn web(fixture: &Fixture) -> Process {
        let binary = std::env::var_os("ZG_ACQUISITION_WEB_BINARY")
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
    fn snapshots(cache: &CacheOptions) -> usize {
        if cache.root.as_ref().unwrap().exists() {
            CacheStore::open_existing(cache.clone())
                .unwrap()
                .list_snapshots()
                .unwrap()
                .len()
        } else {
            0
        }
    }
    fn finished(
        client: &zerogravity::Client,
        id: OperationId,
    ) -> zerogravity::service::OperationSnapshot {
        let deadline = Instant::now() + LIMIT;
        loop {
            let value = client.operations().get(id).unwrap();
            if !matches!(
                value.state,
                OperationState::Queued | OperationState::Running
            ) {
                return value;
            }
            assert!(
                Instant::now() < deadline,
                "original operation did not finish"
            );
            thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn daemon_acquisition_is_explicit_and_offline_preview_keeps_cache_absent() {
        let fixture = Fixture::new();
        let original = std::fs::read(&fixture.config).unwrap();
        let mut daemon = fixture.spawn(
            &fixture.host,
            &[
                "daemon",
                "--endpoint",
                fixture.endpoint.to_str().unwrap(),
                "--config",
                fixture.config.to_str().unwrap(),
                "--offline",
                "--allow",
                "preview_acquisition,private_details",
            ],
        );
        let deadline = Instant::now() + LIMIT;
        while native(&fixture.endpoint).is_err() {
            assert!(
                daemon.child.try_wait().unwrap().is_none(),
                "{}",
                daemon.errors()
            );
            assert!(Instant::now() < deadline, "daemon acquisition readiness");
            thread::sleep(Duration::from_millis(5));
        }
        let mut observer = web(&fixture);
        let browser = observer.browser();
        let snapshot = browser.snapshot();
        assert_eq!(snapshot["capabilities"]["acquisition_preview"], true);
        assert_eq!(snapshot["capabilities"]["acquisition_online"], false);
        assert_eq!(snapshot["capabilities"]["acquisition_pull"], false);
        let outcome = perform(&browser, &preview(selection("fixture/repo", "main"), true));
        assert_eq!(outcome["state"], "completed", "{outcome}");
        assert_eq!(
            outcome["acquisition"]["value"]["kind"],
            "unresolved_offline"
        );
        assert_eq!(
            browser
                .post(&preview(selection("fixture/repo", "main"), false))
                .status,
            403
        );
        assert_eq!(
            browser.post(&pull(selection("fixture/repo", PIN))).status,
            403
        );
        observer.signal();
        daemon.signal();
        assert!(!fixture.endpoint.exists());
        assert!(!fixture.host.join("cache").exists());
        assert_eq!(std::fs::read(&fixture.config).unwrap(), original);
        fixture.local_untouched();

        let refused = Fixture::new();
        let mut daemon = refused.spawn(
            &refused.host,
            &[
                "daemon",
                "--endpoint",
                refused.endpoint.to_str().unwrap(),
                "--offline",
                "--allow",
                "acquire",
            ],
        );
        assert!(!daemon.wait().success());
        assert!(!refused.endpoint.exists());
        assert!(!refused.host.join("cache").exists());
    }

    #[test]
    fn attached_acquisition_preserves_pins_receipts_cache_cancel_and_reconnect() {
        let _staging = ACQUISITION_STAGING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fixture = Arc::new(Fixture::new());
        let configured = std::fs::read(&fixture.config).unwrap();
        let cache = CacheOptions::new(
            Some(fixture.host.join("PRIVATE_ACQUISITION_CACHE")),
            64 * 1024 * 1024,
        );
        let transport = Arc::new(Transport::default());
        let mut acquisition = AcquisitionContext::new(cache.clone());
        acquisition.transport = Some(transport.clone());
        let reactor = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        reactor.block_on(async {
            let service = Service::embedded().await.unwrap();
            let client = service.client();
            let host = Server::from_adapter(client.restricted(Grants {
                observe:true,private_details:true,preview_acquisition:true,online_sources:true,acquire:true,
                ..Default::default()
            }).with_management(ManagementContext {
                configuration:Some(ConfigurationTarget::new(fixture.config.clone(),false).unwrap()),
                cache_root:None,
            }).with_acquisition(acquisition))
                .serve(Endpoint::new(fixture.endpoint.clone()).unwrap()).await.unwrap();
            let test_fixture = Arc::clone(&fixture);
            let test_client = client.clone();
            let test_transport = transport.clone();
            let test_cache = cache.clone();
            let exercise = tokio::task::spawn_blocking(move || {
                let mut observer = web(&test_fixture);
                let browser = observer.browser();
                let initial = browser.snapshot();
                let service_id = initial["service_id"].clone();
                for name in ["acquisition_preview","acquisition_online","acquisition_pull","acquisition_quant"] {
                    assert_eq!(initial["capabilities"][name],true,"{name}");
                }
                for name in ["acquisition","load","invoke","settings","browse_sources"] {
                    assert_eq!(initial["capabilities"][name],false,"{name}");
                }
                let offline = perform(&browser,&preview(selection("fixture/repo","main"),true));
                assert_eq!(offline["state"],"completed");
                assert_eq!(offline["acquisition"]["value"]["kind"],"unresolved_offline");
                assert_eq!(test_transport.metadata.load(Ordering::Relaxed),0);
                assert_eq!(snapshots(&test_cache),0);
                let resolved = perform(&browser,&preview(selection("fixture/repo","main"),false));
                assert_eq!(resolved["state"],"completed","{resolved}");
                assert_eq!(resolved["acquisition"]["kind"],"pull_preview");
                assert_eq!(resolved["acquisition"]["value"]["revision"],PIN);
                assert_eq!(resolved["acquisition"]["value"]["total_bytes"],"3");
                assert_eq!(resolved["acquisition"]["value"]["files"],json!(["LICENSE"]));
                assert_eq!(test_transport.payload.load(Ordering::Relaxed),0);
                assert_eq!(snapshots(&test_cache),0);

                let before = test_client.operations().list(None,64).unwrap().entries.len();
                let valid = pull(selection("fixture/repo",PIN));
                assert_eq!(browser.request("/zg/control/actions",Some(&valid),false,&format!("http://{}",browser.address)).status,401);
                assert_eq!(browser.request("/zg/control/actions",Some(&valid),true,"http://127.0.0.1:1").status,403);
                let mut no_consent = valid.clone();
                no_consent["consent"] = json!(false);
                assert_eq!(browser.post(&no_consent).status,400);
                let mut override_root = valid.clone();
                override_root["request"]["cache_root"] = json!("/tmp/foreign");
                assert_eq!(browser.post(&override_root).status,400);
                let mut many = selection("fixture/repo",PIN);
                many["paths"] = json!(vec!["LICENSE";65]);
                refuse(&browser,&pull(many));
                refuse(&browser,&pull(selection("fixture/repo","main")));
                assert_eq!(test_client.operations().list(None,64).unwrap().entries.len(),before);
                let metadata = test_transport.metadata.load(Ordering::Relaxed);
                refuse(&browser,&pull(selection("deepseek-ai/DeepSeek-V4.1-Flash",PIN)));
                assert_eq!(test_transport.metadata.load(Ordering::Relaxed),metadata);
                assert_eq!(test_transport.payload.load(Ordering::Relaxed),0);
                refuse(&browser,&preview(selection("fixture/private-error","main"),false));
                refuse(&browser,&pull(selection("fixture/repo",&"b".repeat(40))));
                assert_eq!(test_transport.payload.load(Ordering::Relaxed),0);

                // Losing the HTTP receipt never replays the accepted native pull.
                let previous = browser.snapshot()["web_action"].clone();
                browser.lose_receipt(&valid);
                let deadline = Instant::now() + LIMIT;
                let acquired = loop {
                    let snapshot = browser.snapshot();
                    if snapshot["web_action"] != previous {
                        break browser.terminal(snapshot["web_action"].as_str().unwrap());
                    }
                    assert!(Instant::now() < deadline);
                    thread::sleep(Duration::from_millis(2));
                };
                safe(&browser,&acquired);
                assert_eq!(acquired["state"],"completed","{acquired}");
                assert_eq!(acquired["acquisition"]["kind"],"acquired");
                assert_eq!(acquired["acquisition"]["value"]["total_bytes"],"3");
                let id = operation(&acquired);
                assert_eq!(id.service_id().to_string(),service_id.as_str().unwrap());
                let OperationState::Completed(result) = test_client.operations().get(id).unwrap().state else {panic!("original terminal")};
                let RetainedValue::Pulled(source) = result.as_ref().as_ref().unwrap() else {panic!("retained acquired source")};
                assert_eq!(source.cache_options().root,test_cache.root);
                let receipt = source.shared_receipt();
                assert!(Arc::ptr_eq(&receipt,&source.shared_receipt()));
                assert_eq!(receipt.manifest().source().repository(),"fixture/repo");
                assert_eq!(receipt.manifest().source().revision(),PIN);
                assert_eq!(receipt.manifest().total_bytes(),3);
                assert_eq!(acquired["acquisition"]["value"]["snapshot"],source.snapshot());
                let store = CacheStore::open_existing(test_cache.clone()).unwrap();
                let snapshot = store.verify_snapshot(source.snapshot()).unwrap();
                let mut payload = Vec::new();
                snapshot.file("LICENSE").unwrap().read_to_end(&mut payload).unwrap();
                assert_eq!(payload,b"abc");
                drop(snapshot);
                drop(store);
                assert_eq!(test_transport.payload.load(Ordering::Relaxed),1);
                assert_eq!(snapshots(&test_cache),1);
                assert_eq!(test_client.inspect().unwrap().runtime.status.loaded_models,0);

                let cancelled = browser.post(&pull(selection("fixture/cancel",PIN)));
                assert_eq!(cancelled.status,202);
                let cancelled_id = cancelled.json()["id"].as_str().unwrap().to_owned();
                test_transport.wait_payload(2);
                assert_eq!(browser.post(&json!({"kind":"cancel","id":cancelled_id})).status,202);
                let terminal = browser.terminal(&cancelled_id);
                assert_eq!(terminal["cancel_requested"],true);
                assert_ne!(terminal["state"],"completed");
                assert_eq!(test_transport.cancelled.load(Ordering::Acquire),1);
                assert_eq!(snapshots(&test_cache),1);

                let accepted = browser.post(&pull(selection("fixture/held",PIN)));
                assert_eq!(accepted.status,202);
                test_transport.wait_payload(3);
                let held = test_client.operations().list(None,64).unwrap().entries.into_iter()
                    .find(|row| row.kind == OperationKind::Pull && matches!(row.state,OperationState::Queued|OperationState::Running)).unwrap().id;
                observer.signal();
                assert_eq!(test_transport.cancelled.load(Ordering::Acquire),1);
                assert_eq!(native(&test_fixture.endpoint).unwrap().json()["service_id"],service_id);
                let before = test_client.operations().list(None,64).unwrap().entries.iter().map(|row|row.id).collect::<Vec<_>>();
                let mut observer = web(&test_fixture);
                let browser = observer.browser();
                assert_eq!(browser.snapshot()["service_id"],service_id);
                assert_eq!(test_client.operations().list(None,64).unwrap().entries.iter().map(|row|row.id).collect::<Vec<_>>(),before);
                test_transport.released.store(true,Ordering::Release);
                assert!(matches!(finished(&test_client,held).state,OperationState::Completed(value) if value.as_ref().is_ok()));
                assert_eq!(test_transport.payload.load(Ordering::Acquire),3);
                assert_eq!(snapshots(&test_cache),2);
                let OperationState::Completed(again) = test_client.operations().get(id).unwrap().state else {panic!("original result gone")};
                assert!(Arc::ptr_eq(&result,&again));

                if std::env::var_os("ZG_ACQUISITION_BROWSER_SMOKE").is_some() {
                    browser_smoke(&browser,&test_fixture.root,"--attached-acquisition","acquisition-browser-done");
                    assert_eq!(test_transport.payload.load(Ordering::Acquire),4);
                    assert_eq!(snapshots(&test_cache),3);
                }
                test_transport.released.store(false,Ordering::Release);
                let count = test_transport.payload.load(Ordering::Acquire);
                let accepted = browser.post(&pull(selection("fixture/shutdown",PIN)));
                assert_eq!(accepted.status,202);
                test_transport.wait_payload(count+1);
                observer.signal();
                assert_eq!(test_transport.cancelled.load(Ordering::Acquire),1);
                assert_eq!(std::fs::read(&test_fixture.config).unwrap(),configured);
                test_fixture.local_untouched();
            }).await;
            let native_cleanup = tokio::time::timeout(LIMIT,host.shutdown()).await;
            let service_cleanup = tokio::time::timeout(LIMIT,service.shutdown()).await;
            assert!(native_cleanup.unwrap().is_ok());
            assert!(service_cleanup.unwrap().is_ok());
            exercise.unwrap();
            assert_eq!(transport.cancelled.load(Ordering::Acquire),2);
            assert_eq!(transport.unexpected.load(Ordering::Relaxed),0);
            assert!(client.inspect().unwrap().runtime.status.closed);
            assert!(!fixture.endpoint.exists());
        });
    }
}
