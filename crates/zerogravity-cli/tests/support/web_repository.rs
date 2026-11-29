//! Metadata-only repository observation through actual attached Web/native IO.
use super::*;
use std::{
    collections::BTreeMap,
    io::Cursor,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize},
    },
};
use zerogravity::{
    Service,
    artifacts::{
        acquisition::http::{HttpRequest, HttpResponse, HttpTransport},
        cache::CacheOptions,
    },
    client::{
        ConfigurationTarget, ControlClient,
        adapter::{
            AcquisitionContext, Grants, ManagementContext, ManagementOutcome, TaskOperationState,
        },
    },
    native::{Endpoint, Server},
    service::{OperationKind, OperationState, RetainedValue},
};

const PIN: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const TREE: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const FAILURE: &str = "PRIVATE_REPOSITORY_FAILURE_WITH_HOST_PATH";

#[derive(Default)]
struct Metadata {
    calls: Mutex<Vec<String>>,
    unexpected: AtomicUsize,
    entered: AtomicUsize,
    cancelled: AtomicUsize,
    released: AtomicBool,
}
impl Metadata {
    fn count(&self) -> usize {
        self.calls.lock().unwrap().len()
    }
    fn wait_entered(&self, count: usize) {
        let deadline = Instant::now() + LIMIT;
        while self.entered.load(Ordering::Acquire) < count {
            assert!(
                Instant::now() < deadline,
                "repository metadata gate not reached"
            );
            thread::sleep(Duration::from_millis(2));
        }
    }
    fn hold(&self, cancel: &AtomicBool) -> zerogravity::Result<()> {
        self.entered.fetch_add(1, Ordering::Release);
        let deadline = Instant::now() + LIMIT;
        while !self.released.load(Ordering::Acquire) {
            if cancel.load(Ordering::Acquire) {
                self.cancelled.fetch_add(1, Ordering::Release);
                return Err(zerogravity::Error::State("repository cancelled".into()));
            }
            if Instant::now() >= deadline {
                return Err(zerogravity::Error::State(
                    "fixture metadata gate deadline".into(),
                ));
            }
            thread::sleep(Duration::from_millis(2));
        }
        Ok(())
    }
}
impl HttpTransport for Metadata {
    fn get(&self, request: &HttpRequest, cancel: &AtomicBool) -> zerogravity::Result<HttpResponse> {
        self.calls.lock().unwrap().push(request.url.clone());
        let value = if let Some(rest) = request
            .url
            .strip_prefix("https://huggingface.co/api/models/")
        {
            if let Some((repository, _revision)) = rest.split_once("/revision/") {
                if repository == "fixture/private-error" {
                    return Err(zerogravity::Error::State(format!(
                        "{FAILURE}/private/host/token"
                    )));
                }
                if repository == "fixture/blocked" {
                    self.hold(cancel)?;
                }
                json!({"sha":PIN})
            } else if let Some((repository, tree)) = rest.split_once("/tree/") {
                assert_eq!(
                    tree,
                    format!("{PIN}?recursive=true&expand=false&limit=1000")
                );
                match repository {
                    "fixture/many" => json!(
                        (0..70)
                            .map(|i| json!({
                                "type":"file","path":format!("metadata-{i:03}.txt"),"size":0
                            }))
                            .collect::<Vec<_>>()
                    ),
                    "fixture/oversize" => json!((0..1500).map(|i| json!({
                        "type":"file","path":format!("{}-{i:04}.txt","x".repeat(200)),"size":0
                    })).collect::<Vec<_>>()),
                    "fixture/unsafe" => {
                        json!([{"type":"file","path":"../PRIVATE_HOST_FILE","size":1}])
                    }
                    _ => json!([
                        {"type":"file","path":"config.json","size":2},
                        {"type":"file","path":"model.safetensors","size":9007199254741001_u64},
                        {"type":"file","path":"tokenizer.json"},
                        {"type":"file","path":"notes/模型 card.txt","size":0}
                    ]),
                }
            } else {
                self.unexpected.fetch_add(1, Ordering::Relaxed);
                return Err(zerogravity::Error::State(
                    "unexpected HF fixture request".into(),
                ));
            }
        } else if let Some(rest) = request
            .url
            .strip_prefix("https://api.github.com/repos/fixture/repository")
        {
            match rest {
                "" => json!({"default_branch":"main"}),
                "/commits/main" => json!({"sha":PIN,"commit":{"tree":{"sha":TREE}}}),
                path if path == format!("/git/trees/{TREE}?recursive=1") => json!({
                    "sha":TREE,"truncated":false,"tree":[
                        {"type":"blob","mode":"100644","path":"LICENSE","sha":PIN,"size":0},
                        {"type":"blob","mode":"100644","path":"model.gguf","sha":PIN,"size":4096},
                        {"type":"blob","mode":"120000","path":"ignored-link","sha":PIN,"size":12}
                    ]
                }),
                _ => {
                    self.unexpected.fetch_add(1, Ordering::Relaxed);
                    return Err(zerogravity::Error::State(
                        "unexpected GitHub fixture request".into(),
                    ));
                }
            }
        } else {
            self.unexpected.fetch_add(1, Ordering::Relaxed);
            return Err(zerogravity::Error::State(
                "payload or undeclared fixture request".into(),
            ));
        };
        Ok(HttpResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: Box::new(Cursor::new(serde_json::to_vec(&value).unwrap())),
        })
    }
    fn head(&self, _: &HttpRequest, _: &AtomicBool) -> zerogravity::Result<HttpResponse> {
        self.unexpected.fetch_add(1, Ordering::Relaxed);
        Err(zerogravity::Error::State(
            "repository inspection cannot probe payloads".into(),
        ))
    }
}

#[test]
fn attached_repository_inspection_retains_pinned_metadata_without_payload_effects() {
    let _staging = ACQUISITION_STAGING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = Arc::new(Fixture::new());
    let configured = std::fs::read(&fixture.config).unwrap();
    let cache = fixture.host.join("PRIVATE_UNUSED_CACHE");
    let transport = Arc::new(Metadata::default());
    let mut acquisition =
        AcquisitionContext::new(CacheOptions::new(Some(cache.clone()), 64 * 1024 * 1024));
    acquisition.transport = Some(transport.clone());
    let target = ConfigurationTarget::new(fixture.config.clone(), false).unwrap();
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();
        let host = Server::from_adapter(client.restricted(Grants {
            observe: true, manage_sources: true, online_sources: true, private_details: true,
            ..Default::default()
        }).with_management(ManagementContext {
            configuration: Some(target), cache_root: None,
        }).with_acquisition(acquisition)).serve(endpoint.clone()).await.unwrap();
        let test_fixture = fixture.clone();
        let test_client = client.clone();
        let metadata = transport.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let mut web = test_fixture.web();
            let browser = web.browser();
            let snapshot = browser.snapshot();
            assert_eq!(snapshot["capabilities"]["source_repository"], true);
            assert_eq!(snapshot["capabilities"]["acquisition"], false);
            assert_eq!(snapshot["capabilities"]["cache"], false);
            let safe = |value: &Value| {
                let text = value.to_string();
                for private in [PRIVATE, FAILURE, "PRIVATE_HOST_FILE", "PRIVATE_UNUSED_CACHE",
                    test_fixture.config.to_str().unwrap(), test_fixture.client.to_str().unwrap()] {
                    assert!(!text.contains(private), "private repository detail in browser: {value}");
                }
            };
            let request = |locator: &str| json!({"kind":"repository","locator":locator});
            let perform = |locator: &str| {
                let before = test_client.operations().list(None, 64).unwrap().entries.len();
                let accepted = browser.post(&request(locator));
                assert_eq!(accepted.status, 202, "{locator}: {:?}", accepted.body);
                let result = browser.terminal(accepted.json()["id"].as_str().unwrap());
                safe(&result);
                let after = test_client.operations().list(None, 64).unwrap().entries;
                assert_eq!(after.len(), before + 1, "inspection did not retain exactly one operation");
                assert!(after.iter().all(|entry| entry.kind == OperationKind::Repository));
                result
            };
            assert_eq!(browser.get("/zg/control/inventory/models").status, 200);
            assert_eq!(metadata.count(), 0, "cold inventory inspected a repository");
            assert!(test_client.operations().list(None, 64).unwrap().entries.is_empty());
            assert_eq!(browser.request("/zg/control/actions", Some(&request("hf:fixture/model")), false,
                &format!("http://{}", browser.address)).status, 401);
            assert_eq!(browser.request("/zg/control/actions", Some(&request("hf:fixture/model")), true,
                "http://127.0.0.1:1").status, 403);
            for locator in [
                "/private/host/file", "file:///private/host/file",
                "https://example.invalid/model.gguf",
                "https://user:secret@huggingface.co/fixture/model",
                "https://huggingface.co/fixture/model/resolve/main/model.gguf",
                "hf:fixture/model@../private", "hf:fixture/model?token=PRIVATE",
                "gh:fixture/repository#fragment", "hf:fixture/model\n",
            ] {
                assert_eq!(browser.post(&request(locator)).status, 400, "{locator}");
            }
            assert_eq!(metadata.count(), 0);
            assert!(test_client.operations().list(None, 64).unwrap().entries.is_empty());

            let result = perform("https://huggingface.co/fixture/model");
            assert_eq!(result["state"], "completed", "{result}");
            let repository = &result["discovery"]["result"];
            assert_eq!(result["discovery"]["kind"], "repository");
            assert_eq!(repository["locator"], format!("hf:fixture/model@{PIN}"));
            assert_eq!(repository["payload_hold"], false);
            let files = repository["files"].as_array().unwrap();
            assert_eq!(files.len(), 4);
            let file = |path| files.iter().find(|file| file["path"] == path).unwrap();
            assert_eq!(file("model.safetensors")["bytes"], "9007199254741001");
            assert_eq!(file("model.safetensors")["role"], "weights");
            assert!(file("tokenizer.json")["bytes"].is_null());
            assert_eq!(file("notes/模型 card.txt")["bytes"], "0");
            assert_eq!(metadata.count(), 2, "inspection performed more than pin and tree GETs");

            let pinned = perform(&format!("hf:fixture/model@{}", PIN.to_uppercase()));
            assert_eq!(pinned["state"], "completed", "{pinned}");
            assert_eq!(pinned["discovery"]["result"]["locator"], repository["locator"]);
            let branch = perform("hf:fixture/model@release");
            assert_eq!(branch["state"], "completed", "{branch}");
            assert_eq!(branch["discovery"]["result"]["locator"], repository["locator"]);
            let mismatched = perform(&format!("hf:fixture/model@{TREE}"));
            assert_eq!(mismatched["state"], "failed", "{mismatched}");
            assert!(mismatched["discovery"].is_null());
            let many = perform("hf:fixture/many");
            assert_eq!(many["state"], "completed", "{many}");
            assert_eq!(many["discovery"]["result"]["files"].as_array().unwrap().len(), 70);

            let github = perform("gh:fixture/repository");
            assert_eq!(github["state"], "completed", "{github}");
            assert_eq!(github["discovery"]["result"]["locator"], format!("gh:fixture/repository@{PIN}"));
            let files = github["discovery"]["result"]["files"].as_array().unwrap();
            assert_eq!(files.len(), 2, "nonregular GitHub entry escaped original resolver");
            assert!(files.iter().any(|file| file["path"] == "LICENSE" && file["bytes"] == "0"));
            let held = zerogravity::targets::MODEL_TARGETS.iter()
                .find(|target| target.payload_hold && target.repository.is_some()).unwrap();
            let held = perform(&format!("hf:{}", held.repository.unwrap()));
            assert_eq!(held["state"], "completed", "{held}");
            assert_eq!(held["discovery"]["result"]["payload_hold"], true);
            assert!(held["discovery"]["result"]["curated"].is_string());

            for locator in ["hf:fixture/private-error", "hf:fixture/unsafe", "hf:fixture/oversize"] {
                let failed = perform(locator);
                assert_eq!(failed["state"], "failed", "{failed}");
                assert!(failed["discovery"].is_null());
            }
            assert!(test_client.operations().list(None, 64).unwrap().entries.iter().any(|entry|
                matches!(&entry.state, OperationState::Completed(value) if matches!(
                    value.as_ref(), Ok(RetainedValue::Repository(repository)) if repository.files.len() == 1500
                ))), "oversized projection truncated or replaced the original native result");
            let logs = browser.get("/zg/control/inventory/logs");
            assert_eq!(logs.status, 200);
            safe(&logs.json());

            let before = test_client.operations().list(None, 64).unwrap().entries;
            let calls = metadata.count();
            browser.lose_receipt(&request("hf:fixture/model"));
            let receipt = browser.snapshot()["web_action"].as_str().unwrap().to_owned();
            let recovered = browser.terminal(&receipt);
            if recovered["state"] != "completed" {
                let current = test_client.operations().list(None, 64).unwrap().entries;
                let admitted = current.iter().filter(|row| !before.iter().any(|old| old.id == row.id)).collect::<Vec<_>>();
                panic!("repository receipt recovery: {recovered}; original new operations: {admitted:?}");
            }
            safe(&recovered);
            assert_eq!(metadata.count(), calls + 2);
            assert_eq!(test_client.operations().list(None, 64).unwrap().entries.len(), before.len() + 1);

            let accepted = browser.post(&request("hf:fixture/blocked"));
            assert_eq!(accepted.status, 202);
            let receipt = accepted.json()["id"].as_str().unwrap().to_owned();
            metadata.wait_entered(1);
            let cancelled = test_client.operations().list(None, 64).unwrap().entries.into_iter()
                .find(|entry| matches!(entry.state, OperationState::Running)).unwrap().id;
            assert_eq!(browser.post(&json!({"kind":"cancel","id":receipt})).status, 202);
            let result = browser.terminal(&receipt);
            assert_eq!(result["state"], "failed", "{result}");
            assert_eq!(result["cancel_requested"], true);
            safe(&result);
            assert_eq!(metadata.cancelled.load(Ordering::Acquire), 1);
            assert!(test_client.operations().get(cancelled).unwrap().cancellation_requested);

            let accepted = browser.post(&request("hf:fixture/blocked"));
            assert_eq!(accepted.status, 202);
            metadata.wait_entered(2);
            let original = test_client.operations().list(None, 64).unwrap().entries.into_iter()
                .find(|entry| matches!(entry.state, OperationState::Running)).unwrap().id;
            web.signal();
            assert!(!web.errors().contains(FAILURE));
            assert_eq!(native(&test_fixture.endpoint).unwrap().status, 200);
            let observed = test_client.operations().get(original).unwrap();
            assert!(matches!(observed.state, OperationState::Running));
            assert!(!observed.cancellation_requested, "Web shutdown cancelled foreign metadata work");
            assert_eq!(metadata.cancelled.load(Ordering::Acquire), 1);
            metadata.released.store(true, Ordering::Release);
            let deadline = Instant::now() + LIMIT;
            loop {
                let observed = test_client.operations().get(original).unwrap();
                if let OperationState::Completed(value) = observed.state {
                    assert!(matches!(value.as_ref(), Ok(RetainedValue::Repository(repository))
                        if repository.locator == format!("hf:fixture/blocked@{PIN}")));
                    break;
                }
                assert!(Instant::now() < deadline);
                thread::sleep(Duration::from_millis(2));
            }
            let ids: Vec<_> = test_client.operations().list(None, 64).unwrap().entries.into_iter().map(|entry| entry.id).collect();
            let calls = metadata.count();
            let mut reconnected = test_fixture.web();
            let browser = reconnected.browser();
            assert_eq!(browser.snapshot()["service_id"], snapshot["service_id"]);
            assert_eq!(browser.get("/zg/control/inventory/models").status, 200);
            assert_eq!(test_client.operations().list(None, 64).unwrap().entries.into_iter().map(|entry| entry.id).collect::<Vec<_>>(), ids);
            assert_eq!(metadata.count(), calls, "reconnect replayed repository inspection");
            assert_eq!(metadata.unexpected.load(Ordering::Relaxed), 0, "inspection requested payload IO");
            assert_eq!(test_client.inspect().unwrap().runtime.status.loaded_models, 0);
            assert_eq!(std::fs::read(&test_fixture.config).unwrap(), configured);
            assert!(!cache.exists(), "repository metadata created a cache");
            test_fixture.local_untouched();
            reconnected.signal();
            original
        }).await;
        transport.released.store(true, Ordering::Release);
        let reconnected = ControlClient::connect(&endpoint).await.unwrap();
        if let Ok(original) = &exercise {
            assert!(matches!(reconnected.operation(*original).await.unwrap().state,
                TaskOperationState::ManagementSucceeded(ManagementOutcome::Repository(repository))
                    if repository.locator == format!("hf:fixture/blocked@{PIN}") && repository.files.len() == 4));
        }
        drop(reconnected);
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        drop(client);
        let service_cleanup = tokio::time::timeout(LIMIT, service.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok(), "native host cleanup failed");
        assert!(service_cleanup.unwrap().is_ok(), "original Service cleanup failed");
        exercise.unwrap();
    });
}
