//! Portable quant intent over the same lean PTY / original native owner boundary as Files.
use super::*;
use serde_json::json;
use std::{io::Cursor, sync::Mutex};
use zerogravity::artifacts::acquisition::http::{HttpRequest, HttpResponse, HttpTransport};

const REPO: &str = "fixture/tui-quant";
// Sorted as in the original resolved plan and cache manifest. Bodies are just path strings.
const FILES: [&str; 4] = [
    "q/config.json",
    "q/tiny-Q4_K_M-00001-of-00002.gguf",
    "q/tiny-Q4_K_M-00002-of-00002.gguf",
    "q/tokenizer.json",
];
const DECOYS: [&str; 2] = ["q/tiny-Q8_0.gguf", "other/tiny-Q4_K_M.gguf"];

#[derive(Default)]
struct QuantHub(Mutex<Vec<String>>);
impl HttpTransport for QuantHub {
    fn get(
        &self,
        req: &HttpRequest,
        _: &std::sync::atomic::AtomicBool,
    ) -> zerogravity::Result<HttpResponse> {
        self.0.lock().unwrap().push(req.url.clone());
        let [floating, tree]: [String; 2] = metadata(REPO, "main").try_into().unwrap();
        let body = if req.url == floating || req.url == metadata(REPO, PIN)[0] {
            serde_json::to_vec(&json!({"sha": PIN})).unwrap()
        } else if req.url == tree {
            let entries: Vec<_> = FILES
                .into_iter()
                .chain(DECOYS)
                .map(|path| json!({"type":"file", "path":path, "size":path.len()}))
                .collect();
            serde_json::to_vec(&entries).unwrap()
        } else if let Some(path) = req
            .url
            .strip_prefix(&format!("https://huggingface.co/{REPO}/resolve/{PIN}/"))
            && FILES.contains(&path)
        {
            path.as_bytes().to_vec()
        } else {
            return Err(zerogravity::Error::Unsupported(
                "undeclared quant fixture GET".into(),
            ));
        };
        Ok(HttpResponse {
            status: 200,
            headers: [("content-length".into(), body.len().to_string())].into(),
            body: Box::new(Cursor::new(body)),
        })
    }
}

#[test]
fn attached_quant_previews_exact_closure_and_requires_consent_before_publication() {
    let _staging = ACQUISITION_STAGING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = Arc::new(Fixture::new());
    fixture.poison_local_cache();
    let hub = Arc::new(QuantHub::default());
    let root = fixture.root.join("PRIVATE_QUANT_CACHE");
    let cache = CacheOptions::new(Some(root), 64 * 1024 * 1024);
    let mut context = AcquisitionContext::new(cache.clone());
    context.transport = Some(hub.clone());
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
                private_details: true,
                online_sources: true,
                preview_acquisition: true,
                acquire: true,
                manage_models: true,
                run: true,
                ..Default::default()
            })
            .with_acquisition(context);
        let id = adapter.service_id();
        let host = Server::from_adapter(adapter)
            .serve(Endpoint::new(fixture.endpoint.clone()).unwrap())
            .await
            .unwrap();
        let test_fixture = fixture.clone();
        let exercise =
            tokio::task::spawn_blocking(move || run_pty(&test_fixture, &client, id, &hub, cache))
                .await;
        tokio::time::timeout(LIMIT, host.shutdown())
            .await
            .unwrap()
            .unwrap();
        tokio::time::timeout(LIMIT, service.shutdown())
            .await
            .unwrap()
            .unwrap();
        exercise.unwrap();
    });
}

fn run_pty(
    fixture: &Fixture,
    client: &zerogravity::Client,
    id: u64,
    hub: &QuantHub,
    cache: CacheOptions,
) {
    let root = cache.root.as_ref().unwrap();
    let expected = fixture.root.join("quant-expected.json");
    let quant = AcquisitionRequest::Quant {
        provider: AcquisitionProvider::HuggingFace,
        repository: REPO.into(),
        revision: "main".into(),
        tag: "Q4_K_M".into(),
        subfolder: Some("q".into()),
    };
    let expectation = json!({
        "scenario": "acquisition", "quant": draft(&quant), "repository": REPO,
        "service_id": id.to_string(), "pin": PIN, "files": FILES, "decoys": DECOYS,
        "log_file": fixture.root.join("quant-tui.jsonl"), "private": [fixture.client, root],
    });
    std::fs::write(&expected, serde_json::to_vec(&expectation).unwrap()).unwrap();
    let mut driver = fixture.transfer_driver_at(&fixture.endpoint, id, &expected);
    let previews = [OperationKind::PullPreview; 2];
    let main = metadata(REPO, "main");
    driver.step("quant_missing", Duration::from_secs(30));
    let refused = history(client, &previews[..1]);
    assert!(
        matches!(&refused[0].state, OperationState::Completed(v) if v.as_ref().as_ref().is_err_and(|err| err.to_string().contains("quant is absent")))
    );
    assert_eq!(*hub.0.lock().unwrap(), main);
    assert!(!root.exists());
    driver.proceed();
    driver.step("quant_before_consent", LIMIT);
    let preview = history(client, &previews);
    let OperationState::Completed(v) = &preview[1].state else {
        panic!("unfinished preview")
    };
    let RetainedValue::PullPreview(v) = v.as_ref().as_ref().unwrap() else {
        panic!("not a preview")
    };
    let PullPreview::Resolved {
        revision,
        files,
        total_bytes,
        ..
    } = v.as_ref()
    else {
        panic!("unresolved")
    };
    assert_eq!(revision, PIN);
    assert_eq!(files.as_slice(), FILES);
    assert_eq!(
        *total_bytes,
        Some(FILES.iter().map(|p| p.len() as u64).sum())
    );
    let metadata_only = [main.clone(), main].concat();
    assert_eq!(*hub.0.lock().unwrap(), metadata_only);
    assert!(!root.exists(), "review created a cache before consent");
    driver.proceed();
    driver.step("quant_published", LIMIT);
    driver.finish();
    let rows = history(client, &[previews[0], previews[1], OperationKind::Pull]);
    let OperationState::Completed(v) = &rows[2].state else {
        panic!("unfinished pull")
    };
    let RetainedValue::Pulled(source) = v.as_ref().as_ref().unwrap() else {
        panic!("no original receipt")
    };
    let store = CacheStore::open_existing(cache).unwrap();
    assert_eq!(store.list_snapshots().unwrap(), [source.snapshot()]);
    let snapshot = store.verify_snapshot(source.snapshot()).unwrap();
    let manifest = snapshot.manifest();
    assert_eq!(manifest.source().provider(), "huggingface");
    assert_eq!(manifest.source().repository(), REPO);
    assert_eq!(manifest.source().revision(), PIN);
    assert_eq!(
        manifest
            .entries()
            .iter()
            .map(|e| e.path())
            .collect::<Vec<_>>(),
        FILES
    );
    for path in FILES {
        let mut body = Vec::new();
        snapshot.file(path).unwrap().read_to_end(&mut body).unwrap();
        assert_eq!(body, path.as_bytes());
    }
    let calls = hub.0.lock().unwrap();
    let metadata = [metadata_only, metadata(REPO, PIN)].concat();
    assert_eq!(calls[..metadata.len()], metadata);
    let mut payloads = calls[metadata.len()..].to_vec();
    payloads.sort();
    assert_eq!(
        payloads,
        FILES.map(|p| format!("https://huggingface.co/{REPO}/resolve/{PIN}/{p}"))
    );
    assert_eq!(client.inspect().unwrap().runtime.status.loaded_models, 0);
    fixture.local_untouched();
}
