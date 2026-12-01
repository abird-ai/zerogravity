//! Controlled provider bytes through the native HTTP boundary; no external access.
use super::*;
use std::{
    collections::BTreeMap,
    io::{Cursor, Read},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};
use zerogravity::{
    artifacts::{
        acquisition::http::{HttpRequest, HttpResponse, HttpTransport},
        cache::{CacheOptions, CacheStore},
    },
    client::adapter::{AcquisitionContext, AcquisitionPreview},
    service::{OperationState, RetainedValue},
};

const PIN: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const QUANT_FILES: [&str; 3] = [
    "pack/config.json",
    "pack/model-Q4_K_M.gguf",
    "pack/tokenizer.json",
];
// Scenarios share the bounded process-wide artifact-transfer-staging pool.
static TRANSFER_SCOPE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct Fixture {
    root: PathBuf,
    transport: Arc<Transport>,
}
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "zg-mcp-acquisition-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        assert!(!root.exists());
        Self {
            root,
            transport: Arc::new(Transport::default()),
        }
    }
    fn cache(&self) -> CacheOptions {
        CacheOptions::new(Some(self.root.clone()), 64 * 1024 * 1024)
    }
    fn context(&self) -> AcquisitionContext {
        let mut context = AcquisitionContext::new(self.cache());
        context.transport = Some(self.transport.clone());
        context
    }
    fn snapshots(&self) -> usize {
        if self.root.exists() {
            CacheStore::open_existing(self.cache())
                .unwrap()
                .list_snapshots()
                .unwrap()
                .len()
        } else {
            0
        }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if self.root.exists() {
            std::fs::remove_dir_all(&self.root).unwrap();
        }
    }
}

#[derive(Default)]
struct Transport {
    metadata: AtomicUsize,
    payload: AtomicUsize,
    released: AtomicBool,
    cancelled: AtomicUsize,
}
impl HttpTransport for Transport {
    fn get(&self, request: &HttpRequest, cancel: &AtomicBool) -> zerogravity::Result<HttpResponse> {
        let bytes = if request
            .url
            .starts_with("https://huggingface.co/api/models/fixture/")
            && request.url.contains("/revision/")
        {
            self.metadata.fetch_add(1, Ordering::Relaxed);
            serde_json::to_vec(&json!({"sha": PIN})).unwrap()
        } else if request
            .url
            .starts_with("https://huggingface.co/api/models/fixture/")
            && request.url.ends_with(&format!(
                "/tree/{PIN}?recursive=true&expand=false&limit=1000"
            ))
        {
            self.metadata.fetch_add(1, Ordering::Relaxed);
            let tree = if request.url.contains("/fixture/quant/") {
                json!(
                    QUANT_FILES
                        .into_iter()
                        .chain(["other-Q4_K_M.gguf", "pack/model-Q8_0.gguf"])
                        .map(|path| json!({"type":"file", "path":path, "size":3}))
                        .collect::<Vec<_>>()
                )
            } else {
                json!([{"type":"file", "path":"LICENSE", "size":3}])
            };
            serde_json::to_vec(&tree).unwrap()
        } else if let Some(path) = request.url.strip_prefix(&format!(
            "https://huggingface.co/fixture/quant/resolve/{PIN}/"
        )) {
            self.payload.fetch_add(1, Ordering::Release);
            match path {
                "pack/config.json" => b"cfg".to_vec(),
                "pack/model-Q4_K_M.gguf" => b"mdl".to_vec(),
                "pack/tokenizer.json" => b"tok".to_vec(),
                _ => panic!("unexpected quant payload: {path}"),
            }
        } else if request.url.starts_with("https://huggingface.co/fixture/")
            && request.url.ends_with(&format!("/resolve/{PIN}/LICENSE"))
        {
            self.payload.fetch_add(1, Ordering::Release);
            let deadline = std::time::Instant::now() + Duration::from_secs(15);
            while !self.released.load(Ordering::Acquire) {
                if cancel.load(Ordering::Acquire) {
                    self.cancelled.fetch_add(1, Ordering::Release);
                    return Err(zerogravity::Error::State("acquisition canceled".into()));
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "fixture payload gate deadline"
                );
                std::thread::park_timeout(Duration::from_millis(1));
            }
            b"abc".to_vec()
        } else {
            panic!("unexpected fixture request: {}", request.url);
        };
        Ok(HttpResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: Box::new(Cursor::new(bytes)),
        })
    }
}

fn grants() -> Grants {
    Grants {
        observe: true,
        private_details: true,
        preview_acquisition: true,
        online_sources: true,
        acquire: true,
        manage_models: true,
        ..Default::default()
    }
}
fn request(repository: &str, revision: &str) -> Value {
    json!({
        "kind":"files", "provider":"hugging_face", "repository":repository,
        "revision":revision, "paths":["LICENSE"], "subfolder":null
    })
}
async fn acquisition(remote: &Remote, kind: &str, request: Value, permitted: bool) -> Value {
    let mut command = json!({"kind":kind, "request":request});
    command[if kind == "preview_pull" {
        "offline"
    } else {
        "consent"
    }] = permitted.into();
    success(
        remote,
        "command",
        json!({"kind":"management", "command":command}),
    )
    .await
}
async fn wait_payload(transport: &Transport, count: usize) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while transport.payload.load(Ordering::Acquire) < count {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("native transfer reached payload boundary");
}
async fn refused(remote: &Remote, command: Value) {
    let result = call(
        remote,
        "command",
        json!({"kind":"management", "command":command}),
    )
    .await;
    assert_eq!(result.is_error, Some(true), "{result:?}");
}

#[tokio::test]
async fn sdk_mcp_acquisition_preview_explicit_pull_reconnect_and_original_receipt() {
    let _transfer_scope = TRANSFER_SCOPE.lock().await;
    let fixture = Fixture::new();
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let adapter = client
        .restricted(grants())
        .with_acquisition(fixture.context());
    let (remote, host) = connect(Server::from_adapter(adapter.clone())).await;
    let schema = serde_json::to_value(remote.list_tools(None).await.unwrap()).unwrap();
    assert!(schema.to_string().contains("preview_pull"));
    assert!(schema.to_string().contains("load_acquired"));

    let selected = request("fixture/repo", PIN);
    let offline = acquisition(&remote, "preview_pull", selected.clone(), true).await;
    assert!(matches!(
        terminal(&remote, offline["value"].clone()).await,
        TaskOperationState::ManagementSucceeded(ManagementOutcome::PullPreview(
            AcquisitionPreview::UnresolvedOffline
        ))
    ));
    assert_eq!(fixture.transport.metadata.load(Ordering::Relaxed), 0);
    assert_eq!(fixture.snapshots(), 0);
    let preview = acquisition(
        &remote,
        "preview_pull",
        request("fixture/repo", "main"),
        false,
    )
    .await;
    let preview_state = terminal(&remote, preview["value"].clone()).await;
    let TaskOperationState::ManagementSucceeded(ManagementOutcome::PullPreview(
        AcquisitionPreview::Resolved {
            revision,
            total_bytes,
            file_count,
            files,
            ..
        },
    )) = preview_state
    else {
        panic!("native metadata-only resolved preview: {preview_state:?}");
    };
    assert_eq!(revision, PIN);
    assert_eq!(total_bytes, Some(3));
    assert_eq!(file_count, 1);
    assert_eq!(files, Some(vec!["LICENSE".into()]));
    assert_eq!(fixture.transport.metadata.load(Ordering::Relaxed), 2);
    assert_eq!(fixture.transport.payload.load(Ordering::Relaxed), 0);
    assert_eq!(
        fixture.snapshots(),
        0,
        "preview never publishes cache bytes"
    );

    refused(
        &remote,
        json!({"kind":"pull", "request":selected, "consent":false}),
    )
    .await;
    refused(
        &remote,
        json!({"kind":"pull", "request":request("fixture/repo", "main"), "consent":true}),
    )
    .await;
    let mut excessive = request("fixture/repo", PIN);
    excessive["paths"] = json!(vec!["LICENSE"; 65]);
    refused(
        &remote,
        json!({"kind":"pull", "request":excessive, "consent":true}),
    )
    .await;
    let held = acquisition(
        &remote,
        "pull",
        request("deepseek-ai/DeepSeek-V4.1-Flash", PIN),
        true,
    )
    .await;
    assert!(matches!(
        terminal(&remote, held["value"].clone()).await,
        TaskOperationState::Failed(_)
    ));
    assert_eq!(fixture.transport.metadata.load(Ordering::Relaxed), 2);
    assert_eq!(fixture.transport.payload.load(Ordering::Relaxed), 0);

    let observer = client
        .restricted(Grants {
            observe: true,
            preview_acquisition: true,
            ..Default::default()
        })
        .with_acquisition(fixture.context());
    let (limited, limited_host) = connect(Server::from_adapter(observer)).await;
    let limited_tools = serde_json::to_value(limited.list_tools(None).await.unwrap())
        .unwrap()
        .to_string();
    assert!(limited_tools.contains("preview_pull"));
    assert!(!limited_tools.contains("\"pull\""));
    refused(
        &limited,
        json!({"kind":"pull", "request":request("fixture/repo", PIN), "consent":true}),
    )
    .await;
    refused(
        &limited,
        json!({"kind":"preview_pull", "request":request("fixture/repo", PIN), "offline":false}),
    )
    .await;
    limited.cancel().await.unwrap();
    limited_host.waiting().await.unwrap();

    let accepted = acquisition(&remote, "pull", request("fixture/repo", PIN), true).await;
    let id = accepted["value"].clone();
    wait_payload(&fixture.transport, 1).await;
    remote.cancel().await.unwrap();
    tokio::time::timeout(Duration::from_secs(10), host.waiting())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(fixture.transport.cancelled.load(Ordering::Acquire), 0);
    assert!(!client.inspect().unwrap().runtime.status.closed);
    assert_eq!(fixture.snapshots(), 0);

    let (remote, host) = connect(Server::from_adapter(adapter)).await;
    let pending = success(&remote, "query", json!({"kind":"operation", "id":id})).await;
    let pending: zerogravity::client::adapter::TaskOperation =
        serde_json::from_value(native(pending["value"].clone())).unwrap();
    assert!(matches!(
        pending.state,
        TaskOperationState::Queued | TaskOperationState::Running
    ));
    fixture.transport.released.store(true, Ordering::Release);
    assert!(matches!(
        terminal(&remote, id.clone()).await,
        TaskOperationState::ManagementSucceeded(ManagementOutcome::Acquired(_))
    ));
    assert_eq!(fixture.transport.payload.load(Ordering::Relaxed), 1);
    assert_eq!(fixture.snapshots(), 1);
    assert_eq!(
        client.runtime().control().download().unwrap().status,
        zerogravity::control::DownloadStatus::Durable
    );

    let native_id = serde_json::from_value(native(id.clone())).unwrap();
    let OperationState::Completed(result) = client.operations().get(native_id).unwrap().state
    else {
        panic!("native acquisition terminal");
    };
    let RetainedValue::Pulled(acquired) = result.as_ref().as_ref().unwrap() else {
        panic!("original native acquired source retained");
    };
    assert_eq!(acquired.cache_options().root.as_ref(), Some(&fixture.root));
    let redacted = client
        .restricted(Grants {
            observe: true,
            acquire: true,
            ..Default::default()
        })
        .query(Query::Operation { id: native_id })
        .unwrap();
    let redacted = serde_json::to_value(redacted).unwrap().to_string();
    assert!(!redacted.contains("fixture/repo"));
    assert!(!redacted.contains("LICENSE"));
    assert!(redacted.contains(acquired.snapshot()));
    let receipt = acquired.shared_receipt();
    assert!(Arc::ptr_eq(&receipt, &acquired.shared_receipt()));
    assert_eq!(receipt.manifest().source().provider(), "huggingface");
    assert_eq!(receipt.manifest().source().repository(), "fixture/repo");
    assert_eq!(receipt.manifest().source().revision(), PIN);
    assert_eq!(receipt.manifest().total_bytes(), 3);
    assert_eq!(receipt.files().len(), 1);
    assert_eq!(receipt.files()[0].path(), "LICENSE");
    let cache = CacheStore::open_existing(fixture.cache()).unwrap();
    let snapshot = cache.verify_snapshot(acquired.snapshot()).unwrap();
    assert_eq!(snapshot.manifest().source(), receipt.manifest().source());
    let mut bytes = Vec::new();
    snapshot
        .file("LICENSE")
        .unwrap()
        .read_to_end(&mut bytes)
        .unwrap();
    assert_eq!(bytes, b"abc");

    let acquired_wire = success(&remote, "query", json!({"kind":"operation", "id":id})).await;
    let native_again = client.operations().get(native_id).unwrap();
    let OperationState::Completed(again) = native_again.state else {
        panic!("retained terminal")
    };
    assert!(
        Arc::ptr_eq(&result, &again),
        "same original retained receipt"
    );
    assert_eq!(
        acquired_wire["value"]["state"]["value"],
        json!({
            "kind":"acquired", "value":{
                "snapshot":acquired.snapshot(), "selector":acquired.selector(),
                "provider":"huggingface", "repository":"fixture/repo",
                "revision":PIN, "total_bytes":"3", "files":"1"
            }
        })
    );
    let load = success(
        &remote,
        "command",
        json!({
            "kind":"management", "command":{"kind":"load_acquired", "observed":id}
        }),
    )
    .await;
    let TaskOperationState::Failed(error) = terminal(&remote, load["value"].clone()).await else {
        panic!("custom cache loading retains native refusal");
    };
    assert_eq!(error.code.as_ref(), "unsupported_cache_context");
    assert_eq!(fixture.transport.payload.load(Ordering::Relaxed), 1);
    remote.cancel().await.unwrap();
    host.waiting().await.unwrap();
    service.shutdown().await.unwrap();
    assert!(client.inspect().unwrap().runtime.status.closed);
}

#[tokio::test]
async fn sdk_mcp_quant_previews_and_acquires_the_pinned_scoped_family() {
    let _transfer_scope = TRANSFER_SCOPE.lock().await;
    let fixture = Fixture::new();
    let service = Service::embedded().await.unwrap();
    let adapter = service
        .client()
        .restricted(grants())
        .with_acquisition(fixture.context());
    let (remote, host) = connect(Server::from_adapter(adapter)).await;
    let quant = |repo: &str, revision: &str, tag: &str| {
        json!({
            "kind":"quant", "provider":"hugging_face", "repository":repo,
            "revision":revision, "tag":tag, "subfolder":"pack"
        })
    };
    let selected = quant("fixture/quant", "main", "q4_k_m");
    refused(
        &remote,
        json!({"kind":"pull", "request":selected, "consent":true}),
    )
    .await;
    let invalid = quant("fixture/quant", PIN, "Q*");
    refused(
        &remote,
        json!({"kind":"preview_pull", "request":invalid, "offline":false}),
    )
    .await;
    let held = quant("deepseek-ai/DeepSeek-V4.1-Flash", PIN, "Q4_K_M");
    for (kind, flag) in [("preview_pull", false), ("pull", true)] {
        let accepted = acquisition(&remote, kind, held.clone(), flag).await;
        let TaskOperationState::Failed(error) = terminal(&remote, accepted["value"].clone()).await
        else {
            panic!("held repository")
        };
        assert!(
            error
                .private_detail
                .as_deref()
                .is_some_and(|detail| detail.contains("payload hold"))
        );
    }
    assert_eq!(fixture.transport.metadata.load(Ordering::Relaxed), 0);
    let preview = acquisition(&remote, "preview_pull", selected, false).await;
    let TaskOperationState::ManagementSucceeded(ManagementOutcome::PullPreview(
        AcquisitionPreview::Resolved {
            revision,
            files: Some(files),
            file_count,
            total_bytes,
            ..
        },
    )) = terminal(&remote, preview["value"].clone()).await
    else {
        panic!("quant preview")
    };
    assert_eq!(revision, PIN);
    assert_eq!(files, QUANT_FILES);
    assert_eq!((file_count, total_bytes), (3, Some(9)));
    assert_eq!(fixture.transport.metadata.load(Ordering::Relaxed), 2);
    assert_eq!(fixture.transport.payload.load(Ordering::Relaxed), 0);
    assert_eq!(fixture.snapshots(), 0);

    let pull = acquisition(
        &remote,
        "pull",
        quant("fixture/quant", &revision, "q4_k_m"),
        true,
    )
    .await;
    let TaskOperationState::ManagementSucceeded(ManagementOutcome::Acquired(receipt)) =
        terminal(&remote, pull["value"].clone()).await
    else {
        panic!("quant acquire")
    };
    assert_eq!(receipt.repository.as_deref(), Some("fixture/quant"));
    assert_eq!(receipt.revision, PIN);
    assert_eq!((receipt.files, receipt.total_bytes), (3, 9));
    assert_eq!(fixture.transport.metadata.load(Ordering::Relaxed), 4);
    assert_eq!(fixture.transport.payload.load(Ordering::Relaxed), 3);
    assert_eq!(fixture.snapshots(), 1);
    remote.cancel().await.unwrap();
    host.waiting().await.unwrap();
    service.shutdown().await.unwrap();
}

#[tokio::test]
async fn sdk_mcp_acquisition_original_cancel_and_joined_service_shutdown() {
    let _transfer_scope = TRANSFER_SCOPE.lock().await;
    let fixture = Fixture::new();
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let adapter = client
        .restricted(grants())
        .with_acquisition(fixture.context());
    let (remote, host) = connect(Server::from_adapter(adapter)).await;
    let accepted = acquisition(&remote, "pull", request("fixture/cancel", PIN), true).await;
    let id = accepted["value"].clone();
    wait_payload(&fixture.transport, 1).await;
    let cancelled = success(
        &remote,
        "command",
        json!({"kind":"cancel_operation", "id":id}),
    )
    .await;
    assert_eq!(
        cancelled,
        json!({"kind":"cancellation", "value":"requested"})
    );
    assert!(matches!(
        terminal(&remote, id.clone()).await,
        TaskOperationState::Failed(_)
    ));
    assert_eq!(fixture.transport.cancelled.load(Ordering::Acquire), 1);
    assert_eq!(fixture.snapshots(), 0);
    let download = client.runtime().control().download().unwrap();
    assert_eq!(
        download.status,
        zerogravity::control::DownloadStatus::Cancelled
    );
    assert!(download.cancel_requested);

    let accepted = acquisition(&remote, "pull", request("fixture/shutdown", PIN), true).await;
    wait_payload(&fixture.transport, 2).await;
    tokio::time::timeout(Duration::from_secs(10), service.shutdown())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(fixture.transport.cancelled.load(Ordering::Acquire), 2);
    assert_eq!(fixture.snapshots(), 0);
    assert!(client.inspect().unwrap().runtime.status.closed);
    let native_id = serde_json::from_value(native(accepted["value"].clone())).unwrap();
    let OperationState::Completed(result) = client.operations().get(native_id).unwrap().state
    else {
        panic!("shutdown joined original acquisition before publishing terminal");
    };
    assert!(result.is_err());
    remote.cancel().await.unwrap();
    host.waiting().await.unwrap();
}
