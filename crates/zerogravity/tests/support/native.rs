//! Actual Unix HTTP peers and an owned settings fixture; no process environment changes.
use super::*;
use std::{
    collections::BTreeMap,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::UnixStream,
};

pub const PRIVATE: &str = "PRIVATE_NATIVE_SETTINGS";
pub const BODY_LIMIT: usize = 4 * 1024 * 1024 + 64 * 1024;

pub async fn bounded<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(10), future)
        .await
        .expect("native protocol/cleanup deadline")
}

pub struct Fixture {
    pub root: PathBuf,
    pub target: zerogravity::client::ConfigurationTarget,
}
impl Fixture {
    pub fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        #[cfg(target_os = "macos")]
        let base = PathBuf::from("/private/tmp");
        #[cfg(target_os = "linux")]
        let base = std::env::temp_dir();
        let root = base.join(format!(
            "zg-native-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root).unwrap();
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
        let path = root.join("config.yaml");
        std::fs::write(
            &path,
            format!("{}\n# {PRIVATE}\n", zerogravity::configuration::INITIAL),
        )
        .unwrap();
        Self {
            target: zerogravity::client::ConfigurationTarget::new(path, false).unwrap(),
            root,
        }
    }

    pub fn endpoint(&self) -> Endpoint {
        Endpoint::new(self.root.join("service.sock")).unwrap()
    }

    pub fn adapter(&self, client: &zerogravity::Client) -> AdapterClient {
        client
            .restricted(Grants {
                observe: true,
                manage_settings: true,
                private_details: true,
                ..Default::default()
            })
            .with_management(ManagementContext {
                configuration: Some(self.target.clone()),
                cache_root: None,
            })
    }

    pub async fn read(&self, client: &zerogravity::Client) -> zerogravity::service::OperationId {
        let operation = client.settings(self.target.clone()).read();
        let id = operation.id().unwrap();
        bounded(operation).await.unwrap();
        id
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

pub async fn start(server: Server, endpoint: &Endpoint) -> RunningServer {
    bounded(server.serve(endpoint.clone())).await.unwrap()
}

pub fn request(service_id: u64, request: Value) -> Value {
    json!({"context":{"service_id":service_id.to_string()},"request":request})
}

pub fn headers(method: &str, route: &str, extra: &str, length: usize) -> String {
    format!(
        "{method} {route} HTTP/1.1\r\nHost: zerogravity.local\r\nContent-Type: application/json\r\nContent-Length: {length}\r\n{extra}\r\n"
    )
}

pub struct Response {
    pub status: u16,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}
impl Response {
    pub fn json(&self) -> Value {
        assert_eq!(
            self.headers.get("content-type").map(String::as_str),
            Some("application/json")
        );
        assert!(!self.headers.contains_key("access-control-allow-origin"));
        assert!(self.body.len() <= BODY_LIMIT, "bounded native response");
        serde_json::from_slice(&self.body).expect("native JSON response")
    }
}

pub async fn raw(endpoint: &Endpoint, bytes: &[u8]) -> Response {
    let mut stream = bounded(UnixStream::connect(endpoint.path())).await.unwrap();
    bounded(stream.write_all(bytes)).await.unwrap();
    let mut response = Vec::new();
    // No keepalive: a peer can observe closure without half-closing its request.
    let read = bounded(
        (&mut stream)
            .take((BODY_LIMIT + 64 * 1024 + 1) as u64)
            .read_to_end(&mut response),
    )
    .await;
    // Refusing an oversized header can close with unread request bytes queued.
    // A reset is acceptable only after a complete declared response below.
    let reset = match read {
        Ok(_) => false,
        Err(error) if error.kind() == std::io::ErrorKind::ConnectionReset => true,
        Err(error) => panic!("HTTP response read failed: {error}"),
    };
    assert!(response.len() <= BODY_LIMIT + 64 * 1024);
    let end = response
        .windows(4)
        .position(|bytes| bytes == b"\r\n\r\n")
        .expect("HTTP response headers");
    let head = std::str::from_utf8(&response[..end]).unwrap();
    let mut lines = head.split("\r\n");
    let status = lines
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let headers = lines
        .map(|line| {
            let (name, value) = line.split_once(':').unwrap();
            (name.to_ascii_lowercase(), value.trim().to_owned())
        })
        .collect::<BTreeMap<_, _>>();
    assert_eq!(headers.get("connection").map(String::as_str), Some("close"));
    let body = response[end + 4..].to_vec();
    if reset {
        assert!(
            (400..600).contains(&status),
            "reset after a successful response"
        );
    }
    if let Some(length) = headers.get("content-length") {
        assert_eq!(body.len(), length.parse::<usize>().unwrap());
    } else {
        assert!(
            !reset,
            "connection reset without a complete declared response"
        );
    }
    Response {
        status,
        headers,
        body,
    }
}

pub async fn post(endpoint: &Endpoint, route: &str, body: Value) -> Response {
    let body = serde_json::to_vec(&body).unwrap();
    let mut bytes = headers("POST", route, "", body.len()).into_bytes();
    bytes.extend(body);
    raw(endpoint, &bytes).await
}

pub async fn info(endpoint: &Endpoint) -> Value {
    let response = raw(
        endpoint,
        b"GET /zg/v1/info HTTP/1.1\r\nHost: zerogravity.local\r\n\r\n",
    )
    .await;
    assert_eq!(response.status, 200);
    response.json()
}

pub async fn request_capacity(endpoint: &Endpoint, service_id: u64, grants: Grants) {
    let mut stalled = Vec::new();
    for _ in 0..16 {
        let mut peer = bounded(UnixStream::connect(endpoint.path())).await.unwrap();
        bounded(peer.write_all(headers("POST", "/zg/v1/commands", "", 1024).as_bytes()))
            .await
            .unwrap();
        stalled.push(peer);
    }
    let probe = b"GET /zg/v1/info HTTP/1.1\r\nHost: zerogravity.local\r\n\r\n";
    bounded(async {
        loop {
            let response = raw(endpoint, probe).await;
            if response.status == 429 {
                assert_eq!(response.json()["error"]["code"], "request_capacity");
                break;
            }
            assert_eq!(response.status, 200);
            tokio::task::yield_now().await;
        }
    })
    .await;
    // Cancellation can reach authorization even while all ordinary request leases
    // are occupied. The extra permit must not sidestep the pinned host grants.
    let reference = json!({
        "service_id":service_id.to_string(), "request_id":"123", "task":null,
        "model":{"service_id":service_id.to_string(), "registration_id":"7", "alias":"unused"},
    });
    let mut cancel = request(
        service_id,
        json!({
            "reference":reference, "cancel_token":"0123456789abcdef0123456789abcdef",
        }),
    );
    let route = "/zg/v1/runs/cancel";
    assert_eq!(
        post(endpoint, route, cancel.clone()).await.json()["error"]["code"],
        "stale_grant_context"
    );
    cancel["context"]["grants"] = json!(grants);
    let refused = post(endpoint, route, cancel).await;
    assert_eq!(refused.status, 403);
    assert_eq!(refused.json()["error"]["code"], "permission_denied");
    drop(stalled);
    bounded(async {
        loop {
            let response = raw(endpoint, probe).await;
            if response.status == 200 {
                break;
            }
            assert_eq!(response.status, 429);
            tokio::task::yield_now().await;
        }
    })
    .await;
}

pub fn discovery_peer(
    endpoint: &Endpoint,
    discovery: Value,
) -> tokio::task::JoinHandle<tokio::net::UnixListener> {
    let listener = tokio::net::UnixListener::bind(endpoint.path()).unwrap();
    std::fs::set_permissions(endpoint.path(), std::fs::Permissions::from_mode(0o600)).unwrap();
    tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut head = Vec::new();
        while !head.ends_with(b"\r\n\r\n") {
            head.push(stream.read_u8().await.unwrap());
            assert!(head.len() < 8 * 1024);
        }
        assert!(head.starts_with(b"GET /zg/v1/info HTTP/1.1\r\n"));
        let body = serde_json::to_vec(&discovery).unwrap();
        stream.write_all(format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        ).as_bytes()).await.unwrap();
        stream.write_all(&body).await.unwrap();
        listener
    })
}

pub async fn incompatible_version(fixture: &Fixture, mut discovery: Value) {
    let endpoint = Endpoint::new(fixture.root.join("future.sock")).unwrap();
    discovery["version"] = 2.into();
    let serving = discovery_peer(&endpoint, discovery);
    assert!(matches!(
        bounded(Connection::connect(&endpoint)).await,
        Err(zerogravity::native::Error::Protocol(
            "unsupported_native_version"
        ))
    ));
    drop(bounded(serving).await.unwrap());
}

pub async fn lose_receipt(endpoint: &Endpoint, body: Value) {
    let body = serde_json::to_vec(&body).unwrap();
    let mut stream = bounded(UnixStream::connect(endpoint.path())).await.unwrap();
    let mut bytes = headers("POST", "/zg/v1/commands", "", body.len()).into_bytes();
    bytes.extend(body);
    bounded(stream.write_all(&bytes)).await.unwrap();
    // Read only HTTP acceptance headers, never the original OperationId receipt.
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        head.push(bounded(stream.read_u8()).await.unwrap());
        assert!(head.len() < 64 * 1024);
    }
    let status = std::str::from_utf8(&head)
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u16>()
        .unwrap();
    assert_eq!(status, 202);
    drop(stream);
}

pub async fn terminal(
    connection: &Connection,
    id: zerogravity::service::OperationId,
) -> TaskOperation {
    bounded(async {
        loop {
            let QueryResult::Operation(operation) = decode(connection.operation(id).await.unwrap())
            else {
                panic!("original operation result")
            };
            if !matches!(
                operation.state,
                TaskOperationState::Queued | TaskOperationState::Running
            ) {
                break operation;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
}

pub async fn removed(path: &Path) {
    bounded(async {
        while path.exists() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
}

pub fn mode(path: &Path) -> u32 {
    std::fs::symlink_metadata(path)
        .unwrap()
        .permissions()
        .mode()
        & 0o777
}

pub fn decode<T: serde::de::DeserializeOwned>(value: Value) -> T {
    serde_json::from_value(native(value)).expect("canonical native result in this build")
}

pub fn native(mut value: Value) -> Value {
    match &mut value {
        Value::String(text) => {
            if let Ok(number) = text.parse::<u64>() {
                assert_eq!(*text, number.to_string(), "canonical decimal");
                value = number.into();
            }
        }
        Value::Array(values) => {
            for child in values {
                *child = native(child.take());
            }
        }
        Value::Object(values) => {
            for child in values.values_mut() {
                *child = native(child.take());
            }
        }
        _ => {}
    }
    value
}
