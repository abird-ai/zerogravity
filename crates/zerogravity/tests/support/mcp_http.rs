//! Real HTTP/1 client and controlled native settings fixture.
use super::*;
use bytes::Bytes;
use http::{HeaderMap, Request, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper_util::rt::TokioIo;
use std::{net::SocketAddr, path::PathBuf};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    net::{TcpListener, TcpStream},
    task::JoinHandle,
};

pub const BEARER: &str = "mcp-test-private-bearer";
pub const SUBSCRIPTION_ID: &str = "io.modelcontextprotocol/subscriptionId";
pub const PRIVATE: &str = "PRIVATE_HTTP_SETTINGS";

pub async fn bounded<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(10), future)
        .await
        .expect("HTTP protocol/cleanup deadline")
}

pub async fn start(server: Server) -> RunningHttpServer {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    bounded(server.serve_http(listener, HttpConfig::new(BEARER).unwrap()))
        .await
        .unwrap()
}

pub fn message(id: u64, method: &str, mut params: Value) -> Value {
    params["_meta"] = json!({
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientInfo": {"name":"zg-http-test","version":"1"},
        "io.modelcontextprotocol/clientCapabilities": {}
    });
    json!({"jsonrpc":"2.0","id":id,"method":method,"params":params})
}

pub fn request(address: SocketAddr, message: &Value) -> Request<Full<Bytes>> {
    let method = message["method"].as_str().unwrap();
    let mut builder = Request::post("/mcp").header("mcp-method", method);
    if method == "tools/call" {
        builder = builder.header("mcp-name", message["params"]["name"].as_str().unwrap());
    } else if method == "resources/read" {
        builder = builder.header("mcp-name", message["params"]["uri"].as_str().unwrap());
    }
    builder
        .header("host", address.to_string())
        .header("authorization", format!("Bearer {BEARER}"))
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream")
        .header("mcp-protocol-version", "2026-07-28")
        .body(Full::new(Bytes::from(serde_json::to_vec(message).unwrap())))
        .unwrap()
}

pub struct Response {
    pub status: StatusCode,
    pub headers: HeaderMap,
    body: Incoming,
    pending: Vec<u8>,
    driver: JoinHandle<Result<(), hyper::Error>>,
}
impl Drop for Response {
    fn drop(&mut self) {
        // Dropping an SSE body must also close its actual TCP request.
        self.driver.abort();
    }
}
impl Response {
    pub async fn json(mut self) -> Value {
        assert_eq!(
            self.headers.get("content-type").unwrap(),
            "application/json"
        );
        let bytes = bounded((&mut self.body).collect())
            .await
            .expect("HTTP JSON body")
            .to_bytes();
        assert!(bytes.len() <= zerogravity::mcp::MAX_OUTPUT_FRAME_BYTES);
        let parsed: rmcp::model::ServerJsonRpcMessage =
            serde_json::from_slice(&bytes).expect("official SDK response envelope");
        serde_json::to_value(parsed).unwrap()
    }

    pub async fn event(&mut self) -> Result<Option<Value>, hyper::Error> {
        loop {
            while let Some(end) = self.pending.windows(2).position(|bytes| bytes == b"\n\n") {
                let event = self.pending.drain(..end + 2).collect::<Vec<_>>();
                let text = std::str::from_utf8(&event).expect("SSE UTF-8");
                let data = text
                    .lines()
                    .filter_map(|line| line.strip_prefix("data:"))
                    .map(str::trim_start)
                    .collect::<Vec<_>>()
                    .join("\n");
                if !data.is_empty() {
                    let parsed: rmcp::model::ServerJsonRpcMessage =
                        serde_json::from_str(&data).expect("official SDK SSE envelope");
                    return Ok(Some(serde_json::to_value(parsed).unwrap()));
                }
            }
            match self.body.frame().await {
                Some(Ok(frame)) => {
                    if let Ok(data) = frame.into_data() {
                        self.pending.extend_from_slice(&data);
                        assert!(
                            self.pending.len() <= zerogravity::mcp::MAX_OUTPUT_FRAME_BYTES,
                            "bounded SSE event"
                        );
                    }
                }
                Some(Err(error)) => return Err(error),
                None => return Ok(None),
            }
        }
    }

    pub async fn closed(&mut self) {
        bounded(async { while let Ok(Some(_)) = self.event().await {} }).await;
    }
}

pub async fn send(address: SocketAddr, request: Request<Full<Bytes>>) -> Response {
    let stream = bounded(TcpStream::connect(address)).await.unwrap();
    let (mut sender, connection) =
        bounded(hyper::client::conn::http1::handshake(TokioIo::new(stream)))
            .await
            .unwrap();
    let driver = tokio::spawn(connection);
    let response = bounded(sender.send_request(request)).await.unwrap();
    let (parts, body) = response.into_parts();
    assert!(
        !parts.headers.contains_key("mcp-session-id"),
        "current protocol has no MCP session"
    );
    assert!(!parts.headers.contains_key("access-control-allow-origin"));
    Response {
        status: parts.status,
        headers: parts.headers,
        body,
        pending: Vec::new(),
        driver,
    }
}

pub async fn rpc(address: SocketAddr, message: Value) -> Value {
    let response = send(address, request(address, &message)).await;
    assert_eq!(response.status, StatusCode::OK);
    let id = message["id"].clone();
    let response = response.json().await;
    assert_eq!(response["id"], id);
    response
}

pub async fn tool(address: SocketAddr, name: &str, arguments: Value) -> Value {
    let result = rpc(
        address,
        message(1, "tools/call", json!({"name":name,"arguments":arguments})),
    )
    .await;
    assert_ne!(result["result"]["isError"], true, "{result}");
    result["result"]["structuredContent"].clone()
}

pub async fn read(address: SocketAddr, uri: &str) -> Value {
    let response = rpc(address, message(1, "resources/read", json!({"uri":uri}))).await;
    let result = &response["result"];
    assert_eq!(result["ttlMs"], 0);
    assert_eq!(result["cacheScope"], "private");
    assert_eq!(result["contents"].as_array().unwrap().len(), 1);
    assert_eq!(result["contents"][0]["uri"], uri);
    assert_eq!(result["contents"][0]["mimeType"], "application/json");
    serde_json::from_str(result["contents"][0]["text"].as_str().unwrap()).unwrap()
}

pub async fn listen(address: SocketAddr, id: u64, uri: &str) -> Response {
    let listen = message(
        id,
        "subscriptions/listen",
        json!({"notifications":{"resourceSubscriptions":[uri]}}),
    );
    let mut response = send(address, request(address, &listen)).await;
    assert_eq!(response.status, StatusCode::OK);
    assert_eq!(
        response.headers.get("content-type").unwrap(),
        "text/event-stream"
    );
    let acknowledged = bounded(response.event()).await.unwrap().unwrap();
    assert_eq!(
        acknowledged,
        json!({
            "jsonrpc":"2.0",
            "method":"notifications/subscriptions/acknowledged",
            "params":{
                "notifications":{"resourceSubscriptions":[uri]},
                "_meta":{SUBSCRIPTION_ID:id}
            }
        })
    );
    hint(&mut response, id, uri).await;
    response
}

pub async fn hint(response: &mut Response, id: u64, uri: &str) {
    assert_eq!(
        bounded(response.event()).await.unwrap().unwrap(),
        json!({
            "jsonrpc":"2.0",
            "method":"notifications/resources/updated",
            "params":{"uri":uri,"_meta":{SUBSCRIPTION_ID:id}}
        })
    );
}

pub async fn raw_headers(address: SocketAddr, headers: String) -> (u16, HeaderMap) {
    let mut stream = bounded(TcpStream::connect(address)).await.unwrap();
    bounded(stream.write_all(headers.as_bytes())).await.unwrap();
    read_headers(stream).await
}

pub async fn read_headers(stream: TcpStream) -> (u16, HeaderMap) {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    bounded(reader.read_line(&mut line)).await.unwrap();
    let status = line
        .split_whitespace()
        .nth(1)
        .expect("HTTP status line")
        .parse()
        .unwrap();
    let mut headers = HeaderMap::new();
    loop {
        line.clear();
        bounded(reader.read_line(&mut line)).await.unwrap();
        if line == "\r\n" {
            break;
        }
        let (name, value) = line.split_once(':').expect("HTTP response header");
        headers.append(
            http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
            http::HeaderValue::from_str(value.trim()).unwrap(),
        );
    }
    (status, headers)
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

pub struct Configuration {
    root: PathBuf,
    pub target: zerogravity::client::ConfigurationTarget,
}
impl Configuration {
    pub fn new(service_id: u64) -> Self {
        let root =
            std::env::temp_dir().join(format!("zg-mcp-http-{}-{service_id}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("config.yaml");
        std::fs::write(
            &path,
            format!("{}\n# {PRIVATE}\n", zerogravity::configuration::INITIAL),
        )
        .unwrap();
        Self {
            root,
            target: zerogravity::client::ConfigurationTarget::new(path, false).unwrap(),
        }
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
impl Drop for Configuration {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}
