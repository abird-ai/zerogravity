//! Actual Web/native processes retain host authority and independent lifetimes.
#![cfg(all(feature = "web", feature = "native", target_os = "linux"))]

use serde_json::{Value, json};
use std::{
    fs::{File, Permissions},
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpStream},
    os::unix::{
        fs::{MetadataExt, PermissionsExt},
        net::{UnixListener, UnixStream},
    },
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver},
    },
    thread,
    time::{Duration, Instant},
};

const LIMIT: Duration = Duration::from_secs(10);
const LOCAL_SETTINGS: &[u8] = b"INVALID_CLIENT_LOCAL_YAML: [\n";
const PRIVATE: &str = "PRIVATE_HOST_PROMPT_NOT_IN_BROWSER";

// Metadata inspection and held transfers use the same bounded native staging pool.
// Keep these two fixtures independent without changing production admission limits.
#[cfg(feature = "acquisition")]
static ACQUISITION_STAGING: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(feature = "acquisition")]
#[path = "support/web_repository.rs"]
mod repository;
#[cfg(feature = "acquisition")]
#[path = "support/repository_metadata.rs"]
mod repository_metadata;

#[cfg(feature = "cache")]
#[path = "support/web_partials.rs"]
mod partials;

#[path = "support/web_profiles.rs"]
mod profiles;

#[path = "support/web_listeners.rs"]
mod listeners;

#[path = "support/web_acquisition.rs"]
mod acquisition;

#[cfg(feature = "acquisition")]
#[path = "support/web_transfers.rs"]
mod transfers;

struct Fixture {
    root: PathBuf,
    host: PathBuf,
    client: PathBuf,
    endpoint: PathBuf,
    config: PathBuf,
    local_config: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "zg-web-attach-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let host = root.join("host");
        let client = root.join("client");
        for directory in [&root, &host, &client] {
            std::fs::create_dir(directory).unwrap();
            std::fs::set_permissions(directory, Permissions::from_mode(0o700)).unwrap();
        }
        let config = host.join("host.yaml");
        std::fs::write(
            &config,
            format!(
                "{}ui: {{theme: light}}\nrun: {{task: {{prompt: {PRIVATE}}}}}\n",
                zerogravity::configuration::INITIAL
            ),
        )
        .unwrap();
        let local_config = client.join("config/abird/zerogravity/config.yaml");
        std::fs::create_dir_all(local_config.parent().unwrap()).unwrap();
        std::fs::write(&local_config, LOCAL_SETTINGS).unwrap();
        Self {
            endpoint: host.join("service.sock"),
            root,
            host,
            client,
            config,
            local_config,
        }
    }

    fn spawn(&self, home: &Path, args: &[&str]) -> Process {
        self.spawn_binary(
            std::ffi::OsStr::new(env!("CARGO_BIN_EXE_zerogravity")),
            home,
            args,
        )
    }

    fn spawn_binary(&self, binary: &std::ffi::OsStr, home: &Path, args: &[&str]) -> Process {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let stderr = self
            .root
            .join(format!("stderr-{}", NEXT.fetch_add(1, Ordering::Relaxed)));
        let mut child = Command::new(binary)
            .args(args)
            .current_dir(home)
            .env("HOME", home)
            .env("XDG_CONFIG_HOME", home.join("config"))
            .env("XDG_DATA_HOME", home.join("data"))
            .env("XDG_CACHE_HOME", home.join("cache"))
            .env("XDG_STATE_HOME", home.join("state"))
            .env("XDG_RUNTIME_DIR", home)
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(File::create(&stderr).unwrap())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let (send, output) = mpsc::channel();
        let reader = thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if send.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        Process {
            child,
            output,
            reader: Some(reader),
            stderr,
        }
    }

    fn daemon(&self, grants: Option<&str>) -> Process {
        let mut args = vec![
            "daemon",
            "--endpoint",
            self.endpoint.to_str().unwrap(),
            "--config",
            self.config.to_str().unwrap(),
        ];
        if let Some(grants) = grants {
            args.extend(["--allow", grants]);
        }
        self.spawn(&self.host, &args)
    }

    fn ready(&self, process: &mut Process) -> Value {
        let deadline = Instant::now() + LIMIT;
        loop {
            if let Ok(response) = native(&self.endpoint)
                && response.status == 200
            {
                return response.json();
            }
            assert!(
                process.child.try_wait().unwrap().is_none(),
                "native host exited: {}",
                process.errors()
            );
            assert!(Instant::now() < deadline, "{}", process.errors());
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn web(&self) -> Process {
        self.spawn(
            &self.client,
            &[
                "web",
                "--connect",
                self.endpoint.to_str().unwrap(),
                "--listen",
                "127.0.0.1:0",
            ],
        )
    }

    fn local_untouched(&self) {
        assert_eq!(std::fs::read(&self.local_config).unwrap(), LOCAL_SETTINGS);
        assert_eq!(
            std::fs::read_dir(self.local_config.parent().unwrap())
                .unwrap()
                .count(),
            1,
            "attachment created local profiles"
        );
        for name in ["data", "cache", "abird"] {
            assert!(!self.client.join(name).exists(), "local {name} created");
        }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

struct Process {
    child: Child,
    output: Receiver<String>,
    reader: Option<thread::JoinHandle<()>>,
    stderr: PathBuf,
}
impl Process {
    fn errors(&self) -> String {
        std::fs::read_to_string(&self.stderr).unwrap()
    }

    fn wait(&mut self) -> ExitStatus {
        let deadline = Instant::now() + LIMIT;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                if let Some(reader) = self.reader.take() {
                    reader.join().unwrap();
                }
                return status;
            }
            assert!(
                Instant::now() < deadline,
                "exit deadline: {}",
                self.errors()
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn signal(&mut self) {
        assert!(
            Command::new("python3")
                .args([
                    "-B",
                    "-c",
                    "import os,signal,sys; os.kill(int(sys.argv[1]),signal.SIGTERM)",
                    &self.child.id().to_string(),
                ])
                .status()
                .unwrap()
                .success()
        );
        // Keep stdin open; process shutdown must join without peer EOF.
        assert!(self.wait().success(), "{}", self.errors());
    }

    fn browser(&mut self) -> Browser {
        let line = self
            .output
            .recv_timeout(LIMIT)
            .unwrap_or_else(|error| panic!("Web endpoint: {error}; {}", self.errors()));
        let url = line
            .strip_prefix("Web UI: http://")
            .expect("private Web URL");
        let (address, key) = url.split_once("/ui/#control=").unwrap();
        let address: SocketAddr = address.parse().unwrap();
        assert!(address.ip().is_loopback());
        assert_eq!(key.len(), 64);
        assert!(key.bytes().all(|b| b.is_ascii_hexdigit()));
        Browser {
            address,
            key: key.to_owned(),
        }
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        self.child.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

struct Response {
    status: u16,
    body: Vec<u8>,
}
impl Response {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|error| panic!("HTTP {} JSON: {error}: {:?}", self.status, self.body))
    }
}

fn response(mut stream: impl Read) -> Result<Response, String> {
    let mut bytes = Vec::new();
    stream
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    assert!(bytes.len() < 5 * 1024 * 1024, "bounded HTTP response");
    let end = bytes
        .windows(4)
        .position(|bytes| bytes == b"\r\n\r\n")
        .ok_or("HTTP response headers")?;
    let head = std::str::from_utf8(&bytes[..end]).unwrap();
    let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    Ok(Response {
        status,
        body: bytes[end + 4..].to_vec(),
    })
}

fn native(endpoint: &Path) -> Result<Response, String> {
    let mut stream = UnixStream::connect(endpoint).map_err(|error| error.to_string())?;
    stream.set_read_timeout(Some(LIMIT)).unwrap();
    stream.set_write_timeout(Some(LIMIT)).unwrap();
    stream
        .write_all(
            b"GET /zg/v1/info HTTP/1.1\r\nHost: zerogravity.local\r\nConnection: close\r\n\r\n",
        )
        .unwrap();
    response(stream)
}

struct Browser {
    address: SocketAddr,
    key: String,
}
impl Browser {
    fn request(&self, route: &str, body: Option<&Value>, auth: bool, origin: &str) -> Response {
        let mut stream = TcpStream::connect(self.address).unwrap();
        stream.set_read_timeout(Some(LIMIT)).unwrap();
        stream.set_write_timeout(Some(LIMIT)).unwrap();
        stream
            .write_all(&self.request_bytes(route, body, auth, origin))
            .unwrap();
        response(stream).unwrap()
    }

    fn request_bytes(
        &self,
        route: &str,
        body: Option<&Value>,
        auth: bool,
        origin: &str,
    ) -> Vec<u8> {
        let method = if body.is_some() { "POST" } else { "GET" };
        let body = body
            .map(serde_json::to_vec)
            .transpose()
            .unwrap()
            .unwrap_or_default();
        let mut headers = format!(
            "{method} {route} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
            self.address,
            body.len()
        );
        if auth {
            headers.push_str(&format!("Authorization: Bearer {}\r\n", self.key));
        }
        if !origin.is_empty() {
            headers.push_str(&format!("Origin: {origin}\r\n"));
        }
        headers.push_str("\r\n");
        let mut bytes = headers.into_bytes();
        bytes.extend(body);
        bytes
    }

    fn get(&self, route: &str) -> Response {
        self.request(route, None, true, "")
    }

    fn snapshot(&self) -> Value {
        let response = self.get("/zg/control/snapshot");
        assert_eq!(response.status, 200);
        assert!(!String::from_utf8_lossy(&response.body).contains(PRIVATE));
        assert!(!String::from_utf8_lossy(&response.body).contains(&self.key));
        response.json()
    }

    fn post(&self, value: &Value) -> Response {
        self.request(
            "/zg/control/actions",
            Some(value),
            true,
            &format!("http://{}", self.address),
        )
    }

    fn terminal(&self, id: &str) -> Value {
        self.terminal_with_limit(id, LIMIT)
    }

    fn terminal_with_limit(&self, id: &str, limit: Duration) -> Value {
        let deadline = Instant::now() + limit;
        loop {
            let response = self.get(&format!("/zg/control/actions/{id}"));
            assert_eq!(response.status, 200);
            let value = response.json();
            assert_eq!(value["id"], id);
            if value["state"] != "running" {
                return value;
            }
            assert!(Instant::now() < deadline, "{value}");
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn config(&self) -> Value {
        let response = self.get("/zg/control/config/@active");
        assert_eq!(response.status, 200, "{:?}", response.body);
        let value = response.json();
        assert!(
            value["raw"].is_null(),
            "attached raw document must stay private"
        );
        assert!(!value.to_string().contains(PRIVATE));
        value
    }

    fn lose_receipt(&self, value: &Value) {
        let mut stream = TcpStream::connect(self.address).unwrap();
        stream.set_read_timeout(Some(LIMIT)).unwrap();
        stream.set_write_timeout(Some(LIMIT)).unwrap();
        stream
            .write_all(&self.request_bytes(
                "/zg/control/actions",
                Some(value),
                true,
                &format!("http://{}", self.address),
            ))
            .unwrap();
        let mut head = Vec::new();
        while !head.ends_with(b"\r\n\r\n") {
            let mut byte = [0];
            stream.read_exact(&mut byte).unwrap();
            head.extend(byte);
            assert!(head.len() < 8192);
        }
        assert!(head.starts_with(b"HTTP/1.1 202 "));
        // Drop before receiving the action receipt; the process still owns work.
    }
}

fn set(snapshot: &Value, theme: &str) -> Value {
    json!({"kind":"settings","action":{
        "command":"set", "snapshot":snapshot, "key":"ui.theme", "value":theme,
    }})
}

fn theme(config: &Value) -> &str {
    config["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["key"] == "ui.theme")
        .unwrap()["value"]
        .as_str()
        .unwrap()
        .trim()
}

#[test]
fn attached_web_uses_host_settings_and_keeps_native_host_alive() {
    let fixture = Fixture::new();
    let mut daemon = fixture.daemon(Some("manage_settings,private_details"));
    let info = fixture.ready(&mut daemon);
    let mut web = fixture.web();
    let browser = web.browser();
    let snapshot = browser.snapshot();
    assert_eq!(snapshot["attached"], true);
    assert_eq!(snapshot["service_id"], info["service_id"]);
    assert_eq!(snapshot["runtime"]["models"], json!([]));
    assert_eq!(snapshot["capabilities"]["settings"], true);
    assert_eq!(snapshot["capabilities"]["invoke"], false);
    assert_eq!(browser.request("/ui/", None, false, "").status, 200);
    for route in [
        "/zg/control/snapshot",
        "/zg/control/config/@active",
        "/zg/events",
    ] {
        assert_eq!(browser.request(route, None, false, "").status, 401);
        assert_eq!(
            browser
                .request(route, None, true, "http://127.0.0.1:1")
                .status,
            403
        );
    }
    let config = browser.config();
    assert_eq!(theme(&config), "light");
    assert_eq!(config["active"], true);
    assert_eq!(config["removable"], false);
    assert_eq!(config["snapshot"].as_str().unwrap().len(), 32);
    let edit = set(&config["snapshot"], "dark");
    assert_eq!(
        browser
            .request(
                "/zg/control/actions",
                Some(&edit),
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
                Some(&edit),
                true,
                "http://127.0.0.1:1",
            )
            .status,
        403
    );
    browser.lose_receipt(&edit);
    let deadline = Instant::now() + LIMIT;
    let completed = loop {
        let snapshot = browser.snapshot();
        if let Some(id) = snapshot["web_action"].as_str() {
            break browser.terminal(id);
        }
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    };
    assert_eq!(completed["state"], "completed", "{completed}");
    let written = std::fs::read_to_string(&fixture.config).unwrap();
    assert!(written.contains(PRIVATE));
    assert_eq!(
        serde_yaml::from_str::<serde_yaml::Value>(&written).unwrap()["ui"]["theme"].as_str(),
        Some("dark")
    );
    assert_eq!(theme(&browser.config()), "dark");
    let stale = browser.post(&edit);
    if stale.status == 202 {
        let result = browser.terminal(stale.json()["id"].as_str().unwrap());
        assert_eq!(result["state"], "failed", "{result}");
    } else {
        assert_eq!(stale.status, 409);
    }
    assert_eq!(theme(&browser.config()), "dark");
    for action in [
        json!({"command":"create","name":"client-profile"}),
        json!({"command":"validate","snapshot":config["snapshot"]}),
        json!({"command":"replace","snapshot":config["snapshot"],"yaml":zerogravity::configuration::INITIAL}),
    ] {
        assert_eq!(
            browser
                .post(&json!({"kind":"settings","action":action}))
                .status,
            403
        );
    }
    fixture.local_untouched();
    web.signal();
    assert_eq!(
        native(&fixture.endpoint).unwrap().json()["service_id"],
        info["service_id"]
    );
    assert!(daemon.child.try_wait().unwrap().is_none());
    fixture.local_untouched();
    daemon.signal();
    assert!(!fixture.endpoint.exists());
}

#[test]
fn attached_web_respects_grants_and_does_not_adopt_restarted_service() {
    for grants in [
        None,
        Some("manage_settings"),
        Some("private_details"),
        Some("manage_sources"),
    ] {
        let fixture = Fixture::new();
        let mut daemon = fixture.daemon(grants);
        let info = fixture.ready(&mut daemon);
        let mut web = fixture.web();
        let browser = web.browser();
        let snapshot = browser.snapshot();
        assert_eq!(snapshot["service_id"], info["service_id"]);
        for capability in [
            "settings",
            "invoke",
            "unload",
            "load",
            "profiles",
            "source_management",
            "source_browse_online",
            "source_repository",
            "partial_inventory",
        ] {
            assert_eq!(snapshot["capabilities"][capability], false, "{capability}");
        }
        let source_read = grants == Some("manage_sources");
        for capability in ["model_inventory", "source_inventory", "browse_sources"] {
            assert_eq!(
                snapshot["capabilities"][capability], source_read,
                "{capability}"
            );
        }
        assert_eq!(snapshot["capabilities"]["devices"], true);
        assert_eq!(browser.get("/zg/control/inventory/devices").status, 200);
        assert_eq!(
            browser.get("/zg/control/inventory/models").status,
            if source_read { 200 } else { 403 }
        );
        for request in [
            json!({"kind":"inspect","digest":"a".repeat(64)}),
            json!({"kind":"verify","digest":"a".repeat(64)}),
            json!({"kind":"alias","digest":"a".repeat(64),"name":"refused"}),
            json!({"kind":"removal_preview","digest":"a".repeat(64)}),
            json!({"kind":"remove","digest":"a".repeat(64),"confirm":true}),
            json!({"kind":"read_sources"}),
            json!({"kind":"repository","locator":"hf:fixture/model"}),
            json!({"kind":"replace_sources","observed":"00000000000000010000000000000001","entries":[]}),
        ] {
            assert_eq!(browser.post(&request).status, 403);
        }
        if !source_read {
            assert_eq!(browser.post(&json!({"kind":"browse","source":"hf","query":"","page":0,"cursor":null,"online":false})).status,403);
        }
        assert_eq!(browser.get("/zg/control/config/@active").status, 403);
        assert_eq!(
            browser.post(&set(&json!("0".repeat(32)), "dark")).status,
            403
        );
        assert!(
            std::fs::read_to_string(&fixture.config)
                .unwrap()
                .contains("theme: light")
        );
        fixture.local_untouched();
        daemon.signal();
        let mut replacement = fixture.daemon(Some("manage_settings,private_details"));
        let replacement_info = fixture.ready(&mut replacement);
        assert_ne!(replacement_info["service_id"], info["service_id"]);
        assert_eq!(browser.get("/zg/control/snapshot").status, 503);
        assert_ne!(browser.get("/zg/control/config/@active").status, 200);
        fixture.local_untouched();
        web.signal();
        assert_eq!(
            native(&fixture.endpoint).unwrap().json()["service_id"],
            replacement_info["service_id"]
        );
        replacement.signal();
        assert!(!fixture.endpoint.exists());
    }
}

#[test]
fn attachment_errors_never_create_local_service_or_replace_foreign_socket() {
    let fixture = Fixture::new();
    let mut absent = fixture.web();
    assert!(!absent.wait().success());
    assert!(absent.output.try_iter().next().is_none());
    assert!(!fixture.endpoint.exists());
    fixture.local_untouched();

    let mut daemon = fixture.daemon(None);
    let info = fixture.ready(&mut daemon);
    daemon.signal();
    for (status, mut value, expected) in [
        (200, info.clone(), "unsupported_native_version"),
        (200, info, "native_grant_context_unavailable"),
        (
            503,
            json!({"result":null,"error":{"status":503,"code":"starting","message":"starting"}}),
            "starting",
        ),
    ] {
        if expected == "unsupported_native_version" {
            value["version"] = 2.into();
        } else if expected == "native_grant_context_unavailable" {
            value["grant_context"] = false.into();
        }
        let listener = UnixListener::bind(&fixture.endpoint).unwrap();
        std::fs::set_permissions(&fixture.endpoint, Permissions::from_mode(0o600)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let inode = std::fs::metadata(&fixture.endpoint).unwrap().ino();
        let reply = thread::spawn(move || {
            let deadline = Instant::now() + LIMIT;
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {}
                    Err(error) => panic!("foreign native listener: {error}"),
                }
                assert!(
                    Instant::now() < deadline,
                    "native discovery never connected"
                );
                thread::sleep(Duration::from_millis(5));
            };
            stream.set_read_timeout(Some(LIMIT)).unwrap();
            stream.set_write_timeout(Some(LIMIT)).unwrap();
            let mut head = Vec::new();
            while !head.ends_with(b"\r\n\r\n") {
                let mut byte = [0];
                stream.read_exact(&mut byte).unwrap();
                head.extend(byte);
                assert!(head.len() < 8192);
            }
            assert!(head.starts_with(b"GET /zg/v1/info HTTP/1.1\r\n"));
            let body = serde_json::to_vec(&value).unwrap();
            write!(stream, "HTTP/1.1 {status} Test\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
            stream.write_all(&body).unwrap();
            listener
        });
        let mut web = fixture.web();
        assert!(!web.wait().success());
        assert!(web.errors().contains(expected), "{}", web.errors());
        assert!(web.output.try_iter().next().is_none());
        let listener = reply.join().unwrap();
        assert_eq!(std::fs::metadata(&fixture.endpoint).unwrap().ino(), inode);
        let probe = UnixStream::connect(&fixture.endpoint).unwrap();
        assert!(listener.accept().is_ok(), "foreign listener was retired");
        drop(probe);
        fixture.local_untouched();
        drop(listener);
        std::fs::remove_file(&fixture.endpoint).unwrap();
    }
    let listener = UnixListener::bind(&fixture.endpoint).unwrap();
    std::fs::set_permissions(&fixture.endpoint, Permissions::from_mode(0o666)).unwrap();
    let inode = std::fs::metadata(&fixture.endpoint).unwrap().ino();
    let mut unsafe_peer = fixture.web();
    assert!(!unsafe_peer.wait().success());
    assert!(
        unsafe_peer.errors().contains("unsafe_endpoint_socket"),
        "{}",
        unsafe_peer.errors()
    );
    assert!(unsafe_peer.output.try_iter().next().is_none());
    assert_eq!(std::fs::metadata(&fixture.endpoint).unwrap().ino(), inode);
    fixture.local_untouched();
    drop(listener);
}

#[cfg(all(
    feature = "cpu",
    feature = "text",
    feature = "cache",
    feature = "model-qwen35"
))]
#[test]
#[ignore = "existing authorized local Qwen 0.8B GGUF; run alone with --exact; no download"]
fn learned_attached_web_preserves_original_registration_output_and_retirement() {
    use zerogravity::{
        Service,
        client::adapter::Grants,
        models::ModelLoadRequest,
        native::{Endpoint, Server},
        runtime::TextConfig,
    };

    const INFERENCE: Duration = Duration::from_secs(180);
    const PROMPT: &str = "Continue: 1, 2, 3,";
    let source = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/models/qwen35-0.8b/model.gguf"
    ));
    assert!(
        source.is_file(),
        "existing authorized Qwen 0.8B GGUF required"
    );
    let source_path = std::fs::canonicalize(&source).unwrap();
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let fixture = std::sync::Arc::new(Fixture::new());
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let model = tokio::time::timeout(
            INFERENCE,
            client.load(ModelLoadRequest::CpuText {
                declared: vec![("foreground".into(), source)],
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
        let reference = model.reference();
        let expected = tokio::time::timeout(INFERENCE, model.run(PROMPT).chat(false).max_tokens(2))
            .await
            .unwrap()
            .unwrap();
        let original = model.inspect().unwrap();
        let before_completed = original.performance.completed_requests;
        let before_output = original.performance.output_tokens;
        drop(original);
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();
        let host = tokio::time::timeout(
            LIMIT,
            Server::from_adapter(client.restricted(Grants {
                observe: true,
                run: true,
                manage_models: true,
                private_details: true,
                ..Default::default()
            }))
            .serve(endpoint),
        )
        .await
        .unwrap()
        .unwrap();
        let test_fixture = std::sync::Arc::clone(&fixture);
        let test_client = client.clone();
        // Blocking HTTP/process supervision leaves the single native reactor live.
        let exercise = tokio::task::spawn_blocking(move || {
            let mut web = test_fixture.web();
            let browser = web.browser();
            let snapshot = browser.snapshot();
            assert_eq!(snapshot["attached"], true);
            assert_eq!(snapshot["service_id"], reference.service_id().to_string());
            assert_eq!(snapshot["capabilities"]["invoke"], true);
            assert_eq!(snapshot["capabilities"]["unload"], true);
            assert_eq!(snapshot["capabilities"]["settings"], false);
            assert_eq!(snapshot["runtime"]["status"]["loaded_models"], 1);
            assert_eq!(snapshot["runtime"]["status"]["loaded_owners"], 1);
            assert_eq!(snapshot["runtime"]["scheduler"]["context"], 64);
            assert_eq!(snapshot["runtime"]["scheduler"]["output"], 2);
            let owners = snapshot["runtime"]["models"].as_array().unwrap();
            assert_eq!(owners.len(), 1);
            assert_eq!(
                owners[0]["registration_id"],
                reference.registration_id.to_string()
            );
            assert_eq!(owners[0]["aliases"], json!([reference.alias]));
            assert_eq!(owners[0]["lifecycle"], "ready");
            assert_eq!(
                owners[0]["performance"]["completed_requests"],
                before_completed
            );
            assert!(owners[0]["capabilities"]["vocabulary"].as_u64().unwrap() > 0);
            for private in [
                source_path.to_str().unwrap(),
                test_fixture.config.to_str().unwrap(),
                "source_identity",
                PRIVATE,
            ] {
                assert!(
                    !snapshot.to_string().contains(private),
                    "private native metadata exposed"
                );
            }
            let invoke = json!({
                "kind":"invoke", "alias":reference.alias,
                "registration_id":reference.registration_id.to_string(),
                "prompt":PROMPT, "chat":false,
            });
            let mut stale = invoke.clone();
            stale["registration_id"] = json!(reference.registration_id.wrapping_add(1).to_string());
            let receipt = browser.post(&stale);
            assert_eq!(receipt.status, 202);
            let refused = browser.terminal(receipt.json()["id"].as_str().unwrap());
            assert_eq!(refused["state"], "failed", "{refused}");
            assert!(test_client.model(reference.clone()).is_ok());
            assert_eq!(
                browser.snapshot()["runtime"]["models"][0]["performance"]["completed_requests"],
                before_completed
            );

            let receipt = browser.post(&invoke);
            assert_eq!(receipt.status, 202);
            let completed =
                browser.terminal_with_limit(receipt.json()["id"].as_str().unwrap(), INFERENCE);
            assert_eq!(completed["state"], "completed", "{completed}");
            let response = &completed["response"];
            assert_eq!(response["owner"]["alias"], reference.alias);
            assert_eq!(
                response["owner"]["registration_id"],
                reference.registration_id.to_string()
            );
            assert_eq!(response["text"], expected.text());
            assert_eq!(response["clipped"], false);
            assert_eq!(
                response["usage"]["prompt_tokens"],
                expected.usage().prompt_tokens
            );
            assert_eq!(
                response["usage"]["completion_tokens"],
                expected.usage().completion_tokens
            );
            assert_eq!(response["usage"]["finish_reason"], expected.finish_reason);
            let observed = browser.snapshot();
            let performance = &observed["runtime"]["models"][0]["performance"];
            assert_eq!(performance["completed_requests"], before_completed + 1);
            assert_eq!(
                performance["output_tokens"],
                before_output + expected.usage().completion_tokens as u64
            );
            assert_eq!(
                performance["last_completed"]["output_tokens"],
                expected.usage().completion_tokens
            );
            assert_eq!(observed["runtime"]["scheduler"]["active"], 0);

            web.signal();
            assert!(test_client.model(reference.clone()).is_ok());
            assert_eq!(
                native(&test_fixture.endpoint).unwrap().json()["service_id"],
                reference.service_id().to_string()
            );
            test_fixture.local_untouched();

            let mut reattached = test_fixture.web();
            let browser = reattached.browser();
            assert_eq!(
                browser.snapshot()["runtime"]["models"][0]["registration_id"],
                reference.registration_id.to_string()
            );
            let receipt = browser.post(&json!({
                "kind":"unload", "alias":reference.alias,
                "registration_id":reference.registration_id.to_string(), "confirm":true,
            }));
            assert_eq!(receipt.status, 202);
            let retired =
                browser.terminal_with_limit(receipt.json()["id"].as_str().unwrap(), INFERENCE);
            assert_eq!(retired["state"], "completed", "{retired}");
            assert!(test_client.model(reference.clone()).is_err());
            assert_eq!(browser.snapshot()["runtime"]["models"], json!([]));
            reattached.signal();
            assert_eq!(
                native(&test_fixture.endpoint).unwrap().json()["service_id"],
                reference.service_id().to_string()
            );
            test_fixture.local_untouched();
        })
        .await;
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        drop(model);
        drop(client);
        let service_cleanup = tokio::time::timeout(INFERENCE, service.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok(), "native host cleanup failed");
        assert!(!fixture.endpoint.exists());
        assert!(
            service_cleanup.unwrap().is_ok(),
            "original Service cleanup failed"
        );
        exercise.unwrap();
    });
}

#[cfg(feature = "cache")]
#[path = "support/cache_fixture.rs"]
mod cache_fixture;

#[cfg(all(
    feature = "cpu",
    feature = "text",
    feature = "cache",
    feature = "model-qwen35"
))]
#[test]
#[ignore = "existing authorized local Qwen 0.8B GGUF; run alone with --exact; no download"]
fn learned_configured_web_load_uses_host_policy_cache_and_exact_returned_owner() {
    use zerogravity::{
        Service,
        client::{
            ConfigurationTarget,
            adapter::{Grants, ManagementContext},
        },
        native::{Endpoint, Server},
    };
    const INFERENCE: Duration = Duration::from_secs(180);
    const PROMPT: &str = "Continue: 1, 2, 3,";
    let fixture = std::sync::Arc::new(Fixture::new());
    let original = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/models/qwen35-0.8b");
    assert!(
        original.join("model.gguf").is_file(),
        "existing authorized GGUF required"
    );
    let (store, memory) = cache_fixture::cache_store(&fixture.root);
    let digest = cache_fixture::commit_snapshot(
        &original,
        &store,
        &memory,
        zerogravity::cache::ManifestSource::new("huggingface", "fixture/attached-configured", "v1")
            .unwrap(),
        &[],
        None,
    );
    let alias = format!(
        "host-{}",
        fixture.root.file_name().unwrap().to_str().unwrap()
    );
    store.set_by_name_alias(&alias, &digest, false).unwrap();
    drop(store);
    drop(memory);
    let cache_root = fixture.root.join("cache/abird/zerogravity/models");
    assert_ne!(
        cache_root,
        zerogravity::cache::paths::resolve_root(
            None,
            std::env::var_os("XDG_CACHE_HOME").as_deref(),
            std::env::var_os("HOME").as_deref(),
        )
        .unwrap()
    );
    // Host configuration and cache differ from both the browser and process defaults.
    let policy = "run:\n  backend: cpu\n  device: [cpu:0]\n  headroom: '0'\n  task: {context: 64, max_tokens: 2}\nserve:\n  workers: 1\n  active_per_worker: 1\n  max_pending_requests: 4\n  host_mib: 8192\n";
    let configured = format!(
        "schema: zerogravity.pipeline.v2\nmodel:\n  - id: configured\n    target: qwen3.5-0.8b\n    source: by-name:{alias}\n{policy}"
    );
    let multiple = format!(
        "schema: zerogravity.pipeline.v2\nmodel:\n  - id: first\n    target: qwen3.5-0.8b\n    source: by-name:{alias}\n  - id: second\n    target: qwen3.5-0.8b\n    source: by-name:{alias}\n{policy}"
    );
    std::fs::write(&fixture.config, multiple).unwrap();
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let adapter = client.restricted(Grants {
            observe: true, manage_models: true, maintain_cache: true, run: true, private_details: true, ..Default::default()
        }).with_management(ManagementContext {
            configuration: Some(ConfigurationTarget::new(fixture.config.clone(), false).unwrap()),
            cache_root: Some(cache_root),
        });
        let host = Server::from_adapter(adapter).serve(Endpoint::new(fixture.endpoint.clone()).unwrap()).await.unwrap();
        let test_fixture = std::sync::Arc::clone(&fixture);
        let test_client = client.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let mut web = test_fixture.web();
            let browser = web.browser();
            let initial = browser.snapshot();
            assert_eq!(initial["capabilities"]["load"], true);
            assert_eq!(initial["runtime"]["models"], json!([]));
            let quick_run = json!({"kind":"run_source","source":"","prompt":PROMPT,"chat":false});
            // Explicit execution changes and browser-local sources cannot acquire authority.
            let mut overridden = quick_run.clone();
            overridden["execution"] = json!({"backend":"cpu"});
            assert_eq!(browser.post(&overridden).status, 403);
            let mut local = quick_run.clone();
            local["source"] = json!(test_fixture.config.to_str().unwrap());
            assert_eq!(browser.post(&local).status, 400);
            let receipt = browser.post(&quick_run);
            assert_eq!(receipt.status, 202);
            let refused = browser.terminal_with_limit(receipt.json()["id"].as_str().unwrap(), INFERENCE);
            assert_eq!(refused["state"], "failed", "{refused}");
            assert_eq!(browser.snapshot()["runtime"]["models"], json!([]));
            std::fs::write(&test_fixture.config, configured).unwrap();
            let receipt = browser.post(&quick_run);
            assert_eq!(receipt.status, 202);
            let completed = browser.terminal_with_limit(receipt.json()["id"].as_str().unwrap(), INFERENCE);
            assert_eq!(completed["state"], "completed", "{completed}");
            let loaded = test_client.resolve("configured").unwrap();
            let reference = loaded.reference();
            let observed = browser.snapshot();
            assert_eq!(observed["runtime"]["status"]["loaded_owners"], 1);
            assert_eq!(observed["runtime"]["scheduler"]["context"], 64);
            assert_eq!(observed["runtime"]["scheduler"]["output"], 2);
            assert_eq!(observed["runtime"]["scheduler"]["active_limit"], 1);
            assert_eq!(observed["runtime"]["models"][0]["capabilities"]["snapshot"], digest);
            assert_eq!(completed["response"]["owner"]["alias"], reference.alias);
            assert_eq!(completed["response"]["owner"]["registration_id"], reference.registration_id.to_string());
            let expected = loaded.run(PROMPT).chat(false).max_tokens(2).wait().unwrap();
            assert_eq!(completed["response"]["text"], expected.text());
            assert_eq!(completed["response"]["usage"]["prompt_tokens"], expected.usage().prompt_tokens);
            assert_eq!(completed["response"]["usage"]["completion_tokens"], expected.usage().completion_tokens);
            assert_eq!(completed["response"]["usage"]["finish_reason"], expected.finish_reason);
            // Repeated load refuses rather than replacing the original owner.
            let receipt = browser.post(&json!({"kind":"load","source":""}));
            assert_eq!(receipt.status, 202);
            assert_eq!(browser.terminal(receipt.json()["id"].as_str().unwrap())["state"], "failed");
            assert!(test_client.model(reference.clone()).is_ok());
            web.signal();
            assert!(test_client.model(reference.clone()).is_ok());
            test_fixture.local_untouched();
            let mut web = test_fixture.web();
            let browser = web.browser();
            let unload = json!({"kind":"unload","alias":reference.alias,"registration_id":reference.registration_id.to_string(),"confirm":true});
            let receipt = browser.post(&unload);
            assert_eq!(receipt.status, 202);
            assert_eq!(browser.terminal_with_limit(receipt.json()["id"].as_str().unwrap(), INFERENCE)["state"], "completed");
            assert!(test_client.model(reference).is_err());
            let inventory = browser.get("/zg/control/inventory/models");
            assert_eq!(inventory.status, 200);
            let inventory = inventory.json();
            assert_eq!(inventory["cached"].as_array().unwrap().len(), 1);
            assert_eq!(inventory["cached"][0]["digest"], digest);
            assert_eq!(inventory["cached"][0]["payload_verified"], false);
            let source = format!("picked=sha256:{}", inventory["cached"][0]["digest"].as_str().unwrap());
            let receipt = browser.post(&json!({"kind":"load","source":source}));
            assert_eq!(receipt.status, 202);
            assert_eq!(browser.terminal_with_limit(receipt.json()["id"].as_str().unwrap(), INFERENCE)["state"], "completed");
            let selected = test_client.resolve("picked").unwrap().reference();
            assert_eq!(browser.snapshot()["runtime"]["models"][0]["registration_id"], selected.registration_id.to_string());
            web.signal();
            assert!(test_client.model(selected.clone()).is_ok());
            test_client.unload(selected).wait().unwrap();
            test_fixture.local_untouched();
            assert_eq!(test_client.inspect().unwrap().runtime.status.loaded_models, 0);
        }).await;
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        drop(client);
        let service_cleanup = tokio::time::timeout(INFERENCE, service.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok(), "native host cleanup failed");
        assert!(service_cleanup.unwrap().is_ok(), "original Service cleanup failed");
        exercise.unwrap();
    });
}

#[cfg(all(
    feature = "cpu",
    feature = "text",
    feature = "cache",
    feature = "model-qwen35"
))]
#[test]
fn configured_load_permission_does_not_grant_web_run() {
    use zerogravity::{
        Service,
        client::{
            ConfigurationTarget,
            adapter::{Grants, ManagementContext},
        },
        native::{Endpoint, Server},
    };

    let fixture = std::sync::Arc::new(Fixture::new());
    let cache_root = fixture.host.join("unused-cache");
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
                manage_models: true,
                ..Default::default()
            })
            .with_management(ManagementContext {
                configuration: Some(
                    ConfigurationTarget::new(fixture.config.clone(), false).unwrap(),
                ),
                cache_root: Some(cache_root.clone()),
            });
        let host = Server::from_adapter(adapter)
            .serve(Endpoint::new(fixture.endpoint.clone()).unwrap())
            .await
            .unwrap();
        let test_fixture = std::sync::Arc::clone(&fixture);
        let test_client = client.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let mut web = test_fixture.web();
            let browser = web.browser();
            let snapshot = browser.snapshot();
            assert_eq!(snapshot["capabilities"]["load"], true);
            assert_eq!(snapshot["capabilities"]["invoke"], false);
            assert!(snapshot["action"].is_null());
            assert!(
                test_client
                    .operations()
                    .list(None, 64)
                    .unwrap()
                    .entries
                    .is_empty()
            );

            let refused = browser.post(&json!({
                "kind": "run_source",
                "source": "permission-probe",
                "prompt": "Permission check",
                "chat": false,
            }));
            assert_eq!(refused.status, 403);
            let snapshot = browser.snapshot();
            assert!(snapshot["action"].is_null());
            assert!(snapshot["web_action"].is_null());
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
            assert!(!cache_root.exists());
            test_fixture.local_untouched();

            web.signal();
            assert_eq!(native(&test_fixture.endpoint).unwrap().status, 200);
            assert!(
                test_client
                    .operations()
                    .list(None, 64)
                    .unwrap()
                    .entries
                    .is_empty()
            );
            test_fixture.local_untouched();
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
}

#[cfg(feature = "cache")]
#[test]
fn attached_inventory_pages_host_cache_and_preserves_read_only_authority() {
    use zerogravity::{
        Service,
        client::adapter::{Grants, ManagementContext, Query, QueryResult},
        native::{Endpoint, Server},
    };
    const PRIVATE_REPOSITORY: &str = "/private/host-only-model-source";
    const PRIVATE_REVISION: &str = "/private/host-only-revision";
    let fixture = std::sync::Arc::new(Fixture::new());
    let input = fixture.root.join("controlled-input");
    std::fs::create_dir(&input).unwrap();
    for (name, bytes) in [
        (
            "model.gguf",
            b"controlled metadata fixture, no executable model".as_slice(),
        ),
        ("config.json", b"{}".as_slice()),
        ("tokenizer.json", b"{}".as_slice()),
    ] {
        std::fs::write(input.join(name), bytes).unwrap();
    }
    let (store, memory) = cache_fixture::cache_store(&fixture.root);
    let mut digests = Vec::new();
    for index in 0..34 {
        let source = if index == 0 {
            zerogravity::cache::ManifestSource::new("local", PRIVATE_REPOSITORY, PRIVATE_REVISION)
                .unwrap()
        } else {
            zerogravity::cache::ManifestSource::new(
                "huggingface",
                "fixture/host-inventory",
                format!("v{index}"),
            )
            .unwrap()
        };
        digests.push(cache_fixture::commit_snapshot(
            &input,
            &store,
            &memory,
            source,
            &[],
            None,
        ));
    }
    digests.sort();
    assert_eq!(digests.len(), 34);
    drop(store);
    drop(memory);
    let cache_root = fixture.root.join("cache/abird/zerogravity/models");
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
                maintain_cache: true,
                private_details: true,
                ..Default::default()
            })
            .with_management(ManagementContext {
                cache_root: Some(cache_root),
                configuration: None,
            });
        let QueryResult::CacheInventory(expected) = adapter
            .query(Query::CacheInventory {
                after: None,
                limit: 32,
            })
            .unwrap()
        else {
            panic!("cache page");
        };
        let expected = serde_json::to_value(expected.entries).unwrap();
        let host = Server::from_adapter(adapter)
            .serve(Endpoint::new(fixture.endpoint.clone()).unwrap())
            .await
            .unwrap();
        let test_fixture = std::sync::Arc::clone(&fixture);
        let test_client = client.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let mut web = test_fixture.web();
            let browser = web.browser();
            let snapshot = browser.snapshot();
            assert_eq!(snapshot["capabilities"]["model_inventory"], true);
            assert_eq!(snapshot["capabilities"]["devices"], true);
            assert_eq!(snapshot["capabilities"]["cache"], true);
            assert_eq!(snapshot["capabilities"]["load"], false);
            assert_eq!(snapshot["capabilities"]["invoke"], false);
            let first = browser.get("/zg/control/inventory/models");
            assert_eq!(first.status, 200);
            let first = first.json();
            assert_eq!(first["cached"], expected);
            assert_eq!(first["cached"].as_array().unwrap().len(), 32);
            let after = first["next"].as_str().expect("second page");
            assert_eq!(after, digests[31]);
            let second = browser.get(&format!("/zg/control/inventory/models?after={after}"));
            assert_eq!(second.status, 200);
            let second = second.json();
            assert_eq!(second["cached"].as_array().unwrap().len(), 2);
            assert!(second["next"].is_null());
            let actual: Vec<_> = first["cached"]
                .as_array()
                .unwrap()
                .iter()
                .chain(second["cached"].as_array().unwrap())
                .map(|entry| {
                    assert_eq!(entry["payload_verified"], false);
                    assert_eq!(entry["files"], 3);
                    assert_eq!(entry["source_layout"]["weights"], 1);
                    entry["digest"].as_str().unwrap().to_owned()
                })
                .collect();
            assert_eq!(actual, digests);
            for page in [&first, &second] {
                let rendered = page.to_string();
                assert!(!rendered.contains(PRIVATE_REPOSITORY));
                assert!(!rendered.contains(PRIVATE_REVISION));
                assert!(!rendered.contains(test_fixture.client.to_str().unwrap()));
                assert!(!rendered.contains(test_fixture.host.to_str().unwrap()));
                assert_eq!(page["catalog"], json!([]));
                assert_eq!(page["partial"], json!([]));
            }
            let devices = browser.get("/zg/control/inventory/devices");
            assert_eq!(devices.status, 200);
            let devices = devices.json();
            assert!(
                devices["observed_unix_ms"]
                    .as_str()
                    .unwrap()
                    .parse::<u64>()
                    .unwrap()
                    > 0
            );
            assert!(!devices["devices"].as_array().unwrap().is_empty());
            for device in devices["devices"].as_array().unwrap() {
                assert!(device["id"].is_string());
                assert!(device.get("ordinal").is_none());
                assert!(device.get("compute_capability").is_none());
            }
            for route in [
                "/zg/control/inventory/models?after=../private",
                "/zg/control/inventory/models?after=",
                "/zg/control/inventory/models?limit=999",
            ] {
                assert_eq!(browser.get(route).status, 400);
            }
            for route in [
                "/zg/control/inventory/models",
                "/zg/control/inventory/devices",
            ] {
                assert_eq!(browser.request(route, None, false, "").status, 401);
                assert_eq!(
                    browser
                        .request(route, None, true, "http://127.0.0.1:1")
                        .status,
                    403
                );
            }
            for request in [
                json!({"kind":"check_fit","digest":digests[0],"device":"cpu:0"}),
                json!({"kind":"load_on_device","digest":digests[0],"device":"cpu:0"}),
            ] {
                assert_eq!(browser.post(&request).status, 403);
            }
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
            test_fixture.local_untouched();
            web.signal();
            assert_eq!(native(&test_fixture.endpoint).unwrap().status, 200);
            test_fixture.local_untouched();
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
}

#[cfg(feature = "cache")]
#[test]
fn attached_cache_maintenance_preserves_exact_host_effects_and_reader_holds() {
    use zerogravity::{
        Service,
        cache::{CacheOptions, CacheStore, FileRole, ManifestSource},
        client::{
            ControlClient,
            adapter::{Grants, ManagementContext, ManagementOutcome, TaskOperationState},
        },
        native::{Endpoint, Server},
        service::{OperationKind, OperationState},
    };
    let fixture = std::sync::Arc::new(Fixture::new());
    let input = fixture.root.join("controlled-maintenance");
    std::fs::create_dir(&input).unwrap();
    std::fs::write(input.join("config.json"), b"{}\n").unwrap();
    let (store, memory) = cache_fixture::cache_store(&fixture.root);
    let mut digests = Vec::new();
    for index in 0..3 {
        digests.push(cache_fixture::commit_components(
            &input,
            &store,
            &memory,
            ManifestSource::new("local", "/private/maintenance-input", format!("v{index}"))
                .unwrap(),
            &[("config.json", FileRole::Config)],
            (index == 2).then_some("protected"),
        ));
    }
    drop(store);
    drop(memory);
    let cache_root = fixture.root.join("cache/abird/zerogravity/models");
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let adapter = client.restricted(Grants {
            observe: true, maintain_cache: true, ..Default::default()
        }).with_management(ManagementContext {
            cache_root: Some(cache_root.clone()), configuration: None,
        });
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();
        let host = Server::from_adapter(adapter).serve(endpoint.clone()).await.unwrap();
        let test_fixture = std::sync::Arc::clone(&fixture);
        let test_client = client.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let store = CacheStore::open_existing(CacheOptions::new(Some(cache_root), 16 * 1024u64.pow(3))).unwrap();
            let (victim, alias_target, protected) = (&digests[0], &digests[1], &digests[2]);
            let mut web = test_fixture.web();
            let browser = web.browser();
            let snapshot = browser.snapshot();
            assert_eq!(snapshot["capabilities"]["cache"], true);
            for action in ["inspect", "verify", "alias", "reclaim"] {
                assert_eq!(snapshot["capabilities"]["cache_actions"][action], true);
            }
            assert_eq!(snapshot["capabilities"]["load"], false);
            assert_eq!(snapshot["capabilities"]["invoke"], false);
            let perform = |browser: &Browser, request: Value| {
                let receipt = browser.post(&request);
                assert_eq!(receipt.status, 202, "{request}: {:?}", receipt.body);
                let result = browser.terminal(receipt.json()["id"].as_str().unwrap());
                let rendered = result.to_string();
                assert!(!rendered.contains("/private/maintenance-input"));
                assert!(!rendered.contains(test_fixture.client.to_str().unwrap()));
                assert!(!rendered.contains(test_fixture.host.to_str().unwrap()));
                result
            };
            for request in [
                json!({"kind":"remove","digest":victim}),
                json!({"kind":"remove","digest":victim,"confirm":false}),
                json!({"kind":"inspect","digest":"../private"}),
                json!({"kind":"verify","digest":"A".repeat(64)}),
                json!({"kind":"alias","digest":victim,"name":"../alias"}),
            ] {
                assert_eq!(browser.post(&request).status, 400);
            }
            let inspect = json!({"kind":"inspect","digest":victim});
            assert_eq!(browser.request("/zg/control/actions", Some(&inspect), false, &format!("http://{}", browser.address)).status, 401);
            assert_eq!(browser.request("/zg/control/actions", Some(&inspect), true, "http://127.0.0.1:1").status, 403);
            assert!(test_client.operations().list(None, 64).unwrap().entries.is_empty());
            let inspected = perform(&browser, inspect);
            assert_eq!(inspected["state"], "completed", "{inspected}");
            assert_eq!(inspected["cache"]["kind"], "cached");
            assert_eq!(inspected["cache"]["snapshot"], *victim);
            assert_eq!(inspected["cache"]["payload_verified"], false);
            assert_eq!(inspected["cache"]["files"], 1);
            assert_eq!(inspected["cache"]["bytes"], 3);
            let verified = perform(&browser, json!({"kind":"verify","digest":victim}));
            assert_eq!(verified["state"], "completed", "{verified}");
            assert_eq!(verified["cache"]["snapshot"], *victim);
            assert_eq!(verified["cache"]["payload_verified"], true);
            let inventory = browser.get("/zg/control/inventory/models").json();
            assert!(inventory["cached"].as_array().unwrap().iter().all(|row| row["payload_verified"] == false));

            let preview = perform(&browser, json!({"kind":"removal_preview","digest":victim}));
            assert_eq!(preview["state"], "completed", "{preview}");
            assert_eq!(preview["cache"]["status"], "dry_run");
            assert_eq!(preview["cache"]["report"]["snapshot"], *victim);
            assert_eq!(preview["cache"]["report"]["retired"], false);
            // A new original reader after preview must still prevent applying removal.
            let held = store.open_snapshot_descriptors(victim).unwrap();
            let busy = perform(&browser, json!({"kind":"remove","digest":victim,"confirm":true}));
            assert_eq!(busy["state"], "failed", "{busy}");
            assert_eq!(busy["cache"]["status"], "busy");
            assert!(store.list_snapshots().unwrap().contains(victim));
            drop(held);
            let referenced = perform(&browser, json!({"kind":"remove","digest":protected,"confirm":true}));
            assert_eq!(referenced["state"], "failed", "{referenced}");
            assert_eq!(referenced["cache"]["status"], "referenced");
            assert!(referenced["cache"]["references"].as_u64().unwrap() > 0);
            assert!(store.list_snapshots().unwrap().contains(protected));

            let alias = json!({"kind":"alias","digest":alias_target,"name":"observed-host"});
            browser.lose_receipt(&alias);
            let deadline = Instant::now() + LIMIT;
            let aliased = loop {
                let snapshot = browser.snapshot();
                if let Some(id) = snapshot["web_action"].as_str() {
                    let result = browser.terminal(id);
                    if result["cache"]["kind"] == "cache_alias" {
                        break result;
                    }
                }
                assert!(Instant::now() < deadline);
                thread::sleep(Duration::from_millis(5));
            };
            assert_eq!(aliased["state"], "completed", "{aliased}");
            assert_eq!(aliased["cache"]["snapshot"], *alias_target);
            assert_eq!(aliased["cache"]["changed"], true);
            let aliases: Vec<_> = test_client.operations().list(None, 64).unwrap().entries.into_iter()
                .filter(|operation| operation.kind == OperationKind::CacheAlias).collect();
            assert_eq!(aliases.len(), 1, "lost browser receipt replayed native mutation");
            let original = aliases[0].id;
            assert!(matches!(test_client.operations().get(original).unwrap().state, OperationState::Completed(_)));
            let repeated = perform(&browser, alias);
            assert_eq!(repeated["state"], "completed", "{repeated}");
            assert_eq!(repeated["cache"]["changed"], false);
            let conflict = perform(&browser, json!({"kind":"alias","digest":victim,"name":"observed-host"}));
            assert_eq!(conflict["state"], "failed", "{conflict}");
            let before_reconnect: Vec<_> = test_client.operations().list(None, 64).unwrap().entries
                .into_iter().map(|operation| operation.id).collect();
            test_fixture.local_untouched();
            web.signal();
            assert_eq!(native(&test_fixture.endpoint).unwrap().status, 200);
            let mut reconnected = test_fixture.web();
            let browser = reconnected.browser();
            assert_eq!(browser.snapshot()["service_id"], snapshot["service_id"]);
            assert_eq!(
                test_client.operations().list(None, 64).unwrap().entries.into_iter().map(|operation| operation.id).collect::<Vec<_>>(),
                before_reconnect,
                "reconnect must not replay accepted operations"
            );
            let preview = perform(&browser, json!({"kind":"removal_preview","digest":victim}));
            assert_eq!(preview["cache"]["status"], "dry_run");
            let removed = perform(&browser, json!({"kind":"remove","digest":victim,"confirm":true}));
            assert_eq!(removed["state"], "completed", "{removed}");
            assert_eq!(removed["cache"]["status"], "durable");
            assert_eq!(removed["cache"]["report"]["snapshot"], *victim);
            assert_eq!(removed["cache"]["report"]["retired"], true);
            assert!(!store.list_snapshots().unwrap().contains(victim));
            assert!(store.list_snapshots().unwrap().contains(alias_target));
            assert!(store.list_snapshots().unwrap().contains(protected));
            assert_eq!(test_client.inspect().unwrap().runtime.status.loaded_models, 0);
            test_fixture.local_untouched();
            reconnected.signal();
            assert_eq!(native(&test_fixture.endpoint).unwrap().status, 200);
            (original, alias_target.clone())
        }).await;
        let reconnected = ControlClient::connect(&endpoint).await.unwrap();
        if let Ok((original, digest)) = &exercise {
            assert!(matches!(reconnected.operation(*original).await.unwrap().state,
                TaskOperationState::ManagementSucceeded(ManagementOutcome::CacheAlias {snapshot:Some(snapshot),changed:true,..}) if snapshot == *digest));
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

#[test]
fn attached_discovery_uses_host_sources_and_retained_pages_without_acquisition() {
    use zerogravity::{
        Service,
        client::{
            ConfigurationTarget, ControlClient,
            adapter::{Grants, ManagementContext, ManagementOutcome, TaskOperationState},
        },
        discovery::{Kind, Source},
        native::{Endpoint, Server},
        service::OperationKind,
    };
    let fixture = std::sync::Arc::new(Fixture::new());
    let input = fixture.host.join("PRIVATE_DISCOVERY_ROOT");
    std::fs::create_dir(&input).unwrap();
    for index in 0..34 {
        let directory = input.join(format!("model-{index:02}"));
        std::fs::create_dir(&directory).unwrap();
        std::fs::write(directory.join("config.json"), b"{}\n").unwrap();
    }
    std::os::unix::fs::symlink(input.join("model-00"), input.join("ignored-link")).unwrap();
    let held = zerogravity::targets::MODEL_TARGETS
        .iter()
        .find(|target| target.payload_hold && target.repository.is_some())
        .unwrap();
    let sources = vec![
        Source {
            name: "host-local".into(),
            kind: Kind::Local,
            scope: Some(input.to_str().unwrap().into()),
            enabled: true,
        },
        Source {
            name: "approved".into(),
            kind: Kind::HuggingFace,
            scope: Some("Qwen".into()),
            enabled: true,
        },
        Source {
            name: "held".into(),
            kind: Kind::HuggingFace,
            scope: Some(held.repository.unwrap().into()),
            enabled: true,
        },
        Source {
            name: "disabled".into(),
            kind: Kind::Local,
            scope: Some(input.to_str().unwrap().into()),
            enabled: false,
        },
        Source {
            name: "missing".into(),
            kind: Kind::Local,
            scope: Some(input.join("PRIVATE_MISSING_ROOT").to_str().unwrap().into()),
            enabled: true,
        },
    ];
    let mut document: serde_yaml::Value =
        serde_yaml::from_slice(&std::fs::read(&fixture.config).unwrap()).unwrap();
    document["sources"] = serde_yaml::to_value(&sources).unwrap();
    let configured = serde_yaml::to_string(&document).unwrap();
    std::fs::write(&fixture.config, &configured).unwrap();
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
            observe: true, manage_sources: true, private_details: true, ..Default::default()
        }).with_management(ManagementContext {
            configuration: Some(target), cache_root: None,
        })).serve(endpoint.clone()).await.unwrap();
        let test_fixture = fixture.clone();
        let test_client = client.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let mut web = test_fixture.web();
            let browser = web.browser();
            let snapshot = browser.snapshot();
            assert_eq!(snapshot["capabilities"]["source_inventory"], true);
            assert_eq!(snapshot["capabilities"]["acquisition"], false);
            assert_eq!(snapshot["capabilities"]["cache"], false);
            let safe = |value: &Value| {
                let text = value.to_string();
                for private in [PRIVATE, "PRIVATE_DISCOVERY_ROOT", "PRIVATE_MISSING_ROOT", test_fixture.config.to_str().unwrap(), test_fixture.client.to_str().unwrap()] {
                    assert!(!text.contains(private), "private host detail in browser: {value}");
                }
            };
            let inventory = browser.get("/zg/control/inventory/models");
            assert_eq!(inventory.status, 200);
            let inventory = inventory.json();
            safe(&inventory);
            assert_eq!(inventory["sources_available"], true);
            assert!(inventory["cached"].as_array().unwrap().is_empty());
            assert!(inventory["partial"].as_array().unwrap().is_empty());
            let local = inventory["sources"].as_array().unwrap().iter().find(|row| row["name"] == "host-local").unwrap();
            assert_eq!(local["configured"], true);
            assert!(local.get("scope").is_none());
            assert_eq!(inventory["catalog"].as_array().unwrap().len(), zerogravity::targets::MODEL_TARGETS.len());
            assert!(inventory["catalog"].as_array().unwrap().iter().any(|row| row["slug"] == held.slug && row["payload_hold"] == true));
            assert!(inventory["catalog"].as_array().unwrap().iter().all(|row| row.get("recipe").is_none_or(Value::is_null)));
            assert_eq!(browser.get("/zg/control/inventory/models").status, 200);
            assert!(test_client.operations().list(None, 64).unwrap().entries.is_empty(), "cold inventory retained operations");
            let browse = |source: &str, query: &str, page: usize, online: bool| json!({
                "kind":"browse","source":source,"query":query,"page":page,"cursor":null,"online":online
            });
            for request in [
                browse("approved", "", 0, true),
                json!({"kind":"repository","locator":"hf:Qwen/Qwen3.5-0.8B"}),
                json!({"kind":"save_sources","expected":[],"entries":[]}),
            ] {
                assert_eq!(browser.post(&request).status, 403, "{request}");
            }
            assert_eq!(browser.request("/zg/control/actions", Some(&browse("host-local", "", 0, false)), false, &format!("http://{}", browser.address)).status, 401);
            assert_eq!(browser.request("/zg/control/actions", Some(&browse("host-local", "", 0, false)), true, "http://127.0.0.1:1").status, 403);
            assert!(test_client.operations().list(None, 64).unwrap().entries.is_empty());
            let perform = |request: Value| {
                let accepted = browser.post(&request);
                assert_eq!(accepted.status, 202, "{request}: {:?}", accepted.body);
                let result = browser.terminal(accepted.json()["id"].as_str().unwrap());
                safe(&result);
                result
            };
            let first = perform(browse("host-local", "", 0, false));
            assert_eq!(first["state"], "completed", "{first}");
            assert_eq!(first["discovery"]["source"], "host-local");
            assert_eq!(first["discovery"]["page"], 0);
            assert_eq!(first["discovery"]["online"], false);
            let entries = first["discovery"]["result"]["entries"].as_array().unwrap();
            assert_eq!(entries.len(), 30);
            assert_eq!(entries[0]["name"], "model-00");
            assert_eq!(entries[29]["name"], "model-29");
            assert!(entries.iter().all(|row| row["locator"] == "" && row["payload_hold"] == false));
            assert_eq!(first["discovery"]["result"]["more"], true);
            let second = perform(browse("host-local", "", 1, false));
            assert_eq!(second["state"], "completed", "{second}");
            let entries = second["discovery"]["result"]["entries"].as_array().unwrap();
            assert_eq!(entries.len(), 4);
            assert_eq!(entries[0]["name"], "model-30");
            assert_eq!(entries[3]["name"], "model-33");
            assert_eq!(second["discovery"]["result"]["more"], false);
            let filtered = perform(browse("host-local", "model-33", 0, false));
            assert_eq!(filtered["discovery"]["query"], "model-33");
            assert_eq!(filtered["discovery"]["result"]["entries"].as_array().unwrap().len(), 1);
            let held_page = perform(browse("held", "", 0, false));
            assert_eq!(held_page["state"], "completed", "{held_page}");
            assert_eq!(held_page["discovery"]["result"]["entries"][0]["payload_hold"], true);
            assert_eq!(held_page["discovery"]["result"]["entries"][0]["name"], held.repository.unwrap());
            for source in ["disabled", "missing"] {
                let failed = perform(browse(source, "", 0, false));
                assert_eq!(failed["state"], "failed", "{failed}");
                assert!(failed["discovery"].is_null());
            }
            // A lost browser receipt never repeats the accepted native browse.
            let before = test_client.operations().list(None, 64).unwrap().entries;
            browser.lose_receipt(&browse("host-local", "model-32", 0, false));
            let receipt = browser.snapshot()["web_action"].as_str().unwrap().to_owned();
            let recovered = browser.terminal(&receipt);
            safe(&recovered);
            assert_eq!(recovered["state"], "completed", "{recovered}");
            assert_eq!(recovered["discovery"]["query"], "model-32");
            let after = test_client.operations().list(None, 64).unwrap().entries;
            assert_eq!(after.len(), before.len() + 1);
            let original = after.iter().find(|row| !before.iter().any(|old| old.id == row.id)).unwrap();
            assert_eq!(original.kind, OperationKind::Browse);
            let original = original.id;
            let ids: Vec<_> = after.into_iter().map(|row| row.id).collect();
            web.signal();
            assert_eq!(native(&test_fixture.endpoint).unwrap().status, 200);
            let mut reconnected = test_fixture.web();
            let browser = reconnected.browser();
            assert_eq!(browser.snapshot()["service_id"], snapshot["service_id"]);
            assert_eq!(browser.get("/zg/control/inventory/models").status, 200);
            assert_eq!(test_client.operations().list(None, 64).unwrap().entries.into_iter().map(|row| row.id).collect::<Vec<_>>(), ids);
            assert_eq!(test_client.inspect().unwrap().runtime.status.loaded_models, 0);
            assert_eq!(std::fs::read_to_string(&test_fixture.config).unwrap(), configured);
            assert_eq!(std::fs::read_dir(&input).unwrap().count(), 35);
            test_fixture.local_untouched();
            reconnected.signal();
            assert_eq!(native(&test_fixture.endpoint).unwrap().status, 200);
            original
        }).await;
        let reconnected = ControlClient::connect(&endpoint).await.unwrap();
        if let Ok(original) = &exercise {
            assert!(matches!(reconnected.operation(*original).await.unwrap().state,
                TaskOperationState::ManagementSucceeded(ManagementOutcome::Browse { query, entries, .. })
                    if query.query == "model-32" && entries.len() == 1 && entries[0].locator.as_ref().is_some_and(|path| path.contains("PRIVATE_DISCOVERY_ROOT"))));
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

#[test]
fn attached_source_management_preserves_roots_and_original_document_observations() {
    use zerogravity::{
        Service,
        client::{
            ConfigurationTarget, ControlClient, SourceQuery,
            adapter::{Grants, ManagementContext, ManagementOutcome, TaskOperationState},
        },
        discovery::{Kind, Source},
        native::{Endpoint, Server},
        service::{OperationKind, OperationRetention},
    };
    let fixture = std::sync::Arc::new(Fixture::new());
    let kept = fixture.host.join("PRIVATE_KEPT_ROOT");
    let removed = fixture.host.join("PRIVATE_REMOVED_ROOT");
    for root in [&kept, &removed] {
        std::fs::create_dir(root).unwrap();
        std::fs::write(
            root.join("retained-user-file"),
            b"preserve original source bytes\n",
        )
        .unwrap();
    }
    let cached = fixture.host.join("existing-cache");
    std::fs::create_dir(&cached).unwrap();
    std::fs::write(
        cached.join("retained-reference"),
        b"preserve original cache reference\n",
    )
    .unwrap();
    let original_sources = vec![
        Source {
            name: "kept".into(),
            kind: Kind::Local,
            scope: Some(kept.to_str().unwrap().into()),
            enabled: true,
        },
        Source {
            name: "removed".into(),
            kind: Kind::Local,
            scope: Some(removed.to_str().unwrap().into()),
            enabled: true,
        },
        Source {
            name: "upstream".into(),
            kind: Kind::HuggingFace,
            scope: Some("Qwen".into()),
            enabled: true,
        },
    ];
    let mut document: serde_yaml::Value =
        serde_yaml::from_slice(&std::fs::read(&fixture.config).unwrap()).unwrap();
    document["sources"] = serde_yaml::to_value(&original_sources).unwrap();
    std::fs::write(&fixture.config, serde_yaml::to_string(&document).unwrap()).unwrap();
    let target = ConfigurationTarget::new(fixture.config.clone(), false).unwrap();
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let service = Service::builder().operation_retention(OperationRetention {
            max_count: 8, max_bytes: 4 * 1024 * 1024, ttl: Duration::from_secs(600),
        }).build().await.unwrap();
        let client = service.client();
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();
        let host = Server::from_adapter(client.restricted(Grants {
            observe: true, manage_sources: true, private_details: true, ..Default::default()
        }).with_management(ManagementContext {
            configuration: Some(target.clone()), cache_root: None,
        })).serve(endpoint.clone()).await.unwrap();
        let test_fixture = fixture.clone();
        let test_client = client.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let mut web = test_fixture.web();
            let browser = web.browser();
            let snapshot = browser.snapshot();
            assert_eq!(snapshot["capabilities"]["source_management"], true);
            assert_eq!(snapshot["capabilities"]["acquisition"], false);
            let safe = |value: &Value| {
                let text = value.to_string();
                for private in [PRIVATE, "PRIVATE_KEPT_ROOT", "PRIVATE_REMOVED_ROOT", test_fixture.config.to_str().unwrap(), test_fixture.client.to_str().unwrap()] {
                    assert!(!text.contains(private), "private source detail in browser: {value}");
                }
            };
            let perform = |browser: &Browser, request: Value| {
                let accepted = browser.post(&request);
                assert_eq!(accepted.status, 202, "{request}: {:?}", accepted.body);
                let result = browser.terminal(accepted.json()["id"].as_str().unwrap());
                safe(&result);
                result
            };
            let read = |browser: &Browser| {
                let result = perform(browser, json!({"kind":"read_sources"}));
                assert_eq!(result["state"], "completed", "{result}");
                assert_eq!(result["discovery"]["kind"], "sources");
                assert_eq!(result["discovery"]["observed"].as_str().unwrap().len(), 32);
                result["discovery"].clone()
            };
            let replace = |observed: &Value, entries: Value| json!({"kind":"replace_sources","observed":observed,"entries":entries});
            let source_rows = || {
                let document: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&test_fixture.config).unwrap()).unwrap();
                assert_eq!(document["run"]["task"]["prompt"].as_str(), Some(PRIVATE));
                serde_yaml::from_value::<Vec<Source>>(document["sources"].clone()).unwrap()
            };
            let observed = read(&browser);
            let rows = observed["entries"].as_array().unwrap();
            assert_eq!(rows.len(), 3);
            assert!(rows.iter().filter(|row| row["kind"]=="local").all(|row| row["scope"].is_null()));
            assert_eq!(rows[2]["scope"], "Qwen");
            let before = std::fs::read(&test_fixture.config).unwrap();
            let operations_before = test_client.operations().list(None, 8).unwrap().entries.len();
            for request in [
                json!({"kind":"replace_sources","observed":"BAD","entries":[]}),
                json!({"kind":"replace_sources","observed":observed["observed"],"entries":[{"name":"kept","kind":"local","enabled":true,"configured":true}]}),
                json!({"kind":"replace_sources","observed":observed["observed"],"entries":(0..65).map(|index| json!({"name":format!("source-{index}"),"kind":"hugging_face","enabled":true})).collect::<Vec<_>>()}),
            ] {
                assert_eq!(browser.post(&request).status, 400, "{request}");
            }
            assert_eq!(browser.request("/zg/control/actions", Some(&json!({"kind":"read_sources"})), false, &format!("http://{}",browser.address)).status, 401);
            assert_eq!(browser.request("/zg/control/actions", Some(&json!({"kind":"read_sources"})), true, "http://127.0.0.1:1").status, 403);
            for entry in [
                json!({"name":"new-local","kind":"local","enabled":true}),
                json!({"name":"renamed-local","kind":"local","enabled":true}),
                json!({"name":"kept","kind":"local","scope":"/not-authorized","enabled":true}),
                json!({"name":"kept","kind":"github","scope":"owner/repository","enabled":true}),
                json!({"name":"upstream","kind":"local","enabled":true}),
            ] {
                let response = browser.post(&replace(&observed["observed"], json!([entry])));
                if response.status == 202 {
                    let refused = browser.terminal(response.json()["id"].as_str().unwrap());
                    safe(&refused);
                    assert_eq!(refused["state"], "failed", "{refused}");
                } else {
                    assert!(matches!(response.status, 400 | 403));
                }
                assert_eq!(std::fs::read(&test_fixture.config).unwrap(), before);
            }
            assert_eq!(test_client.operations().list(None, 8).unwrap().entries.len(), operations_before, "invalid source edit admitted a native mutation");
            let proposed = json!([
                {"name":"kept","kind":"local","enabled":false},
                {"name":"removed","kind":"local","enabled":true},
                {"name":"renamed-upstream","kind":"github","scope":"owner/repository","enabled":true},
                {"name":"extra","kind":"hugging_face","scope":"Qwen","enabled":true}
            ]);
            let updated = perform(&browser, replace(&observed["observed"], proposed.clone()));
            assert_eq!(updated["state"], "completed", "{updated}");
            let rows = source_rows();
            assert_eq!(rows.len(), 4);
            assert_eq!(rows[0].scope.as_deref(), kept.to_str());
            assert!(!rows[0].enabled);
            assert_eq!(rows[1].scope.as_deref(), removed.to_str());
            assert_eq!(rows[2].name, "renamed-upstream");
            assert_eq!(rows[2].kind, Kind::Github);
            let after = std::fs::read(&test_fixture.config).unwrap();
            let stale = perform(&browser, replace(&observed["observed"], proposed.clone()));
            assert_eq!(stale["state"], "failed", "{stale}");
            assert_eq!(std::fs::read(&test_fixture.config).unwrap(), after);

            let pinned = read(&browser);
            let external = [std::fs::read(&test_fixture.config).unwrap(), b"\n# external exact-byte edit\n".to_vec()].concat();
            std::fs::write(&test_fixture.config, &external).unwrap();
            let stale = perform(&browser, replace(&pinned["observed"], proposed.clone()));
            assert_eq!(stale["state"], "failed", "{stale}");
            assert_eq!(std::fs::read(&test_fixture.config).unwrap(), external);
            let wrong = test_client.sources(target.clone()).browse(SourceQuery { source:"extra".into(), ..Default::default() });
            let wrong_id = wrong.id().unwrap();
            wrong.wait().unwrap();
            let wrong_token = json!(format!("{:016x}{:016x}",wrong_id.service_id(),wrong_id.sequence()));
            let wrong = perform(&browser, replace(&wrong_token, proposed.clone()));
            assert_eq!(wrong["state"], "failed", "{wrong}");
            let foreign_token = json!(format!("{:016x}{:016x}",wrong_id.service_id()^1,wrong_id.sequence()));
            let foreign = perform(&browser, replace(&foreign_token, proposed.clone()));
            assert_eq!(foreign["state"], "failed", "{foreign}");
            assert_eq!(std::fs::read(&test_fixture.config).unwrap(), external);

            let expired = read(&browser);
            for _ in 0..8 {
                test_client.sources(target.clone()).list().wait().unwrap();
            }
            let count = test_client.operations().list(None, 8).unwrap().entries.len();
            assert_eq!(count, 8);
            let refused = perform(&browser, replace(&expired["observed"], proposed.clone()));
            assert_eq!(refused["state"], "failed", "{refused}");
            assert_eq!(test_client.operations().list(None, 8).unwrap().entries.len(), count);
            assert_eq!(std::fs::read(&test_fixture.config).unwrap(), external);

            let fresh = read(&browser);
            let final_rows = json!([
                {"name":"kept","kind":"local","enabled":true},
                {"name":"renamed-upstream","kind":"github","scope":"another/repository","enabled":false},
                {"name":"extra","kind":"hugging_face","scope":"Qwen","enabled":true}
            ]);
            let before = test_client.operations().list(None, 8).unwrap().entries;
            browser.lose_receipt(&replace(&fresh["observed"], final_rows));
            let receipt = browser.snapshot()["web_action"].as_str().unwrap().to_owned();
            let recovered = browser.terminal(&receipt);
            safe(&recovered);
            assert_eq!(recovered["state"], "completed", "{recovered}");
            let after = test_client.operations().list(None, 8).unwrap().entries;
            let admitted: Vec<_> = after.iter().filter(|row| !before.iter().any(|old| old.id==row.id)).collect();
            assert_eq!(admitted.len(), 1, "lost receipt replayed source replacement");
            assert_eq!(admitted[0].kind, OperationKind::Sources);
            let original = admitted[0].id;
            let ids: Vec<_> = after.iter().map(|row| row.id).collect();
            let rows = source_rows();
            assert_eq!(rows.len(), 3);
            assert_eq!(rows[0].scope.as_deref(), kept.to_str());
            assert!(rows[0].enabled);
            assert!(!rows.iter().any(|row| row.name=="removed"));
            assert_eq!(rows[1].scope.as_deref(), Some("another/repository"));
            assert!(!rows[1].enabled);
            for root in [&kept, &removed] {
                assert_eq!(std::fs::read(root.join("retained-user-file")).unwrap(), b"preserve original source bytes\n");
            }
            assert_eq!(std::fs::read(cached.join("retained-reference")).unwrap(), b"preserve original cache reference\n");
            assert_eq!(test_client.inspect().unwrap().runtime.status.loaded_models, 0);
            test_fixture.local_untouched();
            web.signal();
            assert_eq!(native(&test_fixture.endpoint).unwrap().status, 200);
            let mut reconnected = test_fixture.web();
            let browser = reconnected.browser();
            assert_eq!(browser.snapshot()["service_id"], snapshot["service_id"]);
            assert_eq!(browser.get("/zg/control/inventory/models").status, 200);
            assert_eq!(test_client.operations().list(None, 8).unwrap().entries.into_iter().map(|row| row.id).collect::<Vec<_>>(), ids);
            test_fixture.local_untouched();
            reconnected.signal();
            assert_eq!(native(&test_fixture.endpoint).unwrap().status, 200);
            (original, kept)
        }).await;
        let reconnected = ControlClient::connect(&endpoint).await.unwrap();
        if let Ok((original, root)) = &exercise {
            assert!(matches!(reconnected.operation(*original).await.unwrap().state,
                TaskOperationState::ManagementSucceeded(ManagementOutcome::Sources(entries))
                    if entries.len()==3 && entries[0].scope.as_deref()==root.to_str()));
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

#[cfg(any(
    feature = "acquisition",
    all(feature = "cpu", feature = "model-qwen35", feature = "serve")
))]
fn browser_smoke(browser: &Browser, fixture_root: &Path, mode: &str, marker: &str) {
    use std::os::unix::process::CommandExt;
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("web/src/browser-smoke.mjs");
    let mut child = Command::new("node")
        .arg(script)
        .arg(env!("CARGO_BIN_EXE_zerogravity"))
        .arg(mode)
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
    let deadline = Instant::now() + Duration::from_secs(180);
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
            panic!("rendered browser exceeded deadline");
        }
        thread::sleep(Duration::from_millis(20));
    };
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(!stdout.contains(&browser.key) && !stderr.contains(&browser.key));
    assert!(status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains(marker), "{stdout}");
    println!("{stdout}");
}
