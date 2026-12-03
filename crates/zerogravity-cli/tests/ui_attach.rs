//! UI bootstrap chooses one native owner before presentation or local policy IO.
#![cfg(all(feature = "web", feature = "native", any(target_os = "linux", windows)))]

#[path = "support/foreground.rs"]
mod foreground;

use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpStream},
    path::{Path, PathBuf},
    process::{Child, ExitStatus, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver},
    },
    thread,
    time::{Duration, Instant},
};
#[cfg(unix)]
use std::{
    fs::Permissions,
    net::TcpListener,
    os::unix::{
        fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
        net::{UnixListener, UnixStream},
    },
};

use zerogravity::native::{Connection, Endpoint};

const LIMIT: Duration = Duration::from_secs(10);
const LOCAL_SETTINGS: &[u8] = b"INVALID_CLIENT_LOCAL_YAML: [\n";

struct Fixture {
    root: PathBuf,
    host: PathBuf,
    client: PathBuf,
    runtime: PathBuf,
    endpoint: PathBuf,
    local_config: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "zg-ui-attach-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let host = root.join("host");
        let client = root.join("client");
        let runtime = root.join("runtime");
        for directory in [&root, &host, &client, &runtime] {
            std::fs::create_dir(directory).unwrap();
            #[cfg(unix)]
            std::fs::set_permissions(directory, Permissions::from_mode(0o700)).unwrap();
        }
        let local_config = client.join("config/abird/zerogravity/config.yaml");
        std::fs::create_dir_all(local_config.parent().unwrap()).unwrap();
        std::fs::write(&local_config, LOCAL_SETTINGS).unwrap();
        #[cfg(unix)]
        let endpoint = root.join("service.sock");
        #[cfg(windows)]
        let endpoint = Endpoint::for_instance(root.file_name().unwrap().to_str().unwrap())
            .unwrap()
            .path()
            .to_owned();
        Self {
            endpoint,
            root,
            host,
            client,
            runtime,
            local_config,
        }
    }

    fn spawn(&self, home: &Path, args: &[&str]) -> Process {
        self.spawn_runtime(home, args, &self.runtime)
    }

    fn spawn_runtime(&self, home: &Path, args: &[&str], runtime: &Path) -> Process {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let stderr = self
            .root
            .join(format!("stderr-{}", NEXT.fetch_add(1, Ordering::Relaxed)));
        let mut child = foreground::command()
            .args(args)
            .current_dir(home)
            .env("HOME", home)
            .env("XDG_CONFIG_HOME", home.join("config"))
            .env("XDG_DATA_HOME", home.join("data"))
            .env("XDG_CACHE_HOME", home.join("cache"))
            .env("XDG_STATE_HOME", home.join("state"))
            .env("XDG_RUNTIME_DIR", runtime)
            .env("ZEROGRAVITY_LOG_FILE", stderr.with_extension("jsonl"))
            .env("ZEROGRAVITY_LOG_FORMAT", "jsonl")
            .env("ZEROGRAVITY_LOG_LEVEL", "info")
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

    #[cfg(unix)]
    fn daemon(&self) -> Process {
        self.spawn(
            &self.host,
            &["daemon", "--endpoint", self.endpoint.to_str().unwrap()],
        )
    }

    fn ready(&self, process: &mut Process, endpoint: &Path) -> Value {
        let deadline = Instant::now() + LIMIT;
        loop {
            if let Ok(info) = native(endpoint) {
                return info;
            }
            assert!(
                process.child.try_wait().unwrap().is_none(),
                "native owner exited: {}",
                process.errors()
            );
            assert!(Instant::now() < deadline, "{}", process.errors());
            thread::sleep(Duration::from_millis(5));
        }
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
        for name in ["data", "cache"] {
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

    fn host_retirements(&self) -> usize {
        std::fs::read_to_string(self.stderr.with_extension("jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .filter(|record| record["event"]["message"] == "Web control host retired")
            .count()
    }

    fn wait(&mut self) -> ExitStatus {
        let deadline = Instant::now() + LIMIT;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                if let Some(reader) = self.reader.take() {
                    foreground::join_reader(reader, deadline).expect("UI stdout");
                }
                return status;
            }
            assert!(
                Instant::now() < deadline,
                "UI exit deadline: {}",
                self.errors()
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn signal(&mut self) {
        foreground::interrupt(&mut self.child);
        // Keep stdin open; owner shutdown cannot depend on peer EOF.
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
        assert!(key.bytes().all(|byte| byte.is_ascii_hexdigit()));
        Browser {
            address,
            key: key.to_owned(),
        }
    }

    #[cfg(unix)]
    fn refused(&mut self, expected: &str) {
        assert!(!self.wait().success());
        assert!(self.errors().contains(expected), "{}", self.errors());
        assert!(!self.errors().contains("native control ready"));
        assert!(self.output.try_iter().next().is_none());
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        self.child.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(reader) = self.reader.take() {
            let _ = foreground::join_reader(reader, Instant::now() + LIMIT);
        }
    }
}

fn response(mut stream: impl Read) -> Result<(u16, Value), String> {
    let mut bytes = Vec::new();
    stream
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    assert!(bytes.len() < 5 * 1024 * 1024);
    let end = bytes
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or("HTTP response headers")?;
    let head = std::str::from_utf8(&bytes[..end]).unwrap();
    let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    let value = serde_json::from_slice(&bytes[end + 4..]).map_err(|error| error.to_string())?;
    Ok((status, value))
}

fn native(endpoint: &Path) -> Result<Value, zerogravity::native::Error> {
    let endpoint = Endpoint::new(endpoint)?;
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let connection = tokio::time::timeout(LIMIT, Connection::connect(&endpoint))
                .await
                .expect("native discovery deadline")?;
            Ok(json!(connection.info()))
        })
}

struct Browser {
    address: SocketAddr,
    key: String,
}
impl Browser {
    fn snapshot(&self) -> Value {
        self.get("/zg/control/snapshot")
    }

    fn get(&self, path: &str) -> Value {
        let mut stream = TcpStream::connect(self.address).unwrap();
        stream.set_read_timeout(Some(LIMIT)).unwrap();
        stream.set_write_timeout(Some(LIMIT)).unwrap();
        write!(
            stream,
            "GET {path} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nConnection: close\r\n\r\n",
            self.address, self.key
        )
        .unwrap();
        let (status, value) = response(stream).unwrap();
        assert_eq!(status, 200);
        assert!(!value.to_string().contains(&self.key));
        value
    }
}

#[test]
fn automatic_webs_share_one_owner_and_preserve_independent_view_lifetimes() {
    #[cfg(unix)]
    let selections = ["endpoint", "instance", "default"];
    // Unlike an isolated XDG_RUNTIME_DIR, the user's default pipe is not test-owned.
    #[cfg(windows)]
    let selections = ["endpoint"];
    for selection in selections {
        let fixture = Fixture::new();
        let endpoint = match selection {
            "endpoint" => fixture.endpoint.clone(),
            "instance" => fixture.runtime.join("abird/zerogravity/shared.sock"),
            _ => fixture.runtime.join("abird/zerogravity/default.sock"),
        };
        let mut args = vec!["web", "--listen", "127.0.0.1:0"];
        match selection {
            "endpoint" => args.extend(["--endpoint", endpoint.to_str().unwrap()]),
            "instance" => args.extend(["--instance", "shared"]),
            _ => {}
        }
        let mut owner = fixture.spawn(&fixture.host, &args);
        let owner_browser = owner.browser();
        let info = fixture.ready(&mut owner, &endpoint);
        assert!(owner.errors().contains("native control ready"));
        assert_eq!(owner_browser.snapshot()["runtime"]["models"], json!([]));
        #[cfg(unix)]
        let inode = std::fs::metadata(&endpoint).unwrap().ino();

        // Invalid client-local YAML must not be read when a selected host exists.
        let mut observer = fixture.spawn(&fixture.client, &args);
        let browser = observer.browser();
        let snapshot = browser.snapshot();
        assert_eq!(snapshot["attached"], true);
        assert_eq!(snapshot["service_id"], info["service_id"]);
        assert_eq!(snapshot["runtime"]["models"], json!([]));
        assert!(!observer.errors().contains("native control ready"));
        fixture.local_untouched();
        observer.signal();
        assert_eq!(observer.host_retirements(), 0);
        assert_eq!(native(&endpoint).unwrap()["service_id"], info["service_id"]);
        #[cfg(unix)]
        assert_eq!(std::fs::metadata(&endpoint).unwrap().ino(), inode);
        assert!(owner.child.try_wait().unwrap().is_none());
        assert_eq!(owner_browser.snapshot()["runtime"]["models"], json!([]));

        owner.signal();
        assert_eq!(owner.host_retirements(), 1);
        assert!(matches!(
            native(&endpoint),
            Err(zerogravity::native::Error::Io {
                kind: std::io::ErrorKind::NotFound,
                ..
            })
        ));
        #[cfg(unix)]
        assert!(!endpoint.exists());
        fixture.local_untouched();
        assert!(TcpStream::connect(owner_browser.address).is_err());
        assert!(TcpStream::connect(browser.address).is_err());
    }
}

#[test]
fn explicit_embedded_web_does_not_resolve_or_publish_a_native_namespace() {
    let fixture = Fixture::new();
    let unavailable_runtime = fixture.root.join("missing-runtime");
    let mut web = fixture.spawn_runtime(
        &fixture.host,
        &["web", "--embedded", "--listen", "127.0.0.1:0"],
        &unavailable_runtime,
    );
    let browser = web.browser();
    let snapshot = browser.snapshot();
    assert_eq!(snapshot["runtime"]["models"], json!([]));
    let read = cfg!(feature = "cache");
    let maintain = read && cfg!(unix);
    assert_eq!(
        snapshot["capabilities"]["cache_actions"],
        json!({
            "inspect": read, "verify": read, "alias": maintain, "reclaim": maintain,
        })
    );
    let inventory = browser.get("/zg/control/inventory/models");
    assert_eq!(inventory["cached"], json!([]));
    assert_eq!(inventory["warning"].is_null(), read);
    assert!(!fixture.host.join("cache").exists());
    assert!(!unavailable_runtime.exists());
    assert!(!fixture.endpoint.exists());
    assert!(!web.errors().contains("native control ready"));
    web.signal();
    assert!(!unavailable_runtime.exists());
    assert!(TcpStream::connect(browser.address).is_err());
}

#[cfg(unix)]
#[test]
fn automatic_attachment_rejects_host_policy_before_reading_local_configuration() {
    let fixture = Fixture::new();
    let mut daemon = fixture.daemon();
    let info = fixture.ready(&mut daemon, &fixture.endpoint);
    let inode = std::fs::metadata(&fixture.endpoint).unwrap().ino();
    for policy in [
        vec!["--offline"],
        vec!["--config", fixture.local_config.to_str().unwrap()],
        vec!["--profile", "missing"],
        vec!["--allow", "manage_settings"],
    ] {
        let mut args = vec![
            "web",
            "--endpoint",
            fixture.endpoint.to_str().unwrap(),
            "--listen",
            "127.0.0.1:0",
        ];
        args.extend(policy);
        let mut web = fixture.spawn(&fixture.client, &args);
        web.refused("host creation options");
        assert_eq!(
            native(&fixture.endpoint).unwrap()["service_id"],
            info["service_id"]
        );
        assert_eq!(std::fs::metadata(&fixture.endpoint).unwrap().ino(), inode);
        fixture.local_untouched();
    }
    daemon.signal();
    assert!(!fixture.endpoint.exists());
}

#[cfg(unix)]
fn accept(listener: &UnixListener) -> UnixStream {
    let deadline = Instant::now() + LIMIT;
    loop {
        match listener.accept() {
            Ok((stream, _)) => return stream,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(error) => panic!("foreign native listener: {error}"),
        }
        assert!(Instant::now() < deadline, "UI never probed native endpoint");
        thread::sleep(Duration::from_millis(5));
    }
}

#[cfg(unix)]
fn read_discovery(stream: &mut UnixStream) {
    stream.set_read_timeout(Some(LIMIT)).unwrap();
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        let mut byte = [0];
        stream.read_exact(&mut byte).unwrap();
        head.extend(byte);
        assert!(head.len() < 8192);
    }
    assert!(head.starts_with(b"GET /zg/v1/info HTTP/1.1\r\n"));
}

#[cfg(unix)]
#[test]
fn automatic_web_refuses_live_errors_and_busy_reservation_without_fallback() {
    let fixture = Fixture::new();
    let args = [
        "web",
        "--endpoint",
        fixture.endpoint.to_str().unwrap(),
        "--listen",
        "127.0.0.1:0",
    ];
    let mut daemon = fixture.daemon();
    let info = fixture.ready(&mut daemon, &fixture.endpoint);
    daemon.signal();
    for (status, mut value, expected) in [
        (200, info, "unsupported_native_version"),
        (
            401,
            json!({"result":null,"error":{"status":401,"code":"unauthorized","message":"unauthorized"}}),
            "unauthorized",
        ),
        (
            503,
            json!({"result":null,"error":{"status":503,"code":"starting","message":"starting"}}),
            "starting",
        ),
    ] {
        if status == 200 {
            value["version"] = 2.into();
        }
        let listener = UnixListener::bind(&fixture.endpoint).unwrap();
        std::fs::set_permissions(&fixture.endpoint, Permissions::from_mode(0o600)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let inode = std::fs::metadata(&fixture.endpoint).unwrap().ino();
        let reply = thread::spawn(move || {
            let mut stream = accept(&listener);
            read_discovery(&mut stream);
            let body = serde_json::to_vec(&value).unwrap();
            stream.set_write_timeout(Some(LIMIT)).unwrap();
            write!(stream, "HTTP/1.1 {status} Test\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
            stream.write_all(&body).unwrap();
            listener
        });
        let mut web = fixture.spawn(&fixture.client, &args);
        web.refused(expected);
        let listener = reply.join().unwrap();
        assert_eq!(std::fs::metadata(&fixture.endpoint).unwrap().ino(), inode);
        fixture.local_untouched();
        drop(listener);
        std::fs::remove_file(&fixture.endpoint).unwrap();
    }

    // A competing creator may own the lifetime lock before its socket appears.
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(fixture.endpoint.with_extension("sock.lock"))
        .unwrap();
    rustix::fs::flock(&lock, rustix::fs::FlockOperation::NonBlockingLockExclusive).unwrap();
    let mut web = fixture.spawn(&fixture.client, &args);
    web.refused("endpoint_busy");
    assert!(!fixture.endpoint.exists());
    fixture.local_untouched();
    drop(lock);
}

#[cfg(unix)]
#[test]
fn signal_interrupts_live_unresponsive_discovery_without_starting_a_local_owner() {
    let fixture = Fixture::new();
    let listener = UnixListener::bind(&fixture.endpoint).unwrap();
    std::fs::set_permissions(&fixture.endpoint, Permissions::from_mode(0o600)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let inode = std::fs::metadata(&fixture.endpoint).unwrap().ino();
    let mut web = fixture.spawn(
        &fixture.client,
        &[
            "web",
            "--endpoint",
            fixture.endpoint.to_str().unwrap(),
            "--listen",
            "127.0.0.1:0",
        ],
    );
    let mut peer = accept(&listener);
    read_discovery(&mut peer);
    // A complete request reached a live peer; retain it without answering.
    web.signal();
    assert!(!web.errors().contains("native control ready"));
    assert!(web.output.try_iter().next().is_none());
    assert_eq!(std::fs::metadata(&fixture.endpoint).unwrap().ino(), inode);
    fixture.local_untouched();
    drop(peer);
    drop(listener);
}

#[cfg(unix)]
#[test]
fn browser_bind_failure_joins_the_reserved_native_owner_before_endpoint_reuse() {
    let fixture = Fixture::new();
    let occupied = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = occupied.local_addr().unwrap().to_string();
    let mut web = fixture.spawn(
        &fixture.host,
        &[
            "web",
            "--endpoint",
            fixture.endpoint.to_str().unwrap(),
            "--listen",
            &address,
        ],
    );
    assert!(!web.wait().success());
    assert!(
        web.errors().contains("native control ready"),
        "{}",
        web.errors()
    );
    assert!(web.output.try_iter().next().is_none());
    assert!(!fixture.endpoint.exists());

    // Reusing the exact namespace proves the failed UI released its lifetime lock.
    let mut replacement = fixture.daemon();
    let info = fixture.ready(&mut replacement, &fixture.endpoint);
    assert!(info["service_id"].is_string());
    assert!(replacement.child.try_wait().unwrap().is_none());
    replacement.signal();
    assert!(!fixture.endpoint.exists());
    assert_eq!(occupied.local_addr().unwrap().to_string(), address);
}
