//! Actual foreground owners and stdio peers; isolated settings, no model sources.
#![cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]

use serde_json::{Value, json};
use std::{
    fs::{File, Permissions},
    io::{BufRead, BufReader, Read, Write},
    os::unix::{fs::PermissionsExt, net::UnixStream},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver},
    },
    thread,
    time::{Duration, Instant},
};

const LIMIT: Duration = Duration::from_secs(10);

struct Fixture {
    root: PathBuf,
    endpoint: PathBuf,
    config: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        #[cfg(target_os = "macos")]
        let base = PathBuf::from("/private/tmp");
        #[cfg(target_os = "linux")]
        let base = std::env::temp_dir();
        let root = base.join(format!(
            "zg-cli-process-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root).unwrap();
        std::fs::set_permissions(&root, Permissions::from_mode(0o700)).unwrap();
        let config = root.join("config.yaml");
        std::fs::write(
            &config,
            format!(
                "{}\n# PRIVATE_PROCESS_SETTINGS\n",
                zerogravity::configuration::INITIAL
            ),
        )
        .unwrap();
        let endpoint = root.join("service.sock");
        Self {
            root,
            endpoint,
            config,
        }
    }

    fn spawn(&self, args: &[&str]) -> Process {
        self.spawn_with_output(args, true)
    }

    fn spawn_with_output(&self, args: &[&str], drain: bool) -> Process {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let stderr = self
            .root
            .join(format!("stderr-{}", NEXT.fetch_add(1, Ordering::Relaxed)));
        let mut child = Command::new(env!("CARGO_BIN_EXE_zerogravity"))
            .args(args)
            .env("HOME", &self.root)
            .env("XDG_CONFIG_HOME", self.root.join("config"))
            .env("XDG_DATA_HOME", self.root.join("data"))
            .env("XDG_CACHE_HOME", self.root.join("cache"))
            .env("XDG_STATE_HOME", self.root.join("state"))
            .env("XDG_RUNTIME_DIR", &self.root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(File::create(&stderr).unwrap())
            .spawn()
            .unwrap();
        let input = child.stdin.take();
        let stdout = child.stdout.take().unwrap();
        let (send, output) = mpsc::channel();
        let (reader, stdout_hold) = if drain {
            let reader = thread::spawn(move || {
                for line in BufReader::new(stdout).lines() {
                    let value = line.map_err(|error| error.to_string()).and_then(|line| {
                        serde_json::from_str(&line).map_err(|error| {
                            format!("stdout is not protocol JSON: {error}: {line}")
                        })
                    });
                    if send.send(value).is_err() {
                        break;
                    }
                }
            });
            (Some(reader), None)
        } else {
            (None, Some(stdout))
        };
        Process {
            child,
            input,
            output,
            reader,
            stdout_hold,
            stderr,
            #[cfg(feature = "mcp")]
            next_id: 1,
        }
    }

    fn daemon(&self) -> Process {
        self.spawn(&[
            "daemon",
            "--endpoint",
            self.endpoint.to_str().unwrap(),
            "--config",
            self.config.to_str().unwrap(),
            "--allow",
            "manage_settings,private_details",
        ])
    }

    fn ready(&self, child: &mut Process) -> Value {
        let deadline = Instant::now() + LIMIT;
        loop {
            if let Ok((200, info)) = http(&self.endpoint, None) {
                return info;
            }
            assert!(
                child.child.try_wait().unwrap().is_none(),
                "owner exited: {}",
                child.errors()
            );
            assert!(
                Instant::now() < deadline,
                "native readiness: {}",
                child.errors()
            );
            thread::sleep(Duration::from_millis(5));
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
    input: Option<ChildStdin>,
    output: Receiver<Result<Value, String>>,
    reader: Option<thread::JoinHandle<()>>,
    stdout_hold: Option<ChildStdout>,
    stderr: PathBuf,
    #[cfg(feature = "mcp")]
    next_id: u64,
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
                "foreground exit deadline: {}",
                self.errors()
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[cfg(feature = "mcp")]
    fn close(&mut self) {
        self.input.take();
        assert!(
            self.wait().success(),
            "foreground failed: {}",
            self.errors()
        );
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
        // Keep stdin open: a joined owner must not wait for its peer to send EOF.
        assert!(
            self.wait().success(),
            "signal cleanup failed: {}",
            self.errors()
        );
    }

    #[cfg(feature = "mcp")]
    fn rpc(&mut self, method: &str, mut params: Value) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        params["_meta"] = json!({
            "io.modelcontextprotocol/protocolVersion":"2026-07-28",
            "io.modelcontextprotocol/clientInfo":{"name":"process-test","version":"1"},
            "io.modelcontextprotocol/clientCapabilities":{},
        });
        let request = json!({"jsonrpc":"2.0","id":id,"method":method,"params":params});
        let input = self.input.as_mut().unwrap();
        writeln!(input, "{request}").map_err(|error| error.to_string())?;
        input.flush().map_err(|error| error.to_string())?;
        let deadline = Instant::now() + LIMIT;
        loop {
            let value = self
                .output
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .map_err(|error| format!("protocol reply: {error}; {}", self.errors()))??;
            if value["id"] == id {
                if !value["error"].is_null() {
                    return Err(value.to_string());
                }
                return Ok(value["result"].clone());
            }
        }
    }

    #[cfg(feature = "mcp")]
    fn service_id(&mut self) -> Result<Value, String> {
        self.rpc("tools/list", json!({}))?;
        let capabilities = self.rpc("tools/call", json!({"name":"capabilities","arguments":{}}))?;
        assert_ne!(capabilities["isError"], true, "{capabilities}");
        Ok(capabilities["structuredContent"]["value"]["service_id"].clone())
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        self.input.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.stdout_hold.take();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

fn http(endpoint: &Path, request: Option<(&str, Value)>) -> Result<(u16, Value), String> {
    let mut stream = UnixStream::connect(endpoint).map_err(|error| error.to_string())?;
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let (method, route, body) = match request {
        Some((route, body)) => ("POST", route, serde_json::to_vec(&body).unwrap()),
        None => ("GET", "/zg/v1/info", Vec::new()),
    };
    write!(stream, "{method} {route} HTTP/1.1\r\nHost: zerogravity.local\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", body.len()).unwrap();
    stream.write_all(&body).unwrap();
    let mut bytes = Vec::new();
    stream
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    let end = bytes
        .windows(4)
        .position(|bytes| bytes == b"\r\n\r\n")
        .ok_or("HTTP headers")?;
    let head = std::str::from_utf8(&bytes[..end]).unwrap();
    let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    let value = serde_json::from_slice(&bytes[end + 4..]).map_err(|error| error.to_string())?;
    Ok((status, value))
}

#[test]
fn daemon_settings_attachment_and_joined_signal_shutdown() {
    let fixture = Fixture::new();
    let mut daemon = fixture.daemon();
    let info = fixture.ready(&mut daemon);
    assert!(info["service_id"].is_string());
    let context = json!({"service_id":info["service_id"]});
    let (status, accepted) = http(&fixture.endpoint, Some(("/zg/v1/commands", json!({
        "context":context, "request":{"kind":"management","command":{"kind":"read_settings"}},
    })))).unwrap();
    assert_eq!(status, 202, "{accepted}");
    assert_eq!(accepted["result"]["kind"], "accepted");
    let id = accepted["result"]["value"].clone();
    let deadline = Instant::now() + LIMIT;
    loop {
        let (status, operation) = http(
            &fixture.endpoint,
            Some((
                "/zg/v1/queries",
                json!({
                    "context":context, "request":{"kind":"operation","id":id},
                }),
            )),
        )
        .unwrap();
        assert_eq!(status, 200, "{operation}");
        let state = &operation["result"]["value"]["state"];
        if state["kind"] == "management_succeeded" {
            assert!(state.to_string().contains("PRIVATE_PROCESS_SETTINGS"));
            break;
        }
        assert!(
            matches!(state["kind"].as_str(), Some("queued" | "running")),
            "{operation}"
        );
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(5));
    }
    #[cfg(feature = "mcp")]
    {
        let mut peer = fixture.spawn(&[
            "mcp",
            "--stdio",
            "--connect",
            fixture.endpoint.to_str().unwrap(),
        ]);
        assert_eq!(peer.service_id().unwrap(), info["service_id"]);
        peer.close();
        assert_eq!(
            http(&fixture.endpoint, None).unwrap().1["service_id"],
            info["service_id"]
        );
    }
    daemon.signal();
    assert!(!fixture.endpoint.exists());
    assert!(
        daemon.output.try_iter().next().is_none(),
        "daemon stdout must remain empty"
    );
    let mut restarted = fixture.daemon();
    assert_ne!(
        fixture.ready(&mut restarted)["service_id"],
        info["service_id"]
    );
    restarted.signal();
    assert!(!fixture.endpoint.exists());
}

#[cfg(feature = "mcp")]
#[test]
fn concurrent_auto_peers_share_one_owner_and_refuse_foreign_endpoint_failures() {
    let fixture = Fixture::new();
    let args = [
        "mcp",
        "--stdio",
        "--endpoint",
        fixture.endpoint.to_str().unwrap(),
    ];
    let mut first = fixture.spawn(&args);
    let mut second = fixture.spawn(&args);
    let first_id = first.service_id();
    let second_id = second.service_id();
    let info = http(&fixture.endpoint, None).unwrap().1;
    assert!(first_id.is_ok() || second_id.is_ok());
    for (peer, result) in [(&mut first, first_id), (&mut second, second_id)] {
        match result {
            Ok(id) => assert_eq!(id, info["service_id"]),
            Err(_) => {
                assert!(!peer.wait().success());
                assert!(peer.errors().contains("endpoint_busy"), "{}", peer.errors());
            }
        }
    }
    let first_owner = first.errors().contains("native control ready");
    let second_owner = second.errors().contains("native control ready");
    assert_ne!(
        first_owner, second_owner,
        "exactly one process owns the endpoint"
    );
    let (owner, attached) = if first_owner {
        (&mut first, &mut second)
    } else {
        (&mut second, &mut first)
    };
    attached.input.take();
    let status = attached.wait();
    assert!(
        status.success() || attached.errors().contains("endpoint_busy"),
        "{}",
        attached.errors()
    );
    assert_eq!(
        http(&fixture.endpoint, None).unwrap().1["service_id"],
        info["service_id"]
    );
    owner.close();
    assert!(!fixture.endpoint.exists());

    // A live foreign listener and unsafe permissions never become owned hosts.
    use std::os::unix::{fs::MetadataExt, net::UnixListener};
    for (status, mut response, expected) in [
        (200, info, "unsupported_native_version"),
        (
            503,
            json!({"result":null,"error":{"status":503,"code":"starting","message":"starting"}}),
            "starting",
        ),
    ] {
        if status == 200 {
            response["version"] = 2.into();
        }
        let listener = UnixListener::bind(&fixture.endpoint).unwrap();
        std::fs::set_permissions(&fixture.endpoint, Permissions::from_mode(0o600)).unwrap();
        let inode = std::fs::metadata(&fixture.endpoint).unwrap().ino();
        let reply = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.set_read_timeout(Some(LIMIT)).unwrap();
            let mut head = Vec::new();
            while !head.ends_with(b"\r\n\r\n") {
                let mut byte = [0];
                stream.read_exact(&mut byte).unwrap();
                head.extend(byte);
                assert!(head.len() < 8192);
            }
            let body = serde_json::to_vec(&response).unwrap();
            write!(stream, "HTTP/1.1 {status} Test\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
            stream.write_all(&body).unwrap();
        });
        let mut peer = fixture.spawn(&args);
        assert!(!peer.wait().success());
        assert!(peer.errors().contains(expected), "{}", peer.errors());
        assert!(!peer.errors().contains("native control ready"));
        reply.join().unwrap();
        assert_eq!(std::fs::metadata(&fixture.endpoint).unwrap().ino(), inode);
        std::fs::remove_file(&fixture.endpoint).unwrap();
    }
    let listener = UnixListener::bind(&fixture.endpoint).unwrap();
    std::fs::set_permissions(&fixture.endpoint, Permissions::from_mode(0o666)).unwrap();
    let mut peer = fixture.spawn(&args);
    assert!(!peer.wait().success());
    assert!(
        peer.errors().contains("unsafe_endpoint_socket"),
        "{}",
        peer.errors()
    );
    assert!(!peer.errors().contains("native control ready"));
    drop(listener);
}

#[cfg(feature = "mcp")]
#[test]
fn mcp_signal_joins_with_open_idle_stdin_and_blocked_stdout() {
    {
        let fixture = Fixture::new();
        let mut peer = fixture.spawn(&["mcp", "--stdio", "--embedded"]);
        assert!(peer.service_id().unwrap().is_string());
        assert!(!fixture.endpoint.exists());
        peer.close();
        assert!(!peer.errors().contains("native control ready"));
    }
    for initialized in [false, true] {
        let fixture = Fixture::new();
        let mut peer = fixture.spawn(&[
            "mcp",
            "--stdio",
            "--endpoint",
            fixture.endpoint.to_str().unwrap(),
        ]);
        let info = fixture.ready(&mut peer);
        if initialized {
            assert_eq!(peer.service_id().unwrap(), info["service_id"]);
        }
        peer.signal();
        assert!(!fixture.endpoint.exists());
    }

    {
        use std::os::unix::{fs::MetadataExt, net::UnixListener};
        let fixture = Fixture::new();
        let listener = UnixListener::bind(&fixture.endpoint).unwrap();
        std::fs::set_permissions(&fixture.endpoint, Permissions::from_mode(0o600)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let inode = std::fs::metadata(&fixture.endpoint).unwrap().ino();
        let mut peer = fixture.spawn(&[
            "mcp",
            "--stdio",
            "--connect",
            fixture.endpoint.to_str().unwrap(),
        ]);
        let deadline = Instant::now() + LIMIT;
        let _accepted = loop {
            match listener.accept() {
                Ok(accepted) => break accepted,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(error) => panic!("foreign endpoint accept: {error}"),
            }
            assert!(
                peer.child.try_wait().unwrap().is_none(),
                "{}",
                peer.errors()
            );
            assert!(
                Instant::now() < deadline,
                "native discovery never connected"
            );
            thread::sleep(Duration::from_millis(5));
        };
        // Discovery has a live peer, but no reply; signals must interrupt its wait.
        peer.signal();
        assert!(!peer.errors().contains("native control ready"));
        assert_eq!(std::fs::metadata(&fixture.endpoint).unwrap().ino(), inode);
    }

    #[cfg(target_os = "linux")]
    {
        let fixture = Fixture::new();
        let mut peer = fixture.spawn_with_output(
            &[
                "mcp",
                "--stdio",
                "--endpoint",
                fixture.endpoint.to_str().unwrap(),
            ],
            false,
        );
        fixture.ready(&mut peer);
        let probe = |pipe: &ChildStdout, code: &str| {
            use std::os::fd::AsFd;
            let fd = pipe.as_fd().try_clone_to_owned().unwrap();
            let output = Command::new("python3")
                .args(["-B", "-c", code])
                .stdin(Stdio::from(fd))
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        };
        probe(
            peer.stdout_hold.as_ref().unwrap(),
            "import fcntl; fcntl.fcntl(0,fcntl.F_SETPIPE_SZ,4096)",
        );
        let mut frames = String::new();
        for id in 1..=8 {
            let request = json!({"jsonrpc":"2.0","id":id,"method":"tools/list","params":{"_meta":{
                "io.modelcontextprotocol/protocolVersion":"2026-07-28",
                "io.modelcontextprotocol/clientCapabilities":{},
            }}});
            frames.push_str(&request.to_string());
            frames.push('\n');
        }
        // Finite input fits an empty Linux pipe, independently of response backpressure.
        assert!(frames.len() <= 4096);
        peer.input
            .as_mut()
            .unwrap()
            .write_all(frames.as_bytes())
            .unwrap();
        probe(
            peer.stdout_hold.as_ref().unwrap(),
            "import array,fcntl,termios,time\ncapacity=fcntl.fcntl(0,fcntl.F_GETPIPE_SZ)\nend=time.monotonic()+2\nwhile True:\n pending=array.array('i',[0]); fcntl.ioctl(0,termios.FIONREAD,pending)\n if pending[0]>=capacity: break\n assert time.monotonic()<end, 'stdout pipe never filled'\n time.sleep(.005)",
        );
        peer.signal();
        assert!(!fixture.endpoint.exists());
    }
}
