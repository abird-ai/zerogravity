//! Actual foreground owners and stdio peers; isolated settings, no model sources.
#![cfg(all(
    feature = "native",
    any(target_os = "linux", target_os = "macos", windows)
))]

#[path = "support/foreground.rs"]
mod foreground;
#[cfg(all(windows, feature = "tui", feature = "mcp"))]
#[path = "support/windows_console.rs"]
mod windows_console;

use serde_json::Value;
#[cfg(feature = "mcp")]
use serde_json::json;
#[cfg(all(unix, feature = "mcp"))]
use std::io::Read;
#[cfg(feature = "mcp")]
use std::io::Write;
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::PathBuf,
    process::{Child, ChildStdin, ChildStdout, ExitStatus, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver},
    },
    thread,
    time::{Duration, Instant},
};
#[cfg(unix)]
use std::{fs::Permissions, os::unix::fs::PermissionsExt};
use zerogravity::native::{Connection, Endpoint};

const LIMIT: Duration = Duration::from_secs(10);

struct Fixture {
    root: PathBuf,
    endpoint: PathBuf,
    config: PathBuf,
    runtime: tokio::runtime::Runtime,
}
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        #[cfg(target_os = "macos")]
        let base = PathBuf::from("/private/tmp");
        #[cfg(not(target_os = "macos"))]
        let base = std::env::temp_dir();
        let root = base.join(format!(
            "zg-cli-process-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root).unwrap();
        #[cfg(unix)]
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
        #[cfg(unix)]
        let endpoint = root.join("service.sock");
        #[cfg(windows)]
        let endpoint = Endpoint::for_instance(root.file_name().unwrap().to_str().unwrap())
            .unwrap()
            .path()
            .to_owned();
        Self {
            root,
            endpoint,
            config,
            runtime: tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap(),
        }
    }

    fn spawn(&self, args: &[&str]) -> Process {
        self.spawn_with_output(args, true)
    }

    fn command(&self, args: &[&str]) -> std::process::Command {
        let mut command = foreground::command();
        command
            .args(args)
            .env("HOME", &self.root)
            .env("XDG_CONFIG_HOME", self.root.join("config"))
            .env("XDG_DATA_HOME", self.root.join("data"))
            .env("XDG_CACHE_HOME", self.root.join("cache"))
            .env("XDG_STATE_HOME", self.root.join("state"))
            .env("XDG_RUNTIME_DIR", &self.root);
        command
    }

    fn spawn_with_output(&self, args: &[&str], drain: bool) -> Process {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let stderr = self
            .root
            .join(format!("stderr-{}", NEXT.fetch_add(1, Ordering::Relaxed)));
        let mut child = self
            .command(args)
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
        #[cfg(windows)]
        let (flag, selector) = (
            "--instance",
            self.root.file_name().unwrap().to_str().unwrap(),
        );
        #[cfg(unix)]
        let (flag, selector) = ("--endpoint", self.endpoint.to_str().unwrap());
        self.spawn(&[
            "daemon",
            flag,
            selector,
            "--config",
            self.config.to_str().unwrap(),
            "--allow",
            "manage_settings,private_details",
        ])
    }

    fn bounded<F: Future>(&self, future: F) -> F::Output {
        self.runtime.block_on(async {
            tokio::time::timeout(LIMIT, future)
                .await
                .expect("native exchange deadline")
        })
    }

    fn ready(&self, child: &mut Process) -> Connection {
        let endpoint = Endpoint::new(&self.endpoint).unwrap();
        self.bounded(async {
            loop {
                match Connection::connect(&endpoint).await {
                    Ok(connection) => return connection,
                    Err(error) => assert!(
                        child.child.try_wait().unwrap().is_none(),
                        "owner exited: {error}; {}",
                        child.errors()
                    ),
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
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
                    foreground::join_reader(reader, deadline).expect("foreground stdout");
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
        foreground::interrupt(&mut self.child);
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
            let _ = foreground::join_reader(reader, Instant::now() + LIMIT);
        }
    }
}

#[test]
fn daemon_settings_attachment_and_joined_signal_shutdown() {
    let fixture = Fixture::new();
    let mut daemon = fixture.daemon();
    use zerogravity::client::adapter::{
        Command, CommandResult, Grants, ManagementCommand, ManagementOutcome, Query, QueryResult,
        TaskOperationState,
    };
    let connection = fixture.ready(&mut daemon);
    let original = &connection.info().service_id;
    let endpoint = connection.endpoint();
    // A duplicate must lose endpoint admission before reading host configuration.
    let mut duplicate = fixture.spawn(&[
        "daemon",
        "--endpoint",
        fixture.endpoint.to_str().unwrap(),
        "--config",
        fixture.root.join("missing.yaml").to_str().unwrap(),
    ]);
    assert!(!duplicate.wait().success());
    assert!(
        duplicate.errors().contains("endpoint_busy"),
        "{}",
        duplicate.errors()
    );
    fixture.bounded(async {
        let QueryResult::Capabilities(caps) = connection.query_typed(Query::Capabilities).await.unwrap() else { panic!("expected capabilities") };
        assert_eq!(caps.grants, Grants { observe: true, manage_settings: true, private_details: true, ..Default::default() });
        let QueryResult::ControlSnapshot(snapshot) = connection.query_typed(Query::ControlSnapshot {}).await.unwrap() else { panic!("expected control snapshot") };
        assert_eq!(&snapshot.service_id.to_string(), original);
        assert!(snapshot.runtime.models.is_empty());
        assert!(matches!(connection.command_typed(Command::Management { command: ManagementCommand::ReadSources }).await, Err(zerogravity::native::Error::Remote(error)) if error.status == 403));
        let CommandResult::Accepted(id) = connection.command_typed(Command::Management { command: ManagementCommand::ReadSettings }).await.unwrap() else { panic!("expected acceptance") };
        loop {
            let QueryResult::Operation(operation) = connection.query_typed(Query::Operation { id }).await.unwrap() else { panic!("expected original operation") };
            match operation.state {
                TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings { exists: true, contents: Some(text) }) => {
                    assert!(text.contains("PRIVATE_PROCESS_SETTINGS"));
                    break;
                }
                TaskOperationState::Queued | TaskOperationState::Running => tokio::time::sleep(Duration::from_millis(5)).await,
                other => panic!("unexpected settings outcome: {other:?}"),
            }
        }
    });
    #[cfg(feature = "mcp")]
    {
        let mut peer = fixture.spawn(&[
            "mcp",
            "--stdio",
            "--connect",
            fixture.endpoint.to_str().unwrap(),
        ]);
        assert_eq!(peer.service_id().unwrap().as_str(), Some(original.as_str()));
        peer.close();
        assert_eq!(&fixture.ready(&mut daemon).info().service_id, original);
    }
    // Shutdown must not depend on an attached observer dropping its pipe/socket.
    let observer = fixture.bounded(async {
        connection
            .events(connection.observation_start().await.unwrap())
            .await
            .unwrap()
    });
    daemon.signal();
    observer.close();
    assert!(fixture.bounded(Connection::connect(endpoint)).is_err());
    #[cfg(unix)]
    assert!(!fixture.endpoint.exists());
    assert!(
        daemon.output.try_iter().next().is_none(),
        "daemon stdout must remain empty"
    );
    let mut restarted = fixture.daemon();
    assert_ne!(&fixture.ready(&mut restarted).info().service_id, original);
    restarted.signal();
    assert!(fixture.bounded(Connection::connect(endpoint)).is_err());
    #[cfg(unix)]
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
    let endpoint = Endpoint::new(&fixture.endpoint).unwrap();
    let info = json!(
        fixture
            .bounded(Connection::connect(&endpoint))
            .unwrap()
            .info()
    );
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
        fixture.ready(owner).info().service_id,
        info["service_id"].as_str().unwrap()
    );
    owner.close();
    assert!(fixture.bounded(Connection::connect(&endpoint)).is_err());
    #[cfg(unix)]
    refuse_foreign_sockets(&fixture, &args, info);
}

#[cfg(all(feature = "mcp", unix))]
fn refuse_foreign_sockets(fixture: &Fixture, args: &[&str], info: Value) {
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
        let mut peer = fixture.spawn(args);
        assert!(!peer.wait().success());
        assert!(peer.errors().contains(expected), "{}", peer.errors());
        assert!(!peer.errors().contains("native control ready"));
        reply.join().unwrap();
        assert_eq!(std::fs::metadata(&fixture.endpoint).unwrap().ino(), inode);
        std::fs::remove_file(&fixture.endpoint).unwrap();
    }
    let listener = UnixListener::bind(&fixture.endpoint).unwrap();
    std::fs::set_permissions(&fixture.endpoint, Permissions::from_mode(0o666)).unwrap();
    let mut peer = fixture.spawn(args);
    assert!(!peer.wait().success());
    assert!(
        peer.errors().contains("unsafe_endpoint_socket"),
        "{}",
        peer.errors()
    );
    assert!(!peer.errors().contains("native control ready"));
    drop(listener);
}

#[cfg(all(windows, feature = "tui", feature = "mcp"))]
#[test]
fn attached_tui_quit_restores_console_and_preserves_mcp_host() {
    windows_console::isolated(
        "attached_tui_quit_restores_console_and_preserves_mcp_host",
        || {
            let fixture = Fixture::new();
            let path = fixture.endpoint.to_str().unwrap();
            let mut host = fixture.spawn(&["mcp", "--stdio", "--endpoint", path]);
            let service_id = host.service_id().unwrap();
            let (before, after) =
                windows_console::quit(fixture.command(&["tui", "--connect", path]));
            let original = fixture.ready(&mut host);
            assert_eq!(
                Some(original.info().service_id.as_str()),
                service_id.as_str()
            );
            host.close(); // EOF, not a console control event
            assert!(
                fixture
                    .bounded(Connection::connect(original.endpoint()))
                    .is_err()
            );
            assert_eq!(after, before, "console (input, output) modes after q");
        },
    );
}

#[cfg(feature = "mcp")]
#[test]
fn embedded_mcp_serves_stdio_and_joins_on_eof() {
    let fixture = Fixture::new();
    let mut peer = fixture.spawn(&["mcp", "--stdio", "--embedded"]);
    assert!(peer.service_id().unwrap().is_string());
    #[cfg(unix)]
    assert!(!fixture.endpoint.exists());
    peer.close();
    assert!(!peer.errors().contains("native control ready"));
}

#[cfg(feature = "mcp")]
#[test]
fn mcp_signal_joins_with_open_idle_stdin_and_blocked_stdout() {
    for initialized in [false, true] {
        let fixture = Fixture::new();
        let mut peer = fixture.spawn(&[
            "mcp",
            "--stdio",
            "--endpoint",
            fixture.endpoint.to_str().unwrap(),
        ]);
        let connection = fixture.ready(&mut peer);
        if initialized {
            assert_eq!(
                peer.service_id().unwrap().as_str(),
                Some(connection.info().service_id.as_str())
            );
        }
        peer.signal();
        assert!(
            fixture
                .bounded(Connection::connect(connection.endpoint()))
                .is_err()
        );
        #[cfg(unix)]
        assert!(!fixture.endpoint.exists());
    }

    #[cfg(unix)]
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

    #[cfg(any(target_os = "linux", windows))]
    {
        let fixture = Fixture::new();
        let mut peer = fixture.spawn_with_output(
            &[
                "mcp",
                "--stdio",
                "--endpoint",
                fixture.endpoint.to_str().unwrap(),
                // Include the management command schema in each tools/list reply:
                // the responses must outgrow the pipe without filling stdin.
                "--allow",
                "manage_settings",
            ],
            false,
        );
        let connection = fixture.ready(&mut peer);
        #[cfg(target_os = "linux")]
        let probe = |pipe: &ChildStdout, code: &str| {
            use std::os::fd::AsFd;
            let fd = pipe.as_fd().try_clone_to_owned().unwrap();
            let output = std::process::Command::new("python3")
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
        #[cfg(target_os = "linux")]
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
        // Finite input fits an empty stdin pipe, independently of response backpressure.
        assert!(frames.len() <= 4096);
        peer.input
            .as_mut()
            .unwrap()
            .write_all(frames.as_bytes())
            .unwrap();
        #[cfg(target_os = "linux")]
        probe(
            peer.stdout_hold.as_ref().unwrap(),
            "import array,fcntl,termios,time\ncapacity=fcntl.fcntl(0,fcntl.F_GETPIPE_SZ)\nend=time.monotonic()+2\nwhile True:\n pending=array.array('i',[0]); fcntl.ioctl(0,termios.FIONREAD,pending)\n if pending[0]>=capacity: break\n assert time.monotonic()<end, 'stdout pipe never filled'\n time.sleep(.005)",
        );
        #[cfg(windows)]
        wait_for_full_stdout(peer.stdout_hold.as_ref().unwrap());
        peer.signal();
        assert!(
            fixture
                .bounded(Connection::connect(connection.endpoint()))
                .is_err()
        );
        #[cfg(unix)]
        assert!(!fixture.endpoint.exists());
    }
}

#[cfg(all(windows, feature = "mcp"))]
fn wait_for_full_stdout(pipe: &ChildStdout) {
    use std::{os::windows::io::AsRawHandle, ptr::null_mut};
    use windows_sys::Win32::System::Pipes::{GetNamedPipeInfo, PIPE_SERVER_END, PeekNamedPipe};
    let handle = pipe.as_raw_handle();
    let (mut flags, mut outbound, mut inbound) = (0, 0, 0);
    // SAFETY: the held read handle and output parameters live across both calls.
    assert_ne!(
        unsafe { GetNamedPipeInfo(handle, &mut flags, &mut outbound, &mut inbound, null_mut()) },
        0,
        "{}",
        std::io::Error::last_os_error()
    );
    let capacity = if flags & PIPE_SERVER_END != 0 {
        inbound
    } else {
        outbound
    };
    assert!(capacity > 0);
    let deadline = Instant::now() + LIMIT;
    loop {
        let mut pending = 0;
        assert_ne!(
            unsafe { PeekNamedPipe(handle, null_mut(), 0, null_mut(), &mut pending, null_mut()) },
            0,
            "{}",
            std::io::Error::last_os_error()
        );
        if pending >= capacity {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "stdout pipe never filled: {pending}/{capacity}"
        );
        thread::sleep(Duration::from_millis(5));
    }
}
