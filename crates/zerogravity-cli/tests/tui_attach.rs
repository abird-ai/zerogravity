//! Actual attached PTY sessions borrow the original native Service.
#![cfg(all(feature = "tui", feature = "native", target_os = "linux"))]

use std::{
    fs::{File, Permissions},
    io::{BufRead, BufReader, Write},
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, ExitStatus, Stdio},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver},
    },
    thread,
    time::{Duration, Instant},
};
use zerogravity::{
    Service,
    client::{
        ControlClient,
        adapter::{Grants, Query, QueryResult},
    },
    native::{Endpoint, Server},
};

const LIMIT: Duration = Duration::from_secs(10);
#[cfg(all(
    feature = "cpu",
    feature = "text",
    feature = "cache",
    feature = "model-qwen35"
))]
const INFERENCE: Duration = Duration::from_secs(180);
const LOCAL_SETTINGS: &[u8] = b"INVALID_CLIENT_LOCAL_YAML: [\n";

struct Fixture {
    root: PathBuf,
    client: PathBuf,
    endpoint: PathBuf,
    local_config: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "zg-tui-attach-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let client = root.join("client");
        for path in [&root, &client] {
            std::fs::create_dir(path).unwrap();
            std::fs::set_permissions(path, Permissions::from_mode(0o700)).unwrap();
        }
        let local_config = client.join("config/abird/zerogravity/config.yaml");
        std::fs::create_dir_all(local_config.parent().unwrap()).unwrap();
        std::fs::write(&local_config, LOCAL_SETTINGS).unwrap();
        Self {
            endpoint: root.join("service.sock"),
            root,
            client,
            local_config,
        }
    }

    fn local_untouched(&self) {
        assert_eq!(std::fs::read(&self.local_config).unwrap(), LOCAL_SETTINGS);
        assert_eq!(
            std::fs::read_dir(self.local_config.parent().unwrap())
                .unwrap()
                .count(),
            1,
            "attached TUI created local profiles"
        );
        for name in ["data", "cache", "abird"] {
            assert!(!self.client.join(name).exists(), "local {name} created");
        }
    }

    fn driver(&self, service_id: u64, learned: Option<&Path>) -> Driver {
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/support/tui_attach.py");
        let errors = self.root.join("pty-errors.log");
        let mut command = Command::new("python3");
        command
            .arg("-B")
            .arg(script)
            .arg(env!("CARGO_BIN_EXE_zerogravity"))
            .arg(&self.client)
            .arg(&self.endpoint)
            .arg(service_id.to_string())
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(File::create(&errors).unwrap());
        if let Some(learned) = learned {
            command.arg(learned);
        }
        let mut child = command.spawn().unwrap();
        let input = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (send, output) = mpsc::channel();
        let reader = thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if send.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        Driver {
            child,
            input,
            output,
            reader: Some(reader),
            errors,
        }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

struct Driver {
    child: Child,
    input: ChildStdin,
    output: Receiver<String>,
    reader: Option<thread::JoinHandle<()>>,
    errors: PathBuf,
}
impl Driver {
    fn errors(&self) -> String {
        std::fs::read_to_string(&self.errors).unwrap()
    }

    fn step(&mut self, expected: &str, limit: Duration) {
        let step = match self.output.recv_timeout(limit) {
            Ok(step) => step,
            Err(error) => {
                self.stop();
                panic!("PTY step {expected}: {error}; {}", self.errors());
            }
        };
        assert_eq!(step, expected, "{}", self.errors());
    }

    fn proceed(&mut self) {
        self.input.write_all(b"continue\n").unwrap();
        self.input.flush().unwrap();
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
            assert!(Instant::now() < deadline, "{}", self.errors());
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn finish(&mut self) {
        assert!(self.wait().success(), "{}", self.errors());
        assert!(self.output.try_iter().next().is_none());
    }
}
impl Driver {
    fn stop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            // Python's handler unwinds its PTY owner and joins the actual TUI.
            let _ = Command::new("python3")
                .args([
                    "-B",
                    "-c",
                    "import os,signal,sys; os.kill(int(sys.argv[1]),signal.SIGTERM)",
                    &self.child.id().to_string(),
                ])
                .status();
            let deadline = Instant::now() + LIMIT;
            while self.child.try_wait().ok().flatten().is_none() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(10));
            }
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

impl Drop for Driver {
    fn drop(&mut self) {
        self.stop();
    }
}

async fn original_snapshot(endpoint: &Endpoint) -> Result<(u64, QueryResult), String> {
    let control = ControlClient::connect(endpoint)
        .await
        .map_err(|error| error.to_string())?;
    let snapshot = control
        .query(Query::ControlSnapshot {})
        .await
        .map_err(|error| error.to_string())?;
    Ok((control.service_id(), snapshot))
}

#[test]
fn attached_cold_tui_restores_terminal_without_reading_local_policy_or_retiring_service() {
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let fixture = Arc::new(Fixture::new());
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let adapter = client.restricted(Grants {
            observe: true,
            ..Default::default()
        });
        let service_id = adapter.service_id();
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();
        let host = Server::from_adapter(adapter)
            .serve(endpoint.clone())
            .await
            .unwrap();
        let inode = std::fs::metadata(&fixture.endpoint).unwrap();
        use std::os::unix::fs::MetadataExt as _;
        let inode = inode.ino();
        let test_fixture = Arc::clone(&fixture);
        let exercise = tokio::task::spawn_blocking(move || {
            let mut driver = test_fixture.driver(service_id, None);
            driver.step("cold_restored", Duration::from_secs(30));
            driver.proceed();
            driver.finish();
            test_fixture.local_untouched();
        })
        .await;
        let original = original_snapshot(&endpoint).await;
        let state = client.inspect();
        let observed_inode = std::fs::metadata(&fixture.endpoint).map(|metadata| metadata.ino());
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        drop(client);
        let service_cleanup = tokio::time::timeout(LIMIT, service.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok(), "native host cleanup failed");
        assert!(
            service_cleanup.unwrap().is_ok(),
            "original Service cleanup failed"
        );
        assert!(
            exercise.is_ok(),
            "PTY exercise failed; see the driver diagnostics above"
        );
        let (id, QueryResult::ControlSnapshot(snapshot)) = original.unwrap() else {
            panic!("original control snapshot");
        };
        assert_eq!(id, service_id);
        assert!(snapshot.runtime.models.is_empty());
        assert!(!state.unwrap().runtime.status.closed);
        assert_eq!(observed_inode.unwrap(), inode);
        assert!(!fixture.endpoint.exists());
        fixture.local_untouched();
    });
}

#[cfg(all(
    feature = "cpu",
    feature = "text",
    feature = "cache",
    feature = "model-qwen35"
))]
#[test]
#[ignore = "existing authorized local Qwen 0.8B GGUF; run alone with --exact; no download"]
fn learned_attached_tui_preserves_original_output_quit_cancellation_and_exact_unload() {
    use zerogravity::{
        models::ModelLoadRequest,
        runtime::{TextConfig, text::worker::SchedulerSnapshot},
    };

    const PROMPT: &str = "Continue: 1, 2, 3,";
    fn scheduler(client: &zerogravity::Client) -> SchedulerSnapshot {
        client.runtime().scheduler_snapshot().unwrap().unwrap()
    }
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/models/qwen35-0.8b/model.gguf");
    assert!(
        source.is_file(),
        "existing authorized Qwen 0.8B GGUF required"
    );
    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let fixture = Arc::new(Fixture::new());
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let model = tokio::time::timeout(
            INFERENCE,
            client.load(ModelLoadRequest::CpuText {
                declared: vec![("pty-original".into(), source)],
                config: TextConfig {
                    max_context: 512,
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
        assert!(
            !expected.text().trim().is_empty(),
            "visible original response required"
        );
        let before = model.inspect().unwrap().performance;
        let before_cancelled = scheduler(&client).counters.cancelled;
        let expectation = fixture.root.join("expected.json");
        std::fs::write(
            &expectation,
            serde_json::to_vec(&serde_json::json!({
                "alias": reference.alias,
                "registration": reference.registration_id.to_string(),
                "prompt": PROMPT,
                "text": expected.text(),
                "finish": expected.finish_reason,
                "output_tokens": expected.usage().completion_tokens,
                "prompt_tokens": expected.usage().prompt_tokens,
                "cancel_prompt": "Continue the sequence: ".repeat(32),
            }))
            .unwrap(),
        )
        .unwrap();
        let adapter = client.restricted(Grants {
            observe: true,
            run: true,
            manage_models: true,
            private_details: true,
            ..Default::default()
        });
        let service_id = adapter.service_id();
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();
        let host = Server::from_adapter(adapter)
            .serve(endpoint.clone())
            .await
            .unwrap();
        let test_fixture = Arc::clone(&fixture);
        let test_client = client.clone();
        let test_reference = reference.clone();
        let exercise = tokio::task::spawn_blocking(move || {
            let mut driver = test_fixture.driver(service_id, Some(&expectation));
            driver.step("completed", INFERENCE);
            let model = test_client.model(test_reference.clone()).unwrap();
            let observed = model.inspect().unwrap();
            assert_eq!(observed.registration_id, test_reference.registration_id);
            assert_eq!(
                observed.performance.completed_requests,
                before.completed_requests + 1
            );
            assert_eq!(
                observed.performance.output_tokens,
                before.output_tokens + expected.usage().completion_tokens as u64
            );
            let last = observed.performance.last_completed.unwrap();
            assert_eq!(
                last.output_tokens,
                expected.usage().completion_tokens as u64
            );
            assert_eq!(scheduler(&test_client).counters.active, 0);
            driver.proceed();

            driver.step("cancel_submitted", LIMIT);
            let deadline = Instant::now() + INFERENCE;
            loop {
                if model.inspect().unwrap().admitted_requests != 0
                    && scheduler(&test_client).counters.active != 0
                {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "original foreground run was never admitted"
                );
                thread::sleep(Duration::from_millis(5));
            }
            // Only an observed admitted original request permits the quit action.
            driver.proceed();
            driver.step("cancel_restored", INFERENCE);
            let deadline = Instant::now() + INFERENCE;
            loop {
                let observed = scheduler(&test_client);
                if observed.counters.cancelled == before_cancelled + 1
                    && observed.counters.active == 0
                    && model.inspect().unwrap().admitted_requests == 0
                {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "original quit cancellation did not retire: {observed:?}"
                );
                thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(
                model.inspect().unwrap().performance.completed_requests,
                before.completed_requests + 1
            );
            assert!(!test_client.inspect().unwrap().runtime.status.closed);
            test_fixture.local_untouched();
            driver.proceed();

            driver.step("unloaded", INFERENCE);
            assert!(test_client.model(test_reference).is_err());
            assert_eq!(
                test_client.inspect().unwrap().runtime.status.loaded_models,
                0
            );
            assert!(!test_client.inspect().unwrap().runtime.status.closed);
            test_fixture.local_untouched();
            driver.proceed();
            driver.step("learned_restored", LIMIT);
            driver.finish();
        })
        .await;
        let original = original_snapshot(&endpoint).await;
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        drop(model);
        drop(client);
        let service_cleanup = tokio::time::timeout(INFERENCE, service.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok(), "native host cleanup failed");
        assert!(
            service_cleanup.unwrap().is_ok(),
            "original Service cleanup failed"
        );
        assert!(
            exercise.is_ok(),
            "PTY exercise failed; see the driver diagnostics above"
        );
        let (id, QueryResult::ControlSnapshot(snapshot)) = original.unwrap() else {
            panic!("original control snapshot");
        };
        assert_eq!(id, reference.service_id());
        assert!(snapshot.runtime.models.is_empty());
        assert!(!fixture.endpoint.exists());
        fixture.local_untouched();
    });
}

#[test]
fn attached_tui_joins_and_restores_terminal_while_snapshot_response_is_withheld() {
    use std::os::unix::{fs::MetadataExt as _, net::UnixListener};
    use tokio::io::AsyncReadExt as _;

    let reactor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    reactor.block_on(async {
        let fixture = Arc::new(Fixture::new());
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let adapter = client.restricted(Grants {
            observe: true,
            ..Default::default()
        });
        let service_id = adapter.service_id();
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();
        let host = Server::from_adapter(adapter).serve(endpoint).await.unwrap();
        let test_fixture = Arc::clone(&fixture);
        let started = tokio::task::spawn_blocking(move || {
            let mut driver = test_fixture.driver(service_id, Some(Path::new("--stalled")));
            driver.step("stalled_ready", Duration::from_secs(30));
            driver
        })
        .await;

        // Retire only the transport. The external original Service remains open.
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok());
        assert!(!fixture.endpoint.exists());
        let mut driver = match started {
            Ok(driver) => driver,
            Err(error) => {
                let cleanup = tokio::time::timeout(LIMIT, service.shutdown()).await;
                assert!(cleanup.unwrap().is_ok());
                panic!("initial attached PTY failed: {error}");
            }
        };

        let listener = UnixListener::bind(&fixture.endpoint).unwrap();
        std::fs::set_permissions(&fixture.endpoint, Permissions::from_mode(0o600)).unwrap();
        let inode = std::fs::metadata(&fixture.endpoint).unwrap().ino();
        listener.set_nonblocking(true).unwrap();
        let listener = tokio::net::UnixListener::from_std(listener).unwrap();
        driver.proceed();
        let (mut peer, _) = tokio::time::timeout(LIMIT, listener.accept())
            .await
            .unwrap()
            .unwrap();
        let query = tokio::time::timeout(LIMIT, async {
            let mut head = Vec::new();
            while !head.ends_with(b"\r\n\r\n") {
                head.push(peer.read_u8().await.unwrap());
                assert!(head.len() < 8192, "bounded native query headers");
            }
            let head = std::str::from_utf8(&head).unwrap();
            assert!(head.starts_with("POST /zg/v1/queries HTTP/1.1\r\n"));
            let length = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().unwrap())
                })
                .unwrap();
            assert!(length < 4096, "bounded original snapshot query");
            let mut body = vec![0; length];
            peer.read_exact(&mut body).await.unwrap();
            serde_json::from_slice::<serde_json::Value>(&body).unwrap()
        })
        .await
        .unwrap();
        assert_eq!(query["context"]["service_id"], service_id.to_string());
        assert_eq!(query["request"]["kind"], "control_snapshot");

        // Keep this peer and listener open without writing any response throughout exit.
        let test_fixture = Arc::clone(&fixture);
        let exercise = tokio::task::spawn_blocking(move || {
            let started = Instant::now();
            driver.proceed();
            driver.step("stalled_restored", Duration::from_secs(3));
            driver.finish();
            assert!(
                started.elapsed() < Duration::from_secs(3),
                "TUI waited for the native request timeout"
            );
            test_fixture.local_untouched();
        })
        .await;
        let state = client.inspect();
        let observed_inode = std::fs::metadata(&fixture.endpoint).map(|metadata| metadata.ino());
        let mut byte = [0];
        let closed = tokio::time::timeout(LIMIT, peer.read(&mut byte)).await;
        drop(peer);
        drop(listener);
        // Only the listener created above owns this fixture pathname.
        assert_eq!(std::fs::metadata(&fixture.endpoint).unwrap().ino(), inode);
        std::fs::remove_file(&fixture.endpoint).unwrap();
        drop(client);
        let service_cleanup = tokio::time::timeout(LIMIT, service.shutdown()).await;
        assert!(
            service_cleanup.unwrap().is_ok(),
            "original Service cleanup failed"
        );
        assert!(
            exercise.is_ok(),
            "PTY exercise failed; see the driver diagnostics above"
        );
        assert_eq!(
            closed.unwrap().unwrap(),
            0,
            "cancelled observation retained its socket"
        );
        assert!(!state.unwrap().runtime.status.closed);
        assert_eq!(observed_inode.unwrap(), inode);
        fixture.local_untouched();
    });
}
