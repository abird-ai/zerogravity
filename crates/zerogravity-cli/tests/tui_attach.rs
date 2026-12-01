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
const LOCAL_CACHE: &[u8] = b"invalid client-local cache root; must never be opened\n";

// Repository inspection and both transfer journeys share the process-wide staging pool.
#[cfg(feature = "acquisition")]
static ACQUISITION_STAGING: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[path = "support/tui_profiles.rs"]
mod profiles;
#[cfg(feature = "acquisition")]
#[path = "support/repository_metadata.rs"]
mod repository_metadata;
#[path = "support/tui_sources.rs"]
mod sources;

#[cfg(feature = "acquisition")]
#[path = "support/tui_acquisition.rs"]
mod acquisition;
#[cfg(feature = "cache")]
#[path = "support/tui_cache.rs"]
mod cache;
#[cfg(feature = "cache")]
#[path = "support/cache_fixture.rs"]
mod cache_fixture;
#[cfg(feature = "acquisition")]
#[path = "support/controlled_transfer.rs"]
mod controlled;
#[cfg(feature = "cache")]
#[path = "support/tui_partials.rs"]
mod partials;
#[cfg(feature = "acquisition")]
#[path = "support/tui_transfers.rs"]
mod transfers;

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
        for name in ["data", "abird"] {
            assert!(!self.client.join(name).exists(), "local {name} created");
        }
        let cache = self.client.join("cache");
        if cache.exists() {
            assert_eq!(
                std::fs::read(cache.join("abird/zerogravity/models")).unwrap(),
                LOCAL_CACHE
            );
            assert_eq!(
                std::fs::read_dir(cache.join("abird/zerogravity"))
                    .unwrap()
                    .count(),
                1
            );
        }
    }

    fn poison_local_cache(&self) {
        let cache = self.client.join("cache/abird/zerogravity/models");
        std::fs::create_dir_all(cache.parent().unwrap()).unwrap();
        std::fs::write(cache, LOCAL_CACHE).unwrap();
    }

    fn driver(&self, service_id: u64, learned: Option<&Path>) -> Driver {
        self.driver_at(&self.endpoint, service_id, learned)
    }

    fn driver_at(&self, endpoint: &Path, service_id: u64, learned: Option<&Path>) -> Driver {
        let binary = std::env::var_os("ZG_ATTACHED_TUI_BINARY")
            .unwrap_or_else(|| env!("CARGO_BIN_EXE_zerogravity").into());
        self.driver_binary_at(&binary, endpoint, service_id, learned)
    }

    #[cfg(feature = "cache")]
    fn transfer_driver_at(&self, endpoint: &Path, service_id: u64, expected: &Path) -> Driver {
        // The original Service can be richer than the actual attached tui+native process.
        let binary = std::env::var_os("ZG_TRANSFER_TUI_BINARY")
            .unwrap_or_else(|| env!("CARGO_BIN_EXE_zerogravity").into());
        self.driver_binary_at(&binary, endpoint, service_id, Some(expected))
    }

    fn driver_binary_at(
        &self,
        binary: &std::ffi::OsStr,
        endpoint: &Path,
        service_id: u64,
        learned: Option<&Path>,
    ) -> Driver {
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/support/tui_attach.py");
        let errors = self.root.join("pty-errors.log");
        let mut command = Command::new("python3");
        command
            .arg("-B")
            .arg(script)
            .arg(binary)
            .arg(&self.client)
            .arg(endpoint)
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
        let created = client.operations().list(None, 64).unwrap().entries;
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
        assert!(
            created.is_empty(),
            "denied cold actions created native operations"
        );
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
        client::{ConfigurationTarget, adapter::ManagementContext},
        runtime::text::worker::SchedulerSnapshot,
        service::{OperationKind, OperationState, RetainedValue},
    };

    const PROMPT: &str = "Continue: 1, 2, 3,";
    const PROFILE_PROMPT: &str = "The quick brown fox jumps over the lazy";
    const PROFILE: &str = "brief";
    fn scheduler(client: &zerogravity::Client) -> SchedulerSnapshot {
        client.runtime().scheduler_snapshot().unwrap().unwrap()
    }
    fn model_policy(
        adapter: &zerogravity::client::adapter::AdapterClient,
        digest: &str,
        registration: u64,
    ) {
        let QueryResult::ControlSnapshot(snapshot) =
            adapter.query(Query::ControlSnapshot {}).unwrap()
        else {
            panic!("original loaded snapshot");
        };
        assert_eq!(snapshot.runtime.models.len(), 1);
        assert_eq!(snapshot.runtime.models[0].registration_id, registration);
        assert_eq!(
            snapshot.runtime.models[0]
                .capabilities
                .as_ref()
                .unwrap()
                .snapshot
                .as_deref(),
            Some(digest)
        );
        let scheduler = snapshot.runtime.scheduler.as_ref().unwrap();
        assert_eq!(scheduler.context_tokens, 512);
        assert_eq!(scheduler.output_tokens, 2);
        assert_eq!(scheduler.active_limit, 1);
        assert_eq!(scheduler.queue.limit, Some(4));
    }
    let original = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/models/qwen35-0.8b");
    assert!(
        original.join("model.gguf").is_file(),
        "existing authorized Qwen 0.8B GGUF required"
    );
    let fixture = Arc::new(Fixture::new());
    fixture.poison_local_cache();
    let (store, memory) = cache_fixture::cache_store(&fixture.root);
    let digest = cache_fixture::commit_snapshot(
        &original,
        &store,
        &memory,
        zerogravity::cache::ManifestSource::new("huggingface", "fixture/tui-configured", "v1")
            .unwrap(),
        &[],
        None,
    );
    store
        .set_by_name_alias("tui-approved", &digest, false)
        .unwrap();
    drop(store);
    drop(memory);
    let cache_root = fixture.root.join("cache/abird/zerogravity/models");
    let root = fixture.root.join("host-configuration");
    std::fs::create_dir_all(root.join("profiles")).unwrap();
    let active = ConfigurationTarget::profile_in(&root, "host").unwrap();
    let brief = ConfigurationTarget::profile_in(&root, PROFILE).unwrap();
    let default = ConfigurationTarget::profile_in(&root, "default").unwrap();
    const HOST: &str = "schema: zerogravity.pipeline.v2\nmodel:\n  - id: configured\n    target: qwen3.5-0.8b\n    source: by-name:tui-approved\nrun:\n  backend: cpu\n  device: [cpu:0]\n  headroom: '0'\n  task: {context: 512, max_tokens: 2, raw: false}\nserve:\n  workers: 1\n  active_per_worker: 1\n  max_pending_requests: 4\n  host_mib: 8192\n";
    // The draft supplies neither the ready owner nor its scheduler or input.
    const BRIEF: &str = "schema: zerogravity.pipeline.v2\nmodel:\n  - {id: other, target: qwen3.5-0.8b, source: ./PRIVATE_DRAFT.gguf}\nrun:\n  task: {context: 64, raw: true, max_tokens: 1, prompt: PRIVATE_DRAFT_PROMPT}\n";
    for (target, contents) in [
        (&active, HOST),
        (&brief, BRIEF),
        (&default, zerogravity::configuration::INITIAL),
    ] {
        std::fs::write(target.path(), contents).unwrap();
    }
    let expectation = fixture.root.join("load-expectation.json");
    let result_file = fixture.root.join("original-result.json");
    std::fs::write(
        &expectation,
        serde_json::to_vec(&serde_json::json!({
            "scenario": "configured", "prompt": PROMPT, "digest": digest,
            "profile": PROFILE, "profile_prompt": PROFILE_PROMPT,
            "result_file": result_file, "cancel_prompt": "Continue the sequence: ".repeat(32),
        }))
        .unwrap(),
    )
    .unwrap();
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
                manage_settings: true,
                run: true,
                manage_models: true,
                private_details: true,
                ..Default::default()
            })
            .with_management(ManagementContext {
                configuration: Some(active.clone()),
                cache_root: Some(cache_root),
            });
        let service_id = adapter.service_id();
        let endpoint = Endpoint::new(fixture.endpoint.clone()).unwrap();
        let host = Server::from_adapter(adapter.clone())
            .serve(endpoint.clone())
            .await
            .unwrap();
        let test_fixture = Arc::clone(&fixture);
        let test_client = client.clone();
        let handle = tokio::runtime::Handle::current();
        let exercise = tokio::task::spawn_blocking(move || {
            let mut driver =
                test_fixture.transfer_driver_at(&test_fixture.endpoint, service_id, &expectation);
            let unchanged = |expected_brief: &str| {
                let QueryResult::ProfileInventory(page) = adapter
                    .query(Query::ProfileInventory {
                        after: None,
                        limit: 8,
                    })
                    .unwrap()
                else {
                    panic!("original named host namespace");
                };
                assert_eq!(page.active, "host");
                assert_eq!(page.entries, [PROFILE, "default", "host"]);
                assert_eq!(std::fs::read(active.path()).unwrap(), HOST.as_bytes());
                assert_eq!(
                    std::fs::read(brief.path()).unwrap(),
                    expected_brief.as_bytes()
                );
                assert_eq!(
                    std::fs::read(default.path()).unwrap(),
                    zerogravity::configuration::INITIAL.as_bytes()
                );
                test_fixture.local_untouched();
            };
            // The TUI creates the first owner through original configured loading.
            driver.step("configured_loaded", INFERENCE);
            let model = test_client.resolve("configured").unwrap();
            let reference = model.reference();
            model_policy(&adapter, &digest, reference.registration_id);
            let oracle = |prompt: &str, tokens| {
                let result = handle.block_on(async {
                    tokio::time::timeout(
                        INFERENCE,
                        model.run(prompt).chat(false).max_tokens(tokens),
                    )
                    .await
                    .unwrap()
                    .unwrap()
                });
                assert_eq!(result.model, reference);
                assert_eq!(result.usage().completion_tokens, tokens);
                assert!(!result.text().trim().is_empty());
                result
            };
            let expected = oracle(PROMPT, 2);
            let one = oracle(PROFILE_PROMPT, 1);
            let before_profile = model.inspect().unwrap().performance;
            let baseline = scheduler(&test_client);
            let before_cancelled = baseline.counters.cancelled;
            let write_result = |reference: &zerogravity::client::ModelReference,
                                expected: &zerogravity::RunResult| {
                std::fs::write(&result_file, serde_json::to_vec(&serde_json::json!({
                    "alias": reference.alias, "registration": reference.registration_id.to_string(),
                    "text": expected.text(), "finish": expected.finish_reason,
                    "output_tokens": expected.usage().completion_tokens,
                    "prompt_tokens": expected.usage().prompt_tokens,
                })).unwrap()).unwrap();
            };
            write_result(&reference, &one);
            driver.proceed();

            let no_run = || {
                let now = scheduler(&test_client);
                assert_eq!(now.counters.attempted, baseline.counters.attempted);
                assert_eq!(now.counters.failed, baseline.counters.failed);
                assert_eq!(now.counters.cancelled, before_cancelled);
                assert_eq!(
                    (
                        now.counters.active,
                        now.queue.pending,
                        now.queue.in_progress
                    ),
                    (0, 0, 0)
                );
                let observed = model.inspect().unwrap();
                assert_eq!(observed.admitted_requests, 0);
                assert_eq!(
                    observed.performance.completed_requests,
                    before_profile.completed_requests
                );
                assert_eq!(
                    observed.performance.output_tokens,
                    before_profile.output_tokens
                );
            };
            driver.step("profile_draft_cancelled", Duration::from_secs(30));
            no_run();
            unchanged(BRIEF);
            driver.proceed();

            driver.step("profile_draft_reviewed", LIMIT);
            let latest_settings = || {
                test_client
                    .operations()
                    .list(None, 64)
                    .unwrap()
                    .entries
                    .into_iter()
                    .filter(|entry| entry.kind == OperationKind::Settings)
                    .max_by_key(|entry| entry.id.sequence())
                    .unwrap()
            };
            let reviewed = latest_settings();
            profiles::snapshot(&reviewed, &brief, BRIEF.as_bytes());
            let external = format!("{BRIEF}# PRIVATE_DRAFT_COMMENT_ONLY_EDIT\n");
            std::fs::write(brief.path(), &external).unwrap();
            driver.proceed();
            driver.step("profile_stale_refused", LIMIT);
            let refused = latest_settings();
            assert!(refused.id.sequence() > reviewed.id.sequence());
            assert!(
                matches!(refused.state, OperationState::Completed(ref r) if r.is_err()),
                "original Settings validation should refuse stale bytes"
            );
            no_run();
            unchanged(&external);
            driver.proceed();

            driver.step("profile_completed", INFERENCE);
            let before = model.inspect().unwrap().performance;
            assert_eq!(
                before.completed_requests,
                before_profile.completed_requests + 1
            );
            assert_eq!(before.output_tokens, before_profile.output_tokens + 1);
            assert_eq!(before.last_completed.unwrap().output_tokens, 1);
            model_policy(&adapter, &digest, reference.registration_id);
            let fresh: Vec<_> = test_client
                .operations()
                .list(Some(refused.id), 64)
                .unwrap()
                .entries
                .into_iter()
                .filter(|entry| entry.kind == OperationKind::Settings)
                .collect();
            assert_eq!(
                fresh.len(),
                2,
                "one explicit reread and one original validation"
            );
            for entry in fresh {
                profiles::snapshot(&entry, &brief, external.as_bytes());
            }
            unchanged(&external);
            write_result(&reference, &expected);
            driver.proceed();

            driver.step("completed", INFERENCE);
            let observed = model.inspect().unwrap();
            assert_eq!(observed.registration_id, reference.registration_id);
            assert_eq!(
                observed.performance.completed_requests,
                before.completed_requests + 1
            );
            assert_eq!(
                observed.performance.output_tokens,
                before.output_tokens + expected.usage().completion_tokens as u64
            );
            assert_eq!(
                observed.performance.last_completed.unwrap().output_tokens,
                expected.usage().completion_tokens as u64
            );
            assert_eq!(scheduler(&test_client).counters.active, 0);
            driver.proceed();

            driver.step("cancel_submitted", LIMIT);
            let deadline = Instant::now() + INFERENCE;
            while model.inspect().unwrap().admitted_requests == 0
                || scheduler(&test_client).counters.active == 0
            {
                assert!(
                    Instant::now() < deadline,
                    "original foreground run was never admitted"
                );
                thread::sleep(Duration::from_millis(5));
            }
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
                    "quit cancellation did not retire: {observed:?}"
                );
                thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(
                model.inspect().unwrap().performance.completed_requests,
                before.completed_requests + 1
            );
            assert!(!test_client.inspect().unwrap().runtime.status.closed);
            driver.proceed();

            driver.step("unloaded", INFERENCE);
            assert!(test_client.model(reference.clone()).is_err());
            assert_eq!(
                test_client.inspect().unwrap().runtime.status.loaded_models,
                0
            );
            driver.proceed();

            // The second owner is selected only from the exact observed cache digest.
            driver.step("cached_completed", INFERENCE);
            let operations = test_client.operations().list(None, 64).unwrap().entries;
            let loads = operations
                .iter()
                .filter(|operation| operation.kind == OperationKind::Load)
                .collect::<Vec<_>>();
            assert_eq!(
                loads.len(),
                2,
                "loading replayed or bypassed the original worker"
            );
            let original = loads
                .into_iter()
                .max_by_key(|operation| operation.id.sequence())
                .unwrap();
            let OperationState::Completed(outcome) = &original.state else {
                panic!("original cached load terminal");
            };
            let Ok(RetainedValue::Models(models)) = outcome.as_ref() else {
                panic!("original cached load references");
            };
            assert_eq!(models.len(), 1);
            let cached = models[0].clone();
            assert_ne!(cached.registration_id, reference.registration_id);
            model_policy(&adapter, &digest, cached.registration_id);
            let observed = test_client
                .model(cached.clone())
                .unwrap()
                .inspect()
                .unwrap();
            assert_eq!(observed.performance.completed_requests, 1);
            assert_eq!(
                observed.performance.output_tokens,
                expected.usage().completion_tokens as u64
            );
            assert_eq!(scheduler(&test_client).counters.active, 0);
            write_result(&cached, &expected);
            driver.proceed();

            driver.step("cached_unloaded", INFERENCE);
            assert!(test_client.model(cached).is_err());
            assert_eq!(
                test_client.inspect().unwrap().runtime.status.loaded_models,
                0
            );
            assert_eq!(
                test_client
                    .operations()
                    .list(None, 64)
                    .unwrap()
                    .entries
                    .iter()
                    .filter(|operation| operation.kind == OperationKind::Unload)
                    .count(),
                2
            );
            assert!(!test_client.inspect().unwrap().runtime.status.closed);
            unchanged(&external);
            driver.proceed();
            driver.step("learned_restored", LIMIT);
            driver.finish();
            reference.service_id()
        })
        .await;
        let original = original_snapshot(&endpoint).await;
        let host_cleanup = tokio::time::timeout(LIMIT, host.shutdown()).await;
        drop(client);
        let service_cleanup = tokio::time::timeout(INFERENCE, service.shutdown()).await;
        assert!(host_cleanup.unwrap().is_ok(), "native host cleanup failed");
        assert!(
            service_cleanup.unwrap().is_ok(),
            "original Service cleanup failed"
        );
        assert!(
            exercise.is_ok(),
            "PTY learned exercise failed; see driver diagnostics above"
        );
        let (id, QueryResult::ControlSnapshot(snapshot)) = original.unwrap() else {
            panic!("original control snapshot");
        };
        assert_eq!(id, exercise.unwrap());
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
