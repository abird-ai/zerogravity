use std::process::Command;
fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_zerogravity"))
}

#[cfg(not(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
)))]
#[test]
fn acquisition_is_explicit_optional_and_refuses_before_io() {
    let output = binary()
        .args([
            "pull",
            "github",
            "missing/repo",
            "--token",
            "do-not-log-secret",
        ])
        .env("GITHUB_TOKEN", "invalid\ncredential")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("optional acquisition feature"));
    assert!(!error.contains("I/O error"));
    assert!(!error.contains("do-not-log-secret"));
}

#[cfg(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
mod enabled {
    use super::*;
    use std::io::Cursor;
    use std::path::PathBuf;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    };
    use zerogravity::cache::{
        CacheLimits, CacheOptions, CacheStore, FileRole, Manifest, ManifestEntry, ManifestSource,
        TransferAdmission,
    };
    use zerogravity::resource_arbiter::{PhysicalDeviceKey, ResourceArbiter, ResourceOwner};
    const COMMIT: &str = "1111111111111111111111111111111111111111";
    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "zg-pull-cli-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            assert!(!path.exists());
            Self(path)
        }
        fn command(&self) -> Command {
            let mut cmd = binary();
            // Invalid credentials prove offline hit did not construct a client
            // or validate token headers. No global environment mutation.
            cmd.env("GITHUB_TOKEN", "invalid\ncredential")
                .env("HF_TOKEN", "invalid\ncredential");
            cmd
        }
        fn store(&self) -> CacheStore {
            CacheStore::open(CacheOptions::new(
                Some(self.0.clone()),
                16 * 1024 * 1024 * 1024,
            ))
            .unwrap()
        }
        fn seed(&self) -> String {
            self.seed_revision(COMMIT)
        }
        fn seed_revision(&self, revision: &str) -> String {
            self.seed_paths("github", revision, &["tiny.gguf"])
        }
        fn seed_paths(&self, provider: &str, revision: &str, paths: &[&str]) -> String {
            let store = self.store();
            let arbiter = ResourceArbiter::new();
            let key = PhysicalDeviceKey::new("test-host", "pull-cli").unwrap();
            arbiter.register(key.clone(), 128 * 1024 * 1024).unwrap();
            let admission = TransferAdmission {
                arbiter,
                resource: key,
                owner: ResourceOwner::new("fixture", "cli").unwrap(),
            };
            let entries = paths
                .iter()
                .map(|path| {
                    ManifestEntry::new(
                        *path,
                        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                        3,
                        FileRole::Weights,
                    )
                    .unwrap()
                })
                .collect();
            let manifest = Manifest::new(
                ManifestSource::new(provider, "owner/repo", revision).unwrap(),
                entries,
                &CacheLimits::default(),
            )
            .unwrap();
            let digest = manifest.digest().unwrap();
            let mut tx = store
                .begin(manifest, &admission, Arc::new(AtomicBool::new(false)))
                .unwrap();
            for path in paths {
                tx.import_object(path, &mut Cursor::new(b"abc")).unwrap();
            }
            tx.commit(Some("original")).unwrap();
            digest
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            if self.0.exists() {
                std::fs::remove_dir_all(&self.0).unwrap();
            }
        }
    }
    #[test]
    fn offline_hit_uses_exact_local_bytes_before_credentials_and_client() {
        let fixture = Fixture::new();
        let digest = fixture.seed();
        let output = fixture
            .command()
            .args([
                "pull",
                "github",
                "owner/repo",
                "--revision",
                COMMIT,
                "--file",
                "tiny.gguf",
                "--offline",
                "--ref",
                "original",
                "--cache",
            ])
            .arg(&fixture.0)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(text.contains("ba7816bf"));
        assert!(text.contains(COMMIT));
        for command in ["inspect", "verify"] {
            let output = fixture
                .command()
                .args(["pull", command, &digest, "--cache"])
                .arg(&fixture.0)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let list = fixture
            .command()
            .args(["pull", "list", "--cache"])
            .arg(&fixture.0)
            .output()
            .unwrap();
        assert!(list.status.success());
        assert!(String::from_utf8_lossy(&list.stdout).contains(&digest));
    }
    #[test]
    fn read_only_pull_never_initializes_the_cache() {
        let cache = Fixture::new();
        let invoke = |args: &[&str]| {
            cache
                .command()
                .arg("pull")
                .args(args)
                .arg("--cache")
                .arg(&cache.0)
                .output()
                .unwrap()
        };
        let list = invoke(&["list"]);
        assert!(list.status.success() && list.stdout.is_empty());
        assert!(!cache.0.exists());
        for args in [
            &["inspect", "original"][..],
            &["verify", "original"],
            &[
                "github",
                "owner/repo",
                "--revision",
                COMMIT,
                "--file",
                "tiny.gguf",
                "--offline",
            ],
        ] {
            let output = invoke(args);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(2), "{args:?}: {stderr}");
            assert!(stderr.contains("I/O error"), "{args:?}: {stderr}");
            assert!(!cache.0.exists(), "{args:?} created the cache");
        }
        // NotFound inside a present cache isn't an empty inventory or permission to adopt it.
        drop(cache.store());
        let policy = cache.0.join("policy.json");
        std::fs::remove_file(&policy).unwrap();
        assert_eq!(invoke(&["list"]).status.code(), Some(2));
        assert!(!policy.exists());
    }

    #[test]
    fn model_commands_select_the_original_pinned_snapshot() {
        let fixture = Fixture::new();
        let digest = fixture.seed();
        let locator = format!("gh:owner/repo@{COMMIT}");
        let invoke = |args: &[&str]| {
            fixture
                .command()
                .env("XDG_CONFIG_HOME", fixture.0.with_extension("config"))
                .arg("model")
                .args(args)
                .arg("--cache")
                .arg(&fixture.0)
                .output()
                .unwrap()
        };
        let json = |args: &[&str]| {
            let result = invoke(args);
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            serde_json::from_slice::<serde_json::Value>(&result.stdout).unwrap()
        };
        let rows = json(&["list", "--format=json"]);
        assert_eq!(rows[0]["snapshot"], digest);
        assert_eq!(rows[0]["payload_verified"], false);
        for (command, verified) in [("inspect", false), ("verify", true)] {
            let report = json(&[command, &locator, "--snapshot", &digest, "--format=json"]);
            assert_eq!(report["snapshot"], digest);
            assert_eq!(report["payload_verified"], verified);
            assert_eq!(report["execution_qualified"], false);
        }
        // A real digest does not authorize a different source.
        assert!(
            !invoke(&["verify", "gh:another/repo", "--snapshot", &digest])
                .status
                .success()
        );
        let offline = invoke(&[
            "pull",
            &locator,
            "--file",
            "tiny.gguf",
            "--offline",
            "--ref",
            "original",
        ]);
        assert!(
            offline.status.success(),
            "{}",
            String::from_utf8_lossy(&offline.stderr)
        );
    }

    #[test]
    fn unknown_cap_offline_and_invalid_limits_refuse_before_any_io_or_credentials() {
        let fixture = Fixture::new();
        for flags in [
            vec![
                "hf",
                "owner/repo",
                "--revision",
                COMMIT,
                "--file",
                "note.txt",
                "--offline",
                "--unknown-size-cap-bytes",
                "4",
            ],
            vec![
                "github",
                "owner/repo",
                "--revision",
                COMMIT,
                "--file",
                "note.txt",
                "--unknown-size-cap-bytes",
                "0",
            ],
            vec![
                "github",
                "owner/repo",
                "--revision",
                COMMIT,
                "--file",
                "note.txt",
                "--unknown-size-cap-bytes",
                "5",
                "--max-file-bytes",
                "4",
            ],
            vec![
                "components",
                "nonexistent-private-plan.json",
                "--offline",
                "--unknown-size-cap-bytes",
                "4",
            ],
            vec!["list", "--unknown-size-cap-bytes", "4"],
        ] {
            let output = fixture
                .command()
                .arg("pull")
                .args(flags)
                .arg("--cache")
                .arg(&fixture.0)
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(2));
            let error = String::from_utf8_lossy(&output.stderr);
            assert!(!error.contains("credential"), "{error}");
            assert!(!error.contains("I/O error"), "{error}");
            assert!(!fixture.0.exists());
        }
    }

    #[test]
    fn offline_miss_or_foreign_selection_never_uses_invalid_credentials() {
        let fixture = Fixture::new();
        fixture.seed();
        for (reference, file, repository) in [
            ("missing", "tiny.gguf", "owner/repo"),
            ("original", "absent.gguf", "owner/repo"),
            ("original", "tiny.gguf", "foreign/repo"),
        ] {
            let output = fixture
                .command()
                .args([
                    "pull",
                    "github",
                    repository,
                    "--revision",
                    COMMIT,
                    "--file",
                    file,
                    "--offline",
                    "--ref",
                    reference,
                    "--cache",
                ])
                .arg(&fixture.0)
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(2));
            let text = String::from_utf8_lossy(&output.stderr);
            assert!(!text.contains("credential"), "{text}");
            assert!(!text.contains("HTTP"), "{text}");
        }
    }

    #[test]
    fn uppercase_exact_commit_does_not_accept_another_cached_revision() {
        let fixture = Fixture::new();
        fixture.seed();
        let output = fixture
            .command()
            .args([
                "pull",
                "github",
                "owner/repo",
                "--revision",
                &"F".repeat(40),
                "--file",
                "tiny.gguf",
                "--offline",
                "--ref",
                "original",
                "--cache",
            ])
            .arg(&fixture.0)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains("different pinned revision"));
    }

    #[test]
    fn offline_provider_locator_kind_cannot_be_changed_by_alias() {
        for (cached_revision, release_request, ok) in [
            ("release-91-asset-113", false, false),
            (COMMIT, true, false),
            ("release-91-asset-113", true, true),
        ] {
            let fixture = Fixture::new();
            fixture.seed_revision(cached_revision);
            let mut cmd = fixture.command();
            cmd.args(["pull", "github", "owner/repo"]);
            if release_request {
                cmd.args(["--release", &"A".repeat(40), "--asset", "tiny.gguf"]);
            } else {
                cmd.args(["--revision", "main", "--file", "tiny.gguf"]);
            }
            let output = cmd
                .args(["--offline", "--ref", "original", "--cache"])
                .arg(&fixture.0)
                .output()
                .unwrap();
            assert_eq!(
                output.status.success(),
                ok,
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            if !ok {
                assert!(String::from_utf8_lossy(&output.stderr).contains("locator kind"));
            }
        }
    }
    #[test]
    fn token_argv_is_rejected_and_help_does_not_create_cache() {
        let output = binary()
            .args(["pull", "github", "a/b", "--token", "do-not-log-secret"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(!String::from_utf8_lossy(&output.stderr).contains("do-not-log-secret"));
        let output = binary()
            .args(["pull", "--help"])
            .env("GITHUB_TOKEN", "invalid\ncredential")
            .output()
            .unwrap();
        assert!(output.status.success());
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(text.contains("--offline"));
        assert!(text.contains("First-seen"));
        assert!(text.contains("strong ETag"));
        assert!(text.contains("body-free HEAD"));
        assert!(text.contains("without opt-in unknown totals refuse"));
        assert!(text.contains("--unknown-size-cap-bytes"));
        assert!(text.contains("no resume/checkpoint or body retry"));
        if cfg!(windows) {
            assert!(text.contains("local HF import and reclamation are unavailable"));
        } else {
            assert!(text.contains("explicit cache remove; legacy roots are not migrated"));
        }
        assert!(!text.contains("No eviction, A3 loader"));
    }
    #[test]
    fn offline_hf_filters_reuse_online_selection_without_credentials() {
        for (paths, pattern, subfolder, expected) in [
            (
                vec!["weights/q4.gguf", "weights/config.json"],
                "q?.gguf",
                Some("weights"),
                true,
            ),
            (vec!["weights/q4.gguf"], "*.gguf", None, false),
            (vec!["q4.gguf", "q8.gguf"], "*.gguf", None, false),
            (vec!["weights/q4.gguf"], "missing*", Some("weights"), false),
            (vec!["weights/日本.json"], "日*.json", Some("weights"), true),
        ] {
            let fixture = Fixture::new();
            fixture.seed_paths("huggingface", COMMIT, &paths);
            let mut command = fixture.command();
            command
                .args([
                    "pull",
                    "hf",
                    "owner/repo",
                    "--revision",
                    COMMIT,
                    "--file",
                    pattern,
                    "--offline",
                    "--ref",
                    "original",
                    "--cache",
                ])
                .arg(&fixture.0);
            if let Some(folder) = subfolder {
                command.args(["--subfolder", folder]);
            }
            let output = command.output().unwrap();
            assert_eq!(
                output.status.success(),
                expected,
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!stderr.contains("credential"), "{stderr}");
            assert!(!stderr.contains("HTTP"), "{stderr}");
        }
    }
    #[test]
    fn explicit_component_plans_are_offline_bounded_and_source_checked() {
        let fixture = Fixture::new();
        let store = fixture.store();
        let arbiter = ResourceArbiter::new();
        let resource = PhysicalDeviceKey::new("test-host", "components-cli").unwrap();
        arbiter
            .register(resource.clone(), 128 * 1024 * 1024)
            .unwrap();
        let admission = TransferAdmission {
            arbiter,
            resource,
            owner: ResourceOwner::new("fixture", "components").unwrap(),
        };
        let mut components = Vec::new();
        for (label, role_name, role, provider, repo, path) in [
            (
                "weights",
                "weights",
                FileRole::Weights,
                "github",
                "converted/model",
                "model.gguf",
            ),
            (
                "config",
                "config",
                FileRole::Config,
                "huggingface",
                "official/model",
                "config.json",
            ),
            (
                "tokenizer",
                "tokenizer",
                FileRole::Tokenizer,
                "huggingface",
                "official/model",
                "tokenizer.json",
            ),
        ] {
            let manifest = Manifest::new(
                ManifestSource::new(provider, repo, COMMIT).unwrap(),
                vec![
                    ManifestEntry::new(
                        path,
                        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                        3,
                        role,
                    )
                    .unwrap(),
                ],
                &CacheLimits::default(),
            )
            .unwrap();
            let digest = manifest.digest().unwrap();
            let mut tx = store
                .begin(manifest, &admission, Arc::new(AtomicBool::new(false)))
                .unwrap();
            tx.import_object(path, &mut Cursor::new(b"abc")).unwrap();
            tx.commit(None).unwrap();
            components.push(serde_json::json!({"label":label,"role":role_name,"provider":provider,"repository":repo,"revision":COMMIT,"files":[path],"snapshot":digest}));
        }
        // Plan input is not cache-owned data. Keep it outside the capability root.
        let plan_path = fixture
            .0
            .with_extension("plan.json")
            .with_file_name(format!("zg-components-input-{}.json", std::process::id()));
        assert!(!plan_path.exists());
        let write = |value: &serde_json::Value| {
            std::fs::write(&plan_path, serde_json::to_vec(value).unwrap()).unwrap()
        };
        let mut plan =
            serde_json::json!({"schema":"zerogravity.pull.components.v1","components":components});
        write(&plan);
        let invoke = |cache: &Fixture| {
            cache
                .command()
                .args(["pull", "components"])
                .arg(&plan_path)
                .args(["--offline", "--cache"])
                .arg(&cache.0)
                .output()
                .unwrap()
        };
        let missing = Fixture::new();
        assert_eq!(invoke(&missing).status.code(), Some(2));
        assert!(!missing.0.exists());
        let result = invoke(&fixture);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&result.stdout)
                .matches("Snapshot:")
                .count(),
            3
        );
        plan["components"][1]["snapshot"] = plan["components"][2]["snapshot"].clone();
        write(&plan);
        let result = invoke(&fixture);
        assert_eq!(result.status.code(), Some(2));
        assert!(!String::from_utf8_lossy(&result.stderr).contains("credential"));
        std::fs::write(
            &plan_path,
            br#"{"schema":"x","schema":"x","token":"DO_NOT_PRINT","components":[]}"#,
        )
        .unwrap();
        let result = invoke(&fixture);
        assert_eq!(result.status.code(), Some(2));
        assert!(!String::from_utf8_lossy(&result.stderr).contains("DO_NOT_PRINT"));
        std::fs::remove_file(plan_path).unwrap();
    }
}
