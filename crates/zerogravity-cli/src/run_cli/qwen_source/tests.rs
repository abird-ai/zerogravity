use super::*;
use zerogravity::models::qwen_source_snapshot;

// Start after cache and backend selection. These refusals need no physical device.
fn rejected(backend: SelectedBackend, flags: &[&str]) -> Error {
    let target = "qwen3.5-0.8b";
    let mut args = vec![target.to_owned()];
    args.extend(flags.iter().map(|s| s.to_string()));
    let parsed = parse(&args, None).unwrap();
    let mode = Mode {
        host_mib: parsed.host_mib,
        device_mib: parsed.device_mib,
        ..Default::default()
    };
    let request = config::resolve(parsed, Path::new("/"), None, None).unwrap();
    let resolved = Resolved {
        alias: request.graph.models[0].id.clone(),
        cache: CacheOptions::new(None, 0),
        snapshot: qwen_source_snapshot(target).unwrap().into(),
        target: target.into(),
    };
    let inventory = devices::Inventory {
        devices: vec![],
        observed_unix_ms: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis(),
    };
    run_resolved(&request, &inventory, backend, mode, resolved).unwrap_err()
}

#[test]
fn indexed_run_and_dry_run_propagate_source_budget_refusals() {
    for dry in ["--dry-run", "--dry-run=false"] {
        let error = rejected(
            SelectedBackend::Hip,
            &[
                "--backend=rocm",
                "--numerical=native",
                "--host-mib=8192",
                "--device-mib=24576",
                dry,
            ],
        );
        assert!(
            matches!(&error, Error::Limit(message) if message.contains("host-mib")),
            "{error}"
        );
        let error = rejected(
            SelectedBackend::Hip,
            &["--backend=rocm", "--host-mib", "16384", dry],
        );
        assert!(
            matches!(&error, Error::Unsupported(message) if message.contains("native ROCm")),
            "{error}"
        );
        let error = rejected(
            SelectedBackend::Cuda,
            &["--backend=cuda", "--device-mib", "24576", dry],
        );
        assert!(
            matches!(&error, Error::Unsupported(message) if message.contains("device-mib")),
            "{error}"
        );
    }
}
