//! CLI adapter onto the same source-bound Qwen Runtime used by serving.
use super::*;
use zerogravity::cache::{CacheMetadata, CacheOptions};
use zerogravity::models::QwenServingProfile;

pub(crate) use zerogravity::loading::qwen_source::{
    SelectedBackend, SourceLoadOptions, load_request, require_source_backend,
};
#[cfg(feature = "acquisition")]
pub(crate) use zerogravity::loading::qwen_source::{preflight_acquisition, select_backend};

struct Resolved {
    alias: String,
    cache: CacheOptions,
    snapshot: String,
    target: String,
}

fn candidate(model: &zerogravity::pipeline::ModelInstance) -> bool {
    if model.native_artifacts.is_some() {
        return false;
    }
    target(model).is_some()
}

pub(super) fn selected_backend(
    request: &Request,
    model: &zerogravity::pipeline::ModelInstance,
    inventory: &devices::Inventory,
) -> Result<Option<SelectedBackend>> {
    if !candidate(model) {
        return Ok(None);
    }
    zerogravity::devices::fresh(inventory)?;
    let target = target(model).expect("candidate has Qwen target");
    require_source_backend(request, inventory, &target).map(Some)
}

pub(super) fn run(
    request: Request,
    inventory: devices::Inventory,
    backend: SelectedBackend,
    interactive: bool,
    cache_root: Option<&Path>,
) -> Result<()> {
    let Entrypoint::Model(id) = &request.entrypoint else {
        return Err(bad(
            "source-bound Qwen run requires direct model entrypoint",
        ));
    };
    let model = request
        .graph
        .models
        .iter()
        .find(|model| &model.id == id)
        .ok_or_else(|| bad("direct entrypoint model absent"))?;
    let resolved = resolve(model, id, cache_root)?;
    let native = request.numerical.as_deref() == Some("native");
    crate::output::emit!(
        Verbose,
        "Resolved {} on {:?}; numerical: {}",
        resolved.target,
        backend,
        if native { "native" } else { "source" }
    );
    crate::output::emit!(Diagnostic, "Snapshot: {}", resolved.snapshot);
    if native && backend != SelectedBackend::Hip {
        return Err(Error::Unsupported(
            "native numerical profile requires ROCm".into(),
        ));
    }

    if request.diagnostics.dry_run {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "schema": "zerogravity.run.decision.v1",
                "model": resolved.target,
                "snapshot": resolved.snapshot,
                "backend": match backend { SelectedBackend::Cuda => "cuda", SelectedBackend::Hip => "rocm" },
                "numerical": if native { "hip-rocblas-bf16-mixed-v2" } else { "source" },
                "context": request.task.context,
                "max_tokens": request.task.max_tokens,
                "source": "canonical-cache-snapshot",
                "reservation": "none",
                "dry_run": true,
            }))
            .map_err(|error| Error::State(error.to_string()))?
        );
        return Ok(());
    }

    if request.task.teacher_ids.is_some()
        || request.diagnostics.audit_logits_jsonl.is_some()
        || request.diagnostics.audit_layers_jsonl.is_some()
    {
        return Err(Error::Unsupported(
            "source-bound GPU run does not expose CPU teacher/audit diagnostics".into(),
        ));
    }

    if request.diagnostics.explain {
        crate::output::emit!(Explicit,
            "{}",
            serde_json::to_string(&serde_json::json!({
                "schema": "zerogravity.run.decision.v1",
                "model": resolved.target,
                "snapshot": resolved.snapshot,
                "backend": match backend { SelectedBackend::Cuda => "cuda", SelectedBackend::Hip => "rocm" },
                "numerical": if native { "hip-rocblas-bf16-mixed-v2" } else { "source" },
                "context": request.task.context,
                "max_tokens": request.task.max_tokens,
                "source": "canonical-cache-snapshot",
            }))
            .map_err(|error| Error::State(error.to_string()))?
        );
    }

    crate::command_host::with_default_service(|client| {
        let cancellation = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        #[cfg(feature = "acquisition")]
        let _signals = crate::signals::CancellationSignals::register(cancellation.clone())?;
        let profile = QwenServingProfile {
            active: 1,
            context: request.task.context,
            output: request.task.max_tokens,
            max_pending: Some(1),
            cohort_width: 0,
            prefix_retention: Default::default(),
            projection_arithmetic: Default::default(),
        };
        let load = load_request(
            &request,
            &inventory,
            backend,
            vec![resolved.alias.clone()],
            resolved.cache.clone(),
            resolved.snapshot.clone(),
            SourceLoadOptions {
                profile,
                cohort_width: None,
                device_mib: None,
                host_mib: None,
            },
        )?;
        let models = crate::command_host::wait_operation(client.load_routes(load), &cancellation)?;
        let model = models
            .into_iter()
            .find(|model| model.reference().alias == resolved.alias)
            .ok_or_else(|| Error::State("loaded model registration absent".into()))?;
        if cancellation.load(std::sync::atomic::Ordering::Acquire) {
            return Err(Error::State(
                "run cancelled before request admission".into(),
            ));
        }
        let device =
            model
                .inspect()
                .ok()
                .and_then(|owner| match owner.capabilities?.details.memory? {
                    zerogravity::models::ModelMemory::Resident(memory) => {
                        Some(memory.device.device)
                    }
                    zerogravity::models::ModelMemory::ResidentText { admission, .. } => {
                        Some(admission.device.device)
                    }
                    _ => None,
                });
        let backend_name = match backend {
            SelectedBackend::Cuda => "CUDA",
            SelectedBackend::Hip => "ROCm",
        };
        if let Some(device) = device {
            crate::output::emit!(
                Status,
                "{} · {backend_name} · {device} · context {}",
                resolved.target,
                request.task.context
            );
        } else {
            crate::output::emit!(
                Status,
                "{} · {backend_name} · context {}",
                resolved.target,
                request.task.context
            );
        }
        let invoke = |prompt| super::execute::invoke(&model, prompt, &request.task, &cancellation);
        if interactive {
            #[cfg(feature = "acquisition")]
            {
                super::input::session_cancellable(&resolved.target, invoke, &cancellation)
            }
            #[cfg(not(feature = "acquisition"))]
            {
                super::input::session(&resolved.target, invoke)
            }
        } else {
            invoke(prompt(request.task.prompt.clone())?)
        }
    })
}

fn target(model: &zerogravity::pipeline::ModelInstance) -> Option<String> {
    let source = SourceSelector::parse(model.source.as_deref()?).ok()?;
    match source {
        SourceSelector::Snapshot(digest) => {
            zerogravity::models::qwen_target_for_snapshot(&digest).map(str::to_owned)
        }
        SourceSelector::Name(name)
            if zerogravity::models::qwen_source_snapshot(&name).is_some() =>
        {
            Some(name)
        }
        _ => None,
    }
}

fn resolve(
    model: &zerogravity::pipeline::ModelInstance,
    alias: &str,
    cache_root: Option<&Path>,
) -> Result<Resolved> {
    let target =
        target(model).ok_or_else(|| Error::Unsupported("not a Qwen source target".into()))?;
    let source = model
        .source
        .as_deref()
        .ok_or_else(|| Error::Malformed("source-bound Qwen run requires a model source".into()))?;
    let selector = SourceSelector::parse(source)?;
    if matches!(selector, SourceSelector::Local(_)) {
        return Err(Error::Unsupported(
            "source-bound Qwen GPU run requires an acquired cache reference, not a local GGUF path"
                .into(),
        ));
    }
    let root = zerogravity::cache::paths::process_root(cache_root)?;
    let metadata = CacheMetadata::open(&root)?;
    let snapshot =
        zerogravity::models::select_cached(&metadata, &selector, model.snapshot.as_deref())?;
    if zerogravity::models::qwen_target_for_snapshot(&snapshot.digest) != Some(target.as_str()) {
        return Err(Error::Unsupported(
            "source-bound GPU run requires an exact approved Qwen snapshot".into(),
        ));
    }
    if model.model_config.is_some() || model.tokenizer.is_some() {
        return Err(bad(
            "cached source-bound run requires original role-bound sidecars",
        ));
    }
    let disk_limit = metadata.disk_limit_bytes()?;
    Ok(Resolved {
        alias: alias.to_owned(),
        cache: CacheOptions::new(Some(root), disk_limit),
        snapshot: snapshot.digest,
        target,
    })
}

fn prompt(value: Option<String>) -> Result<String> {
    if let Some(value) = value {
        return Ok(value);
    }
    use std::io::Read;
    let mut text = String::new();
    std::io::stdin()
        .take(1024 * 1024 + 1)
        .read_to_string(&mut text)?;
    if text.len() > 1024 * 1024 {
        return Err(Error::Limit("prompt stdin exceeds 1 MiB".into()));
    }
    Ok(text)
}
