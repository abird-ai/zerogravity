//! One-shot and interactive runs over the shared resident text planner.
use super::*;
use zerogravity::pipelines::ServeDoc;

pub(super) fn selected(
    request: &mut Request,
    index: usize,
    inventory: &devices::Inventory,
    mode: Mode<'_>,
    cached_gguf_bytes: Option<u64>,
) -> Result<bool> {
    let model = &request.graph.models[index];
    let Some(source) = model.source.as_deref() else {
        return Ok(false);
    };
    if model.native_artifacts.is_some() {
        return Ok(false);
    }
    // A --snapshot pin alone cannot turn a local file into an original.
    let digest = match SourceSelector::parse(source)? {
        SourceSelector::Local(_) => return Ok(gguf(request, mode, None)),
        SourceSelector::Snapshot(digest) => digest,
        _ => return Ok(false),
    };
    #[cfg(all(target_os = "linux", feature = "cpu"))]
    if zerogravity::models::qwen4::for_snapshot(&digest).is_some() {
        // Native chat opens a reasoning span before the visible answer. Keep
        // explicit caps and raw completions unchanged.
        if !request.task.raw
            && matches!(
                request.provenance.get("task.max_tokens"),
                Some(Origin::Builtin)
            )
        {
            request.task.max_tokens = request.task.context.min(128);
        }
        return Ok(true);
    }
    if let Some(target) = zerogravity::models::qwen_target_for_snapshot(&digest) {
        #[cfg(all(target_os = "linux", feature = "cpu"))]
        if zerogravity::loading::indexed_cpu_selected(request, inventory, target)? {
            // The SDK validated the full allowlist and selected CPU. Its fresh
            // inventory during preparation must not reopen GPU selection.
            if request.backend == Backend::Auto {
                request.backend = Backend::Cpu;
                if let Devices::Ordered(devices) = &mut request.devices {
                    devices.retain(|device| device.selector.starts_with("cpu:"));
                }
            }
            return Ok(true);
        }
        #[cfg(not(all(target_os = "linux", feature = "cpu")))]
        let _ = (inventory, target);
        // Original GPU runs keep their own adapter, including explicit caches.
        return Ok(false);
    }
    Ok(gguf(request, mode, cached_gguf_bytes))
}

fn gguf(request: &Request, mode: Mode<'_>, cached_bytes: Option<u64>) -> bool {
    // Keep the direct CPU planner and its diagnostics for ordinary small
    // sources. Route large snapshots before it can charge a full-file copy.
    match request.backend {
        Backend::Rocm => true,
        Backend::Cpu | Backend::Auto => {
            mode.has_limits()
                || (cfg!(target_os = "linux")
                    && cached_bytes.is_some_and(|bytes| {
                        bytes > (zerogravity::loading::DEFAULT_HOST_MIB as u64) << 20
                    }))
        }
        _ => false,
    }
}

pub(super) fn run(
    mut request: Request,
    mode: Mode<'_>,
    cancellation: &Arc<AtomicBool>,
) -> Result<()> {
    if request.graph.models.len() != 1
        || !request.graph.pipelines.is_empty()
        || !request.graph.routes.is_empty()
    {
        return Err(Error::Unsupported(
            "resident text run requires one direct model without pipelines or routes".into(),
        ));
    }
    if request.task.teacher_ids.is_some()
        || request.diagnostics.audit_logits_jsonl.is_some()
        || request.diagnostics.audit_layers_jsonl.is_some()
        || std::env::var_os("ZEROGRAVITY_DIAGNOSTIC_LOGITS").is_some()
        || request.draft_device.is_some()
    {
        return Err(Error::Unsupported(
            "resident text run does not support teacher/audit diagnostics or --draft-device".into(),
        ));
    }
    if request
        .provenance
        .get("task.prefill_chunk")
        .is_some_and(|origin| *origin != Origin::Builtin)
    {
        return Err(Error::Unsupported(
            "resident text run schedules prefill internally; omit --prefill-chunk".into(),
        ));
    }
    if matches!(
        request.provenance.get("task.context"),
        Some(Origin::Builtin)
    ) {
        request.task.context = 2048;
    }
    let model = &request.graph.models[0];
    let digest = model.snapshot.clone();
    let alias = model.id.clone();
    let target = model.target.clone();
    let backend = request.backend.label();
    let dry_run = std::mem::take(&mut request.diagnostics.dry_run);
    let explain = request.diagnostics.explain;
    let task = Task {
        prompt: request.task.prompt.take(),
        ..request.task.clone()
    };
    #[cfg(all(feature = "acquisition", unix))]
    let _signals = crate::signals::CancellationSignals::register(Arc::clone(cancellation))?;
    let route = std::cell::OnceCell::new();
    let plan = zerogravity::loading::prepare_in(
        request,
        ServeDoc {
            workers: Some(1),
            active_per_worker: Some(1),
            max_pending_requests: Some(1),
            host_mib: mode.host_mib,
            device_mib: mode.device_mib,
            ..Default::default()
        },
        None,
        Arc::clone(cancellation),
        &|label| {
            let _ = route.set(label.to_owned());
        },
        mode.cache_root,
    )
    .map_err(|error| error.into_core())?
    .ok_or_else(|| Error::State("run cancelled during model preparation".into()))?;
    let route = route
        .into_inner()
        .ok_or_else(|| Error::State("resident text plan did not select a route".into()))?;
    let target = plan
        .gguf_target(&alias)
        .map(str::to_owned)
        .unwrap_or(target);
    if dry_run || explain {
        let mut decision = serde_json::json!({
            "schema": "zerogravity.run.decision.v1",
            "model": target,
            "source": if digest.is_some() { "canonical-cache-snapshot" } else { "local-gguf" },
            "host_mib": mode.host_mib.unwrap_or(zerogravity::loading::DEFAULT_HOST_MIB),
            "backend": backend,
            "selected": route,
            "numerical": "source",
            "context": task.context,
            "max_tokens": task.max_tokens,
            "raw": task.raw,
        });
        if let Some(digest) = &digest {
            decision["snapshot"] = digest.as_str().into();
        }
        if let Some(limit) = mode.device_mib {
            decision["device_mib"] = limit.into();
        }
        if dry_run {
            decision["dry_run"] = serde_json::json!(true);
            decision["reservation"] = serde_json::json!("none");
            return crate::output::json(&decision);
        }
        crate::output::emit!(Explicit, "{decision}");
    }
    if let Some(digest) = digest {
        crate::output::emit!(Diagnostic, "Snapshot: {digest}");
    }
    run_text(
        &alias,
        &target,
        &route,
        task,
        mode.interactive,
        cancellation,
        |client| client.load_plan(plan),
    )
}
