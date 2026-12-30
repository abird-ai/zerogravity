//! One-shot and interactive runs over the shared cached text planner.
use super::*;
use zerogravity::pipelines::ServeDoc;

pub(super) fn selected(
    request: &mut Request,
    index: usize,
    inventory: &devices::Inventory,
) -> Result<Option<String>> {
    let model = &request.graph.models[index];
    let Some(source) = model.source.as_deref() else {
        return Ok(None);
    };
    // Only a bound cache source, never a local path with a --snapshot pin.
    if model.native_artifacts.is_some() {
        return Ok(None);
    }
    let SourceSelector::Snapshot(digest) = SourceSelector::parse(source)? else {
        return Ok(None);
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
        return Ok(Some(digest));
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
            return Ok(Some(digest));
        }
        #[cfg(not(all(target_os = "linux", feature = "cpu")))]
        let _ = (inventory, target);
        // Original GPU runs keep their own adapter, including explicit caches.
        return Ok(None);
    }
    // CPU GGUF keeps the direct planner and its diagnostics in every cache.
    Ok((request.backend == Backend::Rocm).then_some(digest))
}

pub(super) fn run(
    mut request: Request,
    digest: String,
    mode: Mode<'_>,
    cancellation: &Arc<AtomicBool>,
) -> Result<()> {
    if request.graph.models.len() != 1
        || !request.graph.pipelines.is_empty()
        || !request.graph.routes.is_empty()
    {
        return Err(Error::Unsupported(
            "cached text run requires one direct model without pipelines or routes".into(),
        ));
    }
    if request.task.teacher_ids.is_some()
        || request.diagnostics.audit_logits_jsonl.is_some()
        || request.diagnostics.audit_layers_jsonl.is_some()
        || std::env::var_os("ZEROGRAVITY_DIAGNOSTIC_LOGITS").is_some()
        || request.draft_device.is_some()
    {
        return Err(Error::Unsupported(
            "cached text run does not support teacher/audit diagnostics or --draft-device".into(),
        ));
    }
    if request
        .provenance
        .get("task.prefill_chunk")
        .is_some_and(|origin| *origin != Origin::Builtin)
    {
        return Err(Error::Unsupported(
            "cached text run schedules prefill internally; omit --prefill-chunk".into(),
        ));
    }
    if matches!(
        request.provenance.get("task.context"),
        Some(Origin::Builtin)
    ) {
        request.task.context = 2048;
    }
    let model = &request.graph.models[0];
    let alias = model.id.clone();
    let target = if model.target.is_empty() {
        alias.clone()
    } else {
        model.target.clone()
    };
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
        .ok_or_else(|| Error::State("cached text plan did not select a route".into()))?;
    if dry_run || explain {
        let mut decision = serde_json::json!({
            "schema": "zerogravity.run.decision.v1",
            "model": target,
            "snapshot": digest,
            "source": "canonical-cache-snapshot",
            "backend": backend,
            "selected": route,
            "numerical": "source",
            "context": task.context,
            "max_tokens": task.max_tokens,
            "raw": task.raw,
        });
        if dry_run {
            decision["dry_run"] = serde_json::json!(true);
            decision["reservation"] = serde_json::json!("none");
            return crate::output::json(&decision);
        }
        crate::output::emit!(Explicit, "{decision}");
    }
    crate::output::emit!(Diagnostic, "Snapshot: {digest}");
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
