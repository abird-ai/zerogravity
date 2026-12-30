//! Exact cold source selection before choosing the original execution adapter.
use super::execute::Mode;
use super::*;

#[cfg(cache_host)]
use zerogravity::loading::{
    CachedRoute, cached_route,
    source::{MissingSource, Selection, bind, select_model_in},
};

/// Return the exact GGUF weight extent, if cached, for cold window selection.
#[cfg(cache_host)]
pub(super) fn resolve(
    request: &mut Request,
    inventory: &devices::Inventory,
    mode: Mode<'_>,
) -> Result<Option<u64>> {
    #[cfg(windows)]
    if mode.pull {
        return Err(Error::Unsupported(
            "run --pull is unavailable on Windows; use model pull for explicit acquisition, not execution qualification".into(),
        ));
    }
    let Entrypoint::Model(id) = &request.entrypoint else {
        return Ok(None);
    };
    let i = request
        .graph
        .models
        .iter()
        .position(|model| &model.id == id)
        .ok_or_else(|| bad("direct entrypoint model absent"))?;
    if request.graph.models[i].native_artifacts.is_some() {
        if mode.cache_root.is_some() {
            return Err(bad(
                "--cache cannot select local native diagnostic artifacts",
            ));
        }
        if mode.pull {
            return Err(bad(
                "--pull cannot acquire finite native diagnostic artifacts",
            ));
        }
        return Ok(None);
    }
    match select_model_in(&mut request.graph.models[i], mode.cache_root)? {
        Selection::Missing(missing) => {
            if mode.has_limits() && (mode.pull || mode.offer) && !request.diagnostics.dry_run {
                return Err(Error::Unsupported(
                    "explicit memory limits require an installed source; pull it separately".into(),
                ));
            }
            let digest =
                acquire_missing(request, inventory, mode.offer, mode.pull, &missing, None)?;
            bind(&mut request.graph.models[i], digest)?;
        }
        Selection::Cached(snapshot) => {
            // Never reinterpret an unsupported source-bound snapshot as generic GGUF.
            match cached_route(&snapshot.digest, snapshot.manifest.source_layout()) {
                CachedRoute::Refused { reason, .. } => {
                    return Err(Error::Unsupported(reason.into()));
                }
                CachedRoute::Gguf => {
                    return Ok(snapshot
                        .manifest
                        .entries()
                        .iter()
                        .find(|entry| entry.role() == zerogravity::cache::FileRole::Weights)
                        .map(|entry| entry.bytes()));
                }
                #[cfg(feature = "model-qwen35")]
                _ => {}
            }
        }
        Selection::Local if mode.cache_root.is_some() => {
            return Err(bad("--cache cannot be used with a local model source"));
        }
        Selection::Local => {}
    }
    Ok(None)
}

#[cfg(not(cache_host))]
pub(super) fn resolve(
    _: &mut Request,
    _: &devices::Inventory,
    mode: Mode<'_>,
) -> Result<Option<u64>> {
    let _ = mode.offer;
    if mode.cache_root.is_some() {
        return Err(Error::Unsupported(
            "--cache requires cache support on this platform".into(),
        ));
    }
    if mode.pull {
        return Err(Error::Unsupported(
            "--pull requires acquisition on a platform with a supported execution route".into(),
        ));
    }
    Ok(None)
}

#[cfg(all(
    feature = "acquisition",
    feature = "model-qwen35",
    feature = "text",
    target_os = "linux",
    any(feature = "cpu", feature = "cuda", feature = "hip")
))]
fn acquisition_backend(
    request: &Request,
    inventory: &devices::Inventory,
    target: &str,
) -> Result<&'static str> {
    #[cfg(feature = "cpu")]
    if zerogravity::loading::indexed_cpu_selected(request, inventory, target)? {
        zerogravity::devices::fresh(inventory)?;
        if request.graph.models.len() != 1
            || !request.graph.pipelines.is_empty()
            || !request.graph.routes.is_empty()
            || request.graph.models.iter().any(|model| {
                model.model_config.is_some()
                    || model.tokenizer.is_some()
                    || model.native_artifacts.is_some()
            })
            || request.task.teacher_ids.is_some()
            || request.diagnostics.audit_logits_jsonl.is_some()
            || request.diagnostics.audit_layers_jsonl.is_some()
            || std::env::var_os("ZEROGRAVITY_DIAGNOSTIC_LOGITS").is_some()
            || request.draft_device.is_some()
            || request
                .provenance
                .get("task.prefill_chunk")
                .is_some_and(|origin| *origin != Origin::Builtin)
        {
            return Err(Error::Unsupported(
                "automatic indexed CPU acquisition requires one direct model with original sidecars and no diagnostic, draft or prefill overrides".into(),
            ));
        }
        if request.task.max_tokens > request.task.context {
            return Err(bad("max-tokens exceeds indexed CPU context"));
        }
        return Ok("CPU");
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    if let Some(backend) = super::qwen_source::select_backend(request, inventory, target)? {
        use super::qwen_source::SelectedBackend;
        super::qwen_source::preflight_acquisition(request, inventory, backend)?;
        return Ok(match backend {
            SelectedBackend::Cuda => "CUDA",
            SelectedBackend::Hip => "ROCm",
        });
    }
    Err(Error::Unsupported(
        "no eligible original Qwen acquisition route".into(),
    ))
}

#[cfg(cache_host)]
pub(crate) fn acquire_missing(
    request: &Request,
    inventory: &devices::Inventory,
    offer: bool,
    pull: bool,
    missing: &MissingSource,
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
) -> Result<String> {
    if request.diagnostics.dry_run || !(offer || pull) {
        return Err(missing.not_cached());
    }
    #[cfg(all(
        feature = "acquisition",
        feature = "model-qwen35",
        feature = "text",
        target_os = "linux",
        any(feature = "cpu", feature = "cuda", feature = "hip")
    ))]
    {
        let name = &missing.target;
        let recipe = zerogravity::models::QwenPullRecipe::for_target(name)?;
        let backend = acquisition_backend(request, inventory, recipe.target())?;
        let disk = missing.disk.unwrap_or(crate::pull::default_disk_limit());
        if recipe.bytes() > disk {
            return Err(Error::Limit("approved source exceeds existing cache disk policy; acquire explicitly with sufficient disk limit".into()));
        }
        crate::output::emit!(
            Status,
            "Model {name} not cached · {} @ {} · {:.2} GiB · {backend}",
            recipe.repository(),
            recipe.revision(),
            recipe.bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        if !pull && !super::input::confirm_download()? {
            return Err(Error::Unsupported(
                "download declined; no acquisition performed".into(),
            ));
        }
        crate::pull::acquire_for_run(&recipe, &missing.root, disk, cancel)?;
        Ok(recipe.snapshot().into())
    }
    #[cfg(not(all(
        feature = "acquisition",
        feature = "model-qwen35",
        feature = "text",
        target_os = "linux",
        any(feature = "cpu", feature = "cuda", feature = "hip")
    )))]
    {
        let _ = (inventory, &missing.root, missing.disk, cancel);
        if pull {
            Err(Error::Unsupported("automatic catalog acquisition requires acquisition and a supported Linux CPU or GPU text route; use explicit model pull".into()))
        } else {
            Err(missing.not_cached())
        }
    }
}
