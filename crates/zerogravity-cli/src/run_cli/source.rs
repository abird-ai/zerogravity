//! Exact cold source selection before choosing the original execution adapter.
use super::execute::Mode;
use super::*;

#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
pub(super) fn resolve(
    request: &mut Request,
    inventory: &devices::Inventory,
    mode: Mode,
) -> Result<()> {
    let Entrypoint::Model(id) = &request.entrypoint else {
        return Ok(());
    };
    let i = request
        .graph
        .models
        .iter()
        .position(|model| &model.id == id)
        .ok_or_else(|| bad("direct entrypoint model absent"))?;
    if request.graph.models[i].native_artifacts.is_some() {
        if mode.pull {
            return Err(bad(
                "--pull cannot acquire finite native diagnostic artifacts",
            ));
        }
        return Ok(());
    }
    match select_model(&mut request.graph.models[i])? {
        Selection::Missing(missing) => {
            let digest =
                acquire_missing(request, inventory, mode.offer, mode.pull, &missing, None)?;
            bind(&mut request.graph.models[i], digest)?;
        }
        Selection::Cached(snapshot) => {
            // The exact original snapshot cannot fall through to the GGUF
            // loader just because this CLI lacks its execution backend.
            #[cfg(feature = "model-qwen35")]
            if zerogravity::models::qwen_target_for_snapshot(&snapshot.digest).is_some()
                && !cfg!(all(
                    feature = "text",
                    any(feature = "cuda", feature = "hip")
                ))
            {
                return Err(Error::Unsupported("Original Qwen requires a compiled CUDA or ROCm text route; choose a supported GGUF for CPU".into()));
            }
            // Read the same selected metadata in minimal cache-only builds.
            let _ = snapshot;
        }
        Selection::Local => {}
    }
    Ok(())
}

#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
use zerogravity::loading::source::MissingSource;
#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
pub(crate) use zerogravity::loading::source::{Selection, bind, select_model};

#[cfg(not(all(feature = "cache", any(target_os = "linux", target_os = "macos"))))]
pub(super) fn resolve(_: &mut Request, _: &devices::Inventory, mode: Mode) -> Result<()> {
    let _ = mode.offer;
    if mode.pull {
        return Err(Error::Unsupported(
            if cfg!(windows) {
                "run --pull is unavailable on Windows; use model pull for explicit acquisition, not execution qualification"
            } else {
                "--pull requires acquisition on a platform with a supported execution route"
            }.into(),
        ));
    }
    Ok(())
}

#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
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
        any(feature = "cuda", feature = "hip")
    ))]
    {
        let name = &missing.target;
        let recipe = zerogravity::models::QwenPullRecipe::for_target(name)?;
        let backend = super::qwen_source::select_backend(request, inventory, recipe.target())?
            .ok_or_else(|| Error::Unsupported("approved original HF source has no eligible compiled GPU route; choose an explicitly acquired GGUF for CPU".into()))?;
        // Preserve selected device/profile and source-geometry refusal BEFORE
        // any network intent. The original loader remains final admission.
        super::qwen_source::preflight_acquisition(request, inventory, backend)?;
        let disk = missing.disk.unwrap_or(crate::pull::default_disk_limit());
        if recipe.bytes() > disk {
            return Err(Error::Limit("approved source exceeds existing cache disk policy; acquire explicitly with sufficient disk limit".into()));
        }
        crate::output::emit!(
            Status,
            "Model {name} not cached · {} @ {} · {:.2} GiB · {:?}",
            recipe.repository(),
            recipe.revision(),
            recipe.bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            backend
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
        any(feature = "cuda", feature = "hip")
    )))]
    {
        let _ = (inventory, &missing.root, missing.disk, cancel);
        if pull {
            Err(Error::Unsupported("automatic catalog acquisition requires the optional acquisition and qualified source-bound GPU features; use explicit model pull".into()))
        } else {
            Err(missing.not_cached())
        }
    }
}
