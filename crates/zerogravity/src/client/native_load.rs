use super::*;
use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

pub(super) fn native_aliases(request: &ModelLoadRequest) -> Vec<String> {
    request.aliases()
}

pub(crate) const CONFIGURED_LOADING_COMPILED: bool = cfg!(all(
    feature = "model-qwen35",
    feature = "text",
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows),
    any(
        feature = "cpu",
        all(target_os = "linux", any(feature = "cuda", feature = "hip"))
    )
));

/// Restricted explicit selector; host document routes retain their trusted paths.
pub(crate) fn configured_route(
    source: &str,
) -> std::result::Result<crate::pipeline::ModelInstance, ServiceError> {
    let explicit = source
        .split_once('=')
        .filter(|(alias, _)| crate::runtime::text::validate_alias(alias).is_ok());
    let (alias, source) = explicit.map_or((None, source), |(alias, source)| (Some(alias), source));
    let selector =
        crate::run_policy::SourceSelector::parse(source).map_err(ServiceError::inference)?;
    if matches!(
        selector,
        crate::run_policy::SourceSelector::Local(_) | crate::run_policy::SourceSelector::Http(_)
    ) {
        return Err(ServiceError::new(
            403,
            "configured_source_denied",
            "configured loading accepts cached or catalog selectors; host paths and URLs require trusted configuration",
        ));
    }
    crate::loading::route(alias, source)
}

fn require_not_cancelled(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Acquire) {
        Err(ServiceError::new(499, "cancelled", "model loading was cancelled").into())
    } else {
        Ok(())
    }
}

fn configured_request(
    target: ConfigurationTarget,
    cache_root: &Path,
    source: Option<&str>,
    require_single: bool,
    cancel: &AtomicBool,
) -> Result<(crate::run_policy::Request, crate::pipelines::ServeDoc)> {
    require_not_cancelled(cancel)?;
    if !cache_root.is_absolute() {
        return Err(crate::Error::Malformed("explicit cache root must be absolute".into()).into());
    }
    let routes = source
        .filter(|source| !source.trim().is_empty())
        .map(|source| configured_route(source.trim()).map(|route| vec![route]))
        .transpose()?
        .unwrap_or_default();
    let snapshot = ConfigurationSnapshot::read(target)?;
    let base = snapshot
        .path()
        .parent()
        .ok_or_else(|| crate::Error::Malformed("configuration parent unavailable".into()))?;
    let document = if snapshot.exists() {
        Some((snapshot.path().to_path_buf(), snapshot.document()?))
    } else {
        None
    };
    let resolved = crate::run::config::resolve_serving(
        document,
        crate::run::config::RunOverrides::default(),
        routes,
        base,
    )?;
    if require_single && resolved.0.graph.models.len() != 1 {
        return Err(ServiceError::new(
            400,
            "single_route_required",
            "quick run requires one source; load the configured route set and select an owner",
        )
        .into());
    }
    require_not_cancelled(cancel)?;
    Ok(resolved)
}

impl Client {
    /// Load the fixed host document's route policy using existing bytes only.
    /// Explicit selectors replace its route table; paths/URLs remain host-owned.
    /// The document is read once inside the original supervised Load operation.
    pub fn load_configured_routes(
        &self,
        target: ConfigurationTarget,
        cache_root: PathBuf,
        source: Option<String>,
        require_single: bool,
    ) -> Operation<Vec<ModelHandle>> {
        let client = self.clone();
        self.shared.submit_recorded(
            OperationKind::Load,
            move |runtime, cancel| {
                require_not_cancelled(cancel)?;
                if runtime.status().phase != crate::diagnostics::RuntimePhase::Empty {
                    return Err(ServiceError::new(
                        409,
                        "route_set_not_empty",
                        "retire the current route set before loading another",
                    )
                    .into());
                }
                let (request, settings) = configured_request(
                    target,
                    &cache_root,
                    source.as_deref(),
                    require_single,
                    cancel,
                )?;
                let plan = crate::loading::prepare_in(
                    request,
                    settings,
                    None,
                    Arc::clone(cancel),
                    &|_| {},
                    Some(&cache_root),
                )?
                .ok_or_else(|| {
                    ServiceError::new(499, "cancelled", "model preparation was cancelled")
                })?;
                require_not_cancelled(cancel)?;
                let aliases = plan.aliases();
                plan.load(runtime.control())?;
                handles_for(&client, &aliases)
            },
            |models| RetainedValue::Models(models.iter().map(ModelHandle::reference).collect()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_configured_sources_never_accept_client_paths_or_urls() {
        for source in [
            "/private/model.gguf",
            "./model.gguf",
            "../config.yaml",
            "models/model.gguf",
            "main=/private/model.gguf",
            "https://example.invalid/model.gguf",
            "main=https://example.invalid/model.gguf",
        ] {
            assert_eq!(
                configured_route(source).unwrap_err().code,
                "configured_source_denied"
            );
        }
        for source in [
            "qwen3.5-0.8b",
            "main=by-name:local-model",
            "catalog:huggingface/org/repo/revision",
        ] {
            assert!(configured_route(source).is_ok(), "{source}");
        }
    }

    #[test]
    fn cancelled_configured_load_does_not_read_document_or_cache() {
        let base = std::env::temp_dir().join("missing");
        let target = ConfigurationTarget::new(base.join("config.yaml"), false).unwrap();
        let error = configured_request(
            target,
            &base.join("cache"),
            None,
            false,
            &AtomicBool::new(true),
        )
        .unwrap_err();
        assert!(matches!(error, RuntimeControlError::Service(error) if error.code == "cancelled"));
    }

    #[test]
    fn configured_document_paths_and_policy_survive_explicit_cached_route_selection() {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "zg-configured-load-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        std::fs::create_dir(&root).unwrap();
        let path = root.join("host.yaml");
        std::fs::write(&path,
            "schema: zerogravity.pipeline.v2\nmodel:\n  - {id: host, target: qwen3.5-0.8b, source: ./absent.gguf}\nrun:\n  backend: cpu\n  device: [cpu:0]\n  task: {context: 64, max_tokens: 3}\nserve:\n  workers: 1\n  active_per_worker: 1\n  host_mib: 128\n  max_context: 32\n  max_output: 2\n"
        ).unwrap();
        let target = ConfigurationTarget::new(path.clone(), false).unwrap();
        let cancelled = AtomicBool::new(false);
        let (configured, _) =
            configured_request(target.clone(), &root.join("cache"), None, true, &cancelled)
                .unwrap();
        assert_eq!(
            configured.graph.models[0].source.as_deref(),
            Some(root.join("./absent.gguf").to_str().unwrap())
        );
        let (explicit, settings) = configured_request(
            target,
            &root.join("cache"),
            Some("selected=by-name:cached"),
            true,
            &cancelled,
        )
        .unwrap();
        assert_eq!(explicit.graph.models[0].id, "selected");
        assert_eq!(
            explicit.graph.models[0].source.as_deref(),
            Some("by-name:cached")
        );
        assert_eq!(explicit.backend, crate::run_policy::Backend::Cpu);
        assert_eq!(explicit.task.context, 32);
        assert_eq!(explicit.task.max_tokens, 2);
        assert_eq!(settings.host_mib, Some(128));
        assert_eq!(settings.workers, Some(1));
        assert_eq!(settings.active_per_worker, Some(1));
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn configured_load_refuses_relative_cache_before_document_io() {
        let target =
            ConfigurationTarget::new(std::env::temp_dir().join("missing/config.yaml"), false)
                .unwrap();
        let error = configured_request(
            target,
            Path::new("relative-cache"),
            None,
            false,
            &AtomicBool::new(false),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("explicit cache root must be absolute")
        );
    }
}
