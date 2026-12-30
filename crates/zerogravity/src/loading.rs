//! Shared canonical resident text preparation. Original loaders retain source
//! authentication, physical admission and atomic route publication.
#[cfg(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub mod pull;
#[cfg(all(
    feature = "model-qwen35",
    feature = "text",
    feature = "cache",
    target_os = "linux",
    any(feature = "cuda", feature = "hip")
))]
pub mod qwen_source;
#[cfg(all(target_os = "linux", feature = "cpu", feature = "model-qwen35"))]
mod windowed;
#[cfg(all(target_os = "linux", feature = "cpu", feature = "model-qwen35"))]
pub(crate) use windowed::WindowedSource;
#[cfg(all(target_os = "linux", feature = "cpu", feature = "model-qwen35"))]
pub use windowed::{WindowedText, indexed_cpu_selected};
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub mod source;

/// Explicit acquisition adapter. Called only after the complete cold route
/// policy and eligible backend have been checked; no implicit transfer or UI.
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub type AcquisitionHandler = dyn Fn(
        &crate::run_policy::Request,
        &crate::devices::Inventory,
        &source::MissingSource,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> crate::Result<String>
    + Send
    + Sync;

use crate::{
    Error,
    control::ControlPlane,
    models::TextLoadPolicy,
    pipeline::ModelInstance,
    pipelines::ServeDoc,
    run_policy::{Request, SourceSelector},
    runtime::{SchedulerLimits, text as engine},
};
use engine::ServiceError;
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

fn invalid(message: &'static str) -> ServiceError {
    ServiceError::new(400, "invalid_config", message)
}
fn core(error: Error) -> ServiceError {
    ServiceError::inference(error)
}

pub const DEFAULT_WORKERS: usize = 2;
pub const DEFAULT_ACTIVE: usize = 2;
pub const DEFAULT_HOST_MIB: usize = 4096;

pub struct Acquisition {
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub acquire: Option<Arc<AcquisitionHandler>>,
    pub cancel: Arc<AtomicBool>,
}
impl Acquisition {
    fn requested(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }
}

pub struct Plan {
    /// Recommended outer scheduler limits. Loading reuses the caller runtime.
    pub limits: SchedulerLimits,
    load: Load,
}
enum Load {
    #[cfg_attr(
        not(all(
            feature = "model-qwen35",
            feature = "text",
            feature = "cache",
            any(target_os = "linux", target_os = "macos", windows)
        )),
        allow(dead_code, reason = "no canonical resident route compiled")
    )]
    Declared(Vec<ModelInstance>, TextLoadPolicy, Option<PathBuf>),
    #[cfg(all(
        feature = "model-qwen35",
        feature = "text",
        feature = "cache",
        target_os = "linux",
        any(feature = "cpu", feature = "cuda", feature = "hip")
    ))]
    Native(crate::models::ModelLoadRequest),
}
impl Plan {
    /// Geometry-derived target of a declared GGUF route, not its user alias.
    pub fn gguf_target(&self, alias: &str) -> Option<&str> {
        match &self.load {
            Load::Declared(models, _, _) => models
                .iter()
                .find(|model| model.id == alias)
                .map(|model| model.target.as_str()),
            #[cfg(all(
                feature = "model-qwen35",
                feature = "text",
                feature = "cache",
                target_os = "linux",
                any(feature = "cpu", feature = "cuda", feature = "hip")
            ))]
            Load::Native(_) => None,
        }
    }

    /// Share the planner flag with the supervised operation through publication.
    pub(crate) fn cancellation(&self) -> Option<Arc<AtomicBool>> {
        #[cfg(all(target_os = "linux", feature = "cpu", feature = "model-qwen35"))]
        if let Load::Native(crate::models::ModelLoadRequest::Windowed(load)) = &self.load {
            return Some(load.cancel.clone());
        }
        None
    }

    pub(crate) fn aliases(&self) -> Vec<String> {
        match &self.load {
            Load::Declared(models, _, _) => models.iter().map(|model| model.id.clone()).collect(),
            #[cfg(all(
                feature = "model-qwen35",
                feature = "text",
                feature = "cache",
                target_os = "linux",
                any(feature = "cpu", feature = "cuda", feature = "hip")
            ))]
            Load::Native(request) => request.aliases(),
        }
    }

    pub fn load(self, control: ControlPlane<'_>) -> Result<(), ServiceError> {
        match self.load {
            Load::Declared(models, policy, cache_root) => {
                control.load_declared(&models, policy, cache_root.as_deref())
            }
            #[cfg(all(
                feature = "model-qwen35",
                feature = "text",
                feature = "cache",
                target_os = "linux",
                any(feature = "cpu", feature = "cuda", feature = "hip")
            ))]
            Load::Native(request) => control.load(request),
        }
    }
}

pub fn route(id: Option<&str>, source: &str) -> Result<ModelInstance, ServiceError> {
    let selector = SourceSelector::parse(source).map_err(core)?;
    let id = if let Some(id) = id {
        id.to_owned()
    } else {
        match &selector {
            SourceSelector::Local(path) => {
                path.file_stem().and_then(|s| s.to_str()).map(str::to_owned)
            }
            SourceSelector::Name(name)
            | SourceSelector::ByName(name)
            | SourceSelector::Snapshot(name) => Some(name.clone()),
            SourceSelector::Catalog(name) => name.rsplit('/').next().map(str::to_owned),
            SourceSelector::HuggingFace(locator) | SourceSelector::GitHub(locator) => locator
                .split('@')
                .next()
                .and_then(|repo| repo.rsplit('/').next())
                .map(str::to_owned),
            SourceSelector::Http(_) => None,
        }
        .ok_or_else(|| invalid("use --model ID=MODEL for this source"))?
    };
    engine::validate_alias(&id)?;
    Ok(ModelInstance {
        id,
        target: String::new(),
        source: Some(source.into()),
        model_config: None,
        tokenizer: None,
        snapshot: None,
        native_artifacts: None,
    })
}

/// Prepare only local or already acquired bytes. Missing data is an explicit
/// error; callers use pull or provide an acquisition adapter separately.
pub fn prepare(
    request: Request,
    settings: ServeDoc,
    pending_override: Option<Option<usize>>,
    cancel: Arc<AtomicBool>,
    observe_route: &dyn Fn(&str),
) -> Result<Option<Plan>, ServiceError> {
    prepare_in(
        request,
        settings,
        pending_override,
        cancel,
        observe_route,
        None,
    )
}

/// Prepare existing bytes within the caller's fixed cache namespace.
pub fn prepare_in(
    request: Request,
    settings: ServeDoc,
    pending_override: Option<Option<usize>>,
    cancel: Arc<AtomicBool>,
    observe_route: &dyn Fn(&str),
    cache_root: Option<&std::path::Path>,
) -> Result<Option<Plan>, ServiceError> {
    prepare_with_acquisition_in(
        request,
        settings,
        pending_override,
        Acquisition {
            cancel,
            #[cfg(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            acquire: None,
        },
        observe_route,
        cache_root,
    )
}

pub fn prepare_with_acquisition(
    request: Request,
    settings: ServeDoc,
    pending_override: Option<Option<usize>>,
    acquisition: Acquisition,
    observe_route: &dyn Fn(&str),
) -> Result<Option<Plan>, ServiceError> {
    prepare_with_acquisition_in(
        request,
        settings,
        pending_override,
        acquisition,
        observe_route,
        None,
    )
}

pub fn prepare_with_acquisition_in(
    request: Request,
    settings: ServeDoc,
    pending_override: Option<Option<usize>>,
    acquisition: Acquisition,
    observe_route: &dyn Fn(&str),
    cache_root: Option<&std::path::Path>,
) -> Result<Option<Plan>, ServiceError> {
    let pending = pending_override.unwrap_or(settings.max_pending_requests);
    let active = settings.active_per_worker.unwrap_or(DEFAULT_ACTIVE);
    // Validate the complete declaration and transport policy before source or
    // credential IO, including an absent or duplicate model ID.
    engine::validate_aliases(request.graph.models.iter().map(|m| m.id.as_str()))?;
    engine::validate_config(
        request.graph.models.len(),
        settings.workers.unwrap_or(1),
        active,
        request.task.context,
        request.task.max_tokens,
        pending,
    )?;
    crate::configuration::validate_serving_capacity(&settings).map_err(core)?;
    if request.diagnostics.dry_run
        || request.diagnostics.audit_logits_jsonl.is_some()
        || request.diagnostics.audit_layers_jsonl.is_some()
        || request.draft_device.is_some()
    {
        return Err(invalid(
            "serve does not run one-shot diagnostics or draft-device overrides",
        ));
    }
    crate::run::validate_serving_source_request(&request).map_err(core)?;
    if acquisition.requested() {
        return Ok(None);
    }
    #[cfg(all(
        feature = "model-qwen35",
        feature = "text",
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    {
        prepare_routes(
            request,
            settings,
            pending,
            active,
            acquisition,
            observe_route,
            cache_root,
        )
    }
    #[cfg(not(all(
        feature = "model-qwen35",
        feature = "text",
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    )))]
    {
        let _ = (
            request,
            settings,
            pending,
            active,
            observe_route,
            cache_root,
        );
        Err(ServiceError::new(
            400,
            "backend_not_compiled",
            "canonical serving requires model-qwen35, text and a supported cache/backend",
        ))
    }
}

#[cfg(all(
    feature = "model-qwen35",
    feature = "text",
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
fn limits(max_active: usize, max_queued: Option<usize>) -> SchedulerLimits {
    SchedulerLimits {
        max_active,
        max_queued,
        ..Default::default()
    }
}

/// Cold source route observation shared by the canonical planner and
/// both control clients. Candidate is not authenticated or admitted.
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CachedRoute {
    #[cfg(feature = "model-qwen35")]
    Qwen4 {
        hip: bool,
    },
    #[cfg(feature = "model-qwen35")]
    OriginalQwen {
        cpu: bool,
        cuda: bool,
        hip: bool,
    },
    Gguf,
    Refused {
        code: &'static str,
        reason: &'static str,
    },
}
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub fn cached_route(digest: &str, layout: crate::cache::SourceLayout) -> CachedRoute {
    use CachedRoute::*;
    let unsupported = |reason| Refused {
        code: "unsupported_source_route",
        reason,
    };
    let uncompiled = |reason| Refused {
        code: "backend_not_compiled",
        reason,
    };
    #[cfg(not(feature = "model-qwen35"))]
    let _ = digest;
    if layout.weights == 0 {
        return unsupported("Snapshot has no weight payloads; acquire a complete model source");
    }
    if !cfg!(all(feature = "model-qwen35", feature = "text")) {
        return uncompiled("Canonical text model consumer is not compiled");
    }
    #[cfg(feature = "model-qwen35")]
    if let Some(target) = crate::models::qwen_target_for_snapshot(digest) {
        let cuda = cfg!(all(target_os = "linux", feature = "cuda")) && target != "qwen3.8-27b";
        let hip = cfg!(all(target_os = "linux", feature = "hip"));
        let cpu = cfg!(all(target_os = "linux", feature = "cpu"));
        return if cpu || cuda || hip {
            OriginalQwen { cpu, cuda, hip }
        } else {
            uncompiled("Original Qwen requires Linux CPU, ROCm or an eligible CUDA source route")
        };
    }
    #[cfg(feature = "model-qwen35")]
    if crate::models::qwen4::for_snapshot(digest).is_some() {
        return if cfg!(all(target_os = "linux", feature = "cpu")) {
            Qwen4 {
                hip: cfg!(feature = "hip"),
            }
        } else {
            uncompiled("Qwen4 requires Linux CPU support, including for ROCm host operations")
        };
    }
    if let Some(reason) = layout.single_gguf_refusal() {
        return unsupported(reason);
    }
    if !cfg!(any(
        feature = "cpu",
        all(target_os = "linux", feature = "hip")
    )) {
        return uncompiled("Canonical GGUF requires a compiled CPU or Linux ROCm route");
    }
    Gguf
}

#[cfg(all(
    feature = "model-qwen35",
    feature = "text",
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
fn prepare_routes(
    mut request: Request,
    settings: ServeDoc,
    pending: Option<usize>,
    active: usize,
    acquisition: Acquisition,
    observe_route: &dyn Fn(&str),
    cache_root: Option<&std::path::Path>,
) -> Result<Option<Plan>, ServiceError> {
    use crate::run_policy::Backend;
    // Resolve all declarations cold. A missing source is not permission to
    // download: first select one supported original route set and its policy.
    let mut missing = None;
    let mut original: Option<String> = None;
    let mut gguf = false;
    for model in &mut request.graph.models {
        if model.source.is_none()
            || model.native_artifacts.is_some()
            || model.model_config.is_some()
            || model.tokenizer.is_some()
        {
            return Err(invalid(
                "canonical serve requires an explicit source and original role-bound sidecars; use legacy diagnostic routes for overrides",
            ));
        }
        if model.snapshot.is_some()
            && matches!(
                SourceSelector::parse(model.source.as_deref().expect("checked source"))
                    .map_err(core)?,
                SourceSelector::Local(_)
            )
        {
            return Err(invalid(
                "local serving source cannot carry a cache snapshot pin",
            ));
        }
        let original_digest = match source::select_model_in(model, cache_root).map_err(core)? {
            source::Selection::Local => None,
            source::Selection::Missing(selected) => {
                let digest = selected.expected_snapshot().map_err(core)?.to_owned();
                if missing.is_none() {
                    missing = Some(selected);
                }
                source::bind(model, digest.clone()).map_err(core)?;
                Some(digest)
            }
            source::Selection::Cached(snapshot) => {
                match cached_route(&snapshot.digest, snapshot.manifest.source_layout()) {
                    CachedRoute::OriginalQwen { .. } | CachedRoute::Qwen4 { .. } => {
                        Some(snapshot.digest)
                    }
                    CachedRoute::Gguf => None,
                    CachedRoute::Refused { code, reason } => {
                        return Err(ServiceError::from_core(
                            400,
                            code,
                            Error::Unsupported(reason.into()),
                        ));
                    }
                }
            }
        };
        if let Some(digest) = original_digest {
            if original.as_ref().is_some_and(|old| *old != digest) {
                return Err(invalid(
                    "source-bound serving requires one distinct approved weight snapshot",
                ));
            }
            original = Some(digest);
        } else {
            gguf = true;
        }
    }
    if let Some(missing) = &missing
        && acquisition.acquire.is_none()
    {
        return Err(core(missing.not_cached()));
    }
    if gguf && original.is_some() {
        return Err(invalid("cannot mix generic GGUF and source-bound serving"));
    }
    let inventory = crate::devices::discover().map_err(core)?;
    if acquisition.requested() {
        return Ok(None);
    }
    if let Some(digest) = original {
        #[cfg(all(
            target_os = "linux",
            any(feature = "cpu", feature = "cuda", feature = "hip")
        ))]
        let acquire = || -> Result<bool, ServiceError> {
            if let Some(missing) = &missing {
                match acquisition
                    .acquire
                    .as_ref()
                    .expect("explicit acquisition checked")(
                    &request,
                    &inventory,
                    missing,
                    acquisition.cancel.clone(),
                ) {
                    Ok(acquired) if acquired == digest => {}
                    Ok(_) => return Err(invalid("acquisition returned a different snapshot")),
                    Err(error) => {
                        #[cfg(feature = "acquisition")]
                        if acquisition.requested()
                            && crate::control::DownloadStatus::from_error(&error)
                                == crate::control::DownloadStatus::Cancelled
                        {
                            return Ok(false);
                        }
                        return Err(core(error));
                    }
                }
            }
            Ok(!acquisition.requested())
        };
        #[cfg(all(target_os = "linux", feature = "cpu"))]
        if let Some(source) =
            windowed::select(&request, &inventory, &digest, &settings).map_err(core)?
        {
            let config = crate::runtime::TextConfig {
                workers: 1,
                active_per_worker: active,
                max_context: request.task.context,
                max_output: request.task.max_tokens,
                host_mib: settings.host_mib.unwrap_or(DEFAULT_HOST_MIB),
                max_pending: pending,
            };
            check_host(&request, &inventory, config.host_mib)?;
            observe_route(source.label());
            if !acquire()? {
                return Ok(None);
            }
            if missing.is_some() {
                let fresh = crate::devices::discover().map_err(core)?;
                windowed::require_cpu(&request, &fresh).map_err(core)?;
                check_host(&request, &fresh, config.host_mib)?;
            }
            let load = WindowedText::new(
                request.graph.models.remove(0).id,
                cache_root,
                digest,
                source,
                config,
                acquisition.cancel,
            )
            .map_err(core)?;
            return Ok(Some(Plan {
                limits: limits(active, pending),
                load: Load::Native(crate::models::ModelLoadRequest::Windowed(Box::new(load))),
            }));
        }
        #[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
        {
            if settings.workers.unwrap_or(1) != 1 {
                return Err(invalid("original GPU serving requires one worker"));
            }
            let profile = crate::models::QwenServingProfile {
                active,
                context: request.task.context,
                output: request.task.max_tokens,
                max_pending: pending,
                cohort_width: 0,
                prefix_retention: settings.prefix_retention(),
                projection_arithmetic: settings.projection_arithmetic.unwrap_or_default(),
            };
            profile.validate_base()?;
            let target = crate::models::qwen_target_for_snapshot(&digest).expect("approved digest");
            let selected =
                qwen_source::require_source_backend(&request, &inventory, target).map_err(core)?;
            qwen_source::validate_host_override(&request, selected, settings.host_mib)
                .map_err(core)?;
            if profile.projection_arithmetic != crate::models::ProjectionArithmetic::Auto {
                profile
                    .with_cohort(settings.cohort_width)?
                    .validate_projection_arithmetic(
                        selected == qwen_source::SelectedBackend::Hip
                            && request.numerical.as_deref() == Some("native"),
                        target,
                    )?;
            }
            // Record the selected route before device budget/weight admission.
            // The loaded registration remains authoritative for physical placement.
            observe_route(match selected {
                qwen_source::SelectedBackend::Cuda => "CUDA · device 0",
                qwen_source::SelectedBackend::Hip => "ROCm · device 0",
            });
            if settings.device_mib.is_some() && selected != qwen_source::SelectedBackend::Hip {
                return Err(invalid(
                    "canonical device-mib currently requires original ROCm source",
                ));
            }
            if !acquire()? {
                return Ok(None);
            }
            // Consent/transfer can outlive the original observation. Refresh
            // and require the SAME selected backend, never silently fall back.
            let inventory = crate::devices::discover().map_err(core)?;
            if qwen_source::select_backend(&request, &inventory, target).map_err(core)?
                != Some(selected)
            {
                return Err(invalid(
                    "original selected GPU route changed during startup",
                ));
            }
            let root = crate::cache::paths::process_root(cache_root).map_err(core)?;
            let metadata = crate::cache::CacheMetadata::open(&root).map_err(core)?;
            let cache = crate::cache::CacheOptions::new(
                Some(root),
                metadata.disk_limit_bytes().map_err(core)?,
            );
            let aliases = request
                .graph
                .models
                .iter()
                .map(|model| model.id.clone())
                .collect::<Vec<_>>();
            // Keep the common policy alive through request construction.
            // Aliases are borrowed from the still-resolved declaration.
            let load = qwen_source::load_request(
                &request,
                &inventory,
                selected,
                aliases,
                cache,
                digest,
                qwen_source::SourceLoadOptions {
                    profile,
                    cohort_width: settings.cohort_width,
                    device_mib: settings.device_mib,
                    host_mib: settings.host_mib,
                },
            )
            .map_err(core)?
            .with_prefix_ssd(settings.prefix_ssd().map_err(core)?)
            .map_err(core)?;
            return Ok(Some(Plan {
                limits: limits(active, pending),
                load: Load::Native(load),
            }));
        }
        #[cfg(not(all(target_os = "linux", any(feature = "cuda", feature = "hip"))))]
        {
            let _ = (digest, missing, inventory);
            return Err(ServiceError::new(
                400,
                "backend_not_compiled",
                "No compiled Linux source backend supports this request.",
            ));
        }
    }

    if settings.projection_arithmetic.unwrap_or_default()
        != crate::models::ProjectionArithmetic::Auto
    {
        return Err(invalid(
            "reference64 requires original native ROCm source serving",
        ));
    }
    if settings.prefix_retention().requires_cache() {
        return Err(invalid(
            "explicit prefix retention requires an eligible original paged GPU source",
        ));
    }
    if request.numerical.as_deref() == Some("native") {
        return Err(invalid(
            "native arithmetic requires original ROCm source serving",
        ));
    }
    let host_mib = settings.host_mib.unwrap_or(DEFAULT_HOST_MIB);
    let (workers, policy) = match request.backend {
        #[cfg(all(target_os = "linux", feature = "hip"))]
        Backend::Rocm => {
            use crate::{devices::GpuBackend, run_policy::Entrypoint};
            if !request.graph.pipelines.is_empty()
                || !request.graph.routes.is_empty()
                || !matches!(
                    (request.graph.models.as_slice(), &request.entrypoint),
                    ([model], Entrypoint::Model(id)) if model.id == *id
                )
            {
                return Err(invalid(
                    "canonical ROCm GGUF requires one model as the direct entrypoint and no pipelines or routes",
                ));
            }
            if settings.workers.unwrap_or(1) != 1
                || active > crate::builtins::text::gpu::MAX_ACTIVE
                || settings.prefix_cache == Some(true)
            {
                return Err(invalid(
                    "ROCm GGUF requires one worker, active=1..8 and no prefix cache",
                ));
            }
            let (device_mib, provider_mib, admission) =
                qwen_source::hip_gguf_limits(&request, &inventory, settings.device_mib)
                    .map_err(core)?;
            let profile = crate::builtins::text::GpuProfile {
                workers: 1,
                active,
                context: request.task.context,
                output: request.task.max_tokens,
                provider_mib,
                device_mib,
                cohort_width: settings.cohort_width.unwrap_or(0),
                host_mib,
                max_pending: pending,
            };
            crate::builtins::text::gpu::validate_profile(GpuBackend::Hip, &profile)?;
            observe_route("ROCm · device 0");
            let policy = TextLoadPolicy::HipGguf { profile, admission };
            (profile.workers, policy)
        }
        Backend::Auto | Backend::Cpu if cfg!(feature = "cpu") => {
            if settings.cohort_width.is_some() || settings.device_mib.is_some() {
                return Err(invalid(
                    "canonical CPU GGUF serving does not accept GPU cohort/device limits",
                ));
            }
            let workers = settings.workers.unwrap_or(DEFAULT_WORKERS);
            engine::validate_config(
                request.graph.models.len(),
                workers,
                active,
                request.task.context,
                request.task.max_tokens,
                pending,
            )?;
            let allowed = crate::devices::allowed(&request, &inventory).map_err(core)?;
            if !allowed.iter().any(|device| device.class == "host-memory") {
                return Err(invalid("selected devices do not include CPU"));
            }
            observe_route("CPU · cpu:0");
            let config = crate::runtime::TextConfig {
                workers,
                active_per_worker: active,
                max_context: request.task.context,
                max_output: request.task.max_tokens,
                host_mib,
                max_pending: pending,
            };
            (workers, TextLoadPolicy::Cpu(config))
        }
        _ => {
            return Err(invalid(
                "canonical GGUF requires CPU or explicit Linux ROCm",
            ));
        }
    };
    check_host(&request, &inventory, host_mib)?;
    for model in &mut request.graph.models {
        // Use the same sidecar directory as the resident loader, including
        // when the supplied GGUF path is a symlink into another directory.
        if model.snapshot.is_none()
            && let Some(path) = &mut model.source
        {
            *path = std::fs::canonicalize(&*path)
                .map_err(|_| invalid("cannot resolve local GGUF source"))?
                .into_os_string()
                .into_string()
                .map_err(|_| invalid("resolved local GGUF path must be UTF-8"))?;
        }
        model.target = crate::prepare::gguf_target_in(model, request.task.context, cache_root)
            .map_err(core)?;
    }
    Ok(Some(Plan {
        limits: limits(workers * active, pending),
        load: Load::Declared(
            request.graph.models,
            policy,
            cache_root.map(std::path::Path::to_path_buf),
        ),
    }))
}

#[cfg(all(
    feature = "model-qwen35",
    any(target_os = "linux", target_os = "macos", windows)
))]
fn check_host(
    request: &Request,
    inventory: &crate::devices::Inventory,
    host_mib: usize,
) -> Result<(), ServiceError> {
    // GPU compute allowlists exclude CPU, not the source's host backing.
    let host = inventory
        .devices
        .iter()
        .find(|device| device.class == "host-memory")
        .ok_or_else(|| invalid("host memory observation unavailable"))?;
    let (ceiling, available) = host
        .ceiling
        .zip(host.available)
        .ok_or_else(|| invalid("host memory availability unknown"))?;
    let backing = crate::resource_arbiter::ResourceArbiter::process_shared()
        .host_backing()
        .map_err(core)?;
    let margin = request.headroom.bytes(ceiling, true).map_err(core)?;
    let usable = backing.conservative_available(ceiling, available, margin);
    if host_mib as u64 * 1024 * 1024 > usable {
        return Err(core(Error::resource(
            "host memory",
            "serving envelope after headroom",
            host_mib as u64 * 1024 * 1024,
            usable,
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::config::{RunOverrides, resolve_serving};

    fn request() -> Request {
        resolve_serving(
            None,
            RunOverrides::default(),
            vec![route(Some("model"), "./nonexistent/model.gguf").unwrap()],
            &std::env::temp_dir(),
        )
        .unwrap()
        .0
    }

    #[test]
    fn cancellation_finishes_before_source_or_device_io() {
        let request = request();
        let cancelled = Arc::new(AtomicBool::new(true));
        let result = prepare(request, ServeDoc::default(), None, cancelled, &|_| {
            panic!("cancelled preparation observed a device route");
        });
        if cfg!(any(
            feature = "cpu",
            feature = "cuda",
            feature = "hip",
            feature = "vulkan"
        )) {
            assert!(result.unwrap().is_none());
        } else {
            // Cold policy checks precede cancellation, even for a metadata-only reader.
            let error = result.err().expect("no compiled backend for auto");
            assert_eq!((error.status, error.code), (400, "unsupported"));
        }
    }

    #[test]
    fn invalid_route_set_never_invokes_acquisition() {
        let mut request = request();
        request.graph.models.push(request.graph.models[0].clone());
        #[cfg(all(
            feature = "cache",
            any(target_os = "linux", target_os = "macos", windows)
        ))]
        let acquire: Arc<AcquisitionHandler> = Arc::new(|_, _, _, _| {
            panic!("invalid declaration attempted acquisition");
        });
        assert!(
            prepare_with_acquisition(
                request,
                ServeDoc::default(),
                None,
                Acquisition {
                    cancel: Arc::new(AtomicBool::new(false)),
                    #[cfg(all(
                        feature = "cache",
                        any(target_os = "linux", target_os = "macos", windows)
                    ))]
                    acquire: Some(acquire),
                },
                &|_| panic!("invalid declaration observed a device route"),
            )
            .is_err()
        );
    }

    #[cfg(all(
        feature = "model-qwen35",
        feature = "text",
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    #[test]
    fn local_source_cannot_be_reinterpreted_as_a_cached_snapshot() {
        let mut request = request();
        request.graph.models[0].snapshot = Some("a".repeat(64));
        let error = prepare(
            request,
            ServeDoc::default(),
            None,
            Arc::new(AtomicBool::new(false)),
            &|_| panic!("invalid pin observed a device route"),
        )
        .err()
        .expect("local snapshot pin refused");
        assert!(
            error
                .to_string()
                .contains("local serving source cannot carry a cache snapshot pin")
        );
    }

    #[cfg(all(feature = "model-qwen35", feature = "cpu", target_os = "linux"))]
    #[test]
    fn split_weights_require_an_exact_pair_and_matching_target() {
        use crate::models::qwen4;
        let weights = qwen4::snapshot_for_name("qwen4-35b-a3b-q8").unwrap();
        let layout = crate::cache::SourceLayout {
            weights: 2,
            gguf: 2,
            ..Default::default()
        };
        assert!(matches!(
            cached_route(weights, layout),
            CachedRoute::Qwen4 { .. }
        ));
        assert!(matches!(
            cached_route(qwen4::TEXT, layout),
            CachedRoute::Refused { .. }
        ));
        let mut model = route(Some("local"), "qwen4-35b-a3b-q8").unwrap();
        model.target = "qwen3.8-27b".into();
        assert!(source::bind(&mut model, weights.into()).is_err());
        model.target.clear();
        source::bind(&mut model, weights.into()).unwrap();
        assert_eq!(model.target, qwen4::TARGET);
        assert_eq!(model.snapshot.as_deref(), Some(weights));
    }

    #[cfg(all(feature = "model-qwen35", feature = "hip", target_os = "linux"))]
    #[test]
    fn explicit_rocm_gguf_checks_local_worker_policy_before_device_admission() {
        let layout = crate::cache::SourceLayout {
            weights: 1,
            gguf: 1,
            configs: 1,
            tokenizers: 1,
            ..Default::default()
        };
        assert_eq!(cached_route("unlisted", layout), CachedRoute::Gguf);

        let cases = [
            (2, 2, None, false),
            (1, 16, Some(16), false),
            (1, 2, Some(2), true),
        ];
        for (workers, active, cohort_width, prefix) in cases {
            let mut request = request();
            request.backend = crate::run_policy::Backend::Rocm;
            let error = prepare(
                request,
                ServeDoc {
                    workers: Some(workers),
                    active_per_worker: Some(active),
                    cohort_width,
                    prefix_cache: Some(prefix),
                    ..Default::default()
                },
                None,
                Arc::new(AtomicBool::new(false)),
                &|_| panic!("invalid worker policy reached device selection"),
            )
            .err()
            .expect("invalid ROCm GGUF worker policy must be refused");
            assert!(error.message.contains("ROCm GGUF requires one worker"));
        }
    }

    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    #[test]
    fn source_layout_observation_does_not_admit_unapproved_original_weights() {
        assert!(matches!(
            cached_route(
                "unapproved",
                crate::cache::SourceLayout {
                    weights: 2,
                    safetensors: 2,
                    configs: 1,
                    tokenizers: 1,
                    ..Default::default()
                }
            ),
            CachedRoute::Refused { .. }
        ));
    }
}
