//! Cold selection only. Weight authentication and worker creation happen in
//! the catalog's cancellable load slot, never during a dry run.
use crate::{
    Error, Result,
    cache::{CacheMetadata, CacheOptions, paths},
    devices::{self, Inventory},
    models::{
        self,
        qwen_source_inventory::{self, CpuDecoder},
        qwen4,
    },
    pipelines::ServeDoc,
    run_policy::{Backend, Entrypoint, Request},
    runtime::TextConfig,
};
use std::{
    path::Path,
    sync::{Arc, atomic::AtomicBool},
};

pub(crate) enum WindowedSource {
    Indexed(CpuDecoder),
    Qwen4 {
        #[cfg(feature = "hip")]
        hip: Option<super::qwen_source::HipWindowAdmission>,
    },
}

impl WindowedSource {
    pub(super) fn label(&self) -> &'static str {
        match self {
            #[cfg(feature = "hip")]
            Self::Qwen4 { hip: Some(_) } => "ROCm · device 0",
            _ => "CPU · cpu:0",
        }
    }
}

/// An already selected source pair or indexed checkpoint. Only the canonical
/// planner constructs this request; no caller-supplied companion manifest.
pub struct WindowedText {
    pub(crate) alias: String,
    pub(crate) cache: CacheOptions,
    pub(crate) snapshot: String,
    pub(crate) source: WindowedSource,
    pub(crate) config: TextConfig,
    pub(crate) cancel: Arc<AtomicBool>,
}

impl WindowedText {
    pub(super) fn new(
        alias: String,
        root: Option<&Path>,
        snapshot: String,
        source: WindowedSource,
        config: TextConfig,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self> {
        let root = paths::process_root(root)?;
        let metadata = CacheMetadata::open(&root)?;
        if matches!(source, WindowedSource::Qwen4 { .. })
            && metadata.snapshot_optional(qwen4::TEXT)?.is_none()
        {
            return Err(Error::Unsupported(format!(
                "Qwen4 requires text snapshot {} in the same model cache as the weights",
                qwen4::TEXT
            )));
        }
        let cache = CacheOptions::new(Some(root), metadata.disk_limit_bytes()?);
        Ok(Self {
            alias,
            cache,
            snapshot,
            source,
            config,
            cancel,
        })
    }
}

pub(super) fn require_cpu(request: &Request, inventory: &Inventory) -> Result<()> {
    if !devices::allowed(request, inventory)?
        .iter()
        .any(|d| d.class == "host-memory")
    {
        return Err(Error::Unsupported(
            "selected devices do not include CPU".into(),
        ));
    }
    Ok(())
}

/// Auto keeps the original GPU preference. CPU is a cold candidate only;
/// a capacity refusal or a failure after selection is never a fallback signal.
pub fn indexed_cpu_selected(
    request: &Request,
    inventory: &Inventory,
    target: &str,
) -> Result<bool> {
    match request.backend {
        Backend::Cpu => {}
        Backend::Auto => {
            #[cfg(any(feature = "cuda", feature = "hip"))]
            match super::qwen_source::require_source_backend(request, inventory, target) {
                Ok(_) => return Ok(false),
                Err(Error::Unsupported(_)) => {}
                Err(error) => return Err(error),
            }
            #[cfg(not(any(feature = "cuda", feature = "hip")))]
            let _ = target;
        }
        _ => return Ok(false),
    }
    require_cpu(request, inventory)?;
    Ok(true)
}

pub(super) fn select(
    request: &Request,
    inventory: &Inventory,
    digest: &str,
    settings: &ServeDoc,
) -> Result<Option<WindowedSource>> {
    let indexed = qwen_source_inventory::for_snapshot(digest);
    if let Some(spec) = indexed
        && !indexed_cpu_selected(request, inventory, spec.target)?
    {
        return Ok(None);
    }
    if !request.graph.pipelines.is_empty()
        || !request.graph.routes.is_empty()
        || !matches!((request.graph.models.as_slice(), &request.entrypoint), ([model], Entrypoint::Model(id)) if model.id == *id)
    {
        return Err(Error::Unsupported(
            "windowed text requires one direct model without pipelines or routes".into(),
        ));
    }
    if settings.workers.unwrap_or(1) != 1
        || settings.cohort_width.is_some()
        || settings.prefix_cache == Some(true)
        || settings.prefix_retention().requires_cache()
        || settings.prefix_ssd()?.is_some()
        || settings.projection_arithmetic.unwrap_or_default() != models::ProjectionArithmetic::Auto
        || request.numerical.as_deref() == Some("native")
    {
        return Err(Error::Unsupported("windowed text requires one worker, source arithmetic, no cohort override and no prefix retention".into()));
    }
    if request.backend != Backend::Rocm && settings.device_mib.is_some() {
        return Err(Error::Unsupported(
            "CPU execution does not accept device-mib".into(),
        ));
    }
    if let Some(spec) = indexed {
        if spec.cpu_decoder == CpuDecoder::MixedTorch {
            let max =
                crate::qwen35::source::binding::OriginalWindowOperators::MAX_DYNAMIC_CPU_POSITIONS;
            if request.task.context > max {
                return Err(Error::Limit(format!(
                    "mixed Torch CPU context exceeds {max} positions"
                )));
            }
        }
        return Ok(Some(WindowedSource::Indexed(spec.cpu_decoder)));
    }
    if qwen4::for_snapshot(digest).is_none() {
        return Err(Error::Unsupported(
            "unrecognized windowed text source".into(),
        ));
    }
    match request.backend {
        Backend::Cpu | Backend::Auto => require_cpu(request, inventory)?,
        #[cfg(feature = "hip")]
        Backend::Rocm => {
            return Ok(Some(WindowedSource::Qwen4 {
                hip: Some(super::qwen_source::HipWindowAdmission::select(
                    request,
                    inventory,
                    settings.device_mib,
                )?),
            }));
        }
        _ => {
            return Err(Error::Unsupported(
                "Qwen4 requires CPU or explicit ROCm".into(),
            ));
        }
    }
    Ok(Some(WindowedSource::Qwen4 {
        #[cfg(feature = "hip")]
        hip: None,
    }))
}
