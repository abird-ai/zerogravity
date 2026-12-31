use super::{
    TextTokenizer,
    local::{AdmittedGguf, SourceDeclarations},
};
use crate::qwen35::{CpuAppendSession, LoadedQwenModel, StateSpec};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use zerogravity_engine::diagnostics::{
    ArtifactDescription, LayerDevice, LayerPlacement, ModelDetails,
};
use zerogravity_engine::model_instance::{
    LogitModel, PreparedModel, TextSession, execution::Prefill,
};
use zerogravity_engine::router::{Router, ServiceError, pending::ServingHost, validate_config};

#[path = "budget.rs"]
mod budget;
#[path = "load.rs"]
mod load;
#[path = "planned.rs"]
mod planned;
use budget::session_budget;
pub(crate) use planned::load_planned_router;

struct Model {
    weights: Arc<AdmittedGguf>,
    zero_root: Option<super::GlobalResourceLease>,
    retained_projections: u64,
    tokenizer: Arc<dyn TextTokenizer>,
    max_context: usize,
    max_session_bytes: u64,
    prefill_rows: usize,
    max_token_bytes: usize,
    raw_only: bool,
}
struct Session<Owner> {
    session: CpuAppendSession,
    // Retire actual session readers before the original immutable-source lease.
    _source: Owner,
}
impl<Owner: Send> TextSession for Session<Owner> {
    fn prefill_chunk_without_logits(&mut self, tokens: &[u32]) -> crate::Result<()> {
        self.session.prefill_chunk_without_logits(tokens)
    }
    fn prefill_transaction(&mut self, tokens: &[u32]) -> crate::Result<Vec<f32>> {
        self.session
            .prefill_prompt_chunk(tokens, 0, tokens.len(), None)
    }
    fn prefill_prompt_chunk(
        &mut self,
        tokens: &[u32],
        offset: usize,
        total: usize,
    ) -> crate::Result<Vec<f32>> {
        self.session
            .prefill_prompt_chunk(tokens, offset, total, None)
    }
    fn prefill_prompt_chunk_cancellable(
        &mut self,
        tokens: &[u32],
        offset: usize,
        total: usize,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> crate::Result<Vec<f32>> {
        self.session
            .prefill_prompt_chunk(tokens, offset, total, Some(cancelled))
    }
    fn forward_cancellable(
        &mut self,
        token: u32,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> crate::Result<Vec<f32>> {
        self.session.forward(token, Some(cancelled))
    }
    fn forward(&mut self, token: u32) -> crate::Result<Vec<f32>> {
        self.session.forward(token, None)
    }
}
impl PreparedModel for Model {
    fn source(&self) -> crate::identity::SourceIdentity {
        self.weights.model().source_identity()
    }
    fn tokenizer(&self) -> Arc<dyn TextTokenizer> {
        self.tokenizer.clone()
    }
    fn max_context(&self) -> usize {
        self.max_context
    }

    fn max_token_bytes(&self) -> usize {
        self.max_token_bytes
    }
    fn vocabulary_size(&self) -> u64 {
        self.weights.model().geometry().vocab_size
    }
    fn validate_chat(&self) -> Result<(), ServiceError> {
        if self.raw_only {
            return Err(ServiceError::new(
                400,
                "raw_only",
                "raw GGUF completion only",
            ));
        }
        Ok(())
    }
    fn public_realtime_text(&self) -> bool {
        !self.raw_only
    }
    fn describe(&self) -> crate::Result<ModelDetails> {
        Ok(direct_details(
            super::local::artifact_description(self.weights.cache_snapshot().map(str::to_owned)),
            self.weights.model().geometry().layers.len(),
            self.weights
                .host_reserved_bytes()?
                .checked_add(
                    self.zero_root
                        .as_ref()
                        .map(super::GlobalResourceLease::reserved_bytes)
                        .transpose()?
                        .unwrap_or(0),
                )
                .and_then(|bytes| bytes.checked_add(self.retained_projections))
                .ok_or_else(|| crate::Error::Limit("CPU source reservation overflow".into()))?,
        ))
    }
}

pub(super) fn direct_details(
    artifact: ArtifactDescription,
    layers: usize,
    source_host_reserved_bytes: u64,
) -> ModelDetails {
    use zerogravity_core::provider::{
        ExecutionDescription, ExecutionMode, ProviderKind, SelectedMode,
    };
    ModelDetails {
        artifact: Some(artifact),
        execution: Some(ExecutionDescription {
            selected: SelectedMode {
                provider: ProviderKind::Cpu,
                mode: ExecutionMode::Native,
            },
            // Direct CPU execution has no prepared ForwardPlan.
            numerical_profile: None,
            text_calls: None,
            program: None,
            region: None,
        }),
        layer_placement: LayerPlacement::single(layers, LayerDevice::HostCpu),
        prefix_sharing: Some(false),
        source_host_reserved_bytes: Some(source_host_reserved_bytes),
        ..Default::default()
    }
}

impl LogitModel for Model {
    fn prefill(&self) -> Prefill {
        Prefill::Chunks(self.prefill_rows)
    }
    fn max_session_bytes(&self) -> u64 {
        self.max_session_bytes
    }
    fn session_scratch_bytes(&self) -> u64 {
        // Original projection credit plus the now-boxed session's allocation.
        crate::cpu::runtime::RAYON_PROJECTION_INJECTOR_BYTES
            + std::mem::size_of::<Session<Arc<Model>>>() as u64
            + 64
    }
    fn new_session(self: Arc<Self>) -> crate::Result<Box<dyn TextSession>> {
        Ok(Box::new(Session {
            session: self.weights.model().new_session()?.into(),
            _source: self,
        }))
    }
    fn new_charged_session(
        self: Arc<Self>,
        admission: &crate::resource_arbiter::TransferAdmission,
        charge: &super::GlobalResourceLease,
    ) -> crate::Result<Box<dyn TextSession>> {
        let session =
            self.weights
                .model()
                .new_admitted_append(self.max_context, admission, charge)?;
        Ok(Box::new(Session {
            session,
            _source: self,
        }))
    }
}

/// Load exact local Qwen sources, sharing canonical paths across aliases, then
/// transfer their admitted owners to the model-neutral scheduler.
pub fn load_router(
    declared: Vec<(String, PathBuf)>,
    workers: usize,
    active_per_worker: usize,
    max_context: usize,
    max_output: usize,
    host_mib: usize,
    max_pending: Option<usize>,
) -> Result<Router, ServiceError> {
    load_router_declared(
        SourceDeclarations::Paths(declared),
        crate::runtime::TextConfig {
            workers,
            active_per_worker,
            max_context,
            max_output,
            host_mib,
            max_pending,
        },
    )
}
pub(crate) fn prepare_addition(
    declared: SourceDeclarations<'_>,
    config: crate::runtime::TextConfig,
    host: &ServingHost,
    worker: zerogravity_engine::model_instance::execution::WorkerConfig,
) -> Result<BTreeMap<String, Arc<dyn LogitModel>>, ServiceError> {
    validate_config(
        declared.len(),
        config.workers,
        config.active_per_worker,
        config.max_context,
        config.max_output,
        config.max_pending,
    )?;
    let limit = host
        .snapshot()
        .ok_or_else(|| ServiceError::new(500, "host_state", "host budget unavailable"))?
        .0;
    if config.workers != worker.workers
        || config.active_per_worker != worker.active
        || config.max_context != worker.context
        || config.max_output != worker.output
        || config.max_pending != worker.max_pending
        || (config.host_mib as u64).checked_mul(1024 * 1024) != Some(limit)
    {
        return Err(ServiceError::new(
            409,
            "live_config_conflict",
            "live addition must preserve the current scheduler and host budget; drain and reprepare to change them",
        ));
    }
    let models = load::load_models(declared.resolve()?, host, config, load::Mode::Shared)?;
    let alias = models
        .keys()
        .next()
        .ok_or_else(|| ServiceError::new(400, "invalid_model", "no model routes"))?;
    crate::cpu::runtime::admit_global_rayon(&host.transfer_admission(alias, "global-rayon")?)?;
    Ok(models)
}

pub(crate) fn load_router_declared(
    declared: SourceDeclarations<'_>,
    config: crate::runtime::TextConfig,
) -> Result<Router, ServiceError> {
    let crate::runtime::TextConfig {
        workers,
        active_per_worker,
        max_context,
        max_output,
        host_mib,
        max_pending,
    } = config;
    validate_config(
        declared.len(),
        workers,
        active_per_worker,
        max_context,
        max_output,
        max_pending,
    )?;
    let mode = if declared.len() == 1 && workers == 1 && active_per_worker == 1 {
        load::Mode::Exclusive
    } else {
        load::Mode::Shared
    };
    let declared = declared.resolve()?;
    let host = ServingHost::new(host_mib)?;
    let models = load::load_models(declared, &host, config, mode)?;
    start(models, host, config)
}

/// Private direct GGML completion, including paired output scales. No catalog,
/// route inference, provider substitution or implicit prompt rendering.
#[cfg(target_os = "linux")]
#[cfg_attr(not(test), expect(dead_code, reason = "no public scaled GGUF route"))]
pub(super) fn load_private_gguf(
    runtime: &crate::Runtime,
    alias: &str,
    root: &std::path::Path,
    approved_snapshot: &str,
    config: crate::runtime::TextConfig,
    cancelled: &std::sync::atomic::AtomicBool,
) -> Result<(), ServiceError> {
    runtime.engine.configure_text_cancellable(cancelled, || {
        config.validate_limits(runtime.engine.limits())?;
        zerogravity_engine::router::validate_alias(alias)?;
        validate_config(
            1,
            config.workers,
            config.active_per_worker,
            config.max_context,
            config.max_output,
            config.max_pending,
        )?;
        let host = ServingHost::new(config.host_mib)?;
        let loaded = super::local::pinned_cpu(
            alias,
            root,
            approved_snapshot,
            &host,
            config.max_context,
            cancelled,
        );
        // Cache cancellation is a state error below the serving boundary.
        if cancelled.load(std::sync::atomic::Ordering::Acquire) {
            return Err(ServiceError::new(499, "cancelled", "GGUF load cancelled"));
        }
        let model = load::prepare(loaded?, &host, alias, config, load::Mode::Raw)?;
        start(BTreeMap::from([(alias.to_owned(), model)]), host, config)
    })
}

fn start(
    models: BTreeMap<String, Arc<dyn LogitModel>>,
    host: ServingHost,
    config: crate::runtime::TextConfig,
) -> Result<Router, ServiceError> {
    // The same process-lifetime Rayon owner is admitted before any worker.
    let alias = models
        .keys()
        .next()
        .ok_or_else(|| ServiceError::new(400, "invalid_model", "no model routes"))?;
    let admission = host.transfer_admission(alias, "global-rayon")?;
    crate::cpu::runtime::admit_global_rayon(&admission)?;
    Router::new(
        models,
        config.workers,
        config.active_per_worker,
        config.max_context,
        config.max_output,
        host,
        config.max_pending,
    )
}
