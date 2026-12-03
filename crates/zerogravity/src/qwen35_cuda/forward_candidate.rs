//! Explicit qualification-only adapter for the Qwen forward CUDA path.
//!
//! This is deliberately not the public backend selector. It exists so the
//! integrated forward path can be qualified on real source/model/root data
//! before forward capability is allowed to succeed.

use super::forward_source;
use crate::{
    Error, Result,
    accelerator::program::InvocationPhase,
    gpu::{InferenceReadback, ResidentModel, ResidentSession},
    qwen35::plan::{QwenForwardGeometry, QwenForwardPlan},
    resource_arbiter::ResourceOwner,
};
use std::{
    path::Path,
    sync::{Arc, atomic::AtomicBool},
};

#[derive(Clone, Debug)]
pub struct SourceMetadata {
    pub family: &'static str,
    pub repository: &'static str,
    pub revision: &'static str,
    pub hidden_width: usize,
}

/// Operator-selected native code for this diagnostic, never taken from the model or evidence.
#[derive(Clone, Copy)]
pub struct Fa2Prefill<'a>(&'a Path);
impl<'a> Fa2Prefill<'a> {
    /// # Safety
    /// The path and its dependencies must remain trusted through retirement. The DSO must
    /// implement the FA2 v2 ABI, including its synchronous, context-preserving probe.
    pub unsafe fn trusted(path: &'a Path) -> Self {
        Self(path)
    }
}

pub struct Model {
    plan: QwenForwardPlan,
    profile: QwenForwardGeometry,
    resident: Arc<ResidentModel>,
    metadata: SourceMetadata,
}
impl Model {
    pub async fn load(
        device: crate::gpu::Device,
        hf_directory: &Path,
        context_capacity_tokens: usize,
        host_mib: usize,
        provider_capacity_bytes: usize,
        device_capacity_bytes: u64,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Arc<Self>> {
        Self::load_with_prefill(
            device,
            hf_directory,
            context_capacity_tokens,
            host_mib,
            provider_capacity_bytes,
            device_capacity_bytes,
            None,
            cancelled,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn load_with_prefill(
        device: crate::gpu::Device,
        hf_directory: &Path,
        context_capacity_tokens: usize,
        host_mib: usize,
        provider_capacity_bytes: usize,
        device_capacity_bytes: u64,
        fa2_prefill: Option<Fa2Prefill<'_>>,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Arc<Self>> {
        let host = forward_source::host_admission_mib(
            host_mib,
            ResourceOwner::new("qwen35-cuda-forward-candidate", "forward-source")?,
        )?;
        let opened = forward_source::open(hf_directory, &host, cancelled)?;
        let seal = opened.source.bind(
            crate::task::TaskKind::Language,
            crate::numerics::NumericalContract::CudaSm86Bf16ReferenceV1,
        )?;
        let geometry = seal.model_profile();
        let profile = geometry;
        let plan = seal.build_plan(context_capacity_tokens)?;
        if plan.model_profile() != geometry
            || plan.source().source_identity() != seal.source_identity()
            || plan.context_capacity_tokens() != context_capacity_tokens
        {
            return Err(Error::State(
                "Qwen forward candidate plan/source/profile differs".into(),
            ));
        }
        let source = seal.source().clone();
        let forward = plan.plan().clone();
        let resident = if let Some(Fa2Prefill(path)) = fa2_prefill {
            // SAFETY: the qualifier obtained this path from its trusted operator.
            unsafe {
                ResidentModel::load_cuda_forward_fa2_candidate(
                    device,
                    source,
                    forward,
                    provider_capacity_bytes,
                    device_capacity_bytes,
                    path,
                    cancelled,
                )
            }
            .await?
        } else {
            ResidentModel::load_cuda_forward(
                device,
                source,
                forward,
                provider_capacity_bytes,
                device_capacity_bytes,
                cancelled,
            )
            .await?
        };
        Ok(Arc::new(Self {
            plan,
            profile,
            resident,
            metadata: SourceMetadata {
                family: opened.metadata.family,
                repository: opened.metadata.repository,
                revision: opened.metadata.revision,
                hidden_width: opened.metadata.hidden_width,
            },
        }))
    }

    pub fn model_profile(&self) -> QwenForwardGeometry {
        self.profile
    }

    pub fn context_capacity_tokens(&self) -> usize {
        self.plan.context_capacity_tokens()
    }

    pub fn source_metadata(&self) -> &SourceMetadata {
        &self.metadata
    }

    pub fn plan(&self) -> &QwenForwardPlan {
        &self.plan
    }

    pub fn resident(&self) -> &Arc<ResidentModel> {
        &self.resident
    }

    pub async fn shutdown(self: Arc<Self>) -> Result<()> {
        let model = Arc::try_unwrap(self).map_err(|_| {
            Error::State("Qwen forward candidate still has live session/model owners".into())
        })?;
        model.resident.shutdown_cuda_forward().await
    }

    pub async fn session(self: &Arc<Self>) -> Result<Session> {
        Ok(Session {
            model: self.clone(),
            resident: self.resident.session().await?,
        })
    }
}

pub struct Session {
    model: Arc<Model>,
    resident: ResidentSession,
}
impl Session {
    pub fn binding(&self) -> crate::session_root::RootBinding {
        self.resident.binding()
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    pub fn snapshot(&self) -> crate::gpu::ResidentSnapshot {
        self.resident.snapshot()
    }

    pub async fn forward(
        &mut self,
        mode: InvocationPhase,
        ids: &[u32],
        emit_logits: bool,
    ) -> Result<InferenceReadback> {
        self.forward_inner(mode, ids, emit_logits, None).await
    }

    pub async fn forward_cancellable(
        &mut self,
        mode: InvocationPhase,
        ids: &[u32],
        emit_logits: bool,
        cancelled: &AtomicBool,
    ) -> Result<InferenceReadback> {
        self.forward_inner(mode, ids, emit_logits, Some(cancelled))
            .await
    }

    async fn forward_inner(
        &mut self,
        mode: InvocationPhase,
        ids: &[u32],
        emit_logits: bool,
        cancelled: Option<&AtomicBool>,
    ) -> Result<InferenceReadback> {
        if cancelled.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire)) {
            return Err(Error::State(
                "Qwen forward candidate request cancelled".into(),
            ));
        }
        if ids.is_empty() || ids.len() > self.model.plan.max_chunk_rows() {
            return Err(Error::Malformed(
                "Qwen forward candidate request row count".into(),
            ));
        }
        let base = self.resident.binding();
        if base.source() != self.model.plan.source().source_identity() {
            return Err(Error::State(
                "Qwen forward candidate session source differs".into(),
            ));
        }
        let invocation = self.model.plan.bind_invocation(
            mode,
            usize::try_from(base.frontier())
                .map_err(|_| Error::Limit("Qwen forward candidate frontier".into()))?,
            Arc::from(ids),
            emit_logits,
        )?;
        let request = invocation.materialize_plan()?;
        match (emit_logits, cancelled) {
            (true, Some(cancelled)) => {
                self.resident
                    .forward_cuda_cancellable(request, cancelled)
                    .await
            }
            (false, Some(cancelled)) => {
                self.resident
                    .forward_cuda_state_only_cancellable(request, cancelled)
                    .await
            }
            (true, None) => self.resident.forward_cuda(request).await,
            (false, None) => self.resident.forward_cuda_state_only(request).await,
        }
    }
}
