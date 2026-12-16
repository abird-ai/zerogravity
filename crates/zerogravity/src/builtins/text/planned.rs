//! Adopt direct CPU preparation without replacing its source or session credit.
use super::{QwenDenseCpu, session_budget};
use crate::prepare::selection::PreparedCpu;
use crate::resource_arbiter::{AllocationClass, GlobalResourceLease, TransferAdmission};
use std::collections::BTreeMap;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use zerogravity_engine::model_instance::{
    LogitModel, PreparedModel, PromptBounds, TextSession, TextTokenizer, execution::Prefill,
};
use zerogravity_engine::router::{
    Router, ServiceError, pending::ServingHost, validate_aliases, validate_config,
};

struct Model {
    source: Arc<PreparedCpu>,
    tokenizer: Arc<dyn TextTokenizer>,
    max_session_bytes: u64,
    max_token_bytes: usize,
    prefill_chunk: usize,
    busy: AtomicBool,
    // Includes the single boxed session and this model's Arc allocation.
    _adapter_charge: GlobalResourceLease,
}
struct Tokenizer {
    source: Arc<PreparedCpu>,
    _charge: GlobalResourceLease,
}
impl TextTokenizer for Tokenizer {
    fn eos(&self) -> u32 {
        self.source.prepared.tokenizer().eos()
    }
    fn decode(&self, tokens: &[u32], skip_special: bool) -> crate::Result<String> {
        self.source
            .prepared
            .tokenizer()
            .decode(tokens, skip_special)
    }
    fn prompt_tokens(&self, input: &str, chat: bool) -> crate::Result<Vec<u32>> {
        self.source.prepared.tokenizer().prompt_tokens(input, chat)
    }
    fn prompt_token_bound(&self, input_bytes: usize, chat: bool) -> usize {
        self.source
            .prepared
            .tokenizer()
            .prompt_token_bound(input_bytes, chat)
    }
    fn admitted_prompt_scratch_bound(&self, input_bytes: usize, chat: bool) -> crate::Result<u64> {
        // The direct source accepts bounded exploratory sidecars too. Price
        // their full original scratch, including the serialized regex VM.
        Ok(self
            .source
            .prepared
            .tokenizer()
            .prompt_scratch_bound(input_bytes, chat) as u64)
    }
    fn decode_scratch_bound(&self, tokens: usize) -> usize {
        self.source
            .prepared
            .tokenizer()
            .decode_scratch_bound(tokens)
    }
    fn semantic_prompt_bound(
        &self,
        input: &zerogravity_core::task::TextInput,
    ) -> crate::Result<PromptBounds> {
        let tokenizer = self.source.prepared.tokenizer();
        let bytes = tokenizer.semantic_prompt_bytes(input)?;
        Ok(PromptBounds {
            input_bytes: bytes,
            tokens: tokenizer.prompt_token_bound(bytes, false),
            scratch_bytes: tokenizer.prompt_scratch_bound(bytes, false) as u64,
        })
    }
    fn semantic_prompt_tokens(
        &self,
        input: &zerogravity_core::task::TextInput,
    ) -> crate::Result<Vec<u32>> {
        self.source
            .prepared
            .tokenizer()
            .semantic_prompt_tokens(input)
    }
}
struct Claim(Arc<Model>);
impl Drop for Claim {
    fn drop(&mut self) {
        self.0.busy.store(false, Ordering::Release);
    }
}
struct Session {
    session: QwenDenseCpu,
    // Actual state/readers retire before exclusive credit becomes reusable.
    _claim: Claim,
}
impl TextSession for Session {
    fn prefill_chunk_without_logits(&mut self, tokens: &[u32]) -> crate::Result<()> {
        self.session.prefill_chunk_without_logits(tokens)
    }
    fn prefill_transaction(&mut self, tokens: &[u32]) -> crate::Result<Vec<f32>> {
        self.session.prefill_transaction(tokens)
    }
    fn prefill_prompt_chunk(
        &mut self,
        tokens: &[u32],
        offset: usize,
        total: usize,
    ) -> crate::Result<Vec<f32>> {
        self.session.prefill_prompt_chunk(tokens, offset, total)
    }
    fn prefill_prompt_chunk_cancellable(
        &mut self,
        tokens: &[u32],
        offset: usize,
        total: usize,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> crate::Result<Vec<f32>> {
        self.session
            .prefill_prompt_chunk_cancellable(tokens, offset, total, Some(cancelled))
    }
    fn forward(&mut self, token: u32) -> crate::Result<Vec<f32>> {
        self.session.forward(token)
    }
}
impl PreparedModel for Model {
    fn source(&self) -> crate::identity::SourceIdentity {
        self.source.prepared.model().source_identity()
    }
    fn tokenizer(&self) -> Arc<dyn TextTokenizer> {
        self.tokenizer.clone()
    }
    fn max_context(&self) -> usize {
        self.source.context
    }
    fn max_token_bytes(&self) -> usize {
        self.max_token_bytes
    }
    fn vocabulary_size(&self) -> u64 {
        self.source.prepared.model().geometry().vocab_size
    }
    fn public_realtime_text(&self) -> bool {
        true
    }
    fn validate_request(
        &self,
        request: &zerogravity_engine::router::SemanticRequest,
    ) -> Result<(), ServiceError> {
        if request.max_tokens > self.source.context {
            return Err(ServiceError::new(
                400,
                "context_limit",
                "requested output exceeds prepared CPU context",
            ));
        }
        Ok(())
    }
    fn describe(&self) -> crate::Result<zerogravity_engine::diagnostics::ModelDetails> {
        use zerogravity_core::provider::{
            ExecutionDescription, ExecutionMode, ProviderKind, SelectedMode,
        };
        use zerogravity_engine::diagnostics::{LayerDevice, LayerPlacement, ModelDetails};
        Ok(ModelDetails {
            artifact: Some(super::super::local::artifact_description(
                self.source.cache_snapshot.clone(),
            )),
            execution: Some(ExecutionDescription {
                selected: SelectedMode {
                    provider: ProviderKind::Cpu,
                    mode: ExecutionMode::Native,
                },
                numerical_profile: None,
                text_calls: None,
                program: None,
                region: None,
            }),
            layer_placement: LayerPlacement::single(
                self.source.prepared.model().geometry().layers.len(),
                LayerDevice::HostCpu,
            ),
            prefix_sharing: Some(false),
            // Source and state share the original whole-process envelope; raw
            // cached tickets remain separate. The host ledger reports totals.
            ..Default::default()
        })
    }
}
impl LogitModel for Model {
    fn max_session_bytes(&self) -> u64 {
        self.max_session_bytes
    }
    fn session_scratch_bytes(&self) -> u64 {
        crate::cpu::runtime::RAYON_PROJECTION_INJECTOR_BYTES
            + std::mem::size_of::<Session>() as u64
            + 64
    }
    fn prefill(&self) -> Prefill {
        Prefill::Chunks(self.prefill_chunk)
    }
    fn new_session(self: Arc<Self>) -> crate::Result<Box<dyn TextSession>> {
        Err(crate::Error::State(
            "planned CPU sessions require the original preadmitted envelope".into(),
        ))
    }
    fn new_preadmitted_session(
        self: Arc<Self>,
        admission: &TransferAdmission,
    ) -> crate::Result<Option<Box<dyn TextSession>>> {
        self.source
            .envelope
            .bytes_in_domain(&admission.arbiter, &admission.resource)?;
        self._adapter_charge
            .bytes_in_domain(&admission.arbiter, &admission.resource)?;
        self.busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .map_err(|_| {
                crate::Error::State("planned CPU session envelope is already in use".into())
            })?;
        let claim = Claim(self);
        let session = claim.0.source.prepared.model().new_session()?;
        Ok(Some(Box::new(Session {
            session,
            _claim: claim,
        })))
    }
}

pub(crate) fn load_planned_router(plan: crate::run::cpu::Plan) -> Result<Router, ServiceError> {
    if plan.task().teacher_ids.is_some()
        || plan.diagnostics().audit_logits_jsonl.is_some()
        || plan.diagnostics().audit_layers_jsonl.is_some()
    {
        return Err(ServiceError::new(
            400,
            "unsupported",
            "teacher/audit CPU requests require the explicit diagnostic driver",
        ));
    }
    let task = plan.task();
    if !(1..=128).contains(&task.max_tokens) {
        return Err(ServiceError::new(
            400,
            "invalid_config",
            "direct CPU output must be 1..128 tokens",
        ));
    }
    validate_aliases([plan.model_alias()])?;
    validate_config(1, 1, 1, task.context, task.max_tokens, Some(1))?;
    let alias = plan.model_alias().to_owned();
    let context = task.context;
    let output = task.max_tokens;
    let prefill_chunk = task.prefill_chunk;
    let prepared = plan.prepare().map_err(ServiceError::inference)?;
    let mut source = prepared.source;
    let admission = source
        .process_admission()
        .map_err(ServiceError::inference)?;
    let host = ServingHost::from_process_admission(&admission)?;
    let max_session_bytes = session_budget(source.prepared.model(), context)?;
    let max_token_bytes = source
        .prepared
        .tokenizer()
        .max_token_bytes()
        .map_err(ServiceError::inference)?;
    let source_bytes = zerogravity_engine::router::pending::checked_sum(&[
        super::super::arc_owner_bytes::<PreparedCpu>()?,
        source
            .cache_snapshot
            .as_ref()
            .map_or(0, |snapshot| snapshot.capacity() as u64),
    ])?;
    source.service_charge = Some(host.admit(
        &alias,
        "planned-cpu-source-adapter",
        AllocationClass::ImmutableWeights,
        source_bytes,
    )?);
    let adapter_bytes = zerogravity_engine::router::pending::checked_sum(&[
        super::super::arc_owner_bytes::<Model>()?,
        std::mem::size_of::<Session>() as u64 + 64,
    ])?;
    let adapter_charge = host.admit(
        &alias,
        "planned-cpu-adapter",
        AllocationClass::Scratch,
        adapter_bytes,
    )?;
    let source = Arc::new(source);
    let tokenizer_charge = host.admit(
        &alias,
        "planned-cpu-tokenizer-adapter",
        AllocationClass::ImmutableWeights,
        super::super::arc_owner_bytes::<Tokenizer>()?,
    )?;
    let tokenizer: Arc<dyn TextTokenizer> = Arc::new(Tokenizer {
        source: source.clone(),
        _charge: tokenizer_charge,
    });
    crate::cpu::runtime::admit_global_rayon(&admission).map_err(ServiceError::inference)?;
    let model = Arc::new(Model {
        source: source.clone(),
        tokenizer,
        max_session_bytes,
        max_token_bytes,
        prefill_chunk,
        busy: AtomicBool::new(false),
        _adapter_charge: adapter_charge,
    });
    let mut models = BTreeMap::new();
    models.insert(alias, model as Arc<dyn LogitModel>);
    let router = Router::new(models, 1, 1, context, output, host, Some(1))?;
    source.require_cold_fit().map_err(ServiceError::inference)?;
    Ok(router)
}
