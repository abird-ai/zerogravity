//! Original Safetensors text on one admitted CPU worker.
use super::arc_owner_bytes;
use crate::{
    cache::{CacheOptions, CacheStore, FileRole, ManifestEntry, SnapshotDescriptorLease},
    runtime::TextConfig,
    tokenize::QwenTokenizer,
    tokenize_admission::{self, Retained},
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};
use yoke::{Yoke, Yokeable};
use zerogravity_artifacts::{SourceWeights, artifact::ArtifactFormat};
use zerogravity_core::{
    Error, Result,
    identity::SourceIdentity,
    numerics::greedy_finite,
    resource_arbiter::{AllocationClass, GlobalResourceLease},
    session_root::RootBinding,
    task::TextInput,
};
use zerogravity_engine::{
    diagnostics::{ArtifactDescription, ModelDetails},
    model_instance::{PreparedModel, PromptBounds, TextTokenizer, execution::*},
    router::{
        Router, ServiceError,
        pending::{self, ServingHost},
        validate_alias, validate_config,
        waves::{Phase, ROW_SCRATCH_CREDIT},
        worker::{Active, SchedulerSnapshot},
    },
};
use zerogravity_model_qwen35::{
    reference::{
        OriginalCpuSession, PreparedCpuPair, layer::LayerMath, source::CpuSource,
        state::StateBridge,
    },
    source::{
        binding::{OriginalWindowOperators, QwenNumericalProfile, WindowCpuSession},
        safetensors::QwenTextConfig,
    },
};

type Service<T> = std::result::Result<T, ServiceError>;

/// Explicit arithmetic and source authority. Never infer a different
/// checkpoint or quantization from the files found in a cache.
#[derive(Clone, Copy)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum Source<'a> {
    /// Torch BF16 projections with the reference decoder.
    IndexedBf16(&'a str),
    /// Mixed Torch arithmetic with shared prompt projection windows.
    TorchBf16(&'a str),
    DynamicFp8(&'a str),
}
impl<'a> Source<'a> {
    fn snapshot(self) -> &'a str {
        match self {
            Self::IndexedBf16(pin) | Self::TorchBf16(pin) | Self::DynamicFp8(pin) => pin,
        }
    }
}

struct Tokens {
    native: QwenTokenizer,
    stops: [u32; 2],
    chat_allowed: bool,
    _retained: Retained,
    _charge: GlobalResourceLease,
}
impl Tokens {
    fn for_prompt(&self, chat: bool) -> Result<&QwenTokenizer> {
        if chat && !self.chat_allowed {
            return Err(Error::Unsupported("raw completion only".into()));
        }
        Ok(&self.native)
    }
}
impl TextTokenizer for Tokens {
    fn eos(&self) -> u32 {
        self.stops[0]
    }
    fn is_stop(&self, id: u32) -> bool {
        self.stops.contains(&id)
    }
    fn prompt_token_bound(&self, n: usize, chat: bool) -> usize {
        self.native.prompt_token_bound(n, chat)
    }
    fn admitted_prompt_scratch_bound(&self, n: usize, chat: bool) -> Result<u64> {
        self.for_prompt(chat)?
            .admitted_prompt_scratch_bound(n, chat)
    }
    fn prompt_tokens(&self, text: &str, chat: bool) -> Result<Vec<u32>> {
        self.for_prompt(chat)?.prompt_tokens(text, chat)
    }
    fn semantic_prompt_bound(&self, input: &TextInput) -> Result<PromptBounds> {
        let tokenizer = self.for_prompt(input.is_chat())?;
        let bytes = tokenizer.semantic_prompt_bytes(input)?;
        // The measured bytes already include the complete chat frame.
        Ok(PromptBounds {
            input_bytes: bytes,
            tokens: tokenizer.prompt_token_bound(bytes, false),
            scratch_bytes: tokenizer.admitted_prompt_scratch_bound(bytes, false)?,
        })
    }
    fn semantic_prompt_tokens(&self, input: &TextInput) -> Result<Vec<u32>> {
        self.for_prompt(input.is_chat())?
            .semantic_prompt_tokens(input)
    }
    fn decode_scratch_bound(&self, n: usize) -> usize {
        self.native.decode_scratch_bound(n)
    }
    fn decode(&self, ids: &[u32], skip: bool) -> Result<String> {
        self.native.decode(ids, skip)
    }
}

// The worker outlives setup. Keep the once-bound views and original weight
// leases together until the last model handle is gone.
#[derive(Yokeable)]
struct Bound<'a>(CpuSource<'a>);
type Direct = Yoke<Bound<'static>, Option<Box<SourceWeights>>>;
enum Binding {
    Direct(Box<Direct>),
    Torch(Arc<OriginalWindowOperators>),
}
pub(crate) struct Model {
    bound: Binding,
    tokens: Arc<Tokens>,
    snapshot: Box<str>,
    context: usize,
    prompt_window: bool,
    max_token_bytes: usize,
    _charge: GlobalResourceLease,
}
impl Model {
    fn quantum(&self) -> usize {
        match self.bound {
            Binding::Torch(_) => self.context.min(WindowCpuSession::PROMPT_ROWS),
            Binding::Direct(_) => 1,
        }
    }

    fn config(&self) -> &QwenTextConfig {
        match &self.bound {
            Binding::Direct(cpu) => cpu.get().0.binding().config(),
            Binding::Torch(ops) => ops.owner().config(),
        }
    }
    #[cfg(test)]
    pub(super) fn cpu(&self) -> &CpuSource<'_> {
        let Binding::Direct(cpu) = &self.bound else {
            panic!("expected reference CPU")
        };
        &cpu.get().0
    }
    #[cfg(all(test, feature = "diagnostic-cpu-checkpoint"))]
    pub(super) fn torch(&self) -> &Arc<OriginalWindowOperators> {
        let Binding::Torch(ops) = &self.bound else {
            panic!("expected Torch CPU")
        };
        ops
    }
}

impl PreparedModel for Model {
    fn source(&self) -> SourceIdentity {
        match &self.bound {
            Binding::Direct(cpu) => cpu.get().0.binding().source_identity(),
            Binding::Torch(ops) => ops.owner().source_identity(),
        }
    }
    fn tokenizer(&self) -> Arc<dyn TextTokenizer> {
        self.tokens.clone()
    }
    fn max_context(&self) -> usize {
        self.context
    }
    fn max_token_bytes(&self) -> usize {
        self.max_token_bytes
    }
    fn vocabulary_size(&self) -> u64 {
        self.config().geometry().vocab_size
    }
    fn describe(&self) -> Result<ModelDetails> {
        Ok(super::cpu::direct_details(
            ArtifactDescription {
                family: "qwen35".into(),
                format: ArtifactFormat::Safetensors,
                cache_snapshot: Some(self.snapshot.to_string()),
                // The manifest verifies local contents, not an upstream revision.
                revision: None,
            },
            self.config().geometry().layers.len(),
            match &self.bound {
                Binding::Direct(cpu) => cpu.get().0.binding().host_reserved_bytes()?,
                Binding::Torch(ops) => ops.host_reserved_bytes(),
            },
        ))
    }
    fn validate_chat(&self) -> Service<()> {
        if self.tokens.chat_allowed {
            Ok(())
        } else {
            Err(ServiceError::new(400, "raw_only", "raw completion only"))
        }
    }
}

// Paths are unique in a verified manifest. Other config and tokenizer
// entries (e.g. preprocessor_config.json and vocab.json) are not substitutes.
fn assets<'a>(entries: &'a [ManifestEntry], source: Source<'_>) -> Result<[&'a ManifestEntry; 3]> {
    let asset = |path: &str, role| {
        entries
            .iter()
            .find(|e| e.path() == path && e.role() == role && e.bytes() != 0)
            .ok_or_else(|| Error::Malformed(format!("missing or invalid Qwen asset: {path}")))
    };
    let weights = match source {
        Source::IndexedBf16(_) | Source::TorchBf16(_) => {
            asset("model.safetensors.index.json", FileRole::Index)?
        }
        Source::DynamicFp8(_) => {
            if entries
                .iter()
                .filter(|e| e.role() == FileRole::Weights)
                .count()
                != 1
                || entries.iter().any(|e| e.role() == FileRole::Index)
            {
                return Err(Error::Unsupported(
                    "expected one unindexed Qwen FP8 weight file".into(),
                ));
            }
            asset("model.safetensors", FileRole::Weights)?
        }
    };
    Ok([
        weights,
        asset("config.json", FileRole::Config)?,
        asset("tokenizer.json", FileRole::Tokenizer)?,
    ])
}

/// The approved manifest binds paths, roles, extents and component digests.
/// Read only from the original lease; no cache refs or paths are reopened.
pub(super) fn prepare(
    host: &ServingHost,
    alias: &str,
    lease: &SnapshotDescriptorLease,
    source: Source<'_>,
    context: usize,
    active: usize,
    cancelled: &AtomicBool,
) -> Service<Arc<Model>> {
    check_cancelled(cancelled)?;
    let approved_snapshot = source.snapshot();
    if lease.manifest_sha256() != approved_snapshot {
        return Err(Error::Malformed("Qwen snapshot identity mismatch".into()).into());
    }
    let [file, config, tokenizer] = assets(lease.manifest().entries(), source)?;
    let indexed = match source {
        Source::IndexedBf16(pin) | Source::TorchBf16(pin) => {
            let spec = crate::models::qwen_source_inventory::for_snapshot(pin)
                .ok_or_else(|| Error::Unsupported("unapproved indexed Qwen source".into()))?;
            if config.digest() != spec.config_sha || file.digest() != spec.index_sha {
                return Err(Error::Malformed("indexed Qwen source mismatch".into()).into());
            }
            Some(spec)
        }
        Source::DynamicFp8(_) => None,
    };
    const CONFIG_LIMIT: u64 = 1 << 20;
    const TOKENIZER_LIMIT: u64 = 16 << 20;
    let admission = host.transfer_admission(alias, "source")?;
    let _inputs = host.admit(
        alias,
        "inputs",
        AllocationClass::Scratch,
        pending::checked_sum(&[
            CONFIG_LIMIT,
            TOKENIZER_LIMIT,
            indexed.map_or(0, |_| file.bytes()),
        ])?,
    )?;
    let cfg = lease.read_verified(config.path(), CONFIG_LIMIT)?;
    let (retained, native) = {
        let bytes = lease.read_verified(tokenizer.path(), TOKENIZER_LIMIT)?;
        let boot =
            tokenize_admission::approve_arbiter(&admission, "bootstrap")?.for_source(&bytes)?;
        let retained = boot.retain_arbiter(&admission, "tokenizer")?;
        let _constructor = boot.constructor_of_arbiter(&admission, "constructor", &bytes)?;
        check_cancelled(cancelled)?;
        let native = QwenTokenizer::from_approved_bytes(&bytes)?;
        boot.verify(&native)?;
        (retained, native)
    };
    check_cancelled(cancelled)?;
    let max_token_bytes = native.max_token_bytes()?;
    let charge = host.admit(
        alias,
        "model",
        AllocationClass::ImmutableWeights,
        pending::checked_sum(&[
            arc_owner_bytes::<Model>()?,
            match source {
                Source::TorchBf16(_) => arc_owner_bytes::<OriginalWindowOperators>()?,
                _ => (size_of::<Direct>() + size_of::<SourceWeights>()) as u64,
            },
            approved_snapshot.len() as u64,
        ])?,
    )?;
    // The mixed Torch profile always uses windows. Only the reference
    // decoder chooses storage by immutable extent and configured capacity;
    // transient pressure must never change storage or arithmetic.
    let limit = host
        .budget_snapshot()
        .ok_or_else(|| Error::State("missing host budget".into()))?
        .limit_bytes;
    let weight_bytes = lease
        .manifest()
        .entries()
        .iter()
        .filter(|e| e.role() == FileRole::Weights)
        .try_fold(0u64, |n, e| {
            n.checked_add(e.bytes())
                .ok_or_else(|| Error::Limit("indexed weight extent".into()))
        })?;
    let bound = if let Some(spec) = indexed
        && (matches!(source, Source::TorchBf16(_)) || weight_bytes > limit)
    {
        let plan = lease.indexed_safetensors_windows(
            file.path(),
            zerogravity_artifacts::source_weights::WindowOpenLimits {
                max_source_bytes: spec.max_source,
                max_metadata_bytes: 64 << 20,
                max_shards: spec.shard_count,
                max_tensors: spec.tensor_limit,
                scan_chunk_bytes: 1 << 20,
            },
            &admission,
        )?;
        let verified = plan
            .without_window_cache()
            .open_cancellable(cancelled)
            .map_err(|e| execution_error(e, cancelled))?;
        if matches!(source, Source::TorchBf16(_)) {
            Binding::Torch(Arc::new(OriginalWindowOperators::bind(
                verified,
                &cfg,
                config.digest(),
                file.digest(),
                QwenNumericalProfile::OriginalHfTorchCpuSlowBf16Avx2,
            )?))
        } else {
            let text = zerogravity_model_qwen35::source::owned::QwenOriginalWindowText::bind(
                verified,
                &cfg,
                config.digest(),
                file.digest(),
            )?;
            let cpu = CpuSource::bind_windowed_bf16(text, cancelled)
                .map_err(|e| execution_error(e, cancelled))?;
            Binding::Direct(Box::new(Yoke::new_owned(Bound(cpu))))
        }
    } else {
        let weights = if let Some(spec) = indexed {
            lease.indexed_safetensors(
                file.path(),
                zerogravity_artifacts::source_weights::SourceOpenLimits {
                    max_owned_bytes: spec.max_source,
                    max_metadata_bytes: 64 << 20,
                    max_shards: spec.shard_count,
                    max_tensors: spec.tensor_limit,
                },
                &admission,
            )?
        } else {
            lease.single_safetensors(file.path(), 2 << 30, &admission)?
        };
        check_cancelled(cancelled)?;
        let cpu = Yoke::<Bound<'static>, _>::try_attach_to_cart(Box::new(weights), |w| {
            match source {
                Source::TorchBf16(_) => {
                    Err(Error::State("Torch CPU requires source windows".into()))
                }
                Source::IndexedBf16(_) => {
                    CpuSource::bind_indexed_bf16(w, &cfg, config.digest(), file.digest())
                }
                Source::DynamicFp8(_) => {
                    CpuSource::bind_dynamic_fp8(w, &cfg, config.digest(), file.digest())
                }
            }
            .map(Bound)
        })?
        .wrap_cart_in_option();
        Binding::Direct(Box::new(cpu))
    };
    check_cancelled(cancelled)?;
    let mut prompt_window = active == 1;
    let stops = match &bound {
        Binding::Torch(ops) => {
            ops.validate_dynamic_cpu_session(context)?;
            native.indexed_completion_stops(ops.owner().config())?
        }
        Binding::Direct(cpu) => {
            let cpu = &cpu.get().0;
            let config = cpu.binding().config();
            let (math, stops) = if matches!(source, Source::DynamicFp8(_)) {
                (
                    LayerMath::dynamic_fp8_diagnostic(cpu)?,
                    [native.base_completion_eos(config)?; 2],
                )
            } else {
                (
                    LayerMath::bf16_cpu_avx2_diagnostic(cpu),
                    native.indexed_completion_stops(config)?,
                )
            };
            let bridge = StateBridge::new(&math);
            bridge.diagnostic_state_bytes(context as u64)?;
            // Keep one publication per turn. Only resident peers can stage
            // ahead without also competing for unplanned weight transfers.
            if active > 1 && cpu.supports_decode_pair() {
                let slot = bridge.prompt_slot_bytes(context as u64)?;
                prompt_window = host
                    .budget_snapshot()
                    .is_some_and(|budget| slot <= budget.remaining_bytes / active as u64);
            }
            stops
        }
    };
    let token_charge = host.admit(
        alias,
        "tokens",
        AllocationClass::ImmutableWeights,
        arc_owner_bytes::<Tokens>()?,
    )?;
    let tokens = Arc::new(Tokens {
        native,
        stops,
        chat_allowed: indexed.is_some(),
        _retained: retained,
        _charge: token_charge,
    });
    Ok(Arc::new(Model {
        bound,
        tokens,
        snapshot: approved_snapshot.into(),
        context,
        prompt_window,
        max_token_bytes,
        _charge: charge,
    }))
}

fn check_cancelled(cancelled: &AtomicBool) -> Service<()> {
    if cancelled.load(Ordering::Acquire) {
        return Err(ServiceError::new(
            499,
            "cancelled",
            "CPU preparation cancelled",
        ));
    }
    Ok(())
}

fn execution_error(error: Error, cancelled: &AtomicBool) -> ServiceError {
    if cancelled.load(Ordering::Acquire) {
        ServiceError::from_core(499, "cancelled", error)
    } else {
        ServiceError::inference(error)
    }
}

enum Session {
    Direct(OriginalCpuSession),
    Torch {
        session: WindowCpuSession,
        selected: Option<u32>,
    },
}
impl Session {
    fn binding(&self) -> RootBinding {
        match self {
            Self::Direct(session) => session.binding(),
            Self::Torch { session, .. } => session.binding(),
        }
    }
    fn selected(&self) -> Option<u32> {
        match self {
            Self::Direct(session) => session.selected(),
            Self::Torch { selected, .. } => *selected,
        }
    }
    fn advance(
        &mut self,
        model: &Model,
        prompt: &[u32],
        count: usize,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        match (self, &model.bound) {
            (Self::Direct(session), Binding::Direct(cpu)) => {
                session.advance(&cpu.get().0, prompt, cancelled)
            }
            (Self::Torch { session, selected }, Binding::Torch(_)) => {
                let (tokens, readout) = match selected.as_ref() {
                    Some(&id) if model.tokens.is_stop(id) => {
                        return Err(Error::State("Qwen session already stopped".into()));
                    }
                    Some(id) => (std::slice::from_ref(id), true),
                    None => {
                        let pos = session.binding().frontier() as usize;
                        let ids = prompt
                            .get(pos..pos + count)
                            .ok_or_else(|| Error::State("missing Qwen prompt rows".into()))?;
                        (ids, pos + count == prompt.len())
                    }
                };
                *selected = session.prompt(tokens, readout, cancelled, |logits| {
                    logits.map(|xs| greedy_finite(xs).map(|p| p.0)).transpose()
                })?;
                Ok(())
            }
            _ => Err(Error::State("Qwen CPU session profile mismatch".into())),
        }
    }
}

struct OriginalCpu;

// A pending pair owns both source-bound drafts. Retain the exact model
// until publication or discard, including when the worker loses a peer.
struct DecodePair {
    prepared: PreparedCpuPair,
    model: Arc<Model>,
}

fn incompatible_pair() -> ServiceError {
    ServiceError::new(500, "cpu_cohort", "incompatible CPU decode pair")
}

impl Executor for OriginalCpu {
    type Model = Arc<Model>;
    type State = Session;
    type Lease = ();
    type Ready = DecodePair;
    fn open(
        model: &Self::Model,
        _: &str,
        cancelled: &Arc<AtomicBool>,
        _: &ServingHost,
    ) -> Service<(Self::State, ())> {
        let session = match &model.bound {
            Binding::Direct(cpu) => {
                let session =
                    OriginalCpuSession::for_completion(&cpu.get().0, 1, model.tokens.stops)?;
                Session::Direct(if model.prompt_window {
                    session.with_prompt_window()
                } else {
                    session
                })
            }
            Binding::Torch(ops) => Session::Torch {
                session: ops
                    .dynamic_cpu_session(model.context, cancelled)
                    .map_err(|e| execution_error(e, cancelled))?,
                selected: None,
            },
        };
        Ok((session, ()))
    }
    fn prefill(model: &Self::Model) -> Prefill {
        Prefill::Chunks(model.quantum())
    }
    fn group(_: &Self::Model) -> usize {
        0
    }
    fn frontier(s: &Self::State) -> usize {
        s.binding().frontier() as usize
    }
    fn selected(s: &mut Self::State) -> Service<u32> {
        s.selected()
            .ok_or_else(|| ServiceError::new(500, "missing_feedback", "no committed readout"))
    }
    fn has_feedback(s: &Self::State) -> bool {
        s.selected().is_some()
    }
    fn single(row: &mut Active<Self>) -> Service<SingleCompleted> {
        let count = row.prefill_count().max(1);
        crate::cpu::runtime::in_worker(|| {
            row.state
                .advance(&row.model, &row.prompt, count, &row.cancelled)
        })
        .map_err(|e| execution_error(e, &row.cancelled))?;
        let readout = Self::has_feedback(&row.state);
        Ok(SingleCompleted {
            completion: Completion {
                model_tokens: count as u64,
                committed_roots: 1,
                state_only: !readout,
                ..Default::default()
            },
            published: Ok(Published {
                consumed: count,
                readout,
                observed_at: Instant::now(),
                observation: None,
            }),
        })
    }
    fn cohort_eligible(row: &Active<Self>) -> bool {
        matches!(row.state, Session::Direct(_))
            && row.cursor == row.prompt.len()
            && row.packet_presented
            && !row.is_parked()
            && Self::has_feedback(&row.state)
    }
    fn compatible(first: &Active<Self>, row: &Active<Self>) -> bool {
        Arc::ptr_eq(&first.model, &row.model)
    }
    fn validate_cohort(rows: &[Active<Self>], work: CohortWork) -> Service<()> {
        if !matches!(work.phase, Phase::Decode)
            || work.state_only
            || work.cohort_width != 2
            || rows.len() != 2
            || !rows.iter().all(Self::cohort_eligible)
            || !Self::compatible(&rows[0], &rows[1])
        {
            return Err(incompatible_pair());
        }
        Ok(())
    }
    fn prepare(rows: &mut [Active<Self>], _: CohortWork) -> Service<Preparation<Self::Ready>> {
        let [a, b] = rows else {
            return Err(incompatible_pair());
        };
        let (Binding::Direct(cpu), Session::Direct(left), Session::Direct(right)) =
            (&a.model.bound, &a.state, &b.state)
        else {
            return Err(incompatible_pair());
        };
        let flags = [a.cancelled.as_ref(), b.cancelled.as_ref()];
        let result = crate::cpu::runtime::in_worker(|| {
            OriginalCpuSession::prepare_decode_pair(&cpu.get().0, [left, right], flags)
        });
        let prepared = match result {
            Ok(Some(prepared)) => prepared,
            Ok(None) if flags.iter().any(|flag| flag.load(Ordering::Acquire)) => {
                return Ok(Preparation::CancelledBeforeLaunch);
            }
            Ok(None) => return Ok(Preparation::Capacity),
            Err(error) => return Err(ServiceError::inference(error)),
        };
        let shared = prepared.shared_projections();
        Ok(Preparation::Ready(Completed {
            completion: Completion {
                quanta: 2,
                model_tokens: 2,
                fused_projections: shared,
                cohort_width: 2,
                ..Default::default()
            },
            fused: shared != 0,
            ready: DecodePair {
                prepared,
                model: a.model.clone(),
            },
        }))
    }
    fn commit(
        ready: Self::Ready,
        rows: &mut [Active<Self>],
        _: CohortWork,
    ) -> Service<Publication> {
        let [a, b] = rows else {
            return Err(incompatible_pair());
        };
        if !Arc::ptr_eq(&ready.model, &a.model) || !Self::compatible(a, b) {
            return Err(incompatible_pair());
        }
        let (Session::Direct(left), Session::Direct(right)) = (&mut a.state, &mut b.state) else {
            return Err(incompatible_pair());
        };
        if !ready
            .prepared
            .commit([left, right], [&a.cancelled, &b.cancelled])
            .map_err(ServiceError::inference)?
        {
            return Ok(Publication::Discarded);
        }
        let observed_at = Instant::now();
        Ok(Publication::Committed(
            (0..2)
                .map(|_| {
                    Ok(Published {
                        consumed: 1,
                        readout: true,
                        observed_at,
                        observation: None,
                    })
                })
                .collect(),
        ))
    }
    fn diagnostics(
        _: &BTreeMap<String, Self::Model>,
        snapshot: &SchedulerSnapshot,
    ) -> Service<serde_json::Value> {
        Ok(serde_json::json!({"host":snapshot.host}))
    }
}

/// Build the unpublished router inside the caller's validated runtime load slot.
pub(crate) fn load_router(
    alias: &str,
    cache: CacheOptions,
    source: Source<'_>,
    config: TextConfig,
    cancelled: &AtomicBool,
) -> Service<Router> {
    validate_alias(alias)?;
    validate_config(
        1,
        config.workers,
        config.active_per_worker,
        config.max_context,
        config.max_output,
        config.max_pending,
    )?;
    if config.workers != 1 {
        return Err(ServiceError::new(
            400,
            "invalid_config",
            "original CPU requires one sequential worker",
        ));
    }
    if matches!(source, Source::TorchBf16(_))
        && config.max_context > OriginalWindowOperators::MAX_DYNAMIC_CPU_POSITIONS
    {
        return Err(ServiceError::new(
            400,
            "invalid_config",
            "context exceeds Torch CPU step capacity",
        ));
    }
    let host = ServingHost::new(config.host_mib)?;
    let model = {
        let store = CacheStore::open_existing(cache)?;
        let lease = store
            .open_snapshot_descriptors_cancellable(source.snapshot(), cancelled)
            .map_err(|e| execution_error(e, cancelled))?;
        crate::cpu::runtime::admit_global_rayon(&host.transfer_admission(alias, "global-rayon")?)?;
        prepare(
            &host,
            alias,
            &lease,
            source,
            config.max_context,
            config.active_per_worker,
            cancelled,
        )?
    };
    check_cancelled(cancelled)?;
    let quantum = model.quantum();
    let paired = config.active_per_worker >= 2
        && matches!(&model.bound, Binding::Direct(cpu) if cpu.get().0.supports_decode_pair());
    Router::with_executor::<OriginalCpu>(
        BTreeMap::from([(alias.to_owned(), model)]),
        host,
        WorkerConfig {
            workers: config.workers,
            active: config.active_per_worker,
            context: config.max_context,
            output: config.max_output,
            max_pending: config.max_pending,
            policy: match source {
                Source::IndexedBf16(_) if paired => WorkPolicy::Waves(WavePolicy {
                    initial_fill: None,
                    max_members: 2,
                    max_tokens: 2,
                    max_scratch: 2 * ROW_SCRATCH_CREDIT,
                    fairness: Fairness {
                        round_tokens: config.active_per_worker + 2,
                        prefill_age_rounds: 2,
                    },
                    prefill_quantum: 1,
                    unequal_prefill: false,
                    unequal_decode: true,
                    cohorts: Cohorts::Fused {
                        widths: &[2, 1],
                        split_prefix: false,
                        retry: RetryOrder::NextRound,
                    },
                    cohort_width: 2,
                }),
                Source::IndexedBf16(_) | Source::TorchBf16(_) => {
                    WorkPolicy::interleaved(config.active_per_worker, quantum)
                }
                Source::DynamicFp8(_) => WorkPolicy::Sequential,
            },
        },
    )
}

#[cfg(test)]
pub(super) fn load(
    runtime: &crate::Runtime,
    alias: &str,
    cache: CacheOptions,
    source: Source<'_>,
    config: TextConfig,
    cancelled: &AtomicBool,
) -> Service<()> {
    runtime.engine.configure_text_cancellable(cancelled, || {
        config.validate_limits(runtime.engine.limits())?;
        load_router(alias, cache, source, config, cancelled)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_roles_and_single_weight_are_required() {
        use FileRole::*;
        let entry = |path, role| ManifestEntry::new(path, "a".repeat(64), 1, role).unwrap();
        let mut files = vec![
            entry("preprocessor_config.json", Config),
            entry("vocab.json", Tokenizer),
            entry("model.safetensors", Weights),
            entry("config.json", Config),
            entry("tokenizer.json", Tokenizer),
        ];
        assert!(assets(&files, Source::DynamicFp8("")).is_ok());
        assert!(assets(&files, Source::IndexedBf16("")).is_err());
        files.push(entry("model.safetensors.index.json", Index));
        assert!(assets(&files, Source::DynamicFp8("")).is_err());
        assert!(assets(&files, Source::IndexedBf16("")).is_ok());
        assert!(assets(&files, Source::TorchBf16("")).is_ok());
        files.pop();
        files.push(entry("shard.safetensors", Weights));
        assert!(assets(&files, Source::DynamicFp8("")).is_err());
        files.pop();
        files[4] = entry("tokenizer.json", Auxiliary);
        assert!(assets(&files, Source::DynamicFp8("")).is_err());
        files[4] = entry("tokenizer.json", Tokenizer);
        files.remove(3);
        assert!(assets(&files, Source::DynamicFp8("")).is_err());
    }
}
