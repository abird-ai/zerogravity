//! Native Qwen4 text composition. Only the model publishes state and selects feedback.
#[cfg(all(feature = "hip", target_os = "linux"))]
mod hip;
#[cfg(all(feature = "hip", target_os = "linux"))]
pub(crate) use hip::HipPlacement;
#[cfg(test)]
mod tests;

use super::arc_owner_bytes;
#[cfg(test)]
use crate::Runtime;
use crate::{
    cache::{CacheOptions, CacheStore},
    runtime::TextConfig,
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};
use zerogravity_artifacts::artifact::ArtifactFormat;
use zerogravity_core::{
    Error, Result,
    identity::SourceIdentity,
    provider::{ExecutionDescription, ExecutionMode, ProviderKind, SelectedMode},
    resource_arbiter::{AllocationClass, GlobalResourceLease},
    task::{TextInput, Utf8Carry},
};
use zerogravity_cpu::ops::GgmlBatch;
use zerogravity_engine::{
    diagnostics::{ArtifactDescription, LayerDevice, LayerPlacement, ModelDetails},
    model_instance::{PreparedModel, PromptBounds, TextTokenizer, execution::*},
    router::{
        Router, ServiceError,
        pending::ServingHost,
        validate_alias, validate_config,
        waves::ROW_SCRATCH_CREDIT,
        worker::{Active, SchedulerSnapshot},
    },
};
use zerogravity_model_qwen35::qwen4::{GreedySession, NativeTokenizer, TextSnapshotIds};

type Native = NativeTokenizer<'static>;
type Service<T> = std::result::Result<T, ServiceError>;

struct Tokens {
    native: Arc<Native>,
    answer_only_chat: bool,
    _lease: GlobalResourceLease,
}

impl Tokens {
    fn encode(&self, text: &str, chat: bool, cancelled: &AtomicBool) -> Result<Vec<u32>> {
        let mut ids = Vec::with_capacity(Native::prompt_token_bound(text.len(), chat)?);
        self.native.prompt_into(text, chat, &mut ids, cancelled)?;
        Ok(ids)
    }
}

impl TextTokenizer for Tokens {
    fn eos(&self) -> u32 {
        self.native.eos()
    }
    fn is_stop(&self, id: u32) -> bool {
        self.native.is_stop(id)
    }
    fn reasoning_close(&self, input: &TextInput) -> Option<u32> {
        (self.answer_only_chat && input.is_chat()).then(|| self.native.reasoning_close())
    }
    fn prompt_token_bound(&self, bytes: usize, chat: bool) -> usize {
        Native::prompt_token_bound(bytes, chat).unwrap_or(usize::MAX)
    }
    fn admitted_prompt_scratch_bound(&self, bytes: usize, chat: bool) -> Result<u64> {
        // The model acquires piece scratch under its Split lock.
        Native::prompt_token_bound(bytes, chat)?;
        Ok(0)
    }
    fn prompt_tokens(&self, text: &str, chat: bool) -> Result<Vec<u32>> {
        self.encode(text, chat, &AtomicBool::new(false))
    }
    fn semantic_prompt_bound(&self, input: &TextInput) -> Result<PromptBounds> {
        let size = Native::request_prompt_size(input)?;
        Ok(PromptBounds {
            input_bytes: input
                .single_text()
                .map_or(size.bytes, |(text, _)| text.len()),
            tokens: size.tokens,
            // The model acquires piece scratch under its Split lock.
            scratch_bytes: 0,
        })
    }
    fn semantic_prompt_tokens(&self, input: &TextInput) -> Result<Vec<u32>> {
        self.encode_request(input, &AtomicBool::new(false))
    }
    fn encode_request(&self, input: &TextInput, cancelled: &AtomicBool) -> Result<Vec<u32>> {
        let mut ids = Vec::with_capacity(Native::request_prompt_size(input)?.tokens);
        self.native
            .request_prompt_into(input, &mut ids, cancelled)?;
        Ok(ids)
    }
    fn decode_scratch_bound(&self, _: usize) -> usize {
        // No intermediate byte vector. The transport owns the decoded text.
        0
    }
    fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        let mut carry = Utf8Carry::default();
        let mut text = String::new();
        for &id in ids {
            if !skip_special || !self.is_stop(id) {
                carry.push(self.native.token_bytes(id)?, &mut text);
            }
        }
        carry.finish(&mut text);
        Ok(text)
    }
}

struct Model {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    hip: Option<hip::Owner>,
    tokens: Arc<Tokens>,
    context: usize,
}

impl Model {
    fn placement(&self) -> Result<(ProviderKind, LayerDevice)> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if let Some(owner) = &self.hip {
            return Ok((
                ProviderKind::Hip,
                LayerDevice::Device {
                    device: owner.device()?,
                },
            ));
        }
        Ok((ProviderKind::Cpu, LayerDevice::HostCpu))
    }

    fn quantum(&self) -> usize {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if self.hip.is_some() {
            return hip::PREFILL;
        }
        GgmlBatch::MICROBATCH_ROWS
    }

    fn open(&self, cancelled: &AtomicBool) -> Result<Session> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if let Some(owner) = &self.hip {
            return owner.open(self.context, cancelled).map(Session::Hip);
        }
        self.tokens
            .native
            .greedy_session(self.context, cancelled)
            .map(Session::Cpu)
    }
}

enum Session {
    Cpu(GreedySession<'static>),
    #[cfg(all(feature = "hip", target_os = "linux"))]
    Hip(hip::Session),
}

impl Session {
    fn current(&self) -> &GreedySession<'_> {
        match self {
            Self::Cpu(session) => session,
            #[cfg(all(feature = "hip", target_os = "linux"))]
            Self::Hip(session) => session.current(),
        }
    }
}

impl PreparedModel for Model {
    fn source(&self) -> SourceIdentity {
        self.tokens.native.model().source().source_identity()
    }
    fn tokenizer(&self) -> Arc<dyn TextTokenizer> {
        self.tokens.clone()
    }
    fn max_context(&self) -> usize {
        self.context
    }
    fn max_token_bytes(&self) -> usize {
        // Each invalid byte can expand into a replacement character.
        self.tokens.native.max_token_bytes() * char::REPLACEMENT_CHARACTER.len_utf8()
    }
    fn vocabulary_size(&self) -> u64 {
        self.tokens.native.model().config().vocab_size
    }
    fn describe(&self) -> Result<ModelDetails> {
        let native = &self.tokens.native;
        let model = native.model();
        let (provider, device) = self.placement()?;
        Ok(ModelDetails {
            artifact: Some(ArtifactDescription {
                family: "qwen4".into(),
                format: if model.source().gguf_architecture().is_some() {
                    ArtifactFormat::Gguf
                } else {
                    ArtifactFormat::Safetensors
                },
                cache_snapshot: native.snapshot_ids().map(|ids| ids.weights.to_owned()),
                revision: None,
            }),
            execution: Some(ExecutionDescription {
                selected: SelectedMode {
                    provider,
                    mode: ExecutionMode::Native,
                },
                numerical_profile: None,
                text_calls: None,
                program: None,
                region: None,
            }),
            // Windowed layer execution does not imply resident weights or state.
            layer_placement: LayerPlacement::single(model.config().layer_types.len(), device),
            prefix_sharing: Some(false),
            ..Default::default()
        })
    }
}

struct NativeText;

fn execution_error(error: Error, cancelled: &AtomicBool) -> ServiceError {
    if cancelled.load(Ordering::Acquire) {
        ServiceError::from_core(499, "cancelled", error)
    } else {
        ServiceError::inference(error)
    }
}

impl Executor for NativeText {
    type Model = Arc<Model>;
    type State = Session;
    type Lease = ();
    type Ready = std::convert::Infallible;

    fn open(
        model: &Self::Model,
        _: &str,
        cancelled: &Arc<AtomicBool>,
        _: &ServingHost,
    ) -> Service<(Self::State, ())> {
        let session = model
            .open(cancelled)
            .map_err(|e| execution_error(e, cancelled))?;
        Ok((session, ()))
    }
    fn prefill(model: &Self::Model) -> Prefill {
        Prefill::Chunks(model.quantum())
    }
    fn group(_: &Self::Model) -> usize {
        0 // No physical cohorts.
    }
    fn frontier(state: &Self::State) -> usize {
        state.current().binding().frontier() as usize
    }
    fn selected(state: &mut Self::State) -> Service<u32> {
        state
            .current()
            .selected()
            .ok_or_else(|| ServiceError::new(500, "missing_feedback", "no committed readout"))
    }
    fn has_feedback(state: &Self::State) -> bool {
        state.current().selected().is_some()
    }
    fn single(row: &mut Active<Self>) -> Service<SingleCompleted> {
        let (step, forwards) = match &mut row.state {
            Session::Cpu(session) => (session.step(&row.prompt, &row.cancelled), 0),
            #[cfg(all(feature = "hip", target_os = "linux"))]
            Session::Hip(session) => (session.step(&mut row.prompt, &row.cancelled), 1),
        };
        let error = |e| execution_error(e, &row.cancelled);
        let step = step.map_err(error)?;
        Ok(SingleCompleted {
            completion: Completion {
                forwards,
                model_tokens: step.tokens as u64,
                committed_roots: u64::from(step.published.is_ok()),
                state_only: !step.readout,
                ..Default::default()
            },
            published: step.published.map_err(error).map(|()| Published {
                consumed: step.tokens,
                readout: step.readout,
                observed_at: Instant::now(),
                observation: None,
            }),
        })
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    fn retirement_pending(models: &BTreeMap<String, Self::Model>) -> bool {
        models
            .values()
            .filter_map(|m| m.hip.as_ref())
            .any(hip::Owner::pending)
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    fn retire(models: &BTreeMap<String, Self::Model>) -> Service<()> {
        for owner in models.values().filter_map(|m| m.hip.as_ref()) {
            owner.retire().map_err(ServiceError::inference)?;
        }
        Ok(())
    }
    fn diagnostics(
        _models: &BTreeMap<String, Self::Model>,
        snapshot: &SchedulerSnapshot,
    ) -> Service<serde_json::Value> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if _models.values().any(|model| model.hip.is_some()) {
            return Ok(serde_json::json!({"kind":"native_hip", "host":snapshot.host}));
        }
        Ok(serde_json::json!({"kind":"native_cpu", "host":snapshot.host}))
    }
}

/// An admitted source and scheduler configuration. No workers or session roots.
struct Prepared {
    host: ServingHost,
    alias: String,
    model: Arc<Model>,
    config: TextConfig,
}

fn check_cancelled(cancelled: &AtomicBool) -> Service<()> {
    if cancelled.load(Ordering::Acquire) {
        return Err(ServiceError::new(
            499,
            "cancelled",
            "Qwen4 preparation cancelled",
        ));
    }
    Ok(())
}

/// Streaming weights remain the default. Retention is a model-wide charge.
#[derive(Default)]
pub(crate) struct LoadOptions {
    pub text: TextConfig,
    pub retain_readout: bool,
    #[cfg(all(feature = "hip", target_os = "linux"))]
    pub hip: Option<HipPlacement>,
    pub answer_only_chat: bool,
}

impl LoadOptions {
    fn host(&self) -> Service<ServingHost> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if self.hip.is_some() {
            if self.retain_readout {
                return Err(ServiceError::new(
                    400,
                    "invalid_config",
                    "retained readout requires CPU",
                ));
            }
            return ServingHost::system_ram(self.text.host_mib);
        }
        ServingHost::new(self.text.host_mib)
    }
}

/// Prepare the verified source and start workers inside the caller's load slot.
pub(crate) fn load_router(
    alias: &str,
    cache: CacheOptions,
    approved: TextSnapshotIds<'_>,
    scan_chunk_bytes: usize,
    options: LoadOptions,
    cancelled: &AtomicBool,
) -> Service<Router> {
    Prepared::from_cache(alias, cache, approved, scan_chunk_bytes, options, cancelled)?
        .into_router(cancelled)
}

#[cfg(test)]
pub(crate) fn load(
    runtime: &Runtime,
    alias: &str,
    cache: CacheOptions,
    approved: TextSnapshotIds<'_>,
    scan_chunk_bytes: usize,
    options: LoadOptions,
    cancelled: &AtomicBool,
) -> Service<()> {
    runtime.engine.configure_text(|| {
        options.text.validate_limits(runtime.engine.limits())?;
        load_router(alias, cache, approved, scan_chunk_bytes, options, cancelled)
    })
}

impl Prepared {
    fn from_cache(
        alias: &str,
        cache: CacheOptions,
        approved: TextSnapshotIds<'_>,
        scan_chunk_bytes: usize,
        options: LoadOptions,
        cancelled: &AtomicBool,
    ) -> Service<Self> {
        let config = options.text;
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
                "Qwen4 waves require one worker",
            ));
        }
        check_cancelled(cancelled)?;
        let host = options.host()?;
        let admission = host.transfer_admission(alias, "native-text")?;
        let native = crate::prepare::qwen4_from_cache(
            &CacheStore::open_existing(cache)?,
            approved,
            scan_chunk_bytes,
            &admission,
            cancelled,
        )
        .map_err(|e| execution_error(e, cancelled))?;
        check_cancelled(cancelled)?;
        let lease = host.admit(
            alias,
            "text-adapter",
            AllocationClass::ImmutableWeights,
            arc_owner_bytes::<Model>()?
                + arc_owner_bytes::<Tokens>()?
                + arc_owner_bytes::<Native>()?,
        )?;
        let source = native.model().source();
        source.detached_host_workspace_bytes(&lease, source.workspace_limit_bytes()?)?;
        crate::cpu::runtime::admit_global_rayon(&host.transfer_admission(alias, "global-rayon")?)?;
        // Check state fit with all requested model storage still charged.
        if options.retain_readout {
            native
                .model()
                .retain_readout(cancelled)
                .map_err(|e| execution_error(e, cancelled))?;
        }
        let native = Arc::new(native);
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let hip = options
            .hip
            .map(|placement| {
                hip::Owner::attach(
                    placement,
                    &host,
                    alias,
                    &native,
                    config.max_context,
                    cancelled,
                )
            })
            .transpose()?;
        #[cfg(all(feature = "hip", target_os = "linux"))]
        let cpu = hip.is_none();
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        let cpu = true;
        if cpu {
            native.model().check_session_capacity(config.max_context)?;
        }
        let tokens = Arc::new(Tokens {
            native,
            answer_only_chat: options.answer_only_chat,
            _lease: lease,
        });
        Ok(Self {
            host,
            alias: alias.to_owned(),
            model: Arc::new(Model {
                #[cfg(all(feature = "hip", target_os = "linux"))]
                hip,
                tokens,
                context: config.max_context,
            }),
            config,
        })
    }

    fn into_router(self, cancelled: &AtomicBool) -> Service<Router> {
        check_cancelled(cancelled)?;
        let context = self.config.max_context;
        let active = self.config.active_per_worker;
        let quantum = context.min(self.model.quantum());
        Router::with_executor::<NativeText>(
            BTreeMap::from([(self.alias, self.model)]),
            self.host,
            WorkerConfig {
                workers: self.config.workers,
                active,
                context,
                output: self.config.max_output,
                max_pending: self.config.max_pending,
                policy: WorkPolicy::Waves(WavePolicy {
                    initial_fill: None,
                    max_members: 1,
                    max_tokens: quantum,
                    max_scratch: ROW_SCRATCH_CREDIT,
                    fairness: Fairness {
                        round_tokens: quantum.saturating_add(active),
                        prefill_age_rounds: 2,
                    },
                    prefill_quantum: quantum,
                    unequal_prefill: false,
                    unequal_decode: false,
                    cohorts: Cohorts::None,
                    cohort_width: 0,
                }),
            },
        )
    }
}

#[test]
#[ignore = "requires the approved Qwen4 Q4 and original text snapshots"]
fn scheduled_native_generation() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use crate::run::{ResponseEvent, TaskTarget, TextControls, TextTask};

    let config = TextConfig {
        host_mib: 3072,
        max_context: 2048,
        max_output: 512,
        ..Default::default()
    };
    let alias = "native-q4";
    let host = ServingHost::new(config.host_mib)?;
    // Both thread control and the shared Rayon pool outlive this model.
    crate::cpu::runtime::admit_global_rayon(&host.transfer_admission(alias, "global-rayon")?)?;
    let reserved = || host.budget_snapshot().unwrap().reserved_bytes;
    let baseline = reserved();
    let root = std::env::var("ZEROGRAVITY_QWEN4_CACHE")?;
    let cache = CacheOptions::new(Some(root.into()), 40 << 30);
    let runtime = Runtime::builder().build()?;
    let ids = TextSnapshotIds {
        original: "56e00ea50c18cb0bc3040d9d097bb0813b8a569aadfd22e96480127f91350f69",
        weights: "2d74ff0e4c5eb76e6f93d5b239129abc0db17bc0b52cacaf734d4bfbfcc39d44",
    };
    let cancel = AtomicBool::new(true);
    let configure = |config| {
        load(
            &runtime,
            alias,
            cache.clone(),
            ids,
            256 << 10,
            LoadOptions {
                text: config,
                retain_readout: true,
                ..Default::default()
            },
            &cancel,
        )
    };
    let unbounded = TextConfig {
        max_pending: None,
        ..config
    };
    assert_eq!(configure(unbounded).unwrap_err().code, "invalid_config");
    assert_eq!(configure(config).unwrap_err().status, 499);
    assert_eq!(reserved(), baseline);
    cancel.store(false, Ordering::Release);
    configure(config)?;
    assert_eq!(configure(config).unwrap_err().code, "runtime_configured");
    let model = runtime.models().resolve(alias)?;
    assert_eq!(model.prepared().max_context(), config.max_context);
    let owner = Arc::downgrade(model.prepared());
    let task = TextTask {
        target: TaskTarget::Model(alias),
        input: "The capital of France is",
        controls: TextControls {
            observe_tokens: true,
            ..TextControls::new(3.try_into()?)
        },
    };

    // The cold state probe does not grant a live session under pressure.
    // Leave room for ingress but not a full state alongside the readout.
    let loaded = reserved();
    let pressure = host.admit(
        alias,
        "session-pressure",
        AllocationClass::Scratch,
        128 << 20,
    )?;
    let mut refused = runtime.submit_task(task)?;
    let Some(ResponseEvent::Error(error)) = refused.next()? else {
        panic!("expected session admission refusal");
    };
    assert_eq!((error.status, error.code), (503, "resource_exhausted"));
    let details = error.details();
    assert!(details.requested_bytes.unwrap() > details.available_bytes.unwrap());
    eprintln!("Host bytes: baseline {baseline}, loaded {loaded}; pressure: {details:?}");
    assert!(refused.next()?.is_none());
    assert_eq!(
        runtime
            .scheduler_snapshot()?
            .unwrap()
            .counters
            .committed_roots,
        0
    );
    drop((refused, pressure));

    // Cancel an active decode, not just a pending ticket. Previously queued
    // deltas may still precede the terminal cancellation.
    let mut interrupted = runtime.submit_task(task)?;
    assert!(
        matches!(interrupted.next()?, Some(ResponseEvent::TokenText { token, .. })
        if token.index == 0 && token.id == 11751)
    );
    interrupted.cancel()?;
    loop {
        match interrupted.next()? {
            Some(ResponseEvent::TokenText { .. }) => continue,
            Some(ResponseEvent::Error(error))
                if error.status == 499 && error.code == "cancelled" =>
            {
                break;
            }
            _ => panic!("expected terminal cancellation"),
        }
    }
    assert!(interrupted.next()?.is_none());
    drop(interrupted);
    assert!(model.shares_source(&runtime.models().resolve(alias)?));
    drop(model);

    let before = runtime.scheduler_snapshot()?.unwrap().counters;
    let mut retry = runtime.submit_task(task)?;
    let mut streamed = String::new();
    for (index, id) in [11751, 13, 561].into_iter().enumerate() {
        match retry.next()? {
            Some(ResponseEvent::TokenText { text, token }) => {
                assert_eq!((token.index, token.id), (index, id));
                streamed.push_str(&text);
            }
            Some(ResponseEvent::Error(error)) => return Err(error.into()),
            _ => panic!("expected a committed token"),
        }
    }
    assert_eq!(streamed, " Paris. The");
    assert!(matches!(retry.next()?, Some(ResponseEvent::Done {
        output, prompt_tokens: 5, cached_prompt_tokens: 0, completion_tokens: 3, reasoning_tokens: 0, finish_reason: "length"
    }) if output == streamed));
    assert!(retry.next()?.is_none());
    drop(retry);
    let after = runtime.scheduler_snapshot()?.unwrap().counters;
    assert_eq!(after.model_tokens - before.model_tokens, 7);
    assert_eq!(after.committed_roots - before.committed_roots, 3);
    assert_eq!(after.cancelled, 1);

    // Same input, native high-effort frame. The stop commits one readout
    // but is neither observed nor counted nor fed back.
    let tokenizer = runtime.models().resolve(alias)?.prepared().tokenizer();
    let mut framed = runtime.submit_task(TextTask {
        controls: TextControls {
            chat: true,
            max_output: config.max_output.try_into()?,
            ..task.controls
        },
        ..task
    })?;
    let mut visible = Vec::new();
    let mut text = String::new();
    loop {
        match framed.next()?.expect("missing framed terminal") {
            ResponseEvent::TokenText { text: delta, token } => {
                if visible.is_empty() {
                    eprintln!("Host bytes at first framed token: {}", reserved());
                }
                assert_eq!(token.index, visible.len());
                assert!(!tokenizer.is_stop(token.id));
                visible.push(token.id);
                text.push_str(&delta);
            }
            ResponseEvent::Text(delta) => text.push_str(&delta),
            ResponseEvent::Error(error) => return Err(error.into()),
            ResponseEvent::Done {
                output,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
                reasoning_tokens,
                finish_reason,
            } => {
                assert_eq!(reasoning_tokens, 0);
                eprintln!(
                    "Framed: {prompt_tokens} prompt, {completion_tokens} visible, {} bytes, {finish_reason}",
                    output.len()
                );
                assert_eq!(finish_reason, "stop");
                assert_eq!((prompt_tokens, cached_prompt_tokens), (27, 0));
                assert_eq!((completion_tokens, output.len()), (101, 454));
                assert_eq!(completion_tokens, visible.len());
                assert!(output == text && output == tokenizer.decode(&visible, false)?);
                assert!(
                    output
                        .rsplit_once("</think>")
                        .is_some_and(|(_, answer)| answer.contains("Paris"))
                );
                let counters = runtime.scheduler_snapshot()?.unwrap().counters;
                assert_eq!(
                    counters.committed_roots - after.committed_roots,
                    completion_tokens as u64 + 1
                );
                assert_eq!(
                    counters.model_tokens - after.model_tokens,
                    (prompt_tokens + completion_tokens) as u64
                );
                break;
            }
        }
    }
    assert!(framed.next()?.is_none());
    drop((framed, tokenizer));

    // Shutdown drains admitted work. The original receipt and its host
    // credit outlive the model, not the other way around.
    let mut last = runtime.submit_task(TextTask {
        controls: TextControls {
            stream: false,
            ..TextControls::new(1.try_into()?)
        },
        ..task
    })?;
    runtime.shutdown()?;
    assert!(owner.upgrade().is_none());
    assert!(matches!(runtime.submit_task(task), Err(e) if e.code == "runtime_closed"));
    assert!(reserved() > baseline);
    assert!(matches!(last.next()?, Some(ResponseEvent::Done {
        output, prompt_tokens: 5, completion_tokens: 1, finish_reason: "length", ..
    }) if output == " Paris"));
    assert!(last.next()?.is_none());
    drop(last);
    assert_eq!(reserved(), baseline);
    Ok(())
}

#[test]
#[ignore = "requires the approved Qwen4 Q8 and original text snapshots"]
fn scheduled_native_conversation() -> std::result::Result<(), Box<dyn std::error::Error>> {
    check_scheduled_conversation(false)
}

#[test]
#[ignore = "requires the approved Qwen4 Q8 and original text snapshots"]
fn scheduled_answer_only_conversation() -> std::result::Result<(), Box<dyn std::error::Error>> {
    check_scheduled_conversation(true)
}

#[cfg(test)]
fn check_scheduled_conversation(
    answer_only_chat: bool,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    use crate::{run::ResponseEvent, runtime::text::SemanticRequest};
    use std::time::Duration;
    use zerogravity_core::task::{ChatMessage, ChatRole::*};

    let config = TextConfig {
        host_mib: 3072,
        max_context: 2048,
        max_output: 96,
        active_per_worker: 2,
        ..Default::default()
    };
    let alias = "native-q8";
    let (runtime, host, baseline) = tests::load_q8(alias, config, answer_only_chat)?;
    let reserved = || host.budget_snapshot().unwrap().reserved_bytes;
    let turn = |role, text: &str| ChatMessage {
        role,
        text: text.into(),
    };
    let input = TextInput::Conversation(vec![
        turn(System, "Give a brief answer."),
        turn(User, "Name a country in Europe."),
        turn(
            Assistant,
            "  France.
",
        ),
        turn(User, "What is its capital?"),
    ]);
    // Same-file llama-tokenize 1.1.1, native scaffold and no BOS.
    let expected = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 8678,
        198, 33963, 264, 9522, 4087, 13, 248046, 198, 248045, 846, 198, 657, 264, 3046, 303, 4357,
        13, 248046, 198, 248045, 74455, 198, 248068, 248069, 47358, 13, 248046, 198, 248045, 846,
        198, 3710, 369, 1141, 6511, 30, 248046, 198, 248045, 74455, 198, 248068,
    ];
    let prepared = runtime.models().resolve(alias)?;
    let owner = Arc::downgrade(prepared.prepared());
    assert_eq!(
        prepared
            .prepared()
            .tokenizer()
            .semantic_prompt_tokens(&input)?,
        expected
    );
    drop(prepared);
    assert_eq!(runtime.count_input_tokens(alias, &input)?, expected.len());

    let submit = |input, max_tokens, stream| {
        runtime.request_semantic(SemanticRequest {
            model: alias.into(),
            input,
            max_tokens,
            stream,
            token_metrics: None,
        })
    };
    let rejected = submit(
        TextInput::Conversation(vec![turn(Assistant, "Not a user turn")]),
        1,
        false,
    );
    assert!(matches!(rejected, Err(error) if error.status == 400));
    assert_eq!(
        runtime
            .scheduler_snapshot()?
            .unwrap()
            .counters
            .committed_roots,
        0
    );

    let chat = submit(input, config.max_output, true)?;
    // The same model instance must keep raw output unchanged.
    let raw = submit(TextInput::Raw("The capital of France is".into()), 1, false)?;
    let deadline = Duration::from_secs(240);
    match raw
        .events
        .recv_timeout(deadline)
        .expect("raw terminal event")
    {
        ResponseEvent::Done {
            output,
            prompt_tokens: 5,
            completion_tokens: 1,
            reasoning_tokens: 0,
            finish_reason: "length",
            ..
        } => {
            assert_eq!(output, " Paris");
        }
        ResponseEvent::Error(error) => return Err(error.into()),
        _ => panic!("expected independent raw terminal"),
    }
    let mut streamed = String::new();
    loop {
        match chat
            .events
            .recv_timeout(deadline)
            .expect("conversation event")
        {
            ResponseEvent::Text(delta) => streamed.push_str(&delta),
            ResponseEvent::Done {
                output,
                prompt_tokens,
                cached_prompt_tokens: 0,
                completion_tokens,
                reasoning_tokens,
                finish_reason: "stop",
            } => {
                assert_eq!(
                    (output.as_str(), prompt_tokens),
                    (streamed.as_str(), expected.len())
                );
                let expected_output = if answer_only_chat {
                    "Paris."
                } else {
                    concat!(
                        "The user asked for a country in Europe, I said France. Now they ask ",
                        "for its capital. Brief answer: Paris.</think>Paris.",
                    )
                };
                assert_eq!(output, expected_output);
                assert_eq!(completion_tokens, 28);
                assert_eq!(reasoning_tokens, if answer_only_chat { 26 } else { 0 });
                eprintln!(
                    "Conversation: answer_only={answer_only_chat}, {prompt_tokens} prompt IDs, {completion_tokens} completion IDs ({reasoning_tokens} reasoning), {} matched bytes, natural stop",
                    output.len()
                );
                break;
            }
            ResponseEvent::Error(error) => return Err(error.into()),
            _ => panic!("unexpected conversation event"),
        }
    }
    assert_eq!(runtime.scheduler_snapshot()?.unwrap().counters.peak, 2);
    runtime.shutdown()?;
    assert!(owner.upgrade().is_none());
    drop((chat, raw));
    assert_eq!(reserved(), baseline);
    Ok(())
}
