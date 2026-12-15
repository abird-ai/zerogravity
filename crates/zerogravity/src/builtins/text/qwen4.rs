//! Private CPU composition. Only the model publishes state and selects feedback.
use super::arc_owner_bytes;
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};
use zerogravity_core::{
    Error, Result,
    identity::SourceIdentity,
    resource_arbiter::{AllocationClass, GlobalResourceLease, TransferAdmission},
    task::{TextInput, Utf8Carry},
};
use zerogravity_cpu::ops::GgmlBatch;
use zerogravity_engine::{
    model_instance::{PreparedModel, TextTokenizer, execution::*},
    router::{
        Router, ServiceError,
        pending::ServingHost,
        waves::ROW_SCRATCH_CREDIT,
        worker::{Active, SchedulerSnapshot},
    },
};
use zerogravity_model_qwen35::qwen4::{GreedySession, NativeTokenizer};

type Native = NativeTokenizer<'static>;
type Service<T> = std::result::Result<T, ServiceError>;

struct Tokens {
    native: Arc<Native>,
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
    fn encode_request(&self, input: &TextInput, cancelled: &AtomicBool) -> Result<Vec<u32>> {
        let (text, chat) = input
            .single_text()
            .ok_or_else(|| Error::Unsupported("Qwen4 conversation framing".into()))?;
        self.encode(text, chat, cancelled)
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
    tokens: Arc<Tokens>,
    context: usize,
}

impl PreparedModel for Model {
    fn source(&self) -> SourceIdentity {
        self.tokens.native.model().source().source_identity()
    }
    fn tokenizer(&self) -> Arc<dyn TextTokenizer> {
        self.tokens.clone()
    }
    fn max_context(&self) -> usize {
        self.tokens.native.model().config().max_position_embeddings as usize
    }
    fn max_token_bytes(&self) -> usize {
        // Each invalid byte can expand into a replacement character.
        self.tokens.native.max_token_bytes() * char::REPLACEMENT_CHARACTER.len_utf8()
    }
    fn vocabulary_size(&self) -> u64 {
        self.tokens.native.model().config().vocab_size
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
    type State = GreedySession;
    type Lease = ();
    type Ready = std::convert::Infallible;

    fn open(
        model: &Self::Model,
        _: &str,
        cancelled: &Arc<AtomicBool>,
        _: &ServingHost,
    ) -> Service<(Self::State, ())> {
        let session = model
            .tokens
            .native
            .greedy_session(model.context, cancelled)
            .map_err(|e| execution_error(e, cancelled))?;
        Ok((session, ()))
    }
    fn prefill(_: &Self::Model) -> Prefill {
        Prefill::Chunks(GgmlBatch::MICROBATCH_ROWS)
    }
    fn group(_: &Self::Model) -> usize {
        0 // No physical cohorts.
    }
    fn frontier(state: &Self::State) -> usize {
        state.binding().frontier() as usize
    }
    fn selected(state: &mut Self::State) -> Service<u32> {
        state
            .selected()
            .ok_or_else(|| ServiceError::new(500, "missing_feedback", "no committed readout"))
    }
    fn has_feedback(state: &Self::State) -> bool {
        state.selected().is_some()
    }
    fn single(row: &mut Active<Self>) -> Service<SingleCompleted> {
        let start = Self::frontier(&row.state);
        row.state
            .advance(&row.prompt, &row.cancelled)
            .map_err(|e| execution_error(e, &row.cancelled))?;
        let consumed = Self::frontier(&row.state) - start;
        let readout = Self::has_feedback(&row.state);
        Ok(SingleCompleted {
            completion: Completion {
                model_tokens: consumed as u64,
                committed_roots: 1,
                state_only: !readout,
                ..Default::default()
            },
            published: Ok(Published {
                consumed,
                readout,
                observed_at: Instant::now(),
                observation: None,
            }),
        })
    }
    fn diagnostics(
        _: &BTreeMap<String, Self::Model>,
        snapshot: &SchedulerSnapshot,
    ) -> Service<serde_json::Value> {
        Ok(serde_json::json!({"kind":"native_cpu", "host":snapshot.host}))
    }
}

fn router(
    native: Native,
    host: ServingHost,
    context: usize,
    output: usize,
    active: usize,
) -> Service<Router> {
    let alias = "qwen4";
    let lease = host.admit(
        alias,
        "text-adapter",
        AllocationClass::ImmutableWeights,
        arc_owner_bytes::<Model>()? + arc_owner_bytes::<Tokens>()? + arc_owner_bytes::<Native>()?,
    )?;
    let source = native.model().source();
    source.detached_host_workspace_bytes(&lease, source.workspace_limit_bytes()?)?;
    let tokens = Arc::new(Tokens {
        native: Arc::new(native),
        _lease: lease,
    });
    let model = Arc::new(Model { tokens, context });
    let quantum = context.min(GgmlBatch::MICROBATCH_ROWS);
    Router::with_executor::<NativeText>(
        BTreeMap::from([(alias.to_owned(), model)]),
        host,
        WorkerConfig {
            workers: 1,
            active,
            context,
            output,
            max_pending: Some(active),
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

#[test]
#[ignore = "requires the approved Qwen4 Q4 and original text snapshots"]
fn scheduled_native_generation() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use zerogravity_artifacts::{
        cache::{CacheOptions, CacheStore},
        source_weights::WindowOpenLimits,
    };
    use zerogravity_core::resource_arbiter::{PhysicalDeviceKey, ResourceArbiter, ResourceOwner};
    use zerogravity_engine::router::{Request, ResponseEvent, TokenMetricsRequest};
    use zerogravity_model_qwen35::qwen4::TextSnapshotIds;

    let host = TransferAdmission {
        arbiter: ResourceArbiter::process_shared(),
        resource: PhysicalDeviceKey::new("host", "system-ram")?,
        owner: ResourceOwner::new("qwen4", "cpu")?,
    };
    host.arbiter.register(host.resource.clone(), 3 << 30)?;
    let serving = ServingHost::from_process_admission(&host)?;
    // The process-wide thread-control root outlives all routers.
    let baseline = host.arbiter.snapshot(&host.resource)?.reserved;
    let root = std::env::var("ZEROGRAVITY_QWEN4_CACHE")?;
    let store = CacheStore::open_existing(CacheOptions::new(Some(root.into()), 40 << 30))?;
    let ids = TextSnapshotIds {
        original: "56e00ea50c18cb0bc3040d9d097bb0813b8a569aadfd22e96480127f91350f69",
        weights: "2d74ff0e4c5eb76e6f93d5b239129abc0db17bc0b52cacaf734d4bfbfcc39d44",
    };
    let native = Native::from_snapshots(
        &store.open_snapshot(ids.original)?,
        &store.open_snapshot_descriptors(ids.weights)?,
        ids,
        WindowOpenLimits {
            max_source_bytes: 36_239_364_384,
            scan_chunk_bytes: 256 << 10,
            ..Default::default()
        },
        &host,
        &AtomicBool::new(false),
    )?;
    let source = native.model().source().weak_owner();
    let mut router = router(native, serving, 2048, 3, 1)?;
    let request = router.request(Request {
        model: "qwen4".into(),
        input: "The capital of France is".into(),
        chat: false,
        max_tokens: 3,
        stream: true,
        token_metrics: Some(TokenMetricsRequest {
            started: Instant::now(),
            wire_request_id: None,
        }),
    })?;
    let mut streamed = String::new();
    for (index, id) in [11751, 13, 561].into_iter().enumerate() {
        match request.events.recv()? {
            ResponseEvent::TokenText { text, token } => {
                assert_eq!((token.index, token.id), (index, id));
                streamed.push_str(&text);
            }
            ResponseEvent::Error(error) => return Err(error.into()),
            _ => panic!("expected a committed token"),
        }
    }
    assert_eq!(streamed, " Paris. The");
    assert!(matches!(request.events.recv()?, ResponseEvent::Done {
        output, prompt_tokens: 5, cached_prompt_tokens: 0, completion_tokens: 3, finish_reason: "length"
    } if output == streamed));
    drop(request);
    router.shutdown()?;
    let counters = router.scheduler_snapshot().counters;
    assert_eq!(
        (
            counters.model_tokens,
            counters.committed_roots,
            counters.output_tokens
        ),
        (7, 3, 3)
    );
    drop(router);
    assert!(!source.retained());
    assert_eq!(host.arbiter.snapshot(&host.resource)?.reserved, baseline);
    Ok(())
}
