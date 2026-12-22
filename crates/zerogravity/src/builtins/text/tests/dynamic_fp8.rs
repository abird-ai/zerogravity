//! Private SDK qualification only. No catalog entry, chat fallback or second publisher.
use crate::{
    Runtime,
    builtins::text::arc_owner_bytes,
    cache::{CacheOptions, CacheStore},
    run::{ResponseEvent, TaskTarget, TextControls, TextTask},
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
use zerogravity_artifacts::SourceWeights;
use zerogravity_core::{
    Error, Result,
    identity::SourceIdentity,
    numerics::greedy_finite,
    resource_arbiter::{AllocationClass, GlobalResourceLease},
    state::TaskCoordinator,
};
use zerogravity_engine::{
    model_instance::{PreparedModel, TextTokenizer, execution::*},
    router::{
        Router, ServiceError,
        pending::ServingHost,
        worker::{Active, SchedulerSnapshot},
    },
};
use zerogravity_model_qwen35::reference::{
    layer::LayerMath, source::CpuSource, state::StateBridge,
};

type Service<T> = std::result::Result<T, ServiceError>;
type TestResult<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;
const ALIAS: &str = "private-fp8";
const CONTEXT: usize = 512;

struct Tokens {
    native: QwenTokenizer,
    eos: u32,
    _retained: Retained,
    _charge: GlobalResourceLease,
}
impl TextTokenizer for Tokens {
    // Base completion stops at text_config.eos_token_id, NOT the chat delimiter.
    fn eos(&self) -> u32 {
        self.eos
    }
    fn prompt_token_bound(&self, n: usize, chat: bool) -> usize {
        self.native.prompt_token_bound(n, chat)
    }
    fn admitted_prompt_scratch_bound(&self, n: usize, chat: bool) -> Result<u64> {
        if chat {
            return Err(Error::Unsupported("raw FP8 completion only".into()));
        }
        self.native.admitted_prompt_scratch_bound(n, false)
    }
    fn prompt_tokens(&self, text: &str, chat: bool) -> Result<Vec<u32>> {
        if chat {
            return Err(Error::Unsupported("raw FP8 completion only".into()));
        }
        self.native.prompt_tokens(text, false)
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
struct Model {
    bound: Yoke<Bound<'static>, Box<SourceWeights>>,
    tokens: Arc<Tokens>,
    _charge: GlobalResourceLease,
}
impl PreparedModel for Model {
    fn source(&self) -> SourceIdentity {
        self.bound.get().0.binding().source_identity()
    }
    fn tokenizer(&self) -> Arc<dyn TextTokenizer> {
        self.tokens.clone()
    }
    fn max_context(&self) -> usize {
        CONTEXT
    }
    fn max_token_bytes(&self) -> usize {
        self.tokens.native.max_token_bytes().unwrap()
    }
    fn vocabulary_size(&self) -> u64 {
        self.bound.get().0.binding().config().geometry().vocab_size
    }
    fn validate_chat(&self) -> Service<()> {
        Err(ServiceError::new(
            400,
            "raw_only",
            "raw FP8 completion only",
        ))
    }
}

struct Session {
    owner: TaskCoordinator,
    selected: Option<u32>,
}

struct Fp8;
impl Executor for Fp8 {
    type Model = Arc<Model>;
    type State = Session;
    type Lease = ();
    type Ready = std::convert::Infallible;
    fn open(
        model: &Self::Model,
        _: &str,
        _: &Arc<AtomicBool>,
        _: &ServingHost,
    ) -> Service<(Session, ())> {
        let math = LayerMath::dynamic_fp8_diagnostic(&model.bound.get().0)?;
        let owner = StateBridge::new(&math).coordinator_for_model(1)?;
        Ok((
            Session {
                owner,
                selected: None,
            },
            (),
        ))
    }
    fn prefill(_: &Self::Model) -> Prefill {
        Prefill::Chunks(1)
    }
    fn group(_: &Self::Model) -> usize {
        0
    }
    fn frontier(s: &Session) -> usize {
        s.owner.root().frontier as usize
    }
    fn selected(s: &mut Session) -> Service<u32> {
        s.selected
            .ok_or_else(|| ServiceError::new(500, "missing_feedback", "no committed readout"))
    }
    fn has_feedback(s: &Session) -> bool {
        s.selected.is_some()
    }
    fn single(row: &mut Active<Self>) -> Service<SingleCompleted> {
        let math = LayerMath::dynamic_fp8_diagnostic(&row.model.bound.get().0)?;
        let bridge = StateBridge::new(&math).with_cancellation(&row.cancelled);
        let state = &mut row.state;
        let id = match row.prompt.get(row.cursor) {
            Some(&token) => token,
            None => Self::selected(state)?,
        };
        let readout = row.cursor + 1 >= row.prompt.len();
        let mut execute = || -> Result<()> {
            if !readout {
                return bridge.prefill_dynamic_fp8(&mut state.owner, &[id]);
            }
            let draft = bridge.prepare_diagnostic_token_bf16(&state.owner, id)?;
            let next = greedy_finite(draft.logits())?.0;
            draft.publish(&mut state.owner)?;
            state.selected = Some(next);
            Ok(())
        };
        execute().map_err(|e| {
            if row.cancelled.load(Ordering::Acquire) {
                ServiceError::from_core(499, "cancelled", e)
            } else {
                ServiceError::inference(e)
            }
        })?;
        Ok(SingleCompleted {
            completion: Completion {
                model_tokens: 1,
                committed_roots: 1,
                state_only: !readout,
                ..Default::default()
            },
            published: Ok(Published {
                consumed: 1,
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
        Ok(serde_json::json!({"host":snapshot.host}))
    }
}

fn prepare(host: &ServingHost) -> TestResult<Arc<Model>> {
    const SNAPSHOT: &str = "aa341154689615b4c9b122dac192a255f6622c0186790e8bd875777742a248d6";
    const CONFIG: &str = "945bd6d8180dc40f42d12de3a052e8e6db8cc4ee52a8913c06dffa162e51d5d0";
    const FILE: &str = "4a9184fa288658548de47389cb049c2655d61647c7efe392d420bbb7e6f17a29";
    let admission = host.transfer_admission(ALIAS, "source")?;
    let store = CacheStore::open_existing(CacheOptions::new(None, 96 << 30))?;
    let lease = store.open_snapshot(SNAPSHOT)?;
    let _input = host.admit(ALIAS, "inputs", AllocationClass::Scratch, 17 << 20)?;
    let cfg = lease.read_verified("config.json", 1 << 20)?;
    let eos = serde_json::from_slice::<serde_json::Value>(&cfg)?["text_config"]["eos_token_id"]
        .as_u64()
        .unwrap()
        .try_into()?;
    let tokens = {
        let bytes = lease.read_verified("tokenizer.json", 16 << 20)?;
        let boot =
            tokenize_admission::approve_arbiter(&admission, "bootstrap")?.for_source(&bytes)?;
        let retained = boot.retain_arbiter(&admission, "tokenizer")?;
        let _constructor = boot.constructor_of_arbiter(&admission, "constructor", &bytes)?;
        let native = QwenTokenizer::from_approved_bytes(&bytes)?;
        boot.verify(&native)?;
        assert_eq!((native.eos(), eos), (248046, 248044));
        let charge = host.admit(
            ALIAS,
            "tokens",
            AllocationClass::ImmutableWeights,
            arc_owner_bytes::<Tokens>()?,
        )?;
        Arc::new(Tokens {
            native,
            eos,
            _retained: retained,
            _charge: charge,
        })
    };
    let charge = host.admit(
        ALIAS,
        "model",
        AllocationClass::ImmutableWeights,
        arc_owner_bytes::<Model>()? + size_of::<SourceWeights>() as u64,
    )?;
    let weights = lease.single_safetensors("model.safetensors", 2 << 30, &admission)?;
    let bound = Yoke::<Bound<'static>, _>::try_attach_to_cart(Box::new(weights), |w| {
        CpuSource::bind_dynamic_fp8(w, &cfg, CONFIG, FILE).map(Bound)
    })?;
    let math = LayerMath::dynamic_fp8_diagnostic(&bound.get().0)?;
    StateBridge::new(&math).diagnostic_state_bytes(CONTEXT as u64)?;
    Ok(Arc::new(Model {
        bound,
        tokens,
        _charge: charge,
    }))
}

#[test]
#[ignore = "requires managed Surogate 0.8B FP8; run alone in release"]
fn private_fp8_completion() -> TestResult {
    let host = ServingHost::new(4096)?;
    let admission = host.transfer_admission(ALIAS, "sdk")?;
    crate::cpu::runtime::admit_global_rayon(&admission)?;
    tokenize_admission::approve_arbiter(&admission, "bootstrap")?;
    let budget = || host.budget_snapshot().unwrap();
    let baseline = budget().reserved_bytes;
    let runtime = Runtime::builder().build()?;
    let model = prepare(&host)?;
    let owner = Arc::downgrade(&model);
    let raw = "The capital of France is";
    // Original checkpoint template (enable_thinking=false), passed verbatim.
    let framed = "<|im_start|>user\nReply with just the word Paris.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    assert_eq!(
        model.tokens.prompt_tokens(raw, false)?,
        [760, 6511, 314, 9338, 369]
    );
    assert_eq!(
        model.tokens.prompt_tokens(framed, false)?,
        [
            248045, 846, 198, 20206, 440, 1066, 279, 3299, 11751, 13, 248046, 198, 248045, 74455,
            198, 248068, 271, 248069, 271
        ]
    );
    runtime.engine.configure_text(|| {
        Router::with_executor::<Fp8>(
            BTreeMap::from([(ALIAS.into(), model)]),
            host.clone(),
            WorkerConfig {
                workers: 1,
                active: 1,
                context: CONTEXT,
                output: 16,
                max_pending: Some(2),
                policy: WorkPolicy::Sequential,
            },
        )
    })?;
    let task = TextTask {
        target: TaskTarget::Model(ALIAS),
        input: raw,
        controls: TextControls {
            observe_tokens: true,
            ..TextControls::new(6.try_into()?)
        },
    };
    let chat = TextTask {
        controls: TextControls {
            chat: true,
            ..task.controls
        },
        ..task
    };
    assert!(matches!(runtime.submit_task(chat), Err(e) if e.code == "raw_only"));
    let loaded = budget().reserved_bytes;
    let pressure = host.admit(
        ALIAS,
        "peer",
        AllocationClass::Other,
        budget().remaining_bytes - (16 << 20),
    )?;
    let mut refused = runtime.submit_task(task)?;
    let Some(ResponseEvent::Error(e)) = refused.next()? else {
        panic!("expected draft refusal")
    };
    assert_eq!((e.status, e.code), (503, "resource_exhausted"));
    assert!(refused.next()?.is_none());
    assert_eq!(
        runtime
            .scheduler_snapshot()?
            .unwrap()
            .counters
            .committed_roots,
        0
    );
    eprintln!(
        "Host baseline {baseline} loaded {loaded} refusal {:?}",
        e.details()
    );
    drop((pressure, refused));

    let mut interrupted = runtime.submit_task(task)?;
    assert!(matches!(
        interrupted.next()?,
        Some(ResponseEvent::TokenText { token, .. }) if token.index == 0 && token.id == 279
    ));
    interrupted.cancel()?;
    loop {
        match interrupted.next()? {
            Some(ResponseEvent::TokenText { .. }) => continue,
            Some(ResponseEvent::Error(e)) if e.status == 499 && e.code == "cancelled" => break,
            _ => panic!("missing terminal cancellation"),
        }
    }
    assert!(interrupted.next()?.is_none());
    drop(interrupted);
    // Independent ordered PyTorch greedy choices. Stop is not observed, billed or fed back.
    for (input, prompt, ids, text, reason) in [
        (
            raw,
            5,
            &[279, 6511, 314, 279, 3046, 13][..],
            " the capital of the country.",
            "length",
        ),
        (framed, 19, &[57590, 248046, 198][..], "Paris\n", "stop"),
    ] {
        let before = runtime.scheduler_snapshot()?.unwrap().counters;
        let mut request = runtime.submit_task(TextTask { input, ..task })?;
        let mut streamed = String::new();
        for (index, &id) in ids.iter().enumerate() {
            let Some(ResponseEvent::TokenText { text, token }) = request.next()? else {
                panic!("missing observation {index}")
            };
            assert_eq!((token.index, token.id), (index, id));
            if id == 248046 {
                assert!(
                    text.is_empty(),
                    "hidden delimiter still counts toward usage"
                );
            }
            streamed.push_str(&text);
        }
        assert_eq!(streamed, text);
        let Some(ResponseEvent::Done {
            output,
            prompt_tokens,
            cached_prompt_tokens,
            completion_tokens,
            reasoning_tokens,
            finish_reason,
        }) = request.next()?
        else {
            panic!("missing terminal {reason}");
        };
        assert_eq!(output, streamed);
        assert_eq!((prompt_tokens, completion_tokens), (prompt, ids.len()));
        assert_eq!((cached_prompt_tokens, reasoning_tokens), (0, 0));
        assert_eq!(finish_reason, reason);
        assert!(request.next()?.is_none());
        let after = runtime.scheduler_snapshot()?.unwrap().counters;
        let consumed = (prompt + ids.len() - usize::from(reason == "length")) as u64;
        assert_eq!(after.model_tokens - before.model_tokens, consumed);
        assert_eq!(after.committed_roots - before.committed_roots, consumed);
        eprintln!(
            "{reason}: {prompt} prompt, {} completion, {consumed} committed: {streamed:?}",
            ids.len()
        );
    }
    let mut last = runtime.submit_task(TextTask {
        input: framed,
        controls: TextControls {
            stream: false,
            ..TextControls::new(6.try_into()?)
        },
        ..task
    })?;
    runtime.shutdown()?;
    assert!(owner.upgrade().is_none());
    assert!(matches!(runtime.submit_task(task), Err(e) if e.code == "runtime_closed"));
    assert!(matches!(
        last.next()?,
        Some(ResponseEvent::Done {
            output, prompt_tokens: 19, completion_tokens: 3, finish_reason: "stop", ..
        }) if output == "Paris\n"
    ));
    assert!(last.next()?.is_none());
    drop(last);
    assert_eq!(budget().reserved_bytes, baseline);
    Ok(())
}
