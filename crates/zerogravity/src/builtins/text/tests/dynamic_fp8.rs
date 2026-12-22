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
        Arc, Weak,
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
    output::OutputStream,
    router::{
        Router, ServiceError,
        pending::ServingHost,
        worker::{Active, SchedulerSnapshot},
    },
    scheduler::SchedulerLimits,
};
use zerogravity_model_qwen35::reference::{
    layer::LayerMath, source::CpuSource, state::StateBridge,
};

type Service<T> = std::result::Result<T, ServiceError>;
type TestResult<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;
const ALIAS: &str = "private-fp8";
const CONTEXT: usize = 2048;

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
        let budget = host.budget_snapshot().unwrap();
        eprintln!(
            "Tokenizer: {} pool stacks, {} reserved of {} before construction",
            boot.plan().pool_stacks,
            budget.reserved_bytes,
            budget.limit_bytes
        );
        let _constructor = boot.constructor_of_arbiter(&admission, "constructor", &bytes)?;
        eprintln!(
            "Constructor admitted: {} host bytes reserved",
            host.budget_snapshot().unwrap().reserved_bytes
        );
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

struct Fixture {
    runtime: Runtime,
    host: ServingHost,
    owner: Weak<Model>,
    baseline: u64,
}

fn bootstrap(host_mib: usize) -> TestResult<ServingHost> {
    let host = ServingHost::new(host_mib)?;
    let admission = host.transfer_admission(ALIAS, "sdk")?;
    crate::cpu::runtime::admit_global_rayon(&admission)?;
    tokenize_admission::approve_arbiter(&admission, "bootstrap")?;
    Ok(host)
}

fn load(host: ServingHost, active: usize, output: usize) -> TestResult<Fixture> {
    let baseline = host.budget_snapshot().unwrap().reserved_bytes;
    let runtime = Runtime::builder()
        .limits(SchedulerLimits {
            max_active: active,
            ..Default::default()
        })
        .build()?;
    let model = prepare(&host)?;
    let owner = Arc::downgrade(&model);
    runtime.engine.configure_text(|| {
        Router::with_executor::<Fp8>(
            BTreeMap::from([(ALIAS.into(), model)]),
            host.clone(),
            WorkerConfig {
                workers: 1,
                active,
                context: CONTEXT,
                output,
                max_pending: Some(2),
                policy: WorkPolicy::Sequential,
            },
        )
    })?;
    Ok(Fixture {
        runtime,
        host,
        owner,
        baseline,
    })
}

#[derive(Default, Debug, PartialEq, Eq)]
struct Observed {
    ids: Vec<u32>,
    text: String,
}

impl Observed {
    fn token(&mut self, event: Option<ResponseEvent>) -> TestResult {
        let (text, token) = match event {
            Some(ResponseEvent::TokenText { text, token }) => (text, token),
            Some(ResponseEvent::Error(e)) => return Err(e.into()),
            _ => panic!("expected token {}", self.ids.len()),
        };
        assert_eq!(token.index, self.ids.len());
        if token.id == 248046 {
            assert!(
                text.is_empty(),
                "hidden delimiter still counts toward usage"
            );
        }
        self.ids.push(token.id);
        self.text.push_str(&text);
        Ok(())
    }

    fn collect(
        mut self,
        mut request: Box<dyn OutputStream>,
        prompt: usize,
    ) -> TestResult<(Self, &'static str)> {
        loop {
            match request.next()? {
                Some(ResponseEvent::Done {
                    output,
                    prompt_tokens,
                    cached_prompt_tokens: 0,
                    completion_tokens,
                    reasoning_tokens: 0,
                    finish_reason,
                }) => {
                    assert_eq!(output, self.text);
                    assert_eq!((prompt_tokens, completion_tokens), (prompt, self.ids.len()));
                    assert!(request.next()?.is_none());
                    return Ok((self, finish_reason));
                }
                event => self.token(event)?,
            }
        }
    }

    fn finish(
        self,
        request: Box<dyn OutputStream>,
        prompt: usize,
        count: usize,
        reason: &str,
    ) -> TestResult<Self> {
        let (trace, finish_reason) = self.collect(request, prompt)?;
        assert_eq!((trace.ids.len(), finish_reason), (count, reason));
        Ok(trace)
    }
}

// The pressure lease itself also has an inventory charge.
fn leave_headroom(host: &ServingHost, bytes: u64) -> TestResult<GlobalResourceLease> {
    let amount = host
        .budget_snapshot()
        .unwrap()
        .remaining_bytes
        .checked_sub(bytes)
        .ok_or("insufficient starting headroom")?;
    Ok(host.admit(ALIAS, "peer", AllocationClass::Other, amount)?)
}

// Original checkpoint template (enable_thinking=false), passed verbatim.
const PARIS: &str = "<|im_start|>user\nReply with just the word Paris.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

fn cancel(interrupted: &mut dyn OutputStream) -> TestResult {
    interrupted.cancel()?;
    loop {
        match interrupted.next()? {
            Some(ResponseEvent::TokenText { .. }) => continue,
            Some(ResponseEvent::Error(e)) if e.status == 499 && e.code == "cancelled" => break,
            _ => panic!("missing terminal cancellation"),
        }
    }
    assert!(interrupted.next()?.is_none());
    Ok(())
}

#[test]
#[ignore = "requires managed Surogate 0.8B FP8; run alone in release"]
fn private_fp8_completion() -> TestResult {
    let Fixture {
        runtime,
        host,
        owner,
        baseline,
    } = load(bootstrap(4096)?, 1, 16)?;
    let budget = || host.budget_snapshot().unwrap();
    let model = owner.upgrade().unwrap();
    let raw = "The capital of France is";
    assert_eq!(
        model.tokens.prompt_tokens(raw, false)?,
        [760, 6511, 314, 9338, 369]
    );
    assert_eq!(
        model.tokens.prompt_tokens(PARIS, false)?,
        [
            248045, 846, 198, 20206, 440, 1066, 279, 3299, 11751, 13, 248046, 198, 248045, 74455,
            198, 248068, 271, 248069, 271
        ]
    );
    drop(model);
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
    let pressure = leave_headroom(&host, 16 << 20)?;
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
    cancel(&mut *interrupted)?;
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
        (PARIS, 19, &[57590, 248046, 198][..], "Paris\n", "stop"),
    ] {
        let before = runtime.scheduler_snapshot()?.unwrap().counters;
        let request = runtime.submit_task(TextTask { input, ..task })?;
        let observed = Observed::default().finish(request, prompt, ids.len(), reason)?;
        assert_eq!(observed.ids, ids);
        assert_eq!(observed.text, text);
        let after = runtime.scheduler_snapshot()?.unwrap().counters;
        let consumed = (prompt + ids.len() - usize::from(reason == "length")) as u64;
        assert_eq!(after.model_tokens - before.model_tokens, consumed);
        assert_eq!(after.committed_roots - before.committed_roots, consumed);
        eprintln!(
            "{reason}: {prompt} prompt, {} completion, {consumed} committed: {text:?}",
            ids.len()
        );
    }
    let mut last = runtime.submit_task(TextTask {
        input: PARIS,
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

// Pass raw text or externally rendered prompts verbatim.
fn workload(stem: &str) -> TestResult<serde_json::Value> {
    let root = std::path::PathBuf::from(std::env::var("ZEROGRAVITY_FP8_WORKLOADS")?);
    Ok(serde_json::from_reader(std::fs::File::open(
        root.join(format!("{stem}.json")),
    )?)?)
}

// One real host limit per process. The pressure tests keep their fixed budgets.
fn workload_fixture(active: usize, output: usize) -> TestResult<Fixture> {
    let mib = match std::env::var("ZEROGRAVITY_FP8_HOST_MIB") {
        Ok(value) => value.parse()?,
        Err(std::env::VarError::NotPresent) => 4096,
        Err(e) => return Err(e.into()),
    };
    let fixture = load(bootstrap(mib)?, active, output)?;
    eprintln!(
        "Loaded: {} host bytes including {active} active slots",
        fixture.host.budget_snapshot().unwrap().reserved_bytes
    );
    Ok(fixture)
}

fn submit(runtime: &Runtime, row: &serde_json::Value) -> TestResult<Box<dyn OutputStream>> {
    submit_raw(
        runtime,
        row["prompt"].as_str().ok_or("missing workload prompt")?,
        12,
    )
}

fn submit_raw(runtime: &Runtime, input: &str, limit: usize) -> TestResult<Box<dyn OutputStream>> {
    Ok(runtime.submit_task(TextTask {
        target: TaskTarget::Model(ALIAS),
        input,
        controls: TextControls {
            observe_tokens: true,
            ..TextControls::new(limit.try_into()?)
        },
    })?)
}

impl Fixture {
    fn close(self) -> TestResult {
        self.runtime.shutdown()?;
        assert!(self.owner.upgrade().is_none());
        assert_eq!(
            self.host.budget_snapshot().unwrap().reserved_bytes,
            self.baseline
        );
        eprintln!("Released to {} host bytes", self.baseline);
        Ok(())
    }
}

#[test]
#[ignore = "managed Surogate FP8 and ZEROGRAVITY_FP8_WORKLOADS; run alone in release"]
fn private_fp8_raw_continuations() -> TestResult {
    const LIMIT: usize = 64;
    let inputs = workload("raw")?;
    let rows = inputs["requests"]
        .as_array()
        .ok_or("missing raw requests")?;
    assert!(!rows.is_empty());
    let fixture = workload_fixture(1, LIMIT)?;
    let runtime = &fixture.runtime;
    let tokens = fixture.owner.upgrade().unwrap().tokenizer();
    for (i, row) in rows.iter().enumerate() {
        // Only the prefix crosses the comparison boundary. Each model feeds back its own IDs.
        let input = row["prompt"].as_str().ok_or("missing raw prompt")?;
        let ids = tokens.prompt_tokens(input, false)?;
        assert_eq!(row["input_ids"], serde_json::json!(ids));
        let before = runtime.scheduler_snapshot()?.unwrap().counters;
        let stream = submit_raw(runtime, input, LIMIT)?;
        let (trace, reason) = Observed::default().collect(stream, ids.len())?;
        let count = trace.ids.len();
        assert!(count <= LIMIT);
        assert_eq!(reason, if count == LIMIT { "length" } else { "stop" });
        assert!(!trace.ids.contains(&tokens.eos()));
        assert_eq!(tokens.decode(&trace.ids, true)?, trace.text);
        let after = runtime.scheduler_snapshot()?.unwrap().counters;
        let consumed = (ids.len() + count - usize::from(reason == "length")) as u64;
        assert_eq!(after.model_tokens - before.model_tokens, consumed);
        assert_eq!(after.committed_roots - before.committed_roots, consumed);
        eprintln!(
            "Raw {i}: {}",
            serde_json::json!({
                "ids": trace.ids, "text": trace.text, "reason": reason, "consumed": consumed
            })
        );
    }
    drop(tokens);
    fixture.close()
}

// Isolated SDK streams checked against ordered PyTorch on the rendered inputs.
fn check_short_control(trace: &Observed) {
    assert_eq!(
        trace.ids,
        [
            760, 5839, 15808, 364, 21826, 1402, 12705, 27734, 369, 421, 279, 5893
        ]
    );
    assert_eq!(
        trace.text,
        "The primary requirement for Shape-bounded compilation is that the shape"
    );
}

fn check_long_control(trace: &Observed) {
    assert_eq!(
        trace.ids,
        [
            1206, 4072, 411, 1785, 24332, 11, 488, 1902, 60445, 279, 2972, 4312
        ]
    );
    assert_eq!(
        trace.text,
        "To implement this system specification, you must prioritize the **Mod"
    );
}

#[test]
#[ignore = "managed Surogate FP8 and ZEROGRAVITY_FP8_WORKLOADS; run alone in release"]
fn private_fp8_longer_prompt() -> TestResult {
    let inputs = workload("1024-128")?;
    let fixture = workload_fixture(1, 16)?;
    let row = &inputs["requests"][4];
    let stream = submit(&fixture.runtime, row)?;
    let trace = Observed::default().finish(stream, 1005, 12, "length")?;
    check_long_control(&trace);
    let counters = fixture.runtime.scheduler_snapshot()?.unwrap().counters;
    assert_eq!(
        (counters.model_tokens, counters.committed_roots),
        (1016, 1016)
    );
    let tokens = fixture.owner.upgrade().unwrap().tokenizer();
    assert_eq!(tokens.decode(&trace.ids, true)?, trace.text);
    drop(tokens);
    eprintln!("1005 prompt, 12 completion, 1016 committed: {trace:?}");
    fixture.close()
}

#[test]
#[ignore = "managed Surogate FP8 and ZEROGRAVITY_FP8_WORKLOADS; run alone in release"]
fn private_fp8_overlap() -> TestResult {
    let inputs = workload("128-128")?;
    let rows = [&inputs["requests"][0], &inputs["requests"][2]];
    let fixture = workload_fixture(2, 16)?;
    let runtime = &fixture.runtime;
    let loaded = fixture.host.budget_snapshot().unwrap().reserved_bytes;
    let payload = {
        let model = fixture.owner.upgrade().unwrap();
        let math = LayerMath::dynamic_fp8_diagnostic(&model.bound.get().0)?;
        StateBridge::new(&math).diagnostic_state_bytes(123)?
    };
    let start = Instant::now();
    let isolated = |row| Observed::default().finish(submit(runtime, row)?, 122, 12, "length");
    let reference = [isolated(rows[0])?, isolated(rows[1])?];
    check_short_control(&reference[0]);
    assert_eq!(
        reference[1].ids,
        [
            760, 28928, 4374, 369, 421, 491, 34780, 3983, 321, 19024, 80403, 279
        ]
    );
    assert_eq!(
        reference[1].text,
        "The strongest idea is that new mathematical models and operators redefine the"
    );
    eprintln!("Isolated after {:?}: {reference:?}", start.elapsed());

    for interrupt in [false, true] {
        let before = runtime.scheduler_snapshot()?.unwrap().counters;
        let mut left = submit(runtime, rows[0])?;
        let mut right = submit(runtime, rows[1])?;
        let mut a = Observed::default();
        let mut b = Observed::default();
        // Each second observation needs that request's own committed feedback.
        for _ in 0..2 {
            a.token(left.next()?)?;
            b.token(right.next()?)?;
        }
        let live = runtime.scheduler_snapshot()?.unwrap();
        assert_eq!(live.counters.active, 2);
        let roots = live.counters.committed_roots - before.committed_roots;
        assert!(roots >= 2 * 123);
        let reserved = live.host.unwrap().reserved_bytes;
        assert!(reserved >= loaded + 2 * payload);
        eprintln!(
            "Both live after {:?}: {roots} roots, {reserved} host bytes, loaded {loaded}, interrupt={interrupt}",
            start.elapsed()
        );
        if interrupt {
            assert_eq!(a.ids, reference[0].ids[..2]);
            cancel(&mut *left)?;
            drop(left);
        } else {
            assert_eq!(a.finish(left, 122, 12, "length")?, reference[0]);
        }
        assert_eq!(b.finish(right, 122, 12, "length")?, reference[1]);
        if !interrupt {
            let after = runtime.scheduler_snapshot()?.unwrap().counters;
            assert_eq!(after.model_tokens - before.model_tokens, 266);
            assert_eq!(after.committed_roots - before.committed_roots, 266);
        }
    }
    fixture.close()
}

fn mixed_lengths(cancel_prefill: bool) -> TestResult {
    const SHORT_COMMITS: u64 = 122 + 11;
    let longer = workload("1024-128")?;
    let shorter = workload("128-128")?;
    let fixture = workload_fixture(2, 16)?;
    let runtime = &fixture.runtime;
    let start = Instant::now();
    let mut long = submit(runtime, &longer["requests"][4])?;
    let mut short = submit(runtime, &shorter["requests"][0])?;
    let mut trace = Observed::default();
    trace.token(short.next()?)?;
    trace.token(short.next()?)?;

    // Even the entire short stream cannot account for all the commits.
    // The long row has advanced but cannot have reached its first readout.
    let live = runtime.scheduler_snapshot()?.unwrap();
    assert_eq!(live.counters.active, 2);
    let roots = live.counters.committed_roots;
    assert!(roots > SHORT_COMMITS && roots < 1005);
    eprintln!(
        "Both live after {:?}: {roots} roots, {} host bytes, cancel prefill={cancel_prefill}",
        start.elapsed(),
        live.host.unwrap().reserved_bytes
    );
    if cancel_prefill {
        cancel(&mut *long)?;
        let delivered = runtime
            .scheduler_snapshot()?
            .unwrap()
            .counters
            .output_tokens;
        assert!((2..12).contains(&delivered));
        eprintln!("Prefill cancelled with {delivered} short outputs");
    }
    check_short_control(&trace.finish(short, 122, 12, "length")?);
    // The short count is now exact. Don't assume a particular round-robin offset.
    let at_finish = runtime.scheduler_snapshot()?.unwrap().counters;
    let prefilled = at_finish.committed_roots - SHORT_COMMITS;
    assert!((1..1005).contains(&prefilled));
    eprintln!(
        "Short finished after {:?}: {prefilled} long prompt IDs committed",
        start.elapsed()
    );

    let expected = if cancel_prefill {
        drop(long);
        SHORT_COMMITS + prefilled
    } else {
        check_long_control(&Observed::default().finish(long, 1005, 12, "length")?);
        SHORT_COMMITS + 1016
    };
    let after = runtime.scheduler_snapshot()?.unwrap().counters;
    assert_eq!(after.failed, 0);
    assert_eq!(after.cancelled, u64::from(cancel_prefill));
    assert_eq!(
        (after.model_tokens, after.committed_roots),
        (expected, expected)
    );
    eprintln!("Mixed: {expected} commits, {} cancelled", after.cancelled);
    fixture.close()
}

#[test]
#[ignore = "managed Surogate FP8 and ZEROGRAVITY_FP8_WORKLOADS; run alone in release"]
fn private_fp8_mixed_lengths() -> TestResult {
    mixed_lengths(false)
}

#[test]
#[ignore = "managed Surogate FP8 and ZEROGRAVITY_FP8_WORKLOADS; run alone in release"]
fn private_fp8_cancel_prefill() -> TestResult {
    mixed_lengths(true)
}

fn check_constructor_refusal(host: &ServingHost) -> TestResult {
    let before = host.budget_snapshot().unwrap();
    let failure = load(host.clone(), 2, 16).err().expect("load must not fit");
    let Some(Error::Resource(limit)) = failure.downcast_ref::<Error>() else {
        return Err(failure);
    };
    assert!(limit.requested > limit.available);
    assert!(
        limit
            .scope
            .as_deref()
            .is_some_and(|s| s.contains(&format!("{ALIAS}/constructor"))),
        "unexpected refusal: {limit:?}"
    );
    let after = host.budget_snapshot().unwrap();
    assert_eq!(after.totals(), before.totals());
    eprintln!(
        "Load refused: {limit:?}; restored {} host bytes",
        after.reserved_bytes
    );
    Ok(())
}

#[test]
#[ignore = "managed Surogate FP8; run alone in release with eight available cores"]
fn private_fp8_constructor_refusal() -> TestResult {
    check_constructor_refusal(&bootstrap(2048)?)
}

#[test]
#[ignore = "managed Surogate FP8 and ZEROGRAVITY_FP8_WORKLOADS; run alone in release"]
fn private_fp8_peer_pressure() -> TestResult {
    let inputs = workload("128-128")?;
    let row = &inputs["requests"][0];
    let host = bootstrap(4096)?;
    let baseline = host.budget_snapshot().unwrap().reserved_bytes;

    let cold = leave_headroom(&host, 1536 << 20)?;
    check_constructor_refusal(&host)?;
    drop(cold);
    assert_eq!(host.budget_snapshot().unwrap().reserved_bytes, baseline);

    let fixture = load(host, 2, 16)?;
    let runtime = &fixture.runtime;
    let host = &fixture.host;
    let counters = || runtime.scheduler_snapshot().unwrap().unwrap().counters;
    let task = TextTask {
        target: TaskTarget::Model(ALIAS),
        input: PARIS,
        controls: TextControls {
            observe_tokens: true,
            ..TextControls::new(6.try_into()?)
        },
    };

    // An ingress refusal returns no stream and never reaches the worker.
    let loaded = host.budget_snapshot().unwrap().reserved_bytes;
    let ingress = leave_headroom(host, 64 << 10)?;
    let before = counters();
    let err = runtime
        .submit_task(task)
        .err()
        .expect("ingress must not fit");
    assert_eq!((err.status, err.code), (503, "host_budget"));
    assert_eq!(counters(), before);
    eprintln!("Request refused: {:?}", err.details());
    drop(ingress);
    assert_eq!(host.budget_snapshot().unwrap().reserved_bytes, loaded);

    // Both state-only prefills fit, but not the two extra vocabulary buffers
    // for the shorter request's first readout alongside the other live root.
    let pressure = leave_headroom(host, 70 << 20)?;
    let long = || submit(runtime, row);
    let short = || runtime.submit_task(task);
    let isolated = Observed::default().finish(long()?, 122, 12, "length")?;
    let paris = Observed::default().finish(short()?, 19, 3, "stop")?;
    let before = counters();
    let survivor = long()?;
    let mut refused = short()?;
    let Some(ResponseEvent::Error(err)) = refused.next()? else {
        panic!("expected first readout refusal before any output")
    };
    assert_eq!((err.status, err.code), (503, "resource_exhausted"));
    let details = err.details();
    assert!(details.requested_bytes.unwrap() > details.available_bytes.unwrap());
    assert!(refused.next()?.is_none());
    drop(refused);
    assert_eq!(
        Observed::default().finish(survivor, 122, 12, "length")?,
        isolated
    );
    let after = counters();
    assert_eq!(after.peak, 2);
    assert_eq!(after.failed - before.failed, 1);
    // 122 prompt + 11 feedback on the survivor; only 18 state-only steps
    // on the refused row. No publication for its failed 19th token.
    assert_eq!(after.model_tokens - before.model_tokens, 133 + 18);
    assert_eq!(after.committed_roots - before.committed_roots, 133 + 18);
    eprintln!("Loaded {loaded}, draft refused: {details:?}; survivor {isolated:?}");

    // Only the peer's retirement makes room. Keep the pressure lease.
    assert_eq!(Observed::default().finish(short()?, 19, 3, "stop")?, paris);
    assert_eq!(counters().committed_roots - after.committed_roots, 22);
    eprintln!("Retry: {paris:?}");
    drop(pressure);
    fixture.close()
}
