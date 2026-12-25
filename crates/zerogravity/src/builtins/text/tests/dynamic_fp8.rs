//! Private SDK qualification only. No catalog entry, chat fallback or second publisher.
use super::leave_headroom;
use crate::{
    Runtime,
    builtins::text::dynamic_fp8,
    cache::{CacheOptions, CacheStore},
    run::{ResponseEvent, TaskTarget, TextControls, TextTask},
    runtime::TextConfig,
};
use std::sync::{Arc, Weak, atomic::AtomicBool};
use std::time::Instant;
use zerogravity_core::{Error, resource_arbiter::AllocationClass};
use zerogravity_engine::{
    model_instance::PreparedModel,
    output::OutputStream,
    router::{ServiceError, pending::ServingHost},
    scheduler::SchedulerLimits,
};
use zerogravity_model_qwen35::source::safetensors::QwenTextConfig;

#[cfg(feature = "serve")]
mod http;

type TestResult<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;
const ALIAS: &str = "private-fp8";
const CONTEXT: usize = 2048;

const SNAPSHOT: &str = "aa341154689615b4c9b122dac192a255f6622c0186790e8bd875777742a248d6";
const CONFIG: &str = "945bd6d8180dc40f42d12de3a052e8e6db8cc4ee52a8913c06dffa162e51d5d0";
const FILE: &str = "4a9184fa288658548de47389cb049c2655d61647c7efe392d420bbb7e6f17a29";

fn cache() -> CacheOptions {
    CacheOptions::new(None, 96 << 30)
}

#[test]
#[ignore = "requires managed Surogate FP8; run alone in release"]
fn private_fp8_source_refusal() -> TestResult {
    let host = bootstrap(4096)?;
    let baseline = host.budget_snapshot().unwrap().totals();
    let store = CacheStore::open_existing(cache())?;
    let lease = store.open_snapshot(SNAPSHOT)?;
    // A component digest is not authority for its enclosing snapshot.
    let running = AtomicBool::new(false);
    let refused = |approved, context| {
        dynamic_fp8::prepare(&host, ALIAS, &lease, approved, context, 1, &running)
            .err()
            .expect("preparation must fail")
            .into_core()
    };
    assert!(matches!(refused(FILE, CONTEXT), Error::Malformed(_)));
    assert_eq!(host.budget_snapshot().unwrap().totals(), baseline);
    // Fail after constructing the tokenizer and binding the weight views.
    assert!(matches!(refused(SNAPSHOT, 0), Error::Limit(_)));
    assert_eq!(host.budget_snapshot().unwrap().totals(), baseline);
    let model = dynamic_fp8::prepare(&host, ALIAS, &lease, SNAPSHOT, CONTEXT, 1, &running)?;
    let weight_bytes = lease.entry("model.safetensors")?.bytes();
    drop(lease);
    let details = model.describe()?;
    assert_eq!(
        details.artifact.unwrap().cache_snapshot.as_deref(),
        Some(SNAPSHOT)
    );
    // The source lease covers the file and its directory, not the whole host.
    let source = details.source_host_reserved_bytes.unwrap();
    assert!(source > weight_bytes && source < host.budget_snapshot().unwrap().reserved_bytes);
    let binding = model.cpu().binding();
    assert_eq!(binding.config_sha256(), CONFIG);
    assert_eq!(binding.source_bundle_sha256(), FILE);
    drop(model);
    assert_eq!(host.budget_snapshot().unwrap().totals(), baseline);
    Ok(())
}

struct Fixture {
    runtime: Runtime,
    host: ServingHost,
    owner: Weak<dyn PreparedModel>,
    baseline: u64,
}

fn bootstrap(host_mib: usize) -> TestResult<ServingHost> {
    let host = ServingHost::new(host_mib)?;
    let admission = host.transfer_admission(ALIAS, "sdk")?;
    crate::cpu::runtime::admit_global_rayon(&admission)?;
    crate::tokenize_admission::approve_arbiter(&admission, "bootstrap")?;
    Ok(host)
}

fn load(host: ServingHost, active: usize, output: usize) -> TestResult<Fixture> {
    load_with_context(host, active, output, CONTEXT)
}

fn load_with_context(
    host: ServingHost,
    active: usize,
    output: usize,
    context: usize,
) -> TestResult<Fixture> {
    let baseline = host.budget_snapshot().unwrap().reserved_bytes;
    let runtime = Runtime::builder()
        .limits(SchedulerLimits {
            max_active: active,
            ..Default::default()
        })
        .build()?;
    let config = TextConfig {
        workers: 1,
        active_per_worker: active,
        max_context: context,
        max_output: output,
        host_mib: (host.budget_snapshot().unwrap().limit_bytes >> 20) as usize,
        max_pending: Some(2),
    };
    dynamic_fp8::load(
        &runtime,
        ALIAS,
        cache(),
        SNAPSHOT,
        config,
        &AtomicBool::new(false),
    )
    .map_err(ServiceError::into_core)?;
    let owner = runtime.engine.with_text_router(|router| {
        let model = router.model(ALIAS).unwrap();
        assert_eq!(model.prepared().max_context(), context);
        assert_eq!(model.prepared().tokenizer().eos(), 248044);
        assert!(!model.prepared().tokenizer().is_stop(248046));
        Ok(Arc::downgrade(model.prepared()))
    })?;
    Ok(Fixture {
        runtime,
        host,
        owner,
        baseline,
    })
}

#[derive(Default, Debug, PartialEq, Eq, serde::Deserialize)]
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

// Original checkpoint template (enable_thinking=false), passed verbatim.
const PARIS: &str = "<|im_start|>user\nReply with just the word Paris.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

// Independent ordered PyTorch choices. Stop is not observed, billed or fed back.
struct Control {
    input: &'static str,
    prompt: usize,
    ids: &'static [u32],
    text: &'static str,
    reason: &'static str,
}

const LENGTH: Control = Control {
    input: "The capital of France is",
    prompt: 5,
    ids: &[279, 6511, 314, 279, 3046, 13],
    text: " the capital of the country.",
    reason: "length",
};
const STOP: Control = Control {
    input: PARIS,
    prompt: 19,
    ids: &[57590, 248046, 198],
    text: "Paris\n",
    reason: "stop",
};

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
fn private_fp8_startup() -> TestResult {
    let runtime = Runtime::builder().build()?;
    let config = TextConfig {
        max_context: 64,
        max_output: 6,
        host_mib: 2048,
        max_pending: Some(1),
        ..Default::default()
    };
    let alias = "raw-base";
    let host = ServingHost::new(config.host_mib)?;
    let totals = || host.budget_snapshot().unwrap().totals();
    let cold = totals();
    let start = |config, cancel| {
        dynamic_fp8::load(
            &runtime,
            alias,
            cache(),
            SNAPSHOT,
            config,
            &AtomicBool::new(cancel),
        )
    };
    let cancelled = start(config, true).unwrap_err();
    assert_eq!((cancelled.status, cancelled.code), (499, "cancelled"));
    let excessive = TextConfig {
        active_per_worker: 2,
        ..config
    };
    assert_eq!(start(excessive, false).unwrap_err().code, "invalid_config");
    assert!(runtime.scheduler_snapshot()?.is_none());
    assert_eq!(totals(), cold);

    // Within the engine limit, but beyond the FP8 state envelope. Retire
    // the prepared source before a real retry on the same runtime.
    let too_long = TextConfig {
        max_context: 9217,
        ..config
    };
    let error = start(too_long, false).unwrap_err();
    assert!(matches!(error.into_core(), Error::Limit(_)));
    assert!(runtime.scheduler_snapshot()?.is_none());
    let warm = totals();
    start(config, false)?;
    assert_eq!(start(config, false).unwrap_err().code, "runtime_configured");
    runtime.engine.with_text_router(|router| {
        assert_eq!(router.model_ids().collect::<Vec<_>>(), [alias]);
        assert_eq!((router.max_context(), router.max_output()), (64, 6));
        assert_eq!(router.queue_snapshot().limit, Some(1));
        Ok(())
    })?;
    let task = TextTask {
        target: TaskTarget::Model(alias),
        input: PARIS,
        controls: TextControls {
            observe_tokens: true,
            ..TextControls::new(6.try_into()?)
        },
    };
    let response = Observed::default().finish(runtime.submit_task(task)?, 19, 3, "stop")?;
    assert_eq!(response.text, "Paris\n");
    assert_eq!(response.ids, [57590, 248046, 198]);
    runtime.shutdown()?;
    assert_eq!(totals(), warm);
    eprintln!("Startup cold {cold:?}, after refusal and shutdown {warm:?}");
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
    let raw = LENGTH.input;
    assert_eq!(
        model.tokenizer().prompt_tokens(raw, false)?,
        [760, 6511, 314, 9338, 369]
    );
    assert_eq!(
        model.tokenizer().prompt_tokens(PARIS, false)?,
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
    for Control {
        input,
        prompt,
        ids,
        text,
        reason,
    } in [LENGTH, STOP]
    {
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

fn workload_limit(key: &str, default: usize) -> TestResult<usize> {
    match std::env::var(key) {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(e) => Err(e.into()),
    }
}

// One real host limit per process. The pressure tests keep their fixed budgets.
fn workload_fixture(active: usize, output: usize) -> TestResult<Fixture> {
    let mib = workload_limit("ZEROGRAVITY_FP8_HOST_MIB", 4096)?;
    let context = workload_limit("ZEROGRAVITY_FP8_CONTEXT", CONTEXT)?;
    let fixture = load_with_context(bootstrap(mib)?, active, output, context)?;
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
    raw_continuations(RawSchedule::Isolated)
}

#[test]
#[ignore = "managed Surogate FP8 and a full-context raw prompt plus 64 outputs; run alone in release"]
fn private_fp8_context_pressure() -> TestResult {
    const OUTPUT: usize = 64;
    let inputs = workload("raw")?;
    let row = &inputs["requests"][0];
    let input = row["prompt"].as_str().ok_or("missing raw prompt")?;
    let config = workload_config()?;
    let context = workload_limit("ZEROGRAVITY_FP8_CONTEXT", CONTEXT)?;
    let fixture = load_with_context(bootstrap(2048)?, 2, OUTPUT, context)?;
    let runtime = &fixture.runtime;
    let tokenizer = fixture.owner.upgrade().unwrap().tokenizer();
    let ids = tokenizer.prompt_tokens(input, false)?;
    assert_eq!(row["input_ids"], serde_json::json!(ids));
    assert_eq!(ids.len() + OUTPUT, context);
    let encode = tokenizer.admitted_prompt_scratch_bound(input.len(), false)?;
    drop(tokenizer);

    let loaded = fixture.host.budget_snapshot().unwrap().reserved_bytes;
    let mut long = submit_raw(runtime, input, OUTPUT)?;
    let peer = || -> TestResult<u64> {
        let stream = submit_raw(runtime, STOP.input, 6)?;
        let result =
            Observed::default().finish(stream, STOP.prompt, STOP.ids.len(), STOP.reason)?;
        assert_eq!(result.ids, STOP.ids);
        assert_eq!(result.text, STOP.text);
        // Terminal delivery can precede retirement of the peer's active slot.
        let counters = runtime.scheduler_snapshot()?.unwrap().counters;
        assert_eq!((counters.peak, counters.failed), (2, 0));
        Ok(counters.committed_roots)
    };

    // Enqueue is not encode completion. Confirm actual prefill progress
    // before charging two full K/V histories alongside the next readout.
    let peer_total = (STOP.prompt + STOP.ids.len()) as u64;
    let before = peer()? - peer_total;
    assert!(before > 0);
    let kv = 2 * config.numerical_state_bytes(context as u64)?.kv;
    eprintln!("Loaded {loaded}, encode {encode}, pressure {kv} at prefill {before}");
    let pressure = fixture
        .host
        .admit(ALIAS, "kv-pressure", AllocationClass::Other, kv)?;
    let during = peer()? - 2 * peer_total;
    assert!(during > before && during < ids.len() as u64);
    cancel(&mut *long)?;
    drop((long, pressure));

    let prefilled = peer()? - 3 * peer_total;
    assert!((during..ids.len() as u64).contains(&prefilled));
    let after = runtime.scheduler_snapshot()?.unwrap().counters;
    assert_eq!((after.failed, after.cancelled), (0, 1));
    assert_eq!(after.model_tokens, after.committed_roots);
    eprintln!("Prefill reached {during}, cancelled at {prefilled}; peers and retry exact");
    fixture.close()
}

#[test]
#[ignore = "managed Surogate FP8 and two raw requests in ZEROGRAVITY_FP8_WORKLOADS; run alone in release"]
fn private_fp8_raw_overlap() -> TestResult {
    raw_continuations(RawSchedule::Overlap)
}

#[test]
#[ignore = "managed Surogate FP8, two raw controls and a host budget that refuses concurrent prefill"]
fn private_fp8_raw_prefill_refusal() -> TestResult {
    raw_continuations(RawSchedule::PrefillRefusal)
}

enum RawSchedule {
    Isolated,
    Overlap,
    PrefillRefusal,
}

struct RawControl<'a> {
    input: &'a str,
    prompt: usize,
    trace: Observed,
    reason: &'a str,
    consumed: u64,
}

// Price the live roots independently of the worker's host accounting.
fn workload_config() -> TestResult<QwenTextConfig> {
    let manifest = CacheStore::open_existing(cache())?.open_snapshot(SNAPSHOT)?;
    let cfg = manifest.read_verified("config.json", 1 << 20)?;
    Ok(QwenTextConfig::from_json(&cfg)?)
}

fn raw_continuations(schedule: RawSchedule) -> TestResult {
    const LIMIT: usize = 64;
    let overlap = !matches!(schedule, RawSchedule::Isolated);
    let inputs = workload("raw")?;
    let rows = inputs["requests"]
        .as_array()
        .ok_or("missing raw requests")?;
    assert!(!rows.is_empty());
    if overlap {
        assert_eq!(rows.len(), 2);
        assert_ne!(rows[0]["input_ids"], rows[1]["input_ids"]);
    }
    let mut controls = Vec::new();
    let fixture = workload_fixture(if overlap { 2 } else { 1 }, LIMIT)?;
    let runtime = &fixture.runtime;
    let tokens = fixture.owner.upgrade().unwrap().tokenizer();
    for (i, row) in rows.iter().enumerate() {
        let input = row["prompt"].as_str().ok_or("missing raw prompt")?;
        let ids = tokens.prompt_tokens(input, false)?;
        assert_eq!(row["input_ids"], serde_json::json!(ids));
        // Long pairs can use the Raw result from a separate isolated run.
        // Only the prompt goes to the worker, never the expected predictions.
        let isolated = row.get("isolated").filter(|_| overlap);
        let before = runtime.scheduler_snapshot()?.unwrap().counters;
        let (trace, reason) = if let Some(saved) = isolated {
            (
                serde::Deserialize::deserialize(saved)?,
                saved["reason"].as_str().ok_or("missing isolated finish")?,
            )
        } else {
            let stream = submit_raw(runtime, input, LIMIT)?;
            Observed::default().collect(stream, ids.len())?
        };
        let count = trace.ids.len();
        assert!(count <= LIMIT);
        assert_eq!(reason, if count == LIMIT { "length" } else { "stop" });
        assert!(!trace.ids.contains(&tokens.eos()));
        assert_eq!(tokens.decode(&trace.ids, true)?, trace.text);
        let consumed = (ids.len() + count - usize::from(reason == "length")) as u64;
        if let Some(saved) = isolated {
            assert_eq!(saved["consumed"], consumed);
        } else {
            let after = runtime.scheduler_snapshot()?.unwrap().counters;
            assert_eq!(after.model_tokens - before.model_tokens, consumed);
            assert_eq!(after.committed_roots - before.committed_roots, consumed);
            eprintln!(
                "Raw {i}: {}",
                serde_json::json!({
                    "ids": trace.ids, "text": trace.text, "reason": reason, "consumed": consumed
                })
            );
        }
        if overlap {
            controls.push(RawControl {
                input,
                prompt: ids.len(),
                trace,
                reason,
                consumed,
            });
        }
    }
    drop(tokens);
    if overlap {
        check_raw_pair(
            &fixture,
            controls,
            LIMIT,
            matches!(schedule, RawSchedule::PrefillRefusal),
        )?;
    }
    fixture.close()
}

type RawStream<'a> = (Box<dyn OutputStream>, Observed, RawControl<'a>);

fn check_raw_pair(
    fixture: &Fixture,
    controls: Vec<RawControl<'_>>,
    limit: usize,
    expect_refusal: bool,
) -> TestResult {
    let runtime = &fixture.runtime;
    let loaded = fixture.host.budget_snapshot().unwrap().reserved_bytes;
    let before = runtime.scheduler_snapshot()?.unwrap().counters;
    let mut pair = Vec::new();
    for control in controls {
        let stream = submit_raw(runtime, control.input, limit)?;
        pair.push((stream, Observed::default(), control));
    }
    let refused = if expect_refusal {
        // Inspect both first events: either history may lose admission.
        let mut denied = None;
        for (i, (stream, trace, _)) in pair.iter_mut().enumerate() {
            let first = stream.next()?;
            if let Some(ResponseEvent::Error(e)) = first {
                assert_eq!((e.status, e.code), (503, "resource_exhausted"));
                let details = e.details();
                assert!(details.requested_bytes.unwrap() > details.available_bytes.unwrap());
                assert!(stream.next()?.is_none());
                assert!(denied.replace(i).is_none());
                eprintln!("Concurrent prefill refused on row {i}: {details:?}");
            } else {
                trace.token(first)?;
            }
        }
        let (_, _, rejected) = pair.remove(denied.expect("expected one prefill refusal"));
        Some(rejected.prompt)
    } else {
        drain_overlap(runtime, before.committed_roots, loaded, &mut pair)?;
        None
    };

    let mut completed = 0;
    for (stream, trace, control) in pair {
        assert_eq!(
            trace.finish(
                stream,
                control.prompt,
                control.trace.ids.len(),
                control.reason
            )?,
            control.trace
        );
        completed += control.consumed;
    }
    let after = runtime.scheduler_snapshot()?.unwrap().counters;
    let commits = after.committed_roots - before.committed_roots;
    assert_eq!(after.model_tokens - before.model_tokens, commits);
    assert_eq!((after.peak, after.cancelled), (2, 0));
    if let Some(prompt) = refused {
        assert_eq!(after.failed, 1);
        let prefill = commits - completed;
        assert!((1..prompt as u64).contains(&prefill));
        eprintln!("Refused after {prefill} prompt commits; survivor exact, {commits} total");
    } else {
        assert_eq!(after.failed, 0);
        assert_eq!(commits, completed);
        eprintln!("Paired: {commits} commits, both traces exact");
    }
    Ok(())
}

fn drain_overlap(
    runtime: &Runtime,
    before: u64,
    loaded: u64,
    pair: &mut [RawStream<'_>],
) -> TestResult {
    let config = workload_config()?;
    let mut shared = usize::MAX;
    let mut min_roots = 0;
    let mut payload = 0;
    for (_, _, control) in pair.iter() {
        shared = shared.min(control.trace.ids.len());
        let frontier = (control.prompt + 1) as u64;
        min_roots += frontier;
        payload += config.numerical_state_bytes(frontier)?.total()?;
    }
    assert!(shared > 2, "need both histories live after feedback");
    // Read both bounded queues until only one can have tokens left.
    for count in 1..=shared {
        for (stream, trace, _) in pair.iter_mut() {
            trace.token(stream.next()?)?;
        }
        if count == 2 {
            // Each second prediction requires that history's first feedback.
            let live = runtime.scheduler_snapshot()?.unwrap();
            assert_eq!(live.counters.active, 2);
            let roots = live.counters.committed_roots - before;
            assert!(roots >= min_roots);
            let reserved = live.host.unwrap().reserved_bytes;
            assert!(reserved >= loaded + payload);
            eprintln!("Both live: {roots} commits, {payload} state bytes, {reserved} host bytes");
        }
    }
    Ok(())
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
    let payload = workload_config()?.numerical_state_bytes(123)?.total()?;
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

// docs/WHITEPAPER.md, Base IDs 640..704. No chat template.
const WHITEPAPER: &str = " primary execution contract](#5-state-consistency-is-a-primary-execution-contract)
- [6. Resource ownership and efficient execution](#6-resource-ownership-and-efficient-execution)
- [7. Hardware universality without pretending devices are equivalent](#7-hardware-universality-without-pretending";

#[test]
#[ignore = "managed Surogate FP8 and ZEROGRAVITY_FP8_WORKLOADS; run alone in release"]
fn private_fp8_mixed_queue() -> TestResult {
    const OUTPUT: usize = 64;
    const LONG: u64 = (64 + OUTPUT - 1) as u64;
    let inputs = workload("128-128")?;
    let fixture = load(bootstrap(2048)?, 2, OUTPUT)?;
    let runtime = &fixture.runtime;
    let snapshot = || runtime.scheduler_snapshot().unwrap().unwrap();
    let long = || submit_raw(runtime, WHITEPAPER, OUTPUT);
    let isolated = Observed::default().finish(long()?, 64, OUTPUT, "length")?;
    assert_eq!(snapshot().counters.committed_roots, LONG);

    let mut stream = long()?;
    let mut trace = Observed::default();
    for _ in 0..2 {
        trace.token(stream.next()?)?;
    }
    let short = submit(runtime, &inputs["requests"][0])?;
    for _ in 0..8 {
        trace.token(stream.next()?)?;
    }
    assert_eq!(snapshot().counters.active, 2);
    let stop = || submit_raw(runtime, STOP.input, 6);
    let first = stop()?;
    let second = submit_raw(runtime, LENGTH.input, 6)?;
    let full = snapshot();
    assert_eq!(full.queue.pending, 2);
    let error = stop().err().expect("full queue must refuse ingress");
    let refused = error.downcast_ref::<ServiceError>().unwrap();
    assert_eq!((refused.status, refused.code), (429, "queue_full"));

    // The short prefill cannot have reached readout. Commits beyond
    // the long stream's outputs therefore belong to the second history.
    for _ in 0..16 {
        trace.token(stream.next()?)?;
    }
    let waiting = snapshot();
    assert_eq!((waiting.counters.active, waiting.queue.pending), (2, 2));
    assert!(waiting.counters.committed_roots - LONG < 64 + 122);
    let commits = waiting.counters.committed_roots - full.counters.committed_roots;
    let outputs = waiting.counters.output_tokens - full.counters.output_tokens;
    assert!(outputs > 0 && commits > outputs + 1);
    eprintln!("Two pending, overflow 429: {commits} commits, {outputs} long outputs");

    // Refill the decode slot while the other history is still in prefill.
    assert_eq!(trace.finish(stream, 64, OUTPUT, "length")?, isolated);
    let finish = |stream, control: &Control| -> TestResult {
        let actual = Observed::default().finish(
            stream,
            control.prompt,
            control.ids.len(),
            control.reason,
        )?;
        assert_eq!(actual.ids, control.ids);
        assert_eq!(actual.text, control.text);
        Ok(())
    };
    finish(first, &STOP)?;
    finish(second, &LENGTH)?;

    // Subtract completed work rather than assuming a round-robin offset.
    let paris = (STOP.prompt + STOP.ids.len()) as u64;
    let done = 2 * LONG + paris + (LENGTH.prompt + LENGTH.ids.len() - 1) as u64;
    let before = snapshot().counters.committed_roots - done;
    finish(stop()?, &STOP)?;
    let after = snapshot().counters.committed_roots - done - paris;
    assert!(before > 0 && after > before && after < 122);
    eprintln!("Retry: short prefill advanced from {before} to {after} of 122");

    check_short_control(&Observed::default().finish(short, 122, 12, "length")?);
    let expected = done + paris + 122 + 11;
    let end = snapshot();
    assert_eq!((end.queue.pending, end.queue.in_progress), (0, 0));
    let c = end.counters;
    assert_eq!((c.peak, c.failed, c.cancelled), (2, 0, 0));
    assert_eq!((c.model_tokens, c.committed_roots), (expected, expected));
    eprintln!(
        "Mixed: {} commits, {expected} including isolated",
        expected - LONG
    );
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

// Below constructor scratch alone, but enough for the retained tokenizer.
const COLD_MIB: usize = 1024;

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
#[ignore = "managed Surogate FP8; run alone in release with 8–16 available CPUs"]
fn private_fp8_constructor_refusal() -> TestResult {
    // Allow retention but not the additional constructor scratch.
    check_constructor_refusal(&bootstrap(COLD_MIB)?)
}

#[test]
#[ignore = "managed Surogate FP8 and ZEROGRAVITY_FP8_WORKLOADS; run alone in release"]
fn private_fp8_peer_pressure() -> TestResult {
    let inputs = workload("128-128")?;
    let row = &inputs["requests"][0];
    let host = bootstrap(4096)?;
    let baseline = host.budget_snapshot().unwrap().reserved_bytes;

    let cold = leave_headroom(&host, (COLD_MIB as u64) << 20)?;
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
