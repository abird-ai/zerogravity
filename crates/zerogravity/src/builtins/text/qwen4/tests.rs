use super::*;
use crate::{run::ResponseEvent, runtime::text::SemanticRequest};
use std::time::Duration;
use zerogravity_core::task::{ChatMessage, ChatRole::*};
use zerogravity_engine::{
    router::{RequestEvents, TokenMetricsRequest, TokenObservation},
    scheduler::SchedulerLimits,
};

type TestResult<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

const Q8: TextSnapshotIds<'static> = TextSnapshotIds {
    original: "56e00ea50c18cb0bc3040d9d097bb0813b8a569aadfd22e96480127f91350f69",
    weights: "d7b2af17fffc6b2a2052118d33fcea7fcdb088bd0db72acc992c9dfefc8ba604",
};
const CORPUS: &str = include_str!("../../../../../../tools/serve-workloads/engineering.md");

fn q8_cache() -> TestResult<CacheOptions> {
    let cache = std::env::var("ZEROGRAVITY_QWEN4_Q8_CACHE")?;
    Ok(CacheOptions::new(Some(cache.into()), 64 << 30))
}

pub(super) fn load_q8(
    alias: &str,
    config: TextConfig,
    answer_only_chat: bool,
) -> TestResult<(Runtime, ServingHost, u64)> {
    let host = ServingHost::new(config.host_mib)?;
    crate::cpu::runtime::admit_global_rayon(&host.transfer_admission(alias, "global-rayon")?)?;
    let baseline = host.budget_snapshot().unwrap().reserved_bytes;
    let runtime = Runtime::builder()
        .limits(SchedulerLimits {
            max_active: config.active_per_worker,
            ..Default::default()
        })
        .build()?;
    load(
        &runtime,
        alias,
        q8_cache()?,
        Q8,
        512 << 10,
        LoadOptions {
            text: config,
            answer_only_chat,
            ..Default::default()
        },
        &AtomicBool::new(false),
    )?;
    Ok((runtime, host, baseline))
}

#[cfg(feature = "diagnostic-cpu-checkpoint")]
#[test]
#[ignore = "managed Qwen4 Q8 and an isolated private directory for numerical replay"]
fn sparse_cpu_prefix() -> TestResult {
    use crate::qwen35::qwen4::CpuPrefix;
    use std::{
        fs::File,
        io::{BufWriter, Write},
        path::PathBuf,
    };
    use zerogravity_core::numerics::greedy_finite;
    let dir = PathBuf::from(std::env::var("ZEROGRAVITY_QWEN4_REPLAY_DIR")?);
    let prior: usize = std::env::var("ZEROGRAVITY_QWEN4_REPLAY_FROM")?.parse()?;
    let end: usize = std::env::var("ZEROGRAVITY_QWEN4_REPLAY_TO")?.parse()?;
    let path = |n| dir.join(format!("prefix-{n}.bin"));
    let alias = "native-q8";
    let stop = AtomicBool::new(false);
    let config = TextConfig {
        host_mib: 4096,
        max_context: 2304,
        ..Default::default()
    };
    let host = ServingHost::new(config.host_mib)?;
    crate::cpu::runtime::admit_global_rayon(&host.transfer_admission(alias, "global-rayon")?)?;
    let totals = || host.budget_snapshot().unwrap().totals();
    let baseline = totals();
    let start = Instant::now();
    let run = || -> TestResult {
        let prepared = Prepared::from_cache(
            alias,
            q8_cache()?,
            Q8,
            512 << 10,
            LoadOptions {
                text: config,
                ..Default::default()
            },
            &stop,
        )?;
        let native = &prepared.model.tokens.native;
        let model = native.model();
        let encoded = native.encode(CORPUS)?;
        let prompt = &encoded.ids()[..2083];
        let mut batches: Vec<_> = prompt.chunks(GgmlBatch::MICROBATCH_ROWS).collect();
        batches.push(&[11]);
        let mut boundaries = vec![0];
        for batch in &batches {
            boundaries.push(*boundaries.last().unwrap() + batch.len());
        }
        let index = |n| {
            boundaries
                .iter()
                .position(|&v| v == n)
                .expect("whole batch boundary")
        };
        assert!(prior < end);
        let range = index(prior)..index(end);
        let _io = model.source().reserve_workspace(128 << 10)?;
        // Keep actual native inputs and logits available for comparison outside the engine.
        let write =
            |kind: &str, words: &mut dyn Iterator<Item = u32>| -> zerogravity_core::Result<()> {
                let mut file = BufWriter::new(File::create_new(dir.join(kind))?);
                for word in words {
                    file.write_all(&word.to_le_bytes())?;
                }
                file.flush()?;
                Ok(())
            };
        let mut prefix = if prior == 0 {
            write(
                "native-ids.bin",
                &mut batches.iter().flat_map(|batch| batch.iter().copied()),
            )?;
            CpuPrefix::start(model, config.max_context, &stop)?
        } else {
            CpuPrefix::restore(
                model,
                config.max_context,
                &path(prior),
                &batches[..range.start],
                &stop,
            )?
        };
        assert_eq!(prefix.session().binding().frontier(), prior as u64);
        eprintln!(
            "ready at {prior}: {:?} host={:?}",
            start.elapsed(),
            totals()
        );
        for i in range {
            let n = boundaries[i + 1];
            let readout = n >= prompt.len();
            let root = prefix.extend(batches[i], readout, &stop, |values| {
                assert_eq!(values.is_some(), readout);
                if let Some(logits) = values {
                    assert_eq!(logits.len(), 248320);
                    let next = greedy_finite(logits)?.0;
                    assert_eq!(next, if n == prompt.len() { 11 } else { 524 });
                    write(
                        &format!("native-{n}.f32"),
                        &mut logits.iter().map(|x| x.to_bits()),
                    )?;
                    eprintln!("frontier={n} greedy={next}");
                }
                Ok(())
            })?;
            assert_eq!(root.frontier(), n as u64);
            if readout || n == end {
                prefix.save(&path(n), &stop)?;
            }
            eprintln!("committed {n}: {:?} host={:?}", start.elapsed(), totals());
        }
        Ok(())
    };
    let result = run();
    eprintln!("released host={:?}", totals());
    assert_eq!(totals(), baseline);
    result
}

#[test]
#[ignore = "requires both approved Qwen4 Q8 snapshots"]
fn state_only_prefill_continues_with_exact_logits() -> TestResult {
    let stop = AtomicBool::new(false);
    let alias = "native-q8";
    let config = TextConfig {
        host_mib: 3072,
        max_context: 1152,
        ..Default::default()
    };
    let host = ServingHost::new(config.host_mib)?;
    crate::cpu::runtime::admit_global_rayon(&host.transfer_admission(alias, "global-rayon")?)?;
    let reserved = || host.budget_snapshot().unwrap().reserved_bytes;
    let baseline = reserved();
    let prepared = Prepared::from_cache(
        alias,
        q8_cache()?,
        Q8,
        512 << 10,
        LoadOptions {
            text: config,
            ..Default::default()
        },
        &stop,
    )?;
    let native = &prepared.model.tokens.native;
    let natural = CORPUS
        .split("\n\n")
        .skip(5)
        .take(26)
        .collect::<Vec<_>>()
        .join("\n\n");
    let ids = native.encode(&natural)?;
    let n = 2 * GgmlBatch::MICROBATCH_ROWS;
    let (prefix, tail) = ids.ids()[..n + 31].split_at(n);
    let model = native.model();
    let admitted = reserved();
    let check = |skip_readout| -> TestResult<Vec<f32>> {
        let mut session = model.ggml_session(config.max_context, &stop)?;
        let start = Instant::now();
        for (i, chunk) in prefix.chunks_exact(GgmlBatch::MICROBATCH_ROWS).enumerate() {
            let root = if skip_readout {
                session.prefill_without_logits(chunk, &stop)?
            } else {
                session.prepare(chunk, &stop)?.commit()?
            };
            assert_eq!(root.frontier(), ((i + 1) * chunk.len()) as u64);
        }
        eprintln!(
            "Q8 prefix: {n} IDs, state_only={skip_readout}, {:.3}s",
            start.elapsed().as_secs_f64()
        );
        let attempt = session.prepare(tail, &stop)?;
        let logits = attempt.logits().unwrap().to_vec();
        assert_eq!(attempt.commit()?.frontier(), (n + tail.len()) as u64);
        Ok(logits)
    };
    let ordinary = check(false)?;
    assert_eq!(reserved(), admitted);
    let state_only = check(true)?;
    assert_eq!(reserved(), admitted);
    assert!(
        ordinary
            .iter()
            .map(|x| x.to_bits())
            .eq(state_only.iter().map(|x| x.to_bits()))
    );
    eprintln!(
        "Q8 continuation: {} bit-identical logits at frontier {}",
        ordinary.len(),
        n + tail.len()
    );
    drop((ids, prepared));
    assert_eq!(reserved(), baseline);
    Ok(())
}

#[test]
#[ignore = "requires both approved Qwen4 Q8 snapshots and a long CPU run"]
fn concurrent_populated_conversations() -> TestResult {
    let config = TextConfig {
        host_mib: 3072,
        max_context: 2304,
        max_output: 128,
        active_per_worker: 2,
        ..Default::default()
    };
    let alias = "native-q8";
    let (runtime, host, baseline) = load_q8(alias, config, false)?;
    let paragraphs: Vec<_> = CORPUS.split("\n\n").collect();
    let cases = [
        (
            5..39,
            "What object does the per-session coordinator publish only after every state domain and physical event is prepared? Answer with the object name.",
            2079,
            "stateroot",
        ),
        (
            15..54,
            "In Axiom D, who publishes the new logical root? Answer with the responsible component.",
            2051,
            "coordinator",
        ),
    ];
    let message = |role, text: &str| ChatMessage {
        role,
        text: text.into(),
    };
    let requests = cases.each_ref().map(|(span, question, expected, _)| {
        let excerpt = paragraphs[span.clone()].join("\n\n");
        let input = TextInput::Conversation(vec![
            message(System, "Answer briefly using only the quoted document."),
            message(
                User,
                &format!("Read this document excerpt for my next question.\n\n{excerpt}"),
            ),
            message(Assistant, "I have read the excerpt."),
            message(User, question),
        ]);
        assert_eq!(runtime.count_input_tokens(alias, &input)?, *expected);
        Ok(SemanticRequest {
            model: alias.into(),
            input,
            max_tokens: config.max_output,
            stream: true,
            token_metrics: None,
        })
    });
    eprintln!("Starting C2 with 2079 and 2051 prompt IDs");
    let start = Instant::now();
    let submit = |mut request: SemanticRequest| {
        request.token_metrics = Some(TokenMetricsRequest {
            started: start,
            wire_request_id: None,
        });
        runtime.request_semantic(request)
    };
    let [left, right]: [TestResult<SemanticRequest>; 2] = requests;
    let requests = [submit(left?)?, submit(right?)?];
    let timeout = Duration::from_secs(2400);
    let receive = |request: &RequestEvents| -> TestResult<ResponseEvent> {
        match request
            .events
            .recv_timeout(timeout)
            .expect("Q8 conversation event")
        {
            ResponseEvent::Error(error) => Err(error.into()),
            event => Ok(event),
        }
    };
    #[derive(Default)]
    struct Stream {
        text: String,
        count: usize,
        close: Option<(usize, usize)>,
    }
    let mut streams = [Stream::default(), Stream::default()];
    let append = |stream: &mut Stream, text: String, token: TokenObservation| {
        assert_eq!(token.index, stream.count);
        stream.count += 1;
        stream.text.push_str(&text);
        // The approved original vocabulary marks this ID as the close, unlike
        // ordinary tokens that can spell the same string.
        if token.id == 248069 {
            assert!(
                stream
                    .close
                    .replace((stream.text.len(), stream.count))
                    .is_none()
            );
        }
    };
    for (i, request) in requests.iter().enumerate() {
        let ResponseEvent::TokenText { text, token } = receive(request)? else {
            panic!("expected first committed token")
        };
        eprintln!(
            "lane {i} first token {:.1}s",
            token.commit_observed_at.duration_since(start).as_secs_f64()
        );
        append(&mut streams[i], text, token);
    }
    // The first token comes from each committed terminal-prompt readout.
    // Both roots must still be live at this point.
    let populated = runtime.scheduler_snapshot()?.expect("active Q8 scheduler");
    assert_eq!(populated.counters.active, 2);
    assert!(populated.counters.model_tokens >= 2079 + 2051);
    let admitted = populated.host.expect("Q8 host charges");
    eprintln!(
        "Both populated: {} model tokens, {} / {} host bytes",
        populated.counters.model_tokens, admitted.reserved_bytes, admitted.limit_bytes
    );

    let mut done = [false; 2];
    while !done.iter().all(|&finished| finished) {
        for (i, request) in requests.iter().enumerate() {
            if done[i] {
                continue;
            }
            match receive(request)? {
                ResponseEvent::TokenText { text, token } => append(&mut streams[i], text, token),
                ResponseEvent::Done {
                    output,
                    prompt_tokens,
                    cached_prompt_tokens: 0,
                    completion_tokens,
                    reasoning_tokens: 0,
                    finish_reason: "stop",
                } => {
                    let (_, _, expected, answer) = &cases[i];
                    let stream = &streams[i];
                    assert_eq!(
                        (prompt_tokens, &output, completion_tokens),
                        (*expected, &stream.text, stream.count)
                    );
                    let (offset, reasoning) = stream
                        .close
                        .expect("native reasoning-close token before the answer");
                    let text = &output[offset..];
                    assert!(
                        text.to_ascii_lowercase()
                            .replace([' ', '-'], "")
                            .contains(*answer),
                        "lane {i}: {output:?}"
                    );
                    eprintln!(
                        "lane {i} stopped: {completion_tokens} tokens ({reasoning} through close), answer {text:?}"
                    );
                    done[i] = true;
                }
                _ => panic!("unexpected lane {i} event"),
            }
        }
    }
    runtime.shutdown()?;
    drop(requests);
    assert_eq!(host.budget_snapshot().unwrap().reserved_bytes, baseline);
    Ok(())
}

fn windowed_model(alias: &str, config: TextConfig, cancel: &AtomicBool) -> TestResult<Prepared> {
    let root = std::env::var("ZEROGRAVITY_QWEN4_CACHE")?;
    let weights = std::env::var("ZEROGRAVITY_QWEN4_WEIGHT_SNAPSHOT")?;
    let disk = std::env::var("ZEROGRAVITY_QWEN4_DISK_BYTES")?.parse()?;
    let approved = TextSnapshotIds {
        original: Q8.original,
        weights: &weights,
    };
    let prepared = Prepared::from_cache(
        alias,
        CacheOptions::new(Some(root.into()), disk),
        approved,
        512 << 10,
        LoadOptions {
            text: config,
            ..Default::default()
        },
        cancel,
    )?;
    let native = &prepared.model.tokens.native;
    assert_eq!(native.snapshot_ids(), Some(approved));
    Ok(prepared)
}

#[test]
#[ignore = "approved split GGUF, original text assets and Haswell FP32 logits"]
fn ggml_windowed_replay() -> TestResult {
    use std::io::Read;
    use zerogravity_core::numerics::greedy_finite;

    let ids = std::env::var("ZG_LLAMA_PROMPT_IDS")?
        .split(',')
        .map(str::parse::<u32>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut reference =
        std::fs::File::open(std::env::var_os("ZG_LLAMA_LOGITS").ok_or("missing logits")?)?;
    const WIDTH: usize = 248_320;
    const BYTES: usize = WIDTH * size_of::<f32>();
    let len = usize::try_from(reference.metadata()?.len())?;
    let steps = len / BYTES;
    assert!(len.is_multiple_of(BYTES) && (2..=128).contains(&steps));
    let config = TextConfig {
        host_mib: 4096,
        active_per_worker: 1,
        max_context: ids.len() + steps,
        max_output: steps,
        ..Default::default()
    };
    let cancel = AtomicBool::new(false);
    let alias = "ggml-replay";
    let host = ServingHost::new(config.host_mib)?;
    crate::cpu::runtime::admit_global_rayon(&host.transfer_admission(alias, "global-rayon")?)?;
    let baseline = host.budget_snapshot().unwrap().reserved_bytes;
    let prepared = windowed_model(alias, config, &cancel)?;
    {
        let model = prepared.model.tokens.native.model();
        let retained = model.retain_cpu_projections(config.max_context, &cancel)?;
        let _scratch = model.source().reserve_workspace(BYTES)?;
        let mut raw = vec![0; BYTES];
        let mut session = model.ggml_session(config.max_context, &cancel)?;
        let rows = GgmlBatch::MICROBATCH_ROWS;
        let split = (ids.len() - 1) / rows * rows;
        for batch in ids[..split].chunks_exact(rows) {
            session.prefill_without_logits(batch, &cancel)?;
        }
        let mut generated = Vec::with_capacity(steps);
        for step in 0..steps {
            reference.read_exact(&mut raw)?;
            let input = if step == 0 {
                &ids[split..]
            } else {
                &generated[step - 1..]
            };
            let attempt = session.prepare(input, &cancel)?;
            let logits = attempt.logits().unwrap();
            assert_eq!(logits.len(), WIDTH);
            let next = greedy_finite(logits)?.0;
            generated.push(next);
            for (i, (&value, &word)) in logits.iter().zip(raw.as_chunks::<4>().0).enumerate() {
                assert_eq!(value.to_le_bytes(), word, "decision {step}, logit {i}");
            }
            let end = attempt.commit()?.frontier();
            assert_eq!(end, (ids.len() + step) as u64);
            eprintln!(
                "Haswell: all {WIDTH} logits exact at {end}, greedy={next}, retained={retained}"
            );
        }
        eprintln!(
            "Haswell text: {:?}",
            prepared.model.tokens.decode(&generated, true)?
        );
    }
    drop(prepared);
    assert_eq!(host.budget_snapshot().unwrap().reserved_bytes, baseline);
    Ok(())
}

#[test]
#[ignore = "requires an approved Qwen4 weight snapshot paired with the original text assets"]
fn windowed_native_generation() -> TestResult {
    use crate::run::{TaskTarget, TextControls, TextTask};
    let cancel = AtomicBool::new(false);
    let alias = "native-windowed";
    let config = TextConfig {
        host_mib: 4096,
        max_context: 512,
        max_output: 32,
        ..Default::default()
    };
    let host = ServingHost::new(config.host_mib)?;
    crate::cpu::runtime::admit_global_rayon(&host.transfer_admission(alias, "global-rayon")?)?;
    let reserved = || host.budget_snapshot().unwrap().reserved_bytes;
    let baseline = reserved();
    let prepared = windowed_model(alias, config, &cancel)?;
    let native = &prepared.model.tokens.native;
    let approved = native.snapshot_ids().unwrap();
    let model = native.model();
    let indexed = model.source().gguf_architecture().is_none();
    assert_eq!(
        model.source().verified_shard_index_sha256() != approved.weights,
        indexed
    );
    let details = prepared.model.describe()?;
    let artifact = details.artifact.unwrap();
    assert_eq!(artifact.family, "qwen4");
    assert_eq!(artifact.cache_snapshot.as_deref(), Some(approved.weights));
    assert_eq!(
        artifact.format,
        if indexed {
            ArtifactFormat::Safetensors
        } else {
            ArtifactFormat::Gguf
        }
    );
    assert_eq!(
        details.execution.unwrap().selected.provider,
        ProviderKind::Cpu
    );
    assert_eq!(
        details.layer_placement,
        LayerPlacement::single(model.config().layer_types.len(), LayerDevice::HostCpu)
    );
    assert_eq!(details.prefix_sharing, Some(false));
    if indexed {
        assert!(model.ggml_session(config.max_context, &cancel).is_err());
    } else {
        let mut encodings = BTreeMap::new();
        for name in model.source().tensor_names() {
            let kind = model.source().tensor_info(name)?.kind;
            *encodings.entry(format!("{kind:?}")).or_insert(0usize) += 1;
        }
        eprintln!("GGUF encodings: {encodings:?}");
    }
    let prompt = "The capital of France is";
    let ids = native.encode("The capital of France is Paris. The capital of Italy is")?;
    let tokens = ids.ids();
    let n = tokens.len() as u64;
    assert!(n > 9); // longest PLE delay
    eprintln!(
        "{} prepared; {} bytes reserved",
        approved.weights,
        reserved()
    );
    let admitted = reserved();
    let remaining = host.budget_snapshot().unwrap().remaining_bytes;
    let pressure = host.admit(
        alias,
        "session-pressure",
        AllocationClass::Scratch,
        remaining - (1 << 20),
    )?;
    assert!(model.session(config.max_context, &cancel).is_err());
    drop(pressure);
    assert_eq!(reserved(), admitted);
    {
        let _saved = model
            .source()
            .reserve_workspace(248320 * size_of::<f32>())?;
        let mut session = model.session(config.max_context, &cancel)?;
        session.prefill_without_logits(&tokens[..5], &cancel)?;
        let base = session.binding();
        let attempt = session.prepare(&tokens[5..], &cancel)?;
        let logits = attempt.logits().unwrap().to_vec();
        cancel.store(true, Ordering::Release);
        assert!(attempt.commit().is_err());
        assert_eq!(session.binding(), base);
        cancel.store(false, Ordering::Release);
        let equal = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), 248320);
            assert!(a.iter().all(|v| v.is_finite()));
            assert!(
                a.iter()
                    .map(|x| x.to_bits())
                    .eq(b.iter().map(|x| x.to_bits()))
            );
        };
        let retry = session.prepare(&tokens[5..], &cancel)?;
        equal(&logits, retry.logits().unwrap());
        assert_eq!(retry.commit()?.frontier(), n);
        let mut fresh = model.session(config.max_context, &cancel)?;
        let whole = fresh.prepare(tokens, &cancel)?;
        equal(&logits, whole.logits().unwrap());
        assert_eq!(whole.commit()?.frontier(), n);
        let feedback = [zerogravity_core::numerics::greedy_finite(&logits)?.0];
        let a = session.prepare(&feedback, &cancel)?;
        let b = fresh.prepare(&feedback, &cancel)?;
        equal(a.logits().unwrap(), b.logits().unwrap());
        assert_eq!(a.commit()?.frontier(), n + 1);
        assert_eq!(b.commit()?.frontier(), n + 1);
        eprintln!(
            "All {} logits matched after {n} IDs, cancelled commit, retry, fresh prefill and feedback {feedback:?}",
            logits.len()
        );
    }
    drop(ids);
    let expected = if indexed {
        " Paris.".to_owned()
    } else {
        use crate::qwen35::qwen4::Prefill;
        let input = zerogravity_core::task::TextInput::Raw(prompt.into());
        let mut direct = native.greedy(&input, 2, Prefill::Ggml, &cancel)?;
        let mut bytes = Vec::new();
        while let Some((_, text)) = direct.next_token(&cancel)? {
            bytes.extend_from_slice(text);
        }
        assert_eq!(direct.completion_tokens(), 2);
        String::from_utf8(bytes)?
    };
    let runtime = Runtime::builder().build()?;
    runtime
        .engine
        .configure_text(|| prepared.into_router(&cancel))?;
    let mut result = runtime.submit_task(TextTask {
        target: TaskTarget::Model(alias),
        input: prompt,
        controls: TextControls {
            stream: false,
            ..TextControls::new(2.try_into()?)
        },
    })?;
    match result.next()? {
        Some(ResponseEvent::Done {
            output,
            prompt_tokens: 5,
            completion_tokens: 2,
            finish_reason: "length",
            ..
        }) => {
            eprintln!("SDK completion, 5+2: {output:?}");
            assert_eq!(output, expected);
        }
        Some(ResponseEvent::Error(e)) => return Err(e.into()),
        _ => panic!("expected committed completion"),
    }
    assert!(result.next()?.is_none());
    drop(result);
    runtime.shutdown()?;
    assert_eq!(reserved(), baseline);
    Ok(())
}
