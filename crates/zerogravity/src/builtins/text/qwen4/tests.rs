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
