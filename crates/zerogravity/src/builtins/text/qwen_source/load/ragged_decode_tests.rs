//! HIP V2 decode at unequal committed positions; the oracle uses aligned cohorts,
//! not B1 decode (a different GEMM reduction). No synthesized roots or packets.
use super::*;
use crate::{
    accelerator::program::{InvocationPhase, StateSlot},
    gpu::{
        InferenceReadback, ResidentModel, ResidentOutput, ResidentTextCohortPending,
        ResidentTextCohortPreparation, ResidentTextPreparation, ResidentTextPublication,
        ResidentTextReadback, ResidentToken,
    },
    numerics::greedy_finite,
    qwen35::plan::QwenForwardInvocation,
};
use sha2::{Digest, Sha256};

const SHORT: usize = 31;
const LONG: usize = 47;
const DECODE_STEPS: usize = 2;

type Read = ResidentTextReadback<InferenceReadback>;
type Domains = BTreeMap<StateSlot, [u8; 32]>;

// Keep only per-domain digests, not C8 × steps complete host state copies.
async fn domains(
    session: &ResidentTextSession,
    frontier: usize,
    plan: &QwenForwardPlan,
) -> Domains {
    assert_eq!(session.binding().frontier(), frontier as u64);
    let state = session.snapshot().unwrap().read_domains().await.unwrap();
    let mut hashes = Domains::new();
    let geometry = plan.model_profile();
    let mut counts = [0; 3];
    for (slot, words) in state.iter() {
        let (kind, len) = match slot {
            StateSlot::Kv(_) => (0, 2 * geometry.kv_width() * frontier),
            StateSlot::Conv(_) => (1, 4 * geometry.conv_channels()),
            StateSlot::Recurrent(_) => (2, geometry.recurrent_width() * 128),
        };
        counts[kind] += 1;
        assert_eq!(words.len(), len, "{slot:?} at {frontier}");
        assert!(
            words.iter().any(|&v| v != 0.0),
            "zero {slot:?} at {frontier}"
        );
        // SAFETY: an initialized contiguous f32 slice has no padding. This byte
        // view is borrowed only while hashing; both sides run on the same host.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                words.as_ptr().cast::<u8>(),
                std::mem::size_of_val(&words[..]),
            )
        };
        assert!(hashes.insert(*slot, Sha256::digest(bytes).into()).is_none());
    }
    let full = geometry.layer_count() / 4;
    assert_eq!(counts, [full, full * 3, full * 3]);
    hashes
}

struct Reference {
    logits: Vec<u32>,
    greedy: (u32, u32),
    domains: Domains,
}

fn selected(read: &Read, compact: bool) -> (u32, u32) {
    if compact {
        assert!(read.logits.is_empty());
        assert_eq!(read.bytes, 12);
        let packet = read.device_token.as_ref().unwrap();
        (packet.id, packet.max_bits)
    } else {
        assert!(read.device_token.is_none());
        assert_eq!(read.logits.len(), 248_320);
        let (id, max) = greedy_finite(&read.logits).unwrap();
        (id, max.to_bits())
    }
}

async fn prefill(
    session: &mut ResidentTextSession,
    call: &QwenForwardInvocation,
    compact: bool,
) -> Read {
    let input = call.bound_invocation();
    let pending = if compact {
        session
            .prepare_greedy(input, InvocationPhase::Prefill, None)
            .await
    } else {
        session
            .prepare(
                input,
                InvocationPhase::Prefill,
                ResidentOutput::Logits,
                None,
            )
            .await
    };
    let ResidentTextPreparation::Ready(pending) = pending.unwrap() else {
        panic!("prefill refused")
    };
    let ResidentTextPublication::Committed(read) = session.commit(pending).unwrap() else {
        panic!("prefill discarded")
    };
    read
}

async fn decode(
    model: &Arc<ResidentTextModel>,
    sessions: &[ResidentTextSession],
    calls: &[QwenForwardInvocation],
    packets: Option<&[&ResidentToken]>,
) -> crate::Result<ResidentTextCohortPending> {
    let rows = sessions
        .iter()
        .zip(calls)
        .map(|(s, c)| (s, c.bound_invocation()))
        .collect::<Vec<_>>();
    let result = if let Some(packets) = packets {
        let rows = rows
            .iter()
            .zip(packets)
            .map(|(&(s, c), &p)| (s, c, p))
            .collect::<Vec<_>>();
        model.prepare_greedy_decode_cohort_admitted(&rows).await?
    } else {
        model.prepare_decode_cohort_admitted(&rows).await?
    };
    let ResidentTextCohortPreparation::Ready(pending) = result else {
        panic!("decode capacity refused")
    };
    assert!(pending.fused_dispatches() > 0);
    assert_eq!(pending.native_greedy_dispatches() > 0, packets.is_some());
    Ok(pending)
}

async fn check_singleton(model: &Arc<ResidentTextModel>, plan: &QwenForwardPlan, prompt: &[u32]) {
    let mut reference = Vec::<Reference>::new();
    let mut digest = Sha256::new();
    for compact in [false, true] {
        let mut session = model.session().await.unwrap();
        // A new (possibly recycled) private root is published only after its clear.
        assert_eq!(session.binding().frontier(), 0);
        let initial = session.snapshot().unwrap().read_domains().await.unwrap();
        assert_eq!(initial.len(), plan.model_profile().state_domains());
        for (slot, words) in initial.iter() {
            assert!(words.iter().all(|word| word.to_bits() == 0), "{slot:?}");
        }
        drop(initial);
        let call = plan
            .bind_invocation(InvocationPhase::Prefill, 0, Arc::from(prompt), true)
            .unwrap();
        let mut read = prefill(&mut session, &call, compact).await;
        for step in 0..=DECODE_STEPS {
            let frontier = prompt.len() + step;
            let state = domains(&session, frontier, plan).await;
            let greedy = selected(&read, compact);
            if compact {
                assert_eq!(greedy, reference[step].greedy);
                assert_eq!(state, reference[step].domains);
            } else {
                for word in &read.logits {
                    digest.update(word.to_bits().to_le_bytes());
                }
                for domain in state.values() {
                    digest.update(domain);
                }
                digest.update(greedy.0.to_le_bytes());
                digest.update(greedy.1.to_le_bytes());
                reference.push(Reference {
                    logits: Vec::new(),
                    greedy,
                    domains: state,
                });
            }
            if step == DECODE_STEPS {
                break;
            }
            let call = plan
                .bind_invocation(
                    InvocationPhase::Decode,
                    frontier,
                    Arc::from([greedy.0]),
                    true,
                )
                .unwrap();
            let before = session.binding();
            for withheld in [true, false] {
                if withheld && (!compact || step != 0) {
                    continue;
                }
                let pending = if compact {
                    session
                        .prepare_greedy_device_token(
                            call.bound_invocation(),
                            InvocationPhase::Decode,
                            read.device_token.as_ref().unwrap(),
                            None,
                        )
                        .await
                } else {
                    session
                        .prepare(
                            call.bound_invocation(),
                            InvocationPhase::Decode,
                            ResidentOutput::Logits,
                            None,
                        )
                        .await
                }
                .unwrap();
                let ResidentTextPreparation::Ready(pending) = pending else {
                    panic!("singleton decode refused")
                };
                assert_eq!(session.binding(), before);
                if withheld {
                    drop(pending);
                    assert_eq!(session.binding(), before);
                    assert_eq!(
                        domains(&session, frontier, plan).await,
                        reference[step].domains
                    );
                } else {
                    let ResidentTextPublication::Committed(next) = session.commit(pending).unwrap()
                    else {
                        panic!("singleton decode discarded")
                    };
                    read = next;
                }
            }
        }
    }
    eprintln!(
        "HIP_SINGLETON_DECODE_PASS full_and_packet=true withheld=true state_logits={:x}",
        digest.finalize()
    );
}

async fn check_width(
    model: &Arc<ResidentTextModel>,
    plan: &QwenForwardPlan,
    prompts: &[Vec<u32>],
    width: usize,
) {
    let true_length = |row: usize| [SHORT, LONG][row % 2];
    let mut reference: Vec<Vec<Reference>> = (0..width).map(|_| Vec::new()).collect();
    // Aligned controls keep each lane's history in a power-of-two group.
    // Remove trailing peers only for the independent mixed-frontier runs;
    // compare every surviving state and logit against the original width.
    for (aligned, compact) in [
        (Some(SHORT), false),
        (Some(LONG), false),
        (None, false),
        (None, true),
    ] {
        let mut sessions = Vec::new();
        let mut reads = Vec::new();
        let length = |row| aligned.unwrap_or_else(|| true_length(row));
        let peers = if aligned.is_some() {
            prompts.len()
        } else {
            width
        };
        for (row, prompt) in prompts[..peers].iter().enumerate() {
            let mut session = model.session().await.unwrap();
            let call = plan
                .bind_invocation(
                    InvocationPhase::Prefill,
                    0,
                    Arc::from(&prompt[..length(row)]),
                    true,
                )
                .unwrap();
            reads.push(prefill(&mut session, &call, compact).await);
            sessions.push(session);
        }
        let roots = |rows: &[ResidentTextSession]| {
            rows.iter()
                .map(ResidentTextSession::binding)
                .collect::<Vec<_>>()
        };
        for step in 0..=DECODE_STEPS {
            assert_eq!(reads.len(), peers);
            let mut calls = Vec::new();
            for (row, (session, read)) in sessions.iter().zip(&reads).enumerate() {
                let frontier = length(row) + step;
                assert_eq!(session.binding().frontier(), frontier as u64);
                let greedy = selected(read, compact);
                if step < DECODE_STEPS {
                    calls.push(
                        plan.bind_invocation(
                            InvocationPhase::Decode,
                            frontier,
                            Arc::from([greedy.0]),
                            true,
                        )
                        .unwrap(),
                    );
                }
                if row >= width || length(row) != true_length(row) {
                    continue;
                } // aligned filler peer
                let state = domains(session, frontier, plan).await;
                if aligned.is_some() {
                    assert_eq!(reference[row].len(), step);
                    reference[row].push(Reference {
                        logits: read.logits.iter().map(|v| v.to_bits()).collect(),
                        greedy,
                        domains: state,
                    });
                } else {
                    let expected = &reference[row][step];
                    let label = format!("C{width} row {row} frontier {frontier} compact={compact}");
                    assert_eq!(expected.greedy, greedy, "{label} id/max bits");
                    if !compact {
                        assert_eq!(read.logits.len(), expected.logits.len());
                        if let Some(i) = read
                            .logits
                            .iter()
                            .zip(&expected.logits)
                            .position(|(a, b)| a.to_bits() != *b)
                        {
                            panic!(
                                "{label} logit {i}: {:08x} != {:08x}",
                                read.logits[i].to_bits(),
                                expected.logits[i]
                            );
                        }
                    }
                    assert_eq!(state, expected.domains, "{label} state");
                }
            }
            if step == DECODE_STEPS {
                break;
            }
            let before = roots(&sessions);
            // Like serving, retain only the committed feedback packet after
            // observing the complete readback; the next flight gets its own
            // independently admitted reader scope.
            let feedback = compact.then(|| {
                reads
                    .iter()
                    .map(|r| r.device_token.as_ref().unwrap().clone())
                    .collect::<Vec<_>>()
            });
            reads.clear();
            let packets = feedback
                .as_ref()
                .map(|tokens| tokens.iter().collect::<Vec<_>>());
            if let Some(packets) = packets.as_deref().filter(|_| step == 0) {
                let last = width - 1;
                let mut foreign = packets.to_vec();
                foreign[last] = packets[0];
                // Match even the foreign packet's ID at the last lane's *true*
                // base; this is a producer-root error, not a token-ID mismatch.
                let mut bad_calls = calls.clone();
                bad_calls[last] = plan
                    .bind_invocation(
                        InvocationPhase::Decode,
                        length(last),
                        Arc::from([foreign[last].id]),
                        true,
                    )
                    .unwrap();
                assert!(
                    decode(model, &sessions, &bad_calls, Some(&foreign))
                        .await
                        .is_err()
                );
                assert_eq!(roots(&sessions), before);

                let private = decode(model, &sessions, &calls, Some(packets))
                    .await
                    .unwrap();
                assert_eq!(roots(&sessions), before);
                if width >= 4 {
                    let mut wrong = sessions.iter_mut().collect::<Vec<_>>();
                    wrong.swap(last - 1, last); // valid leading sessions must not publish
                    assert!(private.commit(&mut wrong).is_err());
                } else {
                    drop(private);
                }
                assert_eq!(roots(&sessions), before);
                for (row, s) in sessions.iter().enumerate() {
                    assert_eq!(
                        domains(s, length(row), plan).await,
                        reference[row][step].domains,
                        "C{width} row {row} withheld"
                    );
                }
            }
            let pending = decode(model, &sessions, &calls, packets.as_deref())
                .await
                .unwrap();
            reads = pending
                .commit(&mut sessions.iter_mut().collect::<Vec<_>>())
                .unwrap();
            for (s, old) in sessions.iter().zip(before) {
                let now = s.binding();
                assert_eq!(
                    (now.session(), now.session_epoch(), now.source()),
                    (old.session(), old.session_epoch(), old.source())
                );
                assert_eq!(
                    (now.root(), now.frontier()),
                    (old.root() + 1, old.frontier() + 1)
                );
            }
        }
    }
    eprintln!(
        "HIP_RAGGED_DECODE_PASS width={width} prefixes={SHORT}/{LONG} decode_steps={DECODE_STEPS} full_and_packet=true"
    );
}

#[test]
#[ignore = "approved original source, native HIP V2, isolated process"]
fn native_hip_ragged_decode_matches_aligned_peers() {
    if let Some(worker) = std::env::var_os("ZG_RTC_TEST_WORKER") {
        crate::gpu::register_hiprtc_worker(std::path::Path::new(&worker)).unwrap();
    }
    let max_width =
        std::env::var("ZG_QWEN_HIP_COHORT_WIDTH").map_or(8, |s| s.parse::<usize>().unwrap());
    let max_sessions = std::env::var("ZG_QWEN_HIP_BENCH_ACTIVE")
        .map_or(max_width, |s| s.parse::<usize>().unwrap());
    assert!(zerogravity_core::provider::is_cohort_width(max_width) && max_width <= max_sessions);
    let arbiter = ResourceArbiter::process_shared();
    let resource = PhysicalDeviceKey::new("host", "system-ram").unwrap();
    arbiter
        .register_matching(resource.clone(), 16 * 1024 * 1024 * 1024)
        .unwrap();
    let admission = TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("source-feedback", "differential").unwrap(),
    };
    let host = ServingHost::from_process_admission(&admission).unwrap();
    let _bootstrap = crate::tokenize_admission::approve_arbiter(&admission, "bootstrap").unwrap();
    let parts = open_source(
        "source-feedback",
        CacheOptions::new(
            std::env::var_os("ZG_QWEN_CACHE_ROOT").map(Into::into),
            96 * 1024 * 1024 * 1024,
        ),
        select_snapshot(&std::env::var("ZG_QWEN_SOURCE_SNAPSHOT").expect("approved snapshot"))
            .unwrap(),
        512,
        &host,
        NumericalContract::HipRocBlasBf16MixedV2,
    )
    .unwrap();
    let plan = &parts.source.plan;
    let prompts: Vec<_> = (1..=8).map(|digit| {
        let prompt = format!("<|im_start|>user\nContinue this list of integers, separated by commas, for many more terms: {digit}, 2, 3, 4, 5, 6, 7, 8,<|im_end|>\n<|im_start|>assistant\n");
        let ids = parts.tokenizer.prompt_tokens(&prompt, false).unwrap();
        assert_eq!(ids.len(), LONG);
        ids
    }).collect();
    assert_eq!(
        prompts
            .iter()
            .map(|v| &v[..SHORT])
            .collect::<std::collections::HashSet<_>>()
            .len(),
        8
    );
    let budget = std::env::var("ZG_QWEN_HIP_TOTAL_DEVICE_BYTES").map_or_else(
        |_| crate::gpu::HipSourceBudget::default(),
        |s| crate::gpu::HipSourceBudget::new(s.parse().unwrap()).unwrap(),
    );
    let model = block_on(
        ResidentModel::load_hip_forward_source_with_budget_and_cohort(
            Device::Hip(Default::default()),
            plan.source().clone(),
            parts.source.clone(),
            plan.plan().clone(),
            max_sessions,
            max_width,
            budget,
            None,
        ),
    )
    .unwrap();
    eprintln!(
        "HIP_WIDE_ADMISSION {}",
        serde_json::to_string(model.admission()).unwrap()
    );
    let checked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        block_on(async {
            if max_width <= 8 {
                check_singleton(&model, plan, &prompts[0]).await;
                for width in 2..=max_width {
                    check_width(&model, plan, &prompts[..width.next_power_of_two()], width).await;
                }
            } else {
                // Same real model, tokens and numerical oracle. Independent
                // roots remain distinct even when some prompts repeat.
                let rows = prompts
                    .iter()
                    .cycle()
                    .take(max_width)
                    .cloned()
                    .collect::<Vec<_>>();
                check_width(&model, plan, &rows, max_width).await;
            }
        })
    }));
    let closed = block_on(model.shutdown());
    if let Err(failure) = checked {
        eprintln!("ragged decode shutdown after failure: {closed:?}");
        std::panic::resume_unwind(failure);
    }
    closed.unwrap();
}

#[test]
#[ignore = "approved original 2B source, native HIP, actual 64K context capacity/continuation differential"]
fn native_hip_context_crosses_32k_with_exact_state() {
    use zerogravity_core::provider::ResidentStatePolicy;
    if let Some(worker) = std::env::var_os("ZG_RTC_TEST_WORKER") {
        crate::gpu::register_hiprtc_worker(std::path::Path::new(&worker)).unwrap();
    }
    let snapshot = std::env::var("ZG_QWEN_SOURCE_SNAPSHOT").unwrap();
    let root = std::env::var_os("ZG_QWEN_CACHE_ROOT").map(std::path::PathBuf::from);
    let arbiter = ResourceArbiter::process_shared();
    let resource = PhysicalDeviceKey::new("host", "system-ram").unwrap();
    let extended = std::env::var_os("ZG_LONG_CONTEXT_EXTENDED").is_some();
    let capacity = if extended { 81_920 } else { 65_536 };
    let boundary = if extended { 65_536 } else { 32_768 };
    let compare_storage = extended || std::env::var_os("ZG_LONG_CONTEXT_COMPARE_STORAGE").is_some();
    // The caller explicitly prices the larger contiguous reference. This
    // changes only this test process's reservation envelope.
    let host_bytes = if compare_storage { 20 } else { 16 } * 1024 * 1024 * 1024;
    arbiter
        .register_matching(resource.clone(), host_bytes)
        .unwrap();
    let admission = TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("source-long-context", "differential").unwrap(),
    };
    let host = ServingHost::from_process_admission(&admission).unwrap();
    let _bootstrap = crate::tokenize_admission::approve_arbiter(&admission, "bootstrap").unwrap();
    let parts = open_source(
        "source-long-context",
        CacheOptions::new(root, 96 * 1024 * 1024 * 1024),
        select_snapshot(&snapshot).unwrap(),
        capacity,
        &host,
        NumericalContract::HipRocBlasBf16MixedV2,
    )
    .unwrap();
    let plan = &parts.source.plan;
    let prompt = std::fs::read_to_string(std::env::var("ZG_LONG_CONTEXT_PROMPT").unwrap()).unwrap();
    let ids = parts.tokenizer.prompt_tokens(&prompt, false).unwrap();
    assert!(ids.len() >= 61_000);
    // The storage differential reaches an actual prepared long prompt,
    // including the final partial region, rather than just crossing 32K.
    let end = if compare_storage {
        ids.len()
    } else {
        boundary + 17
    };
    assert!(end + 1 < capacity);
    assert!(end > boundary);
    let budget = crate::gpu::HipSourceBudget::new(24 * 1024 * 1024 * 1024).unwrap();
    let old_plan = plan.source_seal().build_plan(boundary).unwrap();
    let mut reference = None;
    let mut continuation = None;
    let paged = ResidentStatePolicy::Paged {
        page_tokens: 128,
        max_append_tokens: 64,
    };
    let cases = if compare_storage {
        [(plan, ResidentStatePolicy::Contiguous), (plan, paged)]
    } else {
        [(&old_plan, paged), (plan, paged)]
    };
    for (index, (plan, policy)) in cases.into_iter().enumerate() {
        let expanded = plan.context_capacity_tokens() > boundary;
        let model = block_on(
            ResidentModel::admit_hip_forward_source_with_state_policy(
                Device::Hip(Default::default()),
                plan.source().clone(),
                plan.plan().clone(),
                1,
                0,
                budget,
                policy,
                None,
            )
            .unwrap()
            .prepare(parts.source.clone(), None),
        )
        .unwrap();
        eprintln!(
            "HIP_LONG_CONTEXT_ADMISSION {}",
            serde_json::to_string(model.admission()).unwrap()
        );
        let checked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            block_on(async {
                let mut session = model.session().await.unwrap();
                for base in (0..boundary).step_by(64) {
                    let call = plan
                        .bind_invocation(
                            InvocationPhase::Prefill,
                            base,
                            Arc::from(&ids[base..base + 64]),
                            false,
                        )
                        .unwrap();
                    let ResidentTextPreparation::Ready(pending) = session
                        .prepare(
                            call.bound_invocation(),
                            InvocationPhase::Prefill,
                            ResidentOutput::StateOnly,
                            None,
                        )
                        .await
                        .unwrap()
                    else {
                        panic!("long prefill refused")
                    };
                    let ResidentTextPublication::Committed(read) = session.commit(pending).unwrap()
                    else {
                        panic!("long prefill discarded")
                    };
                    assert_eq!(read.state_only_steps, 1);
                }
                let state = domains(&session, boundary, plan).await;
                if index == 0 {
                    reference = Some(state);
                } else {
                    assert_eq!(&state, reference.as_ref().unwrap());
                }
                if !expanded {
                    return;
                }
                let mut base = boundary;
                let read = loop {
                    let rows = (end - base).min(64);
                    let terminal = base + rows == end;
                    let call = plan
                        .bind_invocation(
                            InvocationPhase::Prefill,
                            base,
                            Arc::from(&ids[base..base + rows]),
                            terminal,
                        )
                        .unwrap();
                    if terminal {
                        break prefill(&mut session, &call, false).await;
                    }
                    let ResidentTextPreparation::Ready(pending) = session
                        .prepare(
                            call.bound_invocation(),
                            InvocationPhase::Prefill,
                            ResidentOutput::StateOnly,
                            None,
                        )
                        .await
                        .unwrap()
                    else {
                        panic!("long prefill refused")
                    };
                    let ResidentTextPublication::Committed(read) = session.commit(pending).unwrap()
                    else {
                        panic!("long prefill discarded")
                    };
                    assert_eq!(read.state_only_steps, 1);
                    base += rows;
                };
                let state = domains(&session, end, plan).await;
                let terminal_bits = read.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                let (id, _) = selected(&read, false);
                drop(read);
                let call = plan
                    .bind_invocation(InvocationPhase::Decode, end, Arc::from([id]), true)
                    .unwrap();
                let before = session.binding();
                let ResidentTextPreparation::Ready(withheld) = session
                    .prepare(
                        call.bound_invocation(),
                        InvocationPhase::Decode,
                        ResidentOutput::Logits,
                        None,
                    )
                    .await
                    .unwrap()
                else {
                    panic!("long withheld decode refused")
                };
                let expected = withheld
                    .readback()
                    .logits
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>();
                drop(withheld);
                assert_eq!(session.binding(), before);
                assert_eq!(domains(&session, end, plan).await, state);
                let ResidentTextPreparation::Ready(pending) = session
                    .prepare(
                        call.bound_invocation(),
                        InvocationPhase::Decode,
                        ResidentOutput::Logits,
                        None,
                    )
                    .await
                    .unwrap()
                else {
                    panic!("long decode refused")
                };
                let ResidentTextPublication::Committed(read) = session.commit(pending).unwrap()
                else {
                    panic!("long decode discarded")
                };
                let actual = read.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(actual, expected);
                let next_state = domains(&session, end + 1, plan).await;
                if compare_storage {
                    let witness = (state, terminal_bits, next_state, actual);
                    if index == 0 {
                        continuation = Some(witness);
                    } else {
                        assert_eq!(&witness, continuation.as_ref().unwrap());
                    }
                }
                drop(read);
                drop(session);
                eprintln!(
                    "HIP_LONG_CONTEXT_STATE_PASS expanded={expanded} policy={policy:?} context={capacity} frontiers={boundary},{end},{} domains={} withheld=true",
                    end + 1,
                    plan.model_profile().state_domains()
                );
            })
        }));
        let closed = block_on(model.shutdown());
        if let Err(failure) = checked {
            eprintln!("long context shutdown after failure: {closed:?}");
            std::panic::resume_unwind(failure);
        }
        closed.unwrap();
    }
}

#[test]
#[ignore = "approved original 0.8B source, same R64 C8 storage differential"]
fn small_model_paged_cohort_matches_contiguous() {
    paged_cohort_matches_contiguous(
        18432,
        1024,
        24,
        8177,
        [4096, 8128],
        "ZG_SMALL_MODEL_PROMPTS",
    );
}

#[test]
#[ignore = "approved original 27B source, same R64 C8 storage differential"]
fn large_model_paged_cohort_matches_contiguous() {
    paged_cohort_matches_contiguous(2560, 5120, 75, 2001, [1024, 1984], "ZG_LARGE_MODEL_PROMPTS");
}

fn paged_cohort_matches_contiguous(
    context: usize,
    hidden: usize,
    device_gib: u64,
    end: usize,
    checkpoints: [usize; 2],
    prompts_env: &str,
) {
    use zerogravity_core::provider::ResidentStatePolicy;
    if let Some(worker) = std::env::var_os("ZG_RTC_TEST_WORKER") {
        crate::gpu::register_hiprtc_worker(std::path::Path::new(&worker)).unwrap();
    }
    let arbiter = ResourceArbiter::process_shared();
    let resource = PhysicalDeviceKey::new("host", "system-ram").unwrap();
    arbiter
        .register_matching(resource.clone(), 16 * 1024 * 1024 * 1024)
        .unwrap();
    let admission = TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("paged-cohort-differential", "differential").unwrap(),
    };
    let host = ServingHost::from_process_admission(&admission).unwrap();
    let _bootstrap = crate::tokenize_admission::approve_arbiter(&admission, "bootstrap").unwrap();
    let snapshot = std::env::var("ZG_QWEN_SOURCE_SNAPSHOT").unwrap();
    let parts = open_source(
        "paged-cohort-differential",
        CacheOptions::new(
            std::env::var_os("ZG_QWEN_CACHE_ROOT").map(Into::into),
            96 * 1024 * 1024 * 1024,
        ),
        select_snapshot(&snapshot).unwrap(),
        context,
        &host,
        NumericalContract::HipRocBlasBf16MixedV2,
    )
    .unwrap();
    let plan = &parts.source.plan;
    assert_eq!(plan.max_chunk_rows(), 64);
    assert_eq!(plan.model_profile().hidden_size(), hidden);
    let corpus: serde_json::Value =
        serde_json::from_slice(&std::fs::read(std::env::var(prompts_env).unwrap()).unwrap())
            .unwrap();
    let tokens = corpus["requests"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            parts
                .tokenizer
                .prompt_tokens(r["prompt"].as_str().unwrap(), false)
                .unwrap()
        })
        .collect::<Vec<_>>();
    assert_eq!(tokens.len(), 8);
    assert!(tokens.iter().all(|ids| ids.len() >= end));
    let budget = crate::gpu::HipSourceBudget::new(device_gib * 1024 * 1024 * 1024).unwrap();
    let mut reference = BTreeMap::<(usize, usize), (Domains, Vec<u32>, Option<(u32, u32)>)>::new();
    for policy in [
        ResidentStatePolicy::Contiguous,
        ResidentStatePolicy::Paged {
            page_tokens: 128,
            max_append_tokens: 64,
        },
    ] {
        let paged = matches!(policy, ResidentStatePolicy::Paged { .. });
        let model = block_on(
            ResidentModel::admit_hip_forward_source_with_state_policy(
                Device::Hip(Default::default()),
                plan.source().clone(),
                plan.plan().clone(),
                8,
                8,
                budget,
                policy,
                None,
            )
            .unwrap()
            .prepare(parts.source.clone(), None),
        )
        .unwrap();
        eprintln!(
            "PAGED_COHORT_ADMISSION {policy:?} {}",
            serde_json::to_string(model.admission()).unwrap()
        );
        let checked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            block_on(async {
                let mut sessions = Vec::new();
                for _ in 0..8 {
                    sessions.push(model.session().await.unwrap());
                }
                let mut feedback = Vec::new();
                let mut base = 0;
                let started = std::time::Instant::now();
                while base < end {
                    let rows = (end - base).min(64);
                    let emit = base + rows == end;
                    let calls = tokens
                        .iter()
                        .map(|ids| {
                            plan.bind_invocation(
                                InvocationPhase::Prefill,
                                base,
                                Arc::from(&ids[base..base + rows]),
                                emit,
                            )
                            .unwrap()
                        })
                        .collect::<Vec<_>>();
                    let inputs = sessions
                        .iter()
                        .zip(&calls)
                        .map(|(s, c)| (s, c.bound_invocation()))
                        .collect::<Vec<_>>();
                    if emit {
                        let before = sessions.iter().map(|s| s.binding()).collect::<Vec<_>>();
                        let ResidentTextCohortPreparation::Ready(discard) = model
                            .prepare_prefill_cohort_admitted(&inputs)
                            .await
                            .unwrap()
                        else {
                            panic!("withheld cohort refused")
                        };
                        drop(discard);
                        assert_eq!(
                            sessions.iter().map(|s| s.binding()).collect::<Vec<_>>(),
                            before
                        );
                    }
                    let ResidentTextCohortPreparation::Ready(pending) = model
                        .prepare_prefill_cohort_admitted(&inputs)
                        .await
                        .unwrap()
                    else {
                        panic!("prefill cohort refused")
                    };
                    assert!(pending.fused_dispatches() > 0);
                    let reads = pending
                        .commit(&mut sessions.iter_mut().collect::<Vec<_>>())
                        .unwrap();
                    base += rows;
                    if !emit && !checkpoints.contains(&base) {
                        continue;
                    }
                    for (lane, (session, read)) in sessions.iter().zip(&reads).enumerate() {
                        assert_eq!(read.logit_steps, usize::from(emit));
                        assert_eq!(read.state_only_steps, usize::from(!emit));
                        let state = domains(session, base, plan).await;
                        let chosen = emit.then(|| selected(read, read.device_token.is_some()));
                        if let Some((id, _)) = chosen {
                            feedback.push(id);
                        }
                        let witness = (
                            state,
                            read.logits.iter().map(|v| v.to_bits()).collect(),
                            chosen,
                        );
                        if paged {
                            assert_eq!(
                                &witness,
                                &reference[&(base, lane)],
                                "lane={lane} frontier={base}"
                            );
                        } else {
                            assert!(reference.insert((base, lane), witness).is_none());
                        }
                    }
                    eprintln!("PAGED_COHORT_STATE paged={paged} frontier={base}");
                }
                let calls = feedback
                    .iter()
                    .map(|&id| {
                        plan.bind_invocation(InvocationPhase::Decode, end, Arc::from([id]), true)
                            .unwrap()
                    })
                    .collect::<Vec<_>>();
                let before = sessions.iter().map(|s| s.binding()).collect::<Vec<_>>();
                drop(decode(&model, &sessions, &calls, None).await.unwrap());
                assert_eq!(
                    sessions.iter().map(|s| s.binding()).collect::<Vec<_>>(),
                    before
                );
                for (lane, session) in sessions.iter().enumerate() {
                    assert_eq!(domains(session, end, plan).await, reference[&(end, lane)].0);
                }
                let reads = decode(&model, &sessions, &calls, None)
                    .await
                    .unwrap()
                    .commit(&mut sessions.iter_mut().collect::<Vec<_>>())
                    .unwrap();
                for (lane, (session, read)) in sessions.iter().zip(&reads).enumerate() {
                    let witness = (
                        domains(session, end + 1, plan).await,
                        read.logits.iter().map(|v| v.to_bits()).collect(),
                        Some(selected(read, false)),
                    );
                    if paged {
                        assert_eq!(
                            &witness,
                            &reference[&(end + 1, lane)],
                            "following decode lane={lane}"
                        );
                    } else {
                        assert!(reference.insert((end + 1, lane), witness).is_none());
                    }
                }
                drop((reads, sessions));
                eprintln!(
                    "PAGED_COHORT_PASS paged={paged} seconds={} hidden={hidden} context={context} frontiers={checkpoints:?},{end},{} lanes=8",
                    started.elapsed().as_secs_f64(),
                    end + 1
                );
            })
        }));
        let closed = block_on(model.shutdown());
        if let Err(failure) = checked {
            eprintln!("storage differential shutdown after failure: {closed:?}");
            std::panic::resume_unwind(failure);
        }
        closed.unwrap();
    }
}

#[cfg(feature = "qwen35-hip-checkpoint-qualification")]
async fn qualify_heterogeneous_prefix_pressure(
    model: &Arc<ResidentTextModel>,
    plan: &QwenForwardPlan,
    ids: &[u32],
    cache: &mut TextPrefixCache,
    expected_suffix: &Domains,
) {
    use zerogravity_engine::state_cache::{PrefixCompatibility, PrefixSharingScope};

    async fn advance(
        session: &mut ResidentTextSession,
        plan: &QwenForwardPlan,
        history: &[u32],
        frontier: usize,
    ) -> usize {
        let first = session.binding().frontier() as usize;
        let mut base = first;
        while base < frontier {
            let end = (base + 64).min(frontier);
            let call = plan
                .bind_invocation(
                    InvocationPhase::Prefill,
                    base,
                    Arc::from(&history[base..end]),
                    false,
                )
                .unwrap();
            let ResidentTextPreparation::Ready(pending) = session
                .prepare(
                    call.bound_invocation(),
                    InvocationPhase::Prefill,
                    ResidentOutput::StateOnly,
                    None,
                )
                .await
                .unwrap()
            else {
                panic!("heterogeneous replay admission")
            };
            assert!(matches!(
                session.commit(pending).unwrap(),
                ResidentTextPublication::Committed(_)
            ));
            base = end;
        }
        assert_eq!(session.binding().frontier(), frontier as u64);
        frontier - first
    }

    async fn suffix(
        session: &mut ResidentTextSession,
        plan: &QwenForwardPlan,
        history: &[u32],
        base: usize,
    ) -> Reference {
        let call = plan
            .bind_invocation(
                InvocationPhase::Prefill,
                base,
                Arc::from(&history[base..base + 17]),
                true,
            )
            .unwrap();
        let read = prefill(session, &call, false).await;
        Reference {
            logits: read.logits.iter().map(|v| v.to_bits()).collect(),
            greedy: selected(&read, false),
            domains: domains(session, base + 17, plan).await,
        }
    }

    // All roots come from real original-source execution. Hold the original
    // physical page pool at the same capacity in both arms. The alternative
    // is a diagnostic sufficient singleton, not a production policy.
    let histories = [(&ids[144..], 127), (&ids[300..], 127), (&ids[450..], 320)];
    let independent = &ids[900..];
    for (i, (history, _)) in histories.iter().enumerate() {
        assert_ne!(history[..64], ids[..64]);
        assert_ne!(history[..64], independent[..64]);
        for (other, _) in &histories[..i] {
            assert_ne!(history[..64], other[..64]);
        }
    }
    let spans = [(127, 17)];
    for shared in [false, true] {
        let mut initial_pool = None;
        let mut active_logits = None;
        for (recompute, singleton) in [(false, false), (false, true), (true, shared)] {
            assert!(cache.is_empty());
            let bounds = cache.snapshot();
            *cache = TextPrefixCache::with_policy(
                bounds.max_entries,
                bounds.max_weight,
                if recompute {
                    crate::models::PrefixCachePolicy::Recompute
                } else {
                    crate::models::PrefixCachePolicy::Lru
                },
            )
            .unwrap();
            let mut active = model.session().await.unwrap();
            advance(&mut active, plan, ids, 127).await;
            let key = PrefixCompatibility::new(
                active.state_identity().unwrap(),
                PrefixSharingScope::fresh().unwrap(),
            );
            let retain =
                |cache: &mut TextPrefixCache, session: &ResidentTextSession, history: &[u32]| {
                    let frontier = session.binding().frontier() as usize;
                    cache
                        .insert(
                            key,
                            Arc::from(&history[..frontier]),
                            Arc::new(TextPrefixPayload::Resident(session.snapshot().unwrap())),
                            frontier,
                        )
                        .unwrap();
                };
            retain(cache, &active, ids);
            let mut references = Vec::new();
            for (index, &(history, frontier)) in histories.iter().enumerate() {
                if index == 2 && !shared {
                    let mut other = model.session().await.unwrap();
                    advance(&mut other, plan, independent, 128).await;
                    retain(cache, &other, independent);
                }
                let mut producer = model.session().await.unwrap();
                if index == 2 && shared {
                    advance(&mut producer, plan, history, 128).await;
                    retain(cache, &producer, history);
                }
                advance(&mut producer, plan, history, frontier).await;
                retain(cache, &producer, history);
                references.push(suffix(&mut producer, plan, history, frontier).await);
            }
            assert_eq!(cache.len(), 5);
            let pool = model.paged_pool_snapshot().unwrap().unwrap();
            let held = model
                .diagnostic_hold_paged_pages(
                    pool.max_pages - (pool.allocated_pages - pool.idle_pages),
                )
                .unwrap();
            let full = model.paged_pool_snapshot().unwrap().unwrap();
            assert_eq!(full.allocated_pages, full.max_pages);
            assert_eq!(full.idle_pages, 0);
            assert!(full.vector_idle_sets > 0);
            if let Some(original) = initial_pool {
                assert_eq!(full, original);
            } else {
                initial_pool = Some(full);
            }
            let call = plan
                .bind_invocation(
                    InvocationPhase::Prefill,
                    127,
                    Arc::from(&ids[127..144]),
                    true,
                )
                .unwrap();
            assert!(!model.prefix_pool_fits(&spans).unwrap());
            assert!(matches!(
                active
                    .prepare(
                        call.bound_invocation(),
                        InvocationPhase::Prefill,
                        ResidentOutput::Logits,
                        None
                    )
                    .await
                    .unwrap(),
                ResidentTextPreparation::Capacity
            ));
            let select_singleton = |cache: &TextPrefixCache| {
                let candidates = cache
                    .payloads()
                    .enumerate()
                    .map(|(i, p)| {
                        if i == 4 && Arc::strong_count(p) == 1 {
                            p.resident()
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>();
                model.prefix_pressure_victims(&candidates, &spans).unwrap()
            };
            let expected_victims = if recompute && shared {
                vec![4]
            } else {
                vec![1, 2]
            };
            assert_eq!(
                super::super::execute::resident_prefix_victims(cache, model, &spans).unwrap(),
                expected_victims
            );
            let pinned = cache.lookup(&key, &histories[2].0[..320]).unwrap();
            assert!(select_singleton(cache).is_empty());
            assert_eq!(
                super::super::execute::resident_prefix_victims(cache, model, &spans).unwrap(),
                vec![1, 2]
            );
            drop(pinned);
            let alternative = select_singleton(cache);
            assert_eq!(alternative, vec![4]);
            if singleton && !recompute {
                cache.evict_indices(&alternative).unwrap();
                assert!(model.prefix_pool_fits(&spans).unwrap());
            } else {
                assert!(super::super::execute::reclaim_prefix_slots(cache, model, &spans).unwrap());
            }
            let after = model.paged_pool_snapshot().unwrap().unwrap();
            assert_eq!(after.allocated_pages, full.allocated_pages);
            assert_eq!(after.vector_allocated_sets, full.vector_allocated_sets);
            let vectors = after.vector_idle_sets - full.vector_idle_sets;
            let pages = after.idle_pages - full.idle_pages;
            assert_eq!(vectors, if singleton { 1 } else { 2 });
            assert_eq!(pages, if singleton && !shared { 36 } else { 24 });
            assert_eq!(cache.len(), if singleton { 4 } else { 3 });
            let bytes = vectors * after.vector_set_bytes + pages * after.page_bytes;
            let read = prefill(&mut active, &call, false).await;
            let logits = read.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            if let Some(original) = &active_logits {
                assert_eq!(&logits, original);
            } else {
                active_logits = Some(logits);
            }
            assert_eq!(&domains(&active, 144, plan).await, expected_suffix);
            drop((read, active, held));

            // Probe the surviving cache without new publication/eviction.
            // Missing work is executed, with the original chunk schedule;
            // a shared surviving 128-token frontier avoids that replay.
            let mut replayed = 0;
            let mut replay_ms = 0.0;
            let mut restore_ms = 0.0;
            for (&(history, frontier), expected) in histories.iter().zip(&references) {
                let mut session = model.session().await.unwrap();
                if let Some(hit) = cache.lookup(&key, &history[..frontier]) {
                    let started = std::time::Instant::now();
                    session
                        .fork_shared_prefix(hit.payload.resident().unwrap())
                        .unwrap();
                    restore_ms += started.elapsed().as_secs_f64() * 1000.0;
                    assert_eq!(session.binding().frontier(), hit.frontier as u64);
                }
                let started = std::time::Instant::now();
                replayed += advance(&mut session, plan, history, frontier).await;
                replay_ms += started.elapsed().as_secs_f64() * 1000.0;
                let actual = suffix(&mut session, plan, history, frontier).await;
                assert_eq!(actual.logits, expected.logits);
                assert_eq!(actual.greedy, expected.greedy);
                assert_eq!(actual.domains, expected.domains);
            }
            assert_eq!(
                replayed,
                if singleton {
                    if shared { 192 } else { 320 }
                } else {
                    254
                }
            );
            cache.clear();
            let retired = model.paged_pool_snapshot().unwrap().unwrap();
            assert_eq!(retired.allocated_pages, retired.idle_pages);
            assert_eq!(retired.vector_allocated_sets, retired.vector_idle_sets);
            eprintln!(
                "HIP_PREFIX_HETEROGENEOUS_PRESSURE_PASS shared={shared} recompute={recompute} singleton={singleton} victims={} pages={pages} vectors={vectors} reusable_bytes={bytes} replayed={replayed} replay_ms={replay_ms:.3} restore_ms={restore_ms:.3} exact_logits=4 all_domains=exact pinned_refusal=true final_idle=true",
                if singleton { 1 } else { 2 },
            );
        }
    }
}

#[test]
#[ignore = "approved original HIP source; complete-domain shared prefix COW"]
fn native_hip_shared_prefix_fork_matches_replay() {
    use zerogravity_core::provider::ResidentStatePolicy;
    if let Some(worker) = std::env::var_os("ZG_RTC_TEST_WORKER") {
        crate::gpu::register_hiprtc_worker(std::path::Path::new(&worker)).unwrap();
    }
    let arbiter = ResourceArbiter::process_shared();
    let resource = PhysicalDeviceKey::new("host", "system-ram").unwrap();
    arbiter
        .register_matching(resource.clone(), 16 * 1024 * 1024 * 1024)
        .unwrap();
    let admission = TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("shared-prefix", "differential").unwrap(),
    };
    let host = ServingHost::from_process_admission(&admission).unwrap();
    let _bootstrap = crate::tokenize_admission::approve_arbiter(&admission, "bootstrap").unwrap();
    let parts = open_source(
        "shared-prefix",
        CacheOptions::new(None, 96 * 1024 * 1024 * 1024),
        select_snapshot(&std::env::var("ZG_QWEN_SOURCE_SNAPSHOT").unwrap()).unwrap(),
        512,
        &host,
        NumericalContract::HipRocBlasBf16MixedV2,
    )
    .unwrap();
    let plan = parts
        .source
        .plan
        .source_seal()
        .build_plan_with_rows(512, 64)
        .unwrap();
    // On the same authenticated source, check cold capacity fallback without
    // creating a second physical model. Keep the original eight-lane plan.
    let long = plan.source_seal().build_plan_with_rows(18432, 64).unwrap();
    let tight_gib = if long.model_profile().hidden_size() == 1024 {
        12
    } else {
        14
    };
    let state = ResidentStatePolicy::Paged {
        page_tokens: 128,
        max_append_tokens: 64,
    };
    let budget = crate::gpu::HipSourceBudget::new(tight_gib * 1024 * 1024 * 1024).unwrap();
    for max_checkpoints in [2, 8] {
        let admitted = ResidentModel::admit_hip_forward_source_with_prefix_capacity(
            Device::Hip(Default::default()),
            long.source().clone(),
            long.plan().clone(),
            8,
            8,
            budget,
            state,
            max_checkpoints,
            None,
        )
        .unwrap();
        let actual = admitted.retained_prefix_capacity().unwrap();
        assert!((2..=max_checkpoints).contains(&actual));
        assert!(
            actual < 8,
            "tight admission must not displace execution reserve"
        );
        eprintln!(
            "HIP_RETENTION_TIGHT_COLD_PASS gib={tight_gib} requested={max_checkpoints} admitted={actual}"
        );
    }
    drop(long);
    let prompts: serde_json::Value = serde_json::from_slice(
        &std::fs::read(std::env::var("ZG_SMALL_MODEL_PROMPTS").unwrap()).unwrap(),
    )
    .unwrap();
    let ids = parts
        .tokenizer
        .prompt_tokens(prompts["requests"][0]["prompt"].as_str().unwrap(), false)
        .unwrap();
    let model = block_on(
        ResidentModel::admit_hip_forward_source_with_state_policy(
            Device::Hip(Default::default()),
            plan.source().clone(),
            plan.plan().clone(),
            2,
            0,
            crate::gpu::HipSourceBudget::new(24 * 1024 * 1024 * 1024).unwrap(),
            ResidentStatePolicy::Paged {
                page_tokens: 128,
                max_append_tokens: 64,
            },
            None,
        )
        .unwrap()
        .prepare(parts.source.clone(), None),
    )
    .unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        block_on(async {
            assert!(model.supports_shared_prefix());
            async fn prefix(
                session: &mut ResidentTextSession,
                plan: &QwenForwardPlan,
                ids: &[u32],
            ) {
                for (base, tokens) in [(0, &ids[..64]), (64, &ids[64..127])] {
                    let call = plan
                        .bind_invocation(InvocationPhase::Prefill, base, Arc::from(tokens), false)
                        .unwrap();
                    let ResidentTextPreparation::Ready(pending) = session
                        .prepare(
                            call.bound_invocation(),
                            InvocationPhase::Prefill,
                            ResidentOutput::StateOnly,
                            None,
                        )
                        .await
                        .unwrap()
                    else {
                        panic!("prefix admission")
                    };
                    let ResidentTextPublication::Committed(_) = session.commit(pending).unwrap()
                    else {
                        panic!("prefix publication")
                    };
                }
            }
            let mut producer = model.session().await.unwrap();
            prefix(&mut producer, &plan, &ids).await;
            let expected = domains(&producer, 127, &plan).await;
            let cached = producer.snapshot().unwrap();
            let cached_binding = cached.binding();
            drop(producer);
            let mut fork = model.session().await.unwrap();
            let mut replay = model.session().await.unwrap();
            let fresh = fork.binding();
            assert!(fork.restore(&cached).is_err());
            fork.fork_shared_prefix(&cached).unwrap();
            assert_eq!(fork.binding().session(), fresh.session());
            assert_ne!(fork.binding().session(), cached_binding.session());
            assert_eq!(domains(&fork, 127, &plan).await, expected);
            prefix(&mut replay, &plan, &ids).await;
            // Cross the shared partial page with an independently owned suffix.
            let call = plan
                .bind_invocation(
                    InvocationPhase::Prefill,
                    127,
                    Arc::from(&ids[127..144]),
                    true,
                )
                .unwrap();
            let a = prefill(&mut fork, &call, false).await;
            let b = prefill(&mut replay, &call, false).await;
            assert_eq!(
                a.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            let expected_suffix = domains(&fork, 144, &plan).await;
            assert_eq!(expected_suffix, domains(&replay, 144, &plan).await);
            drop((a, b, replay));
            // A fresh adapter row can miss at admission and see a later
            // immutable publication at its original first-prefill boundary.
            // Reuse the same real source and independently admitted model.
            let storage = host
                .admit(
                    "shared-prefix",
                    "late-restore-cache-storage",
                    AllocationClass::RecurrentState,
                    TextPrefixCache::storage_bytes(2, 3 * 512).unwrap() as u64,
                )
                .unwrap();
            let adapter = Arc::new(Model {
                resident: Mutex::new(Some(model.clone())),
                prefix_cache: Mutex::new(Some(CachedPrefixes {
                    #[cfg(feature = "hip")]
                    ssd_store: None,
                    placement: Default::default(),
                    cache: TextPrefixCache::new(2, 2 * 512).unwrap(),
                    _storage: storage,
                })),
                prefix_retention: Default::default(),
                source: parts.source.clone(),
                tokenizer: parts.tokenizer.clone(),
                max_token_bytes: parts.max_token_bytes,
                _metadata: parts.metadata.clone(),
            });
            let sibling = super::super::execute::qualify_late_restore(
                &adapter,
                model.session().await.unwrap(),
                &cached,
                &ids[..144],
            );
            assert_eq!(domains(&sibling, 127, &plan).await, expected);
            drop(adapter);
            eprintln!(
                "HIP_PREFIX_LATE_RESTORE_PASS initial_miss=true unchanged_miss=true foreign_publication_miss=true later_hit=127 all_domains=exact retired_cache_reader=true"
            );
            drop((sibling, fork, cached));
            let pools = model.paged_pool_snapshot().unwrap().unwrap();
            assert_eq!(pools.allocated_pages, pools.idle_pages);
            assert_eq!(pools.vector_allocated_sets, pools.vector_idle_sets);

            // Deliberately hold all six real vector sets in the original
            // 512-token diagnostic model. Ordinary serving reserves active/
            // candidate credit, so don't manufacture normal serving pressure.
            use zerogravity_engine::state_cache::{PrefixCompatibility, PrefixSharingScope};
            let cache_bytes = TextPrefixCache::storage_bytes(8, 9 * 512).unwrap();
            let _storage = parts
                .source
                .plan
                .source()
                .reserve_workspace(cache_bytes)
                .unwrap();
            let mut cache = TextPrefixCache::new(8, 8 * 512).unwrap();
            let scope = PrefixSharingScope::fresh().unwrap();
            let mut active = model.session().await.unwrap();
            prefix(&mut active, &plan, &ids).await;
            let active_key = PrefixCompatibility::new(active.state_identity().unwrap(), scope);
            cache
                .insert(
                    active_key,
                    Arc::from(&ids[..127]),
                    Arc::new(TextPrefixPayload::Resident(active.snapshot().unwrap())),
                    127,
                )
                .unwrap();
            // Two independent cache-owned snapshot handles of one actual root;
            // neither alone can free its shared vector set or KV pages.
            let mut producer = model.session().await.unwrap();
            prefix(&mut producer, &plan, &ids[144..]).await;
            let shared_key = PrefixCompatibility::new(producer.state_identity().unwrap(), scope);
            let other_scope = PrefixSharingScope::fresh().unwrap();
            let second_key =
                PrefixCompatibility::new(producer.state_identity().unwrap(), other_scope);
            let history = &ids[144..271];
            cache
                .insert(
                    shared_key,
                    Arc::from(history),
                    Arc::new(TextPrefixPayload::Resident(producer.snapshot().unwrap())),
                    127,
                )
                .unwrap();
            cache
                .insert(
                    second_key,
                    Arc::from(history),
                    Arc::new(TextPrefixPayload::Resident(producer.snapshot().unwrap())),
                    127,
                )
                .unwrap();
            drop(producer);
            // Three additional independent actual committed roots.
            for base in [300, 450, 600] {
                let mut producer = model.session().await.unwrap();
                prefix(&mut producer, &plan, &ids[base..]).await;
                cache
                    .insert(
                        active_key,
                        Arc::from(&ids[base..base + 127]),
                        Arc::new(TextPrefixPayload::Resident(producer.snapshot().unwrap())),
                        127,
                    )
                    .unwrap();
            }
            let mut incoming = model.session().await.unwrap();
            let before = model.paged_pool_snapshot().unwrap().unwrap();
            assert_eq!(before.vector_allocated_sets, 6);
            assert_eq!(before.vector_idle_sets, 0);
            let spans = [(0, 64)];
            assert!(!model.prefix_pool_fits(&spans).unwrap());
            let call = plan
                .bind_invocation(InvocationPhase::Prefill, 0, Arc::from(&ids[..64]), false)
                .unwrap();
            assert!(matches!(
                incoming
                    .prepare(
                        call.bound_invocation(),
                        InvocationPhase::Prefill,
                        ResidentOutput::StateOnly,
                        None
                    )
                    .await
                    .unwrap(),
                ResidentTextPreparation::Capacity
            ));
            let hit = cache.lookup(&shared_key, history).unwrap();
            // This original snapshot reader prevents retiring the shared set,
            // even if the other cache entry were removed.
            assert_eq!(
                super::super::execute::resident_prefix_victims(&cache, &model, &spans).unwrap(),
                vec![3]
            );
            drop(hit);
            assert_eq!(
                super::super::execute::resident_prefix_victims(&cache, &model, &spans).unwrap(),
                vec![1, 2]
            );
            assert!(
                super::super::execute::reclaim_prefix_slots(&mut cache, &model, &spans).unwrap()
            );
            let after = model.paged_pool_snapshot().unwrap().unwrap();
            assert_eq!(after.vector_idle_sets, 1);
            assert_eq!(after.vector_allocated_sets, before.vector_allocated_sets);
            assert_eq!(after.allocated_pages, before.allocated_pages);
            assert!(after.idle_pages > before.idle_pages);
            assert_eq!(cache.len(), 4);
            assert!(cache.lookup(&active_key, &ids[..127]).is_some());
            assert!(cache.lookup(&shared_key, history).is_none());
            assert!(cache.lookup(&second_key, history).is_none());
            let ResidentTextPreparation::Ready(pending) = incoming
                .prepare(
                    call.bound_invocation(),
                    InvocationPhase::Prefill,
                    ResidentOutput::StateOnly,
                    None,
                )
                .await
                .unwrap()
            else {
                panic!("original pressure retry refused")
            };
            assert!(matches!(
                incoming.commit(pending).unwrap(),
                ResidentTextPublication::Committed(_)
            ));
            assert_eq!(incoming.binding().frontier(), 64);
            assert_eq!(domains(&active, 127, &plan).await, expected);
            // No available victim is necessary if another slot is not demanded.
            drop((incoming, active));
            cache.clear();
            let final_pool = model.paged_pool_snapshot().unwrap().unwrap();
            assert_eq!(final_pool.allocated_pages, final_pool.idle_pages);
            assert_eq!(
                final_pool.vector_allocated_sets,
                final_pool.vector_idle_sets
            );
            eprintln!(
                "HIP_PREFIX_PHYSICAL_PRESSURE_PASS evicted=2 pinned_skipped=true vectors_idle={}->{} pages_idle={}->{} allocated_unchanged=true retry=true exact_reader=true final_idle=true",
                before.vector_idle_sets,
                after.vector_idle_sets,
                before.idle_pages,
                after.idle_pages
            );
            // Page-only pressure with actual shared pages across distinct
            // committed frontiers. Reuse the existing finite pressure probe.
            #[cfg(feature = "qwen35-hip-checkpoint-qualification")]
            {
                let mut active = model.session().await.unwrap();
                prefix(&mut active, &plan, &ids).await;
                cache
                    .insert(
                        active_key,
                        Arc::from(&ids[..127]),
                        Arc::new(TextPrefixPayload::Resident(active.snapshot().unwrap())),
                        127,
                    )
                    .unwrap();
                let mut producer = model.session().await.unwrap();
                let history = &ids[144..];
                prefix(&mut producer, &plan, history).await;
                for base in [127, 144] {
                    let end = base + 17;
                    let call = plan
                        .bind_invocation(
                            InvocationPhase::Prefill,
                            base,
                            Arc::from(&history[base..end]),
                            true,
                        )
                        .unwrap();
                    drop(prefill(&mut producer, &call, false).await);
                    cache
                        .insert(
                            active_key,
                            Arc::from(&history[..end]),
                            Arc::new(TextPrefixPayload::Resident(producer.snapshot().unwrap())),
                            end,
                        )
                        .unwrap();
                }
                drop(producer);
                let pool = model.paged_pool_snapshot().unwrap().unwrap();
                let held = model
                    .diagnostic_hold_paged_pages(
                        pool.max_pages - (pool.allocated_pages - pool.idle_pages),
                    )
                    .unwrap();
                let full = model.paged_pool_snapshot().unwrap().unwrap();
                assert_eq!(full.allocated_pages, full.max_pages);
                assert_eq!(full.idle_pages, 0);
                assert!(full.vector_idle_sets > 0);
                let spans = [(127, 17)];
                let call = plan
                    .bind_invocation(
                        InvocationPhase::Prefill,
                        127,
                        Arc::from(&ids[127..144]),
                        true,
                    )
                    .unwrap();
                assert!(matches!(
                    active
                        .prepare(
                            call.bound_invocation(),
                            InvocationPhase::Prefill,
                            ResidentOutput::Logits,
                            None
                        )
                        .await
                        .unwrap(),
                    ResidentTextPreparation::Capacity
                ));
                // Neither branch snapshot alone supplies the 24 fresh
                // pages; the common immutable full page counts once.
                let first = cache.lookup(&active_key, &history[..144]).unwrap();
                let second = cache.lookup(&active_key, &history[..161]).unwrap();
                assert!(
                    !super::super::execute::reclaim_prefix_slots(&mut cache, &model, &spans)
                        .unwrap()
                );
                assert_eq!(cache.len(), 3);
                drop((first, second));
                assert_eq!(
                    super::super::execute::resident_prefix_victims(&cache, &model, &spans).unwrap(),
                    vec![1, 2]
                );
                assert!(
                    super::super::execute::reclaim_prefix_slots(&mut cache, &model, &spans)
                        .unwrap()
                );
                let after = model.paged_pool_snapshot().unwrap().unwrap();
                assert_eq!(after.allocated_pages, full.allocated_pages);
                assert_eq!(after.idle_pages, 36);
                assert_eq!(cache.len(), 1);
                assert!(cache.lookup(&active_key, &ids[..127]).is_some());
                drop(prefill(&mut active, &call, false).await);
                assert_eq!(domains(&active, 144, &plan).await, expected_suffix);
                drop((active, held));
                cache.clear();
                let final_pool = model.paged_pool_snapshot().unwrap().unwrap();
                assert_eq!(final_pool.allocated_pages, final_pool.idle_pages);
                assert_eq!(
                    final_pool.vector_allocated_sets,
                    final_pool.vector_idle_sets
                );
                eprintln!(
                    "HIP_PREFIX_PAGE_PRESSURE_PASS full_pages={} idle_pages=0->36 required=24 shared_unique=true pinned_refusal=true retry_exact=true final_idle=true",
                    full.max_pages
                );
                qualify_heterogeneous_prefix_pressure(
                    &model,
                    &plan,
                    &ids,
                    &mut cache,
                    &expected_suffix,
                )
                .await;
            }
        })
    }));
    let closed = block_on(model.shutdown());
    if let Err(error) = result {
        eprintln!("prefix retirement: {closed:?}");
        std::panic::resume_unwind(error);
    }
    closed.unwrap();
    eprintln!(
        "HIP_SHARED_PREFIX_COW_PASS prefix=127 suffix=17 all_domains=exact logits=exact independent_root=true retirement=true"
    );
}

#[test]
#[ignore = "approved original HIP source; scoped concurrent prefix ownership and eviction"]
fn native_hip_scoped_prefix_pressure() {
    qualify_native_hip_retention(
        crate::models::PrefixRetention::default(),
        Default::default(),
    );
}

#[test]
#[ignore = "approved original HIP source; equal-budget FIFO retention control"]
fn native_hip_fifo_retention() {
    qualify_native_hip_retention(
        crate::models::PrefixRetention {
            policy: Some(crate::models::PrefixCachePolicy::Fifo),
            ..Default::default()
        },
        Default::default(),
    );
}

#[test]
#[ignore = "approved original HIP source; explicit bound and idle expiry"]
fn native_hip_bounded_expiring_retention() {
    qualify_native_hip_retention(
        crate::models::PrefixRetention {
            max_entries: Some(4),
            policy: Some(crate::models::PrefixCachePolicy::Fifo),
            idle_secs: 5,
            ..Default::default()
        },
        Default::default(),
    );
}

#[test]
#[ignore = "approved original HIP source; disabled retention preserves exact execution"]
fn native_hip_disabled_retention() {
    qualify_native_hip_retention(
        crate::models::PrefixRetention {
            max_entries: Some(0),
            ..Default::default()
        },
        Default::default(),
    );
}

#[test]
#[ignore = "original native HIP Reference64; cold producer cancellation, scope and pressure"]
fn native_hip_cold_prefix_producer_lifetimes() {
    qualify_native_hip_retention(
        crate::models::PrefixRetention {
            max_entries: Some(1),
            ..Default::default()
        },
        crate::models::ProjectionArithmetic::Reference64,
    );
}

fn qualify_native_hip_retention(
    retention: crate::models::PrefixRetention,
    arithmetic: crate::models::ProjectionArithmetic,
) {
    use std::time::{Duration, Instant};
    use zerogravity_engine::{
        router::{Request, RequestEvents, ResponseEvent, TokenMetricsRequest},
        state_cache::{PrefixCachePolicy, PrefixSharingScope},
    };
    if let Some(worker) = std::env::var_os("ZG_RTC_TEST_WORKER") {
        crate::gpu::register_hiprtc_worker(std::path::Path::new(&worker)).unwrap();
    }
    let snapshot = std::env::var("ZG_QWEN_SOURCE_SNAPSHOT").unwrap();
    let mut router = load_router(
        vec!["source".into()],
        CacheOptions::new(None, 96 * 1024 * 1024 * 1024),
        snapshot,
        QwenServingProfile {
            active: 8,
            context: 18432,
            output: 128,
            max_pending: Some(16),
            cohort_width: 8,
            prefix_retention: retention,
            projection_arithmetic: arithmetic,
        },
        SourceBackend::Hip(
            crate::gpu::HipSourceBudget::new(24 * 1024 * 1024 * 1024).unwrap(),
            NumericalContract::HipRocBlasBf16MixedV2,
        ),
        &crate::operational::Log::default(),
        None,
    )
    .unwrap();
    let corpus: serde_json::Value = serde_json::from_slice(
        &std::fs::read(std::env::var("ZG_SMALL_MODEL_PROMPTS").unwrap()).unwrap(),
    )
    .unwrap();
    let prompt = corpus["requests"][0]["prompt"].as_str().unwrap();
    let histories = corpus["requests"]
        .as_array()
        .unwrap()
        .iter()
        .map(|request| request["prompt"].as_str().unwrap())
        .collect::<Vec<_>>();
    let idle = |router: &Router| {
        let deadline = Instant::now() + Duration::from_secs(30);
        while router.active_sessions() != 0
            || router.queue_snapshot().in_progress != 0
            || router.queue_snapshot().pending != 0
        {
            assert!(Instant::now() < deadline, "worker did not retire");
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    let report = |router: &Router| router.admission().unwrap()["source_models"][0].clone();
    let occupied = |router: &Router| {
        report(router)["paged_pool"]["occupied_pages"]
            .as_u64()
            .unwrap()
    };
    let request = |router: &Router, scope: PrefixSharingScope, text: &str, cap| {
        router
            .request_scoped(
                Request {
                    model: "source".into(),
                    input: text.into(),
                    chat: false,
                    max_tokens: cap,
                    stream: true,
                    token_metrics: Some(TokenMetricsRequest {
                        started: Instant::now(),
                        wire_request_id: None,
                    }),
                },
                scope,
            )
            .unwrap()
    };
    // Retain actual observed tokens and the first delivered token time.
    struct Outcome {
        text: String,
        input: usize,
        cached: usize,
        output: usize,
        ids: Vec<u32>,
        finish: &'static str,
        ttft_ms: Option<f64>,
    }
    impl Outcome {
        fn assert_same(&self, other: &Self) {
            assert_eq!(
                (&self.text, self.input, self.output, &self.ids, self.finish),
                (
                    &other.text,
                    other.input,
                    other.output,
                    &other.ids,
                    other.finish
                )
            );
        }
    }
    fn finish(events: &RequestEvents, started: Instant) -> Result<Outcome, String> {
        let mut ids = Vec::new();
        let mut ttft_ms = None;
        loop {
            match events.events.recv_timeout(Duration::from_secs(60)).unwrap() {
                ResponseEvent::Done {
                    output,
                    prompt_tokens,
                    cached_prompt_tokens,
                    completion_tokens,
                    finish_reason,
                    ..
                } => {
                    return Ok(Outcome {
                        text: output,
                        input: prompt_tokens,
                        cached: cached_prompt_tokens,
                        output: completion_tokens,
                        ids,
                        finish: finish_reason,
                        ttft_ms,
                    });
                }
                ResponseEvent::Error(error) => return Err(error.code.to_string()),
                ResponseEvent::TokenText { token, .. } => {
                    ttft_ms.get_or_insert_with(|| started.elapsed().as_secs_f64() * 1000.0);
                    ids.push(token.id);
                }
                _ => {}
            }
        }
    }
    let run = |router: &Router, scope, text: &str| {
        let started = Instant::now();
        let events = request(router, scope, text, 16);
        let outcome = finish(&events, started).unwrap();
        idle(router);
        outcome
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let initial = report(&router);
        assert_eq!(initial["prefix_retention"], serde_json::json!(retention));
        let policy = retention.policy.unwrap_or(PrefixCachePolicy::Lru);
        let capacity = initial["prefix_cache"]["max_entries"].as_u64().unwrap_or(0) as usize;
        assert_eq!(capacity, retention.max_entries.unwrap_or(8));
        if capacity != 0 {
            assert_eq!(initial["prefix_cache"]["policy"], policy.as_str());
            assert_eq!(initial["prefix_cache"]["idle_secs"], retention.idle_secs);
        } else {
            assert!(initial["prefix_cache"].is_null());
        }
        let fit = &initial["preparation"];
        let roots = fit["root_count"].as_u64().unwrap();
        let root_bytes = fit["root_bytes"].as_u64().unwrap();
        assert_eq!(roots, 16 + capacity.max(2) as u64);
        assert_eq!(fit["state_reserve_bytes"], roots * root_bytes);
        assert_eq!(initial["paged_pool"]["max_vector_sets"], roots);
        let pool_bytes = initial["paged_pool"]["max_pages"].as_u64().unwrap()
            * initial["paged_pool"]["page_bytes"].as_u64().unwrap()
            + roots * initial["paged_pool"]["vector_set_bytes"].as_u64().unwrap();
        assert_eq!(pool_bytes, roots * root_bytes);
        assert!(
            fit["model_required_bytes"].as_u64().unwrap()
                <= fit["admitted_model_capacity_bytes"].as_u64().unwrap()
        );

        if arithmetic == crate::models::ProjectionArithmetic::Reference64 {
            // One retained entry deliberately allows a competing publication
            // to evict the checkpoint before a waiting row can restore it.
            assert_eq!(initial["projection_reference_rows"], 64);
            let counters = || router.scheduler_snapshot().counters;
            let wait_for = |target: u64| {
                let deadline = Instant::now() + Duration::from_secs(10);
                while counters().cold_prefix_waits < target {
                    assert!(Instant::now() < deadline, "cold follower was not deferred");
                    std::thread::sleep(Duration::from_millis(2));
                }
            };
            let compare = |rows: &[RequestEvents]| {
                std::thread::scope(|s| {
                    rows.iter()
                        .map(|r| s.spawn(move || finish(r, Instant::now())))
                        .collect::<Vec<_>>()
                        .into_iter()
                        .map(|j| j.join().unwrap())
                        .collect::<Vec<_>>()
                })
            };
            let text = histories[5];
            let a = PrefixSharingScope::fresh().unwrap();
            let b = PrefixSharingScope::fresh().unwrap();
            let expected = run(&router, a, text);
            router.invalidate_prefix_scope(a).unwrap();
            assert_eq!(occupied(&router), 0);
            // Cancel one actual waiting follower. All other rows keep their
            // original scopes and roots, including an independent peer.
            let before = counters();
            let mut rows = (0..4)
                .map(|_| request(&router, a, text, 16))
                .collect::<Vec<_>>();
            rows.push(request(&router, b, text, 16));
            wait_for(before.cold_prefix_waits + 3);
            rows[1].cancel();
            let outcomes = compare(&rows);
            assert_eq!(outcomes[1].as_ref().err().unwrap(), "cancelled");
            for index in [0, 2, 3, 4] {
                outcomes[index].as_ref().unwrap().assert_same(&expected);
            }
            assert_eq!(outcomes[4].as_ref().unwrap().cached, 0);
            // The peer may evict the single entry; either real hit or
            // independent execution is allowed, never cross-scope reuse.
            drop(rows);
            idle(&router);
            let after = counters();
            assert_eq!(after.cold_prefix_waits - before.cold_prefix_waits, 3);
            assert_eq!(after.cancelled - before.cancelled, 1);
            router.invalidate_prefix_scope(a).unwrap();
            router.invalidate_prefix_scope(b).unwrap();
            assert_eq!(occupied(&router), 0);

            // Cancel the actual first producer before its final publication.
            // The three released rows cannot inherit cancellation or wait
            // again; no retained root was published for this fresh scope.
            let c = PrefixSharingScope::fresh().unwrap();
            let before = counters();
            let rows = (0..4)
                .map(|_| request(&router, c, text, 16))
                .collect::<Vec<_>>();
            wait_for(before.cold_prefix_waits + 3);
            assert!(counters().model_tokens - before.model_tokens < (expected.input - 1) as u64);
            rows[0].cancel();
            let outcomes = compare(&rows);
            assert_eq!(outcomes[0].as_ref().err().unwrap(), "cancelled");
            for value in &outcomes[1..] {
                let value = value.as_ref().unwrap();
                value.assert_same(&expected);
                assert_eq!(value.cached, 0);
            }
            drop(rows);
            idle(&router);
            let after = counters();
            assert_eq!(after.cold_prefix_waits - before.cold_prefix_waits, 3);
            assert_eq!(after.cold_prefix_hits - before.cold_prefix_hits, 0);
            router.invalidate_prefix_scope(c).unwrap();
            assert_eq!(occupied(&router), 0);

            // Four duplicate pairs with one entry: at least one publication
            // is evicted by another producer, and all followers finish.
            let scope = PrefixSharingScope::fresh().unwrap();
            let histories = [histories[2], histories[3], histories[4], histories[6]];
            let references = histories
                .iter()
                .map(|text| run(&router, scope, text))
                .collect::<Vec<_>>();
            router.invalidate_prefix_scope(scope).unwrap();
            let before = counters();
            let rows = histories
                .iter()
                .flat_map(|text| {
                    [
                        request(&router, scope, text, 16),
                        request(&router, scope, text, 16),
                    ]
                })
                .collect::<Vec<_>>();
            let outcomes = compare(&rows);
            for (index, value) in outcomes.iter().enumerate() {
                value.as_ref().unwrap().assert_same(&references[index / 2]);
            }
            drop(rows);
            idle(&router);
            let after = counters();
            let waits = after.cold_prefix_waits - before.cold_prefix_waits;
            let hits = after.cold_prefix_hits - before.cold_prefix_hits;
            assert_eq!(waits, 4);
            assert!(
                hits < waits,
                "one-entry cache must exercise publication loss"
            );
            router.invalidate_prefix_scope(scope).unwrap();
            assert_eq!(occupied(&router), 0);
            assert_eq!(
                report(&router)["paged_pool"]["vector_allocated_sets"],
                report(&router)["paged_pool"]["vector_idle_sets"]
            );
            eprintln!(
                "HIP_COLD_PREFIX_LIFETIME_PASS input={} follower_cancel=true leader_cancel=true scope_isolated=true pressure_waits={waits} pressure_hits={hits} exact=true occupied=0",
                expected.input
            );
            return;
        }
        if retention.max_entries.is_some() {
            let scope = PrefixSharingScope::fresh().unwrap();
            let cold = run(&router, scope, prompt);
            let warm = run(&router, scope, prompt);
            assert_eq!(cold.cached, 0);
            warm.assert_same(&cold);
            if capacity == 0 {
                assert_eq!(warm.cached, 0);
                assert!(report(&router)["prefix_cache"].is_null());
                assert_eq!(occupied(&router), 0);
                eprintln!(
                    "HIP_PREFIX_DISABLED_PASS roots={roots} state_reserve={} cold_ms={:?} repeat_ms={:?} exact=true",
                    fit["state_reserve_bytes"], cold.ttft_ms, warm.ttft_ms
                );
            } else {
                assert_eq!(warm.cached, 2048);
                let second = run(&router, scope, histories[1]);
                assert_eq!(second.cached, 0);
                assert_eq!(report(&router)["prefix_cache"]["entries"], capacity);
                // Lazy expiry: no timer; old entries become ineligible at
                // the next cache access. Recompute with the original state.
                std::thread::sleep(
                    Duration::from_secs(retention.idle_secs) + Duration::from_millis(100),
                );
                let expired = run(&router, scope, prompt);
                assert_eq!(expired.cached, 0);
                expired.assert_same(&cold);
                assert_eq!(report(&router)["prefix_cache"]["entries"], 2);
                router.invalidate_prefix_scope(scope).unwrap();
                assert_eq!(occupied(&router), 0);
                eprintln!(
                    "HIP_PREFIX_CONTROLS_PASS policy={} entries={capacity} idle_secs={} roots={roots} state_reserve={} cold_ms={:?} warm_ms={:?} expired_ms={:?} warm_cached={} expired_cached=0 exact=true",
                    policy.as_str(),
                    retention.idle_secs,
                    fit["state_reserve_bytes"],
                    cold.ttft_ms,
                    warm.ttft_ms,
                    expired.ttft_ms,
                    warm.cached
                );
            }
            return;
        }
        if policy == PrefixCachePolicy::Lru {
            let a = PrefixSharingScope::fresh().unwrap();
            let b = PrefixSharingScope::fresh().unwrap();
            let cold = run(&router, a, prompt);
            assert_eq!(cold.cached, 0);
            assert!(cold.output > 0);
            let warm = run(&router, a, prompt);
            assert!(warm.cached > 0);
            warm.assert_same(&cold);
            let isolated = run(&router, b, prompt);
            assert_eq!(isolated.cached, 0);
            isolated.assert_same(&cold);
            router.invalidate_prefix_scope(b).unwrap();
            router.invalidate_prefix_scope(a).unwrap();
            assert_eq!(occupied(&router), 0, "no cache or active owners");
            let producer = run(&router, a, prompt);
            assert_eq!(producer.cached, 0);
            let mut rows = Vec::new();
            for _ in 0..8 {
                rows.push(request(&router, a, prompt, 128));
            }
            // Every reader has advanced the retained prefix before eviction.
            // The bounded event channel parks long-running readers independently.
            for events in &rows {
                match events.events.recv_timeout(Duration::from_secs(60)).unwrap() {
                    ResponseEvent::TokenText { .. } => {}
                    ResponseEvent::Error(error) => panic!("first token refused: {error:?}"),
                    ResponseEvent::Text(text) => panic!("missing token observation: {text:?}"),
                    ResponseEvent::Done {
                        completion_tokens, ..
                    } => panic!("early terminal: {completion_tokens}"),
                }
            }
            assert!(router.active_sessions() >= 2, "need outstanding readers");
            let before = occupied(&router);
            let evicted = router.invalidate_prefix_scope(a).unwrap();
            let after = occupied(&router);
            assert!(evicted.entries > 0);
            assert!(after > 0, "cache eviction cannot retire live readers");
            assert_eq!(report(&router)["prefix_cache"]["entries"], 0);
            rows[0].cancel();
            let outcomes = std::thread::scope(|scope| {
                let jobs = rows
                    .iter()
                    .map(|row| scope.spawn(move || finish(row, Instant::now())))
                    .collect::<Vec<_>>();
                jobs.into_iter()
                    .map(|job| job.join().unwrap())
                    .collect::<Vec<_>>()
            });
            assert_eq!(outcomes[0].as_ref().err().unwrap(), "cancelled");
            for value in &outcomes[1..] {
                let value = value.as_ref().unwrap();
                assert_eq!(value.input, cold.input);
                assert!(value.cached > 0 && value.cached < value.input);
            }
            let counts = outcomes[1..]
                .iter()
                .map(|x| {
                    let v = x.as_ref().unwrap();
                    (v.cached, v.output)
                })
                .collect::<Vec<_>>();
            drop(rows);
            idle(&router);
            // Invalidation is an eviction operation, not permanent revocation.
            // Retire old authorization by rotating scope; clear any late completed
            // immutable entries after its in-flight requests have retired.
            router.invalidate_prefix_scope(a).unwrap();
            assert_eq!(occupied(&router), 0);
            let rotated = run(&router, b, prompt);
            assert_eq!(rotated.cached, 0);
            rotated.assert_same(&cold);
            router.invalidate_prefix_scope(b).unwrap();
            assert_eq!(occupied(&router), 0);
            eprintln!(
                "HIP_PREFIX_PRESSURE_PASS cold={} warm={} siblings={counts:?} cancelled=1 invalidated={} occupied_before={} occupied_after={} rotated_miss=true final_occupied=0",
                cold.input, warm.cached, evicted.entries, before, after
            );
        }
        // Fill all retained slots with independent original prompt/continuation
        // pairs, then alternate them. Replay the oldest prompt before a new
        // history arrives; its completion is refreshed under either policy,
        // but only LRU refreshes the actually restored state-only checkpoint.
        let scope = PrefixSharingScope::fresh().unwrap();
        let count = capacity / 2;
        let mut cold = Vec::new();
        for text in &histories[..count] {
            let observed = run(&router, scope, text);
            assert_eq!(observed.cached, 0);
            assert_eq!(observed.ids.len(), observed.output);
            cold.push(observed);
        }
        assert_eq!(report(&router)["prefix_cache"]["entries"], capacity);
        let mut alternating = Vec::new();
        for (index, text) in histories[..count].iter().enumerate() {
            let warm = run(&router, scope, text);
            assert!(warm.cached > 0);
            warm.assert_same(&cold[index]);
            alternating.push((warm.input, warm.cached, cold[index].ttft_ms, warm.ttft_ms));
        }
        let hot = run(&router, scope, histories[0]);
        assert!(hot.cached > 0);
        hot.assert_same(&cold[0]);
        let newcomer = run(&router, scope, histories[count]);
        assert_eq!(newcomer.cached, 0);
        let replay = run(&router, scope, histories[0]);
        replay.assert_same(&cold[0]);
        assert_eq!(replay.cached > 0, policy == PrefixCachePolicy::Lru);
        let bound = report(&router)["prefix_cache"].clone();
        assert!(bound["entries"].as_u64().unwrap() <= capacity as u64);
        assert!(bound["weight"].as_u64().unwrap() <= bound["max_weight"].as_u64().unwrap());
        let before = report(&router)["paged_pool"].clone();
        router.invalidate_prefix_scope(scope).unwrap();
        let after = report(&router)["paged_pool"].clone();
        assert_eq!(after["occupied_pages"], 0);
        assert_eq!(after["vector_allocated_sets"], after["vector_idle_sets"]);
        // Idle pool bytes remain charged and reusable, not physically freed.
        assert_eq!(before["allocated_pages"], after["allocated_pages"]);
        eprintln!(
            "HIP_RETENTION_PASS policy={} capacity={capacity} root_bytes={root_bytes} pool_bytes={pool_bytes} fit={fit} alternating={alternating:?} hot_replay={}/{} ttft_ms={:?} pool_before={before} pool_after={after}",
            policy.as_str(),
            replay.cached,
            replay.input,
            replay.ttft_ms
        );
    }));
    let closed = router.shutdown();
    if let Err(error) = result {
        eprintln!("prefix pressure retirement: {closed:?}");
        std::panic::resume_unwind(error);
    }
    closed.unwrap();
}

#[test]
#[ignore = "approved original HIP source; typed reference64 admission and actual matched prefix roots"]
fn native_hip_reference64_prefix_matches_across_widths() {
    qualify_reference64(Reference64Check::Widths);
}

#[test]
#[ignore = "approved original HIP Reference64 source; complete-domain divergent branch replay"]
fn native_hip_reference64_branch_matches_replay() {
    qualify_reference64(Reference64Check::Branch);
}

#[test]
#[ignore = "approved original HIP Reference64; actual native host-image roundtrip"]
fn native_hip_reference64_host_image_roundtrip() {
    qualify_reference64(Reference64Check::HostImage);
}

#[test]
#[ignore = "approved original HIP Reference64; explicitly authorized anonymous local SSD images"]
fn native_hip_reference64_ssd_image_roundtrip() {
    qualify_reference64(Reference64Check::SsdImage);
}

#[test]
#[ignore = "approved original HIP Reference64; SSD image rejects replacement owner"]
fn native_hip_reference64_ssd_image_owner_replacement() {
    qualify_reference64(Reference64Check::SsdImageOwner);
}

#[test]
#[ignore = "approved original HIP Reference64; native host image rejects replacement owner"]
fn native_hip_reference64_host_image_owner_replacement() {
    qualify_reference64(Reference64Check::HostImageOwner);
}

#[cfg(feature = "qwen35-hip-checkpoint-qualification")]
#[test]
#[ignore = "approved original HIP Reference64; submitted host-image restore cancellation"]
fn native_hip_reference64_host_image_submitted_abort() {
    qualify_reference64(Reference64Check::HostImageAbort);
}

#[test]
#[ignore = "approved original HIP Reference64; actual SSD semantic placement guards"]
fn native_hip_reference64_ssd_placement_guards() {
    qualify_reference64(Reference64Check::SsdPlacement);
}

#[cfg(feature = "qwen35-hip-checkpoint-qualification")]
#[test]
#[ignore = "approved original HIP Reference64; recompute pressure and surviving checkpoints"]
fn native_hip_reference64_recompute_pressure() {
    qualify_reference64(Reference64Check::RecomputePressure);
}

#[test]
#[ignore = "approved original HIP Reference64; competing compatible local prefix restore costs"]
fn native_hip_reference64_competing_tier_frontiers() {
    qualify_reference64(Reference64Check::CompetingFrontiers);
}

#[test]
#[ignore = "approved original HIP Reference64; exact native RAM placement guards"]
fn native_hip_reference64_ram_placement_guards() {
    qualify_reference64(Reference64Check::RamPlacement);
}

#[cfg(feature = "qwen35-hip-checkpoint-qualification")]
#[test]
#[ignore = "approved original HIP Reference64; explicit cold idle-pool trim measurement"]
fn native_hip_reference64_ram_pool_trim() {
    qualify_reference64(Reference64Check::RamPoolTrim);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Reference64Check {
    Widths,
    Branch,
    HostImage,
    HostImageOwner,
    SsdImage,
    SsdImageOwner,
    RamPlacement,
    SsdPlacement,
    CompetingFrontiers,
    #[cfg(feature = "qwen35-hip-checkpoint-qualification")]
    RecomputePressure,
    #[cfg(feature = "qwen35-hip-checkpoint-qualification")]
    RamPoolTrim,
    #[cfg(feature = "qwen35-hip-checkpoint-qualification")]
    HostImageAbort,
}

fn qualify_reference64(check: Reference64Check) {
    use crate::models::ProjectionArithmetic;
    use zerogravity_core::provider::ResidentStatePolicy;
    if let Some(worker) = std::env::var_os("ZG_RTC_TEST_WORKER") {
        crate::gpu::register_hiprtc_worker(std::path::Path::new(&worker)).unwrap();
    }
    let arbiter = ResourceArbiter::process_shared();
    let resource = PhysicalDeviceKey::new("host", "system-ram").unwrap();
    arbiter
        .register_matching(resource.clone(), 16 * 1024 * 1024 * 1024)
        .unwrap();
    let admission = TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("reference64", "shape").unwrap(),
    };
    let host = ServingHost::from_process_admission(&admission).unwrap();
    let _bootstrap = crate::tokenize_admission::approve_arbiter(&admission, "bootstrap").unwrap();
    let profile = QwenServingProfile {
        active: 8,
        context: 18432,
        output: 128,
        max_pending: Some(16),
        cohort_width: 8,
        prefix_retention: Default::default(),
        projection_arithmetic: ProjectionArithmetic::Reference64,
    };
    let budget = crate::gpu::HipSourceBudget::new(24 * 1024 * 1024 * 1024).unwrap();
    let backend = SourceBackend::Hip(budget, NumericalContract::HipRocBlasBf16MixedV2);
    backend.validate(profile).unwrap();
    let mut parts = open_source_for_serving(
        "reference64",
        CacheOptions::new(None, 96 * 1024 * 1024 * 1024),
        select_snapshot(&std::env::var("ZG_QWEN_SOURCE_SNAPSHOT").unwrap()).unwrap(),
        profile.context,
        &host,
        backend.contract(),
        Some((profile, backend)),
    )
    .unwrap();
    let plan = &parts.source.plan;
    let geometry = plan.plan().source_plan_geometry().unwrap();
    assert_eq!(geometry.projection_reference_rows(), Some(64));
    assert_eq!(geometry.max_rows(), 64);
    let old = plan.source_seal().build_plan(profile.context).unwrap();
    assert_ne!(geometry, old.plan().source_plan_geometry().unwrap());
    // Equal physical row bounds do not make different projection plans
    // compatible. Contiguous (including durable checkpoint routes) refuses
    // this new explicit cohort contract instead of accepting a fallback.
    assert!(matches!(
        ResidentModel::admit_hip_forward_source_with_state_policy(
            Device::Hip(Default::default()),
            plan.source().clone(),
            plan.plan().clone(),
            8,
            8,
            budget,
            ResidentStatePolicy::Contiguous,
            None
        ),
        Err(crate::Error::Unsupported(_))
    ));
    let model = block_on(
        parts
            .hip_admission
            .take()
            .unwrap()
            .prepare(parts.source.clone(), None),
    )
    .unwrap();
    assert_eq!(model.state_identity().unwrap().geometry(), geometry);
    assert_eq!(
        model.state_policy(),
        ResidentStatePolicy::Paged {
            page_tokens: 128,
            max_append_tokens: 64
        }
    );
    let corpus: serde_json::Value = serde_json::from_slice(
        &std::fs::read(std::env::var("ZG_SMALL_MODEL_PROMPTS").unwrap()).unwrap(),
    )
    .unwrap();
    let longest = matches!(
        check,
        Reference64Check::HostImage
            | Reference64Check::SsdImage
            | Reference64Check::CompetingFrontiers
    );
    #[cfg(feature = "qwen35-hip-checkpoint-qualification")]
    let longest = longest || check == Reference64Check::RamPoolTrim;
    let ids = if longest {
        corpus["requests"]
            .as_array()
            .unwrap()
            .iter()
            .map(|request| {
                parts
                    .tokenizer
                    .prompt_tokens(request["prompt"].as_str().unwrap(), false)
                    .unwrap()
            })
            .max_by_key(Vec::len)
            .unwrap()
    } else {
        parts
            .tokenizer
            .prompt_tokens(corpus["requests"][5]["prompt"].as_str().unwrap(), false)
            .unwrap()
    };
    assert!(ids.len() > 1024 && ids.len() < profile.context);
    // Full 64-token state-only checkpoint cadence used by the actual
    // scheduler. A private final tail and teacher readout stay independent.
    let boundary = (ids.len() - 1) / 64 * 64;
    if matches!(
        check,
        Reference64Check::HostImageOwner | Reference64Check::SsdImageOwner
    ) {
        let arbiter = ResourceArbiter::process_shared();
        let host = PhysicalDeviceKey::new("host", "system-ram").unwrap();
        let image = block_on(async {
            use crate::resource_arbiter::{AllocationClass, AllocationRequest};
            let mut source = model.session().await.unwrap();
            reference64_state_only_until(&mut source, plan, &ids, 2048).await;
            let snapshot = source.snapshot().unwrap();
            let before = arbiter.snapshot(&host).unwrap();
            let hold = arbiter
                .admit(
                    &host,
                    ResourceOwner::new("reference64", "export-pressure").unwrap(),
                    &[AllocationRequest {
                        kind: AllocationClass::Scratch,
                        bytes: before.remaining,
                    }],
                )
                .unwrap();
            assert!(matches!(
                snapshot.export_host_image().await,
                Err(crate::Error::Resource(_))
            ));
            drop(hold);
            assert_eq!(arbiter.snapshot(&host).unwrap().reserved, before.reserved);
            snapshot.export_host_image().await.unwrap()
        });
        let original_identity = image.state_identity();
        let store = (check == Reference64Check::SsdImageOwner).then(qualification_ssd_store);
        let (image, disk) = if let Some(store) = &store {
            let disk = image.store_on_ssd(store, None).unwrap();
            drop(image);
            (None, Some(disk))
        } else {
            (Some(image), None)
        };
        block_on(model.shutdown()).unwrap();
        // Same original source and geometry, different live prepared owner.
        let replacement = block_on(
            ResidentModel::admit_hip_forward_source_with_state_policy(
                Device::Hip(Default::default()),
                plan.source().clone(),
                plan.plan().clone(),
                8,
                8,
                budget,
                ResidentStatePolicy::Paged {
                    page_tokens: 128,
                    max_append_tokens: 64,
                },
                None,
            )
            .unwrap()
            .prepare(parts.source.clone(), None),
        )
        .unwrap();
        assert_ne!(original_identity, replacement.state_identity().unwrap());
        block_on(async {
            let mut session = replacement.session().await.unwrap();
            let base = session.binding();
            let pool = replacement.paged_pool_snapshot().unwrap().unwrap();
            let before = arbiter.snapshot(&host).unwrap().reserved;
            let charge = if let Some(image) = image {
                assert!(matches!(
                    session.restore_host_image(&image, None).await,
                    Err(crate::Error::State(_))
                ));
                assert_eq!(arbiter.snapshot(&host).unwrap().reserved, before);
                image.reserved_host_bytes()
            } else {
                let disk = disk.unwrap();
                assert!(matches!(
                    disk.load_host_image(&replacement, None),
                    Err(crate::Error::State(_))
                ));
                assert_eq!(arbiter.snapshot(&host).unwrap().reserved, before);
                disk.reserved_host_bytes()
            };
            assert_eq!(session.binding(), base);
            assert_eq!(replacement.paged_pool_snapshot().unwrap().unwrap(), pool);
            assert_eq!(
                before - arbiter.snapshot(&host).unwrap().reserved,
                charge as u64
            );
        });
        block_on(replacement.shutdown()).unwrap();
        if let Some(store) = store {
            assert_eq!(store.reserved_bytes(), 0);
            eprintln!(
                "HIP_SSD_IMAGE_OWNER_PASS old_model_retired_with_image=true foreign_refused=true disk_retired=true unchanged=true"
            );
        } else {
            eprintln!(
                "HIP_HOST_IMAGE_OWNER_PASS old_model_retired_with_image=true foreign_refused=true export_capacity_refused=true unchanged=true"
            );
        }
        return;
    }
    let checked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        block_on(async {
            #[cfg(feature = "qwen35-hip-checkpoint-qualification")]
            if check == Reference64Check::HostImageAbort {
                qualify_host_image_abort(&model, plan, &ids).await;
                return;
            }
            if check == Reference64Check::HostImage {
                qualify_host_image(&model, plan, &ids).await;
                return;
            }
            if check == Reference64Check::SsdImage {
                qualify_ssd_image(&model, plan, &ids).await;
                return;
            }
            #[cfg(feature = "qwen35-hip-checkpoint-qualification")]
            if check == Reference64Check::RamPoolTrim {
                qualify_ram_pool_trim(&model, plan, &ids).await;
                return;
            }
            if matches!(
                check,
                Reference64Check::RamPlacement | Reference64Check::SsdPlacement
            ) {
                qualify_ram_placement(
                    &model,
                    &parts,
                    &host,
                    &ids,
                    check == Reference64Check::SsdPlacement,
                )
                .await;
                return;
            }
            if check == Reference64Check::CompetingFrontiers {
                qualify_competing_tiers(&model, &parts, &host, &ids).await;
                return;
            }
            #[cfg(feature = "qwen35-hip-checkpoint-qualification")]
            if check == Reference64Check::RecomputePressure {
                qualify_reference64_recompute_pressure(&model, plan, &ids).await;
                return;
            }
            if check == Reference64Check::Branch {
                let corpus: serde_json::Value = serde_json::from_slice(
                    &std::fs::read(std::env::var("ZG_BRANCH_CORPUS").unwrap()).unwrap(),
                )
                .unwrap();
                let edited = parts
                    .tokenizer
                    .prompt_tokens(corpus["edited"].as_str().unwrap(), false)
                    .unwrap();
                let common = ids.iter().zip(&edited).take_while(|(a, b)| a == b).count();
                assert_eq!(common, corpus["common_tokens"].as_u64().unwrap() as usize);
                let target = corpus["aligned_target"].as_u64().unwrap() as usize;
                assert_eq!(target, common - common % 64);
                qualify_branch_fork(&model, plan, &ids, &edited, target).await;
                return;
            }
            let mut reference = BTreeMap::<usize, Domains>::new();
            let mut tail_reference = None;
            for width in [1, 2, 4, 8] {
                let mut sessions = Vec::new();
                for _ in 0..width {
                    sessions.push(model.session().await.unwrap());
                }
                for base in (0..boundary).step_by(64) {
                    let call = plan
                        .bind_invocation(
                            InvocationPhase::Prefill,
                            base,
                            Arc::from(&ids[base..base + 64]),
                            false,
                        )
                        .unwrap();
                    if width == 1 {
                        let ResidentTextPreparation::Ready(pending) = sessions[0]
                            .prepare(
                                call.bound_invocation(),
                                InvocationPhase::Prefill,
                                ResidentOutput::StateOnly,
                                None,
                            )
                            .await
                            .unwrap()
                        else {
                            panic!("singleton refused")
                        };
                        let ResidentTextPublication::Committed(read) =
                            sessions[0].commit(pending).unwrap()
                        else {
                            panic!("singleton discarded")
                        };
                        assert_eq!(read.state_only_steps, 1);
                    } else {
                        let inputs = sessions
                            .iter()
                            .map(|s| (s, call.bound_invocation()))
                            .collect::<Vec<_>>();
                        let ResidentTextCohortPreparation::Ready(pending) = model
                            .prepare_prefill_cohort_admitted(&inputs)
                            .await
                            .unwrap()
                        else {
                            panic!("cohort refused")
                        };
                        assert!(pending.fused_dispatches() > 0);
                        let reads = pending
                            .commit(&mut sessions.iter_mut().collect::<Vec<_>>())
                            .unwrap();
                        assert!(reads.iter().all(|r| r.state_only_steps == 1));
                    }
                    let frontier = base + 64;
                    if ![64, 128, 512, boundary].contains(&frontier) {
                        continue;
                    }
                    for session in &sessions {
                        let actual = domains(session, frontier, plan).await;
                        if width == 1 {
                            reference.insert(frontier, actual);
                        } else {
                            assert_eq!(actual, reference[&frontier], "width {width} at {frontier}");
                        }
                    }
                }
                let tail = ids.len() - boundary;
                let phase = if tail == 1 {
                    InvocationPhase::Decode
                } else {
                    InvocationPhase::Prefill
                };
                let call = plan
                    .bind_invocation(phase, boundary, Arc::from(&ids[boundary..]), true)
                    .unwrap();
                for session in &mut sessions {
                    let ResidentTextPreparation::Ready(pending) = session
                        .prepare(call.bound_invocation(), phase, ResidentOutput::Logits, None)
                        .await
                        .unwrap()
                    else {
                        panic!("private tail refused")
                    };
                    let ResidentTextPublication::Committed(read) = session.commit(pending).unwrap()
                    else {
                        panic!("private tail discarded")
                    };
                    let actual = (
                        domains(session, ids.len(), plan).await,
                        read.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    );
                    if width == 1 {
                        tail_reference = Some(actual);
                    } else {
                        assert_eq!(&actual, tail_reference.as_ref().unwrap());
                    }
                }
                eprintln!(
                    "HIP_REFERENCE64_PASS width={width} checkpoint={boundary} tail={tail} all_domains_and_logits=exact"
                );
                drop(sessions);
                let pool = model.paged_pool_snapshot().unwrap().unwrap();
                assert_eq!(pool.allocated_pages, pool.idle_pages);
                assert_eq!(pool.vector_allocated_sets, pool.vector_idle_sets);
            }
        })
    }));
    #[cfg(feature = "qwen35-hip-checkpoint-qualification")]
    if check == Reference64Check::HostImageAbort && checked.is_ok() {
        // Unknown submission retains the original quarantine owners. The
        // separate physical test process must retire, not reuse the service.
        drop(model);
        return;
    }
    let closed = block_on(model.shutdown());
    if let Err(error) = checked {
        eprintln!("reference64 shutdown {closed:?}");
        std::panic::resume_unwind(error);
    }
    closed.unwrap();
}

async fn reference64_state_only_until(
    session: &mut ResidentTextSession,
    plan: &QwenForwardPlan,
    tokens: &[u32],
    end: usize,
) {
    let start = session.binding().frontier() as usize;
    assert!(start.is_multiple_of(64) && end.is_multiple_of(64) && end < tokens.len());
    for base in (start..end).step_by(64) {
        let call = plan
            .bind_invocation(
                InvocationPhase::Prefill,
                base,
                Arc::from(&tokens[base..base + 64]),
                false,
            )
            .unwrap();
        let ResidentTextPreparation::Ready(pending) = session
            .prepare(
                call.bound_invocation(),
                InvocationPhase::Prefill,
                ResidentOutput::StateOnly,
                None,
            )
            .await
            .unwrap()
        else {
            panic!("branch prefill refused")
        };
        let ResidentTextPublication::Committed(read) = session.commit(pending).unwrap() else {
            panic!("branch prefill discarded")
        };
        assert_eq!(read.state_only_steps, 1);
    }
}
async fn reference64_logits(
    session: &mut ResidentTextSession,
    plan: &QwenForwardPlan,
    tokens: &[u32],
) -> Vec<u32> {
    let end = (tokens.len() - 1) / 64 * 64;
    reference64_state_only_until(session, plan, tokens, end).await;
    let phase = if tokens.len() - end == 1 {
        InvocationPhase::Decode
    } else {
        InvocationPhase::Prefill
    };
    let call = plan
        .bind_invocation(phase, end, Arc::from(&tokens[end..]), true)
        .unwrap();
    let ResidentTextPreparation::Ready(pending) = session
        .prepare(call.bound_invocation(), phase, ResidentOutput::Logits, None)
        .await
        .unwrap()
    else {
        panic!("branch tail refused")
    };
    let ResidentTextPublication::Committed(read) = session.commit(pending).unwrap() else {
        panic!("branch tail discarded")
    };
    read.logits.iter().map(|v| v.to_bits()).collect()
}

async fn reference64_finish(
    session: &mut ResidentTextSession,
    plan: &QwenForwardPlan,
    tokens: &[u32],
) -> (Domains, Vec<u32>) {
    let logits = reference64_logits(session, plan, tokens).await;
    (domains(session, tokens.len(), plan).await, logits)
}

#[cfg(feature = "qwen35-hip-checkpoint-qualification")]
async fn qualify_reference64_recompute_pressure(
    model: &Arc<ResidentTextModel>,
    plan: &QwenForwardPlan,
    ids: &[u32],
) {
    use zerogravity_engine::state_cache::{
        PrefixCachePolicy, PrefixCompatibility, PrefixSharingScope,
    };
    let _storage = plan
        .source()
        .reserve_workspace(
            TextPrefixCache::storage_bytes(8, 9 * plan.context_capacity_tokens()).unwrap(),
        )
        .unwrap();
    let scope = PrefixSharingScope::fresh().unwrap();
    let key = PrefixCompatibility::new(model.state_identity().unwrap(), scope);
    let all_histories = [&ids[..145], &ids[300..637], &ids[650..859], &ids[900..1173]];
    for (i, history) in all_histories.iter().enumerate() {
        for other in &all_histories[..i] {
            assert_ne!(history[..64], other[..64]);
        }
    }
    let mut expected = None;
    for (hot_short, stale_short, policy) in [
        (false, false, PrefixCachePolicy::Lru),
        (false, false, PrefixCachePolicy::Recompute),
        (true, false, PrefixCachePolicy::Lru),
        (true, false, PrefixCachePolicy::Recompute),
        (true, false, PrefixCachePolicy::RecomputeProtected),
        (true, false, PrefixCachePolicy::RecomputeAged),
        (true, true, PrefixCachePolicy::RecomputeProtected),
        (true, true, PrefixCachePolicy::RecomputeAged),
    ] {
        let histories = &all_histories[..if stale_short { 4 } else { 2 }];
        let bounds = if stale_short { 4 } else { 8 };
        let mut cache =
            TextPrefixCache::with_policy(bounds, bounds * plan.context_capacity_tokens(), policy)
                .unwrap();
        let mut references = Vec::new();
        for (index, &history) in histories.iter().enumerate() {
            let target = (history.len() - 1) / 64 * 64;
            let mut producer = model.session().await.unwrap();
            if target == 320 && !hot_short {
                reference64_state_only_until(&mut producer, plan, history, 256).await;
                cache
                    .insert(
                        key,
                        Arc::from(&history[..256]),
                        Arc::new(TextPrefixPayload::Resident(producer.snapshot().unwrap())),
                        256,
                    )
                    .unwrap();
            }
            reference64_state_only_until(&mut producer, plan, history, target).await;
            cache
                .insert(
                    key,
                    Arc::from(&history[..target]),
                    Arc::new(TextPrefixPayload::Resident(producer.snapshot().unwrap())),
                    target,
                )
                .unwrap();
            references.push(reference64_finish(&mut producer, plan, history).await);
            if stale_short && index == 0 {
                let mut reader = model.session().await.unwrap();
                let hit = cache.lookup(&key, &history[..target]).unwrap();
                reader
                    .fork_shared_prefix(hit.payload.resident().unwrap())
                    .unwrap();
                assert_eq!(
                    reference64_finish(&mut reader, plan, history).await,
                    references[0]
                );
                cache.record_reuse(&key, history, &hit);
            }
        }
        if hot_short && !stale_short {
            // A real independent destination restored the smaller root.
            // Only this completed restore grants the protected policy value.
            let mut reader = model.session().await.unwrap();
            let hit = cache.lookup(&key, &histories[0][..128]).unwrap();
            reader
                .fork_shared_prefix(hit.payload.resident().unwrap())
                .unwrap();
            assert_eq!(
                reference64_finish(&mut reader, plan, histories[0]).await,
                references[0]
            );
            cache.record_reuse(&key, histories[0], &hit);
        }
        let mut incoming = model.session().await.unwrap();
        let call = plan
            .bind_invocation(
                InvocationPhase::Prefill,
                0,
                Arc::from(&ids[700..764]),
                false,
            )
            .unwrap();
        let pool = model.paged_pool_snapshot().unwrap().unwrap();
        let available = pool.max_vector_sets - (pool.vector_allocated_sets - pool.vector_idle_sets);
        let mut held = Vec::new();
        for _ in 0..available {
            let session = model.session().await.unwrap();
            held.push(session.snapshot().unwrap());
        }
        let full = model.paged_pool_snapshot().unwrap().unwrap();
        assert_eq!(full.vector_idle_sets, 0);
        assert_eq!(full.vector_allocated_sets, full.max_vector_sets);
        assert!(matches!(
            incoming
                .prepare(
                    call.bound_invocation(),
                    InvocationPhase::Prefill,
                    ResidentOutput::StateOnly,
                    None
                )
                .await
                .unwrap(),
            ResidentTextPreparation::Capacity
        ));
        let spans = [(0, 64)];
        let expected_index = match (stale_short, hot_short, policy) {
            (true, _, PrefixCachePolicy::RecomputeProtected) => 2,
            (false, true, PrefixCachePolicy::Recompute) => 1,
            (false, false, PrefixCachePolicy::Recompute) => 2,
            _ => 0,
        };
        assert_eq!(
            super::super::execute::resident_prefix_victims(&cache, model, &spans).unwrap(),
            vec![expected_index]
        );
        let pinned = if stale_short {
            let history = histories[expected_index];
            cache.lookup(&key, history).unwrap()
        } else {
            cache.lookup(&key, &histories[1][..320]).unwrap()
        };
        let pinned_victim = if stale_short {
            if policy == PrefixCachePolicy::RecomputeProtected {
                3
            } else {
                2
            }
        } else {
            usize::from(hot_short)
        };
        assert_eq!(
            super::super::execute::resident_prefix_victims(&cache, model, &spans).unwrap(),
            vec![pinned_victim]
        );
        drop(pinned);
        assert!(super::super::execute::reclaim_prefix_slots(&mut cache, model, &spans).unwrap());
        let after = model.paged_pool_snapshot().unwrap().unwrap();
        assert_eq!(after.vector_idle_sets, 1);
        assert_eq!(after.vector_allocated_sets, full.vector_allocated_sets);
        let ResidentTextPreparation::Ready(pending) = incoming
            .prepare(
                call.bound_invocation(),
                InvocationPhase::Prefill,
                ResidentOutput::StateOnly,
                None,
            )
            .await
            .unwrap()
        else {
            panic!("recompute pressure retry refused")
        };
        assert!(matches!(
            incoming.commit(pending).unwrap(),
            ResidentTextPublication::Committed(_)
        ));
        let state = domains(&incoming, 64, plan).await;
        if let Some(original) = &expected {
            assert_eq!(&state, original);
        } else {
            expected = Some(state);
        }
        drop((incoming, held));
        let mut replayed = 0;
        let mut replay_ms = 0.0;
        let mut restore_ms = 0.0;
        let revisits: &[usize] = if stale_short {
            &[0, 1, 2, 3, 2]
        } else if hot_short {
            &[0, 1, 0, 0]
        } else {
            &[0, 1]
        };
        for &index in revisits {
            let history = histories[index];
            let mut session = model.session().await.unwrap();
            let frontier = (history.len() - 1) / 64 * 64;
            if let Some(hit) = cache.lookup(&key, &history[..frontier]) {
                let started = std::time::Instant::now();
                session
                    .fork_shared_prefix(hit.payload.resident().unwrap())
                    .unwrap();
                restore_ms += started.elapsed().as_secs_f64() * 1000.0;
            }
            replayed += frontier - session.binding().frontier() as usize;
            let started = std::time::Instant::now();
            reference64_state_only_until(&mut session, plan, history, frontier).await;
            replay_ms += started.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(
                reference64_finish(&mut session, plan, history).await,
                references[index]
            );
        }
        assert_eq!(
            replayed,
            match (stale_short, hot_short, policy) {
                (true, _, PrefixCachePolicy::RecomputeProtected) => 384,
                (true, _, _) => 128,
                (false, true, PrefixCachePolicy::Recompute) => 384,
                (false, true, _) => 320,
                (false, false, PrefixCachePolicy::Recompute) => 64,
                (false, false, _) => 128,
            }
        );
        cache.clear();
        let retired = model.paged_pool_snapshot().unwrap().unwrap();
        assert_eq!(retired.allocated_pages, retired.idle_pages);
        assert_eq!(retired.vector_allocated_sets, retired.vector_idle_sets);
        eprintln!(
            "HIP_REFERENCE64_RECOMPUTE_PRESSURE_PASS hot_short={hot_short} stale_short={stale_short} policy={} victim={expected_index} replayed={replayed} replay_ms={replay_ms:.3} restore_ms={restore_ms:.3} vectors=1 full_domains=exact logits=exact pinned_refusal=true final_idle=true",
            policy.as_str()
        );
    }

    // Test the admission alternative on real independent original roots.
    // A strict one-revisit value gate can refuse a repeatedly demanded
    // short root forever. Use one logical entry to isolate that decision;
    // this diagnostic gate is deliberately not a serving policy.
    for reject_lower_value in [false, true] {
        let mut cache = TextPrefixCache::with_policy(
            1,
            plan.context_capacity_tokens(),
            PrefixCachePolicy::RecomputeAged,
        )
        .unwrap();
        let mut references = Vec::new();
        for history in &all_histories[..2] {
            let mut session = model.session().await.unwrap();
            let frontier = (history.len() - 1) / 64 * 64;
            reference64_state_only_until(&mut session, plan, history, frontier).await;
            if frontier == 320 {
                cache
                    .insert(
                        key,
                        Arc::from(&history[..frontier]),
                        Arc::new(TextPrefixPayload::Resident(session.snapshot().unwrap())),
                        frontier,
                    )
                    .unwrap();
            }
            references.push(reference64_finish(&mut session, plan, history).await);
        }
        let mut replayed = 0;
        let mut refused = 0;
        for index in [0, 0, 0, 0, 1] {
            let history = all_histories[index];
            let frontier = (history.len() - 1) / 64 * 64;
            let mut session = model.session().await.unwrap();
            if let Some(hit) = cache.lookup(&key, history) {
                session
                    .fork_shared_prefix(hit.payload.resident().unwrap())
                    .unwrap();
                cache.record_reuse(&key, history, &hit);
            } else {
                replayed += frontier;
                reference64_state_only_until(&mut session, plan, history, frontier).await;
                // These independent histories have no surviving predecessor.
                let loss = cache.replay_costs().unwrap().lost_units(1);
                if reject_lower_value && loss > frontier {
                    refused += 1;
                } else {
                    cache
                        .insert(
                            key,
                            Arc::from(&history[..frontier]),
                            Arc::new(TextPrefixPayload::Resident(session.snapshot().unwrap())),
                            frontier,
                        )
                        .unwrap();
                }
            }
            assert_eq!(
                reference64_finish(&mut session, plan, history).await,
                references[index]
            );
        }
        assert_eq!(replayed, if reject_lower_value { 512 } else { 448 });
        assert_eq!(refused, if reject_lower_value { 4 } else { 0 });
        cache.clear();
        let retired = model.paged_pool_snapshot().unwrap().unwrap();
        assert_eq!(retired.allocated_pages, retired.idle_pages);
        assert_eq!(retired.vector_allocated_sets, retired.vector_idle_sets);
        eprintln!(
            "HIP_REFERENCE64_ADMISSION_SCREEN_PASS reject_lower_value={reject_lower_value} replayed={replayed} refused={refused} full_domains=exact logits=exact final_idle=true"
        );
    }
}

/// Real original roots and full vocabulary readout after a divergent suffix.
/// Uses the same admitted Reference64 plan as ordinary serving.
async fn qualify_branch_fork(
    model: &Arc<ResidentTextModel>,
    plan: &QwenForwardPlan,
    original: &[u32],
    edited: &[u32],
    target: usize,
) {
    let mut producer = model.session().await.unwrap();
    let mut reference = model.session().await.unwrap();
    reference64_state_only_until(&mut producer, plan, original, target).await;
    reference64_state_only_until(&mut reference, plan, edited, target).await;
    let common = domains(&producer, target, plan).await;
    assert_eq!(common, domains(&reference, target, plan).await);
    let checkpoint = producer.snapshot().unwrap();
    let mut follower = model.session().await.unwrap();
    follower.fork_shared_prefix(&checkpoint).unwrap();
    assert_eq!(domains(&follower, target, plan).await, common);
    drop(checkpoint);
    let original_end = reference64_finish(&mut producer, plan, original).await;
    let expected = reference64_finish(&mut reference, plan, edited).await;
    assert_eq!(
        reference64_finish(&mut follower, plan, edited).await,
        expected
    );
    assert_eq!(
        domains(&producer, original.len(), plan).await,
        original_end.0
    );
    assert_ne!(original_end.0, expected.0);
    drop((producer, reference, follower));
    let pool = model.paged_pool_snapshot().unwrap().unwrap();
    assert_eq!(pool.allocated_pages, pool.idle_pages);
    assert_eq!(pool.vector_allocated_sets, pool.vector_idle_sets);
    eprintln!(
        "HIP_BRANCH_REPLAY_PASS target={target} original={} edited={} domains={} logits={} independent=true retired=true",
        original.len(),
        edited.len(),
        expected.0.len(),
        expected.1.len()
    );
}

async fn qualify_host_image(
    model: &Arc<ResidentTextModel>,
    plan: &QwenForwardPlan,
    tokens: &[u32],
) {
    use crate::resource_arbiter::{AllocationClass, AllocationRequest};
    use std::{sync::atomic::AtomicBool, time::Instant};
    let arbiter = ResourceArbiter::process_shared();
    let host = PhysicalDeviceKey::new("host", "system-ram").unwrap();
    let host_reserved = || arbiter.snapshot(&host).unwrap().reserved;
    let targets = std::env::var("ZG_HOST_IMAGE_FRONTIERS").unwrap_or_else(|_| "2048,2112".into());
    for target in targets.split(',').map(|n| n.parse::<usize>().unwrap()) {
        assert!(target.is_multiple_of(64) && target + 17 <= tokens.len());
        let ids = &tokens[..target + 17];
        let mut source = model.session().await.unwrap();
        reference64_state_only_until(&mut source, plan, ids, target).await;
        let original = domains(&source, target, plan).await;
        let snapshot = source.snapshot().unwrap();
        let before = host_reserved();
        let start = Instant::now();
        let image = snapshot.export_host_image().await.unwrap();
        let export_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(image.frontier(), target);
        assert_eq!(image.state_identity(), model.state_identity().unwrap());
        assert_eq!(host_reserved() - before, image.reserved_host_bytes() as u64);
        let payload = image.payload_bytes();
        let reserved = image.reserved_host_bytes();
        let mut fork = model.session().await.unwrap();
        fork.fork_shared_prefix(&snapshot).unwrap();
        assert_eq!(domains(&fork, target, plan).await, original);
        let expected = reference64_finish(&mut fork, plan, ids).await;
        drop((source, snapshot, fork));
        let pool = model.paged_pool_snapshot().unwrap().unwrap();
        assert_eq!(pool.allocated_pages, pool.idle_pages);
        assert_eq!(pool.vector_allocated_sets, pool.vector_idle_sets);

        let mut restored = model.session().await.unwrap();
        let base = restored.binding();
        let before_refusal = host_reserved();
        let cancel = AtomicBool::new(true);
        assert!(
            restored
                .restore_host_image(&image, Some(&cancel))
                .await
                .is_err()
        );
        assert_eq!(restored.binding(), base);
        assert_eq!(host_reserved(), before_refusal);
        // Real admission refusal from the same original host budget, no
        // physical allocation or change to the model's declared limit.
        let remaining = arbiter.snapshot(&host).unwrap().remaining;
        let hold = arbiter
            .admit(
                &host,
                ResourceOwner::new("reference64", "host-image-pressure").unwrap(),
                &[AllocationRequest {
                    kind: AllocationClass::Scratch,
                    bytes: remaining,
                }],
            )
            .unwrap();
        assert!(matches!(
            restored.restore_host_image(&image, None).await,
            Err(crate::Error::Resource(_))
        ));
        assert_eq!(restored.binding(), base);
        drop(hold);
        assert_eq!(host_reserved(), before_refusal);
        let start = Instant::now();
        restored.restore_host_image(&image, None).await.unwrap();
        let restore_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(restored.binding().frontier(), target as u64);
        assert_eq!(domains(&restored, target, plan).await, original);
        assert_eq!(host_reserved(), before_refusal);
        let previous = restored.binding();
        assert!(restored.restore_host_image(&image, None).await.is_err());
        assert_eq!(restored.binding(), previous);
        let before_drop = host_reserved();
        drop(image);
        assert_eq!(before_drop - host_reserved(), reserved as u64);
        assert_eq!(reference64_finish(&mut restored, plan, ids).await, expected);
        drop(restored);

        let mut fresh = model.session().await.unwrap();
        let start = Instant::now();
        reference64_state_only_until(&mut fresh, plan, ids, target).await;
        let prefill_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(domains(&fresh, target, plan).await, original);
        assert_eq!(reference64_finish(&mut fresh, plan, ids).await, expected);
        drop(fresh);
        let pool = model.paged_pool_snapshot().unwrap().unwrap();
        assert_eq!(pool.allocated_pages, pool.idle_pages);
        assert_eq!(pool.vector_allocated_sets, pool.vector_idle_sets);
        eprintln!(
            "HIP_HOST_IMAGE_PASS frontier={target} payload={payload} reserved_host={reserved} export_ms={export_ms:.3} restore_ms={restore_ms:.3} prefill_ms={prefill_ms:.3} domains={} logits={} original_dropped=true host_refusal=true cancellation=true retired=true",
            original.len(),
            expected.1.len()
        );
    }
}

#[cfg(feature = "qwen35-hip-checkpoint-qualification")]
async fn qualify_host_image_abort(
    model: &Arc<ResidentTextModel>,
    plan: &QwenForwardPlan,
    tokens: &[u32],
) {
    use std::time::{Duration, Instant};
    let arbiter = ResourceArbiter::process_shared();
    let host = PhysicalDeviceKey::new("host", "system-ram").unwrap();
    let reserved = || arbiter.snapshot(&host).unwrap().reserved;
    let image = {
        let mut source = model.session().await.unwrap();
        reference64_state_only_until(&mut source, plan, tokens, 2048).await;
        source
            .snapshot()
            .unwrap()
            .export_host_image()
            .await
            .unwrap()
    };
    let mut receiving = model.session().await.unwrap();
    let base = receiving.binding();
    let host_before = reserved();
    model.diagnostic_pause_next_launch().unwrap();
    let mut restore = Box::pin(receiving.restore_host_image(&image, None));
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        assert!(
            futures_lite::future::poll_once(restore.as_mut())
                .await
                .is_none(),
            "restore completed before submitted fault"
        );
        if model.diagnostic_launch_handles() > 0 {
            break;
        }
        assert!(Instant::now() < deadline);
        futures_lite::future::yield_now().await;
    }
    let launched = model.diagnostic_launch_handles();
    assert!(model.diagnostic_pending_events().unwrap() > 0);
    let retained = reserved();
    assert!(retained > host_before);
    drop(restore);
    assert_eq!(receiving.binding(), base);
    assert!(!model.diagnostic_service_usable());
    drop(image);
    assert!(reserved() >= retained);
    eprintln!(
        "HIP_HOST_IMAGE_ABORT_PASS launched={launched} prior_unchanged=true image_and_staging_retained=true fenced=true process_retirement_required=true"
    );
}

fn placement_fixture(
    resident: &Arc<ResidentTextModel>,
    parts: &SourceParts,
    host: &ServingHost,
    ssd: bool,
) -> Arc<Model> {
    let plan = &parts.source.plan;
    let storage = host
        .admit(
            "reference64",
            "ram-placement-guard-cache",
            AllocationClass::RecurrentState,
            TextPrefixCache::storage_bytes(8, 10 * plan.context_capacity_tokens()).unwrap() as u64,
        )
        .unwrap();
    Arc::new(Model {
        resident: Mutex::new(Some(resident.clone())),
        prefix_cache: Mutex::new(Some(CachedPrefixes {
            #[cfg(feature = "hip")]
            ssd_store: ssd.then(qualification_ssd_store),
            placement: Default::default(),
            cache: TextPrefixCache::new(8, 8 * plan.context_capacity_tokens()).unwrap(),
            _storage: storage,
        })),
        prefix_retention: crate::models::PrefixRetention {
            max_entries: Some(8),
            host_mib: 512,
            resident_entries: Some(2),
            live_promotion: true,
            ..Default::default()
        },
        source: parts.source.clone(),
        tokenizer: parts.tokenizer.clone(),
        max_token_bytes: parts.max_token_bytes,
        _metadata: parts.metadata.clone(),
    })
}

async fn qualify_ram_placement(
    resident: &Arc<ResidentTextModel>,
    parts: &SourceParts,
    host: &ServingHost,
    tokens: &[u32],
    ssd: bool,
) {
    let plan = &parts.source.plan;
    let target = 2048;
    let ids = &tokens[..target + 17];
    let adapter = placement_fixture(resident, parts, host, ssd);
    let mut source = resident.session().await.unwrap();
    reference64_state_only_until(&mut source, plan, ids, target).await;
    let original = domains(&source, target, plan).await;
    let snapshot = source.snapshot().unwrap();
    let image = snapshot.export_host_image().await.unwrap();
    let expected = reference64_finish(&mut source, plan, ids).await;
    drop(source);
    let restored = if ssd {
        drop(snapshot);
        super::super::execute::placement::qualification::run_ssd(&adapter, image, ids, target).await
    } else {
        super::super::execute::placement::qualification::run(&adapter, snapshot, image, ids, target)
            .await
    };
    assert_eq!(domains(&restored, target, plan).await, original);
    let mut restored = restored;
    assert_eq!(reference64_finish(&mut restored, plan, ids).await, expected);
    drop((restored, adapter));
    if !ssd {
        use crate::models::PrefixCachePolicy;
        for (policy, frontier) in [
            (PrefixCachePolicy::Fifo, 1024),
            (PrefixCachePolicy::Lru, 1984),
        ] {
            let adapter = placement_fixture(resident, parts, host, false);
            let mut source = resident.session().await.unwrap();
            reference64_state_only_until(&mut source, plan, ids, frontier).await;
            let image = source
                .snapshot()
                .unwrap()
                .export_host_image()
                .await
                .unwrap();
            drop(source);
            let rows = super::super::execute::placement::qualification::repeated_restore(
                &adapter, ids, image, policy,
            )
            .await;
            for mut row in rows {
                // Includes partial-page COW at 1984 while the sibling is live.
                assert_eq!(reference64_finish(&mut row, plan, ids).await, expected);
            }
        }
    }
    if ssd {
        use crate::models::PrefixCachePolicy;
        for policy in [PrefixCachePolicy::Lru, PrefixCachePolicy::Fifo] {
            let mut adapter = placement_fixture(resident, parts, host, true);
            // One real 2048 image fits, two do not. Original independent
            // prepared roots use distinct scopes in the placement witness.
            Arc::get_mut(&mut adapter)
                .unwrap()
                .prefix_retention
                .host_mib = 64;
            let mut roots = Vec::new();
            for _ in 0..6 {
                let mut source = resident.session().await.unwrap();
                reference64_state_only_until(&mut source, plan, ids, target).await;
                roots.push(source.snapshot().unwrap());
            }
            let restored = super::super::execute::placement::qualification::full_cache_survivors(
                &adapter, roots, ids, target, policy,
            )
            .await;
            for mut session in restored {
                assert_eq!(domains(&session, target, plan).await, original);
                assert_eq!(reference64_finish(&mut session, plan, ids).await, expected);
            }
        }
        // Two resident and two RAM ranking witnesses. Actual shared COW
        // backing, complete host images, and genuine successful reuse.
        for spill in [false, true] {
            for hot in [false, true] {
                let mut adapter = placement_fixture(resident, parts, host, true);
                let retention = &mut Arc::get_mut(&mut adapter).unwrap().prefix_retention;
                retention.host_mib = 64;
                if spill {
                    retention.resident_entries = Some(1);
                }
                let frontiers = if spill {
                    [64, 1024, 128, 512]
                } else if hot {
                    [64, 128, 1024, 2048]
                } else {
                    [64, 1984, 1024, 2048]
                };
                let mut entries: Vec<(usize, TextPrefixPayload)> = Vec::new();
                for (index, frontier) in frontiers.into_iter().enumerate() {
                    let mut source = resident.session().await.unwrap();
                    if !spill && !hot && index == 3 {
                        // The 1984 root and 2048 descendant have distinct
                        // vector/tail backing but share the preceding pages.
                        let TextPrefixPayload::Resident(parent) = &entries[1].1 else {
                            unreachable!()
                        };
                        source.fork_shared_prefix(parent).unwrap();
                    }
                    reference64_state_only_until(&mut source, plan, ids, frontier).await;
                    let snapshot = source.snapshot().unwrap();
                    let payload = if spill && matches!(index, 1 | 2) {
                        TextPrefixPayload::Host(snapshot.export_host_image().await.unwrap())
                    } else {
                        TextPrefixPayload::Resident(snapshot)
                    };
                    entries.push((frontier, payload));
                }
                let entries: [(usize, TextPrefixPayload); 4] = entries.try_into().ok().unwrap();
                let incoming = if spill {
                    let mut source = resident.session().await.unwrap();
                    reference64_state_only_until(&mut source, plan, ids, 64).await;
                    Some(source.snapshot().unwrap())
                } else {
                    None
                };
                let restored = super::super::execute::placement::qualification::placement_value(
                    &adapter,
                    ids,
                    entries,
                    hot.then_some(if spill { 2 } else { 3 }),
                    if spill && hot { 1 } else { 2 },
                    incoming,
                )
                .await;
                for mut row in restored {
                    assert_eq!(reference64_finish(&mut row, plan, ids).await, expected);
                }
            }
        }
    }
    let pool = resident.paged_pool_snapshot().unwrap().unwrap();
    assert_eq!(pool.allocated_pages, pool.idle_pages);
    assert_eq!(pool.vector_allocated_sets, pool.vector_idle_sets);
    eprintln!(
        "HIP_RAM_PLACEMENT_GUARDS_PASS frontier={target} domains={} logits={} retired=true",
        original.len(),
        expected.1.len()
    );
}

#[cfg(feature = "qwen35-hip-checkpoint-qualification")]
async fn qualify_ram_pool_trim(
    model: &Arc<ResidentTextModel>,
    plan: &QwenForwardPlan,
    tokens: &[u32],
) {
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;
    let pci = "/sys/bus/pci/devices/0000:c6:00.0";
    let read = |name: &str| {
        std::fs::read_to_string(format!("{pci}/{name}"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
    };
    let sample = || {
        let rss = std::fs::read_to_string("/proc/self/smaps_rollup")
            .ok()
            .and_then(|s| {
                s.lines().find_map(|line| {
                    line.strip_prefix("Rss:")
                        .and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok())
                })
            });
        (read("mem_info_vram_used"), read("mem_info_gtt_used"), rss)
    };
    let host_arbiter = ResourceArbiter::process_shared();
    let host_key = PhysicalDeviceKey::new("host", "system-ram").unwrap();
    let host = || host_arbiter.snapshot(&host_key).unwrap().reserved;
    let targets = std::env::var("ZG_HOST_IMAGE_FRONTIERS").unwrap_or_else(|_| "8192,16384".into());
    for target in targets.split(',').map(|s| s.parse::<usize>().unwrap()) {
        let ids = &tokens[..target + 17];
        let mut source = model.session().await.unwrap();
        reference64_state_only_until(&mut source, plan, ids, target).await;
        let original = domains(&source, target, plan).await;
        let snapshot = source.snapshot().unwrap();
        let before_active = model.paged_pool_snapshot().unwrap().unwrap();
        assert!(model.diagnostic_trim_idle_paged_backing(1, 1).is_err());
        assert_eq!(model.paged_pool_snapshot().unwrap().unwrap(), before_active);
        let image = snapshot.export_host_image().await.unwrap();
        let expected = reference64_finish(&mut source, plan, ids).await;
        drop(source);
        // Keep an independent original reader alive while A is demoted.
        let mut peer = model.session().await.unwrap();
        let peer_ids = &tokens[128..128 + 2048 + 17];
        reference64_state_only_until(&mut peer, plan, peer_ids, 2048).await;
        let peer_expected = domains(&peer, 2048, plan).await;
        let peer_snapshot = peer.snapshot().unwrap();
        drop(peer);
        let before = model.paged_pool_snapshot().unwrap().unwrap();
        let before_sample = sample();
        drop(snapshot);
        let idle = model.paged_pool_snapshot().unwrap().unwrap();
        let idle_sample = sample();
        let pages = idle.idle_pages - before.idle_pages;
        let vectors = idle.vector_idle_sets - before.vector_idle_sets;
        assert!(pages > 0 && vectors == 1);
        let bytes = model.resident_bytes().unwrap();
        let host_before = host();
        let start = Instant::now();
        let trimmed = model
            .diagnostic_trim_idle_paged_backing(pages, vectors)
            .unwrap();
        let trim_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(trimmed, (pages, vectors));
        let after = model.paged_pool_snapshot().unwrap().unwrap();
        let after_sample = sample();
        let freed = pages * idle.page_bytes + vectors * idle.vector_set_bytes;
        assert_eq!(bytes - model.resident_bytes().unwrap(), freed);
        assert_eq!(after.allocated_pages, idle.allocated_pages - pages);
        assert_eq!(after.idle_pages, idle.idle_pages - pages);
        assert_eq!(
            after.vector_allocated_sets,
            idle.vector_allocated_sets - vectors
        );
        assert_eq!(after.vector_idle_sets, idle.vector_idle_sets - vectors);
        assert_eq!(host(), host_before);
        let mut peer = model.session().await.unwrap();
        peer.fork_shared_prefix(&peer_snapshot).unwrap();
        assert_eq!(domains(&peer, 2048, plan).await, peer_expected);
        drop((peer, peer_snapshot));
        let mut receiving = model.session().await.unwrap();
        let start = Instant::now();
        receiving
            .restore_host_image(&image, Some(&AtomicBool::new(false)))
            .await
            .unwrap();
        let restore_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(domains(&receiving, target, plan).await, original);
        assert_eq!(
            reference64_finish(&mut receiving, plan, ids).await,
            expected
        );
        drop((receiving, image));
        let pool = model.paged_pool_snapshot().unwrap().unwrap();
        assert_eq!(pool.allocated_pages, pool.idle_pages);
        assert_eq!(pool.vector_allocated_sets, pool.vector_idle_sets);
        eprintln!(
            "HIP_RAM_TRIM_PASS target={target} pages={pages} vectors={vectors} ledger_bytes={freed} trim_ms={trim_ms:.3} restore_ms={restore_ms:.3} before={before_sample:?} idle={idle_sample:?} trimmed={after_sample:?} pinned_peer_exact=true all_domains={} logits={} retired=true",
            original.len(),
            expected.1.len()
        );
    }
}

/// Compare actual same-owner state roots; keep setup and diagnostic
/// readback out of the restore-plus-prefill/readout timing.
async fn qualify_competing_tiers(
    resident: &Arc<ResidentTextModel>,
    parts: &SourceParts,
    host: &ServingHost,
    tokens: &[u32],
) {
    use super::super::execute::placement::qualification::competing_restore;
    use std::time::Instant;
    let plan = &parts.source.plan;
    let adapter = placement_fixture(resident, parts, host, true);
    let store = adapter
        .prefix_cache
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .ssd_store
        .clone()
        .unwrap();
    for target in [2048, 8192, 16320] {
        let ids = &tokens[..target + 17];
        let mut source = resident.session().await.unwrap();
        let mut shorter = Vec::new();
        for delta in [1024, 512, 256, 128, 64] {
            if target == 2048 && delta > 256 {
                continue;
            }
            reference64_state_only_until(&mut source, plan, ids, target - delta).await;
            shorter.push((delta, source.snapshot().unwrap()));
        }
        reference64_state_only_until(&mut source, plan, ids, target).await;
        let start = Instant::now();
        let image = source
            .snapshot()
            .unwrap()
            .export_host_image()
            .await
            .unwrap();
        let export_ms = start.elapsed().as_secs_f64() * 1000.0;
        let start = Instant::now();
        let disk = image.store_on_ssd(&store, None).unwrap();
        eprintln!(
            "HIP_TIER_COST_IMAGE target={target} payload_bytes={} ram_bytes={} ssd_bytes={} ssd_metadata={} export_ms={export_ms:.3} spill_ms={:.3}",
            image.payload_bytes(),
            image.reserved_host_bytes(),
            disk.reserved_disk_bytes(),
            disk.reserved_host_bytes(),
            start.elapsed().as_secs_f64() * 1000.0
        );
        drop(image);
        let expected = reference64_finish(&mut source, plan, ids).await;
        drop(source);
        for (delta, snapshot) in shorter {
            let host_image = snapshot.export_host_image().await.unwrap();
            let short = target - delta;
            if target == 8192 && delta == 64 {
                super::super::execute::placement::qualification::competing_ram_refusal(
                    &adapter,
                    ids,
                    &host_image,
                    &disk,
                )
                .await;
            }
            for repeat in 0..3 {
                // Same retained native owners across all arms. Only semantic
                // availability of the longer SSD root changes in the controls.
                for tier in if repeat % 2 == 0 {
                    [0, 1, 2, 3, 4]
                } else {
                    [4, 3, 2, 1, 0]
                } {
                    // Real SSD-only and RAM/SSD counterfactuals for
                    // the nearby crossover; retain the larger-gap controls.
                    if tier >= 3 && delta > 256 {
                        continue;
                    }
                    let payload = match tier {
                        1 | 4 => Some(TextPrefixPayload::Host(host_image.clone())),
                        3 => None,
                        _ => Some(TextPrefixPayload::Resident(snapshot.clone())),
                    };
                    if tier >= 2 && repeat == 0 {
                        // Advisory per-file eviction, not a cold-media guarantee.
                        disk.advise_drop_cache().unwrap();
                    }
                    let nearby = target >= 8192 && delta == 64;
                    let expected_frontier = if tier == 3 || (matches!(tier, 2 | 4) && !nearby) {
                        target
                    } else {
                        short
                    };
                    let (mut receiving, restore_ms) = competing_restore(
                        &adapter,
                        ids,
                        payload,
                        short,
                        (tier >= 2).then_some(&disk),
                        expected_frontier,
                    )
                    .await;
                    let start = Instant::now();
                    let logits = reference64_logits(&mut receiving, plan, ids).await;
                    let readout_ms = start.elapsed().as_secs_f64() * 1000.0;
                    assert_eq!(logits, expected.1);
                    if repeat == 0 {
                        assert_eq!(domains(&receiving, ids.len(), plan).await, expected.0);
                    }
                    drop(receiving);
                    eprintln!(
                        "HIP_TIER_FRONTIER_PASS target={target} delta={delta} tier={} repeat={repeat} restore_ms={restore_ms:.3} readout_ms={readout_ms:.3} total_ms={:.3} restored={expected_frontier} logits={} domains_checked={}",
                        ["resident", "ram", "competing", "ssd_only", "ram_ssd"][tier],
                        restore_ms + readout_ms,
                        expected.1.len(),
                        if repeat == 0 { expected.0.len() } else { 0 }
                    );
                }
            }
        }
        drop(disk);
        assert_eq!(store.reserved_bytes(), 0);
        let pool = resident.paged_pool_snapshot().unwrap().unwrap();
        assert_eq!(pool.allocated_pages, pool.idle_pages);
        assert_eq!(pool.vector_allocated_sets, pool.vector_idle_sets);
    }
    drop((store, adapter));
}

fn qualification_ssd_store() -> zerogravity_artifacts::local_image::LocalImageStore {
    // Explicit qualification authorization: no default directory, creation
    // of named files or fallback to model cache storage.
    let path = std::env::var_os("ZG_SSD_IMAGE_DIR").expect("explicit local SSD image directory");
    let path = std::path::Path::new(&path);
    assert_eq!(std::fs::read_dir(path).unwrap().count(), 0);
    zerogravity_artifacts::local_image::LocalImageStore::open(
        path,
        512 * 1024 * 1024,
        1024 * 1024 * 1024,
    )
    .unwrap()
}

async fn qualify_ssd_image(model: &Arc<ResidentTextModel>, plan: &QwenForwardPlan, tokens: &[u32]) {
    use crate::resource_arbiter::{AllocationClass, AllocationRequest};
    use std::{sync::atomic::AtomicBool, time::Instant};
    let store = qualification_ssd_store();
    let arbiter = ResourceArbiter::process_shared();
    let host = PhysicalDeviceKey::new("host", "system-ram").unwrap();
    let reserved = || arbiter.snapshot(&host).unwrap().reserved;
    let targets = std::env::var("ZG_HOST_IMAGE_FRONTIERS").unwrap_or_else(|_| "2048,2112".into());
    for target in targets.split(',').map(|v| v.parse::<usize>().unwrap()) {
        assert!(target.is_multiple_of(64) && target + 17 <= tokens.len());
        let ids = &tokens[..target + 17];
        let mut source = model.session().await.unwrap();
        reference64_state_only_until(&mut source, plan, ids, target).await;
        let original = domains(&source, target, plan).await;
        let snap = source.snapshot().unwrap();
        let start = Instant::now();
        let image = snap.export_host_image().await.unwrap();
        let export_ms = start.elapsed().as_secs_f64() * 1000.0;
        let expected = reference64_finish(&mut source, plan, ids).await;
        drop((source, snap));
        let pool = model.paged_pool_snapshot().unwrap().unwrap();
        assert_eq!(pool.allocated_pages, pool.idle_pages);
        assert_eq!(pool.vector_allocated_sets, pool.vector_idle_sets);
        let before = reserved();
        let payload = image.payload_bytes();
        let host_bytes = image.reserved_host_bytes();
        let cancel = AtomicBool::new(true);
        assert!(image.store_on_ssd(&store, Some(&cancel)).is_err());
        assert_eq!(reserved(), before);
        assert_eq!(store.reserved_bytes(), 0);
        let start = Instant::now();
        let disk = image.store_on_ssd(&store, None).unwrap();
        let write_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(disk.payload_bytes(), payload as u64);
        assert_eq!(disk.frontier(), target);
        assert_eq!(disk.state_identity(), model.state_identity().unwrap());
        assert_eq!(reserved() - before, disk.reserved_host_bytes() as u64);
        assert_eq!(store.reserved_bytes(), disk.reserved_disk_bytes());
        let physical = disk.allocated_disk_bytes().unwrap();
        let disk_bytes = disk.reserved_disk_bytes();
        let meta = disk.reserved_host_bytes();
        assert!(physical <= disk_bytes);
        if target == 16384 {
            // Two real 16K extents coexist under the same explicit 512MiB
            // store. The third cannot fit, and must leave the source image
            // and retained charges intact.
            let second = image.store_on_ssd(&store, None).unwrap();
            assert_eq!(second.reserved_disk_bytes(), disk_bytes);
            let before_quota = reserved();
            assert_eq!(store.reserved_bytes(), 2 * disk_bytes);
            assert!(matches!(
                image.store_on_ssd(&store, None),
                Err(crate::Error::Resource(_))
            ));
            assert_eq!(reserved(), before_quota);
            assert_eq!(store.reserved_bytes(), 2 * disk_bytes);
            drop(second);
            assert_eq!(store.reserved_bytes(), disk_bytes);
            assert_eq!(before_quota - reserved(), meta as u64);
            eprintln!(
                "HIP_SSD_QUOTA_PASS held_bytes={} limit={} third_refused=true source_unchanged=true",
                2 * disk_bytes,
                store.max_bytes()
            );
        }
        let before = reserved();
        drop(image);
        assert_eq!(before - reserved(), host_bytes as u64);
        let before = reserved();
        assert!(disk.load_host_image(model, Some(&cancel)).is_err());
        assert_eq!(reserved(), before);
        // Actual original host admission exhausted. No file consumption or
        // partial host publication on failure.
        let hold = arbiter
            .admit(
                &host,
                ResourceOwner::new("reference64", "ssd-load-pressure").unwrap(),
                &[AllocationRequest {
                    kind: AllocationClass::Scratch,
                    bytes: arbiter.snapshot(&host).unwrap().remaining,
                }],
            )
            .unwrap();
        assert!(matches!(
            disk.load_host_image(model, None),
            Err(crate::Error::Resource(_))
        ));
        drop(hold);
        assert_eq!(reserved(), before);
        assert_eq!(store.reserved_bytes(), disk_bytes);
        disk.advise_drop_cache().unwrap();
        let start = Instant::now();
        let reloaded = disk.load_host_image(model, None).unwrap();
        let read_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(reserved() - before, host_bytes as u64);
        assert_eq!(reloaded.payload_bytes(), payload);
        assert_eq!(reloaded.state_identity(), model.state_identity().unwrap());
        let before = reserved();
        let peer = disk.clone();
        drop(disk);
        assert_eq!(store.reserved_bytes(), disk_bytes);
        assert_eq!(reserved(), before);
        drop(peer);
        assert_eq!(store.reserved_bytes(), 0);
        assert_eq!(before - reserved(), meta as u64);
        assert_eq!(
            std::fs::read_dir(std::env::var_os("ZG_SSD_IMAGE_DIR").unwrap())
                .unwrap()
                .count(),
            0
        );

        let mut restored = model.session().await.unwrap();
        let start = Instant::now();
        restored.restore_host_image(&reloaded, None).await.unwrap();
        let restore_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(domains(&restored, target, plan).await, original);
        assert_eq!(reference64_finish(&mut restored, plan, ids).await, expected);
        drop((restored, reloaded));
        let mut fresh = model.session().await.unwrap();
        let start = Instant::now();
        reference64_state_only_until(&mut fresh, plan, ids, target).await;
        let prefill_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(domains(&fresh, target, plan).await, original);
        assert_eq!(reference64_finish(&mut fresh, plan, ids).await, expected);
        drop(fresh);
        let pool = model.paged_pool_snapshot().unwrap().unwrap();
        assert_eq!(pool.allocated_pages, pool.idle_pages);
        assert_eq!(pool.vector_allocated_sets, pool.vector_idle_sets);
        eprintln!(
            "HIP_SSD_IMAGE_PASS frontier={target} payload={payload} disk_reserved={disk_bytes} disk_allocated={physical} metadata_host={meta} host_image={host_bytes} export_ms={export_ms:.3} write_sync_ms={write_ms:.3} advised_read_ms={read_ms:.3} restore_ms={restore_ms:.3} prefill_ms={prefill_ms:.3} domains={} logits={} original_dropped=true host_refusal=true cancellation=true disk_retired=true",
            original.len(),
            expected.1.len()
        );
    }
}
