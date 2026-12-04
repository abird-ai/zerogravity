//! Compact large-source composition check; CPU model agreement is not CUDA vendor parity.
use super::*;
use crate::text_invocations_reference::Expected;

fn state_digest(domains: &[(StateSlot, Vec<f32>)]) -> Result<String> {
    let mut hash = Sha256::new();
    for (slot, words) in domains {
        hash.update(format!("{slot:?}:{}", words.len()));
        for word in words {
            ensure(word.is_finite(), "finite composed state")?;
            hash.update(word.to_bits().to_le_bytes());
        }
    }
    Ok(format!("{:x}", hash.finalize()))
}

#[test]
#[ignore = "approved large source on owned CUDA; grouped heads, genuine prefill/decode, immutable prior"]
fn large_source_prefill_and_decode() -> Result<()> {
    ensure(!cfg!(debug_assertions), "release composition required")?;
    let source = env("ZG_QWEN35_MODEL_DIR")?;
    let reference = env("ZG_QWEN35_LARGE_REFERENCE")?;
    let arbiter = ResourceArbiter::process_shared();
    let host = PhysicalDeviceKey::new("host", "zerogravity-qwen35-cuda-ordinary")?;
    arbiter.register_matching(host.clone(), (qwen35_cuda::HOST_MIB * MIB) as u64)?;
    let _support = arbiter.admit(
        &host,
        ResourceOwner::new("cuda-composition", "reference-state")?,
        &[AllocationRequest {
            kind: AllocationClass::Scratch,
            bytes: 768 * MIB as u64,
        }],
    )?;
    let expected = Expected::open_pinned(
        &reference,
        "Qwen/Qwen3.8-27B",
        "f226ad211bc3ded7377046ef777186950ae3d2a0c3957449da7e5e5066f958cf",
        None,
        false,
    )?;
    block_on(async {
        let now = Instant::now();
        let model = Model::load(
            Device::cuda(0).map_err(|e| fail(e.to_string()))?,
            &source,
            1024,
            qwen35_cuda::HOST_MIB,
            qwen35_cuda::PROVIDER_MIB * MIB,
            (qwen35_cuda::DEVICE_MIB * MIB) as u64,
            None,
        )
        .await?;
        println!(
            "CUDA_COMPOSITION_LOADED elapsed_ms={} family={} groups={}/{}",
            now.elapsed().as_millis(),
            model.source_metadata().family,
            model.model_profile().key_heads(),
            model.model_profile().value_heads()
        );
        let result: Result<()> = async {
            let metadata = model.source_metadata();
            expected.require_source_identity(metadata.repository, metadata.revision)?;
            ensure(model.model_profile().key_heads() == 16
                && model.model_profile().value_heads() == 48, "approved grouped source")?;
            let mut session = model.session().await?;
            let mut selected = None;
            for (step, call) in expected.calls().iter().take(3).enumerate() {
                ensure(call.key() == (0, 0, step), "original first trajectory")?;
                let ids = call.input_ids.as_slice();
                if let Some(previous) = selected { ensure(ids == [previous], "genuine greedy feedback")?; }
                let prior = session.snapshot();
                let domains = prior.read_domains().await?;
                let before = state_digest(&domains)?;
                let history: BTreeMap<_, _> = domains.into_iter()
                    .filter(|(slot, _)| step != 0 && matches!(slot, StateSlot::Conv(_)))
                    .collect();
                let now = Instant::now();
                let output = session.forward(if step == 0 { InvocationPhase::Prefill } else { InvocationPhase::Decode }, ids, true).await?;
                ensure(output.logits.len() == model.model_profile().vocabulary_size()
                    && output.logits.iter().all(|x| x.is_finite()), "complete finite logits")?;
                let token = output.logits.iter().enumerate().fold((0, f32::NEG_INFINITY),
                    |best, (i, &x)| if x > best.1 { (i, x) } else { best }).0 as u32;
                selected = Some(token);
                ensure(before == state_digest(&prior.read_domains().await?)?, "prior state immutable")?;
                let state = session.snapshot().read_domains().await?;
                ensure(state.len() == model.model_profile().state_domains()
                    && state.iter().all(|(_, words)| words.iter().any(|&x| x != 0.0)), "all composed state domains populated")?;
                if step != 0 {
                    ensure(ids.len() == 1 && !history.is_empty(), "single-token history shift")?;
                    for (slot, old) in history {
                        let (_, new) = state.iter().find(|(key, _)| *key == slot)
                            .ok_or_else(|| fail("missing committed convolution history"))?;
                        ensure(old.len() == new.len() && old.len().is_multiple_of(3), "Conv3 extent")?;
                        for (channel, (a, b)) in old.chunks_exact(3).zip(new.chunks_exact(3)).enumerate() {
                            if a[1].to_bits() != b[0].to_bits() || a[2].to_bits() != b[1].to_bits() {
                                return Err(fail(format!("{slot:?} channel {channel}: decode did not shift Conv3 by one frame")));
                            }
                        }
                    }
                }
                let state_hash = state_digest(&state)?;
                let metrics = expected.measure_cuda_cross_profile(
                    call,
                    &output.logits,
                    &state,
                    model.context_capacity_tokens(),
                )?;
                ensure(
                    metrics.logits.actual_energy > 0.0
                        && metrics.state.actual_energy > 0.0
                        && session.binding().frontier() == (47 + step) as u64,
                    "frontier and cross-profile numerical energy",
                )?;
                println!("CUDA_COMPOSITION_CALL step={step} selected={token} expected={} domains={} prior_unchanged=true state_sha256={state_hash} cpu_logit_words={} cpu_logit_nmse={} cpu_logit_max_abs={} cpu_state_words={} cpu_state_nmse={} cpu_state_max_abs={} runtime_checked_kv_tail_words={} elapsed_ms={} cross_profile=true same_contract_reference=false vendor_bitwise_parity=false full_reference_acceptance=false",
                    call.selected, state.len(), metrics.logits.words, metrics.logits.nmse(), metrics.logits.max_abs,
                    metrics.state.words, metrics.state.nmse(), metrics.state.max_abs, metrics.state_tail_words,
                    now.elapsed().as_millis());
                ensure(call.selected == token, "independent original greedy IDs")?;
            }
            Ok(())
        }.await;
        if let Err(error) = &result {
            println!("CUDA_COMPOSITION_FAILURE error={error:?}");
        }
        let closed = model.shutdown().await;
        if let Err(error) = &closed {
            println!("CUDA_COMPOSITION_CLOSE_ERROR error={error:?}");
        }
        println!(
            "CUDA_COMPOSITION_CLOSED closed={} model_ids_match={} vendor_bitwise_parity=false",
            closed.is_ok(),
            result.is_ok()
        );
        result.and(closed)
    })
}

#[test]
#[ignore = "owned CUDA, original 0.8B full-forward source and pinned populated CPU archive; cross-profile diagnostic"]
fn populated_1k_cross_profile() -> Result<()> {
    ensure(!cfg!(debug_assertions), "release composition required")?;
    let source = env("ZG_QWEN35_MODEL_DIR")?;
    let reference = env("ZG_QWEN35_POPULATED_REFERENCE")?;
    let expected = Expected::open_pinned(
        &reference,
        "Qwen/Qwen3.5-0.8B",
        "17f638e6617a8251342aa96b24d08819f865a6bdd8df96ed29d6bdac2e5c4016",
        None,
        true,
    )?;
    block_on(async {
        let model = Model::load(
            Device::cuda(0).map_err(|e| fail(e.to_string()))?,
            &source,
            1024,
            qwen35_cuda::HOST_MIB,
            qwen35_cuda::PROVIDER_MIB * MIB,
            (qwen35_cuda::DEVICE_MIB * MIB) as u64,
            None,
        )
        .await?;
        let result: Result<()> = async {
            let metadata = model.source_metadata();
            expected.require_source_identity(metadata.repository, metadata.revision)?;
            let geometry = model.model_profile();
            ensure(
                expected.domain_count() == geometry.state_domains()
                    && expected.plane_count() == 2 * geometry.layer_count()
                    && metadata.hidden_width == geometry.hidden_size(),
                "archive and authenticated model geometry",
            )?;
            let mut session = model.session().await?;
            let source_identity = model.plan().source().source_identity();
            ensure(session.binding().frontier() == 0, "fresh unseeded root")?;
            let mut selected = None;
            let mut same_input_history = true;
            for call in expected.calls().iter().filter(|c| c.repeat == 0 && c.case == 0) {
                ensure(session.binding().frontier() == call.position as u64,
                    "actual original pre-call frontier")?;
                // Never teacher-force CPU output after CUDA's greedy path diverges.
                let ids = if call.phase == "decode" {
                    std::slice::from_ref(selected.as_ref().ok_or_else(|| fail("missing CUDA feedback"))?)
                } else {
                    call.input_ids.as_slice()
                };
                same_input_history &= ids == call.input_ids;
                let output = session.forward(
                    if call.phase == "prefill" { InvocationPhase::Prefill } else { InvocationPhase::Decode },
                    ids,
                    call.checkpoint,
                ).await?;
                let frontier = session.binding().frontier();
                ensure(frontier == (call.position + call.rows) as u64
                    && session.binding().source() == source_identity,
                    "actual committed frontier and original source")?;
                if call.checkpoint {
                    let state = session.snapshot().read_domains().await?;
                    let metrics = expected.measure_cuda_cross_profile(
                        call, &output.logits, &state, model.context_capacity_tokens(),
                    )?;
                    let (token, _) = zerogravity::numerics::greedy_finite(&output.logits)?;
                    selected = Some(token);
                    println!("CUDA_POPULATED_CHECKPOINT frontier={frontier} selected={token} expected={} same_input_history={same_input_history} domains={} logit_words={} logit_nmse={} logit_max_abs={} state_words={} state_nmse={} state_max_abs={}",
                        call.selected, state.len(), metrics.logits.words, metrics.logits.nmse(),
                        metrics.logits.max_abs, metrics.state.words, metrics.state.nmse(), metrics.state.max_abs);
                }
            }
            ensure(session.binding().frontier() == 1024, "actual final 1K frontier")?;
            expected.unchanged()
        }.await;
        let closed = model.shutdown().await;
        println!(
            "CUDA_POPULATED_CLOSED trajectory={result:?} joined_shutdown={closed:?} feedback=cuda_greedy cross_profile=true full_reference_acceptance=false"
        );
        result.and(closed)
    })
}

#[cfg(feature = "serve")]
#[path = "qwen_cuda_serving.rs"]
mod serving;
