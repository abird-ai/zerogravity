//! Qwen host/reference driver over the original physical probes.
use super::*;
use zerogravity_gpu::qualification::resident::prefill::*;

/// Compare the same source and initialized workspace. Single-token
/// submissions cannot use a prompt tile, even on the candidate model.
pub async fn qualify_word_prefill(
    device: Device,
    path: &Path,
    config: &Path,
    provider_cap: usize,
    device_cap: u64,
) -> Result<()> {
    let source = LoadedQwenModel::open(path, config)?;
    let plan = source.forward_plan(512, true, false)?;
    let mut cpu = source.new_reference_session()?;
    let resident = ResidentModel::qualification_load_word_prefill(
        device,
        source,
        plan,
        provider_cap,
        device_cap,
    )
    .await?;
    let key = resident.qualification().physical_key();
    let result = async {
        let width = resident
            .qualification_prompt_width()
            .ok_or_else(|| Error::State("missing CUDA word tile".into()))?;
        let mut serial = resident.session().await?;
        let mut tiled = resident.session().await?;
        let service = resident.qualification();
        let baseline = service.resident_bytes()?;
        let uploads = service.uploaded_value_bytes();
        let before = tiled.binding();
        drop(tiled.prepare(&[7, 13], false).await?);
        if tiled.binding() != before || service.resident_bytes()? != baseline {
            return Err(Error::State(
                "discarded prompt changed root or retained storage".into(),
            ));
        }

        // 8+4+2 at full width, a nonzero-frontier state-only tile with a scalar
        // tail, then a readout from the continued state.
        let prompt: Vec<u32> = (0..14).map(|i| 37 * i + 23).collect();
        for (tokens, logits, flights) in [
            (prompt.as_slice(), true, 1),
            (&[17, 11, 5][..], false, 2),
            (&[19][..], true, 1),
        ] {
            let before = tiled.binding();
            let read = if logits {
                tiled.forward(tokens, false).await?
            } else {
                tiled.prefill_without_logits(tokens, false).await?
            };
            publication(before, tiled.binding(), tokens.len() as u64)?;
            if read.state_only_steps != tokens.len() - usize::from(logits)
                || read.logit_steps != usize::from(logits)
                || read.chunk_bytes != (flights + read.logits.len()) * 4
                || (!logits && !read.logits.is_empty())
            {
                return Err(Error::State("word prompt flight/readout coverage".into()));
            }
            for (i, &token) in tokens.iter().enumerate() {
                if logits && i + 1 == tokens.len() {
                    let control = serial.forward(&[token], false).await?;
                    exact(&control.logits, &read.logits, "serial vs word prompt")?;
                    exact(
                        &cpu.forward(token)?,
                        &read.logits,
                        "reference vs word prompt",
                    )?;
                } else {
                    serial.prefill_without_logits(&[token], false).await?;
                    cpu.prefill_chunk_without_logits(&[token])?;
                }
            }
            let state = tiled.snapshot().read_domains().await?;
            compare_domains(&serial.snapshot().read_domains().await?, &state)?;
            compare_domains(&cpu.snapshot().domain_values(), &state)?;
            if service.pending_events()? != 0
                || service.uploaded_value_bytes() != uploads
                || service.resident_bytes()? != baseline
            {
                return Err(Error::State("word prompt resources or warm uploads".into()));
            }
        }
        Ok::<_, Error>(width)
    }
    .await;
    let shutdown = resident.shutdown_tensor_source().await;
    let width = result?;
    shutdown?;
    let budget =
        zerogravity_core::resource_arbiter::ResourceArbiter::process_shared().snapshot(&key)?;
    if budget.reserved != 0 || budget.fenced {
        return Err(Error::State("word prompt physical retirement".into()));
    }
    println!(
        "CUDA_WORD_PREFILL_PASS tile_rows={width} serial=exact reference=exact domains=exact discard=clean continuation=exact physical_reserved=0"
    );
    Ok(())
}

/// Must run immediately after load, before any vocabulary suffix/greedy launch.
pub(super) async fn qualify(
    resident: &Arc<ResidentModel>,
    model: &Arc<LoadedQwenModel>,
) -> Result<()> {
    if resident.qualification().source_identity() != model.source_identity()
        || resident.state_requirements().len() != 42
    {
        return Err(Error::State(
            "H17 source/state-domain qualification binding".into(),
        ));
    }
    let vocabulary_kind = model.tensor_info("token_embd.weight")?.kind;
    let cuda_blocks = resident.is_cuda_service();
    // CUDA block prepare1 + composites1 reduces this exact suffix to12.
    let expected_savings = match (vocabulary_kind, cuda_blocks) {
        (
            zerogravity_core::encoding::StoredTensorEncoding::Quantized(
                zerogravity_core::encoding::QuantScheme::Q8_0,
            )
            | zerogravity_core::encoding::StoredTensorEncoding::Quantized(
                zerogravity_core::encoding::QuantScheme::Q6K,
            ),
            true,
        ) => 12,
        (
            zerogravity_core::encoding::StoredTensorEncoding::Quantized(
                zerogravity_core::encoding::QuantScheme::Q8_0,
            ),
            false,
        ) => 17,
        (
            zerogravity_core::encoding::StoredTensorEncoding::Quantized(
                zerogravity_core::encoding::QuantScheme::Q6K,
            ),
            false,
        ) => 15,
        _ => {
            return Err(Error::Unsupported(
                "H17 vocabulary source codec is not qualified".into(),
            ));
        }
    };
    let original_bytes = resident.qualification().resident_bytes()?;
    let cold_uploads = resident.qualification().uploaded_value_bytes();
    let (source_signature, source_bytes) = resident.qualification_source_signature().await?;
    if source_signature
        .iter()
        .map(|(_, bytes)| *bytes)
        .sum::<usize>()
        != source_bytes
        || cold_uploads != source_bytes as u64
    {
        return Err(Error::State(
            "H17 requires one cold source upload before session initialization".into(),
        ));
    }
    let (tail_outputs, skipped_leases) = cold_suffix(resident).await?;
    let mut cpu = zerogravity_model_qwen35::QwenDenseCpu::from_shared(model.clone())?;
    let mut session = resident.session().await?;
    let warm_uploads = resident.qualification().uploaded_value_bytes();
    if warm_uploads.checked_sub(cold_uploads) != Some(resident.state_bytes() as u64) {
        return Err(Error::State(
            "H17 cold session upload exceeded its zero-state allocation".into(),
        ));
    }
    let initial = session.binding();
    if initial.root() != 0 || initial.frontier() != 0 || initial.session_epoch() != 0 {
        return Err(Error::State("H17 cold session root is not initial".into()));
    }
    let mut state_dispatches = 0;
    let mut compared_trace = 0;
    for token in [11, 353] {
        let (_, draft, trace) = cpu.next_logits_with_layer_trace(token)?;
        if trace.iter().filter(|o| o.stage == "final_norm").count() != 1 {
            return Err(Error::State(
                "H17 CPU full trace lacks its one optional final norm".into(),
            ));
        }
        let before = session.binding();
        let actual = session.prefill_without_logits(&[token], true).await?;
        if state_dispatches == 0 {
            state_dispatches = actual.dispatches;
        }
        if state_dispatches == 0 {
            return Err(Error::State("H17 state prefix launched no GPU work".into()));
        }
        state_receipt(&actual, 1, state_dispatches, true)?;
        if actual.chunk_bytes != actual.bytes {
            return Err(Error::State("H17 single-step readback sum".into()));
        }
        publication(before, session.binding(), 1)?;
        compare_domains(&draft.domain_values(), &actual.domains)?;
        compared_trace += observations(&trace, &actual.observations, true)?;
        cpu.commit(draft)?;
        cold_suffix(resident).await?;
        println!(
            "H17_RESIDENT_STATE_ONLY_TOKEN_PASS token={token} frontier={} dispatches={} final_step_readback_bytes={} logits_absent=true all42_domains=exact ordered_trace=exact skipped_tail_outputs_uninitialized={tail_outputs} skipped_mutable_leases_uninitialized={skipped_leases}",
            session.binding().frontier(),
            actual.dispatches,
            actual.bytes
        );
    }
    let (expected, draft, trace) = cpu.next_logits_with_layer_trace(17)?;
    let before = session.binding();
    let actual = session.forward(&[17], true).await?;
    publication(before, session.binding(), 1)?;
    exact(&expected, &actual.logits, "H17 first full suffix logits")?;
    compare_domains(&draft.domain_values(), &actual.domains)?;
    compared_trace += observations(&trace, &actual.observations, false)?;
    cpu.commit(draft)?;
    let full_dispatches = actual.dispatches;
    if full_dispatches.checked_sub(state_dispatches) != Some(expected_savings)
        || actual.state_only_steps != 0
        || actual.logit_steps != 1
        || actual.device_token.is_some()
    {
        return Err(Error::State(format!(
            "H17 physical vocabulary suffix dispatch saving differs: codec={vocabulary_kind:?} cuda_blocks={cuda_blocks} full={full_dispatches} state={state_dispatches} observed={:?} expected={expected_savings} state_only_steps={} logit_steps={} device_token={}",
            full_dispatches.checked_sub(state_dispatches),
            actual.state_only_steps,
            actual.logit_steps,
            actual.device_token.is_some()
        )));
    }
    resident.qualification_require_initialized_suffix().await?;
    drop(actual);
    let saved = session.snapshot();
    let saved_cpu = cpu.snapshot();
    let (expected_final, expected_trace) =
        cpu.prefill_transaction_with_layer_trace(&[42, 77, 19])?;
    let expected_domains = cpu.snapshot().domain_values();
    let before = session.binding();
    let atomic = session.forward(&[42, 77, 19], true).await?;
    publication(before, session.binding(), 3)?;
    exact(
        &expected_final,
        &atomic.logits,
        "H17 atomic nonzero prefill logits",
    )?;
    compare_domains(&expected_domains, &atomic.domains)?;
    compared_trace += observations(&expected_trace, &atomic.observations, false)?;
    if atomic.dispatches != 2 * state_dispatches + full_dispatches
        || atomic.state_only_steps != 2
        || atomic.logit_steps != 1
        || atomic.chunk_bytes != atomic.bytes + 8
    {
        return Err(Error::State(
            "H17 atomic prefill launched/read optional suffixes".into(),
        ));
    }
    let atomic_dispatches = atomic.dispatches;
    let atomic_bytes = atomic.chunk_bytes;
    let atomic_last_bytes = atomic.bytes;
    drop(atomic);
    println!(
        "H17_RESIDENT_ATOMIC_PREFILL_PASS tokens=3 state_only_steps=2 logit_steps=1 dispatches={atomic_dispatches} skipped_dispatches={} chunk_readback_bytes={atomic_bytes} final_step_readback_bytes={atomic_last_bytes} intermediate_status_readback_bytes=8 root_increment=1 all42_domains=exact last_token_trace=exact",
        2 * expected_savings
    );

    let before = session.binding();
    session.restore(&saved)?;
    restoration(before, session.binding(), saved.binding())?;
    cpu.restore(&saved_cpu)?;
    let before = session.binding();
    let prefix = session.prefill_without_logits(&[42, 77], false).await?;
    state_receipt(&prefix, 2, 2 * state_dispatches, false)?;
    publication(before, session.binding(), 2)?;
    cpu.prefill_chunk_without_logits(&[42, 77])?;
    compare_domains(
        &cpu.snapshot().domain_values(),
        &session.snapshot().read_domains().await?,
    )?;
    let prefix_bytes = prefix.chunk_bytes;
    let prefix_dispatches = prefix.dispatches;
    drop(prefix);
    let (expected, draft, trace) = cpu.next_logits_with_layer_trace(19)?;
    let before = session.binding();
    let segmented = session.forward(&[19], true).await?;
    publication(before, session.binding(), 1)?;
    exact(
        &expected,
        &segmented.logits,
        "H17 segmented CPU replay logits",
    )?;
    exact(
        &expected_final,
        &segmented.logits,
        "H17 atomic/segmented replay logits",
    )?;
    compare_domains(&expected_domains, &segmented.domains)?;
    compare_domains(&draft.domain_values(), &segmented.domains)?;
    compared_trace += observations(&trace, &segmented.observations, false)?;
    compared_trace += observations(&expected_trace, &segmented.observations, false)?;
    cpu.commit(draft)?;
    if segmented.dispatches != full_dispatches
        || segmented.state_only_steps != 0
        || segmented.logit_steps != 1
        || prefix_dispatches + segmented.dispatches != atomic_dispatches
        || prefix_bytes + segmented.chunk_bytes != atomic_bytes
        || segmented.chunk_bytes != segmented.bytes
    {
        return Err(Error::State(
            "H17 segmented prefill scheduling/readback differs".into(),
        ));
    }
    let replay = session.binding();
    drop(segmented);
    println!(
        "H17_RESIDENT_SEGMENTED_PREFILL_PASS prefix_tokens=2 prefix_state_only_steps=2 prefix_chunk_readback_bytes={prefix_bytes} logits_tokens=1 exact_atomic_replay=true all42_domains=exact ordered_trace=exact final_frontier={} restored_session_epoch={} publishes=2",
        replay.frontier(),
        replay.session_epoch()
    );

    let before = session.binding();
    session.restore(&saved)?;
    restoration(before, session.binding(), saved.binding())?;
    let before = session.binding();
    let prepared = session.qualification_prepare_state_only(&[42, 77]).await?;
    state_receipt(
        &prepared.qualification_readback(),
        2,
        2 * state_dispatches,
        false,
    )?;
    if session.binding() != before || prepared.qualification_expected_root() != before.root() {
        return Err(Error::State(
            "H17 private state-only Ready mutated visible root".into(),
        ));
    }
    session.restore(&saved)?;
    let restored = session.binding();
    restoration(before, restored, saved.binding())?;
    if session.commit(prepared).is_ok() || session.binding() != restored {
        return Err(Error::State(
            "H17 stale state-only actual Ready published after restore".into(),
        ));
    }
    compare_domains(
        &saved_cpu.domain_values(),
        &session.snapshot().read_domains().await?,
    )?;
    if resident.qualification().uploaded_value_bytes() != warm_uploads
        || resident.qualification().pending_events()? != 0
    {
        return Err(Error::State(
            "H17 warm prefill uploaded values or leaked physical events".into(),
        ));
    }
    drop(saved);
    drop(session);
    if resident.qualification().resident_bytes()? != original_bytes {
        return Err(Error::State(
            "H17 completed private/root state leaked admission".into(),
        ));
    }
    let (signature, bytes) = resident.qualification_source_signature().await?;
    if signature != source_signature || bytes != source_bytes {
        return Err(Error::State(
            "H17 source lease identity/bytes changed".into(),
        ));
    }
    resident.qualification().ensure_usable()?;
    println!(
        "H17_RESIDENT_PREFILL_PASS physical={:?} state_dispatches={state_dispatches} full_dispatches={full_dispatches} saved_dispatches_per_state_token={expected_savings} compared_trace_f32={compared_trace} cold_source_uploaded_bytes={cold_uploads} source_lease_bytes={source_bytes} cold_session_zero_state_uploaded_bytes={} warm_value_uploads=0 private_actual_ready_preserves_root=true stale_state_only_ready_after_restore=refused restored_state=exact final_resident_bytes={original_bytes} pending_events=0",
        resident.qualification().physical_key(),
        warm_uploads - cold_uploads
    );
    Ok(())
}
