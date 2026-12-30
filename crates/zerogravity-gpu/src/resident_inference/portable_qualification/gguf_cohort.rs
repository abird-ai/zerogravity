//! One packed decode width per process. The oracle is isolated HIP, not CPU parity.
use super::super::fused_greedy_qualification as greedy;
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Probe {
    Decode(usize),
    #[cfg(feature = "hardware-abort-probe")]
    Abort,
}

pub(super) fn probe() -> Result<Option<Probe>> {
    match std::env::var("ZEROGRAVITY_TEST_GGUF_COHORT").as_deref() {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Ok("2") => Ok(Some(Probe::Decode(2))),
        Ok("4") => Ok(Some(Probe::Decode(4))),
        Ok("8") => Ok(Some(Probe::Decode(8))),
        #[cfg(feature = "hardware-abort-probe")]
        Ok("abort") => Ok(Some(Probe::Abort)),
        _ => Err(Error::InvalidInput(
            "unsupported packed cohort probe".into(),
        )),
    }
}

#[cfg(feature = "hardware-abort-probe")]
pub(super) async fn abort(model: Arc<ResidentModel>) -> Result<()> {
    use crate::physical_quarantine::quarantined_handles_for;
    let mut sessions = [model.session().await?, model.session().await?];
    let left = sessions[0].forward_greedy(&greedy::IDS[..1]).await?;
    let right = sessions[1].forward_greedy(&greedy::IDS[..2]).await?;
    let rows = [
        (&sessions[0], left.device_token.as_ref().unwrap()),
        (&sessions[1], right.device_token.as_ref().unwrap()),
    ];
    let before = greedy::roots(&sessions);
    let service = &model.service;
    let quarantine = quarantined_handles_for(service.client())?;
    let retained = drop_after_launch(
        &model,
        model.prepare_device_tokens_fused_cohort_admitted(&rows),
    )
    .await?;
    greedy::unchanged(&sessions, &before)?;
    assert!(service.ensure_usable().is_err());
    assert!(service.pending_events()? > 0);
    assert!(quarantined_handles_for(service.client())? >= quarantine + retained);
    let budget = ResourceArbiter::process_shared().snapshot(&service.physical_key())?;
    assert!(budget.fenced && budget.reserved >= service.capacity() as u64);
    eprintln!(
        "HIP_GGUF_COHORT_UNKNOWN retained={retained} fenced=true unpublished=true; process retirement required"
    );
    Ok(())
}

fn private_ready(
    ready: &PreparedResidentCohort,
    sessions: &[ResidentSession],
    before: &[RootBinding],
    sampler: usize,
) -> Result<()> {
    greedy::unchanged(sessions, before)?;
    assert_eq!(ready.len(), sessions.len());
    assert_eq!(ready.prior_frontier(), None);
    assert!(
        ready
            .prior_frontiers()
            .eq(before.iter().map(|root| root.frontier()))
    );
    assert!(ready.fused_dispatches() > 0 && ready.fused_dispatches() < ready.dispatches());
    assert_eq!(ready.native_greedy_dispatches(), sampler);
    for row in &ready.prepared {
        assert_eq!(row.readback.logit_steps, 1);
        assert_eq!(row.readback.device_token.is_some(), sampler != 0);
        if let Some(token) = &row.readback.device_token {
            assert!(token.producer.is_none());
        }
    }
    Ok(())
}

async fn same_state(sessions: &[ResidentSession], isolated: &[ResidentSession]) -> Result<()> {
    assert_eq!(sessions.len(), isolated.len());
    // Read one pair at a time under the existing host scratch, including at 27B.
    for (session, single) in sessions.iter().zip(isolated) {
        assert_eq!(session.binding().frontier(), single.binding().frontier());
        let expected = single.snapshot().read_domains().await?;
        assert_eq!(expected.len(), single.model.states.len());
        compare_domains(&expected, &session.snapshot().read_domains().await?)?;
    }
    Ok(())
}

async fn reject_packet(
    model: &Arc<ResidentModel>,
    rows: &[(&ResidentSession, &ResidentToken)],
) -> Result<()> {
    let queue = model.service.queue().stats()?;
    let bytes = model.service.resident_bytes()?;
    assert!(matches!(
        model
            .prepare_device_tokens_fused_cohort_admitted(rows)
            .await,
        Err(Error::State(_))
    ));
    assert_eq!(model.service.queue().stats()?, queue);
    greedy::quiet(model, bytes)
}

async fn abandon(
    model: &Arc<ResidentModel>,
    sessions: &[ResidentSession],
    packets: &[ResidentToken],
) -> Result<()> {
    let before = greedy::roots(sessions);
    let bytes = model.service.resident_bytes()?;
    let mut rows = sessions.iter().zip(packets).collect::<Vec<_>>();
    rows[0].1 = &packets[1];
    rows[1].1 = &packets[0];
    reject_packet(model, &rows).await?;
    rows[0].1 = &packets[0];
    rows[1].1 = &packets[1];

    // Exhaust staging headroom on the real PCI ledger, not by allocating GiBs of filler.
    let queue = model.service.queue().stats()?;
    let available = model.service.budget().remaining()?;
    let pressure = ResourceArbiter::process_shared().admit(
        &model.service.physical_key(),
        ResourceOwner::new("gguf", "cohort-pressure")?,
        &[AllocationRequest {
            kind: AllocationClass::Scratch,
            bytes: available,
        }],
    )?;
    assert!(
        model
            .prepare_device_tokens_fused_cohort_admitted(&rows)
            .await?
            .is_none()
    );
    drop(pressure);
    assert_eq!(model.service.budget().remaining()?, available);
    assert_eq!(model.service.queue().stats()?, queue);
    greedy::unchanged(sessions, &before)?;
    greedy::quiet(model, bytes)?;

    let ready = model
        .prepare_device_tokens_fused_cohort_admitted(&rows)
        .await?
        .expect("fits after pressure release");
    private_ready(&ready, sessions, &before, greedy::SAMPLER_DISPATCHES)?;
    drop(ready);
    greedy::unchanged(sessions, &before)?;
    greedy::quiet(model, bytes)
}

pub(super) async fn check(model: Arc<ResidentModel>, width: usize) -> Result<()> {
    assert!(model.supports_packed_cohort());
    let service = model.service.clone();
    let key = service.physical_key();
    let baseline = service.resident_bytes()?;
    let mut sessions: Vec<ResidentSession> = Vec::with_capacity(width);
    let mut isolated = Vec::with_capacity(width);
    for row in 0..width {
        // Preserve unequal frontiers while exercising shared prior leases.
        let fork = width > 2 && row == 1;
        let history = if fork { 1 } else { row + 1 };
        let prompt = &greedy::IDS[greedy::IDS.len() - history..];
        let mut session = model.session().await?;
        let mut single = model.session().await?;
        if fork {
            session.fork_shared_prefix(&sessions[0].snapshot())?;
        } else {
            session.prefill_without_logits(prompt, false).await?;
        }
        single.prefill_without_logits(prompt, false).await?;
        sessions.push(session);
        isolated.push(single);
    }
    let saved = sessions
        .iter()
        .map(ResidentSession::snapshot)
        .collect::<Vec<_>>();
    let before = greedy::roots(&sessions);
    let ids = &greedy::IDS[..width];
    let rows = sessions.iter().zip(ids.iter().copied()).collect::<Vec<_>>();
    let ready = model.prepare_logits_fused_cohort(&rows).await?;
    private_ready(&ready, &sessions, &before, 0)?;
    let projections = ready.fused_dispatches();
    let reads = ready.commit(&mut sessions.iter_mut().collect::<Vec<_>>())?;
    greedy::publication(&before, &sessions)?;
    let mut expected = Vec::with_capacity(width);
    for ((single, &id), read) in isolated.iter_mut().zip(ids).zip(&reads) {
        let logits = single.forward(&[id], false).await?.logits;
        assert_eq!(logits.len(), model.vocab as usize);
        exact_words(&logits, &read.logits, "packed decode logits")?;
        expected.push(greedy::greedy(&logits)?);
    }
    same_state(&sessions, &isolated).await?;

    // Reissue the same teacher step on B1 to obtain genuine root-bound input packets.
    let mut seeds = Vec::with_capacity(width);
    for ((session, prior), &id) in sessions.iter_mut().zip(saved).zip(ids) {
        session.restore(&prior)?;
        seeds.push(session.forward_greedy(&[id]).await?);
    }
    let mut packets = greedy::packets(seeds, &sessions, &expected)?;
    let uploads = service.uploaded_value_bytes();
    abandon(&model, &sessions, &packets).await?;
    same_state(&sessions, &isolated).await?;

    // Retry the discarded step, then feed its own device outputs back through the tile.
    for step in 0..2 {
        let before = greedy::roots(&sessions);
        let mut inputs = packets.clone();
        if step == 1 {
            // A host mirror must not select the source embedding in place of the packet.
            inputs[0].id ^= 1;
        }
        let rows = sessions.iter().zip(&inputs).collect::<Vec<_>>();
        let ready = model
            .prepare_device_tokens_fused_cohort_admitted(&rows)
            .await?
            .expect("packed feedback admission");
        private_ready(&ready, &sessions, &before, greedy::SAMPLER_DISPATCHES)?;
        assert_eq!(ready.fused_dispatches(), projections);
        let sampler = ready.native_greedy_dispatches();
        let reads = ready.commit(&mut sessions.iter_mut().collect::<Vec<_>>())?;
        greedy::publication(&before, &sessions)?;
        expected.clear();
        for (single, input) in isolated.iter_mut().zip(&packets) {
            let logits = single.forward(&[input.id], false).await?.logits;
            expected.push(greedy::greedy(&logits)?);
        }
        let next = greedy::packets(reads, &sessions, &expected)?;
        let published = greedy::roots(&sessions);
        let mut stale = sessions.iter().zip(&next).collect::<Vec<_>>();
        stale[width - 1].1 = &packets[width - 1];
        reject_packet(&model, &stale).await?;
        greedy::unchanged(&sessions, &published)?;
        same_state(&sessions, &isolated).await?;
        packets = next;
        eprintln!(
            "HIP_GGUF_COHORT step={step} width={width} logits={} domains={} fused_projections={projections} sampler={sampler}",
            model.vocab,
            model.states.len()
        );
    }
    assert_eq!(service.uploaded_value_bytes(), uploads);
    drop((packets, sessions, isolated));
    greedy::quiet(&model, baseline)?;
    service.ensure_usable()?;
    drop(model);
    assert_eq!(service.resident_bytes()?, 0);
    drop(service);
    let released = ResourceArbiter::process_shared().snapshot(&key)?;
    assert!(!released.fenced && released.reserved == 0);
    Ok(())
}
