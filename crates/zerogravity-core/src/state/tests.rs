use super::*;
use crate::resource_arbiter::{
    AllocationClass, AllocationRequest, GlobalResourceLease, PhysicalDeviceKey, ResourceArbiter,
    ResourceOwner,
};
use std::collections::BTreeSet;

fn required() -> [(String, u64); 3] {
    [
        ("kv".into(), 1),
        ("recurrence".into(), 2),
        ("rng".into(), 3),
    ]
}

fn prepared(frontier: u64) -> Vec<PreparedDomain> {
    required()
        .into_iter()
        .zip([vec![1, 2], vec![3], vec![4]])
        .map(|((name, schema), bytes)| PreparedDomain {
            name,
            schema,
            bytes,
            frontier,
        })
        .collect()
}

fn coordinator() -> TaskCoordinator {
    TaskCoordinator::new(7, required()).unwrap()
}

fn source() -> SourceIdentity {
    SourceIdentity::for_new_allocation().unwrap()
}

fn snapshot(c: &TaskCoordinator) -> (RootBinding, StateRoot, u64) {
    (c.binding(), c.root().clone(), c.output_sequence)
}

fn assert_unchanged(c: &TaskCoordinator, before: &(RootBinding, StateRoot, u64)) {
    assert_eq!(c.binding(), before.0);
    assert_eq!(c.root(), &before.1);
    assert_eq!(c.output_sequence, before.2);
    for (name, domain) in &before.1.domains {
        assert!(std::ptr::eq(
            c.root().domains[name].bytes.as_ref(),
            domain.bytes.as_ref()
        ));
    }
}

fn malformed(frontier: u64, case: usize) -> Vec<PreparedDomain> {
    let mut domains = prepared(frontier);
    match case {
        0 => {
            let _ = domains.pop();
        }
        1 => domains[2].name = "kv".into(),
        2 => domains[2].name = "unregistered".into(),
        3 => domains[1].schema = 888,
        4 => domains[2].frontier += 1,
        _ => unreachable!(),
    }
    domains
}

#[test]
fn reference_and_ordinary_sessions_share_one_identity_issuer() {
    let source = source();
    let ordinary = SessionAuthority::new(source).unwrap();
    let plain = coordinator();
    let bound = TaskCoordinator::new_source_bound(7, source, required()).unwrap();
    let sibling = TaskCoordinator::new_source_bound(7, source, required()).unwrap();
    let another_ordinary = SessionAuthority::new(source).unwrap();
    let bindings = [
        ordinary.binding(),
        plain.binding(),
        bound.binding(),
        sibling.binding(),
        another_ordinary.binding(),
    ];
    let sessions: BTreeSet<_> = bindings.iter().map(|b| b.session()).collect();
    assert_eq!(sessions.len(), bindings.len());
    assert!(sessions.iter().all(|id| id.get() != 0));
    assert_eq!(plain.coordinator_id(), plain.binding().session().get());
    assert_eq!(bound.coordinator_id(), bound.binding().session().get());
    assert_eq!(plain.source_identity(), None);
    assert_eq!(plain.binding().source(), SourceIdentity::unbound());
    assert_eq!(bound.source_identity(), Some(source));
    assert_eq!(bound.binding().source(), source);
    assert_eq!(ordinary.binding().session_epoch(), 0);
    assert!(SessionAuthority::new(SourceIdentity::unbound()).is_err());
    assert!(TaskCoordinator::new_source_bound(7, SourceIdentity::unbound(), required()).is_err());
}

#[test]
fn given_epoch_is_retained_and_multi_unit_progress_uses_one_root() {
    for epoch in [0, 7, u64::MAX] {
        let source = source();
        let mut plain = TaskCoordinator::new(epoch, required()).unwrap();
        let mut bound = TaskCoordinator::new_source_bound(epoch, source, required()).unwrap();
        for c in [&mut plain, &mut bound] {
            let initial = c.binding();
            assert_eq!(
                (initial.root(), initial.frontier(), c.epoch()),
                (0, 0, epoch)
            );
            assert!(c.begin_advance(0).is_err());
            let attempt = c.begin_advance(11).unwrap();
            assert_eq!(attempt.base(), initial);
            assert_eq!(attempt.frontier(), 11);
            assert_eq!(c.binding(), initial);
            let out = if initial.source().is_bound() {
                c.publish_source_bound(source, attempt, prepared(11), vec![42])
            } else {
                c.publish(0, 11, prepared(11), vec![42])
            }
            .unwrap();
            assert_eq!((out.root_id, out.epoch, out.sequence), (1, epoch, 1));
            assert_eq!(out.payload.as_ref(), [42]);
            let committed = c.binding();
            assert_eq!(committed.session(), initial.session());
            assert_eq!(committed.source(), initial.source());
            assert_eq!(
                (
                    committed.root(),
                    committed.frontier(),
                    committed.session_epoch()
                ),
                (1, 11, epoch)
            );
            assert_eq!((c.root().id, c.root().frontier, c.epoch()), (1, 11, epoch));
        }
        assert_eq!(plain.source_identity(), None);
        assert!(!plain.binding().source().is_bound());
    }
}

#[test]
fn atomic_three_domain_publication_shares_snapshot_bytes() {
    let mut c = coordinator();
    let before = snapshot(&c);
    assert!(
        c.publish(0, 4, malformed(4, 3), b"uncommitted".to_vec())
            .is_err()
    );
    assert_unchanged(&c, &before);
    let output = c.publish(0, 4, prepared(4), b"committed".to_vec()).unwrap();
    assert_eq!((output.epoch, output.sequence, output.root_id), (7, 1, 1));
    assert_eq!(output.payload.as_ref(), b"committed");
    assert!(before.1.domains["kv"].bytes.is_empty());
    assert_eq!(c.root().domains["kv"].bytes.as_ref(), &[1, 2]);
    let saved = c.root().clone();
    let retained = saved.domains["kv"].bytes.clone();
    assert!(std::ptr::eq(
        retained.as_ref(),
        c.root().domains["kv"].bytes.as_ref()
    ));
    let mut next = prepared(9);
    next[0].bytes = vec![8, 9, 10];
    c.publish(1, 9, next, vec![]).unwrap();
    assert_eq!((saved.id, saved.frontier), (1, 4));
    assert!(std::ptr::eq(
        saved.domains["kv"].bytes.as_ref(),
        retained.as_ref()
    ));
    assert_eq!(retained.as_ref(), &[1, 2]);
    assert_eq!(c.root().domains["kv"].bytes.as_ref(), &[8, 9, 10]);
    assert_eq!((c.binding().root(), c.binding().frontier()), (2, 9));
}

#[test]
fn generic_publication_rejects_invalid_domains_frontiers_and_stale_roots_atomically() {
    let mut c = coordinator();
    let before = snapshot(&c);
    for case in 0..5 {
        assert!(c.publish(0, 3, malformed(3, case), vec![]).is_err());
        assert_unchanged(&c, &before);
    }
    assert!(c.publish(1, 3, prepared(3), vec![]).is_err());
    assert!(c.publish(0, 0, prepared(0), vec![]).is_err());
    let attempt = c.begin_advance(3).unwrap();
    assert!(
        c.publish_source_bound(source(), attempt, prepared(3), vec![])
            .is_err()
    );
    assert_unchanged(&c, &before);
    c.publish(0, 3, prepared(3), vec![]).unwrap();
    let committed = snapshot(&c);
    for (root, frontier) in [(0, 4), (1, 3), (1, 2)] {
        assert!(
            c.publish(root, frontier, prepared(frontier), vec![])
                .is_err()
        );
        assert_unchanged(&c, &committed);
    }
}

#[test]
fn source_bound_publication_checks_actual_source_full_binding_and_all_domains() {
    let source = source();
    let mut c = TaskCoordinator::new_source_bound(7, source, required()).unwrap();
    let sibling = TaskCoordinator::new_source_bound(7, source, required()).unwrap();
    let ordinary = SessionAuthority::new(source).unwrap();
    let foreign = TaskCoordinator::new_source_bound(7, self::source(), required()).unwrap();
    let plain = coordinator();
    let before = snapshot(&c);
    let attempt = c.begin_advance(4).unwrap();
    assert!(c.publish(0, 4, prepared(4), vec![]).is_err());
    for actual_source in [self::source(), SourceIdentity::unbound()] {
        assert!(
            c.publish_source_bound(actual_source, attempt.clone(), prepared(4), vec![])
                .is_err()
        );
        assert_unchanged(&c, &before);
    }
    for foreign_attempt in [
        sibling.begin_advance(4).unwrap(),
        ordinary.begin_advance(4).unwrap(),
        foreign.begin_advance(4).unwrap(),
        plain.begin_advance(4).unwrap(),
    ] {
        assert!(
            c.publish_source_bound(source, foreign_attempt, prepared(4), vec![])
                .is_err()
        );
        assert_unchanged(&c, &before);
    }
    for case in 0..5 {
        assert!(
            c.publish_source_bound(source, attempt.clone(), malformed(4, case), vec![])
                .is_err()
        );
        assert_unchanged(&c, &before);
    }
    // A complete but uniformly wrong frontier is no substitute for the attempt.
    assert!(
        c.publish_source_bound(source, attempt.clone(), prepared(5), vec![])
            .is_err()
    );
    assert_unchanged(&c, &before);
    let out = c
        .publish_source_bound(source, attempt, prepared(4), vec![42])
        .unwrap();
    assert_eq!((out.root_id, out.sequence, out.epoch), (1, 1, 7));
    assert_eq!((c.binding().root(), c.binding().frontier()), (1, 4));
}

#[test]
fn source_bound_stale_competing_and_cloned_attempts_cannot_republish() {
    let source = source();
    let mut c = TaskCoordinator::new_source_bound(7, source, required()).unwrap();
    let initial = snapshot(&c);
    {
        let _abandoned = c.begin_advance(100).unwrap();
    }
    assert_unchanged(&c, &initial);
    let first = c.begin_advance(4).unwrap();
    let cloned = first.clone();
    let competing = c.begin_advance(7).unwrap();
    c.publish_source_bound(source, first, prepared(4), vec![1])
        .unwrap();
    let committed = snapshot(&c);
    for stale in [cloned, competing] {
        let domains = prepared(stale.frontier());
        assert!(
            c.publish_source_bound(source, stale, domains, vec![2])
                .is_err()
        );
        assert_unchanged(&c, &committed);
    }
    let retained = c.snapshot();
    let next = c.begin_advance(2).unwrap();
    let out = c
        .publish_source_bound(source, next, prepared(6), vec![3])
        .unwrap();
    assert_eq!((out.root_id, out.sequence, out.epoch), (2, 2, 7));
    assert_eq!(c.binding().frontier(), 6);
    assert_eq!(committed.1.domains["kv"].bytes.as_ref(), &[1, 2]);

    let stale = c.begin_advance(1).unwrap();
    c.restore(&retained).unwrap();
    assert_eq!((c.root().id, c.root().frontier, c.epoch()), (3, 4, 8));
    assert!(std::ptr::eq(
        c.root().domains["kv"].bytes.as_ref(),
        committed.1.domains["kv"].bytes.as_ref()
    ));
    let restored = snapshot(&c);
    let sibling = TaskCoordinator::new_source_bound(7, source, required()).unwrap();
    assert!(c.restore(&sibling.snapshot()).is_err());
    assert!(
        c.publish_source_bound(source, stale, prepared(7), vec![])
            .is_err()
    );
    let retry = c.begin_advance(2).unwrap();
    assert!(
        c.publish_source_bound_cancellable(
            source,
            retry.clone(),
            prepared(6),
            vec![4],
            Some(&AtomicBool::new(true))
        )
        .is_err()
    );
    assert_unchanged(&c, &restored);
    let out = c
        .publish_source_bound(source, retry, prepared(6), vec![5])
        .unwrap();
    assert_eq!((out.root_id, out.sequence, out.epoch), (4, 3, 8));
}

fn reserve_host() -> (PhysicalDeviceKey, ResourceArbiter, GlobalResourceLease) {
    let key = PhysicalDeviceKey::new("host", "same-name").unwrap();
    let arbiter = ResourceArbiter::new();
    arbiter.register(key.clone(), 64).unwrap();
    let weights = arbiter
        .admit(
            &key,
            ResourceOwner::new("test", "weights").unwrap(),
            &[AllocationRequest {
                kind: AllocationClass::ImmutableWeights,
                bytes: 8,
            }],
        )
        .unwrap();
    (key, arbiter, weights)
}

#[test]
fn host_bound_publication_rejects_raw_foreign_and_undersized_drafts() {
    let (key, arbiter, weights) = reserve_host();
    let host = weights.host_admission().unwrap();
    let (_, _, foreign) = reserve_host();
    let source = source();
    let mut c = TaskCoordinator::new_host_bound(1, source, required(), &host).unwrap();
    let before = snapshot(&c);
    let attempt = c.begin_advance(1).unwrap();
    assert!(
        c.publish_source_bound(source, attempt.clone(), prepared(1), vec![0])
            .is_err()
    );
    assert!(
        c.admit_host_draft(
            &foreign.host_admission().unwrap(),
            attempt.clone(),
            2,
            2,
            1,
            16
        )
        .is_err()
    );
    let (draft, scratch) = c.admit_host_draft(&host, attempt, 2, 1, 1, 16).unwrap();
    assert_eq!(
        arbiter.snapshot(&key).unwrap().per_class[&AllocationClass::Scratch],
        16
    );
    drop(scratch);

    // An undersized second draft aborts both publications, including the
    // first root's fully staged state and readout leases.
    let mut peer = TaskCoordinator::new_host_bound(1, source, required(), &host).unwrap();
    let peer_before = snapshot(&peer);
    let attempt = peer.begin_advance(1).unwrap();
    let (valid, scratch) = peer.admit_host_draft(&host, attempt, 2, 2, 1, 16).unwrap();
    drop(scratch);
    let staged = peer
        .stage_source_bound_output(source, valid, prepared(1), vec![1])
        .unwrap();
    assert!(
        c.stage_source_bound_output(source, draft, prepared(1), vec![0])
            .is_err()
    );
    assert_eq!(arbiter.snapshot(&key).unwrap().reserved, 8 + 4 + 1);
    drop(staged);
    assert_unchanged(&peer, &peer_before);
    assert_unchanged(&c, &before);
    assert_eq!(arbiter.snapshot(&key).unwrap().reserved, 8);

    for cancel in [true, false] {
        let attempt = c.begin_advance(1).unwrap();
        let (draft, scratch) = c.admit_host_draft(&host, attempt, 2, 2, 0, 16).unwrap();
        let classes = arbiter.snapshot(&key).unwrap().per_class;
        assert!(!classes.contains_key(&AllocationClass::Activations));
        assert!(!classes.contains_key(&AllocationClass::Output));
        drop(scratch);
        if cancel {
            let flag = AtomicBool::new(true);
            assert!(
                c.commit_source_bound_state(source, draft, prepared(1), Some(&flag))
                    .is_err()
            );
            assert_unchanged(&c, &before);
            assert_eq!(arbiter.snapshot(&key).unwrap().reserved, 8);
        } else {
            c.commit_source_bound_state(source, draft, prepared(1), None)
                .unwrap();
            assert_eq!((c.root().frontier, c.output_sequence), (1, 0));
            assert_eq!(arbiter.snapshot(&key).unwrap().reserved, 12);
        }
    }

    let append = |c: &mut TaskCoordinator, suffix: [u8; 2], cancel: bool| {
        let attempt = c.begin_advance(1).unwrap();
        let mut domains = prepared(attempt.frontier());
        domains[0].bytes = suffix.to_vec();
        let (mut draft, _scratch) = c.admit_host_draft(&host, attempt, 10, 2, 0, 8).unwrap();
        draft.append_kv("kv", 8).unwrap();
        c.commit_source_bound_state(source, draft, domains, Some(&AtomicBool::new(cancel)))
    };
    append(&mut c, [3, 4], false).unwrap();
    let saved = c.snapshot();
    let prior = c.root().domains["kv"].bytes.clone();
    append(&mut c, [5, 6], false).unwrap();
    let later = c.root().domains["kv"].bytes.clone();
    assert_eq!(prior.as_ptr(), later.as_ptr());
    #[cfg(target_endian = "little")]
    {
        use crate::numerics::ActivationPrecision::{Bf16WidenedF32, F32};
        // SAFETY: fully initialized bytes, any bit pattern is a valid f32.
        let (_, words, _) = unsafe { prior.align_to::<f32>() };
        if !words.is_empty() {
            c.host_prefix("kv", words).validate(F32).unwrap();
            assert!(c.host_prefix("kv", words).validate(Bf16WidenedF32).is_err());
            assert!(c.host_prefix("kv", &[f32::NAN]).validate(F32).is_err());
        }
    }
    assert!(append(&mut c, [7, 8], true).is_err());
    assert_eq!(c.root().domains["kv"].bytes, later);
    append(&mut c, [9, 10], false).unwrap();
    assert_eq!(
        c.root().domains["kv"].bytes.as_ref(),
        &[1, 2, 3, 4, 5, 6, 9, 10]
    );
    c.restore(&saved).unwrap();
    append(&mut c, [11, 12], false).unwrap();
    assert_eq!(prior.as_ref(), &[1, 2, 3, 4]);
    assert_eq!(later.as_ref(), &[1, 2, 3, 4, 5, 6]);
    assert_eq!(c.root().domains["kv"].bytes.as_ref(), &[1, 2, 3, 4, 11, 12]);
    drop((prior, saved, c));
    assert_eq!(arbiter.snapshot(&key).unwrap().reserved, 8 + 12);
    drop(later);
    assert_eq!(arbiter.snapshot(&key).unwrap().reserved, 8);
}

#[test]
fn readout_append_survives_cancellation_and_is_rejected_in_private_sequences() {
    let (key, arbiter, weights) = reserve_host();
    let reserved = || arbiter.snapshot(&key).unwrap().reserved;
    let host = weights.host_admission().unwrap();
    let source = source();
    let mut c = TaskCoordinator::new_host_bound(1, source, required(), &host).unwrap();
    let draft = |c: &TaskCoordinator| {
        let attempt = c.begin_advance(1).unwrap();
        let (mut draft, _scratch) = c.admit_host_draft(&host, attempt, 10, 2, 1, 8).unwrap();
        draft.append_kv("kv", 8).unwrap();
        draft
    };
    let append = |c: &mut TaskCoordinator, suffix: [u8; 2], cancel: bool| {
        let draft = draft(c);
        let mut domains = prepared(draft.attempt().frontier());
        domains[0].bytes = suffix.to_vec();
        c.publish_source_bound_cancellable(
            source,
            draft,
            domains,
            vec![suffix[0]],
            Some(&AtomicBool::new(cancel)),
        )
    };
    append(&mut c, [1, 2], false).unwrap();
    let before = snapshot(&c);
    let mut sequence = c.begin_host_sequence().unwrap();
    assert!(
        c.stage_host_readout(&mut sequence, source, draft(&c), prepared(2), vec![3])
            .is_err()
    );
    assert!(sequence.prior().is_none());
    assert!(append(&mut c, [3, 4], true).is_err());
    assert_unchanged(&c, &before);
    assert_eq!(reserved(), 8 + 12);

    let output = append(&mut c, [5, 6], false).unwrap();
    assert_eq!((output.root_id, output.sequence), (2, 2));
    assert_eq!(output.payload.as_ref(), &[5]);
    let saved = c.snapshot();
    append(&mut c, [7, 8], false).unwrap();
    let kv = &c.root().domains["kv"].bytes;
    assert_eq!(kv.as_ptr(), saved.domains["kv"].bytes.as_ptr());
    assert_eq!(kv.as_ref(), &[1, 2, 5, 6, 7, 8]);
    assert_eq!(saved.domains["kv"].bytes.as_ref(), &[1, 2, 5, 6]);
    assert_eq!(before.1.domains["kv"].bytes.as_ref(), &[1, 2]);
    drop((c, saved, before));
    assert_eq!(reserved(), 8 + 1);
    drop(output);
    assert_eq!(reserved(), 8);
}

#[test]
fn output_sequence_overflow_leaves_authority_and_payload_untouched() {
    let source = source();
    for mut c in [
        coordinator(),
        TaskCoordinator::new_source_bound(7, source, required()).unwrap(),
    ] {
        let publish = |c: &mut TaskCoordinator, attempt: RootAttempt| {
            let domains = prepared(attempt.frontier());
            if c.source_identity().is_some() {
                c.publish_source_bound(source, attempt, domains, vec![])
            } else {
                c.publish(attempt.base().root(), attempt.frontier(), domains, vec![])
            }
        };
        let initial = c.begin_advance(2).unwrap();
        publish(&mut c, initial).unwrap();
        c.output_sequence = u64::MAX;
        let before = snapshot(&c);
        let attempt = c.begin_advance(3).unwrap();
        assert!(publish(&mut c, attempt.clone()).is_err());
        assert_unchanged(&c, &before);
        // Test-only counter repair proves the failed publication did not stale
        // the reservation or burn a root.
        c.output_sequence = 1;
        let out = publish(&mut c, attempt).unwrap();
        assert_eq!((out.root_id, out.sequence), (2, 2));
        assert_eq!(c.binding().frontier(), 5);
    }
}

#[test]
fn invalid_required_domain_maps_are_rejected() {
    for required in [
        vec![],
        vec![("".into(), 1)],
        vec![("kv".into(), 1), ("kv".into(), 2)],
    ] {
        assert!(TaskCoordinator::new(7, required.clone()).is_err());
        assert!(TaskCoordinator::new_source_bound(7, source(), required).is_err());
    }
}
