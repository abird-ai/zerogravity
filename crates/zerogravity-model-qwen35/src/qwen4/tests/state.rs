//! Original KV and index key widths, not the original block count or weights.
use super::*;
use std::sync::atomic::Ordering;
use traversal::IDS;
use zerogravity_core::resource_arbiter::AllocationClass::{KvCache, RecurrentState, Scratch};

#[test]
fn long_capacity_charges_one_complete_state_and_releases_on_drop() {
    let (path, store, host) = fixture("state", 112 << 20);
    let snapshot = || host.arbiter.snapshot(&host.resource).unwrap();
    let mut config: serde_json::Value = serde_json::from_slice(CONFIG).unwrap();
    let c = &mut config["text_config"];
    c["num_key_value_heads"] = 2.into();
    c["head_dim"] = 256.into();
    c["indexer_head_dim"] = 128.into();
    c["rope_parameters"]["partial_rotary_factor"] = (8. / 256.).into();
    c["max_position_embeddings"] = 262_147.into();
    let config = serde_json::to_vec(&config).unwrap();
    let parts = family(43, Some((SCALE, 0.5)), &config);
    let cancel = AtomicBool::new(false);
    let model = TextSource::open(
        plan(&store, &host, &parts),
        &config,
        &hash(&config),
        &cancel,
    )
    .unwrap();
    let baseline = snapshot();
    // Exercise the actual gather limit with repeated IDs, not a long forward.
    let span = model.lookup.max_gather_tokens();
    let ids = vec![9; span + 1];
    assert!(matches!(
        model.lookup(model.initial_history(), &ids, &cancel),
        Err(Error::Limit(_))
    ));
    let mut stack = model.residuals(&cancel).unwrap();
    let ready = snapshot().reserved;
    let attempt = stack.begin(&ids, &cancel).unwrap();
    // Only the first window's two decoded outputs survive staging.
    assert_eq!(snapshot().reserved - ready, (2 * span * 64 * 4) as u64);
    drop(attempt);
    assert_eq!(stack.position(), 0);
    drop(stack);
    assert_eq!(snapshot().per_class, baseline.per_class);
    // One K and V slab per visible position, one QSA key per complete group.
    let kv = |n: u64| {
        let handle_and_counts = size_of::<Arc<[f32]>>() + 2 * size_of::<usize>();
        2 * n * (512 * 4 + handle_and_counts as u64) + (n / 4) * 128 * 4
    };
    // Two GDN layers, one PLE and one unfinished group, each double buffered.
    let gdn = 2 * (3 * 64 + 4 * 8 * 8);
    let ple = 3 * 3 * 128;
    let owner =
        (size_of::<super::super::state::StateReservation>() + 2 * size_of::<usize>()) as u64;
    let recurrent = owner + 2 * 4 * (gdn + ple + 128);
    model.check_session_capacity(8192).unwrap();
    assert!(matches!(
        model.check_session_capacity(262_148),
        Err(Error::Limit(_))
    ));
    assert_eq!(snapshot().per_class, baseline.per_class);
    let mut first = model.session(8192, &cancel).unwrap();
    let small = snapshot();
    assert_eq!(small.per_class[&KvCache], kv(8192));
    assert_eq!(small.per_class[&RecurrentState], recurrent);
    assert!(small.per_class[&Scratch] - baseline.per_class[&Scratch] < 1 << 20);

    // Either session fits alone, not both. No partial classes or new root.
    let initial = first.binding();
    let long = 16_387;
    let required = kv(long) + recurrent;
    assert!(matches!(
        model.check_session_capacity(long as usize),
        Err(Error::Resource(r)) if r.requested == required && r.available == small.remaining
    ));
    assert!(matches!(
        model.session(long as usize, &cancel),
        Err(Error::Resource(r)) if r.requested == required && r.available == small.remaining
    ));
    assert_eq!(snapshot().per_class, small.per_class);
    assert_eq!(first.binding(), initial);
    let whole = first.prepare(&IDS, &cancel).unwrap();
    let expected: Vec<_> = whole
        .logits()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(whole.commit().unwrap().frontier(), 17);
    drop(first);
    assert_eq!(snapshot().per_class, baseline.per_class);

    // Even if state fits, failure to admit the operator releases that state.
    let hold = model
        .source()
        .reserve_backend_workspace((baseline.remaining - required - 1) as usize)
        .unwrap();
    let held = snapshot();
    assert!(
        matches!(model.session(long as usize, &cancel), Err(Error::Resource(r)) if r.available == 1)
    );
    assert_eq!(snapshot().per_class, held.per_class);
    drop(hold);

    let mut retry = model.session(long as usize, &cancel).unwrap();
    let large = snapshot();
    assert_eq!(large.per_class[&KvCache], kv(long));
    assert_eq!(large.per_class[&RecurrentState], recurrent);
    // Only the score/order scratch grows at this fixed selection budget.
    assert_eq!(
        large.per_class[&Scratch] - small.per_class[&Scratch],
        (long / 4 - 8192 / 4) * (4 + size_of::<usize>() as u64)
    );
    let prefix = retry.prefill_without_logits(&IDS[..7], &cancel).unwrap();
    let branch = retry.prepare(&[0, 9, 1, 2, 3, 4], &cancel).unwrap();
    cancel.store(true, Ordering::Release);
    assert!(branch.commit().is_err());
    assert_eq!(retry.binding(), prefix);
    cancel.store(false, Ordering::Release);
    let tail = retry.prepare(&IDS[7..], &cancel).unwrap();
    assert!(
        tail.logits()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .eq(expected)
    );
    assert_eq!(tail.commit().unwrap().frontier(), 17);
    assert_eq!(snapshot().per_class, large.per_class);
    drop(retry);

    // Standalone owners do not assume a containing session paid for them.
    let stack = model.residuals(&cancel).unwrap();
    assert_eq!(snapshot().per_class[&RecurrentState], owner + 2 * 4 * ple);
    drop(stack);
    let mut index = model.indexer(2, 262_147, &cancel).unwrap();
    let mut live = snapshot();
    assert_eq!(live.per_class[&KvCache], 32 << 20);
    assert_eq!(live.per_class[&RecurrentState], owner + 2 * 4 * 128);
    // The standalone indexer retains the source, not the model configuration.
    *live.per_class.get_mut(&Scratch).unwrap() -= model._metadata.bytes() as u64;
    drop(model);
    assert_eq!(snapshot().per_class, live.per_class);
    let mut step = index.begin(&cancel);
    for _ in 0..4 {
        step.push(&[1.; 64]).unwrap();
    }
    step.commit().unwrap();
    assert_eq!(index.position(), 4);
    drop(index);
    assert_eq!(snapshot().reserved, 0);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
}
