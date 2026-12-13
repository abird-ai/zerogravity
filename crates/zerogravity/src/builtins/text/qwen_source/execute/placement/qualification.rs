//! Interleave actual completed native operations at the production publication
//! boundary. No fake Ready, timing race, injected model state or second cache.
use super::*;
use crate::gpu::{ResidentTextHostImage, ResidentTextSnapshot};
use std::time::Duration;

fn with_cache<R>(model: &Model, f: impl FnOnce(&mut CachedPrefixes) -> R) -> R {
    f(model.prefix_cache.lock().unwrap().as_mut().unwrap())
}

fn insert(
    model: &Model,
    key: PrefixCompatibility<crate::gpu::ResidentTextStateIdentity>,
    tokens: &[u32],
    payload: Arc<TextPrefixPayload>,
) {
    with_cache(model, |c| {
        c.cache
            .insert(key, Arc::from(tokens), payload, tokens.len())
            .unwrap()
    });
}
fn state(session: ResidentTextSession) -> State {
    State {
        session,
        feedback: None,
        prefix_publication: None,
        historical_checkpoint: None,
    }
}
fn invalidate(model: &Arc<Model>, scope: PrefixSharingScope) {
    let models = BTreeMap::from([("reference64".to_owned(), model.clone())]);
    SourceText::invalidate_prefix_scope(&models, scope).unwrap();
}
fn occupied(resident: &ResidentTextModel) -> (usize, usize) {
    let p = resident.paged_pool_snapshot().unwrap().unwrap();
    (
        p.allocated_pages - p.idle_pages,
        p.vector_allocated_sets - p.vector_idle_sets,
    )
}

// Exhaust vector capacity with empty original roots, not mock budgets.
async fn exhaust_vectors(resident: &Arc<ResidentTextModel>) -> Vec<ResidentTextSnapshot> {
    let pool = resident.paged_pool_snapshot().unwrap().unwrap();
    let available = pool.max_vector_sets - (pool.vector_allocated_sets - pool.vector_idle_sets);
    let mut held = Vec::with_capacity(available);
    for _ in 0..available {
        held.push(resident.session().await.unwrap().snapshot().unwrap());
    }
    let full = resident.paged_pool_snapshot().unwrap().unwrap();
    assert_eq!(full.vector_allocated_sets, full.max_vector_sets);
    assert_eq!(full.vector_idle_sets, 0);
    held
}

pub(in crate::builtins::text::qwen_source) async fn run(
    model: &Arc<Model>,
    snapshot: ResidentTextSnapshot,
    image: ResidentTextHostImage,
    ids: &[u32],
    target: usize,
) -> ResidentTextSession {
    let resident = model.resident().unwrap();
    let arbiter = crate::resource_arbiter::ResourceArbiter::process_shared();
    let resource = crate::resource_arbiter::PhysicalDeviceKey::new("host", "system-ram").unwrap();
    let host = || arbiter.snapshot(&resource).unwrap().reserved;
    let scope = PrefixSharingScope::fresh().unwrap();
    let foreign = PrefixSharingScope::fresh().unwrap();
    let key = PrefixCompatibility::new(image.state_identity(), scope);
    let other = PrefixCompatibility::new(image.state_identity(), foreign);
    let cancel = AtomicBool::new(false);
    let tokens = &ids[..target];
    let payload = Arc::new(TextPrefixPayload::Resident(snapshot));
    let host_before = host();
    // Completed native export, then revocation before the original demotion
    // publication. Peer scope is retained; no stale payload may be revived.
    insert(model, key, tokens, payload.clone());
    let peer = Arc::new(TextPrefixPayload::Host(image.clone()));
    insert(model, other, tokens, peer.clone());
    let exported = payload
        .resident()
        .unwrap()
        .export_host_image()
        .await
        .unwrap();
    invalidate(model, scope);
    publish_demotion(model, &resident, payload.clone(), exported, &cancel).unwrap();
    with_cache(model, |c| {
        assert_eq!(c.cache.len(), 1);
        assert!(c.cache.lookup(&key, tokens).is_none());
        assert!(Arc::ptr_eq(
            &c.cache.lookup(&other, tokens).unwrap().payload,
            &peer
        ));
        assert_eq!(c.placement.demotions, 0);
    });
    assert_eq!(host(), host_before);
    // Cancellation after actual export, but before placement publication.
    insert(model, key, tokens, payload.clone());
    let exported = payload
        .resident()
        .unwrap()
        .export_host_image()
        .await
        .unwrap();
    cancel.store(true, Ordering::Release);
    let err = publish_demotion(model, &resident, payload.clone(), exported, &cancel).unwrap_err();
    assert_eq!(err.code, "cancelled");
    cancel.store(false, Ordering::Release);
    with_cache(model, |c| {
        assert!(Arc::ptr_eq(
            &c.cache.lookup(&key, tokens).unwrap().payload,
            &payload
        ))
    });
    assert_eq!(host(), host_before);
    // Expiry after completed native export must not revive its original
    // entry. Reset only the bounded test cache's idle policy.
    with_cache(model, |c| {
        c.cache = TextPrefixCache::with_idle_timeout(
            8,
            8 * model.max_context(),
            Default::default(),
            Some(Duration::from_secs(1)),
        )
        .unwrap();
    });
    insert(model, key, tokens, payload.clone());
    let exported = payload
        .resident()
        .unwrap()
        .export_host_image()
        .await
        .unwrap();
    std::thread::sleep(Duration::from_millis(1100));
    publish_demotion(model, &resident, payload.clone(), exported, &cancel).unwrap();
    with_cache(model, |c| {
        assert!(c.cache.lookup(&key, tokens).is_none());
        assert_eq!(c.placement.demotions, 0);
        c.cache = TextPrefixCache::new(8, 8 * model.max_context()).unwrap();
    });
    assert_eq!(host(), host_before);
    insert(model, key, tokens, payload.clone());
    insert(model, other, tokens, peer.clone());
    // A same-key replacement must survive a stale exported root.
    let exported = payload
        .resident()
        .unwrap()
        .export_host_image()
        .await
        .unwrap();
    let replacement = Arc::new(TextPrefixPayload::Host(image.clone()));
    insert(model, key, tokens, replacement.clone());
    publish_demotion(model, &resident, payload, exported, &cancel).unwrap();
    with_cache(model, |c| {
        assert!(Arc::ptr_eq(
            &c.cache.lookup(&key, tokens).unwrap().payload,
            &replacement
        ))
    });
    // Source GPU root is now gone. The only retained payload is RAM.
    assert_eq!(occupied(&resident), (0, 0));

    let mut receiving = state(resident.session().await.unwrap());
    let base = receiving.session.binding();
    let before = occupied(&resident);
    let reserved = host();
    // A physically complete Ready is discarded if the entry disappears or
    // changes. Use the same finish function as the real idle admission.
    for mode in ["revoke", "replace", "expire", "cancel"] {
        let current = Arc::new(TextPrefixPayload::Host(image.clone()));
        with_cache(model, |c| {
            c.cache = TextPrefixCache::with_idle_timeout(
                8,
                8 * model.max_context(),
                Default::default(),
                (mode == "expire").then_some(Duration::from_secs(1)),
            )
            .unwrap();
        });
        insert(model, key, tokens, current.clone());
        insert(model, other, tokens, peer.clone());
        let hit = with_cache(model, |c| c.cache.lookup(&key, tokens).unwrap());
        let ready = receiving
            .session
            .prepare_host_image(&image, Some(&cancel))
            .await
            .unwrap();
        assert_eq!(receiving.session.binding(), base);
        assert!(occupied(&resident).0 > before.0);
        assert!(host() > reserved);
        match mode {
            "revoke" => invalidate(model, scope),
            "replace" => insert(
                model,
                key,
                tokens,
                Arc::new(TextPrefixPayload::Host(image.clone())),
            ),
            "expire" => std::thread::sleep(Duration::from_millis(1100)),
            "cancel" => cancel.store(true, Ordering::Release),
            _ => unreachable!(),
        }
        let result =
            publish_host_restore(model, &mut receiving, &key, tokens, &hit, ready, &cancel);
        if mode == "cancel" {
            assert_eq!(result.unwrap_err().code, "cancelled");
        } else {
            assert!(!result.unwrap());
        }
        cancel.store(false, Ordering::Release);
        assert_eq!(receiving.session.binding(), base);
        assert_eq!(occupied(&resident), before);
        assert_eq!(host(), reserved);
        with_cache(model, |c| {
            assert_eq!(c.placement.restores, 0);
            let retained = c.cache.lookup(&key, tokens);
            match mode {
                "revoke" | "expire" => assert!(retained.is_none()),
                "replace" => assert!(!Arc::ptr_eq(&retained.unwrap().payload, &current)),
                "cancel" => assert!(Arc::ptr_eq(&retained.unwrap().payload, &current)),
                _ => unreachable!(),
            }
            if mode != "expire" {
                assert!(Arc::ptr_eq(
                    &c.cache.lookup(&other, tokens).unwrap().payload,
                    &peer
                ));
            }
        });
    }
    with_cache(model, |c| {
        c.cache = TextPrefixCache::new(8, 8 * model.max_context()).unwrap();
    });
    insert(
        model,
        key,
        tokens,
        Arc::new(TextPrefixPayload::Host(image.clone())),
    );
    let held = exhaust_vectors(&resident).await;
    let available = held.len();
    let occupied_full = occupied(&resident);
    let host_full = host();
    assert_eq!(
        SourceText::restore_idle_prefix(model, &mut receiving, ids, Some(scope), &cancel).unwrap(),
        0
    );
    assert_eq!(receiving.session.binding(), base);
    assert_eq!(occupied(&resident), occupied_full);
    assert_eq!(host(), host_full);
    with_cache(model, |c| {
        assert_eq!(c.placement.restores, 0);
        assert_eq!(c.cache.len(), 1);
    });
    drop(held);
    assert_eq!(occupied(&resident), before);
    #[cfg(feature = "qwen35-hip-checkpoint-qualification")]
    {
        // Leave four physical pages available: the full-frontier import
        // must roll back a partial private append checkout transaction.
        let pool = resident.paged_pool_snapshot().unwrap().unwrap();
        // Real unused envelope capacity is not idle backing. Hold all but
        // four idle pages, leaving thousands of possible new allocations.
        assert!(pool.idle_pages > 4 && pool.allocated_pages < pool.max_pages);
        let idle_pressure = resident
            .diagnostic_hold_paged_pages(pool.idle_pages - 4)
            .unwrap();
        let idle_before = resident.paged_pool_snapshot().unwrap().unwrap();
        let host_before = host();
        assert_eq!(idle_before.idle_pages, 4);
        assert_eq!(
            SourceText::restore_selected_prefix(model, &mut receiving, ids, Some(scope), &cancel)
                .unwrap(),
            Some(0)
        );
        assert_eq!(receiving.session.binding(), base);
        assert_eq!(
            resident.paged_pool_snapshot().unwrap().unwrap(),
            idle_before
        );
        assert_eq!(host(), host_before);
        drop(idle_pressure);
        assert_eq!(resident.paged_pool_snapshot().unwrap().unwrap(), pool);
        eprintln!(
            "HIP_SELECTED_IDLE_REFUSAL_PASS idle=4 fresh_available={} unchanged=true",
            pool.max_pages - pool.allocated_pages
        );
        let available = pool.max_pages - (pool.allocated_pages - pool.idle_pages);
        let pressure = resident.diagnostic_hold_paged_pages(available - 4).unwrap();
        let full = occupied(&resident);
        let host_full = host();
        assert_eq!(full.0, pool.max_pages - 4);
        receiving.prefix_publication = None;
        assert_eq!(
            SourceText::restore_idle_prefix(model, &mut receiving, ids, Some(scope), &cancel)
                .unwrap(),
            0
        );
        assert_eq!(receiving.session.binding(), base);
        assert_eq!(occupied(&resident), full);
        assert_eq!(host(), host_full);
        with_cache(model, |c| {
            assert_eq!(c.placement.restores, 0);
            assert_eq!(c.cache.len(), 1);
        });
        drop(pressure);
        assert_eq!(occupied(&resident), before);
        eprintln!(
            "HIP_RAM_PAGE_PRESSURE_PASS held={} available=4 unchanged=true retained_image=true",
            available - 4
        );
    }
    // A real capacity miss did not evict the RAM image. Retry in a fresh row
    // (same admitted session is pristine; reset only the lookup hint).
    receiving.prefix_publication = None;
    let before_selected = resident.paged_pool_snapshot().unwrap().unwrap();
    assert_eq!(
        SourceText::restore_selected_prefix(model, &mut receiving, ids, Some(scope), &cancel)
            .unwrap(),
        Some(target)
    );
    let after_selected = resident.paged_pool_snapshot().unwrap().unwrap();
    assert_eq!(
        before_selected.allocated_pages,
        after_selected.allocated_pages
    );
    assert_eq!(
        before_selected.vector_allocated_sets,
        after_selected.vector_allocated_sets
    );
    with_cache(model, |c| {
        assert_eq!(c.placement.restores, 1);
        assert_eq!(c.placement.selected_restores, 1);
        assert_eq!(
            c.placement.selected_attempts,
            if cfg!(feature = "qwen35-hip-checkpoint-qualification") {
                2
            } else {
                1
            }
        );
        c.cache.clear();
    });
    eprintln!("HIP_SELECTED_IDLE_RESTORE_PASS frontier={target} no_new_backing=true");
    eprintln!(
        "HIP_RAM_BOUNDARY_PASS export_revoke=true export_cancel=true export_expire=true export_replace=true restore_revoke=true restore_replace=true restore_expire=true restore_cancel=true vector_pool_refused={available} retry=true"
    );
    receiving.session
}

/// A first hit and a pinned repeat stay in RAM. Retain the next committed
/// checkpoint, then fork it without a fourth upload. Both continuations
/// outlive scope revocation; the caller advances and compares them.
pub(in crate::builtins::text::qwen_source) async fn repeated_restore(
    model: &Arc<Model>,
    ids: &[u32],
    image: ResidentTextHostImage,
    policy: crate::models::PrefixCachePolicy,
) -> [ResidentTextSession; 2] {
    let resident = model.resident().unwrap();
    let scope = PrefixSharingScope::fresh().unwrap();
    let key = PrefixCompatibility::new(image.state_identity(), scope);
    let frontier = image.frontier();
    let bytes = image.reserved_host_bytes();
    let cancel = AtomicBool::new(false);
    with_cache(model, |c| {
        c.cache = TextPrefixCache::with_policy(4, 4 * model.max_context(), policy).unwrap();
    });
    insert(
        model,
        key,
        &ids[..frontier],
        Arc::new(TextPrefixPayload::Host(image)),
    );
    let publication = with_cache(model, |c| c.cache.publication());
    let restore = || async {
        let mut row = state(resident.session().await.unwrap());
        let start = std::time::Instant::now();
        assert_eq!(
            SourceText::restore_idle_prefix(model, &mut row, ids, Some(scope), &cancel).unwrap(),
            frontier
        );
        (row.session, start.elapsed().as_secs_f64() * 1000.0)
    };
    let before = occupied(&resident);
    let (first, first_ms) = restore().await;
    drop(first);
    assert_eq!(occupied(&resident), before);
    let pinned = with_cache(model, |c| c.cache.lookup(&key, ids).unwrap());
    let (second, pinned_ms) = restore().await;
    drop(second);
    with_cache(model, |c| {
        assert!(c.cache.contains_hit(&key, ids, &pinned));
        assert_eq!(retained_host_bytes(&c.cache), bytes);
    });
    drop(pinned);
    let (restored, promote_ms) = restore().await;
    let retained = occupied(&resident);
    with_cache(model, |c| {
        assert_eq!(c.cache.publication(), publication);
        assert_eq!(retained_host_bytes(&c.cache), 0);
        let hit = c.cache.lookup(&key, ids).unwrap();
        assert_eq!(
            hit.payload.resident().unwrap().binding(),
            restored.binding()
        );
        assert!(c.cache.placement_reused(&hit.payload));
    });
    let (fork, fork_ms) = restore().await;
    assert_ne!(fork.binding().session(), restored.binding().session());
    assert_eq!(occupied(&resident), retained);
    assert_eq!(with_cache(model, |c| c.placement.restores), 3);
    invalidate(model, scope);
    assert_eq!(occupied(&resident), retained);
    eprintln!(
        "HIP_REPEAT_RESTORE_PASS policy={} frontier={frontier} host_bytes={bytes} pages={} vectors={} first_ms={first_ms:.3} pinned_ms={pinned_ms:.3} promote_ms={promote_ms:.3} fork_ms={fork_ms:.3}",
        policy.as_str(),
        retained.0 - before.0,
        retained.1 - before.1
    );
    [restored, fork]
}

/// Exercise actual sync/Ready boundaries with the same semantic entry and
/// original placement owner as idle serving. No fake file or GPU readiness.
pub(in crate::builtins::text::qwen_source) async fn run_ssd(
    model: &Arc<Model>,
    image: ResidentTextHostImage,
    ids: &[u32],
    target: usize,
) -> ResidentTextSession {
    let resident = model.resident().unwrap();
    let store = with_cache(model, |c| c.ssd_store.clone().unwrap());
    let arbiter = crate::resource_arbiter::ResourceArbiter::process_shared();
    let resource = crate::resource_arbiter::PhysicalDeviceKey::new("host", "system-ram").unwrap();
    let host = || arbiter.snapshot(&resource).unwrap().reserved;
    let scope = PrefixSharingScope::fresh().unwrap();
    let foreign = PrefixSharingScope::fresh().unwrap();
    let key = PrefixCompatibility::new(image.state_identity(), scope);
    let other = PrefixCompatibility::new(image.state_identity(), foreign);
    let cancel = AtomicBool::new(false);
    let tokens = &ids[..target];
    let payload = Arc::new(TextPrefixPayload::Host(image));
    let host_before = host();
    // Real completed sync, then revoke or replace before publication.
    for mode in ["revoke", "replace", "expire", "cancel"] {
        with_cache(model, |c| {
            c.cache = TextPrefixCache::with_idle_timeout(
                8,
                8 * model.max_context(),
                Default::default(),
                (mode == "expire").then_some(Duration::from_secs(1)),
            )
            .unwrap()
        });
        insert(model, key, tokens, payload.clone());
        let TextPrefixPayload::Host(image) = payload.as_ref() else {
            unreachable!()
        };
        let disk = image.store_on_ssd(&store, None).unwrap();
        assert!(store.reserved_bytes() > 0);
        match mode {
            "revoke" => invalidate(model, scope),
            "replace" => insert(
                model,
                key,
                tokens,
                Arc::new(TextPrefixPayload::Host(image.clone())),
            ),
            "expire" => std::thread::sleep(Duration::from_millis(1100)),
            "cancel" => cancel.store(true, Ordering::Release),
            _ => unreachable!(),
        }
        let result = super::ssd::publish_spill(model, payload.clone(), disk, &cancel);
        if mode == "cancel" {
            assert_eq!(result.unwrap_err().code, "cancelled");
        } else {
            result.unwrap();
        }
        cancel.store(false, Ordering::Release);
        assert_eq!(store.reserved_bytes(), 0);
        assert_eq!(host(), host_before);
        with_cache(model, |c| {
            assert_eq!(c.placement.ssd_spills, 0);
            let retained = c.cache.lookup(&key, tokens);
            match mode {
                "revoke" | "expire" => assert!(retained.is_none()),
                "replace" => assert!(!Arc::ptr_eq(&retained.unwrap().payload, &payload)),
                "cancel" => assert!(Arc::ptr_eq(&retained.unwrap().payload, &payload)),
                _ => unreachable!(),
            }
            c.cache.clear();
        });
    }
    with_cache(model, |c| {
        c.cache = TextPrefixCache::new(8, 8 * model.max_context()).unwrap()
    });
    insert(model, key, tokens, payload.clone());
    let TextPrefixPayload::Host(image) = payload.as_ref() else {
        unreachable!()
    };
    let bytes = image.payload_bytes() as u64;
    let disk = image.store_on_ssd(&store, None).unwrap();
    let charge = disk.reserved_disk_bytes();
    super::ssd::publish_spill(model, payload, disk, &cancel).unwrap();
    assert_eq!(host_before - host(), bytes);
    assert_eq!(store.reserved_bytes(), charge);
    let disk = with_cache(model, |c| {
        assert_eq!(c.placement.ssd_spills, 1);
        let hit = c.cache.lookup(&key, tokens).unwrap();
        let TextPrefixPayload::Ssd(disk) = hit.payload.as_ref() else {
            panic!("actual spill missing")
        };
        disk.clone()
    });
    let mut receiving = state(resident.session().await.unwrap());
    let base = receiving.session.binding();
    let before = occupied(&resident);
    // Same physically completed private Ready as serving, then exact
    // entry/authorization change. Original file stays pinned by readers.
    for mode in ["revoke", "replace", "expire", "cancel"] {
        with_cache(model, |c| {
            c.cache = TextPrefixCache::with_idle_timeout(
                8,
                8 * model.max_context(),
                Default::default(),
                (mode == "expire").then_some(Duration::from_secs(1)),
            )
            .unwrap()
        });
        let current = Arc::new(TextPrefixPayload::Ssd(disk.clone()));
        let peer = Arc::new(TextPrefixPayload::Ssd(disk.clone()));
        insert(model, key, tokens, current.clone());
        insert(model, other, tokens, peer.clone());
        let hit = with_cache(model, |c| c.cache.lookup(&key, tokens).unwrap());
        let reserved = host();
        let loaded = disk.load_host_image(&resident, None).unwrap();
        let ready = receiving
            .session
            .prepare_host_image(&loaded, None)
            .await
            .unwrap();
        assert_eq!(receiving.session.binding(), base);
        match mode {
            "revoke" => invalidate(model, scope),
            "replace" => insert(
                model,
                key,
                tokens,
                Arc::new(TextPrefixPayload::Ssd(disk.clone())),
            ),
            "expire" => std::thread::sleep(Duration::from_millis(1100)),
            "cancel" => cancel.store(true, Ordering::Release),
            _ => unreachable!(),
        }
        let result =
            publish_host_restore(model, &mut receiving, &key, tokens, &hit, ready, &cancel);
        if mode == "cancel" {
            assert_eq!(result.unwrap_err().code, "cancelled");
        } else {
            assert!(!result.unwrap());
        }
        cancel.store(false, Ordering::Release);
        drop(loaded);
        assert_eq!(host(), reserved);
        assert_eq!(occupied(&resident), before);
        assert_eq!(receiving.session.binding(), base);
        assert_eq!(store.reserved_bytes(), charge);
        with_cache(model, |c| {
            assert_eq!(c.placement.ssd_restores, 0);
            if mode != "expire" {
                assert!(Arc::ptr_eq(
                    &c.cache.lookup(&other, tokens).unwrap().payload,
                    &peer
                ));
            }
        });
    }
    with_cache(model, |c| {
        c.cache = TextPrefixCache::new(8, 8 * model.max_context()).unwrap()
    });
    insert(
        model,
        key,
        tokens,
        Arc::new(TextPrefixPayload::Ssd(disk.clone())),
    );
    let reserved = host();
    assert_eq!(
        SourceText::restore_selected_prefix(model, &mut receiving, ids, Some(scope), &cancel)
            .unwrap(),
        None
    );
    assert_eq!(receiving.session.binding(), base);
    assert_eq!(host(), reserved);
    let hold = arbiter
        .admit(
            &resource,
            crate::resource_arbiter::ResourceOwner::new("reference64", "ssd-placement-pressure")
                .unwrap(),
            &[crate::resource_arbiter::AllocationRequest {
                kind: crate::resource_arbiter::AllocationClass::Scratch,
                bytes: arbiter.snapshot(&resource).unwrap().remaining,
            }],
        )
        .unwrap();
    assert_eq!(
        SourceText::restore_idle_prefix(model, &mut receiving, ids, Some(scope), &cancel).unwrap(),
        0
    );
    assert_eq!(receiving.session.binding(), base);
    drop(hold);
    assert_eq!(host(), reserved);
    assert_eq!(store.reserved_bytes(), charge);
    assert_eq!(
        SourceText::restore_idle_prefix(model, &mut receiving, ids, Some(scope), &cancel).unwrap(),
        target
    );
    with_cache(model, |c| {
        assert_eq!(c.placement.ssd_restores, 1);
        assert_eq!(c.placement.ssd_failures, 1);
        assert_eq!(c.placement.selected_restores, 0);
        c.cache.clear();
    });
    assert_eq!(store.reserved_bytes(), charge);
    drop(disk);
    assert_eq!(store.reserved_bytes(), 0);
    eprintln!(
        "HIP_SSD_PLACEMENT_GUARDS_PASS spill_revoke=true spill_replace=true spill_expire=true spill_cancel=true restore_revoke=true restore_replace=true restore_expire=true restore_cancel=true host_refusal=true selected_skip=true exact_retry=true"
    );
    receiving.session
}

/// Actual independent roots under full logical capacity. No early
/// eviction, guessed host quota credit, or synthetic backing.
pub(in crate::builtins::text::qwen_source) async fn full_cache_survivors(
    model: &Arc<Model>,
    roots: Vec<ResidentTextSnapshot>,
    ids: &[u32],
    target: usize,
    policy: crate::models::PrefixCachePolicy,
) -> Vec<ResidentTextSession> {
    let resident = model.resident().unwrap();
    let identity = resident.state_identity().unwrap();
    let scopes: Vec<_> = (0..roots.len())
        .map(|_| PrefixSharingScope::fresh().unwrap())
        .collect();
    let key = |index: usize| PrefixCompatibility::new(identity, scopes[index]);
    let cancel = AtomicBool::new(false);
    let mut roots = roots.into_iter();
    with_cache(model, |c| {
        c.cache = TextPrefixCache::with_policy(4, 4 * model.max_context(), policy).unwrap();
    });
    let retain = |index, root| {
        insert(
            model,
            key(index),
            &ids[..target],
            Arc::new(TextPrefixPayload::Resident(root)),
        )
    };
    for index in 0..4 {
        retain(index, roots.next().unwrap());
    }
    let publication = with_cache(model, |c| c.cache.publication());
    let before = occupied(&resident);
    // Completed export of a now-ineligible imminent victim may not publish.
    let imminent = with_cache(model, |c| c.cache.payloads().next().unwrap().clone());
    let image = imminent
        .resident()
        .unwrap()
        .export_host_image()
        .await
        .unwrap();
    publish_demotion(model, &resident, imminent, image, &cancel).unwrap();
    assert_eq!(occupied(&resident), before);
    assert_eq!(with_cache(model, |c| c.placement.demotions), 0);
    // An unrelated short miss must not pay for a larger export while
    // the first append fits. Exhaust actual vector capacity and retry.
    {
        let mut cold = state(resident.session().await.unwrap());
        let scope = PrefixSharingScope::fresh().unwrap();
        let miss = |row: &mut State| {
            assert_eq!(
                SourceText::restore_idle_prefix(model, row, &ids[..65], Some(scope), &cancel)
                    .unwrap(),
                0
            );
        };
        let first = [(0, 64)];
        assert!(resident.prefix_pool_fits(&first).unwrap());
        let pool = resident.paged_pool_snapshot().unwrap().unwrap();
        miss(&mut cold);
        assert_eq!(resident.paged_pool_snapshot().unwrap().unwrap(), pool);
        with_cache(model, |c| {
            assert_eq!((c.placement.demotions, c.placement.ssd_spills), (0, 0));
            assert_eq!(retained_host_bytes(&c.cache), 0);
            assert_eq!(c.cache.publication(), publication);
        });
        let _held = exhaust_vectors(&resident).await;
        assert!(!resident.prefix_pool_fits(&first).unwrap());
        miss(&mut cold);
        assert!(resident.prefix_pool_fits(&first).unwrap());
    }
    let after = occupied(&resident);
    assert_eq!(before.0 - after.0, 192);
    assert_eq!(after.1 + 1, before.1);
    with_cache(model, |c| {
        assert_eq!(c.cache.len(), 4);
        assert_eq!(c.cache.publication(), publication);
        assert!(
            c.cache
                .lookup(&key(0), ids)
                .unwrap()
                .payload
                .resident()
                .is_some()
        );
        assert!(matches!(
            c.cache.lookup(&key(1), ids).unwrap().payload.as_ref(),
            TextPrefixPayload::Host(_)
        ));
        assert_eq!(c.placement.demotions, 1);
    });
    retain(4, roots.next().unwrap());
    with_cache(model, |c| {
        assert!(c.cache.lookup(&key(0), ids).is_none());
        assert!(matches!(
            c.cache.lookup(&key(1), ids).unwrap().payload.as_ref(),
            TextPrefixPayload::Host(_)
        ));
    });
    // The full RAM quota cannot be "released" by a hypothetical eviction,
    // and an imminent RAM victim must not be written to disk.
    demote_cold(model, ids.len(), &cancel).unwrap();
    assert_eq!(
        with_cache(model, |c| (c.placement.demotions, c.placement.ssd_spills)),
        (1, 0)
    );
    let mut receiving = state(resident.session().await.unwrap());
    assert_eq!(
        SourceText::restore_idle_prefix(model, &mut receiving, ids, Some(scopes[1]), &cancel)
            .unwrap(),
        target
    );
    let mut restored = vec![receiving.session];
    let lru = policy == crate::models::PrefixCachePolicy::Lru;
    demote_cold(model, ids.len(), &cancel).unwrap();
    assert_eq!(with_cache(model, |c| c.placement.ssd_spills), 0);
    retain(5, roots.next().unwrap());
    assert!(roots.next().is_none());
    with_cache(model, |c| {
        let hit = c.cache.lookup(&key(1), ids);
        if lru {
            assert!(matches!(
                hit.unwrap().payload.as_ref(),
                TextPrefixPayload::Host(_)
            ));
        } else {
            assert!(hit.is_none());
        }
    });
    if lru {
        let mut receiving = state(resident.session().await.unwrap());
        assert_eq!(
            SourceText::restore_idle_prefix(model, &mut receiving, ids, Some(scopes[1]), &cancel)
                .unwrap(),
            target
        );
        restored.push(receiving.session);
    }
    with_cache(model, |c| {
        assert_eq!(c.placement.restores, 1 + u64::from(lru));
        assert_eq!(c.placement.ssd_restores, 0);
        c.cache.clear();
        assert_eq!(c.ssd_store.as_ref().unwrap().reserved_bytes(), 0);
    });
    eprintln!(
        "HIP_FULL_CACHE_PLACEMENT_PASS policy={} oversized_skip=true pressure_demote=true pages_reusable={} vectors=1 imminent_export_refused=true imminent_spill_skipped=true actual_admission_survived=true reused_spill_skipped=true ram_restores={} ssd_restores=0 spills=0",
        policy.as_str(),
        before.0 - after.0,
        1 + u64::from(lru)
    );
    restored
}

/// Actual competing survivors, with heterogeneous backing or host prices.
/// The caller constructs original native payloads and checks restored state.
pub(in crate::builtins::text::qwen_source) async fn placement_value(
    model: &Arc<Model>,
    ids: &[u32],
    entries: [(usize, TextPrefixPayload); 4],
    reused: Option<usize>,
    expected: usize,
    incoming: Option<ResidentTextSnapshot>,
) -> Vec<ResidentTextSession> {
    use crate::models::PrefixCachePolicy;
    let spill = incoming.is_some();
    let resident = model.resident().unwrap();
    let identity = resident.state_identity().unwrap();
    let scopes: Vec<_> = (0..entries.len())
        .map(|_| PrefixSharingScope::fresh().unwrap())
        .collect();
    let key = |index: usize| PrefixCompatibility::new(identity, scopes[index]);
    let cancel = AtomicBool::new(false);
    let frontiers = entries.each_ref().map(|(frontier, _)| *frontier);
    with_cache(model, |c| {
        c.cache = TextPrefixCache::with_policy(4, 4 * model.max_context(), PrefixCachePolicy::Fifo)
            .unwrap();
    });
    for (index, (frontier, payload)) in entries.into_iter().enumerate() {
        insert(model, key(index), &ids[..frontier], Arc::new(payload));
    }
    if let Some(index) = reused {
        let mut receiving = state(resident.session().await.unwrap());
        assert_eq!(
            SourceText::restore_idle_prefix(
                model,
                &mut receiving,
                ids,
                Some(scopes[index]),
                &cancel
            )
            .unwrap(),
            frontiers[index]
        );
        drop(receiving);
        with_cache(model, |c| {
            let hit = c.cache.lookup(&key(index), ids).unwrap();
            assert!(c.cache.placement_reused(&hit.payload));
        });
    }
    let publication = with_cache(model, |c| c.cache.publication());
    let mut held = Vec::new();
    if spill {
        // The surviving 512 root can release 48 pages and one vector.
        // Same full cache, same quota: refuse with slack, then consume
        // only idle vectors with real readers. Fresh capacity is not idle.
        let pool = resident.paged_pool_snapshot().unwrap().unwrap();
        assert!(pool.idle_pages >= 48 && pool.vector_idle_sets > 0);
        demote_cold(model, ids.len(), &cancel).unwrap();
        with_cache(model, |c| {
            assert_eq!(c.placement.ssd_spills, 0);
            assert_eq!(c.ssd_store.as_ref().unwrap().reserved_bytes(), 0);
        });
        assert_eq!(resident.paged_pool_snapshot().unwrap().unwrap(), pool);
        for _ in 0..pool.vector_idle_sets {
            held.push(resident.session().await.unwrap().snapshot().unwrap());
        }
        let pressure = resident.paged_pool_snapshot().unwrap().unwrap();
        assert_eq!(pressure.vector_idle_sets, 0);
        assert_eq!(pressure.idle_pages, pool.idle_pages);
    } else {
        with_cache(model, |c| {
            let snapshots = c
                .cache
                .cold_admission_survivors(model.max_context())
                .unwrap()
                .map(|p| p.resident())
                .collect::<Vec<_>>();
            assert_eq!(
                resident.prefix_demotion_candidate(&snapshots).unwrap(),
                Some(0)
            );
        });
    }
    let before = occupied(&resident);
    let start = std::time::Instant::now();
    demote_cold(model, ids.len(), &cancel).unwrap();
    let move_ms = start.elapsed().as_secs_f64() * 1000.0;
    let after = occupied(&resident);
    with_cache(model, |c| {
        assert_eq!(c.cache.publication(), publication);
        assert_eq!(c.cache.len(), 4);
        for index in 0..4 {
            let hit = c.cache.lookup(&key(index), ids).unwrap();
            if spill {
                assert_eq!(hit.payload.disk_bytes() != 0, index == expected);
            } else {
                assert_eq!(hit.payload.resident().is_none(), index == expected);
            }
        }
        assert_eq!(c.placement.demotions, u64::from(!spill));
        assert_eq!(c.placement.ssd_spills, u64::from(spill));
    });
    if let Some(incoming) = incoming {
        assert_eq!(after, before);
        // Ordinary insertion evicts the imminent root. Only the next
        // idle attempt can use the RAM actually released by the spill.
        insert(
            model,
            PrefixCompatibility::new(identity, PrefixSharingScope::fresh().unwrap()),
            &ids[..incoming.binding().frontier() as usize],
            Arc::new(TextPrefixPayload::Resident(incoming)),
        );
        // Occupy the vector just retired by ordinary eviction.
        held.push(resident.session().await.unwrap().snapshot().unwrap());
        assert_eq!(
            resident
                .paged_pool_snapshot()
                .unwrap()
                .unwrap()
                .vector_idle_sets,
            0
        );
        let full = occupied(&resident);
        demote_cold(model, ids.len(), &cancel).unwrap();
        assert_eq!(occupied(&resident), (full.0 - 48, full.1 - 1));
        with_cache(model, |c| {
            assert_eq!((c.placement.ssd_spills, c.placement.demotions), (1, 1));
            assert!(c.cache.lookup(&key(0), ids).is_none());
            assert!(matches!(
                c.cache.lookup(&key(3), ids).unwrap().payload.as_ref(),
                TextPrefixPayload::Host(_)
            ));
        });
    } else {
        // Independent 1024 root, unlike the longer shared candidate.
        assert_eq!(before.0 - after.0, 96);
        assert_eq!(before.1 - after.1, 1);
    }
    drop(held);
    let restore = async |index: usize| {
        let mut receiving = state(resident.session().await.unwrap());
        let start = std::time::Instant::now();
        assert_eq!(
            SourceText::restore_idle_prefix(
                model,
                &mut receiving,
                ids,
                Some(scopes[index]),
                &cancel
            )
            .unwrap(),
            frontiers[index]
        );
        (receiving.session, start.elapsed().as_secs_f64() * 1000.0)
    };
    let (row, restore_ms) = restore(expected).await;
    let mut restored = vec![row];
    if spill {
        restored.push(restore(3).await.0);
        with_cache(model, |c| {
            assert_eq!(c.placement.ssd_restores, 1);
            assert_eq!(c.placement.restores, 1 + u64::from(reused.is_some()));
        });
        eprintln!(
            "HIP_SPILL_VALUE_PASS idle_skip=true full_cache=true pages_reusable=48 vector_sets=1"
        );
    }
    with_cache(model, |c| {
        c.cache.clear();
        assert_eq!(c.ssd_store.as_ref().unwrap().reserved_bytes(), 0);
    });
    eprintln!(
        "HIP_TIER_PLACEMENT_VALUE_PASS spill={spill} reused={reused:?} selected={} frontier={} pages_reusable={} vector_sets={} move_ms={move_ms:.3} restore_ms={restore_ms:.3}",
        expected,
        frontiers[expected],
        before.0 - after.0,
        before.1 - after.1
    );
    restored
}

/// Nearby RAM admission can refuse; the original SSD fallback must not
/// publish an incomplete root or leak a private transfer reservation.
pub(in crate::builtins::text::qwen_source) async fn competing_ram_refusal(
    model: &Arc<Model>,
    ids: &[u32],
    ram: &ResidentTextHostImage,
    disk: &crate::gpu::ResidentTextSsdImage,
) {
    use crate::resource_arbiter::{
        AllocationClass, AllocationRequest, PhysicalDeviceKey, ResourceArbiter, ResourceOwner,
    };
    let resident = model.resident().unwrap();
    let scope = PrefixSharingScope::fresh().unwrap();
    let key = PrefixCompatibility::new(resident.state_identity().unwrap(), scope);
    let foreign = PrefixCompatibility::new(*key.state(), PrefixSharingScope::fresh().unwrap());
    let short = ram.frontier();
    let target = disk.frontier();
    assert_eq!(short + 64, target);
    let cancel = AtomicBool::new(false);
    with_cache(model, |c| c.cache.clear());
    let ram_payload = Arc::new(TextPrefixPayload::Host(ram.clone()));
    let disk_payload = Arc::new(TextPrefixPayload::Ssd(disk.clone()));
    insert(model, foreign, &ids[..short], ram_payload.clone());
    insert(model, key, &ids[..target], disk_payload.clone());
    let mut receiving = state(resident.session().await.unwrap());
    // The other listener's nearby RAM entry is not eligible.
    assert_eq!(
        SourceText::restore_idle_prefix(model, &mut receiving, ids, Some(scope), &cancel).unwrap(),
        target
    );
    drop(receiving);
    with_cache(model, |c| c.cache.clear());
    insert(model, key, &ids[..short], ram_payload);
    insert(model, key, &ids[..target], disk_payload);
    let mut receiving = state(resident.session().await.unwrap());
    let base = receiving.session.binding();
    let arbiter = ResourceArbiter::process_shared();
    let resource = PhysicalDeviceKey::new("host", "system-ram").unwrap();
    let host = || arbiter.snapshot(&resource).unwrap().reserved;
    let before = host();
    let counters = with_cache(model, |c| {
        (
            c.placement.restores,
            c.placement.ssd_restores,
            c.placement.ssd_failures,
        )
    });
    let hold = arbiter
        .admit(
            &resource,
            ResourceOwner::new("reference64", "competing-ram-refusal").unwrap(),
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: arbiter.snapshot(&resource).unwrap().remaining,
            }],
        )
        .unwrap();
    assert_eq!(
        SourceText::restore_idle_prefix(model, &mut receiving, ids, Some(scope), &cancel).unwrap(),
        0
    );
    assert_eq!(receiving.session.binding(), base);
    drop(hold);
    assert_eq!(host(), before);
    assert_eq!(
        with_cache(model, |c| (
            c.placement.restores,
            c.placement.ssd_restores,
            c.placement.ssd_failures
        )),
        (counters.0, counters.1, counters.2 + 1)
    );
    assert_eq!(
        SourceText::restore_idle_prefix(model, &mut receiving, ids, Some(scope), &cancel).unwrap(),
        short
    );
    assert_eq!(receiving.session.binding().frontier(), short as u64);
    with_cache(model, |c| c.cache.clear());
    drop(receiving);
    eprintln!(
        "HIP_TIER_COMPETING_GUARDS_PASS foreign_ram_refused=true capacity_fallback=true pristine=true retry=true"
    );
}

/// Controlled competing-frontier witness. In the SSD arm both exact
/// semantic roots exist; the shorter-only arms omit the longer entry.
pub(in crate::builtins::text::qwen_source) async fn competing_restore(
    model: &Arc<Model>,
    ids: &[u32],
    shorter: Option<TextPrefixPayload>,
    short: usize,
    disk: Option<&crate::gpu::ResidentTextSsdImage>,
    expect_frontier: usize,
) -> (ResidentTextSession, f64) {
    let resident = model.resident().unwrap();
    let scope = PrefixSharingScope::fresh().unwrap();
    let key = PrefixCompatibility::new(resident.state_identity().unwrap(), scope);
    with_cache(model, |c| c.cache.clear());
    let has_resident = shorter.as_ref().is_some_and(|p| p.resident().is_some());
    let has_host = matches!(shorter.as_ref(), Some(TextPrefixPayload::Host(_)));
    if let Some(shorter) = shorter {
        insert(model, key, &ids[..short], Arc::new(shorter));
    }
    if let Some(disk) = disk {
        let frontier = disk.frontier();
        assert!(short < frontier && frontier < ids.len());
        insert(
            model,
            key,
            &ids[..frontier],
            Arc::new(TextPrefixPayload::Ssd(disk.clone())),
        );
        if has_resident {
            with_cache(model, |c| {
                let hit = c
                    .cache
                    .lookup_where(&key, &ids[..ids.len() - 1], |p| p.resident().is_some())
                    .unwrap();
                assert_eq!(hit.frontier, short);
            });
        }
    }
    let mut receiving = state(resident.session().await.unwrap());
    let cancel = AtomicBool::new(false);
    let disk_restores = with_cache(model, |c| c.placement.ssd_restores);
    let ram_restores = with_cache(model, |c| c.placement.restores);
    let start = std::time::Instant::now();
    let restored =
        SourceText::restore_idle_prefix(model, &mut receiving, ids, Some(scope), &cancel).unwrap();
    let elapsed = start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(restored, expect_frontier);
    assert_eq!(
        receiving.session.binding().frontier(),
        expect_frontier as u64
    );
    assert_eq!(
        with_cache(model, |c| c.placement.ssd_restores),
        disk_restores + u64::from(disk.is_some_and(|d| d.frontier() == expect_frontier))
    );
    assert_eq!(
        with_cache(model, |c| c.placement.restores),
        ram_restores + u64::from(has_host && expect_frontier == short)
    );
    with_cache(model, |c| c.cache.clear());
    (receiving.session, elapsed)
}
