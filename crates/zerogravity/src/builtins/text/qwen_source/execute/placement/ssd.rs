//! Idle-only SSD placement within the original bounded semantic cache.
use super::*;
use crate::gpu::ResidentTextSsdImage;
use zerogravity_artifacts::local_image::LocalImageStore;
use zerogravity_engine::state_cache::PrefixHit;

pub(super) struct Spill {
    store: LocalImageStore,
    victim: Arc<TextPrefixPayload>,
}

/// Only spill an unpinned host image when useful resident backing cannot
/// fit the remaining RAM quota. One later idle request may demote that root.
pub(super) fn select_spill(
    cache: &CachedPrefixes,
    resident: &ResidentTextModel,
    remaining: usize,
    skip: usize,
) -> Result<Option<Spill>, ServiceError> {
    let Some(store) = &cache.ssd_store else {
        return Ok(None);
    };
    let disk_remaining = store.max_bytes().saturating_sub(store.reserved_bytes());
    let spillable = || {
        cache.cache.payloads().skip(skip).filter_map(|p| {
            let TextPrefixPayload::Host(image) = p.as_ref() else {
                return None;
            };
            let bytes = image.payload_bytes();
            // A proactive spill is optional. Keep a reused host image
            // rather than add repeated disk reads just to meet a soft
            // resident target. Actual semantic/physical eviction is
            // unchanged and can still retire it.
            (Arc::strong_count(p) == 1
                && image.is_unique()
                && !cache.cache.placement_reused(p)
                && bytes as u64 <= disk_remaining)
                .then_some((p, bytes))
        })
    };
    let Some(released) = spillable().map(|(_, bytes)| bytes).max() else {
        return Ok(None);
    };
    let available = remaining.saturating_add(released);
    // Price a single possible spill before selecting a useful resident.
    // An older image that cannot fit even after that spill must not hide
    // a later physically useful, feasible demotion. SSD retains metadata,
    // so only the original host payload bytes can become available.
    let snapshots = cache
        .cache
        .payloads()
        .skip(skip)
        .map(|p| {
            if Arc::strong_count(p) != 1 {
                return None;
            }
            let snapshot = p.resident()?;
            let needed = snapshot.host_image_reserved_bytes().ok()?;
            (needed > remaining && needed <= available).then_some(snapshot)
        })
        .collect::<Vec<_>>();
    // A spill alone frees no GPU backing. Skip the write if the pool
    // already has the chosen demotion's marginal gain available idle.
    let Some(index) = resident
        .prefix_demotion_candidate_beyond_idle(&snapshots, |index| {
            cache
                .cache
                .payloads()
                .nth(skip + index)
                .is_some_and(|p| cache.cache.placement_reused(p))
        })
        .map_err(ServiceError::inference)?
    else {
        return Ok(None);
    };
    let needed = snapshots[index]
        .expect("selected original resident")
        .host_image_reserved_bytes()
        .map_err(ServiceError::inference)?;
    // The eligible images have no observed reuse. Move the smallest
    // sufficient payload, preserving cold order on equal prices.
    Ok(spillable()
        .filter(|(_, bytes)| remaining.saturating_add(*bytes) >= needed)
        .min_by_key(|(_, bytes)| *bytes)
        .map(|(p, _)| Spill {
            store: store.clone(),
            victim: p.clone(),
        }))
}

fn record_failure(model: &Model) -> Result<(), ServiceError> {
    if let Some(cache) = model.prefix_cache.lock().map_err(|_| poison())?.as_mut() {
        cache.placement.ssd_failures = cache.placement.ssd_failures.saturating_add(1);
    }
    Ok(())
}

pub(super) fn spill(model: &Model, spill: Spill, cancel: &AtomicBool) -> Result<(), ServiceError> {
    check_cancel(cancel)?;
    let TextPrefixPayload::Host(image) = spill.victim.as_ref() else {
        unreachable!("selected host payload");
    };
    let disk = match image.store_on_ssd(&spill.store, Some(cancel)) {
        Ok(disk) => disk,
        Err(_) => {
            check_cancel(cancel)?;
            record_failure(model)?;
            return Ok(());
        }
    };
    publish_spill(model, spill.victim, disk, cancel)
}

pub(super) fn publish_spill(
    model: &Model,
    victim: Arc<TextPrefixPayload>,
    disk: ResidentTextSsdImage,
    cancel: &AtomicBool,
) -> Result<(), ServiceError> {
    check_cancel(cancel)?;
    let TextPrefixPayload::Host(image) = victim.as_ref() else {
        unreachable!("selected host payload");
    };
    if disk.state_identity() != image.state_identity()
        || disk.frontier() != image.frontier()
        || disk.payload_bytes() != image.payload_bytes() as u64
        || disk.reserved_host_bytes() > image.reserved_host_bytes()
    {
        return Err(ServiceError::new(
            500,
            "prefix_cache",
            "native SSD image differs from selected host",
        ));
    }
    {
        let mut guard = model.prefix_cache.lock().map_err(|_| poison())?;
        let Some(cache) = guard.as_mut() else {
            return Ok(());
        };
        cache.cache.expire_idle();
        if Arc::strong_count(&victim) != 2
            || !image.is_unique()
            || cache.cache.placement_reused(&victim)
            || !survives_admission(model, &cache.cache, &victim)
        {
            return Ok(());
        }
        check_cancel(cancel)?;
        if cache
            .cache
            .replace_payload(&victim, Arc::new(TextPrefixPayload::Ssd(disk)))
        {
            cache.placement.ssd_spills = cache.placement.ssd_spills.saturating_add(1);
        }
    }
    // Release original complete RAM image outside the semantic lock.
    drop(victim);
    Ok(())
}

pub(super) fn restore(
    model: &Model,
    state: &mut State,
    compatibility: &PrefixCompatibility<crate::gpu::ResidentTextStateIdentity>,
    prior: &[u32],
    hit: &PrefixHit<TextPrefixPayload>,
    disk: &ResidentTextSsdImage,
    cancel: &AtomicBool,
) -> Result<bool, ServiceError> {
    check_cancel(cancel)?;
    let resident = model.resident()?;
    let image = match disk.load_host_image(&resident, Some(cancel)) {
        Ok(image) => image,
        Err(error) => {
            check_cancel(cancel)?;
            match error {
                crate::Error::Malformed(_) => {
                    let mut guard = model.prefix_cache.lock().map_err(|_| poison())?;
                    if let Some(cache) = guard.as_mut() {
                        cache.cache.invalidate_hit(compatibility, prior, hit);
                        cache.placement.ssd_failures =
                            cache.placement.ssd_failures.saturating_add(1);
                    }
                }
                crate::Error::Io(_) | crate::Error::Resource(_) | crate::Error::Limit(_) => {
                    record_failure(model)?
                }
                error => return Err(ServiceError::inference(error)),
            }
            return Ok(false);
        }
    };
    let pending = match block_on(state.session.prepare_host_image(&image, Some(cancel))) {
        Ok(pending) => pending,
        Err(error) if capacity_refusal(&error) => {
            record_failure(model)?;
            return Ok(false);
        }
        Err(error) => {
            check_cancel(cancel)?;
            return Err(ServiceError::inference(error));
        }
    };
    publish_host_restore(model, state, compatibility, prior, hit, pending, cancel)
}
