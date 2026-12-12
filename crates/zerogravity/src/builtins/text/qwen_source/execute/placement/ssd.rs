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
) -> Result<Option<Spill>, ServiceError> {
    let Some(store) = &cache.ssd_store else {
        return Ok(None);
    };
    let snapshots = cache
        .cache
        .payloads()
        .map(|p| {
            if Arc::strong_count(p) == 1 {
                p.resident()
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    let Some(index) = resident
        .prefix_demotion_candidate(&snapshots)
        .map_err(ServiceError::inference)?
    else {
        return Ok(None);
    };
    let needed = snapshots[index]
        .expect("selected original resident")
        .host_image_reserved_bytes()
        .map_err(ServiceError::inference)?;
    if needed <= remaining {
        return Ok(None);
    }
    let disk_remaining = store.max_bytes().saturating_sub(store.reserved_bytes());
    Ok(cache.cache.payloads().find_map(|p| {
        let TextPrefixPayload::Host(image) = p.as_ref() else {
            return None;
        };
        (Arc::strong_count(p) == 1
            && image.is_unique()
            && image.payload_bytes() as u64 <= disk_remaining
            && remaining.saturating_add(image.payload_bytes()) >= needed)
            .then(|| Spill {
                store: store.clone(),
                victim: p.clone(),
            })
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
            || !cache.cache.fits_without_eviction(1, model.max_context())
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
