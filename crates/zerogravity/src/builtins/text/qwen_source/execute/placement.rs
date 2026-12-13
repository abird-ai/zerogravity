//! Opt-in cold placement at the existing single source worker's idle
//! admission boundary. No transfer in live decode/refresh, no extra
//! scheduler, registry, or semantic publication.
use super::*;
use zerogravity_engine::state_cache::PrefixSharingScope;
mod ssd;

fn capacity_refusal(error: &crate::Error) -> bool {
    matches!(error, crate::Error::Resource(_))
        || matches!(error, crate::Error::Limit(reason) if matches!(reason.as_str(), "resident pool exhausted" | "resident pool idle backing unavailable" | "resident pool busy"))
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), ServiceError> {
    if cancel.load(Ordering::Acquire) {
        return Err(cancelled());
    }
    Ok(())
}

fn retained_host_bytes(cache: &TextPrefixCache) -> usize {
    cache.payloads().map(|p| p.host_bytes()).sum()
}

/// Only consider roots surviving one ordinary cold-order insertion,
/// conservatively priced at full context. This forecasts logical eviction,
/// not physical fit or any later publication. The idle worker owns the
/// operation; revalidate the exact survivor after transfer.
fn demote_cold(
    model: &Model,
    prompt_tokens: usize,
    cancel: &AtomicBool,
) -> Result<(), ServiceError> {
    check_cancel(cancel)?;
    let resident = model.resident()?;
    let retention = model.prefix_retention;
    let victim = {
        let mut guard = model.prefix_cache.lock().map_err(|_| poison())?;
        let Some(cache) = guard.as_mut() else {
            return Ok(());
        };
        cache.cache.expire_idle();
        let count = cache
            .cache
            .payloads()
            .filter(|p| p.resident().is_some())
            .count();
        if count <= retention.resident_target(cache.cache.snapshot().max_entries) {
            return Ok(());
        }
        let Some(survivors) = cache.cache.cold_admission_survivors(model.max_context()) else {
            return Ok(());
        };
        let skip = cache.cache.len() - survivors.len();
        let remaining = retention
            .host_bytes()
            .saturating_sub(retained_host_bytes(&cache.cache));
        if remaining == 0 && cache.ssd_store.is_none() {
            return Ok(());
        }
        let candidates = survivors
            .map(|p| {
                let snapshot = p.resident()?;
                if Arc::strong_count(p) != 1 {
                    return None;
                }
                snapshot
                    .host_image_reserved_bytes()
                    .ok()
                    .filter(|&bytes| bytes <= remaining)
                    .map(|_| snapshot)
            })
            .collect::<Vec<_>>();
        let Some(index) = resident
            .prefix_demotion_candidate_by_value(&candidates, |index| {
                cache
                    .cache
                    .payloads()
                    .nth(skip + index)
                    .is_some_and(|p| cache.cache.placement_reused(p))
            })
            .map_err(ServiceError::inference)?
        else {
            // Only consider disk if RAM quota prevented a useful original
            // resident demotion. Drop the cache lock before any SSD IO.
            let spill = ssd::select_spill(cache, &resident, remaining, skip)?;
            drop(guard);
            if let Some(spill) = spill {
                ssd::spill(model, spill, cancel)?;
            }
            return Ok(());
        };
        // At capacity, don't make a small miss export a larger complete
        // image just for the soft target. Price the page span, not the
        // singleton gain. Never count an anticipated eviction toward fit.
        let pages = |tokens: u64| tokens.div_ceil(REFERENCE64_PAGE_TOKENS as u64);
        let snapshot = candidates[index].expect("ranked resident");
        if skip != 0
            && pages(snapshot.binding().frontier()) > pages(prompt_tokens as u64)
            && resident
                .prefix_pool_fits(&[(0, 64)])
                .map_err(ServiceError::inference)?
        {
            return Ok(());
        }
        cache
            .cache
            .payloads()
            .nth(skip + index)
            .expect("original selected cache entry")
            .clone()
    };
    let snapshot = victim.resident().expect("resident placement selection");
    let image = match block_on(snapshot.export_host_image()) {
        Ok(image) => image,
        Err(error) if capacity_refusal(&error) => return Ok(()),
        Err(error) => return Err(ServiceError::inference(error)),
    };
    publish_demotion(model, &resident, victim, image, cancel)
}

fn survives_admission(
    model: &Model,
    cache: &TextPrefixCache,
    victim: &Arc<TextPrefixPayload>,
) -> bool {
    cache
        .cold_admission_survivors(model.max_context())
        .is_some_and(|mut survivors| survivors.any(|p| Arc::ptr_eq(p, victim)))
}

fn publish_demotion(
    model: &Model,
    resident: &ResidentTextModel,
    victim: Arc<TextPrefixPayload>,
    image: crate::gpu::ResidentTextHostImage,
    cancel: &AtomicBool,
) -> Result<(), ServiceError> {
    check_cancel(cancel)?;
    let retention = model.prefix_retention;
    let snapshot = victim.resident().expect("resident placement selection");
    if image.frontier() as u64 != snapshot.binding().frontier()
        || image.state_identity() != snapshot.state_identity().map_err(ServiceError::inference)?
    {
        return Err(ServiceError::new(
            500,
            "prefix_cache",
            "exported host image differs from selected snapshot",
        ));
    }
    let before = resident
        .paged_pool_snapshot()
        .map_err(ServiceError::inference)?;
    let moved = {
        let mut guard = model.prefix_cache.lock().map_err(|_| poison())?;
        let Some(cache) = guard.as_mut() else {
            return Ok(());
        };
        cache.cache.expire_idle();
        // Exclude a new escaping reader and recheck physical eligibility.
        // The temporary selection owns the second Arc; no physical credit
        // follows from that count without the original pool proof.
        if Arc::strong_count(&victim) != 2
            || retained_host_bytes(&cache.cache)
                .checked_add(image.reserved_host_bytes())
                .is_none_or(|n| n > retention.host_bytes())
            || !survives_admission(model, &cache.cache, &victim)
            || resident
                .prefix_demotion_candidate(&[Some(snapshot)])
                .map_err(ServiceError::inference)?
                .is_none()
        {
            return Ok(());
        }
        // The eligibility scan may take time; check again at publication.
        check_cancel(cancel)?;
        let moved = cache
            .cache
            .replace_payload(&victim, Arc::new(TextPrefixPayload::Host(image)));
        if moved {
            cache.placement.demotions = cache.placement.demotions.saturating_add(1);
        }
        moved
    };
    // Release the actual source owner outside the semantic cache lock.
    // No capacity reservation or promise is inferred by placement.
    drop(victim);
    if moved
        && let (Some(before), Some(after)) = (
            before,
            resident
                .paged_pool_snapshot()
                .map_err(ServiceError::inference)?,
        )
    {
        let mut guard = model.prefix_cache.lock().map_err(|_| poison())?;
        if let Some(cache) = guard.as_mut() {
            // Observation only: unrelated concurrent invalidation could also
            // retire backing. Never use these totals as a capacity permit.
            cache.placement.observed_idle_pages = cache
                .placement
                .observed_idle_pages
                .saturating_add(after.idle_pages.saturating_sub(before.idle_pages) as u64);
            cache.placement.observed_idle_vector_sets =
                cache.placement.observed_idle_vector_sets.saturating_add(
                    after
                        .vector_idle_sets
                        .saturating_sub(before.vector_idle_sets) as u64,
                );
        }
    }
    Ok(())
}

pub(super) fn restore_idle(
    model: &Arc<Model>,
    state: &mut State,
    prompt: &[u32],
    sharing: Option<PrefixSharingScope>,
    cancel: &AtomicBool,
) -> Result<usize, ServiceError> {
    check_cancel(cancel)?;
    let Some(sharing) = sharing else {
        return SourceText::restore_prefix(model, state, prompt, None);
    };
    let Some((_, prior)) = prompt.split_last() else {
        return Ok(0);
    };
    let identity = state
        .session
        .state_identity()
        .map_err(ServiceError::inference)?;
    if !state.session.supports_cached_continuations() || !reference64_prefix_geometry(&identity) {
        return SourceText::restore_prefix(model, state, prompt, Some(sharing));
    }
    let compatibility = PrefixCompatibility::new(identity, sharing);
    let hit = {
        let mut guard = model.prefix_cache.lock().map_err(|_| poison())?;
        guard.as_mut().and_then(|cache| {
            let hit = cache.cache.lookup(&compatibility, prior)?;
            // Sample before this restore records its own reuse.
            let repeated = matches!(hit.payload.as_ref(), TextPrefixPayload::Host(_))
                && cache.cache.placement_reused(&hit.payload);
            Some((hit, repeated))
        })
    };
    if let Some((hit, repeated)) = hit {
        if let TextPrefixPayload::Host(image) = hit.payload.as_ref() {
            if restore_host(model, state, &compatibility, prior, &hit, image, cancel)? {
                if repeated {
                    retain_restored(model, state, &compatibility, prior, &hit, cancel);
                }
                return Ok(hit.frontier);
            }
        } else if let TextPrefixPayload::Ssd(image) = hit.payload.as_ref() {
            if image.frontier() != hit.frontier || image.state_identity() != identity {
                return Err(ServiceError::new(
                    500,
                    "prefix_cache",
                    "native SSD image differs from original key/frontier",
                ));
            }
            // Measured original Reference64 GPU replay wins over SSD for
            // one aligned chunk at 8K–16K. Keep longer/unqualified gaps
            // on the original restore path.
            if (8192..=16320).contains(&hit.frontier) && hit.frontier.is_multiple_of(64) {
                check_cancel(cancel)?;
                let restored = restore_resident_prefix(
                    model,
                    state,
                    prompt,
                    Some(sharing),
                    Some(hit.frontier - 64),
                )?;
                if restored != 0 {
                    return Ok(restored);
                }
                // Measured original idle RAM restore plus one chunk can
                // also beat the longer SSD transfer at this scale. Unlike
                // a resident fork, RAM can refuse physical admission;
                // keep the original disk hit and try it on refusal.
                let nearby = {
                    let mut guard = model.prefix_cache.lock().map_err(|_| poison())?;
                    guard.as_mut().and_then(|cache| {
                        cache.cache.lookup_where(&compatibility, prior, |p| {
                            matches!(p, TextPrefixPayload::Host(image)
                                if image.frontier() >= hit.frontier - 64
                                    && image.frontier().is_multiple_of(64))
                        })
                    })
                };
                if let Some(nearby) = nearby
                    && let TextPrefixPayload::Host(image) = nearby.payload.as_ref()
                    && restore_host(model, state, &compatibility, prior, &nearby, image, cancel)?
                {
                    return Ok(nearby.frontier);
                }
            }
            if ssd::restore(model, state, &compatibility, prior, &hit, image, cancel)? {
                return Ok(hit.frontier);
            }
        }
        // Hot resident hits need no tier work; refusal/staleness falls back
        // to the best remaining resident checkpoint or normal prefill.
    } else if prior.len() >= 64 {
        demote_cold(model, prompt.len(), cancel)?;
    }
    SourceText::restore_prefix(model, state, prompt, Some(sharing))
}

/// Best effort after a committed idle RAM restore. Snapshot admits only
/// metadata and shares the immutable pages/vector with the private row.
/// No extra upload, eviction or credit for a still-pinned host image.
fn retain_restored(
    model: &Model,
    state: &State,
    compatibility: &PrefixCompatibility<crate::gpu::ResidentTextStateIdentity>,
    prior: &[u32],
    hit: &zerogravity_engine::state_cache::PrefixHit<TextPrefixPayload>,
    cancel: &AtomicBool,
) {
    let TextPrefixPayload::Host(image) = hit.payload.as_ref() else {
        return;
    };
    if let Ok(snapshot) = state.session.snapshot()
        && snapshot.binding().frontier() == hit.frontier as u64
        && snapshot
            .state_identity()
            .is_ok_and(|id| id == *compatibility.state())
        && let Ok(mut guard) = model.prefix_cache.lock()
        && let Some(cache) = guard.as_mut()
        && cache.cache.contains_hit(compatibility, prior, hit)
        && Arc::strong_count(&hit.payload) == 2
        && image.is_unique()
        && !cancel.load(Ordering::Acquire)
    {
        cache.cache.replace_payload(
            &hit.payload,
            Arc::new(TextPrefixPayload::Resident(snapshot)),
        );
    }
}

/// Selected prefill only: no live demotion, no fresh backing. Bound the
/// whole native operation to the physically measured small-model scale.
/// A successful hit uses the exact same original publication function.
pub(super) fn restore_selected(
    model: &Arc<Model>,
    state: &mut State,
    prompt: &[u32],
    sharing: Option<PrefixSharingScope>,
    cancel: &AtomicBool,
) -> Result<Option<usize>, ServiceError> {
    const MAX_FRONTIER: usize = 16384;
    const MAX_PAYLOAD: usize = 224 * 1024 * 1024;
    check_cancel(cancel)?;
    let (Some(sharing), Some((_, prior))) = (sharing, prompt.split_last()) else {
        return Ok(None);
    };
    if state.session.binding().frontier() != 0 || !state.session.supports_cached_continuations() {
        return Ok(None);
    }
    let identity = state
        .session
        .state_identity()
        .map_err(ServiceError::inference)?;
    if !reference64_prefix_geometry(&identity) {
        return Ok(None);
    }
    let compatibility = PrefixCompatibility::new(identity, sharing);
    let hit = {
        let mut guard = model.prefix_cache.lock().map_err(|_| poison())?;
        let Some(cache) = guard.as_mut() else {
            return Ok(None);
        };
        let Some(hit) = cache
            .cache
            .lookup_where(&compatibility, prior, |p| p.disk_bytes() == 0)
        else {
            return Ok(None);
        };
        let TextPrefixPayload::Host(image) = hit.payload.as_ref() else {
            return Ok(None);
        };
        if image.frontier() != hit.frontier || image.state_identity() != identity {
            return Err(ServiceError::new(
                500,
                "prefix_cache",
                "native host image differs from original key/frontier",
            ));
        }
        if hit.frontier > MAX_FRONTIER || image.payload_bytes() > MAX_PAYLOAD {
            return Ok(None);
        }
        cache.placement.selected_attempts = cache.placement.selected_attempts.saturating_add(1);
        hit
    };
    let TextPrefixPayload::Host(image) = hit.payload.as_ref() else {
        unreachable!("selected host image");
    };
    let pending = match block_on(state.session.prepare_host_image_idle(image, Some(cancel))) {
        Ok(pending) => pending,
        Err(error) if capacity_refusal(&error) => return Ok(Some(0)),
        Err(error) => {
            check_cancel(cancel)?;
            return Err(ServiceError::inference(error));
        }
    };
    if publish_host_restore(model, state, &compatibility, prior, &hit, pending, cancel)? {
        if let Some(cache) = model.prefix_cache.lock().map_err(|_| poison())?.as_mut() {
            cache.placement.selected_restores = cache.placement.selected_restores.saturating_add(1);
        }
        Ok(Some(hit.frontier))
    } else {
        Ok(Some(0))
    }
}

/// Original idle RAM restore; private Ready is dropped on refusal or
/// stale publication. Shared by longest and nearby compatible host hits.
fn restore_host(
    model: &Model,
    state: &mut State,
    compatibility: &PrefixCompatibility<crate::gpu::ResidentTextStateIdentity>,
    prior: &[u32],
    hit: &zerogravity_engine::state_cache::PrefixHit<TextPrefixPayload>,
    image: &crate::gpu::ResidentTextHostImage,
    cancel: &AtomicBool,
) -> Result<bool, ServiceError> {
    check_cancel(cancel)?;
    if image.frontier() != hit.frontier || image.state_identity() != *compatibility.state() {
        return Err(ServiceError::new(
            500,
            "prefix_cache",
            "native host image differs from original key/frontier",
        ));
    }
    // Prepared private Ready, no destination publication yet.
    let pending = match block_on(state.session.prepare_host_image(image, Some(cancel))) {
        Ok(pending) => Some(pending),
        Err(error) if capacity_refusal(&error) => None,
        Err(error) => {
            check_cancel(cancel)?;
            return Err(ServiceError::inference(error));
        }
    };
    check_cancel(cancel)?;
    // Expiry, replacement and scope invalidation leave the destination
    // pristine. The original publication function remains authoritative.
    if let Some(pending) = pending {
        publish_host_restore(model, state, compatibility, prior, hit, pending, cancel)
    } else {
        Ok(false)
    }
}

fn publish_host_restore(
    model: &Model,
    state: &mut State,
    compatibility: &PrefixCompatibility<crate::gpu::ResidentTextStateIdentity>,
    prior: &[u32],
    hit: &zerogravity_engine::state_cache::PrefixHit<TextPrefixPayload>,
    pending: crate::gpu::ResidentTextHostImageReady,
    cancel: &AtomicBool,
) -> Result<bool, ServiceError> {
    check_cancel(cancel)?;
    let mut guard = model.prefix_cache.lock().map_err(|_| poison())?;
    let Some(cache) = guard.as_mut() else {
        return Ok(false);
    };
    if !cache.cache.contains_hit(compatibility, prior, hit) {
        return Ok(false);
    }
    // No await under the original cache lock. A cancelled request or stale
    // semantic entry cannot publish an otherwise physically complete root.
    if let Err(error) = state.session.commit_host_image(pending, Some(cancel)) {
        check_cancel(cancel)?;
        return Err(ServiceError::inference(error));
    }
    state.feedback = None;
    state.prefix_publication = Some(cache.cache.publication());
    state.historical_checkpoint = historical_checkpoint(
        &cache.cache,
        compatibility,
        prior,
        hit.frontier,
        model.max_context(),
    );
    cache
        .cache
        .record_placement_reuse(compatibility, prior, hit);
    if hit.payload.disk_bytes() != 0 {
        cache.placement.ssd_restores = cache.placement.ssd_restores.saturating_add(1);
    } else {
        cache.placement.restores = cache.placement.restores.saturating_add(1);
    }
    Ok(true)
}

#[cfg(test)]
pub(in crate::builtins::text::qwen_source) mod qualification;
