use super::*;
#[cfg(any(
    all(feature = "model-qwen35", feature = "cuda"),
    all(feature = "model-qwen35", feature = "hip")
))]
use crate::gpu::{ResidentTextCohortPending, ResidentTextCohortPreparation};
use crate::{
    accelerator::program::InvocationPhase,
    gpu::{
        InferenceReadback, ResidentOutput, ResidentTextPreparation, ResidentTextPublication,
        ResidentToken,
    },
    numerics::{ActivationPrecision, greedy_finite},
    session_root::RootBinding,
};
use futures_lite::future::block_on;
use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};
#[cfg(any(
    all(feature = "model-qwen35", feature = "cuda"),
    all(feature = "model-qwen35", feature = "hip")
))]
use zerogravity_engine::router::waves::Phase;
use zerogravity_engine::state_cache::{PrefixCacheEviction, PrefixCompatibility};
use zerogravity_engine::{
    model_instance::execution::*,
    router::{
        GpuRootObservation, GpuTokenObservation,
        worker::{Active, SchedulerSnapshot},
    },
};
#[cfg(all(feature = "model-qwen35", feature = "hip"))]
pub(super) mod placement;
pub(super) struct SourceText;
#[cfg(any(
    all(feature = "model-qwen35", feature = "cuda"),
    all(feature = "model-qwen35", feature = "hip")
))]
type CohortReady = ResidentTextCohortPending;
#[cfg(not(any(
    all(feature = "model-qwen35", feature = "cuda"),
    all(feature = "model-qwen35", feature = "hip")
)))]
type CohortReady = std::convert::Infallible;
struct Feedback {
    root: RootBinding,
    id: u32,
    device: Option<ResidentToken>,
}
#[cfg(any(
    all(feature = "model-qwen35", feature = "cuda"),
    all(feature = "model-qwen35", feature = "hip")
))]
fn native_phase_compatible(
    first_prefill: Option<(u64, usize)>,
    row_prefill: Option<(u64, usize)>,
    prefill_rows_compatible: bool,
) -> bool {
    match (first_prefill, row_prefill) {
        (Some((first_base, _)), Some((row_base, _))) => {
            first_base == row_base && prefill_rows_compatible
        }
        (None, None) => true,
        _ => false,
    }
}
pub(super) struct State {
    session: ResidentTextSession,
    // Computed from this original committed readback; never presentation IDs.
    feedback: Option<Feedback>,
    // Last semantic lookup against this model's original cache. No new
    // payload can match a previous miss until an insertion publishes.
    prefix_publication: Option<u64>,
    // One optional historical demand beyond an authorized restored
    // frontier. Never a snapshot, restore authority or extra retained owner.
    historical_checkpoint: Option<usize>,
}
fn cancelled() -> ServiceError {
    ServiceError::new(499, "cancelled", "request cancelled")
}
fn phase(base: usize, rows: usize) -> InvocationPhase {
    if base != 0 && rows == 1 {
        InvocationPhase::Decode
    } else {
        InvocationPhase::Prefill
    }
}
fn select(logits: &[f32], vocabulary: u64) -> crate::Result<u32> {
    if logits.len() as u64 != vocabulary {
        return Err(crate::Error::State(
            "source full vocabulary readback extent".into(),
        ));
    }
    ActivationPrecision::Bf16WidenedF32.validate_values(logits)?;
    Ok(greedy_finite(logits)?.0)
}
fn completion(read: &InferenceReadback, consumed: usize, readout: bool) -> Completion {
    Completion {
        forwards: 1,
        dispatches: read.dispatches as u64,
        model_tokens: consumed as u64,
        state_only: !readout,
        ..Completion::default()
    }
}
const REFERENCE64_PAGE_TOKENS: usize = 128;

fn reference64_prefix_geometry(identity: &crate::gpu::ResidentTextStateIdentity) -> bool {
    let geometry = identity.geometry();
    identity.selected().mode == zerogravity_core::provider::ExecutionMode::Native
        && geometry.max_rows() == 64
        && geometry.projection_reference_rows() == Some(64)
        && identity.state_policy()
            == (zerogravity_core::provider::ResidentStatePolicy::Paged {
                page_tokens: REFERENCE64_PAGE_TOKENS,
                max_append_tokens: 64,
            })
}

// Reserve logical headroom for the extra checkpoint and the ordinary
// last-prompt/consumed-continuation entries. This is only an observation;
// the original admitted pool and snapshot reservation still decide capacity.
fn historical_headroom(cache: &TextPrefixCache, target: usize, context: usize) -> bool {
    context
        .checked_mul(2)
        .and_then(|n| n.checked_add(target))
        .is_some_and(|weight| cache.fits_without_eviction(3, weight))
}

fn historical_checkpoint(
    cache: &TextPrefixCache,
    compatibility: &PrefixCompatibility<crate::gpu::ResidentTextStateIdentity>,
    prior: &[u32],
    restored: usize,
    context: usize,
) -> Option<usize> {
    const CHUNK: usize = 64;
    const MIN_PREFIX: usize = 1024;
    let last_prompt = prior.len() - prior.len() % CHUNK;
    if restored >= last_prompt
        || !reference64_prefix_geometry(compatibility.state())
        || !historical_headroom(cache, MIN_PREFIX, context)
    {
        return None;
    }
    let common = cache.common_prefix_len(compatibility, prior);
    let target = common - common % CHUNK;
    // The ordinary last-prompt checkpoint already covers this frontier.
    (target >= MIN_PREFIX
        && target > restored
        && target < last_prompt
        && historical_headroom(cache, target, context))
    .then_some(target)
}

fn retain_prefix(
    model: &Model,
    state: &State,
    prompt: &[u32],
    continuation: &[u32],
    sharing: Option<zerogravity_engine::state_cache::PrefixSharingScope>,
    historical: bool,
) -> Result<(), ServiceError> {
    let Some(sharing) = sharing else {
        return Ok(());
    };
    if !state.session.supports_shared_prefix() {
        return Ok(());
    }
    let frontier = prompt
        .len()
        .checked_add(continuation.len())
        .ok_or_else(|| ServiceError::new(500, "prefix_cache", "prefix length overflow"))?;
    if frontier == 0 || state.session.binding().frontier() as usize != frontier {
        return Err(ServiceError::new(
            500,
            "prefix_cache",
            "committed prefix differs from source session frontier",
        ));
    }
    let mut cache = model.prefix_cache.lock().map_err(|_| poison())?;
    let Some(cache) = cache.as_mut() else {
        return Ok(());
    };
    // Retire expired cache-only metadata before admitting a new snapshot.
    cache.cache.expire_idle();
    if historical {
        // Capacity may have changed since lookup. Never evict solely for
        // this speculative cadence improvement. A peer may also have
        // published this exact frontier meanwhile.
        let context = model.source.plan.context_capacity_tokens();
        if !historical_headroom(&cache.cache, frontier, context) {
            return Ok(());
        }
        let key = PrefixCompatibility::new(
            state
                .session
                .state_identity()
                .map_err(ServiceError::inference)?,
            sharing,
        );
        if cache
            .cache
            .lookup(&key, prompt)
            .is_some_and(|hit| hit.frontier == frontier)
        {
            return Ok(());
        }
    }
    let snapshot = match state.session.snapshot() {
        Ok(snapshot) => snapshot,
        Err(crate::Error::Resource(_)) if state.session.supports_cached_continuations() => {
            return Ok(());
        }
        Err(error) => return Err(ServiceError::inference(error)),
    };
    let compatibility = PrefixCompatibility::new(
        snapshot.state_identity().map_err(ServiceError::inference)?,
        sharing,
    );
    let units: Arc<[u32]> = if continuation.is_empty() {
        Arc::from(prompt)
    } else {
        prompt.iter().chain(continuation).copied().collect()
    };
    cache
        .cache
        .insert(
            compatibility,
            units,
            Arc::new(TextPrefixPayload::Resident(snapshot)),
            frontier,
        )
        .map_err(ServiceError::inference)
}

#[cfg(all(feature = "model-qwen35", feature = "hip"))]
pub(super) fn resident_prefix_victims(
    cache: &TextPrefixCache,
    resident: &ResidentTextModel,
    spans: &[(usize, usize)],
) -> crate::Result<Vec<usize>> {
    let snapshots = cache
        .payloads()
        .map(|payload| {
            if Arc::strong_count(payload) == 1 {
                payload.resident()
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    if cache.policy().uses_replay_cost()
        && cache.payloads().all(|payload| payload.resident().is_some())
        && let Some(costs) = cache.replay_costs()
    {
        return resident
            .prefix_pressure_victims_by_cost(&snapshots, spans, |mask| costs.eviction_cost(mask));
    }
    resident.prefix_pressure_victims(&snapshots, spans)
}

#[cfg(all(feature = "model-qwen35", feature = "hip"))]
pub(super) fn reclaim_prefix_slots(
    cache: &mut TextPrefixCache,
    resident: &ResidentTextModel,
    spans: &[(usize, usize)],
) -> crate::Result<bool> {
    if !resident.supports_cached_continuations() {
        return Ok(false);
    }
    let expired = cache.expire_idle();
    if expired.entries != 0 && resident.prefix_pool_fits(spans)? {
        return Ok(true);
    }
    if cache.is_empty() {
        return Ok(false);
    }
    let victims = resident_prefix_victims(cache, resident, spans)?;
    if victims.is_empty() {
        return Ok(false);
    }
    cache.evict_indices(&victims)?;
    // Only the original pool's actual retirement can permit the one retry.
    // An outstanding reader, completion or new pressure may prevent it.
    resident.prefix_pool_fits(spans)
}

fn reclaim_prefix_pressure(model: &Model, spans: &[(usize, usize)]) -> Result<bool, ServiceError> {
    #[cfg(all(feature = "model-qwen35", feature = "hip"))]
    {
        let resident = model.resident()?;
        if !resident.supports_cached_continuations() {
            return Ok(false);
        }
        let mut cache = model.prefix_cache.lock().map_err(|_| poison())?;
        if let Some(cache) = cache.as_mut() {
            return reclaim_prefix_slots(&mut cache.cache, &resident, spans)
                .map_err(ServiceError::inference);
        }
    }
    #[cfg(not(all(feature = "model-qwen35", feature = "hip")))]
    let _ = (model, spans);
    Ok(false)
}

/// Preparation::Capacity proves no submission. Retry at most once after
/// an observed relevant pool deficit has actually become satisfiable.
fn prepare_with_retention<T>(
    model: &Model,
    spans: impl FnOnce() -> Vec<(usize, usize)>,
    mut prepare: impl FnMut() -> crate::Result<T>,
    capacity: impl FnOnce(&T) -> bool,
) -> Result<T, ServiceError> {
    let result = prepare().map_err(ServiceError::inference)?;
    if capacity(&result) && reclaim_prefix_pressure(model, &spans())? {
        prepare().map_err(ServiceError::inference)
    } else {
        Ok(result)
    }
}

fn restore_resident_prefix(
    model: &Arc<Model>,
    state: &mut State,
    prompt: &[u32],
    sharing: Option<zerogravity_engine::state_cache::PrefixSharingScope>,
    minimum: Option<usize>,
) -> Result<usize, ServiceError> {
    let Some(sharing) = sharing else {
        return Ok(0);
    };
    if !state.session.supports_shared_prefix() {
        return Ok(0);
    }
    // Cached state-only checkpoints have no logit feedback. At least
    // the final prompt token must execute on the destination session.
    let Some((_, prior)) = prompt.split_last() else {
        return Ok(0);
    };
    let (compatibility, hit) = {
        let mut cache = model.prefix_cache.lock().map_err(|_| poison())?;
        let Some(cache) = cache.as_mut() else {
            return Ok(0);
        };
        let publication = cache.cache.publication();
        if state.prefix_publication == Some(publication) {
            return Ok(0);
        }
        let compatibility = PrefixCompatibility::new(
            state
                .session
                .state_identity()
                .map_err(ServiceError::inference)?,
            sharing,
        );
        let hit = cache.cache.lookup_where(&compatibility, prior, |payload| {
            payload.resident().is_some()
        });
        if minimum.is_some_and(|minimum| {
            !hit.as_ref()
                .is_some_and(|hit| hit.frontier >= minimum && hit.frontier.is_multiple_of(64))
        }) {
            return Ok(0);
        }
        state.prefix_publication = Some(publication);
        state.historical_checkpoint = if state.session.supports_cached_continuations() {
            historical_checkpoint(
                &cache.cache,
                &compatibility,
                prior,
                hit.as_ref().map_or(0, |hit| hit.frontier),
                model.source.plan.context_capacity_tokens(),
            )
        } else {
            None
        };
        (compatibility, hit)
    };
    if let Some(hit) = hit {
        let snapshot = hit.payload.resident().expect("resident lookup filter");
        if snapshot.binding().frontier() != hit.frontier as u64
            || snapshot.state_identity().map_err(ServiceError::inference)? != *compatibility.state()
        {
            return Err(ServiceError::new(
                500,
                "prefix_cache",
                "cached snapshot differs from original key/frontier",
            ));
        }
        state
            .session
            .fork_shared_prefix(snapshot)
            .map_err(ServiceError::inference)?;
        state.feedback = None;
        if let Some(cache) = model.prefix_cache.lock().map_err(|_| poison())?.as_mut() {
            if model.prefix_retention.host_mib != 0 {
                cache
                    .cache
                    .record_placement_reuse(&compatibility, prior, &hit);
            } else {
                cache.cache.record_reuse(&compatibility, prior, &hit);
            }
        }
        return Ok(hit.frontier);
    }
    Ok(0)
}

impl Executor for SourceText {
    type Model = Arc<Model>;
    type State = State;
    type Lease = Arc<Model>;
    type Ready = CohortReady;
    fn open(
        model: &Self::Model,
        _: &str,
        flag: &Arc<AtomicBool>,
        _: &ServingHost,
    ) -> Result<(State, Self::Lease), ServiceError> {
        if flag.load(Ordering::Acquire) {
            return Err(cancelled());
        }
        let resident = model.resident()?;
        let session = match block_on(resident.session()) {
            Err(crate::Error::Limit(reason)) if reason == "resident pool exhausted" => {
                if !reclaim_prefix_pressure(model, &[(0, 0)])? {
                    return Err(ServiceError::inference(crate::Error::Limit(reason)));
                }
                if flag.load(Ordering::Acquire) {
                    return Err(cancelled());
                }
                block_on(resident.session()).map_err(ServiceError::inference)?
            }
            result => result.map_err(ServiceError::inference)?,
        };
        Ok((
            State {
                session,
                feedback: None,
                prefix_publication: None,
                historical_checkpoint: None,
            },
            model.clone(),
        ))
    }
    fn prefill(model: &Self::Model) -> Prefill {
        Prefill::Chunks(model.source.plan.max_chunk_rows())
    }
    fn group(_: &Self::Model) -> usize {
        0
    }
    fn frontier(state: &State) -> usize {
        state.session.binding().frontier() as usize
    }
    fn selected(state: &mut State) -> Result<u32, ServiceError> {
        state
            .feedback
            .as_ref()
            .filter(|feedback| feedback.root == state.session.binding())
            .map(|feedback| feedback.id)
            .ok_or_else(|| {
                ServiceError::new(
                    500,
                    "source_feedback",
                    "original committed feedback absent or stale",
                )
            })
    }
    fn has_feedback(state: &State) -> bool {
        state.feedback.is_some()
    }
    fn restore_prefix(
        model: &Self::Model,
        state: &mut State,
        prompt: &[u32],
        sharing: Option<zerogravity_engine::state_cache::PrefixSharingScope>,
    ) -> Result<usize, ServiceError> {
        restore_resident_prefix(model, state, prompt, sharing, None)
    }
    fn restore_idle_prefix(
        model: &Self::Model,
        state: &mut State,
        prompt: &[u32],
        sharing: Option<zerogravity_engine::state_cache::PrefixSharingScope>,
        cancel: &AtomicBool,
    ) -> Result<usize, ServiceError> {
        #[cfg(all(feature = "model-qwen35", feature = "hip"))]
        if model.prefix_retention.host_mib != 0 {
            return placement::restore_idle(model, state, prompt, sharing, cancel);
        }
        #[cfg(not(all(feature = "model-qwen35", feature = "hip")))]
        let _ = cancel;
        Self::restore_prefix(model, state, prompt, sharing)
    }
    fn restore_selected_prefix(
        model: &Self::Model,
        state: &mut State,
        prompt: &[u32],
        sharing: Option<zerogravity_engine::state_cache::PrefixSharingScope>,
        cancel: &AtomicBool,
    ) -> Result<Option<usize>, ServiceError> {
        #[cfg(all(feature = "model-qwen35", feature = "hip"))]
        if model.prefix_retention.live_promotion {
            return placement::restore_selected(model, state, prompt, sharing, cancel);
        }
        let _ = (model, state, prompt, sharing, cancel);
        Ok(None)
    }
    fn fresh_prefix_reuse(_: &Self::Model, state: &State) -> bool {
        state.prefix_publication.is_some() && state.session.supports_cached_continuations()
    }
    fn coalesce_cold_prefix(model: &Self::Model, state: &State) -> bool {
        // Actual prepared identity, not a requested CLI setting. Only the
        // admitted R64 reference partition has cross-width prefix evidence.
        Self::fresh_prefix_reuse(model, state)
            && state
                .session
                .state_identity()
                .is_ok_and(|identity| reference64_prefix_geometry(&identity))
    }
    fn cache_prefix(
        model: &Self::Model,
        state: &State,
        prefix: &[u32],
        remaining: usize,
        demanded: bool,
        sharing: Option<zerogravity_engine::state_cache::PrefixSharingScope>,
    ) -> Result<(), ServiceError> {
        // Keep the original state-only prompt cadence. Reference64 shares
        // only the canonical full-chunk prefill partition; completion roots
        // may have used a private tail or different decode arithmetic.
        // A live common-frontier dependency can request an additional
        // original committed checkpoint.
        if !prefix.len().is_multiple_of(64)
            && state.session.supports_cached_continuations()
            && reference64_prefix_geometry(
                &state
                    .session
                    .state_identity()
                    .map_err(ServiceError::inference)?,
            )
        {
            return Ok(());
        }
        let historical = state.session.supports_cached_continuations()
            && !demanded
            && remaining > model.source.plan.max_chunk_rows();
        if historical && state.historical_checkpoint != Some(prefix.len()) {
            return Ok(());
        }
        retain_prefix(model, state, prefix, &[], sharing, historical)
    }

    fn cache_completed(
        model: &Self::Model,
        state: &State,
        prompt: &[u32],
        generated: &[u32],
        sharing: Option<zerogravity_engine::state_cache::PrefixSharingScope>,
    ) -> Result<(), ServiceError> {
        if sharing.is_none() || !state.session.supports_cached_continuations() {
            return Ok(());
        }
        // The last presented token may not have been consumed. Only cache
        // the history covered by the original committed root.
        let consumed = (state.session.binding().frontier() as usize)
            .checked_sub(prompt.len())
            .filter(|&count| count <= generated.len())
            .ok_or_else(|| {
                ServiceError::new(
                    500,
                    "prefix_cache",
                    "completed continuation frontier differs from token history",
                )
            })?;
        // The same token history does not establish identical state across
        // decode and fresh prefill. Until that arithmetic is qualified, keep
        // Reference64 completion roots private and reuse the earlier aligned
        // state-only checkpoint instead. Preserve the stock cache contract.
        if reference64_prefix_geometry(
            &state
                .session
                .state_identity()
                .map_err(ServiceError::inference)?,
        ) {
            return Ok(());
        }
        retain_prefix(model, state, prompt, &generated[..consumed], sharing, false)
    }

    fn invalidate_prefix_scope(
        models: &BTreeMap<String, Self::Model>,
        sharing: zerogravity_engine::state_cache::PrefixSharingScope,
    ) -> Result<zerogravity_engine::state_cache::PrefixCacheEviction, ServiceError> {
        let mut seen = Vec::<Self::Model>::new();
        let mut total = PrefixCacheEviction::default();
        for model in models.values() {
            if seen.iter().any(|prior| Arc::ptr_eq(prior, model)) {
                continue;
            }
            seen.push(model.clone());
            let mut cache = model.prefix_cache.lock().map_err(|_| poison())?;
            if let Some(cache) = cache.as_mut() {
                let evicted = cache.cache.invalidate_scope(sharing);
                total.entries = total.entries.checked_add(evicted.entries).ok_or_else(|| {
                    ServiceError::new(500, "prefix_cache", "eviction entry count overflow")
                })?;
                total.weight = total.weight.checked_add(evicted.weight).ok_or_else(|| {
                    ServiceError::new(500, "prefix_cache", "eviction weight overflow")
                })?;
            }
        }
        Ok(total)
    }
    #[cfg(any(
        all(feature = "model-qwen35", feature = "cuda"),
        all(feature = "model-qwen35", feature = "hip")
    ))]
    fn cohort_eligible(row: &Active<Self>) -> bool {
        let device_greedy = row.state.session.supports_device_greedy();
        if row.cursor < row.prompt.len() {
            let rows = row.prefill_count();
            if !row
                .model
                .resident()
                .is_ok_and(|model| model.prefill_rows_compatible(rows, rows))
            {
                return false;
            }
            let frontier = row.state.session.binding().frontier() as usize;
            rows != 0
                && rows <= row.model.source.plan.max_chunk_rows()
                && !row.packet_presented
                && row.blocked_since.is_none()
                && row.state.feedback.is_none()
                && frontier == row.cursor
                && frontier
                    .checked_add(rows)
                    .is_some_and(|end| end <= row.model.source.plan.context_capacity_tokens())
        } else {
            row.packet_presented
                && row.blocked_since.is_none()
                && row.state.feedback.as_ref().is_some_and(|feedback| {
                    feedback.root == row.state.session.binding()
                        && feedback.device.is_some() == device_greedy
                })
        }
    }
    #[cfg(any(
        all(feature = "model-qwen35", feature = "cuda"),
        all(feature = "model-qwen35", feature = "hip")
    ))]
    fn compatible(first: &Active<Self>, row: &Active<Self>) -> bool {
        let prefill = |row: &Active<Self>| {
            (row.cursor < row.prompt.len())
                .then(|| (row.state.session.binding().frontier(), row.prefill_count()))
        };
        if !Arc::ptr_eq(&first.model, &row.model) {
            return false;
        }
        let first_prefill = prefill(first);
        let row_prefill = prefill(row);
        if first_prefill.is_none() && row_prefill.is_none() {
            return first
                .state
                .session
                .decode_frontiers_compatible(&row.state.session);
        }
        let rows_compatible = match (first_prefill, row_prefill) {
            (Some((_, left)), Some((_, right))) => first
                .model
                .resident()
                .is_ok_and(|model| model.prefill_rows_compatible(left, right)),
            _ => false,
        };
        native_phase_compatible(first_prefill, row_prefill, rows_compatible)
    }
    #[cfg(any(
        all(feature = "model-qwen35", feature = "cuda"),
        all(feature = "model-qwen35", feature = "hip")
    ))]
    fn validate_cohort(rows: &[Active<Self>], work: CohortWork) -> Result<(), ServiceError> {
        let phase_matches = match work.phase {
            Phase::Prefill => rows.iter().all(|row| row.cursor < row.prompt.len()),
            Phase::Decode => rows.iter().all(|row| row.cursor == row.prompt.len()),
        };
        let output_matches = match work.phase {
            Phase::Prefill => rows
                .iter()
                .all(|row| work.state_only == row.prefill_has_successor()),
            Phase::Decode => !work.state_only,
        };
        let valid_width = match work.phase {
            Phase::Prefill => zerogravity_core::provider::is_cohort_width(work.cohort_width),
            Phase::Decode => zerogravity_core::provider::is_decode_width(work.cohort_width),
        };
        if !valid_width
            || rows.len() != work.cohort_width
            || !phase_matches
            || !output_matches
            || rows.iter().any(|row| !Self::cohort_eligible(row))
            || rows[1..].iter().any(|row| !Self::compatible(&rows[0], row))
        {
            return Err(ServiceError::new(
                500,
                "source_cohort",
                "source cohort requires compatible native rows",
            ));
        }
        Ok(())
    }
    #[cfg(any(
        all(feature = "model-qwen35", feature = "cuda"),
        all(feature = "model-qwen35", feature = "hip")
    ))]
    fn prepare(
        rows: &mut [Active<Self>],
        work: CohortWork,
    ) -> Result<Preparation<Self::Ready>, ServiceError> {
        Self::validate_cohort(rows, work)?;
        let model_tokens = rows.iter().try_fold(0u64, |sum, row| {
            let tokens = match work.phase {
                Phase::Prefill => row.prefill_count(),
                Phase::Decode => 1,
            };
            sum.checked_add(u64::try_from(tokens).map_err(|_| {
                ServiceError::new(500, "source_cohort", "cohort model-token count overflow")
            })?)
            .ok_or_else(|| {
                ServiceError::new(500, "source_cohort", "cohort model-token count overflow")
            })
        })?;
        let model = rows[0].model.resident()?;
        let spans = || {
            rows.iter()
                .map(|row| {
                    (
                        Self::frontier(&row.state),
                        if work.phase == Phase::Prefill {
                            row.prefill_count()
                        } else {
                            1
                        },
                    )
                })
                .collect::<Vec<_>>()
        };
        let capacity = |result: &ResidentTextCohortPreparation| {
            matches!(result, ResidentTextCohortPreparation::Capacity)
        };
        let ready = match work.phase {
            Phase::Prefill => {
                let invocations = rows
                    .iter()
                    .map(|row| {
                        let end = row.cursor.checked_add(row.prefill_count()).ok_or_else(|| {
                            crate::Error::Limit("source cohort prefill cursor".into())
                        })?;
                        row.model.source.plan.bind_invocation(
                            InvocationPhase::Prefill,
                            Self::frontier(&row.state),
                            Arc::from(&row.prompt[row.cursor..end]),
                            !work.state_only,
                        )
                    })
                    .collect::<crate::Result<Vec<_>>>()
                    .map_err(ServiceError::inference)?;
                let inputs = rows
                    .iter()
                    .zip(&invocations)
                    .map(|(row, invocation)| (&row.state.session, invocation.bound_invocation()))
                    .collect::<Vec<_>>();
                match prepare_with_retention(
                    &rows[0].model,
                    spans,
                    || block_on(model.prepare_prefill_cohort_admitted(&inputs)),
                    capacity,
                )? {
                    ResidentTextCohortPreparation::Capacity => {
                        return Ok(Preparation::Capacity);
                    }
                    ResidentTextCohortPreparation::Ready(ready) => ready,
                }
            }
            Phase::Decode => {
                let invocations = rows
                    .iter()
                    .map(|row| {
                        let feedback = row.state.feedback.as_ref().expect("validated feedback");
                        row.model.source.plan.bind_invocation(
                            InvocationPhase::Decode,
                            Self::frontier(&row.state),
                            Arc::from([feedback.id]),
                            true,
                        )
                    })
                    .collect::<crate::Result<Vec<_>>>()
                    .map_err(ServiceError::inference)?;

                if rows[0].state.session.supports_device_greedy() {
                    let inputs = rows
                        .iter()
                        .zip(&invocations)
                        .map(|(row, invocation)| {
                            (
                                &row.state.session,
                                invocation.bound_invocation(),
                                row.state
                                    .feedback
                                    .as_ref()
                                    .and_then(|feedback| feedback.device.as_ref())
                                    .expect("validated device feedback"),
                            )
                        })
                        .collect::<Vec<_>>();
                    match prepare_with_retention(
                        &rows[0].model,
                        spans,
                        || block_on(model.prepare_greedy_decode_cohort_admitted(&inputs)),
                        capacity,
                    )? {
                        ResidentTextCohortPreparation::Capacity => {
                            return Ok(Preparation::Capacity);
                        }
                        ResidentTextCohortPreparation::Ready(ready) => ready,
                    }
                } else {
                    #[cfg(all(feature = "model-qwen35", feature = "hip"))]
                    {
                        let inputs = rows
                            .iter()
                            .zip(&invocations)
                            .map(|(row, invocation)| {
                                (&row.state.session, invocation.bound_invocation())
                            })
                            .collect::<Vec<_>>();
                        match prepare_with_retention(
                            &rows[0].model,
                            spans,
                            || block_on(model.prepare_decode_cohort_admitted(&inputs)),
                            capacity,
                        )? {
                            ResidentTextCohortPreparation::Capacity => {
                                return Ok(Preparation::Capacity);
                            }
                            ResidentTextCohortPreparation::Ready(ready) => ready,
                        }
                    }
                    #[cfg(not(all(feature = "model-qwen35", feature = "hip")))]
                    {
                        return Err(ServiceError::new(
                            500,
                            "source_cohort",
                            "host-logit cohort requires HIP",
                        ));
                    }
                }
            }
        };
        let fused = ready.fused_dispatches() != 0;
        Ok(Preparation::Ready(Completed {
            completion: Completion {
                quanta: rows.len() as u64,
                forwards: 1,
                dispatches: ready.dispatches() as u64,
                model_tokens,
                committed_roots: 0,
                fused_projections: ready.fused_dispatches() as u64,
                fused_sampler: ready.native_greedy_dispatches() as u64,
                cohort_width: if fused { rows.len() } else { 0 },
                state_only: work.state_only,
            },
            ready,
            fused,
        }))
    }
    #[cfg(any(
        all(feature = "model-qwen35", feature = "cuda"),
        all(feature = "model-qwen35", feature = "hip")
    ))]
    fn commit(
        ready: Self::Ready,
        rows: &mut [Active<Self>],
        work: CohortWork,
    ) -> Result<Publication, ServiceError> {
        Self::validate_cohort(rows, work)?;
        let mut sessions = rows
            .iter_mut()
            .map(|row| &mut row.state.session)
            .collect::<Vec<_>>();
        let receipts = ready
            .commit(&mut sessions)
            .map_err(ServiceError::inference)?;
        drop(sessions);
        if receipts.len() != rows.len() {
            return Err(ServiceError::new(
                500,
                "source_cohort_receipts",
                "source cohort publisher returned a different row count",
            ));
        }
        let committed = Instant::now();
        let published = rows
            .iter_mut()
            .zip(receipts)
            .map(|(row, read)| {
                let consumed = match work.phase {
                    Phase::Prefill => row.prefill_count(),
                    Phase::Decode => 1,
                };
                if work.state_only {
                    if read.state_only_steps != 1
                        || read.logit_steps != 0
                        || !read.logits.is_empty()
                        || read.device_token.is_some()
                    {
                        return Err(ServiceError::new(
                            500,
                            "source_cohort_prefix_readout",
                            "state-only source cohort produced a generated readout",
                        ));
                    }
                    return Ok(Published {
                        consumed,
                        readout: false,
                        observed_at: committed,
                        observation: None,
                    });
                }
                if read.logit_steps != 1 {
                    return Err(ServiceError::new(
                        500,
                        "source_cohort_readout",
                        "source cohort completion returned invalid readout",
                    ));
                }
                let (id, device) = if let Some(token) = read.device_token.clone() {
                    if !read.logits.is_empty() {
                        return Err(ServiceError::new(
                            500,
                            "source_cohort_readout",
                            "device-token cohort also returned host logits",
                        ));
                    }
                    (token.id, Some(token))
                } else {
                    let id = select(&read.logits, row.model.vocabulary_size())
                        .map_err(ServiceError::inference)?;
                    (id, None)
                };
                let root = row.state.session.binding();
                row.state.feedback = Some(Feedback { root, id, device });
                Ok(Published {
                    consumed,
                    readout: true,
                    observed_at: committed,
                    observation: Some(GpuTokenObservation {
                        producer_frontier: root.frontier(),
                        producer_root: Some(GpuRootObservation::committed(root)),
                        fused_cohort: None,
                    }),
                })
            })
            .collect();
        Ok(Publication::Committed(published))
    }
    fn single(row: &mut Active<Self>) -> Result<SingleCompleted, ServiceError> {
        let (ids, consumed, readout): (Arc<[u32]>, usize, bool) = if row.cursor < row.prompt.len() {
            let end = row.cursor + row.prefill_count();
            (
                Arc::from(&row.prompt[row.cursor..end]),
                end - row.cursor,
                end == row.prompt.len(),
            )
        } else {
            (Arc::from([Self::selected(&mut row.state)?]), 1, true)
        };
        let base = Self::frontier(&row.state);
        let mode = phase(base, consumed);
        let device_greedy = readout && row.state.session.supports_device_greedy();
        let device_input = if mode == InvocationPhase::Decode {
            row.state
                .feedback
                .as_ref()
                .filter(|feedback| feedback.root == row.state.session.binding())
                .and_then(|feedback| feedback.device.clone())
        } else {
            None
        };
        let invocation = row
            .model
            .source
            .plan
            .bind_invocation(mode, base, ids, readout)
            .map_err(ServiceError::inference)?;
        // Always drive submitted work to original completion/quarantine. No
        // cancellation race, dropped submitted future, or retry after an error.
        let pending = match prepare_with_retention(
            &row.model,
            || vec![(base, consumed)],
            || {
                block_on(async {
                    if device_greedy {
                        if let Some(token) = device_input.as_ref() {
                            row.state
                                .session
                                .prepare_greedy_device_token(
                                    invocation.bound_invocation(),
                                    mode,
                                    token,
                                    Some(row.cancelled.clone()),
                                )
                                .await
                        } else {
                            row.state
                                .session
                                .prepare_greedy(
                                    invocation.bound_invocation(),
                                    mode,
                                    Some(row.cancelled.clone()),
                                )
                                .await
                        }
                    } else {
                        row.state
                            .session
                            .prepare(
                                invocation.bound_invocation(),
                                mode,
                                if readout {
                                    ResidentOutput::Logits
                                } else {
                                    ResidentOutput::StateOnly
                                },
                                Some(row.cancelled.clone()),
                            )
                            .await
                    }
                })
            },
            |result| matches!(result, ResidentTextPreparation::Capacity),
        )? {
            ResidentTextPreparation::Ready(pending) => pending,
            ResidentTextPreparation::Capacity => {
                return Err(ServiceError::new(
                    503,
                    "source_capacity",
                    "original prelaunch capacity refused",
                ));
            }
            ResidentTextPreparation::CancelledBeforeLaunch => return Err(cancelled()),
        };
        let mut completed = completion(pending.readback(), consumed, readout);
        // Validate actual completed logits before publishing. Failed selection
        // drops only a known-completed candidate and still counts its work.
        let selected = if readout {
            let selected = if device_greedy {
                pending
                    .readback()
                    .device_token
                    .as_ref()
                    .map(|token| token.id)
                    .ok_or_else(|| crate::Error::State("ordinary CUDA greedy packet absent".into()))
            } else {
                select(&pending.readback().logits, row.model.vocabulary_size())
            };
            match selected {
                Ok(id) => Some(id),
                Err(error) => {
                    return Ok(SingleCompleted {
                        completion: completed,
                        published: Err(ServiceError::inference(error)),
                    });
                }
            }
        } else {
            None
        };
        let published = match row.state.session.commit(pending) {
            Err(error) => Err(ServiceError::inference(error)),
            Ok(ResidentTextPublication::Discarded(_readback)) => Err(cancelled()),
            Ok(ResidentTextPublication::Committed(readback)) => {
                completed.committed_roots = 1;
                let root = row.state.session.binding();
                row.state.feedback = selected.map(|id| Feedback {
                    root,
                    id,
                    device: readback.device_token.clone(),
                });
                Ok(Published {
                    consumed,
                    readout,
                    observed_at: Instant::now(),
                    observation: readout.then(|| GpuTokenObservation {
                        producer_frontier: root.frontier(),
                        producer_root: Some(GpuRootObservation::committed(root)),
                        fused_cohort: None,
                    }),
                })
            }
        };
        Ok(SingleCompleted {
            completion: completed,
            published,
        })
    }
    fn retire(models: &BTreeMap<String, Self::Model>) -> Result<(), ServiceError> {
        for model in models.values() {
            {
                let cache = model.prefix_cache.lock().map_err(|_| poison())?.take();
                // Retire cached readers and their host backing before the resident.
                drop(cache);
            }
            let resident = model.resident.lock().map_err(|_| poison())?.take();
            if let Some(resident) = resident {
                block_on(resident.shutdown()).map_err(ServiceError::inference)?;
            }
        }
        Ok(())
    }
    fn diagnostics(
        models: &BTreeMap<String, Self::Model>,
        snapshot: &SchedulerSnapshot,
    ) -> Result<serde_json::Value, ServiceError> {
        let mut report = super::super::gpu::report::render(
            snapshot,
            super::super::gpu::report::Resources::ordinary(snapshot),
        );
        // One physical host ledger; no observed backend/source subdivision.
        report["model_host_reserved_bytes"] = serde_json::Value::Null;
        report["backend_host_reserved_bytes"] = serde_json::Value::Null;
        report["model_and_backend_host_reserved_bytes"] = serde_json::json!(
            snapshot
                .host
                .as_ref()
                .and_then(|host| { host.reserved_bytes.checked_sub(host.serving_reserved_bytes) })
        );
        let mut source_models = Vec::with_capacity(models.len());
        for (alias, model) in models {
            let metadata = &model.source.metadata;
            let prefix_cache = model
                .prefix_cache
                .lock()
                .map_err(|_| poison())?
                .as_ref()
                .map(|cache| {
                    (
                        cache.cache.snapshot(),
                        cache.cache.policy(),
                        cache.cache.idle_timeout(),
                        (model.prefix_retention.host_mib != 0).then(|| {
                            #[allow(unused_mut)]
                            let mut report=serde_json::json!({
                            "resident_entries": cache.cache.payloads().filter(|p| p.resident().is_some()).count(),
                            "resident_target": model.prefix_retention.resident_target(cache.cache.snapshot().max_entries),
                            "host_entries": cache.cache.payloads().filter(|p| p.host_bytes() != 0 && p.disk_bytes()==0).count(),
                            "host_bytes": cache.cache.payloads().map(|p| p.host_bytes()).sum::<usize>(),
                            "host_limit_bytes": model.prefix_retention.host_bytes(),
                            "demotions": cache.placement.demotions,
                            "restores": cache.placement.restores,
                            "selected_attempts": cache.placement.selected_attempts,
                            "selected_restores": cache.placement.selected_restores,
                            "observed_idle_pages": cache.placement.observed_idle_pages,
                            "observed_idle_vector_sets": cache.placement.observed_idle_vector_sets,
                            });
                            #[cfg(feature="hip")]
                            if let Some(store)=&cache.ssd_store {
                                report["ssd"]=serde_json::json!({
                                    "entries":cache.cache.payloads().filter(|p|p.disk_bytes()!=0).count(),
                                    "bytes":cache.cache.payloads().map(|p|p.disk_bytes()).sum::<u64>(),
                                    "metadata_host_bytes":cache.cache.payloads().filter(|p|p.disk_bytes()!=0).map(|p|p.host_bytes()).sum::<usize>(),
                                    "reserved_bytes":store.reserved_bytes(),
                                    "limit_bytes":store.max_bytes(),
                                    "spills":cache.placement.ssd_spills,
                                    "restores":cache.placement.ssd_restores,
                                    "failures":cache.placement.ssd_failures,
                                });
                            }
                            report
                        }),
                    )
                });
            // Snapshot the actual prepared owner, not the earlier smart
            // candidate estimate. Alias rows describe shared ownership; they
            // must not be summed as separate reservations.
            let resident = model.resident.lock().map_err(|_| poison())?;
            let preparation = resident.as_ref().map(|resident| {
                use zerogravity_core::provider::PreparedExecutable;
                let fit = resident.admission();
                let prepared = resident.prepared_text().ok_or_else(|| {
                    ServiceError::new(500, "source_owner", "original prepared text absent")
                })?;
                // Legacy wire projection of the actual typed inventory.
                let mut report = serde_json::to_value(fit)
                    .map_err(|error| ServiceError::from_cause(500, "diagnostics", error))?;
                report["device"] = serde_json::json!({ "namespace": fit.device.backend, "identity": fit.device.device });
                report["provider"] = serde_json::json!(format!("{:?}", prepared.selected().provider));
                report["mode"] = serde_json::json!(format!("{:?}", prepared.selected().mode));
                report["numerical_profile"] = serde_json::json!(format!("{:?}", prepared.model().program().numerical_profile()));
                report["observation_support"] = serde_json::json!(format!("{:?}", prepared.observations()));
                report["state_policy"] = serde_json::json!(resident.state_policy());
                report["min_rows"] = serde_json::json!(prepared.supported_rows().start());
                report["max_rows"] = serde_json::json!(prepared.supported_rows().end());
                Ok::<_, ServiceError>(report)
            }).transpose()?;
            let paged_pool = resident
                .as_ref()
                .map(|resident| resident.paged_pool_snapshot())
                .transpose()
                .map_err(ServiceError::inference)?
                .flatten();
            drop(resident);
            let mut model_report = serde_json::json!({
                "alias": alias,
                "family": metadata.family,
                "repository": metadata.repository,
                "revision": metadata.revision,
                "hidden_width": metadata.hidden_width,
                "context": model.max_context(),
                "prefill_rows": model.source.plan.max_chunk_rows(),
                "projection_reference_rows": model.source.plan.plan().source_plan_geometry().and_then(|g| g.projection_reference_rows()),
                "numerical_contract": format!("{:?}", model.source.plan.source_seal().numerical_contract()),
                "preparation": preparation,
            });
            {
                model_report["prefix_retention"] = serde_json::json!(model.prefix_retention);
                model_report["prefix_cache"] = prefix_cache
                    .map(|(cache, policy, idle_timeout, placement)| {
                        let mut report = serde_json::json!({
                            "policy": policy.as_str(),
                            "idle_secs": idle_timeout.map_or(0, |ttl| ttl.as_secs()),
                            "entries": cache.entries,
                            "weight": cache.weight,
                            "max_entries": cache.max_entries,
                            "max_weight": cache.max_weight,
                        });
                        if let Some(placement) = placement {
                            report["placement"] = placement;
                        }
                        report
                    })
                    .unwrap_or(serde_json::Value::Null);
                model_report["paged_pool"] = paged_pool
                    .map(|pool| {
                        serde_json::json!({
                            "allocated_pages": pool.allocated_pages,
                            "idle_pages": pool.idle_pages,
                            "occupied_pages": pool.allocated_pages - pool.idle_pages,
                            "max_pages": pool.max_pages,
                            "page_bytes": pool.page_bytes,
                            "vector_allocated_sets": pool.vector_allocated_sets,
                            "vector_idle_sets": pool.vector_idle_sets,
                            "max_vector_sets": pool.max_vector_sets,
                            "vector_set_bytes": pool.vector_set_bytes,
                        })
                    })
                    .unwrap_or(serde_json::Value::Null);
            }
            source_models.push(model_report);
        }
        report["source_models"] = serde_json::Value::Array(source_models);
        Ok(report)
    }
}
#[cfg(all(test, feature = "model-qwen35", feature = "hip"))]
pub(super) fn qualify_late_restore(
    model: &Arc<Model>,
    fresh: ResidentTextSession,
    cached: &crate::gpu::ResidentTextSnapshot,
    prompt: &[u32],
) -> ResidentTextSession {
    use zerogravity_engine::state_cache::PrefixSharingScope;
    let mut state = State {
        session: fresh,
        feedback: None,
        prefix_publication: None,
        historical_checkpoint: None,
    };
    let scope = PrefixSharingScope::fresh().unwrap();
    assert_eq!(
        SourceText::restore_prefix(model, &mut state, prompt, Some(scope)).unwrap(),
        0
    );
    assert!(SourceText::fresh_prefix_reuse(model, &state));
    assert_eq!(
        SourceText::restore_prefix(model, &mut state, prompt, Some(scope)).unwrap(),
        0
    );
    let frontier = cached.binding().frontier() as usize;
    let identity = cached.state_identity().unwrap();
    for sharing in [PrefixSharingScope::fresh().unwrap(), scope] {
        model
            .prefix_cache
            .lock()
            .unwrap()
            .as_mut()
            .unwrap()
            .cache
            .insert(
                PrefixCompatibility::new(identity, sharing),
                Arc::from(&prompt[..frontier]),
                Arc::new(TextPrefixPayload::Resident(cached.clone())),
                frontier,
            )
            .unwrap();
        let restored = SourceText::restore_prefix(model, &mut state, prompt, Some(scope)).unwrap();
        assert_eq!(restored, if sharing == scope { frontier } else { 0 });
    }
    assert_eq!(SourceText::frontier(&state), frontier);
    assert!(!SourceText::has_feedback(&state));
    model
        .prefix_cache
        .lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .cache
        .clear();
    state.session
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn initialized_single_prompt_tail_is_decode_not_cached_chunk() {
        assert_eq!(phase(0, 1), InvocationPhase::Prefill);
        assert_eq!(phase(64, 1), InvocationPhase::Decode);
        assert_eq!(phase(64, 17), InvocationPhase::Prefill);
        assert_eq!(phase(47, 64), InvocationPhase::Prefill);
    }
    #[cfg(all(feature = "model-qwen35", feature = "cuda"))]
    #[test]
    fn native_prefill_requires_same_base_and_reduction_compatible_rows() {
        assert!(native_phase_compatible(Some((0, 48)), Some((0, 49)), true));
        assert!(!native_phase_compatible(
            Some((0, 47)),
            Some((0, 48)),
            false
        ));
        assert!(!native_phase_compatible(
            Some((47, 17)),
            Some((48, 17)),
            true
        ));
        assert!(!native_phase_compatible(Some((47, 17)), None, true));
        assert!(native_phase_compatible(None, None, false));
    }
    #[test]
    fn feedback_uses_complete_finite_bf16_logits_with_original_zero_tie() {
        assert_eq!(select(&[-0.0, 0.0], 2).unwrap(), 0);
        assert_eq!(select(&[1.0, 2.0, 2.0], 3).unwrap(), 1);
        for (values, n) in [
            (&[1.0][..], 2),
            (&[f32::INFINITY][..], 1),
            (&[f32::from_bits(1)][..], 1),
        ] {
            assert!(select(values, n).is_err());
        }
    }
}
