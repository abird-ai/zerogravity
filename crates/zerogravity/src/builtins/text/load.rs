//! CPU sessions over the shared admitted local source loader.
use super::*;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Mode {
    Raw,
    Shared,
    Exclusive,
}

pub(super) fn load_models(
    declared: super::super::local::GgufRoutes,
    host: &ServingHost,
    config: crate::runtime::TextConfig,
    mode: Mode,
) -> Result<BTreeMap<String, Arc<dyn LogitModel>>, ServiceError> {
    let limit = host
        .snapshot()
        .ok_or_else(|| ServiceError::new(500, "host_state", "host budget unavailable"))?
        .0;
    declared.prepare(|id, source, target, _| {
        let loaded =
            super::super::local::load(id, source, host, target, config.max_context, Some(limit))?;
        prepare(loaded, host, id, config, mode)
    })
}

pub(super) fn prepare(
    loaded: super::super::local::GgufModel,
    host: &ServingHost,
    alias: &str,
    config: crate::runtime::TextConfig,
    mode: Mode,
) -> Result<Arc<dyn LogitModel>, ServiceError> {
    let raw_only = mode == Mode::Raw;
    let max_context = config.max_context;
    let max_session_bytes = session_budget(loaded.weights.model(), max_context)?;
    let initial = StateSpec::initial_bytes(loaded.weights.model().state_specs());
    let zero_root = (initial != 0)
        .then(|| {
            host.admit_cold(
                alias,
                "zero-root",
                super::super::AllocationClass::ImmutableWeights,
                initial,
            )
        })
        .transpose()?;
    let exclusive_turns = config.active_per_worker == 1 && !raw_only;
    #[cfg(all(feature = "cache", target_os = "linux"))]
    let windowed = loaded.weights.model().gguf_windows().is_some();
    #[cfg(all(feature = "cache", target_os = "linux"))]
    let exclusive_turns = exclusive_turns && (!windowed || mode == Mode::Exclusive);
    #[cfg(not(all(feature = "cache", target_os = "linux")))]
    let retained_projections = 0;
    #[cfg(all(feature = "cache", target_os = "linux"))]
    let retained_projections = if mode == Mode::Exclusive && windowed {
        let (_, _, remaining, _) = host
            .snapshot()
            .ok_or_else(|| ServiceError::new(500, "host_state", "host budget unavailable"))?;
        // Leave a quarter for late worker, transfer and serving allocations
        // in addition to the entire configured session and prompt workspace.
        let spare = (remaining - remaining / 4).saturating_sub(max_session_bytes);
        loaded
            .weights
            .model()
            .retain_cpu_projections(spare as usize, &false.into())? as u64
    } else {
        0
    };
    Ok(Arc::new(Model {
        zero_root,
        retained_projections,
        prefill_rows: if exclusive_turns {
            loaded.weights.model().cpu_prefill_rows()
        } else {
            loaded.weights.model().cpu_prefill_quantum()
        },
        weights: loaded.weights,
        tokenizer: loaded.tokenizer,
        max_context,
        max_session_bytes,
        max_token_bytes: loaded.max_token_bytes,
        raw_only,
    }))
}
