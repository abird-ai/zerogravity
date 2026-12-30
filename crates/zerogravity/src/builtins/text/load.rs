//! CPU sessions over the shared admitted local source loader.
use super::*;

pub(super) fn load_models(
    declared: super::super::local::GgufRoutes,
    host: &ServingHost,
    config: crate::runtime::TextConfig,
) -> Result<BTreeMap<String, Arc<dyn LogitModel>>, ServiceError> {
    let limit = host
        .snapshot()
        .ok_or_else(|| ServiceError::new(500, "host_state", "host budget unavailable"))?
        .0;
    declared.prepare(|id, source, target, _| {
        let loaded =
            super::super::local::load(id, source, host, target, config.max_context, Some(limit))?;
        prepare(loaded, host, id, config, false)
    })
}

pub(super) fn prepare(
    loaded: super::super::local::GgufModel,
    host: &ServingHost,
    alias: &str,
    config: crate::runtime::TextConfig,
    raw_only: bool,
) -> Result<Arc<dyn LogitModel>, ServiceError> {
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
    Ok(Arc::new(Model {
        zero_root,
        prefill_rows: if config.active_per_worker == 1 && !raw_only {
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
