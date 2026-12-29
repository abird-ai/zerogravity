//! CPU sessions over the shared admitted local source loader.
use super::*;

pub(super) fn load_models(
    declared: super::super::local::GgufRoutes,
    host: &ServingHost,
    max_context: usize,
) -> Result<BTreeMap<String, Arc<dyn LogitModel>>, ServiceError> {
    declared.prepare(|id, source, target, _| {
        let loaded = super::super::local::load(id, source, host, target, max_context)?;
        prepare(loaded, max_context, false)
    })
}

pub(super) fn prepare(
    loaded: super::super::local::GgufModel,
    max_context: usize,
    raw_only: bool,
) -> Result<Arc<dyn LogitModel>, ServiceError> {
    let max_session_bytes = session_budget(loaded.weights.model(), max_context)?;
    Ok(Arc::new(Model {
        weights: loaded.weights,
        tokenizer: loaded.tokenizer,
        max_context,
        max_session_bytes,
        max_token_bytes: loaded.max_token_bytes,
        raw_only,
    }))
}
