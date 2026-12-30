use super::*;
pub(super) fn session_budget(model: &LoadedQwenModel, context: usize) -> Result<u64, ServiceError> {
    model
        .cpu_session_bytes(context)
        .map_err(ServiceError::inference)
}
