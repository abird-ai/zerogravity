use super::*;

pub(super) fn native_aliases(request: &ModelLoadRequest) -> Vec<String> {
    request.aliases()
}
