//! Logical names in source selections and observed manifests; no filesystem access.
use crate::{Error, Result};

const MAX_PATH: usize = 4096;
const MAX_COMPONENTS: usize = 64;

/// Logical paths are case-sensitive UTF8 bytes on Linux. No Unicode/case
/// normalization is performed; other platform filename policies are unqualified.
pub fn validate_relative_path(path: &str) -> Result<()> {
    if path.is_empty()
        || path.len() > MAX_PATH
        || path.starts_with('/')
        || path.contains('\\')
        || path.chars().any(char::is_control)
    {
        return Err(Error::Malformed("invalid cache relative path".into()));
    }
    let mut count = 0;
    for component in path.split('/') {
        count += 1;
        if component.is_empty()
            || component == "."
            || component == ".."
            || component.len() > 255
            || count > MAX_COMPONENTS
        {
            return Err(Error::Malformed("invalid cache path component".into()));
        }
    }
    Ok(())
}

/// GGUF filename tag: 1–32 ASCII bytes, a letter followed by letters, digits or `_`.
/// Valid syntax implies neither an available artifact nor model support.
pub fn valid_quant_tag(tag: &str) -> bool {
    tag.len() <= 32
        && tag.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
        && tag.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}
