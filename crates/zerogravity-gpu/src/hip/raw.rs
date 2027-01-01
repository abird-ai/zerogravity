//! Shared checked raw HIP launch boundary.
use cubecl::{client::Client, server::Handle};
use zerogravity_core::{Error, Result};

/// Use `const { source_hash(SOURCE) }` in kernel IDs: a plain call can
/// scan the entire HIP source on every launch, even in release builds.
pub(super) const fn source_hash(source: &str) -> u64 {
    let bytes = source.as_bytes();
    let mut hash = 0xcbf29ce484222325u64;
    let mut i = 0;
    while i < bytes.len() {
        hash = (hash ^ bytes[i] as u64).wrapping_mul(0x100000001b3);
        i += 1;
    }
    hash
}

/// Optional per-input weight starts, relative to one exact page view.
/// The final address of every selected matrix must fit the shader domain.
pub(super) fn weight_rows(rows: usize, inputs: usize, starts: &[usize]) -> Result<usize> {
    if starts.is_empty() {
        return Ok(rows);
    }
    if starts.len() != inputs || rows == 0 || !starts.iter().all(|s| s.is_multiple_of(rows)) {
        return Err(Error::Malformed("HIP input-to-matrix selection".into()));
    }
    starts
        .iter()
        .max()
        .unwrap()
        .checked_add(rows)
        .filter(|&end| end <= u32::MAX as usize)
        .ok_or_else(|| Error::Limit("HIP selected weight extent".into()))
}

pub(super) fn check_launch<'a>(
    client: &Client,
    [gx, gy]: [usize; 2],
    bindings: impl IntoIterator<Item = (&'a Handle, usize, u64)>,
) -> Result<()> {
    let max = client.properties().hardware.max_cube_count;
    if gx > max.0 as usize || gy > max.1 as usize {
        return Err(Error::Limit("HIP native kernel grid".into()));
    }
    for (handle, bytes, alignment) in bindings {
        let start = handle.offset_start.unwrap_or(0);
        let size = handle
            .size()
            .checked_sub(start)
            .and_then(|n| n.checked_sub(handle.offset_end.unwrap_or(0)));
        if handle.service != client.service_id()
            || size != Some(bytes as u64)
            || start % alignment != 0
        {
            return Err(Error::State(
                "HIP native kernel binding extent/alignment".into(),
            ));
        }
    }
    Ok(())
}
