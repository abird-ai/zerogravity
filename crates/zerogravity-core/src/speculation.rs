//! Model-neutral proposal primitives. A proposal carries no publication authority.
use std::num::NonZeroUsize;

/// Continue the most recent non-overlapping match of the request's suffix.
/// Pass a bounded tail of the committed token journal to limit lookup work.
/// Returned IDs borrow that history and are hypotheses, not target decisions.
pub fn propose_suffix(history: &[u32], width: NonZeroUsize, limit: usize) -> &[u32] {
    let width = width.get();
    let split = history.len().saturating_sub(width);
    let Some(start) = history[..split]
        .windows(width)
        .rposition(|span| span == &history[split..])
    else {
        return &[];
    };
    let end = start + width;
    &history[end..end.saturating_add(limit).min(history.len())]
}
