//! Independent member spans with bounded query tiles. No KV gather or device offsets table:
//! exact borrowed prefix views carry the frontiers in ordinary binding lengths.
use super::{member_kernels as k, *};

pub(crate) struct MemberKv<'a> {
    pub(crate) base: usize,
    pub(crate) keys: &'a Handle,
    pub(crate) values: &'a Handle,
}

/// Freeze optional kernel eligibility on the preparing client, outside traversal.
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub(crate) max_members: usize,
    bindings: u32,
    grid: (u32, u32, u32),
}
impl Limits {
    pub(crate) fn new(client: &Client, max_members: usize) -> Self {
        let hw = &client.properties().hardware;
        Self {
            max_members,
            bindings: hw.max_bindings,
            grid: hw.max_cube_count,
        }
    }
    pub(crate) fn on(self, client: &Client) -> Launch<'_> {
        Launch {
            client,
            limits: self,
        }
    }
    pub(super) fn admits(self, op: Operation, members: usize) -> bool {
        members <= self.max_members && op.fits(members, self.bindings)
    }
}

pub(crate) struct Launch<'a> {
    client: &'a Client,
    limits: Limits,
}
// Standalone callers can query the client; a cold traversal binds its frozen limits.
impl<'a> From<&'a Client> for Launch<'a> {
    fn from(client: &'a Client) -> Self {
        Limits::new(client, 8).on(client)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Operation {
    Append,
    Attention,
}
impl Operation {
    // Same width-dependent bindings at cold preparation and launch. Scalar
    // arguments and ordinary CubeCL metadata do not add KV/activation planes.
    pub(crate) fn fits(self, members: usize, max_bindings: u32) -> bool {
        zerogravity_core::provider::is_cohort_width(members)
            && max_bindings as usize
                >= match self {
                    Self::Append => 4 * members + 3,
                    Self::Attention => members + 4,
                }
    }
}

fn arg(h: &Handle, words: usize) -> BufferArg {
    // All operands/subviews checked before the first unchecked dispatch.
    unsafe { BufferArg::from_raw_parts(h.clone(), words) }
}

impl MemberKv<'_> {
    fn frontier(&self, capacity: usize, rows: usize) -> Result<usize> {
        if !(1..=64).contains(&rows) {
            return Err(Error::State("source attention member span rows".into()));
        }
        self.base
            .checked_add(rows)
            .filter(|&n| n <= capacity)
            .ok_or_else(|| Error::State("source attention member frontier".into()))
    }

    /// A zero-length logical prior binds one unread word, so no null/empty
    /// descriptor is required. The kernel derives base as words / width.
    fn prefix(&self, h: &Handle, width: usize, capacity: usize, appended: usize) -> BufferArg {
        let words = ((self.base + appended) * width).max(1);
        debug_assert!(words <= capacity * width);
        let view = h.clone().offset_end(h.size_in_used() - (words * 4) as u64);
        arg(&view, words)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_append_members<'a>(
    on: impl Into<Launch<'a>>,
    capacity: usize,
    width: usize,
    packed_stride: usize,
    value_offset: usize,
    rows: usize,
    priors: &[MemberKv<'_>],
    candidates: &[[&Handle; 2]],
    key: &Handle,
    packed: &Handle,
    status: &Handle,
    compact: bool,
    write_tokens: Option<&[usize]>,
) -> Result<Option<usize>> {
    let Launch { client, limits } = on.into();
    let members = priors.len();
    if !limits.admits(Operation::Append, members) {
        return Ok(None);
    }
    if priors.len() != candidates.len()
        || !(1..=zerogravity_core::numerics::HIP_NATIVE_SOURCE_MAX_CONTEXT).contains(&capacity)
        || !(256..=1024).contains(&width)
        || !width.is_multiple_of(256)
        || value_offset
            .checked_add(width)
            .is_none_or(|n| n > packed_stride)
        || !(1..=64).contains(&rows)
        || packed_stride > u32::MAX as usize / members / rows / 4
    {
        return Err(Error::State(
            "source attention member append geometry".into(),
        ));
    }
    let state_width = if compact { width / 2 } else { width };
    let words = capacity * state_width;
    if let Some(extents) = write_tokens
        && (!compact || extents.len() != members)
    {
        return Err(Error::State("member compact append write coverage".into()));
    }
    let write_extent = |member: usize| write_tokens.map_or(capacity, |extents| extents[member]);
    let mut longest = 0;
    for (member, p) in priors.iter().enumerate() {
        let frontier = p.frontier(capacity, rows)?;
        let extent = write_extent(member);
        if !(frontier..=capacity).contains(&extent) {
            return Err(Error::State("member compact append write frontier".into()));
        }
        longest = longest.max(extent);
    }
    let cubes = (longest * state_width).div_ceil(32) as u32;
    if cubes > limits.grid.0 || members as u32 > limits.grid.1 {
        return Ok(None);
    }
    // A page-local empty prior may bind the original immutable one-word
    // zero input. A nonempty prior always binds the exact physical plane.
    let prior_words = |p: &MemberKv<'_>, h: &Handle| {
        if compact && p.base == 0 && h.size_in_used() == 4 {
            1
        } else {
            words
        }
    };
    validate_ranges(
        client,
        candidates
            .iter()
            .flat_map(|[k, v]| [(*k, words), (*v, words)])
            .chain([(status, 1)]),
        priors
            .iter()
            .flat_map(|p| {
                [
                    (p.keys, prior_words(p, p.keys)),
                    (p.values, prior_words(p, p.values)),
                ]
            })
            .chain([
                (key, members * rows * width),
                (packed, members * rows * packed_stride),
            ]),
    )?;
    let next = |plane: usize| {
        candidates
            .iter()
            .enumerate()
            .map(|(member, c)| {
                let n = write_extent(member) * state_width;
                let view = c[plane].clone().offset_end(((words - n) * 4) as u64);
                arg(&view, n)
            })
            .collect()
    };
    unsafe {
        k::append_members::launch_unchecked(
            client,
            CubeCount::Static(cubes, members as u32, 1),
            CubeDim::new_1d(32),
            priors
                .iter()
                .map(|p| p.prefix(p.keys, state_width, capacity, 0))
                .collect(),
            priors
                .iter()
                .map(|p| p.prefix(p.values, state_width, capacity, 0))
                .collect(),
            arg(key, members * rows * width),
            arg(packed, members * rows * packed_stride),
            next(0),
            next(1),
            arg(status, 1),
            value_offset as u32,
            rows as u32,
            width,
            packed_stride,
            capacity,
            compact,
        );
    }
    Ok(Some(1))
}

fn score_words(g: Geometry, members: usize, longest: usize, available_bytes: u64) -> Option<usize> {
    let words = members * g.heads * longest;
    (words as u64 * 4 <= available_bytes).then_some(words)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_active_members<'a>(
    on: impl Into<Launch<'a>>,
    g: Geometry,
    rows: usize,
    candidates: &[MemberKv<'_>],
    query: &Handle,
    output: &Handle,
    scores: &Handle,
    status: &Handle,
    zero: &Handle,
) -> Result<Option<usize>> {
    let Launch { client, limits } = on.into();
    let members = candidates.len();
    if !limits.admits(Operation::Attention, members) {
        return Ok(None);
    }
    let mut longest = 0;
    for c in candidates {
        longest = longest.max(c.frontier(g.capacity, rows)?);
    }
    let cubes = longest.div_ceil(4) as u32;
    if cubes > limits.grid.0 || members as u32 > limits.grid.2 {
        return Ok(None);
    }
    let available = scores.size_in_used();
    let Some(one_row) = score_words(g, members, longest, available) else {
        return Ok(None);
    };
    let tile_rows = rows
        .min((available / (one_row * 4) as u64) as usize)
        .min(limits.grid.0 as usize / g.heads)
        .min(limits.grid.1 as usize / g.heads);
    if tile_rows == 0 {
        return Ok(None);
    }
    let words = one_row * tile_rows;
    let scores = scores.clone().offset_end(available - (words * 4) as u64);
    let q = members * rows * g.heads * 256;
    let width = g.kv_heads * g.kv_words();
    let kv = width * g.capacity;
    validate_ranges(
        client,
        [(&scores, words), (output, q), (status, 1)],
        candidates
            .iter()
            .flat_map(|c| [(c.keys, kv), (c.values, kv)])
            .chain([(query, q), (zero, 1)]),
    )?;
    let first = &candidates[0];
    for tile in (0..rows).step_by(tile_rows) {
        let groups = (rows - tile).min(tile_rows) * g.heads;
        unsafe {
            k::score_members::launch_unchecked(
                client,
                CubeCount::Static(cubes, groups as u32, members as u32),
                CubeDim::new_1d(128),
                arg(query, q),
                first.prefix(first.keys, width, g.capacity, rows),
                candidates[1..]
                    .iter()
                    .map(|c| c.prefix(c.keys, width, g.capacity, rows))
                    .collect(),
                arg(&scores, words),
                arg(status, 1),
                arg(zero, 1),
                rows as u32,
                tile as u32,
                g.heads,
                g.kv_heads,
                g.compact_kv,
            );
            k::value_members::launch_unchecked(
                client,
                CubeCount::Static(groups as u32, 1, members as u32),
                CubeDim::new_1d(256),
                arg(&scores, words),
                first.prefix(first.values, width, g.capacity, rows),
                candidates[1..]
                    .iter()
                    .map(|c| c.prefix(c.values, width, g.capacity, rows))
                    .collect(),
                arg(output, q),
                arg(status, 1),
                arg(zero, 1),
                rows as u32,
                tile as u32,
                g.heads,
                g.kv_heads,
                g.compact_kv,
            );
        }
    }
    Ok(Some(rows.div_ceil(tile_rows) * 2))
}

/// Batched direct attention over the existing score arena. Each member
/// retains its true causal extent and original normalization/stripe order.
/// Reuse the original packed query producer when admitted.
///
/// # Safety
/// Table entries are each member's actual K list then V list, in the same
/// order as frontiers. Every page and all views are retained by the flight.
#[cfg(all(feature = "hip-source", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn launch_paged_members(
    client: &Client,
    g: Geometry,
    page_tokens: usize,
    frontiers: &[usize],
    rows: usize,
    query: &Handle,
    table: &Handle,
    output: &Handle,
    scores: &Handle,
    status: &Handle,
    zero: &Handle,
    packed_query: Option<&Handle>,
) -> Result<usize> {
    use crate::hip::ordered_attention::{OrderedAttention, page_geometry};
    if !g.compact_kv
        || !g.native_grouped()
        || !zerogravity_core::provider::is_cohort_width(frontiers.len())
        || frontiers.len() > 8
        || rows > 64
    {
        return Err(Error::State("direct paged member geometry".into()));
    }
    let mut table_words = 0usize;
    let mut words_per_row = 0usize;
    for &tokens in frontiers {
        g.tokens(
            tokens
                .checked_sub(rows)
                .ok_or_else(|| Error::State("empty paged member".into()))?,
            rows,
        )?;
        let (plane, _) = page_geometry(true, Some(page_tokens), tokens)?
            .ok_or_else(|| Error::State("direct paged member table geometry".into()))?;
        table_words += 2 * plane;
        words_per_row += tokens * g.heads;
    }
    let longest = frontiers.iter().copied().max().unwrap_or(0);
    let tiles = g.paged_tiles(rows, longest, packed_query.is_some());
    let hw = &client.properties().hardware;
    let batch_rows = tiles.align(
        rows.min(scores.size_in_used() as usize / 4 / words_per_row)
            .min(hw.max_cube_count.0 as usize / g.heads)
            .min(hw.max_cube_count.1 as usize / g.kv_heads),
    );
    if batch_rows == 0 {
        return Err(Error::State("direct paged member score tile absent".into()));
    }
    let words = words_per_row * batch_rows;
    let scores = scores
        .clone()
        .offset_end(scores.size_in_used() - (words * 4) as u64);
    let q = frontiers.len() * rows * g.heads * 256;
    validate_ranges(
        client,
        [(&scores, words), (output, q), (status, 1)]
            .into_iter()
            .chain(packed_query.map(|h| (h, q / 2))),
        [(query, q), (table, table_words), (zero, 1)],
    )?;
    let mut dispatches = 0;
    if let Some(packed) = packed_query {
        unsafe {
            OrderedAttention::pack_scores(client, q / 256, [query, packed, status])?;
        }
        dispatches += 1;
    }
    for row in (0..rows).step_by(batch_rows) {
        let batch = (rows - row).min(batch_rows);
        let tile = tiles.fit(batch);
        let used = words_per_row * batch;
        let scratch = scores.clone().offset_end(((words - used) * 4) as u64);
        unsafe {
            OrderedAttention::PagedMemberScores {
                packed_query: packed_query.is_some(),
            }
            .paged_members(
                client,
                g.heads,
                g.kv_heads,
                page_tokens,
                frontiers,
                rows,
                row,
                batch,
                tile.score_rows,
                [packed_query.unwrap_or(query), table, &scratch, zero, status],
            )?;
            super::grouped_values::probability_members::launch_unchecked(
                client,
                CubeCount::Static((batch * g.heads) as u32, frontiers.len() as u32, 1),
                CubeDim::new_1d(256),
                arg(&scratch, used),
                arg(status, 1),
                frontiers.iter().map(|&n| n as u32).collect(),
                batch as u32,
                g.heads,
            );
            OrderedAttention::PagedMemberValues {
                heads: g.shared_head_tile(),
            }
            .paged_members(
                client,
                g.heads,
                g.kv_heads,
                page_tokens,
                frontiers,
                rows,
                row,
                batch,
                tile.score_rows,
                [&scratch, table, output, zero, status],
            )?;
        }
        dispatches += 3;
    }
    Ok(dispatches)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cached_members_require_actual_bindings_and_score_bytes() {
        let g = Geometry::new(24, 4, 32768).unwrap();
        for m in [2, 4, 8] {
            for (op, n) in [
                (Operation::Append, 4 * m + 3),
                (Operation::Attention, m + 4),
            ] {
                assert!(op.fits(m, n as u32));
                assert!(!op.fits(m, n as u32 - 1));
            }
            for longest in [2, 257, g.capacity] {
                let n = m * g.heads * longest;
                assert!(n <= g.active_words());
                assert_eq!(score_words(g, m, longest, (n * 4) as u64), Some(n));
                assert_eq!(score_words(g, m, longest, (n * 4 - 1) as u64), None);
            }
        }
    }
}
