//! Full-call source attention using the original QK/softmax/PV kernels.
//! Independent query tiles share one complete immutable KV extent. Every query
//! retains source reduction order and the full PV contraction, including future zeros.
use cubecl::{client::Client, prelude::*, server::Handle};
use zerogravity_core::{Error, Result};
mod active;
mod grouped_values;
mod member_kernels;
pub(crate) mod members;
pub(crate) use member_kernels::append_row;
mod prepared;
pub(crate) mod rotary;
#[cfg(all(feature = "hip-source", target_os = "linux"))]
pub(crate) use prepared::paged_member_kernels;
pub(crate) use prepared::{append_kernels, kernels};
#[cfg(test)]
mod tests_active;

const QUERY_TILE_ROWS: usize = 16;

/// Physical grouped-attention lowering; numerical order is independent of tiles.
#[derive(Clone, Copy)]
struct GroupedTiles {
    score_rows: usize,
    value_rows: usize,
    packed_probabilities: bool,
    native_score_keys: Option<usize>,
    native_probabilities: bool,
    native_value_dimensions: Option<usize>,
}
impl GroupedTiles {
    const SINGLE: Self = Self {
        score_rows: 1,
        value_rows: 1,
        packed_probabilities: false,
        native_score_keys: None,
        native_probabilities: false,
        native_value_dimensions: None,
    };
    fn align(self, rows: usize) -> usize {
        let tile = self.score_rows.max(self.value_rows);
        if rows >= tile {
            rows / tile * tile
        } else {
            rows
        }
    }
    fn fit(self, rows: usize) -> Self {
        Self {
            score_rows: if rows.is_multiple_of(self.score_rows) {
                self.score_rows
            } else {
                1
            },
            value_rows: if rows.is_multiple_of(self.value_rows) {
                self.value_rows
            } else {
                1
            },
            ..self
        }
    }
}

/// Each tile spans query rows at a fixed group of heads within one KV head.
#[cube]
fn first_group(
    tile: usize,
    #[comptime] heads: usize,
    #[comptime] tile_heads: usize,
    #[comptime] tile_rows: usize,
) -> usize {
    if comptime!(tile_rows == 1) {
        tile * tile_heads
    } else {
        let head_tiles = heads / tile_heads;
        (tile / head_tiles) * tile_rows * heads + (tile % head_tiles) * tile_heads
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Geometry {
    heads: usize,
    kv_heads: usize,
    capacity: usize,
    compact_kv: bool,
}
impl Geometry {
    pub(crate) fn new(heads: usize, kv_heads: usize, capacity: usize) -> Result<Self> {
        if !(1..=24).contains(&heads)
            || !(1..=4).contains(&kv_heads)
            || !heads.is_multiple_of(kv_heads)
            || !(1..=zerogravity_core::numerics::HIP_NATIVE_SOURCE_MAX_CONTEXT).contains(&capacity)
        {
            return Err(Error::Unsupported(
                "source attention complete-call geometry".into(),
            ));
        }
        Ok(Self {
            heads,
            kv_heads,
            capacity,
            compact_kv: false,
        })
    }
    pub(crate) fn with_compact_kv(mut self, compact: bool) -> Self {
        self.compact_kv = compact;
        self
    }
    pub(crate) fn compact_kv(self) -> bool {
        self.compact_kv
    }
    pub(crate) fn kv_words(self) -> usize {
        if self.compact_kv { 128 } else { 256 }
    }
    pub(crate) fn scratch_words(self) -> [usize; 7] {
        let groups = self.heads * QUERY_TILE_ROWS;
        let scores = groups * self.capacity;
        [scores, scores, scores, scores, groups, groups, groups]
    }
    /// One score plane; compact pitch fits at least the original query tile.
    pub(crate) fn active_words(self) -> usize {
        self.heads * QUERY_TILE_ROWS * self.capacity
    }
    fn shared_head_tile(self) -> usize {
        let shared = self.heads / self.kv_heads;
        if shared == 6 && self.native_grouped() {
            6
        } else if shared.is_multiple_of(4) {
            4
        } else if shared.is_multiple_of(2) {
            2
        } else {
            1
        }
    }
    fn paged_tiles(self, rows: usize, tokens: usize, packed: bool) -> GroupedTiles {
        GroupedTiles {
            score_rows: if rows < 32 {
                1
            } else if tokens >= 4096 {
                16
            } else if packed {
                8
            } else {
                4
            },
            ..self.grouped_tiles()
        }
    }
    #[cfg(all(feature = "hip-source", target_os = "linux"))]
    pub(crate) fn paged_score_tile_rows(self, rows: usize, tokens: usize, packed: bool) -> usize {
        self.paged_tiles(rows, tokens, packed).score_rows
    }

    /// Measured grouped geometries on the qualified native mode.
    pub(crate) fn native_grouped(self) -> bool {
        matches!((self.heads, self.kv_heads), (8, 2) | (24, 4)) && self.capacity >= 64
    }
    fn prefers_grouped_prefill(self) -> bool {
        self.native_grouped() || (self.capacity >= 1024 && self.shared_head_tile() == 4)
    }
    fn grouped_tiles(self) -> GroupedTiles {
        if self.native_grouped() {
            GroupedTiles {
                score_rows: 8,
                native_score_keys: Some(4),
                native_probabilities: true,
                native_value_dimensions: Some(2),
                ..GroupedTiles::SINGLE
            }
        } else {
            GroupedTiles::SINGLE
        }
    }

    /// Fit the existing private Q/K/V representation within spare scratch
    /// bytes, independently of the execution region and context capacity.
    /// Every extent is aligned to the packed vector/tile (and allocator)
    /// boundary. The owner reserves the returned full spans at cold prepare.
    #[allow(
        dead_code,
        reason = "retained for widened-state packed attention consumers"
    )]
    pub(crate) fn packed_scratch(
        self,
        rows: usize,
        room: usize,
    ) -> Result<Option<(usize, [usize; 3])>> {
        if !self.native_grouped() || self.capacity < 128 {
            return Ok(None);
        }
        let query = rows * self.heads * 128;
        let per_token = self.kv_heads * 128;
        // V's final tile includes up to15 padded tokens. Prefer the complete
        // capacity if it fits, otherwise use the largest complete 16 tile.
        let full = [
            self.packed_value_words(self.capacity)?,
            query,
            self.capacity * per_token,
        ];
        let frontier = if full.iter().sum::<usize>() <= room / 4 {
            self.capacity
        } else {
            (room / 4).saturating_sub(query) / (2 * per_token * 16) * 16
        };
        if frontier < 128 {
            return Ok(None);
        }
        Ok(Some((
            frontier,
            [
                self.packed_value_words(frontier)?,
                query,
                frontier * per_token,
            ],
        )))
    }
    pub(crate) fn packed_value_words(self, tokens: usize) -> Result<usize> {
        if tokens > self.capacity {
            return Err(Error::Limit("packed attention value frontier".into()));
        }
        crate::hip::ordered_attention::OrderedAttention::packed_value_words(tokens, self.kv_heads)
    }
    /// Independent packed Q/K views of complete head vectors.
    pub(crate) fn packed_query_words(self, rows: usize) -> usize {
        rows * self.heads * 128
    }
    #[allow(
        dead_code,
        reason = "retained for widened-state packed attention consumers"
    )]
    pub(crate) fn packed_score_words(self, rows: usize, tokens: usize) -> Result<[usize; 2]> {
        if tokens < rows {
            return Err(Error::Limit("packed attention score frontier".into()));
        }
        self.tokens(tokens - rows, rows)?;
        Ok([rows * self.heads * 128, tokens * self.kv_heads * 128])
    }
    fn tokens(self, base: usize, rows: usize) -> Result<usize> {
        if !(1..=zerogravity_core::accelerator::program::SourcePlanGeometry::MAX_ROWS)
            .contains(&rows)
        {
            return Err(Error::Limit("source attention call rows".into()));
        }
        base.checked_add(rows)
            .filter(|n| *n <= self.capacity)
            .ok_or_else(|| Error::Limit("source attention call frontier".into()))
    }
}

/// Exact actual views. Caller admits and retains all handles through completion.
/// Scratch is reusable across query tiles; it is not a returned observation tape.
#[allow(clippy::too_many_arguments)]
fn validate<const N: usize>(
    client: &Client,
    g: Geometry,
    base: usize,
    rows: usize,
    query: &Handle,
    keys: &Handle,
    values: &Handle,
    output: &Handle,
    scratch: [&Handle; N],
    lengths: [usize; N],
    status: &Handle,
    zero: &Handle,
) -> Result<usize> {
    let tokens = g.tokens(base, rows)?;
    let q = g.heads * 256;
    let kv = g.kv_heads * g.kv_words();
    validate_ranges(
        client,
        scratch
            .into_iter()
            .zip(lengths)
            .chain([(output, rows * q), (status, 1)]),
        [
            (query, rows * q),
            (keys, tokens * kv),
            (values, tokens * kv),
            (zero, 1),
        ],
    )?;
    Ok(tokens)
}

fn validate_ranges<'a>(
    client: &Client,
    outputs: impl IntoIterator<Item = (&'a Handle, usize)>,
    inputs: impl IntoIterator<Item = (&'a Handle, usize)>,
) -> Result<()> {
    use crate::resident_program::BufferRange;
    let outputs = outputs.into_iter();
    let mut writes = Vec::with_capacity(outputs.size_hint().0);
    for (handle, words) in outputs {
        let range = BufferRange::new(handle)?;
        range.require_exact_len(words * 4)?;
        if handle.service != client.service_id()
            || writes
                .iter()
                .any(|prior: &BufferRange| prior.overlaps(&range))
        {
            return Err(Error::State(
                "source attention complete-call distinct writes".into(),
            ));
        }
        writes.push(range);
    }
    for (handle, words) in inputs {
        let range = BufferRange::new(handle)?;
        range.require_exact_len(words * 4)?;
        if handle.service != client.service_id()
            || writes.iter().any(|write| write.overlaps(&range))
        {
            return Err(Error::State(
                "source attention complete-call readonly inputs".into(),
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Packing<'a> {
    pub query: Option<&'a Handle>,
    pub key: Option<&'a Handle>,
    pub value: Option<&'a Handle>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_active(
    client: &Client,
    g: Geometry,
    base: usize,
    rows: usize,
    query: &Handle,
    keys: &Handle,
    values: &Handle,
    output: &Handle,
    scores: &Handle,
    status: &Handle,
    zero: &Handle,
    packing: Packing<'_>,
) -> Result<usize> {
    let tokens = g.tokens(base, rows)?;
    let packed = tokens >= 128
        && packing.query.is_some()
        && (g.compact_kv || (packing.key.is_some() && packing.value.is_some()));
    let grouped = if rows == 1
        && g.compact_kv
        && g.native_grouped()
        && g.shared_head_tile() == 4
        && tokens >= 128
    {
        // Compact singleton histories reuse the same ordered shared-head
        // score and four-stripe PV lowering as full native prefill.
        Some(GroupedTiles {
            score_rows: 1,
            ..g.grouped_tiles()
        })
    } else if g.native_grouped() && rows >= 32 && tokens >= 64 {
        Some(GroupedTiles {
            score_rows: if tokens >= 4096 {
                16
            } else if packed {
                8
            } else {
                4
            },
            ..g.grouped_tiles()
        })
    } else if !g.native_grouped() && g.prefers_grouped_prefill() && rows >= 16 && tokens >= 1024 {
        Some(g.grouped_tiles())
    } else {
        None
    };
    let packing = if packed && grouped.is_some_and(|t| t.native_score_keys.is_some()) {
        packing
    } else {
        Packing::default()
    };
    launch_active_ordered(
        client, g, base, rows, query, keys, values, output, scores, status, zero, grouped, packing,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_active_ordered(
    client: &Client,
    g: Geometry,
    base: usize,
    rows: usize,
    query: &Handle,
    keys: &Handle,
    values: &Handle,
    output: &Handle,
    scores: &Handle,
    status: &Handle,
    zero: &Handle,
    grouped: Option<GroupedTiles>,
    packing: Packing<'_>,
) -> Result<usize> {
    launch_active_ordered_with_pages(
        client, g, base, rows, query, keys, values, output, scores, status, zero, grouped, packing,
        None,
    )
}

/// Direct compact pages: the original grouped math, with only K/V address
/// resolution changed. The caller must bind actual read addresses using the
/// original flight and retain all page guards through physical retirement.
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) unsafe fn launch_active_paged(
    client: &Client,
    g: Geometry,
    base: usize,
    rows: usize,
    page_tokens: usize,
    query: &Handle,
    key_table: &Handle,
    value_table: &Handle,
    output: &Handle,
    scores: &Handle,
    status: &Handle,
    zero: &Handle,
    packed_query: Option<&Handle>,
) -> Result<usize> {
    if !g.compact_kv || !g.native_grouped() {
        return Err(Error::Unsupported(
            "direct compact paged attention geometry".into(),
        ));
    }
    let tokens = g.tokens(base, rows)?;
    let packed = packed_query.is_some() && rows >= 32 && tokens >= 128;
    let grouped = g.paged_tiles(rows, tokens, packed);
    launch_active_ordered_with_pages(
        client,
        g,
        base,
        rows,
        query,
        key_table,
        value_table,
        output,
        scores,
        status,
        zero,
        Some(grouped),
        Packing {
            query: packed_query.filter(|_| packed),
            ..Packing::default()
        },
        Some(page_tokens),
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_active_ordered_with_pages(
    client: &Client,
    g: Geometry,
    base: usize,
    rows: usize,
    query: &Handle,
    keys: &Handle,
    values: &Handle,
    output: &Handle,
    scores: &Handle,
    status: &Handle,
    zero: &Handle,
    grouped: Option<GroupedTiles>,
    packing: Packing<'_>,
    page_tokens: Option<usize>,
) -> Result<usize> {
    let words = g.active_words();
    let tokens = g.tokens(base, rows)?;
    let page =
        crate::hip::ordered_attention::page_geometry(page_tokens.is_some(), page_tokens, tokens)?;
    let kv = if let Some((table_words, _)) = page {
        if !g.compact_kv
            || !grouped.is_some_and(|t| {
                t.native_score_keys.is_some()
                    && t.native_value_dimensions.is_some()
                    && !t.packed_probabilities
            })
        {
            return Err(Error::Unsupported(
                "paged attention requires native compact lowering".into(),
            ));
        }
        table_words
    } else {
        tokens * g.kv_heads * g.kv_words()
    };
    validate_ranges(
        client,
        [(scores, words), (output, rows * g.heads * 256), (status, 1)],
        [
            (query, rows * g.heads * 256),
            (keys, kv),
            (values, kv),
            (zero, 1),
        ],
    )?;
    let Packing {
        query: pq,
        key: pk,
        value: pv,
    } = packing;
    if pv.is_none()
        && grouped
            .is_some_and(|tile| tile.native_value_dimensions.is_some() && tile.packed_probabilities)
    {
        return Err(Error::Unsupported(
            "native PV requires widened probabilities".into(),
        ));
    }
    if g.compact_kv && (pk.is_some() || pv.is_some()) {
        return Err(Error::State(
            "canonical compact KV must not be repacked as widened state".into(),
        ));
    }
    if pq.is_some() || pk.is_some() || pv.is_some() {
        use crate::hip::ordered_attention::OrderedAttention;
        let pv_view = pv
            .map(|h| Ok::<_, Error>((h, g.packed_value_words(tokens)?)))
            .transpose()?;
        validate_ranges(
            client,
            pq.map(|h| (h, rows * g.heads * 128))
                .into_iter()
                .chain(pk.map(|h| (h, tokens * g.kv_heads * 128)))
                .chain(pv_view),
            [
                (query, rows * g.heads * 256),
                (keys, kv),
                (values, kv),
                (output, rows * g.heads * 256),
                (scores, words),
                (status, 1),
                (zero, 1),
            ],
        )?;
        unsafe {
            if let Some(v) = pv {
                OrderedAttention::pack_values(client, tokens, g.kv_heads, [values, v, status])?;
            }
            if let Some(q) = pq {
                OrderedAttention::pack_scores(client, rows * g.heads, [query, q, status])?;
            }
            if let Some(k) = pk {
                OrderedAttention::pack_scores(client, tokens * g.kv_heads, [keys, k, status])?;
            }
        }
    }
    // Complete temporal probability tiles are shared by both packed V layouts.
    let temporal = (pv.is_some() || g.compact_kv) && tokens.is_multiple_of(16);
    let batch_rows = (words / (tokens * g.heads)).min(rows);
    let batch_rows = grouped.map_or(batch_rows, |tile| tile.align(batch_rows));
    let q = rows * g.heads * 256;
    let arg = |handle: &Handle, words| unsafe { BufferArg::from_raw_parts(handle.clone(), words) };
    for row in (0..rows).step_by(batch_rows) {
        let batch = (rows - row).min(batch_rows);
        let groups = batch * g.heads;
        let lowering = grouped.map(|tiles| tiles.fit(batch));
        unsafe {
            let tile = g.shared_head_tile();
            if let Some(lowering) = lowering.filter(|_| tile > 1) {
                if let Some(keys_per_wave) = lowering.native_score_keys {
                    use crate::hip::ordered_attention::OrderedAttention;
                    let (kernel, [q, k]) = if g.compact_kv {
                        (
                            if page.is_some() {
                                OrderedAttention::PagedCompactScores {
                                    packed_query: pq.is_some(),
                                }
                            } else {
                                OrderedAttention::CompactScores {
                                    packed_query: pq.is_some(),
                                }
                            },
                            [pq.unwrap_or(query), keys],
                        )
                    } else if let (Some(q), Some(k)) = (pq, pk) {
                        (
                            OrderedAttention::PackedScores {
                                keys: keys_per_wave,
                            },
                            [q, k],
                        )
                    } else {
                        (
                            OrderedAttention::Scores {
                                keys: keys_per_wave,
                            },
                            [query, keys],
                        )
                    };
                    kernel.scores(
                        client,
                        g.heads,
                        g.kv_heads,
                        tile,
                        lowering.score_rows,
                        rows,
                        batch,
                        row,
                        tokens,
                        base + row + 1,
                        page_tokens,
                        [q, k, scores, zero, status],
                    )?;
                } else {
                    active::grouped_scores::launch_unchecked(
                        client,
                        CubeCount::Static(
                            tokens.div_ceil(4) as u32,
                            (groups / (tile * lowering.score_rows)) as u32,
                            1,
                        ),
                        CubeDim::new_1d(128),
                        arg(query, q),
                        arg(keys, kv),
                        arg(scores, words),
                        arg(status, 1),
                        arg(zero, 1),
                        tokens as u32,
                        row as u32,
                        (base + row + 1) as u32,
                        g.heads,
                        g.kv_heads,
                        tile,
                        lowering.score_rows,
                    );
                }
            } else {
                active::active_scores::launch_unchecked(
                    client,
                    CubeCount::Static(tokens.div_ceil(4) as u32, groups as u32, 1),
                    CubeDim::new_1d(128),
                    arg(query, q),
                    arg(keys, kv),
                    arg(scores, words),
                    arg(status, 1),
                    arg(zero, 1),
                    tokens as u32,
                    row as u32,
                    (base + row + 1) as u32,
                    g.heads,
                    g.kv_heads,
                    g.compact_kv,
                );
            }
            if let Some(lowering) = lowering {
                grouped_values::probability_rows::launch_unchecked(
                    client,
                    CubeCount::Static(groups as u32, 1, 1),
                    CubeDim::new_1d(256),
                    arg(scores, words),
                    arg(status, 1),
                    tokens as u32,
                    lowering.packed_probabilities,
                    lowering.native_probabilities,
                    temporal,
                );
                if g.compact_kv || pv.is_some() {
                    use crate::hip::ordered_attention::OrderedAttention;
                    let kernel = if page.is_some() {
                        OrderedAttention::PagedValues {
                            heads: tile,
                            temporal,
                        }
                    } else if g.compact_kv {
                        OrderedAttention::DirectValues {
                            heads: tile,
                            temporal,
                            // Retain enough parallel blocks for short/tail calls.
                            dimensions: if temporal && batch >= 16 { 4 } else { 2 },
                        }
                    } else {
                        OrderedAttention::PackedValues {
                            heads: tile,
                            rows: lowering.value_rows,
                            packed_probabilities: lowering.packed_probabilities,
                            temporal,
                        }
                    };
                    kernel.packed_values(
                        client,
                        g.heads,
                        g.kv_heads,
                        rows,
                        batch,
                        row,
                        tokens,
                        page_tokens,
                        [scores, pv.unwrap_or(values), output, zero, status],
                    )?;
                } else if let Some(dimensions) = lowering.native_value_dimensions {
                    use crate::hip::ordered_attention::OrderedAttention;
                    OrderedAttention::Values {
                        heads: tile,
                        rows: lowering.value_rows,
                        dimensions,
                    }
                    .values(
                        client,
                        g.heads,
                        g.kv_heads,
                        rows,
                        batch,
                        row,
                        tokens,
                        [scores, values, output, zero, status],
                    )?;
                } else {
                    grouped_values::grouped_pv::launch_unchecked(
                        client,
                        CubeCount::Static((groups / (tile * lowering.value_rows)) as u32, 8, 1),
                        CubeDim::new_1d(128),
                        arg(scores, words),
                        arg(values, kv),
                        arg(output, q),
                        arg(status, 1),
                        arg(zero, 1),
                        tokens as u32,
                        row as u32,
                        g.heads,
                        g.kv_heads,
                        tile,
                        lowering.value_rows,
                        lowering.packed_probabilities,
                    );
                }
            } else {
                active::normalized_values::launch_unchecked(
                    client,
                    CubeCount::Static(groups as u32, 1, 1),
                    CubeDim::new_1d(256),
                    arg(scores, words),
                    arg(values, kv),
                    arg(output, q),
                    arg(status, 1),
                    arg(zero, 1),
                    tokens as u32,
                    row as u32,
                    g.heads,
                    g.kv_heads,
                    g.compact_kv,
                );
            }
        }
    }
    Ok(usize::from(pq.is_some())
        + usize::from(pk.is_some())
        + usize::from(pv.is_some())
        + rows.div_ceil(batch_rows) * if grouped.is_some() { 3 } else { 2 })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch(
    client: &Client,
    g: Geometry,
    base: usize,
    rows: usize,
    query: &Handle,
    keys: &Handle,
    values: &Handle,
    output: &Handle,
    scratch: [&Handle; 7],
    status: &Handle,
    zero: &Handle,
) -> Result<usize> {
    let tokens = validate(
        client,
        g,
        base,
        rows,
        query,
        keys,
        values,
        output,
        scratch,
        g.scratch_words(),
        status,
        zero,
    )?;
    let q = g.heads * 256;
    let kv = g.kv_heads * 256;
    let arg = |handle: &Handle, words| unsafe { BufferArg::from_raw_parts(handle.clone(), words) };
    let grid = |n: usize| CubeCount::Static((n as u32).div_ceil(32), 1, 1);
    let dim = CubeDim::new_1d(32);
    for row in (0..rows).step_by(QUERY_TILE_ROWS) {
        let batch = (rows - row).min(QUERY_TILE_ROWS);
        let groups = batch * g.heads;
        let scores = groups * g.capacity;
        let words = [scores, scores, scores, scores, groups, groups, groups];
        let capacity_words = g.scratch_words();
        let work: [Handle; 7] = core::array::from_fn(|i| {
            scratch[i]
                .clone()
                .offset_end(((capacity_words[i] - words[i]) * 4) as u64)
        });
        let view = |handle: &Handle| {
            handle
                .clone()
                .offset_start((row * q * 4) as u64)
                .offset_end(((rows - row - batch) * q * 4) as u64)
        };
        let query = view(query);
        let output = view(output);
        unsafe {
            // Only actual KV tokens need dot-product blocks. Mask fills capacity tails.
            super::kernels::qk::launch_unchecked(
                client,
                CubeCount::Static(tokens as u32, groups as u32, 1),
                CubeDim::new_1d(64),
                arg(&query, batch * q),
                arg(keys, tokens * kv),
                arg(&work[0], scores),
                arg(&work[1], scores),
                arg(status, 1),
                arg(zero, 1),
                256usize,
                g.heads,
                g.kv_heads,
                g.capacity,
                0.0625f32,
                tokens as u32,
                0u32,
            );
            mask::launch_unchecked(
                client,
                grid(scores),
                dim,
                arg(&work[1], scores),
                arg(&work[0], scores),
                (base + row + 1) as u32,
                tokens as u32,
                g.heads,
                g.capacity,
            );
            super::kernels::reduce::launch_unchecked(
                client,
                CubeCount::Static(groups as u32, 1, 1),
                dim,
                arg(&work[1], scores),
                arg(&work[4], groups),
                arg(status, 1),
                tokens as u32,
                true,
                g.capacity,
            );
            super::kernels::exponentials::launch_unchecked(
                client,
                grid(scores),
                dim,
                arg(&work[1], scores),
                arg(&work[4], groups),
                arg(&work[2], scores),
                arg(status, 1),
                tokens as u32,
                g.heads * QUERY_TILE_ROWS,
                g.capacity,
            );
            super::kernels::reduce::launch_unchecked(
                client,
                CubeCount::Static(groups as u32, 1, 1),
                dim,
                arg(&work[2], scores),
                arg(&work[5], groups),
                arg(status, 1),
                tokens as u32,
                false,
                g.capacity,
            );
            super::kernels::inverse::launch_unchecked(
                client,
                grid(groups),
                dim,
                arg(&work[5], groups),
                arg(&work[6], groups),
                arg(status, 1),
                g.heads * QUERY_TILE_ROWS,
            );
            super::kernels::probabilities::launch_unchecked(
                client,
                grid(scores),
                dim,
                arg(&work[2], scores),
                arg(&work[6], groups),
                arg(&work[3], scores),
                arg(status, 1),
                tokens as u32,
                g.heads * QUERY_TILE_ROWS,
                g.capacity,
            );
            super::kernels::pv::launch_unchecked(
                client,
                grid(batch * q),
                dim,
                arg(&work[3], scores),
                arg(values, tokens * kv),
                arg(&output, batch * q),
                arg(status, 1),
                arg(zero, 1),
                256usize,
                g.heads,
                g.kv_heads,
                g.capacity,
                tokens as u32,
                // Original full-call GEMM schedule, never the physical tile width.
                rows as u32,
                tokens as u32,
            );
        }
    }
    Ok(rows.div_ceil(QUERY_TILE_ROWS) * 8)
}

#[cube(launch_unchecked)]
pub(crate) fn mask(
    scores: &mut [f32],
    dots: &mut [f32],
    visible: u32,
    active: u32,
    #[comptime] heads: usize,
    #[comptime] capacity: usize,
) {
    let i = ABSOLUTE_POS;
    if i < scores.len() {
        let token = i % capacity;
        let row = i / (heads * capacity);
        if token >= usize::cast_from(active) {
            dots[i] = 0.0f32;
            scores[i] = f32::reinterpret(0xff800000u32);
        } else if token >= usize::cast_from(visible) + row {
            scores[i] = f32::reinterpret(0xff800000u32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cold_geometry_and_actual_call_extents_are_distinct() {
        let g = Geometry::new(8, 2, 514).unwrap();
        assert_eq!(
            g.scratch_words(),
            [65792, 65792, 65792, 65792, 128, 128, 128]
        );
        assert_eq!(g.tokens(0, 47).unwrap(), 47);
        assert_eq!(g.tokens(47, 64).unwrap(), 111);
        assert_eq!(g.tokens(513, 1).unwrap(), 514);
        for (base, rows) in [(0, 0), (0, 65), (514, 1), (usize::MAX, 2)] {
            assert!(g.tokens(base, rows).is_err());
        }
        for (heads, kv, capacity) in [
            (0, 2, 514),
            (25, 1, 514),
            (8, 3, 514),
            (8, 0, 514),
            (8, 2, 0),
            (8, 2, 32769),
        ] {
            assert!(Geometry::new(heads, kv, capacity).is_err());
        }
    }
}
