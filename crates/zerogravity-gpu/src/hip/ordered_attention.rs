//! Exact native QK/PV over admitted compact and FP32 attention views.
use super::raw::{check_launch, source_hash};
use crate::program_kernels::{NONFINITE_VALUE, OUTSIDE_INTERVAL, VIEW_OUT_OF_BOUNDS};
use cubecl::{
    client::Client,
    prelude::{CubeCount, ElemType, KernelId, Scope},
    server::{Handle, KernelArguments, MetadataBindingInfo},
};
use cubecl_core::ir::{
    AddressType, UIntKind,
    metadata::Info,
    settings::{Dim3, ExecutionMode, KernelSettings},
};
use cubecl_server::kernel::{
    BufferIOAttr, CubeKernel, KernelDefinition, KernelMetadata, PrecompiledSource,
};
use zerogravity_core::accelerator::program::AttentionGeometry;
use zerogravity_core::{Error, Result};

const SOURCE: &str = concat!(
    include_str!("ordered.hip"),
    include_str!("ordered_attention.hip")
);

const F32_SOURCE: &str = concat!(
    include_str!("ordered.hip"),
    include_str!("f32_wave.hip"),
    include_str!("f32_attention.hip")
);

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum OrderedAttention {
    Scores {
        keys: usize,
    },
    CompactScores {
        packed_query: bool,
    },
    PagedCompactScores {
        packed_query: bool,
    },
    #[cfg(all(feature = "hip-source", target_os = "linux"))]
    PagedMemberScores {
        packed_query: bool,
    },
    #[cfg(all(feature = "hip-source", target_os = "linux"))]
    PagedMemberValues {
        heads: usize,
    },

    PackScores,
    PackedScores {
        keys: usize,
    },
    PackValues,
    PackedValues {
        heads: usize,
        rows: usize,
        packed_probabilities: bool,
        temporal: bool,
    },
    DirectValues {
        heads: usize,
        temporal: bool,
        dimensions: usize,
    },
    PagedValues {
        heads: usize,
        temporal: bool,
    },
    Values {
        heads: usize,
        rows: usize,
        dimensions: usize,
    },
    F32Append,
    F32Scores,
    F32TiledScores(usize),
    F32Values,
    F32PromptValues,
    F32TiledValues(usize),
    WindowScores,
    WindowValues,
}

impl OrderedAttention {
    fn entry(self) -> Option<&'static str> {
        match self {
            Self::F32Append => Some("zg_f32_append"),
            Self::F32Scores => Some("zg_f32_scores"),
            Self::F32TiledScores(_) => Some("zg_f32_tiled_scores"),
            Self::F32TiledValues(_) => Some("zg_f32_tiled_values"),
            Self::F32Values => Some("zg_f32_values"),
            Self::F32PromptValues => Some("zg_f32_prompt_values"),
            Self::WindowScores => Some("zg_f32_window_scores"),
            Self::WindowValues => Some("zg_f32_window_values"),
            Self::Scores { keys: 1 } => Some("zg_ordered_scores_1"),
            Self::Scores { keys: 2 } => Some("zg_ordered_scores_2"),
            Self::Scores { keys: 4 } => Some("zg_ordered_scores_4"),
            Self::CompactScores {
                packed_query: false,
            } => Some("zg_compact_scores"),
            Self::CompactScores { packed_query: true } => Some("zg_compact_packed_q_scores"),
            Self::PagedCompactScores {
                packed_query: false,
            } => Some("zg_paged_compact_scores"),
            Self::PagedCompactScores { packed_query: true } => {
                Some("zg_paged_compact_packed_q_scores")
            }
            #[cfg(all(feature = "hip-source", target_os = "linux"))]
            Self::PagedMemberScores {
                packed_query: false,
            } => Some("zg_paged_member_scores"),
            #[cfg(all(feature = "hip-source", target_os = "linux"))]
            Self::PagedMemberScores { packed_query: true } => {
                Some("zg_paged_member_packed_q_scores")
            }
            #[cfg(all(feature = "hip-source", target_os = "linux"))]
            Self::PagedMemberValues { heads: 4 } => Some("zg_paged_member_pv_4"),
            #[cfg(all(feature = "hip-source", target_os = "linux"))]
            Self::PagedMemberValues { heads: 6 } => Some("zg_paged_member_pv_6"),
            Self::PagedValues {
                heads: 4,
                temporal: false,
            } => Some("zg_paged_pv_4"),
            Self::PagedValues {
                heads: 4,
                temporal: true,
            } => Some("zg_paged_temporal_pv_4"),
            Self::PagedValues {
                heads: 6,
                temporal: false,
            } => Some("zg_paged_pv_6"),
            Self::PagedValues {
                heads: 6,
                temporal: true,
            } => Some("zg_paged_temporal_pv_6"),
            Self::DirectValues {
                heads: 4,
                temporal: false,
                dimensions: 2,
            } => Some("zg_direct_pv_4_1"),
            Self::DirectValues {
                heads: 4,
                temporal: true,
                dimensions: 2,
            } => Some("zg_direct_temporal_pv_4_1"),
            Self::DirectValues {
                heads: 4,
                temporal: true,
                dimensions: 4,
            } => Some("zg_direct_temporal_pv_4_wide"),
            Self::DirectValues {
                heads: 6,
                temporal: false,
                dimensions: 2,
            } => Some("zg_direct_pv_6_1"),
            Self::DirectValues {
                heads: 6,
                temporal: true,
                dimensions: 2,
            } => Some("zg_direct_temporal_pv_6_1"),
            Self::DirectValues {
                heads: 6,
                temporal: true,
                dimensions: 4,
            } => Some("zg_direct_temporal_pv_6_wide"),
            Self::PackScores => Some("zg_pack_score_vectors"),
            Self::PackedScores { keys: 2 } => Some("zg_packed_scores_2"),
            Self::PackedScores { keys: 4 } => Some("zg_packed_scores_4"),
            Self::PackedScores { keys: 8 } => Some("zg_packed_scores_8"),
            Self::PackValues => Some("zg_pack_pv_values"),
            Self::PackedValues {
                heads,
                rows,
                packed_probabilities,
                temporal,
            } => {
                macro_rules! entry {
                    ($h:literal, $r:literal) => {
                        match (packed_probabilities, temporal) {
                            (false, false) => Some(concat!("zg_packed_pv_", $h, "_", $r, "_0")),
                            (true, false) => Some(concat!("zg_packed_pv_", $h, "_", $r, "_1")),
                            (false, true) => Some(concat!("zg_temporal_pv_", $h, "_", $r, "_0")),
                            (true, true) => Some(concat!("zg_temporal_pv_", $h, "_", $r, "_1")),
                        }
                    };
                }
                match (heads, rows) {
                    (4, 1) => entry!(4, 1),
                    (4, 2) => entry!(4, 2),
                    (4, 4) => entry!(4, 4),
                    (6, 1) => entry!(6, 1),
                    (6, 2) => entry!(6, 2),
                    (6, 4) => entry!(6, 4),
                    _ => None,
                }
            }
            Self::Values {
                heads: 2,
                rows: 1,
                dimensions: 1,
            } => Some("zg_ordered_pv_2_1_1"),
            Self::Values {
                heads: 6,
                rows: 1,
                dimensions: 2,
            } => Some("zg_ordered_pv_6_1_2"),
            Self::Values {
                heads: 6,
                rows: 2,
                dimensions: 2,
            } => Some("zg_ordered_pv_6_2_2"),
            Self::Values {
                heads: 6,
                rows: 4,
                dimensions: 2,
            } => Some("zg_ordered_pv_6_4_2"),
            Self::Values {
                heads: 4,
                rows: 1,
                dimensions: 1,
            } => Some("zg_ordered_pv_4_1_1"),
            Self::Values {
                heads: 4,
                rows: 2,
                dimensions: 1,
            } => Some("zg_ordered_pv_4_2_1"),
            Self::Values {
                heads: 4,
                rows: 4,
                dimensions: 1,
            } => Some("zg_ordered_pv_4_4_1"),
            Self::Values {
                heads: 4,
                rows: 1,
                dimensions: 2,
            } => Some("zg_ordered_pv_4_1_2"),
            Self::Values {
                heads: 4,
                rows: 2,
                dimensions: 2,
            } => Some("zg_ordered_pv_4_2_2"),
            Self::Values {
                heads: 4,
                rows: 4,
                dimensions: 2,
            } => Some("zg_ordered_pv_4_4_2"),
            Self::Values {
                heads: 4,
                rows: 1,
                dimensions: 4,
            } => Some("zg_ordered_pv_4_1_4"),
            Self::Values {
                heads: 4,
                rows: 2,
                dimensions: 4,
            } => Some("zg_ordered_pv_4_2_4"),
            Self::Values {
                heads: 4,
                rows: 1,
                dimensions: 8,
            } => Some("zg_ordered_pv_4_1_8"),
            _ => None,
        }
    }

    fn enqueue(
        self,
        client: &Client,
        grid: [usize; 2],
        bindings: &[(&Handle, usize, BufferIOAttr)],
        info: &[usize],
    ) -> Result<()> {
        self.enqueue_grid(client, [grid[0], grid[1], 1], bindings, info)
    }

    fn enqueue_grid(
        self,
        client: &Client,
        grid: [usize; 3],
        bindings: &[(&Handle, usize, BufferIOAttr)],
        info: &[usize],
    ) -> Result<()> {
        if self.entry().is_none() || grid.contains(&0) {
            return Err(Error::Unsupported("native ordered attention tile".into()));
        }
        if grid[2] > client.properties().hardware.max_cube_count.2 as usize {
            return Err(Error::Limit("native ordered attention member grid".into()));
        }
        check_launch(
            client,
            [grid[0], grid[1]],
            bindings.iter().map(|&(h, n, _)| (h, n * 4, 4)),
        )?;
        let mut args = KernelArguments::new();
        for &(h, _, access) in bindings {
            args = args.with_buffer_io(h.clone().binding(), access);
        }
        client.launch(
            Box::new(self),
            CubeCount::Static(grid[0] as u32, grid[1] as u32, grid[2] as u32),
            args.with_info(MetadataBindingInfo::custom(
                info.iter().map(|&n| n as u64).collect(),
            )),
        );
        Ok(())
    }

    /// The resident flight owns disjoint full views. Keys are the private
    /// append result, including its cleared suffix. Keep the raw dot output
    /// and certify both planes on the flight's initialized sticky status.
    pub(crate) unsafe fn f32_scores(
        client: &Client,
        g: AttentionGeometry,
        capacity: usize,
        valid: usize,
        scale: f32,
        bindings: [&Handle; 5],
    ) -> Result<()> {
        let layout = F32Layout::dense(g, capacity, valid, 1)?;
        // SAFETY: one row of the same private flight.
        unsafe { layout.scores(client, scale, bindings) }
    }

    /// Same original flight and private append as QK. Softmax has zeroed
    /// future probabilities; preflight requires 256-token source padding.
    pub(crate) unsafe fn f32_values(
        client: &Client,
        g: AttentionGeometry,
        capacity: usize,
        valid: usize,
        bindings: [&Handle; 4],
    ) -> Result<()> {
        let layout = F32Layout::dense(g, capacity, valid, 1)?;
        // SAFETY: one row of the same private flight.
        unsafe { layout.values(client, bindings) }
    }

    /// Caller has already validated all complete-call views and the qualified
    /// FP mode, and retains the same immutable inputs and private flight.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn scores(
        self,
        client: &Client,
        heads: usize,
        kv_heads: usize,
        head_tile: usize,
        row_tile: usize,
        rows: usize,
        batch: usize,
        row: usize,
        tokens: usize,
        visible: usize,
        page_tokens: Option<usize>,
        [query, keys, scores, zero, status]: [&Handle; 5],
    ) -> Result<()> {
        let (kt, packed, compact_kv) = match self {
            Self::Scores { keys } => (keys, false, false),
            Self::PackedScores { keys } => (keys, true, false),
            Self::CompactScores { packed_query } | Self::PagedCompactScores { packed_query } => {
                (4, packed_query, true)
            }
            _ => return Err(Error::State("native QK kind".into())),
        };
        if self.entry().is_none()
            || !valid(
                heads, kv_heads, head_tile, row_tile, rows, batch, row, tokens,
            )
            || visible == 0
            || visible + batch - 1 > tokens
            || scores.size_in_used() < (batch * heads * tokens * 4) as u64
        {
            return Err(Error::State("native attention score geometry".into()));
        }
        let grid = [
            tokens.div_ceil(4 * kt),
            batch / row_tile * (heads / head_tile),
        ];
        let width = if packed { 128 } else { 256 };
        let q_words = rows * heads * width;
        let paged = matches!(self, Self::PagedCompactScores { .. });
        let page = page_geometry(paged, page_tokens, tokens)?;
        let k_words = match page {
            Some((words, _)) => words,
            None => tokens * kv_heads * if compact_kv { 128 } else { width },
        };
        if packed {
            check_launch(
                client,
                grid,
                [
                    (query, q_words * 4, 16),
                    (keys, k_words * 4, if paged { 8 } else { 16 }),
                ],
            )?;
        }
        let info = [
            tokens,
            row,
            visible,
            heads,
            kv_heads,
            head_tile,
            row_tile,
            page.map_or(0, |(_, shift)| shift),
        ];
        use BufferIOAttr::*;
        self.enqueue(
            client,
            grid,
            &[
                (query, q_words, ReadOnly),
                (keys, k_words, ReadOnly),
                (scores, scores.size_in_used() as usize / 4, ReadWrite),
                (zero, 1, ReadOnly),
                (status, 1, ReadWrite),
            ],
            &info[..7 + usize::from(paged)],
        )
    }

    /// One query tile per member, with compact actual score extents.
    /// Retain the original causal mask, ordered reductions and page guards.
    #[cfg(all(feature = "hip-source", target_os = "linux"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn paged_members(
        self,
        client: &Client,
        heads: usize,
        kv_heads: usize,
        page_tokens: usize,
        frontiers: &[usize],
        rows: usize,
        row: usize,
        batch: usize,
        score_rows: usize,
        [input, table, output, zero, status]: [&Handle; 5],
    ) -> Result<()> {
        if !matches!((heads, kv_heads), (8, 2) | (24, 4))
            || !zerogravity_core::provider::is_decode_width(frontiers.len())
            || frontiers.len() > 8
            || frontiers.iter().any(|&tokens| {
                !valid(
                    heads,
                    kv_heads,
                    heads / kv_heads,
                    score_rows,
                    rows,
                    batch,
                    row,
                    tokens,
                )
            })
        {
            return Err(Error::State("native paged member geometry".into()));
        }
        let mut info = Vec::with_capacity(7 + 4 * frontiers.len());
        info.extend([
            heads,
            kv_heads,
            page_tokens.trailing_zeros() as usize,
            rows,
            row,
            batch,
            score_rows,
        ]);
        let mut table_entries = 0usize;
        let mut score_words = 0usize;
        let mut longest = 0usize;
        for &tokens in frontiers {
            let (words, _) = page_geometry(true, Some(page_tokens), tokens)?
                .ok_or_else(|| Error::State("native paged member table geometry".into()))?;
            let pages = words / 2;
            info.extend([tokens, table_entries, table_entries + pages, score_words]);
            table_entries += 2 * pages;
            score_words += batch * heads * tokens;
            longest = longest.max(tokens);
        }
        let q = frontiers.len() * rows * heads * 256;
        use BufferIOAttr::*;
        let (grid, input_words, output_words) = match self {
            Self::PagedMemberScores { packed_query } => (
                [
                    longest.div_ceil(16),
                    batch / score_rows * kv_heads,
                    frontiers.len(),
                ],
                if packed_query { q / 2 } else { q },
                score_words,
            ),
            Self::PagedMemberValues { heads: tile } if tile == heads / kv_heads => {
                ([batch * kv_heads, 4, frontiers.len()], score_words, q)
            }
            _ => return Err(Error::State("native paged member kernel kind".into())),
        };
        if table_entries > 4096 {
            return Err(Error::Limit("native paged member table extent".into()));
        }
        check_launch(client, [grid[0], grid[1]], [(table, table_entries * 8, 8)])?;
        if matches!(self, Self::PagedMemberScores { packed_query: true }) {
            check_launch(client, [grid[0], grid[1]], [(input, input_words * 4, 16)])?;
        }
        // Score offsets are multiples of the qualified head count; temporal
        // vector views retain their original alignment without padded rows.
        self.enqueue_grid(
            client,
            grid,
            &[
                (input, input_words, ReadOnly),
                (table, table_entries * 2, ReadOnly),
                (output, output_words, ReadWrite),
                (zero, 1, ReadOnly),
                (status, 1, ReadWrite),
            ],
            &info,
        )
    }

    /// One complete head vector is 256 widened BF16 words or 128 packed words.
    /// Caller retains and validates the original private flight and disjoint IO.
    pub(crate) unsafe fn pack_scores(
        client: &Client,
        vectors: usize,
        [source, packed, status]: [&Handle; 3],
    ) -> Result<()> {
        if !(1..=zerogravity_core::numerics::HIP_NATIVE_SOURCE_MAX_CONTEXT * 24).contains(&vectors)
        {
            return Err(Error::Limit("packed attention score vectors".into()));
        }
        let grid = [(vectors * 32).div_ceil(128), 1];
        check_launch(client, grid, [(packed, vectors * 128 * 4, 16)])?;
        use BufferIOAttr::*;
        Self::PackScores.enqueue(
            client,
            grid,
            &[
                (source, vectors * 256, ReadOnly),
                (packed, vectors * 128, WriteOnly),
                (status, 1, ReadWrite),
            ],
            &[vectors],
        )
    }

    /// A private packed V plane, with 16-token padded temporal tiles.
    pub(crate) fn packed_value_words(tokens: usize, kv_heads: usize) -> Result<usize> {
        if !(1..=zerogravity_core::numerics::HIP_NATIVE_SOURCE_MAX_CONTEXT).contains(&tokens)
            || !(1..=4).contains(&kv_heads)
        {
            return Err(Error::Limit("packed attention value geometry".into()));
        }
        Ok(tokens.div_ceil(16) * 16 * kv_heads * 128)
    }

    /// Same admitted flight and disjoint views as the complete attention call.
    pub(crate) unsafe fn pack_values(
        client: &Client,
        tokens: usize,
        kv_heads: usize,
        [values, packed, status]: [&Handle; 3],
    ) -> Result<()> {
        let words = Self::packed_value_words(tokens, kv_heads)?;
        check_launch(client, [words.div_ceil(128), 1], [(packed, words * 4, 16)])?;
        use BufferIOAttr::*;
        Self::PackValues.enqueue(
            client,
            [words.div_ceil(128), 1],
            &[
                (values, tokens * kv_heads * 256, ReadOnly),
                (packed, words, WriteOnly),
                (status, 1, ReadWrite),
            ],
            &[tokens, kv_heads],
        )
    }

    /// Packed V is certified at its producer, probabilities at normalization.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn packed_values(
        self,
        client: &Client,
        heads: usize,
        kv_heads: usize,
        rows: usize,
        batch: usize,
        row: usize,
        tokens: usize,
        page_tokens: Option<usize>,
        [p, v, y, zero, status]: [&Handle; 5],
    ) -> Result<()> {
        let (ht, rt, temporal, direct, dimensions) = match self {
            Self::PackedValues {
                heads,
                rows,
                temporal,
                ..
            } => (heads, rows, temporal, false, 2),
            Self::DirectValues {
                heads,
                temporal,
                dimensions,
            } => (heads, 1, temporal, true, dimensions),
            Self::PagedValues { heads, temporal } => (heads, 1, temporal, true, 2),
            _ => return Err(Error::State("packed attention PV kind".into())),
        };
        if self.entry().is_none()
            || !valid(heads, kv_heads, ht, rt, rows, batch, row, tokens)
            || p.size_in_used() < (batch * heads * tokens * 4) as u64
        {
            return Err(Error::State("packed attention PV geometry".into()));
        }
        let paged = matches!(self, Self::PagedValues { .. });
        let page = page_geometry(paged, page_tokens, tokens)?;
        let words = if let Some((words, _)) = page {
            words
        } else if direct {
            tokens * kv_heads * 128
        } else {
            Self::packed_value_words(tokens, kv_heads)?
        };
        let grid = [batch / rt * (heads / ht), 8 / dimensions];
        if temporal {
            if !tokens.is_multiple_of(16) {
                return Err(Error::State("temporal probability tile extent".into()));
            }
            check_launch(client, grid, [(p, p.size_in_used() as usize, 16)])?;
        }
        check_launch(client, grid, [(v, words * 4, if paged { 8 } else { 16 })])?;
        let info = [
            tokens,
            row,
            heads,
            kv_heads,
            page.map_or(0, |(_, shift)| shift),
        ];
        use BufferIOAttr::*;
        self.enqueue(
            client,
            grid,
            &[
                (p, p.size_in_used() as usize / 4, ReadOnly),
                (v, words, ReadOnly),
                (y, rows * heads * 256, ReadWrite),
                (zero, 1, ReadOnly),
                (status, 1, ReadWrite),
            ],
            &info[..4 + usize::from(paged)],
        )
    }

    /// The in-place probability plane is already certified by the original
    /// softmax stage. Views are admitted and retained on the original flight.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn values(
        self,
        client: &Client,
        heads: usize,
        kv_heads: usize,
        rows: usize,
        batch: usize,
        row: usize,
        tokens: usize,
        [p, v, y, zero, status]: [&Handle; 5],
    ) -> Result<()> {
        let Self::Values {
            heads: ht,
            rows: rt,
            dimensions: d,
        } = self
        else {
            return Err(Error::State("native PV kind".into()));
        };
        if self.entry().is_none()
            || !valid(heads, kv_heads, ht, rt, rows, batch, row, tokens)
            || p.size_in_used() < (batch * heads * tokens * 4) as u64
        {
            return Err(Error::State("native attention value geometry".into()));
        }
        use BufferIOAttr::*;
        self.enqueue(
            client,
            [batch / rt * (heads / ht), 8 / d],
            &[
                (p, p.size_in_used() as usize / 4, ReadOnly),
                (v, tokens * kv_heads * 256, ReadOnly),
                (y, rows * heads * 256, ReadWrite),
                (zero, 1, ReadOnly),
                (status, 1, ReadWrite),
            ],
            &[tokens, row, heads, kv_heads],
        )
    }
}

/// Compact table geometry: two 32-bit words per device address. Page size
/// is at least a complete temporal tile, so a 16-token load never crosses it.
pub(crate) fn page_geometry(
    paged: bool,
    page_tokens: Option<usize>,
    tokens: usize,
) -> Result<Option<(usize, usize)>> {
    match (paged, page_tokens) {
        (false, None) => Ok(None),
        (true, Some(n))
            if (16..=32768).contains(&n)
                && n.is_power_of_two()
                && (1..=zerogravity_core::numerics::HIP_NATIVE_SOURCE_MAX_CONTEXT)
                    .contains(&tokens) =>
        {
            Ok(Some((tokens.div_ceil(n) * 2, n.trailing_zeros() as usize)))
        }
        _ => Err(Error::State(
            "native compact attention page geometry".into(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn valid(
    heads: usize,
    kv: usize,
    ht: usize,
    rt: usize,
    rows: usize,
    batch: usize,
    row: usize,
    tokens: usize,
) -> bool {
    (1..=24).contains(&heads)
        && (1..=4).contains(&kv)
        && heads.is_multiple_of(kv)
        && matches!(ht, 2 | 4 | 6)
        && (heads / kv).is_multiple_of(ht)
        && matches!(rt, 1 | 2 | 4 | 8 | 16)
        && (1..=zerogravity_core::accelerator::program::SourcePlanGeometry::MAX_ROWS)
            .contains(&rows)
        && batch > 0
        && batch.is_multiple_of(rt)
        && row.checked_add(batch).is_some_and(|end| end <= rows)
        && (rows..=zerogravity_core::numerics::HIP_NATIVE_SOURCE_MAX_CONTEXT).contains(&tokens)
}

/// FP32 queries `[rows, heads, 256]` share K and V `[capacity, kv_heads, 256]`.
/// Map `[rows, pitch]` row `i` selects the prefix `0..visible+i` or a
/// sorted subset, compacted or with `u32::MAX` holes. `u32::MAX - 1` is
/// terminal padding. Each row must use its own scalar reduction pitch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WindowAttention {
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub capacity: usize,
    pub visible: usize,
    pub pitch: usize,
    pub sparse: bool,
}

impl WindowAttention {
    fn layout(&self, client: &Client) -> Result<F32Layout> {
        if !super::gfx1151_wave32(client, 128) {
            return Err(Error::Unsupported("native FP32 attention window".into()));
        }
        let layout = F32Layout::checked(*self)?;
        // All dense rows must stop at their own scalar +0 padding boundary.
        if !self.sparse && self.pitch != self.visible.next_multiple_of(32) {
            return Err(Error::State("native FP32 window padding".into()));
        }
        // The map is at most as large as the score plane.
        let largest = layout.vector.max(layout.cache).max(layout.plane);
        if (largest * 4) as u64 > client.properties().memory.max_page_size {
            return Err(Error::Limit("native FP32 attention window page".into()));
        }
        Ok(layout)
    }

    /// Write `[rows, heads, pitch]` scaled scores, masking both sentinel kinds with -inf.
    ///
    /// # Safety
    /// Qualified FP mode. Retain immutable query, map and initialized K prefix,
    /// disjoint private output and initialized sticky status on the original
    /// flight through physical completion. Check status before publication.
    pub(crate) unsafe fn scores(
        &self,
        client: &Client,
        scale: f32,
        [query, keys, mapping, scores, status]: [&Handle; 5],
    ) -> Result<()> {
        use BufferIOAttr::*;
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Error::State("native FP32 attention scale".into()));
        }
        let layout = self.layout(client)?;
        OrderedAttention::WindowScores.enqueue_grid(
            client,
            layout.score_grid,
            &[
                (query, layout.vector, ReadOnly),
                (keys, layout.cache, ReadOnly),
                (mapping, layout.mapping, ReadOnly),
                (scores, layout.plane, WriteOnly),
                (status, 1, ReadWrite),
            ],
            &layout.window_info(scale, self.sparse),
        )
    }

    /// Reduce `[rows, heads, pitch]` probabilities in 32 physical source lanes.
    ///
    /// # Safety
    /// Same flight, FP mode, immutable map, disjoint writes and status contract
    /// as `scores`. Retain the corresponding probabilities and visible V prefix.
    pub(crate) unsafe fn values(
        &self,
        client: &Client,
        [probabilities, values, mapping, output, status]: [&Handle; 5],
    ) -> Result<()> {
        use BufferIOAttr::*;
        let layout = self.layout(client)?;
        OrderedAttention::WindowValues.enqueue_grid(
            client,
            layout.value_grid,
            &[
                (probabilities, layout.plane, ReadOnly),
                (values, layout.cache, ReadOnly),
                (mapping, layout.mapping, ReadOnly),
                (output, layout.vector, WriteOnly),
                (status, 1, ReadWrite),
            ],
            &layout.window_info(0., self.sparse),
        )
    }
}

// Shared binding extents in words. KV capacity may exceed a private score pitch.
pub(crate) struct F32Layout {
    rows: usize,
    vector: usize,
    cache: usize,
    mapping: usize,
    plane: usize,
    score_grid: [usize; 3],
    value_grid: [usize; 3],
    pitch: usize,
    visible: usize,
    groups: usize,
    kv_heads: usize,
}

impl F32Layout {
    /// Dense query rows share the latest KV bank. `valid` includes the first
    /// query; each further row sees exactly one more token.
    pub(crate) fn dense(
        g: AttentionGeometry,
        capacity: usize,
        valid: usize,
        rows: usize,
    ) -> Result<Self> {
        Self::dense_pitch(g, capacity, valid, rows, capacity)
    }

    /// Only closed prompt spans may shorten the private score planes. The
    /// last query still consumes its entire padded source reduction.
    pub(crate) fn dense_pitch(
        g: AttentionGeometry,
        capacity: usize,
        valid: usize,
        rows: usize,
        pitch: usize,
    ) -> Result<Self> {
        if g.width != 256
            || g.query_heads > 64
            || !capacity.is_multiple_of(256)
            || pitch > capacity
            || !pitch.is_multiple_of(256)
        {
            return Err(Error::State("native FP32 attention geometry".into()));
        }
        let mut layout = Self::checked(WindowAttention {
            rows,
            heads: g.query_heads,
            kv_heads: g.kv_heads,
            capacity,
            visible: valid,
            pitch,
            sparse: false,
        })?;
        layout.score_grid[0] = layout.dense_score_blocks(4);
        Ok(layout)
    }

    fn query_tile(&self) -> usize {
        if self.rows.is_multiple_of(8) { 8 } else { 4 }
    }

    // Four waves compute either four or sixteen keys. Each remaining
    // thread clears one future column in both observation planes.
    fn dense_score_blocks(&self, width: usize) -> usize {
        let active = (self.visible + self.rows - 1).div_ceil(width);
        active + (self.pitch - active * width).div_ceil(128)
    }

    /// # Safety
    /// Even, consecutive rows of one prompt. The immutable root, both disjoint
    /// private banks and sticky status belong to the same flight. On continuation
    /// the banks hold the previous tile's penultimate and final prefixes.
    pub(crate) unsafe fn append(
        &self,
        client: &Client,
        continuation: bool,
        [
            root_k,
            root_v,
            k,
            v,
            alternate_k,
            alternate_v,
            next_k,
            next_v,
            status,
        ]: [&Handle; 9],
    ) -> Result<()> {
        use BufferIOAttr::*;
        if !self.rows.is_multiple_of(2) || (continuation && self.visible < 3) {
            return Err(Error::State("native FP32 prompt append geometry".into()));
        }
        let slab = self.kv_heads * 256;
        let start = (self.visible - 1) * slab;
        let words = self.rows * slab;
        let count = if continuation {
            words + slab
        } else {
            self.cache
        };
        let access = if continuation { ReadWrite } else { WriteOnly };
        OrderedAttention::F32Append.enqueue(
            client,
            [count / 128, 1],
            &[
                (root_k, self.cache, ReadOnly),
                (root_v, self.cache, ReadOnly),
                (k, words, ReadOnly),
                (v, words, ReadOnly),
                (alternate_k, self.cache, access),
                (alternate_v, self.cache, access),
                (next_k, self.cache, access),
                (next_v, self.cache, access),
                (status, 1, ReadWrite),
            ],
            &[start, start + words, slab, usize::from(continuation)],
        )
    }

    /// # Safety
    /// Same flight as `append`, with its latest bank, disjoint complete
    /// planes and initialized status retained until physical completion.
    pub(crate) unsafe fn attend(
        &self,
        client: &Client,
        scale: f32,
        [query, keys, values]: [&Handle; 3],
        [dots, scores, probabilities, output]: [&Handle; 4],
        status: &Handle,
    ) -> Result<()> {
        let softmax = super::ordered_f32::Operation::SoftmaxRows {
            rows: self.rows,
            capacity: self.pitch,
            valid: self.visible,
            scores,
            probabilities,
        };
        // SAFETY: each producer certifies its complete planes before reuse.
        unsafe {
            self.scores(client, scale, [query, keys, dots, scores, status])?;
            softmax.enqueue(client, self.plane, status)?;
            self.values(client, [probabilities, values, output, status])
        }
    }

    unsafe fn scores(
        &self,
        client: &Client,
        scale: f32,
        [query, keys, dots, scores, status]: [&Handle; 5],
    ) -> Result<()> {
        use BufferIOAttr::*;
        // Keep a stripe of 64 keys local across query tiles and GQA
        // siblings. Each workgroup reuses sixteen keys across the query tile.
        let [_, heads, rows] = self.score_grid;
        let stripes = self.dense_score_blocks(16).div_ceil(4);
        let tile = self.query_tile();
        let (kernel, grid) = if rows.is_multiple_of(tile)
            && stripes <= client.properties().hardware.max_cube_count.2 as usize
        {
            (
                OrderedAttention::F32TiledScores(tile),
                [4 * (rows / tile), heads, stripes],
            )
        } else {
            (OrderedAttention::F32Scores, self.score_grid)
        };
        kernel.enqueue_grid(
            client,
            grid,
            &[
                (query, self.vector, ReadOnly),
                (keys, self.cache, ReadOnly),
                (dots, self.plane, WriteOnly),
                (scores, self.plane, WriteOnly),
                (status, 1, ReadWrite),
            ],
            &self.score_info(scale),
        )
    }

    // A single-row invocation already has a cleared V suffix.
    unsafe fn values(
        &self,
        client: &Client,
        [probabilities, values, output, status]: [&Handle; 4],
    ) -> Result<()> {
        use BufferIOAttr::*;
        let [channels, heads, rows] = self.value_grid;
        let tile = self.query_tile();
        let (kernel, grid) = if rows.is_multiple_of(tile) {
            (
                OrderedAttention::F32TiledValues(tile),
                [channels * (rows / tile), heads, 1],
            )
        } else if rows == 1 {
            (OrderedAttention::F32Values, self.value_grid)
        } else {
            (OrderedAttention::F32PromptValues, self.value_grid)
        };
        kernel.enqueue_grid(
            client,
            grid,
            &[
                (probabilities, self.plane, ReadOnly),
                (values, self.cache, ReadOnly),
                (output, self.vector, WriteOnly),
                (status, 1, ReadWrite),
            ],
            &self.value_info(),
        )
    }

    fn checked(view: WindowAttention) -> Result<Self> {
        let WindowAttention {
            rows,
            heads,
            kv_heads,
            capacity,
            visible,
            pitch,
            sparse,
        } = view;
        if heads == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || !(1..=capacity).contains(&visible)
            || !(1..=crate::attention_softmax::MAX_WIDTH).contains(&pitch)
            || !pitch.is_multiple_of(32)
        {
            return Err(Error::State("native FP32 attention geometry".into()));
        }
        // Compact mapped rows can be narrower than their causal prefixes.
        if !(1..=capacity - visible + 1).contains(&rows)
            || (!sparse && visible + (rows - 1) > pitch)
        {
            return Err(Error::Limit("native FP32 attention rows".into()));
        }
        // The launch boundary converts words to bytes; both must fit the U32 ABI.
        let words = |rows: usize, width: usize| {
            rows.checked_mul(width)
                .filter(|&n| n <= u32::MAX as usize / 4)
                .ok_or_else(|| Error::Limit("native FP32 attention extent".into()))
        };
        let query_heads = words(rows, heads)?;
        Ok(Self {
            rows,
            vector: words(query_heads, 256)?,
            cache: words(capacity, words(kv_heads, 256)?)?,
            mapping: words(rows, pitch)?,
            plane: words(query_heads, pitch)?,
            score_grid: [pitch / 4, heads, rows],
            value_grid: [256 / 32, heads, rows],
            pitch,
            visible,
            groups: heads / kv_heads,
            kv_heads,
        })
    }

    fn score_info(&self, scale: f32) -> [usize; 5] {
        [
            self.pitch,
            self.visible,
            self.groups,
            self.kv_heads,
            scale.to_bits() as usize,
        ]
    }

    fn value_info(&self) -> [usize; 4] {
        [self.pitch, self.visible, self.groups, self.kv_heads]
    }

    fn window_info(&self, scale: f32, sparse: bool) -> [usize; 6] {
        let [pitch, visible, groups, kv, bits] = self.score_info(scale);
        [pitch, visible, groups, kv, bits, usize::from(sparse)]
    }
}

impl OrderedAttention {
    fn uses_f32_source(self) -> bool {
        matches!(
            self,
            Self::F32Append
                | Self::F32Scores
                | Self::F32TiledScores(_)
                | Self::F32Values
                | Self::F32PromptValues
                | Self::F32TiledValues(_)
                | Self::WindowScores
                | Self::WindowValues
        )
    }

    fn uses_packed_pv_source(self) -> bool {
        #[cfg(all(feature = "hip-source", target_os = "linux"))]
        if matches!(self, Self::PagedMemberValues { .. }) {
            return true;
        }
        matches!(
            self,
            Self::PackValues
                | Self::PackedValues { .. }
                | Self::DirectValues { .. }
                | Self::PagedValues { .. }
        )
    }
}

impl KernelMetadata for OrderedAttention {
    fn id(&self) -> KernelId {
        let id = KernelId::new::<Self>().cube_dim(Dim3::new_1d(128));
        if self.uses_f32_source() {
            return id.info((
                *self,
                const { source_hash(F32_SOURCE) },
                VIEW_OUT_OF_BOUNDS,
                NONFINITE_VALUE,
                OUTSIDE_INTERVAL,
            ));
        }
        id.info((
            *self,
            const { source_hash(SOURCE) },
            if self.uses_packed_pv_source() {
                const { source_hash(include_str!("packed_pv.hip")) }
            } else {
                0
            },
        ))
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}
impl CubeKernel for OrderedAttention {
    fn define(&self) -> KernelDefinition {
        let settings =
            KernelSettings::new(Dim3::new_1d(128), ExecutionMode::Checked, AddressType::U32);
        KernelDefinition {
            body: Scope::root(settings.clone()),
            settings,
            info: Info::default(),
        }
    }
    fn source(&self) -> Option<PrecompiledSource> {
        Some(PrecompiledSource {
            source: if self.uses_packed_pv_source() {
                concat!(
                    include_str!("ordered.hip"),
                    include_str!("ordered_attention.hip"),
                    include_str!("packed_pv.hip")
                )
                .into()
            } else if self.uses_f32_source() {
                let tile = match *self {
                    Self::F32TiledScores(n) | Self::F32TiledValues(n) => n,
                    _ => 4,
                };
                // HIPRTC emits every exported kernel in a source unit. Only
                // instantiate the entry selected by this launch and cache ID.
                let entry = self.entry()?;
                format!(
                    "#define ZG_VIEW_OUT_OF_BOUNDS {VIEW_OUT_OF_BOUNDS}u\n\
                     #define ZG_NONFINITE_VALUE {NONFINITE_VALUE}u\n\
                     #define ZG_OUTSIDE_INTERVAL {OUTSIDE_INTERVAL}u\n#define ZG_QUERY_TILE {tile}\n#define ZG_BUILD_{entry}\n{F32_SOURCE}"
                )
            } else {
                SOURCE.into()
            },
            entrypoint_name: self.entry()?.into(),
            lang: "hip",
        })
    }
}
