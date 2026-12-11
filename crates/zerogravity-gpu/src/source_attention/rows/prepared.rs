//! Cold capacity kernels; invocation length/base never select a compiled body.
use super::*;
use cubecl::prelude::BufferCompilationArg;
use cubecl_server::kernel::CubeKernel;

fn widths(client: &Client, limit: usize, op: members::Operation) -> impl Iterator<Item = usize> {
    let limits = members::Limits::new(client, limit);
    zerogravity_core::provider::COHORT_WIDTHS
        .into_iter()
        .filter(move |&m| limits.admits(op, m))
}

pub(crate) fn append_kernels(
    client: &Client,
    width: usize,
    stride: usize,
    capacity: usize,
    limit: usize,
    compact_kv: bool,
) -> Vec<Box<dyn CubeKernel>> {
    let b = || BufferCompilationArg { inplace: None };
    widths(client, limit, members::Operation::Append)
        .map(|m| {
            let roots = || (0..m).map(|_| b()).collect();
            Box::new(member_kernels::append_members::AppendMembers::new(
                KernelSettings::new(
                    CubeDim::new_1d(32).into(),
                    ExecutionMode::Unchecked,
                    AddressType::U32,
                ),
                client.properties_shared(),
                client.target_properties_shared(),
                roots(),
                roots(),
                b(),
                b(),
                roots(),
                roots(),
                b(),
                (),
                (),
                width,
                stride,
                capacity,
                compact_kv,
            )) as Box<dyn CubeKernel>
        })
        .collect()
}

#[cfg(all(feature = "hip-source", target_os = "linux"))]
pub(crate) fn paged_member_kernels(
    client: &Client,
    g: Geometry,
    limit: usize,
    packed_query: bool,
) -> Vec<Box<dyn CubeKernel>> {
    use crate::hip::ordered_attention::OrderedAttention;
    let mut kernels: Vec<Box<dyn CubeKernel>> = vec![
        Box::new(OrderedAttention::PagedMemberScores {
            packed_query: false,
        }),
        Box::new(OrderedAttention::PagedMemberValues {
            heads: g.shared_head_tile(),
        }),
    ];
    if packed_query {
        kernels.push(Box::new(OrderedAttention::PagedMemberScores {
            packed_query: true,
        }));
    }
    for &members in zerogravity_core::provider::cohort_widths(limit) {
        let b = || BufferCompilationArg { inplace: None };
        kernels.push(Box::new(
            grouped_values::probability_members::ProbabilityMembers::new(
                KernelSettings::new(
                    CubeDim::new_1d(256).into(),
                    ExecutionMode::Unchecked,
                    AddressType::U32,
                ),
                client.properties_shared(),
                client.target_properties_shared(),
                b(),
                b(),
                (0..members).map(|_| ()).collect(),
                (),
                g.heads,
            ),
        ));
    }
    kernels
}

pub(crate) fn kernels(
    client: &Client,
    g: Geometry,
    compact: bool,
    packed_values: bool,
    packed_scores: bool,
    member_limit: usize,
) -> Vec<Box<dyn CubeKernel>> {
    let mut kernels: Vec<Box<dyn CubeKernel>> = Vec::with_capacity(8);
    let b = || BufferCompilationArg { inplace: None };
    macro_rules! add {
        ($kind:path,$lanes:expr,$($arg:expr),* $(,)?)=> {
            kernels.push(Box::new(<$kind>::new(KernelSettings::new(CubeDim::new_1d($lanes).into(),ExecutionMode::Unchecked,AddressType::U32),
                client.properties_shared(),client.target_properties_shared(),$($arg),*)))
        }
    }
    if compact {
        add!(
            active::active_scores::ActiveScores,
            128,
            b(),
            b(),
            b(),
            b(),
            b(),
            (),
            (),
            (),
            g.heads,
            g.kv_heads,
            g.compact_kv
        );
        add!(
            active::normalized_values::NormalizedValues,
            256,
            b(),
            b(),
            b(),
            b(),
            b(),
            (),
            (),
            g.heads,
            g.kv_heads,
            g.compact_kv
        );
        if g.prefers_grouped_prefill() {
            let selected = g.grouped_tiles();
            let widths = |tile| std::iter::once(1).chain((tile != 1).then_some(tile));
            use crate::hip::ordered_attention::OrderedAttention;
            if let Some(keys) = selected.native_score_keys {
                if g.compact_kv {
                    if packed_scores {
                        kernels.push(Box::new(OrderedAttention::PackScores));
                        kernels.push(Box::new(OrderedAttention::CompactScores {
                            packed_query: true,
                        }));
                    }
                    kernels.push(Box::new(OrderedAttention::CompactScores {
                        packed_query: false,
                    }));
                } else {
                    if packed_scores {
                        kernels.push(Box::new(OrderedAttention::PackScores));
                        kernels.push(Box::new(OrderedAttention::PackedScores { keys }));
                    }
                    kernels.push(Box::new(OrderedAttention::Scores { keys }));
                }
            } else {
                if g.shared_head_tile() > 1 {
                    for tile_rows in widths(selected.score_rows) {
                        add!(
                            active::grouped_scores::GroupedScores,
                            128,
                            b(),
                            b(),
                            b(),
                            b(),
                            b(),
                            (),
                            (),
                            (),
                            g.heads,
                            g.kv_heads,
                            g.shared_head_tile(),
                            tile_rows
                        );
                    }
                }
            }
            let temporal =
                (g.compact_kv || packed_values) && selected.native_value_dimensions.is_some();
            for temporal in std::iter::once(false).chain(temporal.then_some(true)) {
                add!(
                    grouped_values::probability_rows::ProbabilityRows,
                    256,
                    b(),
                    b(),
                    (),
                    selected.packed_probabilities,
                    selected.native_probabilities,
                    temporal
                );
            }
            if g.compact_kv {
                for temporal in [false, true] {
                    kernels.push(Box::new(OrderedAttention::DirectValues {
                        heads: g.shared_head_tile(),
                        temporal,
                        dimensions: 2,
                    }));
                    if temporal {
                        kernels.push(Box::new(OrderedAttention::DirectValues {
                            heads: g.shared_head_tile(),
                            temporal,
                            dimensions: 4,
                        }));
                    }
                }
            } else if packed_values && selected.native_value_dimensions.is_some() {
                kernels.push(Box::new(OrderedAttention::PackValues));
                for rows in widths(selected.value_rows) {
                    for temporal in [false, true] {
                        kernels.push(Box::new(OrderedAttention::PackedValues {
                            heads: g.shared_head_tile(),
                            rows,
                            packed_probabilities: selected.packed_probabilities,
                            temporal,
                        }));
                    }
                }
            }
            if g.compact_kv {
                // Native direct PV above is the complete compact consumer.
            } else if let Some(dimensions) = selected.native_value_dimensions {
                for rows in widths(selected.value_rows) {
                    kernels.push(Box::new(OrderedAttention::Values {
                        heads: g.shared_head_tile(),
                        rows,
                        dimensions,
                    }));
                }
            } else {
                for tile_rows in widths(selected.value_rows) {
                    add!(
                        grouped_values::grouped_pv::GroupedPv,
                        128,
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        (),
                        (),
                        g.heads,
                        g.kv_heads,
                        g.shared_head_tile(),
                        tile_rows,
                        selected.packed_probabilities
                    );
                }
            }
        }
        for m in widths(client, member_limit, members::Operation::Attention) {
            let more = || (1..m).map(|_| b()).collect();
            add!(
                member_kernels::score_members::ScoreMembers,
                128,
                b(),
                b(),
                more(),
                b(),
                b(),
                b(),
                (),
                (),
                g.heads,
                g.kv_heads,
                g.compact_kv
            );
            add!(
                member_kernels::value_members::ValueMembers,
                256,
                b(),
                b(),
                more(),
                b(),
                b(),
                b(),
                (),
                (),
                g.heads,
                g.kv_heads,
                g.compact_kv
            );
        }
        return kernels;
    }
    add!(
        crate::source_attention::kernels::qk::Qk,
        64,
        b(),
        b(),
        b(),
        b(),
        b(),
        b(),
        (),
        (),
        (),
        256usize,
        g.heads,
        g.kv_heads,
        g.capacity
    );
    add!(mask::Mask, 32, b(), b(), (), (), g.heads, g.capacity);
    for maximum in [true, false] {
        add!(
            crate::source_attention::kernels::reduce::Reduce,
            32,
            b(),
            b(),
            b(),
            (),
            maximum,
            g.capacity
        );
    }
    add!(
        crate::source_attention::kernels::exponentials::Exponentials,
        32,
        b(),
        b(),
        b(),
        b(),
        (),
        g.heads * QUERY_TILE_ROWS,
        g.capacity
    );
    add!(
        crate::source_attention::kernels::inverse::Inverse,
        32,
        b(),
        b(),
        b(),
        g.heads * QUERY_TILE_ROWS
    );
    add!(
        crate::source_attention::kernels::probabilities::Probabilities,
        32,
        b(),
        b(),
        b(),
        b(),
        (),
        g.heads * QUERY_TILE_ROWS,
        g.capacity
    );
    add!(
        crate::source_attention::kernels::pv::Pv,
        32,
        b(),
        b(),
        b(),
        b(),
        b(),
        (),
        (),
        (),
        256usize,
        g.heads,
        g.kv_heads,
        g.capacity
    );
    kernels
}
