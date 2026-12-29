//! Cold source/geometry kernels. Row counts, positions and IDs remain runtime data.
use super::*;
use crate::resident_program::bf16_projection::PreparedBf16Projection;
use cubecl::{client::Client, prelude::*};
use cubecl_server::kernel::CubeKernel;
use zerogravity_core::accelerator::program::SourceOperatorKind;

pub(super) fn kernels(
    client: &Client,
    l: &layout::Layout,
    operands: &BTreeMap<String, Arc<PreparedBf16Projection>>,
    guarded_triangular: bool,
    greedy_width: Option<usize>,
) -> Result<Vec<Box<dyn CubeKernel>>> {
    let mut out: Vec<Box<dyn CubeKernel>> = Vec::new();
    let b = || BufferCompilationArg { inplace: None };
    macro_rules! add {
        ($k:path,$lanes:expr,$($a:expr),* $(,)?)=>{out.push(Box::new(<$k>::new(
            KernelSettings::new(CubeDim::new_1d($lanes).into(),ExecutionMode::Unchecked,AddressType::U32),
            client.properties_shared(),client.target_properties_shared(),$($a),*
        )))}
    }
    add!(super::super::bf16_projection::pack::Pack, 32, b(), b(), b());
    add!(
        super::super::bf16_projection::widen::Widen,
        32,
        b(),
        b(),
        b(),
        crate::program_kernels::NONFINITE_VALUE
    );
    if l.plan.numerical_profile().uses_hip_native_dense() {
        add!(
            super::super::bf16_projection::widen_columns::WidenColumns,
            32,
            b(),
            b(),
            b(),
            (),
            (),
            ()
        );
        add!(
            super::super::bf16_projection::widen_columns_pair::WidenColumnsPair,
            32,
            b(),
            b(),
            b(),
            b(),
            (),
            (),
            (),
            ()
        );
    }
    if operands.values().any(|p| p.uses_prefill_reuse()) {
        use crate::hip::wmma::{Bf16VectorPair, Bf16Wmma, REUSE_WEIGHTS};
        out.push(Box::new(
            Bf16Wmma::<true, false, true, 128, 4, 1, REUSE_WEIGHTS>,
        ));
        out.push(Box::new(
            Bf16Wmma::<false, true, true, 128, 4, 1, REUSE_WEIGHTS>,
        ));
        out.push(Box::new(Bf16VectorPair::<true, 128, 4, 1, REUSE_WEIGHTS>));
        out.push(Box::new(Bf16VectorPair::<false, 128, 4, 1, REUSE_WEIGHTS>));
    }
    if operands.values().any(|p| p.uses_streaming_k64()) {
        out.push(Box::new(
            crate::hip::wmma::Bf16Wmma::<
                true,
                false,
                true,
                64,
                2,
                1,
                { crate::hip::wmma::STREAM_WEIGHTS },
            >,
        ));
        out.push(Box::new(
            crate::hip::wmma::Bf16Wmma::<
                false,
                true,
                true,
                64,
                2,
                1,
                { crate::hip::wmma::STREAM_WEIGHTS },
            >,
        ));
        out.push(Box::new(crate::hip::wmma::Bf16VectorPair::<true,64,2,1,{crate::hip::wmma::STREAM_WEIGHTS}>));
        out.push(Box::new(crate::hip::wmma::Bf16VectorPair::<false,64,2,1,{crate::hip::wmma::STREAM_WEIGHTS}>));
    }
    if operands.values().any(|p| p.uses_cached_prefill_k64()) {
        out.push(Box::new(
            crate::hip::wmma::Bf16Wmma::<true, false, true, 64, 2, 1, 0>,
        ));
        out.push(Box::new(
            crate::hip::wmma::Bf16Wmma::<false, true, true, 64, 2, 1, 0>,
        ));
        out.push(Box::new(
            crate::hip::wmma::Bf16VectorPair::<true, 64, 2, 1, 0>,
        ));
        out.push(Box::new(
            crate::hip::wmma::Bf16VectorPair::<false, 64, 2, 1, 0>,
        ));
    }
    if operands.values().any(|p| p.uses_k128_full_k()) {
        out.push(Box::new(crate::hip::wmma::Bf16Wmma::<true, false, true>));
        out.push(Box::new(crate::hip::wmma::Bf16Wmma::<false, true, true>));
        out.push(Box::new(crate::hip::wmma::Bf16VectorPair::<true, 128, 4>));
        out.push(Box::new(crate::hip::wmma::Bf16VectorPair::<false, 128, 4>));
    }
    if operands.values().any(|p| p.uses_streaming_k128()) {
        out.push(Box::new(
            crate::hip::wmma::Bf16Wmma::<
                true,
                false,
                true,
                128,
                4,
                1,
                { crate::hip::wmma::STREAM_WEIGHTS },
            >,
        ));
        out.push(Box::new(
            crate::hip::wmma::Bf16Wmma::<
                false,
                true,
                true,
                128,
                4,
                1,
                { crate::hip::wmma::STREAM_WEIGHTS },
            >,
        ));
        out.push(Box::new(crate::hip::wmma::Bf16VectorPair::<true,128,4,1,{crate::hip::wmma::STREAM_WEIGHTS}>));
        out.push(Box::new(
            crate::hip::wmma::Bf16VectorPair::<
                false,
                128,
                4,
                1,
                { crate::hip::wmma::STREAM_WEIGHTS },
            >,
        ));
    }
    if operands.values().any(|p| p.uses_cached_cyclic_k128()) {
        use crate::hip::wmma::{Bf16VectorPair, Bf16Wmma, CYCLIC_K};
        out.push(Box::new(Bf16Wmma::<true, false, true, 128, 4, 1, CYCLIC_K>));
        out.push(Box::new(Bf16Wmma::<false, true, true, 128, 4, 1, CYCLIC_K>));
        out.push(Box::new(Bf16VectorPair::<true, 128, 4, 1, CYCLIC_K>));
        out.push(Box::new(Bf16VectorPair::<false, 128, 4, 1, CYCLIC_K>));
    }
    if operands.values().any(|p| p.uses_streaming_cyclic_k128()) {
        use crate::hip::wmma::{Bf16VectorPair, Bf16Wmma, STREAM_CYCLIC};
        out.push(Box::new(
            Bf16Wmma::<true, false, true, 128, 4, 1, STREAM_CYCLIC>,
        ));
        out.push(Box::new(
            Bf16Wmma::<false, true, true, 128, 4, 1, STREAM_CYCLIC>,
        ));
        out.push(Box::new(Bf16VectorPair::<true, 128, 4, 1, STREAM_CYCLIC>));
        out.push(Box::new(Bf16VectorPair::<false, 128, 4, 1, STREAM_CYCLIC>));
    }
    if operands.values().any(|p| p.uses_staggered_pair()) {
        out.push(Box::new(crate::hip::wmma::Bf16StaggeredPair));
    }
    if l.ordered_f32_products {
        out.extend(crate::hip::small_dense::kernels());
    }
    if l.silu_lookup {
        add!(
            crate::source_activation::fill_silu_table::FillSiluTable,
            32,
            b()
        );
    }
    if !l.compact_ffn_starts.is_empty() {
        add!(
            super::super::bf16_projection::compact_ffn::silu_mul_pack::SiluMulPack,
            32,
            b(),
            b(),
            b(),
            b(),
            b(),
            l.silu_lookup,
            true
        );
    }
    add!(
        super::super::bf16_projection::projection_status::ProjectionStatus,
        32,
        b(),
        b()
    );
    add!(
        super::kernels::multiply::Multiply,
        32,
        b(),
        b(),
        b(),
        b(),
        ()
    );
    add!(
        crate::source_sigmoid::call_shift::CallShift,
        32,
        b(),
        b(),
        b(),
        ()
    );
    add!(
        crate::source_sigmoid::call::Call,
        32,
        b(),
        b(),
        b(),
        b(),
        b(),
        ()
    );
    for p in operands
        .values()
        .filter(|_| !l.plan.numerical_profile().uses_hip_native_dense())
    {
        for rows in p.launch_rows() {
            if p.uses_hoisted_indices() {
                add!(
                    crate::bf16_projection_kernel::project_cpu_bf16_hoisted::ProjectCpuBf16Hoisted,
                    64,
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    rows,
                    p.matrix().columns(),
                    p.matrix().rows()
                );
            } else {
                add!(
                    crate::bf16_projection_kernel::project_cpu_bf16::ProjectCpuBf16,
                    64,
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    rows,
                    p.matrix().columns(),
                    p.matrix().rows()
                );
            }
        }
    }
    let rms_kernels = |width, groups, mode, residual| {
        if l.native_row_regions() {
            if residual {
                crate::source_rms::prepared::region_kernels(client, width, mode, true)
            } else {
                crate::source_rms::scratch_words(width, 1)?;
                Ok(vec![
                    Box::new(crate::hip::ordered_rows::OrderedRows::Rms) as Box<dyn CubeKernel>
                ])
            }
        } else {
            crate::source_rms::prepared::kernels(client, width, groups, mode, residual)
        }
    };
    if l.native_row_regions() && !l.packed_projection_starts.is_empty() {
        out.push(Box::new(crate::hip::ordered_rows::OrderedRows::RmsPacked));
        out.push(Box::new(
            crate::hip::ordered_rows::OrderedRows::ResidualRmsPacked,
        ));
        if l.silu_lookup {
            out.push(Box::new(
                crate::hip::ordered_rows::OrderedRows::GatedRmsPacked,
            ));
        }
    }
    if l.native_row_regions() && l.gdn_geometries().next().is_some() {
        // One native identity per actual cohort width, independent of heads,
        // root addresses, layer and prefix/base.
        out.extend(crate::hip::gdn::kernels(greedy_width.unwrap_or(1)));
    }
    if l.packed_gdn.is_some() {
        for &members in zerogravity_core::provider::cohort_widths(greedy_width.unwrap_or(0))
            .iter()
            .filter(|&&m| m > 1)
        {
            add!(
                crate::source_gdn::chunk::gather_prior::GatherPrior,
                32,
                (0..members).map(|_| b()).collect(),
                b(),
                b()
            );
            add!(
                crate::source_gdn::chunk::state_epilogue_members::StateEpilogueMembers,
                32,
                b(),
                b(),
                b(),
                (0..members).map(|_| b()).collect(),
                b()
            );
        }
    }
    for node in l.plan.nodes() {
        let PlanOperation::SourceOperatorTemplate { descriptor: d, .. } = &node.operation else {
            unreachable!()
        };
        match d.kind() {
            SourceOperatorKind::Projection { .. } => {
                let width = d.matrices().iter().map(|m| m.rows).sum::<usize>();
                if d.row_selection()
                    == zerogravity_core::accelerator::program::SourceRowSelection::LastActive
                {
                    for &members in
                        zerogravity_core::provider::cohort_widths(greedy_width.unwrap_or(8))
                            .iter()
                            .filter(|&&m| m > 1)
                    {
                        add!(
                            crate::program_kernels::copy_strided_words::CopyStridedWords,
                            32,
                            b(),
                            b(),
                            b(),
                            (),
                            (),
                            (),
                            (),
                            members,
                            d.matrices()[0].columns,
                            false
                        );
                    }
                }
                for m in d.matrices() {
                    add!(
                        super::kernels::columns::Columns,
                        32,
                        b(),
                        b(),
                        b(),
                        (),
                        (),
                        (),
                        m.rows,
                        m.rows,
                        width
                    );
                }
            }
            SourceOperatorKind::Rms(g) => {
                out.extend(rms_kernels(
                    g.width,
                    1,
                    crate::source_rms::Gamma::OnePlusRaw,
                    false,
                )?);
            }
            SourceOperatorKind::ResidualRms(g) => {
                out.extend(rms_kernels(
                    g.width,
                    1,
                    crate::source_rms::Gamma::OnePlusRaw,
                    true,
                )?);
            }
            SourceOperatorKind::CausalConvSplit { geometry: g, .. } => {
                add!(
                    super::kernels::convolution::Convolution,
                    32,
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    (),
                    (),
                    g.qkv_channels,
                    g.z_channels,
                    l.silu_lookup
                );
                if l.native_row_regions() {
                    add!(
                        super::kernels::convolution_rows::ConvolutionRows,
                        32,
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        (),
                        (),
                        g.qkv_channels,
                        g.z_channels,
                        l.silu_lookup
                    );
                    for &members in
                        zerogravity_core::provider::cohort_widths(greedy_width.unwrap_or(8))
                            .iter()
                            .filter(|&&m| m > 1)
                    {
                        let roots = || (1..members).map(|_| b()).collect();
                        add!(
                            super::kernels::convolution_rows_members::ConvolutionRowsMembers,
                            32,
                            b(),
                            b(),
                            roots(),
                            b(),
                            b(),
                            b(),
                            b(),
                            roots(),
                            b(),
                            b(),
                            (),
                            (),
                            g.qkv_channels,
                            g.z_channels,
                            l.silu_lookup
                        );
                    }
                }
                for rows in 2..=greedy_width.unwrap_or(1).min(8) {
                    add!(
                        super::kernels::convolution_cohort::ConvolutionCohort,
                        32,
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        (),
                        rows,
                        g.qkv_channels,
                        g.z_channels,
                        l.silu_lookup
                    );
                }
            }
            SourceOperatorKind::GatedDelta { geometry: g, .. } => {
                let kh = g.key_heads;
                let vh = g.value_heads;
                let values = vh * 128;
                let native_chunk = g.contract
                    == zerogravity_core::accelerator::program::GdnContract::HipRocBlasF32SolveV2;
                if !native_chunk {
                    add!(
                        super::kernels::repeat_qkv::RepeatQkv,
                        32,
                        b(),
                        b(),
                        b(),
                        b(),
                        (),
                        kh,
                        vh
                    );
                }
                add!(
                    super::kernels::coefficients::Coefficients,
                    32,
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    (),
                    vh,
                    l.native_row_regions()
                );
                add!(
                    crate::source_standalone_exp::normal_vector::NormalVector,
                    32,
                    b(),
                    b(),
                    b(),
                    b(),
                    vh
                );
                add!(
                    crate::source_gdn::recurrent::normalize_qk::NormalizeQk,
                    32,
                    b(),
                    b(),
                    b(),
                    b(),
                    (),
                    kh,
                    vh,
                    true
                );
                add!(
                    crate::source_gdn::recurrent::normalize_qk_plane32::NormalizeQkPlane32,
                    32,
                    b(),
                    b(),
                    b(),
                    b(),
                    (),
                    kh,
                    vh,
                    true
                );
                if l.native_row_regions() {
                    add!(
                        super::kernels::cached_log_shift::CachedLogShift,
                        32,
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        vh
                    );
                    add!(
                        super::kernels::cached_beta_decay::CachedBetaDecay,
                        32,
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        vh
                    );
                } else {
                    let state = vh * 16384;
                    add!(
                        crate::source_gdn::recurrent::decayed::Decayed,
                        32,
                        b(),
                        b(),
                        b(),
                        b(),
                        state,
                        false
                    );
                    for round in [false, true] {
                        add!(
                            crate::source_gdn::recurrent::key_reduce::KeyReduce,
                            32,
                            b(),
                            b(),
                            b(),
                            b(),
                            values,
                            round
                        );
                    }
                    add!(
                        crate::source_gdn::recurrent::delta::Delta,
                        32,
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        (),
                        kh,
                        values
                    );
                    add!(
                        crate::source_gdn::recurrent::state_update::StateUpdate,
                        32,
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        kh,
                        state,
                        false
                    );
                }
                let bf16 = d.parameters()[2].kind
                    == zerogravity_core::encoding::StoredTensorEncoding::Scalar(
                        zerogravity_core::encoding::ScalarDType::Bf16,
                    );
                out.extend(crate::source_gdn::chunk::prepared::kernels_with_dense(
                    client,
                    vh,
                    guarded_triangular,
                    l.plan.numerical_profile().uses_hip_native_dense(),
                    native_chunk.then_some(kh),
                )?);
                out.extend(rms_kernels(
                    128,
                    vh,
                    crate::source_rms::Gamma::DirectF32AfterBf16,
                    false,
                )?);
                if l.native_row_regions() {
                    add!(
                        crate::source_activation::gated_rows::GatedRows,
                        32,
                        b(),
                        b(),
                        b(),
                        b(),
                        b(),
                        bf16,
                        l.silu_lookup
                    );
                } else {
                    add!(
                        crate::source_activation::gated::Gated,
                        32,
                        b(),
                        b(),
                        b(),
                        b(),
                        values,
                        bf16
                    );
                }
            }
            SourceOperatorKind::QkRmsRotaryGated(g) => {
                let qh = g.attention.query_heads;
                let kh = g.attention.kv_heads;
                if l.native_row_regions() {
                    out.push(Box::new(crate::hip::ordered_rows::OrderedRows::AttentionQk));
                    add!(
                        crate::source_rotary::kernels::prefill_trig::PrefillTrig,
                        32,
                        b(),
                        b(),
                        b(),
                        b(),
                        (),
                        32usize
                    );
                    add!(
                        crate::source_rotary::kernels::decode_trig::DecodeTrig,
                        32,
                        b(),
                        b(),
                        b(),
                        b(),
                        (),
                        (),
                        (),
                        (),
                        (),
                        (),
                        (),
                        (),
                        32usize
                    );
                    for &members in
                        zerogravity_core::provider::cohort_widths(greedy_width.unwrap_or(8))
                            .iter()
                            .filter(|&&m| m > 8)
                    {
                        add!(
                            crate::source_rotary::kernels::decode_trig_members::DecodeTrigMembers,
                            32,
                            b(),
                            b(),
                            b(),
                            b(),
                            (0..members).map(|_| ()).collect(),
                            32usize
                        );
                    }
                    continue;
                }
                add!(
                    super::kernels::split_attention::SplitAttention,
                    32,
                    b(),
                    b(),
                    b(),
                    b(),
                    (),
                    qh,
                    kh
                );
                add!(
                    crate::source_rotary::kernels::angles::Angles,
                    32,
                    b(),
                    b(),
                    (),
                    32usize
                );
                add!(
                    crate::source_trig::cpu::sincos_angles::SincosAngles,
                    32,
                    b(),
                    b(),
                    b(),
                    b(),
                    32usize
                );
                for heads in [qh, kh] {
                    let n = heads * 256;
                    out.extend(rms_kernels(
                        256,
                        heads,
                        crate::source_rms::Gamma::OnePlusRaw,
                        false,
                    )?);
                    add!(
                        super::kernels::columns::Columns,
                        32,
                        b(),
                        b(),
                        b(),
                        (),
                        (),
                        (),
                        n,
                        n,
                        n
                    );
                    for &rows in
                        zerogravity_core::provider::decode_widths(greedy_width.unwrap_or(8))
                    {
                        add!(
                            crate::source_rotary::kernels::apply::Apply,
                            32,
                            b(),
                            b(),
                            b(),
                            b(),
                            256usize,
                            rows * n,
                            64usize
                        );
                    }
                }
            }
            SourceOperatorKind::KvAppend {
                key_width,
                packed_value,
                ..
            } => {
                add!(
                    super::kernels::append_kv::AppendKv,
                    32,
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    b(),
                    (),
                    (),
                    (),
                    key_width,
                    packed_value.row_stride,
                    l.plan.prefix_capacity(),
                    l.compact_kv()
                );
                out.extend(crate::source_attention::rows::append_kernels(
                    client,
                    key_width,
                    packed_value.row_stride,
                    l.plan.prefix_capacity(),
                    greedy_width.unwrap_or(0),
                    l.compact_kv(),
                ));
            }
            SourceOperatorKind::Attention { geometry: g, .. } => {
                out.extend(crate::source_attention::rows::kernels(
                    client,
                    crate::source_attention::rows::Geometry::new(
                        g.query_heads,
                        g.kv_heads,
                        l.plan.prefix_capacity(),
                    )?
                    .with_compact_kv(l.compact_kv()),
                    l.native_row_regions(),
                    false,
                    l.packed_query.is_some(),
                    greedy_width.unwrap_or(0),
                ));
            }
            SourceOperatorKind::SiluAndMul { width } => {
                add!(
                    super::kernels::silu_mul::SiluMul,
                    32,
                    b(),
                    b(),
                    b(),
                    b(),
                    (),
                    width,
                    l.silu_lookup
                );
            }
            SourceOperatorKind::EmbeddingRows => {
                let tensor = &d.matrices()[0];
                let pitch = operands[&tensor.name].weight_pitch();
                if l.native_row_regions() {
                    add!(
                        super::super::bf16_projection::gather_prompt_rows::GatherPromptRows,
                        32,
                        b(),
                        b(),
                        b(),
                        b(),
                        tensor.rows,
                        tensor.columns,
                        pitch
                    );
                }
                if let Some(width) = greedy_width {
                    add!(
                        super::super::bf16_projection::gather_widened_row::GatherWidenedRow,
                        32,
                        b(),
                        b(),
                        b(),
                        b(),
                        (),
                        tensor.rows,
                        tensor.columns,
                        pitch
                    );
                    for &members in zerogravity_core::provider::decode_widths(width)
                        .iter()
                        .filter(|&&m| m > 1)
                    {
                        add!(super::super::bf16_projection::gather_committed_rows::GatherCommittedRows,
                            32,b(),b(),(0..members).map(|_|b()).collect(),b(),b(),tensor.rows,tensor.columns,pitch);
                    }
                }
            }
            SourceOperatorKind::Sigmoid { .. } | SourceOperatorKind::Multiply { .. } => {}
            _ => {
                return Err(Error::Unsupported(
                    "text-execution cold kernel implementation absent".into(),
                ));
            }
        }
    }
    if let Some(width) = greedy_width {
        out.extend(crate::resident_batch_greedy::widened_bf16_kernels(
            client,
            l.vocabulary,
            width,
        )?);
    }
    let mut ids = std::collections::HashSet::new();
    out.retain(|k| ids.insert(k.id()));
    if out.is_empty() || out.len() > 1024 {
        return Err(Error::Limit("text-execution unique kernel count".into()));
    }
    Ok(out)
}
