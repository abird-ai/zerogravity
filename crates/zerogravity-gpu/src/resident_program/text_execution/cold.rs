//! Authentic source preparation and physical accounting, before runtime calls.
use super::*;
use crate::resident_leases::{
    ResidentInitialization, ResidentLease, ResidentService, resident_matrix::PendingResidentMatrix,
    source_page,
};
use crate::resident_program::{
    DeviceBuffer,
    bf16_projection::{Bf16ProjectionStorage, FullKProjection, PreparedBf16Projection},
};
use crate::source_gdn::chunk::execution::{Geometry as ChunkGeometry, NativeSolve};
use std::sync::atomic::AtomicBool;
use zerogravity_artifacts::source_weights::{VerifiedTensorSource, WindowWorkspace};
use zerogravity_core::{
    accelerator::program::{PlanOperation, SourceOperatorKind, ValueStorageFormat},
    device_events::{BufferRole, DeviceAccess},
    model::ModelProgram,
    provider::{ExecutionMode, PreparedRegion, ProviderKind, ProviderRequirements, SelectedMode},
};

/// Cold/configured-call working set, not a live reservation. Retained results
/// and extra snapshot readers require their own original host admission.
#[derive(Clone, Debug)]
pub struct ResidentTextInventory {
    pub total_device_budget_bytes: usize,
    pub model_device_budget_bytes: usize,
    pub physical_admission_bytes: u64,
    pub source_weight_bytes: usize,
    /// Original source bytes placed on device (excludes physical row padding).
    pub resident_weight_bytes: usize,
    pub weight_padding_bytes: usize,
    pub workspace_bytes: usize,
    /// Optional packed prefill high-water mark, possibly retained after a successful flight allocation.
    pub cohort_gdn_scratch_bytes: usize,
    pub root_bytes: usize,
    pub root_count: usize,
    pub state_reserve_bytes: usize,
    pub model_device_upper_bytes: usize,
    pub physical_device_upper_bytes: usize,
    pub context_device_bytes: usize,
    pub host_upper_bytes: usize,
}

struct DirectPagedPlan {
    pool: crate::resident_inference::HybridStateInventoryPlan,
    table_bytes: usize,
    host_bytes: usize,
    member_limit: usize,
}

struct DirectPagedAdmission {
    pool: Option<crate::resident_inference::DirectStatePoolAdmission>,
    page_tokens: usize,
    member_limit: usize,
    table_bytes: usize,
    host: Arc<zerogravity_core::resource_arbiter::HostWorkspace>,
}

pub(super) struct DirectPagedWorkspace {
    pub member_limit: usize,
    pub table: ResidentLease,
    pub host: Arc<zerogravity_core::resource_arbiter::HostWorkspace>,
}

pub(crate) struct Admission {
    direct: Option<DirectPagedAdmission>,
    pub(super) budget: crate::hip::native::HipSourceBudget,
    pub(super) native_policy: crate::hip::native::HipSourceNativePolicy,
    guarded_triangular: bool,
    greedy_width: Option<usize>,
    factored_capacity: usize,
    retain_packed_gdn: bool,
    rocblas_workspace_bytes: usize,
    stock_bbs: Option<cubecl::hip::StockBbsProvider>,
    projection_order: crate::hip::dense::ProjectionOrder,
    weight_upload_window: crate::resident_leases::resident_matrix::UploadWindow,
    prefetch_weights: bool,
    pub(super) source: VerifiedTensorSource,
    pub(super) layout: Arc<layout::Layout>,
    pub(super) operands: BTreeMap<String, Arc<PreparedBf16Projection>>,
    pub(super) inventory: ResidentTextInventory,
    metadata: WindowWorkspace,
}
impl Admission {
    pub(crate) fn new(
        source: VerifiedTensorSource,
        plan: Arc<ForwardPlan>,
        max_sessions: usize,
    ) -> Result<Self> {
        Self::with_budget(
            source,
            plan,
            max_sessions,
            crate::hip::native::HipSourceBudget::default(),
        )
    }
    pub(crate) fn with_budget(
        source: VerifiedTensorSource,
        plan: Arc<ForwardPlan>,
        max_sessions: usize,
        budget: crate::hip::native::HipSourceBudget,
    ) -> Result<Self> {
        Self::with_cohort(
            source,
            plan,
            max_sessions,
            budget,
            crate::hip::native::HipSourceNativePolicy::Fallback,
            0,
            Default::default(),
            zerogravity_core::provider::ResidentStatePolicy::Contiguous,
            2,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_cohort(
        source: VerifiedTensorSource,
        plan: Arc<ForwardPlan>,
        max_sessions: usize,
        budget: crate::hip::native::HipSourceBudget,
        native_policy: crate::hip::native::HipSourceNativePolicy,
        cohort_width: usize,
        binding_limits: crate::hip::native::SourceBindingLimits,
        state_policy: zerogravity_core::provider::ResidentStatePolicy,
        max_prefix_checkpoints: usize,
    ) -> Result<Self> {
        if !(2..=8).contains(&max_prefix_checkpoints) {
            return Err(Error::Limit("direct prefix checkpoint population".into()));
        }
        if !(1..=64).contains(&max_sessions)
            || (cohort_width != 0 && !zerogravity_core::provider::is_cohort_width(cohort_width))
            || cohort_width > max_sessions
            || source.source_identity() != plan.source()
        {
            return Err(Error::State(
                "text-execution original source/session population".into(),
            ));
        }
        let metadata = source.reserve_workspace(8 * 1024 * 1024)?;
        let mut layout = layout::Layout::derive(plan)?;
        let native_gemm = layout.plan.numerical_profile().uses_hip_native_dense();
        use crate::hip::dense::ProjectionOrder;
        let projection_order = match layout
            .plan
            .source_plan_geometry()
            .and_then(|g| g.projection_reference_rows())
        {
            None => ProjectionOrder::Stock,
            Some(64) if native_gemm => ProjectionOrder::Reference64,
            Some(_) => {
                return Err(Error::Unsupported(
                    "HIP projection reference partition".into(),
                ));
            }
        };
        // Order-64 TRSM query on the qualified rocBLAS route uses 64 KiB
        // per head/member matrix; retain the original provider floor. The
        // provider still preflights each actual factored geometry at prepare.
        let rocblas_workspace_bytes = if native_gemm {
            let batches = layout
                .gdn_geometries()
                .map(|g| g.value_heads * cohort_width.max(1))
                .max()
                .unwrap_or(0);
            crate::hip::dense::Dense::REQUIREMENTS.workspace_bytes.max(
                batches
                    .checked_mul(64 * 1024)
                    .ok_or_else(|| Error::Limit("rocBLAS cohort workspace extent".into()))?,
            )
        } else {
            0
        };
        let requirements = ProviderRequirements::original_queue(rocblas_workspace_bytes, 0);
        // HIP uses widened F32 activation storage; the same logical region
        // contract must agree with its original SSA storage admission.
        let model = ModelProgram::from_recorded(source.clone(), layout.plan.clone())?;
        for (index, node) in layout.plan.nodes().iter().enumerate() {
            if matches!(&node.operation, PlanOperation::SourceOperatorTemplate { descriptor, .. }
                if matches!(descriptor.kind(), SourceOperatorKind::Projection { .. }))
            {
                let region = model.closed_region(index..index + 1)?;
                let max_rows = region.region().max_rows();
                let prepared = PreparedRegion::new(
                    region,
                    SelectedMode {
                        provider: ProviderKind::Hip,
                        mode: ExecutionMode::Native,
                    },
                    requirements,
                    1..=max_rows,
                    &[ValueStorageFormat::F32],
                    &[ValueStorageFormat::F32],
                )?;
                let capacity = prepared.capacity();
                for binding in capacity.inputs().chain(capacity.outputs()) {
                    let (port, physical) = binding?;
                    if layout.bindings[port.value().0 as usize].bytes != physical.byte_len()? {
                        return Err(Error::State(
                            "HIP projection region storage extent differs".into(),
                        ));
                    }
                }
            }
        }
        if native_gemm {
            if native_policy != crate::hip::native::HipSourceNativePolicy::Gfx1151 {
                return Err(Error::Unsupported(
                    "native rocBLAS profile requires qualified gfx1151".into(),
                ));
            }
            layout.preflight.workspace_bytes = layout::sum([
                layout.preflight.workspace_bytes,
                requirements.workspace_bytes,
            ])?;
        }
        // Native V2 retains original resident weights and compact device feedback.
        // One reusable reduction arena covers every admitted physical width.
        if layout.region_rows > layout::GDN_CHUNK_ROWS && (max_sessions != 1 || cohort_width != 0) {
            return Err(Error::Unsupported(
                "larger prefill region requires singleton execution".into(),
            ));
        }
        let greedy_width = (layout.plan.numerical_profile()
            == zerogravity_core::numerics::NumericalProfile::HipRocBlasBf16MixedV2)
            .then_some(cohort_width.max(1));
        if let Some(width) = greedy_width {
            let sizes = crate::resident_batch_greedy::workspace_bytes(layout.vocabulary, width)?;
            layout.preflight.workspace_bytes =
                layout::sum([layout.preflight.workspace_bytes, layout::sum(sizes)?])?;
        }
        let source_weight_bytes = layout.preflight.source_bytes;
        let mut root_count = 2 * max_sessions + 2;
        let root_bytes = layout.preflight.prior_state_bytes;
        use zerogravity_core::provider::ResidentStatePolicy;
        let direct = match state_policy {
            ResidentStatePolicy::Contiguous => None,
            ResidentStatePolicy::Paged {
                page_tokens,
                max_append_tokens,
            } => {
                if native_policy != crate::hip::native::HipSourceNativePolicy::Gfx1151
                    || !layout.compact_kv()
                    || !layout.native_row_regions()
                    || max_append_tokens < layout.region_rows
                    || binding_limits.alignment == 0
                {
                    return Err(Error::Unsupported(
                        "direct HIP paged state requires native compact geometry".into(),
                    ));
                }
                let pool = crate::resident_inference::HybridStateInventoryPlan::analyze_direct(
                    &layout.preflight.states,
                    root_bytes,
                    root_count,
                    max_sessions,
                    page_tokens,
                    max_append_tokens,
                    binding_limits.alignment,
                )?;
                if pool.page.bytes > binding_limits.max_page_bytes {
                    return Err(Error::Unsupported(
                        "direct HIP page exceeds physical allocator extent".into(),
                    ));
                }
                let kv_domains = layout
                    .preflight
                    .states
                    .iter()
                    .filter(|s| matches!(s.layout, super::super::StateLayout::Kv { .. }))
                    .count();
                if kv_domains == 0 {
                    return Err(Error::Unsupported(
                        "direct HIP page state has no attention domains".into(),
                    ));
                }
                // One table reused on the original stream. Guards and host
                // transfer sources survive all layer/member consumers until
                // physical completion, so price the aggregate, not one table.
                let page_count = layout.plan.prefix_capacity().div_ceil(page_tokens);
                // Only the bounded actor table is widened. One member at a
                // time remains available outside the batched decode envelope.
                let member_limit = zerogravity_core::provider::cohort_widths(cohort_width.min(8))
                    .iter()
                    .copied()
                    .filter(|&width| page_count * 2 * width <= 4096)
                    .max()
                    .unwrap_or(1);
                let table_bytes = layout::aligned(page_count * 16 * member_limit)?;
                let host_bytes =
                    crate::resident_inference::ResidentPagedKvAppend::binding_host_upper(
                        page_count,
                        kv_domains * cohort_width.max(1),
                    )?;
                layout.preflight.workspace_bytes =
                    layout::sum([layout.preflight.workspace_bytes, table_bytes])?;
                Some(DirectPagedPlan {
                    pool,
                    table_bytes,
                    host_bytes,
                    member_limit,
                })
            }
        };
        let mut state_reserve_bytes = if let Some(direct) = &direct {
            direct.pool.resident_bytes()?
        } else {
            root_bytes
                .checked_mul(root_count)
                .ok_or_else(|| Error::Limit("text-execution root reserve extent".into()))?
        };
        let (native_host, native_device) =
            crate::hip::native::source_preparation_upper_bytes_for(native_policy);
        let fixed_device_bytes = layout::sum([
            layout.preflight.owned_bytes()? - source_weight_bytes,
            state_reserve_bytes,
            native_device,
        ])?;
        let storage = weight_storage(
            source_weight_bytes,
            fixed_device_bytes,
            budget.model_device_bytes(),
        )?;
        if storage == Bf16ProjectionStorage::Streamed {
            if native_gemm {
                return Err(Error::resource(
                    "model device memory / VRAM budget",
                    "native rocBLAS resident weights",
                    layout::sum([source_weight_bytes, fixed_device_bytes])? as u64,
                    budget.model_device_bytes() as u64,
                ));
            }
            // Immutable source extent is unchanged. Only the original bounded
            // source-page transport is resident; its bytes are already priced.
            layout.preflight.source_bytes = 0;
        }
        let cold_device_bytes = layout::sum([
            layout.preflight.owned_bytes()?,
            state_reserve_bytes,
            native_device,
        ])?;
        // Select the optional optimization only after ordinary weight placement
        // and the complete configured root population have been priced.
        let headroom = budget
            .model_device_bytes()
            .checked_sub(cold_device_bytes)
            .ok_or_else(|| {
                Error::State("text-execution weight placement exceeds model budget".into())
            })?;
        layout.prepare_packed_gdn(cohort_width, headroom)?;
        let cohort_gdn_scratch_bytes = layout.packed_gdn.map_or(0, |gdn| gdn.arena_bytes);
        let factored_capacity = if native_gemm {
            let packed_width = layout.packed_gdn.map_or(1, |gdn| gdn.max_width);
            layout
                .gdn_geometries()
                .flat_map(|geometry| {
                    zerogravity_core::provider::COHORT_WIDTHS
                        .into_iter()
                        .filter(move |&width| width <= packed_width)
                        .map(move |width| geometry.value_heads * width)
                })
                .collect::<std::collections::BTreeSet<_>>()
                .len()
        } else {
            0
        };
        let factored_metadata = cubecl::hip::rocblas_factored_metadata_bytes(factored_capacity)
            .map_err(|error| Error::State(error.to_string()))?;
        for p in layout.parameters.values() {
            source.bind_declared_parameter(p)?;
        }
        let root_planes = layout
            .preflight
            .states
            .iter()
            .map(|s| s.layout.planes().map(|p| p.0))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .sum();
        let root_metadata = if let Some(direct) = &direct {
            layout::sum([direct.pool.direct_metadata_bytes()?, direct.host_bytes])?
        } else {
            crate::resident_leases::backing_pool::ResidentPool::metadata_bytes(
                root_planes,
                root_count,
            )?
        };
        let initializing_root_bytes = if let Some(direct) = &direct {
            // Empty paged KV has no allocated history to initialize.
            // allocate_hybrid_state zeroes only the original vector leases.
            layout::sum(direct.pool.vector_layout.iter().map(|plane| plane.bytes))?
        } else {
            root_bytes
        };
        let host_upper_bytes = layout::sum([
            factored_metadata,
            usize::try_from(source.metadata_reserved_bytes())
                .map_err(|_| Error::Limit("text-execution source metadata extent".into()))?,
            source.staging_chunk_bytes() * 3,
            32 * 1024 * 1024,
            (max_sessions + 1) * 32 * 1024 * 1024,
            (max_sessions + 2) * 64 * 1024,
            // Initialization and full snapshot may overlap. Keep the
            // complete snapshot allowance even for lazily allocated pages.
            3 * initializing_root_bytes,
            4 * root_bytes,
            root_metadata,
            source_page::transport_host_bytes(&source)?,
            3 * layout.preflight.parameter_bytes,
            native_host,
            2 * 1024 * 1024 * 1024,
        ])?;
        let host_limit = source.workspace_limit_bytes()?;
        if host_upper_bytes as u64 > host_limit {
            return Err(Error::resource(
                "host memory",
                "text-execution complete host preflight",
                host_upper_bytes as u64,
                host_limit,
            ));
        }
        // The native table is produced in its admitted immutable device
        // allocation. No extra host staging competes with cold preparation.
        if layout.immutable_fits(cohort_width, max_sessions, headroom, SILU_TABLE_BYTES)? {
            layout.enable_silu_lookup()?;
        }
        let lookup = usize::from(layout.silu_lookup);
        // Preserve the old projection-exclusive padding admission. The
        // terminal head can additionally share a pitched original embedding
        // only when all of its consumers understand that physical layout.
        let contiguous = layout
            .plan
            .nodes()
            .iter()
            .filter_map(|node| match &node.operation {
                PlanOperation::SourceOperatorTemplate { descriptor, .. }
                    if !matches!(descriptor.kind(), SourceOperatorKind::Projection { .. }) =>
                {
                    Some(descriptor.matrices())
                }
                _ => None,
            })
            .flatten()
            .map(|m| m.name.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        let largest = layout
            .matrices
            .values()
            .map(|m| m.rows * m.columns * 2)
            .max()
            .unwrap_or(0);
        let candidate_pad = |m: &zerogravity_core::accelerator::program::SourceTensor| {
            if layout.native_row_regions()
                && storage == Bf16ProjectionStorage::Resident
                && !contiguous.contains(m.name.as_str())
            {
                gfx11_row_padding(m.rows, m.columns, largest)
            } else {
                0
            }
        };
        let alignment = binding_limits.alignment;
        let whole = alignment != 0
            && layout
                .matrices
                .values()
                .all(|m| (m.rows * (m.columns * 2 + candidate_pad(m))).is_multiple_of(alignment));
        let base_pad = |m: &_| if whole { candidate_pad(m) } else { 0 };
        let requested = layout::sum(layout.matrices.values().map(|m| m.rows * base_pad(m)))?;
        let available = headroom - lookup * SILU_TABLE_BYTES;
        let mut stock_bbs = if requested != 0
            && layout.immutable_fits(cohort_width, max_sessions, available, requested)?
        {
            cubecl::hip::StockBbsProvider::detect()
        } else {
            None
        };
        let pad = stock_bbs.is_some();
        let full_k = layout.native_row_regions()
            && native_policy == crate::hip::native::HipSourceNativePolicy::Gfx1151
            && stock_bbs
                .as_mut()
                .is_some_and(|provider| provider.prepare_ordered_bf16_projections());
        let projection_order = match projection_order {
            ProjectionOrder::Stock if full_k => ProjectionOrder::StockEquivalent,
            order => order,
        };

        // Same original provider and native FP mode, with the independent
        // strided-batched FP32 table/image closure authenticated as well.
        let ordered_f32_products = full_k
            && layout.gdn_geometries().next().is_some()
            && stock_bbs
                .as_ref()
                .is_some_and(|p| p.supports_ordered_f32_products());

        // Whole-region native projections retain the qualified stock
        // reduction order only on the admitted original provider closure.
        // Refuse before any physical preparation, allowing a smaller plan.
        let reference64_cohort = matches!(projection_order, ProjectionOrder::Reference64)
            && layout.region_rows == layout::GDN_CHUNK_ROWS;
        if reference64_cohort
            && (!matches!(
                state_policy,
                zerogravity_core::provider::ResidentStatePolicy::Paged {
                    page_tokens: 128,
                    max_append_tokens: 64
                }
            ) || !zerogravity_core::provider::is_cohort_width(cohort_width)
                || cohort_width > 8)
        {
            return Err(Error::Unsupported(
                "reference64 cohort requires direct paged R64 state and bounded cohort width"
                    .into(),
            ));
        }
        if (layout.region_rows > layout::GDN_CHUNK_ROWS || reference64_cohort)
            && (!full_k || !ordered_f32_products)
        {
            return Err(Error::Unsupported(
                "reference or larger prefill requires qualified stock projection order".into(),
            ));
        }
        // A single original tied head, not a repacked or duplicated tensor.
        // Only last-active projections can use this exact full-K path;
        // a different consumer or insufficient capacity keeps the base pitch.
        let head = full_k.then(|| layout.plan.nodes().iter().find_map(|node|{
            let PlanOperation::SourceOperatorTemplate{descriptor,..}=&node.operation else{return None;};
            let [matrix]=descriptor.matrices() else{return None;};
            if node.outputs.first().copied()!=layout.plan.logits()
                || node.outputs.len()!=1
                || !matches!(descriptor.kind(),SourceOperatorKind::Projection{..})
                || descriptor.row_selection()!=zerogravity_core::accelerator::program::SourceRowSelection::LastActive
                || (matrix.rows,matrix.columns)!=(248320,2048)
                || base_pad(matrix)!=0 {return None;}
            layout.plan.nodes().iter().all(|peer|{
                let PlanOperation::SourceOperatorTemplate{descriptor:d,..}=&peer.operation else{return true;};
                !d.matrices().iter().any(|m|m.name==matrix.name)
                    || matches!(d.kind(),SourceOperatorKind::EmbeddingRows)
                    || (matches!(d.kind(),SourceOperatorKind::Projection{..})
                        && d.row_selection()==zerogravity_core::accelerator::program::SourceRowSelection::LastActive)
            }).then_some(matrix)
        })).flatten();
        let head = if let Some(m) = head {
            let extra = m.rows * 128;
            let bytes = m.rows * (m.columns * 2 + 128);
            if bytes <= binding_limits.max_page_bytes
                && bytes.is_multiple_of(alignment)
                && layout.immutable_fits(
                    cohort_width,
                    max_sessions,
                    available,
                    layout::sum([requested, extra])?,
                )?
            {
                Some(m)
            } else {
                None
            }
        } else {
            None
        };
        let row_pad = |m: &zerogravity_core::accelerator::program::SourceTensor| {
            if head.is_some_and(|h| h.name == m.name) {
                128
            } else {
                base_pad(m)
            }
        };
        let full_k_shape = |d: &zerogravity_core::accelerator::program::SourceTensor| match (
            d.rows,
            d.columns,
            row_pad(d),
        ) {
            (248320, 2048, 128) => FullKProjection::StreamingK128,
            (248320, 2048, 0) | (16, 1024 | 2048, 128) | (512, 1024, 128) => {
                FullKProjection::VectorizedK128
            }
            (1024, 2048, 128) | (1024, 3584, 0) | (2048, 1024, 128) => {
                FullKProjection::VectorizedK128
            }
            (3584 | 4096 | 6144, 1024, 128) => FullKProjection::CachedCyclicK128,
            (248320, 1024, 0) => FullKProjection::StreamingCyclicK128,
            (512, 2048, 128) => FullKProjection::StaggeredPair,
            (2048 | 4096 | 6144, 2048, 128) | (2048, 6144, 128) => FullKProjection::StreamingK64,
            (48 | 1024, 5120, 128) => FullKProjection::VectorizedK128,
            (5120, 6144 | 17408, 128)
            | (6144 | 10240 | 12288 | 17408, 5120, 128)
            | (248320, 5120, 0) => FullKProjection::StreamingCyclicK128,
            _ => FullKProjection::Disabled,
        };
        let weight_padding_bytes = if pad {
            layout::sum([requested, head.map_or(0, |m| m.rows * 128)])?
        } else {
            0
        };
        let mut operands = BTreeMap::new();
        for d in layout.matrices.values() {
            let m = source.bind_declared_matrix(d)?;
            let operand = if storage == Bf16ProjectionStorage::Resident
                && native_policy.prefers_hoisted_projection()
            {
                PreparedBf16Projection::new_resident_hoisted(
                    source.clone(),
                    m,
                    if pad { row_pad(d) } else { 0 },
                    if full_k {
                        full_k_shape(d)
                    } else {
                        FullKProjection::Disabled
                    },
                    if full_k && max_sessions == 1 && cohort_width == 0 {
                        // Stock R128 fallback favors the original dense
                        // projection even on short tails. Reference64 may
                        // reuse only a partial original reference region.
                        match projection_order {
                            ProjectionOrder::Reference64 => 64.min(layout.region_rows - 1),
                            _ if layout.region_rows > 128 => 128,
                            _ => 0,
                        }
                    } else {
                        0
                    },
                )?
            } else {
                PreparedBf16Projection::new(source.clone(), m, storage)?
            };
            operands.insert(d.name.clone(), operand);
        }
        layout.ordered_f32_products = ordered_f32_products;
        let resident_weight_bytes = layout.preflight.source_bytes;
        layout.preflight.source_bytes = layout::sum([resident_weight_bytes, weight_padding_bytes])?;
        layout.consume_headroom(weight_padding_bytes);
        let packed_query_bytes = layout.prepare_packed_query(
            cohort_width,
            max_sessions,
            available - weight_padding_bytes,
        )?;
        let retain_packed_gdn = layout.retain_packed_gdn(
            cohort_width,
            max_sessions,
            available - weight_padding_bytes - packed_query_bytes,
        )?;
        use crate::resident_leases::resident_matrix::UploadWindow;
        let weight_upload_window = if native_gemm {
            UploadWindow::new(24 * 1024 * 1024)?.fit(
                source.staging_chunk_bytes(),
                host_limit.saturating_sub(host_upper_bytes as u64),
            )
        } else {
            UploadWindow::default()
        };
        let host_upper_bytes = layout::sum([host_upper_bytes, weight_upload_window.host_bytes()])?;
        let prefetch_bytes = weight_upload_window.prefetch_host_bytes();
        let prefetch_weights = prefetch_bytes != 0
            && host_limit.saturating_sub(host_upper_bytes as u64) >= prefetch_bytes as u64;
        let mut host_upper_bytes = layout::sum([
            host_upper_bytes,
            if prefetch_weights { prefetch_bytes } else { 0 },
        ])?;
        let mut model_device_upper_bytes = layout::sum([
            cold_device_bytes,
            weight_padding_bytes,
            cohort_gdn_scratch_bytes,
            lookup * SILU_TABLE_BYTES,
            packed_query_bytes,
        ])?;
        // Extra retained checkpoints are an optional subdivision of the
        // original direct pool. Price worst-case disjoint complete roots only
        // after protecting every selected execution extension and feedback.
        // Metadata reservations are real, before GPU creation; a Resource
        // refusal falls back to a smaller population, never a different kernel.
        let direct = direct
            .map(|d| -> Result<_> {
                let page_tokens = d.pool.page_tokens;
                let host = Arc::new(
                    source
                        .reserve_backend_workspace(d.host_bytes)?
                        .into_host_workspace()?,
                );
                let base_metadata = d.pool.direct_metadata_bytes()?;
                let snapshot_bytes = d.pool.direct_snapshot_bytes()?;
                let remaining = available - weight_padding_bytes - packed_query_bytes;
                let mut admitted = None;
                for extra in (1..=max_prefix_checkpoints - 2).rev() {
                    let candidate =
                        crate::resident_inference::HybridStateInventoryPlan::analyze_direct(
                            &layout.preflight.states,
                            root_bytes,
                            root_count + extra,
                            max_sessions,
                            page_tokens,
                            d.pool.max_append_tokens,
                            binding_limits.alignment,
                        )?;
                    let candidate_bytes = candidate.resident_bytes()?;
                    let extra_device = candidate_bytes
                        .checked_sub(state_reserve_bytes)
                        .ok_or_else(|| Error::State("direct retention reserve decreased".into()))?;
                    if !layout.immutable_fits(
                        cohort_width,
                        max_sessions,
                        remaining,
                        extra_device,
                    )? {
                        continue;
                    }
                    let extra_host = layout::sum([
                        candidate
                            .direct_metadata_bytes()?
                            .checked_sub(base_metadata)
                            .ok_or_else(|| {
                                Error::State("direct retention metadata decreased".into())
                            })?,
                        snapshot_bytes.checked_mul(extra).ok_or_else(|| {
                            Error::Limit("direct retention snapshot extent".into())
                        })?,
                    ])?;
                    let candidate_host = layout::sum([host_upper_bytes, extra_host])?;
                    if candidate_host as u64 > host_limit {
                        continue;
                    }
                    match candidate.admit_direct(&source) {
                        Ok(pool) => {
                            root_count += extra;
                            state_reserve_bytes = candidate_bytes;
                            host_upper_bytes = candidate_host;
                            model_device_upper_bytes =
                                layout::sum([model_device_upper_bytes, extra_device])?;
                            layout.consume_headroom(extra_device);
                            admitted = Some(pool);
                            break;
                        }
                        Err(Error::Resource(_)) => (),
                        Err(error) => return Err(error),
                    }
                }
                let pool = match admitted {
                    Some(pool) => pool,
                    None => d.pool.admit_direct(&source)?,
                };
                Ok(DirectPagedAdmission {
                    pool: Some(pool),
                    page_tokens,
                    member_limit: d.member_limit,
                    table_bytes: d.table_bytes,
                    host,
                })
            })
            .transpose()?;
        let layout = Arc::new(layout);
        let (context_device_bytes, physical_device_upper_bytes) =
            budget.inventory(model_device_upper_bytes)?;
        let inventory = ResidentTextInventory {
            total_device_budget_bytes: budget.total_device_bytes(),
            model_device_budget_bytes: budget.model_device_bytes(),
            physical_admission_bytes: budget.physical_admission_bytes(),
            source_weight_bytes,
            resident_weight_bytes,
            weight_padding_bytes,
            workspace_bytes: layout.preflight.owned_bytes()? - layout.preflight.source_bytes,
            cohort_gdn_scratch_bytes,
            root_bytes,
            root_count,
            state_reserve_bytes,
            model_device_upper_bytes,
            physical_device_upper_bytes,
            context_device_bytes,
            host_upper_bytes,
        };
        Ok(Self {
            direct,
            budget,
            native_policy,
            guarded_triangular: native_policy.prefers_guarded_triangular(),
            greedy_width,
            factored_capacity,
            retain_packed_gdn,
            rocblas_workspace_bytes,
            stock_bbs,
            projection_order,
            weight_upload_window,
            prefetch_weights,
            source,
            layout,
            operands,
            inventory,
            metadata,
        })
    }
    pub(crate) fn take_direct_pool(
        &mut self,
    ) -> Option<crate::resident_inference::DirectStatePoolAdmission> {
        self.direct.as_mut().and_then(|d| d.pool.take())
    }

    pub(crate) fn inventory(&self) -> &ResidentTextInventory {
        &self.inventory
    }
    pub(crate) fn catalogue(
        &self,
        client: &cubecl::client::Client,
    ) -> Result<(
        Vec<Box<dyn cubecl_server::kernel::CubeKernel>>,
        WindowWorkspace,
    )> {
        let mut kernels = prepared::kernels(
            client,
            &self.layout,
            &self.operands,
            self.guarded_triangular,
            self.greedy_width,
        )?;
        if let Some(direct) = &self.direct {
            use crate::hip::ordered_attention::OrderedAttention;
            let mut tiles = std::collections::BTreeSet::new();
            let mut append_shapes = std::collections::BTreeSet::new();
            let mut attention_shapes = std::collections::BTreeSet::new();
            for node in self.layout.plan.nodes() {
                if let PlanOperation::SourceOperatorTemplate { descriptor, .. } = &node.operation
                    && let SourceOperatorKind::Attention { geometry, .. } = descriptor.kind()
                {
                    let g = crate::source_attention::rows::Geometry::new(
                        geometry.query_heads,
                        geometry.kv_heads,
                        self.layout.plan.prefix_capacity(),
                    )?
                    .with_compact_kv(true);
                    if !g.native_grouped() {
                        return Err(Error::Unsupported(
                            "direct paged KV attention geometry".into(),
                        ));
                    }
                    tiles.insert(geometry.query_heads / geometry.kv_heads);
                    attention_shapes.insert((geometry.query_heads, geometry.kv_heads));
                }
                if let PlanOperation::SourceOperatorTemplate { descriptor, .. } = &node.operation
                    && let SourceOperatorKind::KvAppend {
                        key_width,
                        packed_value,
                        ..
                    } = descriptor.kind()
                {
                    append_shapes.insert((key_width, packed_value.row_stride));
                }
            }
            if direct.member_limit > 1 {
                for (width, stride) in append_shapes {
                    kernels.extend(crate::source_attention::rows::append_kernels(
                        client,
                        width,
                        stride,
                        direct.page_tokens,
                        direct.member_limit,
                        true,
                    ));
                }
                for (heads, kv_heads) in attention_shapes {
                    let g = crate::source_attention::rows::Geometry::new(
                        heads,
                        kv_heads,
                        self.layout.plan.prefix_capacity(),
                    )?
                    .with_compact_kv(true);
                    kernels.extend(crate::source_attention::rows::paged_member_kernels(
                        client,
                        g,
                        direct.member_limit,
                        self.layout.packed_query.is_some(),
                    ));
                }
            }
            for packed_query in [false, true] {
                if !packed_query || self.layout.packed_query.is_some() {
                    kernels.push(Box::new(OrderedAttention::PagedCompactScores {
                        packed_query,
                    }));
                }
            }
            for heads in tiles {
                for temporal in [false, true] {
                    kernels.push(Box::new(OrderedAttention::PagedValues { heads, temporal }));
                }
            }
        }
        Ok((kernels, self.source.reserve_workspace(1024 * 1024)?))
    }
    fn solve_method(
        service: &Arc<ResidentService>,
        native: &crate::hip::native::PreparedSourceNative,
        chunk: ChunkGeometry,
    ) -> Result<NativeSolve> {
        use crate::hip::dense::{packed_factor_bytes, solve_op};
        let solve = chunk.solve();
        Ok(
            if packed_factor_bytes(solve)? == chunk.output_words()[14] * size_of::<f32>()
                && native.rocblas_factored_solve_available(service, solve_op(solve)?)?
            {
                NativeSolve::Factored
            } else {
                NativeSolve::Direct
            },
        )
    }

    /// Freeze one singleton method for the prepared model. Every actual chunk geometry must
    /// fit its original temporary and the attached provider's existing workspace.
    fn chunk_solve(
        &self,
        service: &Arc<ResidentService>,
        native: &crate::hip::native::PreparedSourceNative,
    ) -> Result<NativeSolve> {
        use crate::hip::native::HipSourceNativePolicy;
        use zerogravity_core::numerics::NumericalProfile;
        if self.native_policy != HipSourceNativePolicy::Gfx1151
            || self.layout.plan.numerical_profile() != NumericalProfile::HipRocBlasBf16MixedV2
        {
            return Ok(NativeSolve::Direct);
        }
        let mut last_heads = None;
        for geometry in self.layout.gdn_geometries() {
            if last_heads != Some(geometry.value_heads) {
                let chunk = ChunkGeometry::new(layout::GDN_CHUNK_ROWS, geometry.value_heads)?;
                if Self::solve_method(service, native, chunk)? == NativeSolve::Direct {
                    return Ok(NativeSolve::Direct);
                }
                last_heads = Some(geometry.value_heads);
            }
        }
        Ok(if last_heads.is_some() {
            NativeSolve::Factored
        } else {
            NativeSolve::Direct
        })
    }

    // Packed methods are independent of the singleton choice and are probed
    // only during cold preparation. All layers reuse the same batch geometry.
    fn packed_solves(
        &self,
        service: &Arc<ResidentService>,
        native: &crate::hip::native::PreparedSourceNative,
    ) -> Result<BTreeMap<usize, NativeSolve>> {
        let mut methods = BTreeMap::new();
        if let Some(packed) = self.layout.packed_gdn {
            for geometry in self.layout.gdn_geometries() {
                for &width in zerogravity_core::provider::cohort_widths(packed.max_width)
                    .iter()
                    .filter(|&&w| w > 1)
                {
                    let batches = geometry.value_heads * width;
                    if let std::collections::btree_map::Entry::Vacant(entry) =
                        methods.entry(batches)
                    {
                        let chunk = ChunkGeometry::cohort(
                            layout::GDN_CHUNK_ROWS,
                            geometry.value_heads,
                            width,
                        )?;
                        entry.insert(Self::solve_method(service, native, chunk)?);
                    }
                }
            }
        }
        Ok(methods)
    }

    pub(crate) async fn prepare(
        mut self,
        service: Arc<ResidentService>,
        init: &mut ResidentInitialization<'_>,
        native: Arc<crate::hip::native::PreparedSourceNative>,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Pending> {
        init.require_service(&service)?;
        native.require_live(service.client(), self.source.source_identity())?;
        let (native_host, native_device) =
            crate::hip::native::source_preparation_upper_bytes_for(self.native_policy);
        if native.host_bytes() > native_host || native.device_bytes() > native_device {
            return Err(Error::State(
                "text-execution actual native inventory exceeds its admitted upper bound".into(),
            ));
        }
        if service.source_identity() != self.source.source_identity()
            || service.client().is_capturing()
        {
            return Err(Error::State(
                "text-execution service/source/capture state differs".into(),
            ));
        }
        if self.inventory.model_device_upper_bytes > service.capacity() {
            return Err(Error::resource(
                "GPU provider memory / VRAM budget",
                "text-execution model/native/root admission",
                self.inventory.model_device_upper_bytes as u64,
                service.capacity() as u64,
            ));
        }
        init.retain_completion_owner(native.clone())?;
        let native_gemm = self.layout.plan.numerical_profile().uses_hip_native_dense();
        let chunk_solve = if native_gemm {
            native.prepare_rocblas(
                &service,
                self.stock_bbs.take(),
                self.rocblas_workspace_bytes,
                self.factored_capacity,
            )?;
            self.chunk_solve(&service, &native)?
        } else {
            NativeSolve::Direct
        };
        if native_gemm
            && self.native_policy == crate::hip::native::HipSourceNativePolicy::Gfx1151
            && self.layout.plan.numerical_profile()
                == zerogravity_core::numerics::NumericalProfile::HipRocBlasBf16MixedV2
        {
            native.prepare_root_clear(&service)?;
        }
        let packed_solves = self.packed_solves(&service, &native)?;
        let mut pending = Vec::new();
        let mut upload_scratch = if self.prefetch_weights {
            crate::resident_leases::resident_matrix::UploadScratch::prefetch(&self.source)?
        } else {
            None
        };
        for operand in self.operands.values() {
            operand.require_capability(&service)?;
            // One direct writer per complete matrix on the original prepared
            // stream. Dense windows can borrow the authenticated bytes just
            // as pitched windows can use their owned packed bytes.
            let placement = if native_gemm {
                let direct = native.source_page_actor(&service);
                if direct.is_none() && self.inventory.weight_padding_bytes != 0 {
                    return Err(Error::State(
                        "pitched weight upload requires original scoped actor".into(),
                    ));
                }
                operand.finite_upload(direct, self.weight_upload_window)
            } else {
                Default::default()
            };
            pending.push((
                operand.clone(),
                operand
                    .upload_placed(init, cancelled, placement, upload_scratch.as_mut())
                    .await?,
            ));
        }
        if let Some(scratch) = upload_scratch.take() {
            scratch.finish()?;
        }
        let page = source_page::ResidentSourcePage::allocate_observed(
            self.source.clone(),
            service.clone(),
            init,
            native.source_page_actor(&service),
        )?;
        let parameters = crate::resident_leases::source_parameters::upload_parameters(
            &self.source,
            &self.layout.parameters,
            init,
        )?;
        let slots = self
            .layout
            .slots
            .iter()
            .map(|n| init.allocate_empty(*n, BufferRole::Activation))
            .collect::<Result<Vec<_>>>()?;
        // Projection scratch is an activation producer: its original lease is
        // retained and reused in queue order, never exposed as a source tensor.
        let scratch = self
            .layout
            .scratch
            .iter()
            .enumerate()
            .map(|(i, n)| {
                init.allocate_empty(
                    *n,
                    if i == layout::PROJECT {
                        BufferRole::Activation
                    } else {
                        BufferRole::Scratch
                    },
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let mut tables = super::tables()
            .into_iter()
            .map(|mut b| {
                b.resize(layout::aligned(b.len())?, 0);
                init.upload_bytes(&b, BufferRole::ImmutableWeights)
            })
            .collect::<Result<Vec<_>>>()?;
        if self.layout.silu_lookup {
            tables.push(init.initialize_silu_table()?);
        }
        let packed = init.allocate_empty(
            layout::aligned(self.layout.region_rows * self.layout.max_columns * 2)?,
            BufferRole::Scratch,
        )?;
        let accumulation = init.allocate_empty(
            layout::aligned(self.layout.projection_scratch_words * 4)?,
            BufferRole::Scratch,
        )?;
        let flags = init.allocate_empty(
            layout::aligned(self.layout.projection_scratch_words * 4)?,
            BufferRole::Scratch,
        )?;
        let status = init.allocate_empty(layout::ALIGNMENT, BufferRole::Scratch)?;
        let zero = init.upload_zeroed(layout::ALIGNMENT, BufferRole::ImmutableWeights)?;
        let rocblas_workspace = native_gemm
            .then(|| init.allocate_empty(self.rocblas_workspace_bytes, BufferRole::Scratch))
            .transpose()?;
        let greedy = self
            .greedy_width
            .map(|width| -> Result<_> {
                let [a, b, c] =
                    crate::resident_batch_greedy::workspace_bytes(self.layout.vocabulary, width)?;
                Ok([
                    init.allocate_empty(a, BufferRole::Scratch)?,
                    init.allocate_empty(b, BufferRole::Scratch)?,
                    init.allocate_empty(c, BufferRole::Scratch)?,
                ])
            })
            .transpose()?;
        let direct = self
            .direct
            .take()
            .map(|d| -> Result<_> {
                if d.pool.is_some() {
                    return Err(Error::State(
                        "direct page pool admission not transferred".into(),
                    ));
                }
                Ok(DirectPagedWorkspace {
                    member_limit: d.member_limit,
                    table: init.allocate_empty(d.table_bytes, BufferRole::Scratch)?,
                    host: d.host,
                })
            })
            .transpose()?;
        let mut accesses = Vec::new();
        accesses.extend(
            direct
                .iter()
                .map(|d| (d.table.clone(), DeviceAccess::Write)),
        );
        accesses.extend(
            greedy
                .iter()
                .flatten()
                .cloned()
                .map(|l| (l, DeviceAccess::Write)),
        );
        accesses.extend(
            rocblas_workspace
                .iter()
                .cloned()
                .map(|l| (l, DeviceAccess::Write)),
        );
        accesses.extend(
            slots
                .iter()
                .chain(&scratch)
                .chain([&packed, &accumulation, &flags, &status, page.lease()])
                .cloned()
                .map(|l| (l, DeviceAccess::Write)),
        );
        accesses.extend(
            parameters
                .values()
                .chain(&tables)
                .chain([&zero])
                .cloned()
                .map(|l| (l, DeviceAccess::Read)),
        );
        for (operand, pending) in &pending {
            match (operand.storage(), pending) {
                (Bf16ProjectionStorage::Resident, Some(matrix)) => {
                    accesses.push((matrix.lease().clone(), DeviceAccess::Read));
                }
                (Bf16ProjectionStorage::Streamed, None) => {}
                _ => {
                    return Err(Error::State(
                        "text-execution selected weight owner differs".into(),
                    ));
                }
            }
        }
        let owned = layout::sum(accesses.iter().map(|(l, _)| l.bytes()))?;
        if owned != self.layout.preflight.owned_bytes()? {
            return Err(Error::State(
                "text-execution managed bytes differ from cold admission".into(),
            ));
        }
        let values = self
            .layout
            .plan
            .values()
            .iter()
            .zip(&self.layout.bindings)
            .map(|(v, b)| {
                Ok(DeviceBuffer::new(
                    view(&slots[b.slot], 0, b.bytes)?,
                    v.capacity_elements()?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let frame = crate::resident_leases::frame_checkpoint::ResidentFrameCheckpoint::new(
            self.source.clone(),
        )?;
        let cold = Arc::new(Cold {
            frame,
            decode_attention: crate::source_attention::rows::members::Limits::new(
                service.client(),
                self.greedy_width.unwrap_or(0),
            ),
            guarded_triangular: self.guarded_triangular,
            chunk_solve,
            packed_solves,
            retained_gdn: self.retain_packed_gdn.then(std::sync::OnceLock::new),
            source: self.source,
            layout: self.layout,
            service,
            native,
            rocblas_workspace,
            projection_order: self.projection_order,
            direct,
            greedy,
            slots,
            scratch,
            parameters,
            tables,
            operands: self.operands,
            page,
            packed,
            accumulation,
            flags,
            status,
            zero,
            values,
            accesses,
            _metadata: self.metadata,
        });
        init.retain_completion_owner(cold.clone())?;
        Ok(Pending {
            cold,
            matrices: pending,
        })
    }
}

pub(in crate::resident_program) struct Cold {
    pub(super) direct: Option<DirectPagedWorkspace>,
    pub(super) decode_attention: crate::source_attention::rows::members::Limits,
    pub(super) guarded_triangular: bool,
    pub(super) chunk_solve: NativeSolve,
    pub(super) packed_solves: BTreeMap<usize, NativeSolve>,
    // One already-priced, physically admitted full arena. The model workspace
    // serializes its consumers; each actual flight still pins the exact lease.
    pub(super) retained_gdn: Option<std::sync::OnceLock<ResidentLease>>,
    pub(super) frame: Arc<crate::resident_leases::frame_checkpoint::ResidentFrameCheckpoint>,
    pub(super) source: VerifiedTensorSource,
    pub(super) layout: Arc<layout::Layout>,
    pub(super) service: Arc<ResidentService>,
    pub(super) native: Arc<crate::hip::native::PreparedSourceNative>,
    pub(super) rocblas_workspace: Option<ResidentLease>,
    pub(super) projection_order: crate::hip::dense::ProjectionOrder,
    pub(super) greedy: Option<[ResidentLease; 3]>,
    pub(super) slots: Vec<ResidentLease>,
    pub(super) scratch: Vec<ResidentLease>,
    pub(super) parameters: BTreeMap<String, ResidentLease>,
    pub(super) tables: Vec<ResidentLease>,
    pub(super) operands: BTreeMap<String, Arc<PreparedBf16Projection>>,
    pub(super) page: Arc<source_page::ResidentSourcePage>,
    pub(super) packed: ResidentLease,
    pub(super) accumulation: ResidentLease,
    pub(super) flags: ResidentLease,
    pub(super) status: ResidentLease,
    pub(super) zero: ResidentLease,
    pub(super) values: Vec<DeviceBuffer>,
    pub(super) accesses: Vec<(ResidentLease, DeviceAccess)>,
    _metadata: WindowWorkspace,
}
impl Cold {
    pub(super) fn silu_table(&self) -> Result<cubecl::server::Handle> {
        if self.layout.silu_lookup {
            self.table(SILU_TABLE_INDEX, SILU_TABLE_BYTES)
        } else {
            self.zero_view()
        }
    }
}
pub(crate) struct Pending {
    cold: Arc<Cold>,
    matrices: Vec<(Arc<PreparedBf16Projection>, Option<PendingResidentMatrix>)>,
}
impl Pending {
    pub(super) fn bind(self) -> Result<Arc<Cold>> {
        for (p, m) in self.matrices {
            p.bind_initialized(m)?;
        }
        self.cold.native.require_live(
            self.cold.service.client(),
            self.cold.source.source_identity(),
        )?;
        Ok(self.cold)
    }
}
pub(super) fn view(
    lease: &ResidentLease,
    offset: usize,
    bytes: usize,
) -> Result<cubecl::server::Handle> {
    lease.view(offset, bytes)
}

#[cfg(feature = "hardware-abort-probe")]
impl Cold {
    pub(in crate::resident_program) fn native_probe(&self) -> crate::hip::native::FinalNativeProbe {
        self.native.final_owner_probe()
    }
}

// Layout idea: vLLM 0.33.0+rocm72, model_executor/layers/utils.py::cache_aliasing_pad_elems
// (Apache-2.0, contributors to the vLLM project). No upstream code copied.
fn gfx11_row_padding(rows: usize, columns: usize, largest: usize) -> usize {
    let row = columns * 2; // packed source size checked by Layout::derive
    if rows > 1
        && row.is_multiple_of(2048)
        && row <= source_page::PAGE_BYTES / 2
        && rows <= largest / (row + 128)
    {
        128
    } else {
        0
    }
}

fn weight_storage(weights: usize, fixed: usize, limit: usize) -> Result<Bf16ProjectionStorage> {
    let available = limit.checked_sub(fixed).ok_or_else(|| {
        Error::resource(
            "model device memory / VRAM budget",
            "text-execution fixed workspace/native/root admission",
            fixed as u64,
            limit as u64,
        )
    })?;
    if weights == 0 {
        return Err(Error::State(
            "text-execution original weight extent absent".into(),
        ));
    }
    Ok(if weights <= available {
        Bf16ProjectionStorage::Resident
    } else {
        Bf16ProjectionStorage::Streamed
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gfx11_padding_changes_weight_pitch_only_within_the_admitted_binding_limit() {
        let (rows, k, requests) = (3584, 1024, 8);
        let full = rows * (k * 2 + 128);
        assert_eq!(gfx11_row_padding(rows, k, full - 1), 0);
        assert_eq!(gfx11_row_padding(rows, 1536, usize::MAX), 0);
        assert_eq!(
            gfx11_row_padding(2, source_page::PAGE_BYTES / 4 + 1024, usize::MAX),
            0
        );
        let pitch = k + gfx11_row_padding(rows, k, full) / 2;
        let op = cubecl::hip::RocBlasGemm::bf16_strided(rows, k, requests, pitch).unwrap();
        assert_eq!(
            op.extents().unwrap(),
            [
                full,
                requests * k * 2,
                requests * rows * 2,
                cubecl::hip::ROCBLAS_WORKSPACE_BYTES
            ]
        );
        assert!(cubecl::hip::RocBlasGemm::bf16_strided(rows, k, requests, k - 1).is_err());
    }
    #[test]
    fn explicit_total_prices_context_native_and_roots_before_weight_placement() {
        use crate::hip::native::HipSourceBudget;
        const GIB: usize = 1024 * 1024 * 1024;
        let (weights, fixed) = (50 * GIB, 12 * GIB);
        assert_eq!(
            weight_storage(
                weights,
                fixed,
                HipSourceBudget::default().model_device_bytes()
            )
            .unwrap(),
            Bf16ProjectionStorage::Streamed
        );
        let exact = (weights + fixed + 4 * GIB) as u64;
        for total in [exact, 75 * GIB as u64] {
            let budget = HipSourceBudget::new(total).unwrap();
            assert_eq!(
                weight_storage(weights, fixed, budget.model_device_bytes()).unwrap(),
                Bf16ProjectionStorage::Resident
            );
            assert_eq!(budget.inventory(weights + fixed).unwrap().1 as u64, exact);
        }
        let short = HipSourceBudget::new(exact - 1).unwrap();
        assert_eq!(
            weight_storage(weights, fixed, short.model_device_bytes()).unwrap(),
            Bf16ProjectionStorage::Streamed
        );
        let floor = HipSourceBudget::new((fixed + 4 * GIB - 1) as u64).unwrap();
        assert!(weight_storage(weights, fixed, floor.model_device_bytes()).is_err());
    }
    #[test]
    fn storage_selection_preserves_actual_caps_and_never_omits_fixed_owners() {
        assert_eq!(
            weight_storage(8, 16, 24).unwrap(),
            Bf16ProjectionStorage::Resident
        );
        assert_eq!(
            weight_storage(9, 16, 24).unwrap(),
            Bf16ProjectionStorage::Streamed
        );
        assert_eq!(
            weight_storage(usize::MAX, 24, 24).unwrap(),
            Bf16ProjectionStorage::Streamed
        );
        assert!(weight_storage(1, 25, 24).is_err());
        assert!(weight_storage(0, 0, 24).is_err());
    }
}
