//! Call-free preparation for ordinary parameterized GDN execution.
//! The caller still owns admitted buffers, ordering, completion and publication.
use super::*;
use cubecl_runtime::kernel::BufferIOAttr;
use std::{collections::BTreeMap, fmt, sync::Arc};
use zerogravity_core::accelerator::program::SourceConvGeometry;

const PREFILL_ROWS: usize = 64;
const GDN_HEADS: usize = 16;
const GDN_HEAD_WIDTH: usize = 128;

/// Closed mathematical geometry implemented by the retained parameterized source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GdnRuntimeKernelGeometry {
    qkv_channels: usize,
    z_channels: usize,
    coefficient_channels: usize,
    convolution_kernel: usize,
    heads: usize,
    head_width: usize,
    chunk_rows: usize,
    cache_slots: usize,
}
impl GdnRuntimeKernelGeometry {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        qkv_channels: usize,
        z_channels: usize,
        coefficient_channels: usize,
        convolution_kernel: usize,
        heads: usize,
        head_width: usize,
        chunk_rows: usize,
        cache_slots: usize,
    ) -> Result<Self> {
        let geometry = Self {
            qkv_channels,
            z_channels,
            coefficient_channels,
            convolution_kernel,
            heads,
            head_width,
            chunk_rows,
            cache_slots,
        };
        if geometry.qkv_channels != 6144
            || geometry.z_channels != 2048
            || geometry.coefficient_channels != 32
            || geometry.convolution_kernel != 4
            || geometry.heads != GDN_HEADS
            || geometry.head_width != GDN_HEAD_WIDTH
            || geometry.chunk_rows != PREFILL_ROWS
            || geometry.cache_slots != CACHE_SLOTS
        {
            return Err(Error::Unsupported(
                "parameterized GDN runtime kernel geometry".into(),
            ));
        }
        Ok(geometry)
    }

    pub fn qkv_channels(self) -> usize {
        self.qkv_channels
    }
    pub fn z_channels(self) -> usize {
        self.z_channels
    }
    pub fn coefficient_channels(self) -> usize {
        self.coefficient_channels
    }
    pub fn convolution_kernel(self) -> usize {
        self.convolution_kernel
    }
    pub fn heads(self) -> usize {
        self.heads
    }
    pub fn head_width(self) -> usize {
        self.head_width
    }
    pub fn chunk_rows(self) -> usize {
        self.chunk_rows
    }
    pub fn cache_slots(self) -> usize {
        self.cache_slots
    }

    fn conv(self) -> SourceConvGeometry {
        SourceConvGeometry {
            qkv_channels: self.qkv_channels,
            z_channels: self.z_channels,
            coefficient_channels: self.coefficient_channels,
            kernel: self.convolution_kernel,
        }
    }
}

/// Explicit source-family configuration for ordinary calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GdnRuntimeConfig {
    kernels: GdnKernelConfig,
    geometry: GdnRuntimeKernelGeometry,
}
impl GdnRuntimeConfig {
    pub fn new(kernels: GdnKernelConfig, geometry: GdnRuntimeKernelGeometry) -> Self {
        Self { kernels, geometry }
    }
    pub fn kernels(self) -> GdnKernelConfig {
        self.kernels
    }
    pub fn geometry(self) -> GdnRuntimeKernelGeometry {
        self.geometry
    }
}

/// One explicitly selected state slot in the retained five-slot arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GdnRuntimeCacheSlot(u8);
impl GdnRuntimeCacheSlot {
    pub fn new(index: usize) -> Result<Self> {
        if !(1..CACHE_SLOTS).contains(&index) {
            return Err(Error::Unsupported(
                "parameterized GDN runtime non-null cache slot".into(),
            ));
        }
        Ok(Self(index as u8))
    }
    pub fn index(self) -> usize {
        self.0 as usize
    }
    pub fn convolution_offset(self) -> usize {
        self.index() * CACHE_SLOT_BYTES
    }
    pub fn recurrent_offset(self) -> usize {
        self.convolution_offset() + CONV_STATE_BYTES
    }

    /// Canonical little-endian control table for every retained non-null cache
    /// slot. This is workspace geometry only; it grants no state/root authority.
    pub const NON_NULL_CONTROL_TABLE: [u8; (CACHE_SLOTS - 1) * 4] = {
        let mut table = [0_u8; (CACHE_SLOTS - 1) * 4];
        let mut slot = 1;
        while slot < CACHE_SLOTS {
            let word = (slot as i32).to_le_bytes();
            let mut byte = 0;
            while byte < 4 {
                table[(slot - 1) * 4 + byte] = word[byte];
                byte += 1;
            }
            slot += 1;
        }
        table
    };
    pub fn non_null_control_table() -> &'static [u8] {
        &Self::NON_NULL_CONTROL_TABLE
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GdnRuntimeMode {
    Prefill,
    CachedDecode,
}

/// Call-free causal geometry. `frontier` is the number of prior tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GdnRuntimeGeometry {
    mode: GdnRuntimeMode,
    frontier: usize,
    rows: usize,
    lanes: usize,
    has_initial: bool,
}
impl GdnRuntimeGeometry {
    fn prefill(frontier: usize, rows: usize, has_initial: bool) -> Result<Self> {
        if !(1..=PREFILL_ROWS).contains(&rows)
            || has_initial != (frontier != 0)
            || frontier.checked_add(rows).is_none()
        {
            return Err(Error::Unsupported(
                "parameterized GDN runtime prefill geometry/state".into(),
            ));
        }
        Ok(Self {
            mode: GdnRuntimeMode::Prefill,
            frontier,
            rows,
            lanes: 1,
            has_initial,
        })
    }

    fn prefill_cohort(
        frontier: usize,
        rows: usize,
        lanes: usize,
        has_initial: bool,
    ) -> Result<Self> {
        if !(1..=PREFILL_ROWS).contains(&rows)
            || !matches!(lanes, 4 | 8)
            || has_initial != (frontier != 0)
            || frontier.checked_add(rows).is_none()
        {
            return Err(Error::Unsupported(
                "parameterized GDN runtime prefill cohort geometry/state".into(),
            ));
        }
        Ok(Self {
            mode: GdnRuntimeMode::Prefill,
            frontier,
            rows,
            lanes,
            has_initial,
        })
    }

    fn cached(frontier: usize) -> Result<Self> {
        if frontier == 0 || frontier.checked_add(1).is_none() {
            return Err(Error::Unsupported(
                "parameterized GDN runtime cached frontier".into(),
            ));
        }
        Ok(Self {
            mode: GdnRuntimeMode::CachedDecode,
            frontier,
            rows: 1,
            lanes: 1,
            has_initial: true,
        })
    }

    pub fn mode(self) -> GdnRuntimeMode {
        self.mode
    }
    pub fn frontier(self) -> usize {
        self.frontier
    }
    pub fn rows(self) -> usize {
        self.rows
    }
    pub fn lanes(self) -> usize {
        self.lanes
    }
    pub fn has_initial(self) -> bool {
        self.has_initial
    }
    pub fn resulting_frontier(self) -> usize {
        self.frontier + self.rows
    }
    fn phase(self) -> GdnPhase {
        match self.mode {
            GdnRuntimeMode::Prefill if self.lanes == 1 => GdnPhase::TextPrefill(self.rows),
            GdnRuntimeMode::Prefill => GdnPhase::TextPrefillCohort {
                rows: self.rows,
                lanes: self.lanes,
            },
            GdnRuntimeMode::CachedDecode => GdnPhase::CachedDecode,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GdnRuntimeBuffer {
    PackedQkvz,
    PackedBa,
    AContiguous,
    BContiguous,
    ZCompact,
    ConvWeights,
    ALog,
    DtBias,
    GatedGamma,
    CacheArena,
    CacheIndices,
    HasInitial,
    QueryStarts,
    ConvBatch,
    ConvChunkOffsets,
    ChunkIndices,
    ChunkOffsets,
    ConvOutput,
    Q,
    K,
    V,
    GRaw,
    Beta,
    GCumulative,
    Kkt,
    Inverse,
    W,
    U,
    HChunks,
    InitialState,
    FinalState,
    VNew,
    Core,
    Gated,
    Rstd,
}
impl From<GdnBuffer> for GdnRuntimeBuffer {
    fn from(value: GdnBuffer) -> Self {
        use GdnBuffer::*;
        match value {
            PackedQkvz => Self::PackedQkvz,
            PackedBa => Self::PackedBa,
            AContiguous => Self::AContiguous,
            BContiguous => Self::BContiguous,
            ZCompact => Self::ZCompact,
            ConvWeights => Self::ConvWeights,
            ALog => Self::ALog,
            DtBias => Self::DtBias,
            GatedGamma => Self::GatedGamma,
            CacheArena => Self::CacheArena,
            CacheIndices => Self::CacheIndices,
            HasInitial => Self::HasInitial,
            QueryStarts => Self::QueryStarts,
            ConvBatch => Self::ConvBatch,
            ConvChunkOffsets => Self::ConvChunkOffsets,
            ChunkIndices => Self::ChunkIndices,
            ChunkOffsets => Self::ChunkOffsets,
            ConvOutput => Self::ConvOutput,
            Q => Self::Q,
            K => Self::K,
            V => Self::V,
            GRaw => Self::GRaw,
            Beta => Self::Beta,
            GCumulative => Self::GCumulative,
            Kkt => Self::Kkt,
            Inverse => Self::Inverse,
            W => Self::W,
            U => Self::U,
            HChunks => Self::HChunks,
            InitialState => Self::InitialState,
            FinalState => Self::FinalState,
            VNew => Self::VNew,
            Core => Self::Core,
            Gated => Self::Gated,
            Rstd => Self::Rstd,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GdnRuntimeBufferOwnership {
    InputOutput,
    Parameters,
    CacheState,
    RecurrentState,
    Control,
    Scratch,
}
fn ownership(role: GdnBuffer) -> GdnRuntimeBufferOwnership {
    use GdnBuffer::*;
    match role {
        PackedQkvz | PackedBa | ConvOutput | ZCompact | Gated | Rstd => {
            GdnRuntimeBufferOwnership::InputOutput
        }
        ConvWeights | ALog | DtBias | GatedGamma => GdnRuntimeBufferOwnership::Parameters,
        CacheArena => GdnRuntimeBufferOwnership::CacheState,
        InitialState | FinalState => GdnRuntimeBufferOwnership::RecurrentState,
        CacheIndices | HasInitial | QueryStarts | ConvBatch | ConvChunkOffsets | ChunkIndices
        | ChunkOffsets => GdnRuntimeBufferOwnership::Control,
        _ => GdnRuntimeBufferOwnership::Scratch,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GdnRuntimeBufferLayout {
    role: GdnRuntimeBuffer,
    bytes: usize,
    ownership: GdnRuntimeBufferOwnership,
}
impl GdnRuntimeBufferLayout {
    pub fn role(self) -> GdnRuntimeBuffer {
        self.role
    }
    pub fn bytes(self) -> usize {
        self.bytes
    }
    pub fn ownership(self) -> GdnRuntimeBufferOwnership {
        self.ownership
    }
}

/// Maximum-64-row layout for one lane width. The single-lane layout also covers cached decode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GdnRuntimeWorkspaceLayout {
    config: GdnRuntimeConfig,
    lanes: usize,
    buffers: Vec<GdnRuntimeBufferLayout>,
}
impl GdnRuntimeWorkspaceLayout {
    pub fn new(config: GdnRuntimeConfig) -> Result<Self> {
        Self::build(config, GdnPhase::TextPrefill(PREFILL_ROWS), true)
    }

    pub(crate) fn new_prefill_cohort(config: GdnRuntimeConfig, lanes: usize) -> Result<Self> {
        if !matches!(lanes, 4 | 8) {
            return Err(Error::Unsupported(
                "parameterized GDN runtime cohort width".into(),
            ));
        }
        Self::build(
            config,
            GdnPhase::TextPrefillCohort {
                rows: PREFILL_ROWS,
                lanes,
            },
            false,
        )
    }

    fn build(config: GdnRuntimeConfig, phase: GdnPhase, include_cached: bool) -> Result<Self> {
        let mut roles = BTreeMap::new();
        for &stage in phase.stages() {
            let spec = build_stage_spec(config, phase, stage)?;
            for binding in spec.bindings {
                roles
                    .entry(binding.role)
                    .and_modify(|bytes: &mut usize| {
                        *bytes = (*bytes).max(binding.role.bytes(phase))
                    })
                    .or_insert_with(|| binding.role.bytes(phase));
            }
        }
        if include_cached {
            for &stage in GdnPhase::CachedDecode.stages() {
                let spec = build_stage_spec(config, GdnPhase::CachedDecode, stage)?;
                for binding in spec.bindings {
                    roles
                        .entry(binding.role)
                        .and_modify(|bytes: &mut usize| {
                            *bytes = (*bytes).max(binding.role.bytes(GdnPhase::CachedDecode));
                        })
                        .or_insert_with(|| binding.role.bytes(GdnPhase::CachedDecode));
                }
            }
        }
        // Copy-only source/destination/control extents are executable inventory.
        for role in [
            GdnBuffer::PackedBa,
            GdnBuffer::AContiguous,
            GdnBuffer::BContiguous,
            GdnBuffer::ZCompact,
            GdnBuffer::InitialState,
            GdnBuffer::FinalState,
            GdnBuffer::Inverse,
            GdnBuffer::CacheArena,
            GdnBuffer::CacheIndices,
            GdnBuffer::HasInitial,
            GdnBuffer::QueryStarts,
            GdnBuffer::ConvBatch,
            GdnBuffer::ConvChunkOffsets,
            GdnBuffer::ChunkIndices,
            GdnBuffer::ChunkOffsets,
        ] {
            roles
                .entry(role)
                .and_modify(|bytes: &mut usize| *bytes = (*bytes).max(role.bytes(phase)))
                .or_insert_with(|| role.bytes(phase));
        }
        if include_cached {
            roles
                .entry(GdnBuffer::CacheIndices)
                .and_modify(|bytes: &mut usize| *bytes = (*bytes).max(4 * 4));
        }
        let buffers = roles
            .into_iter()
            .map(|(role, bytes)| GdnRuntimeBufferLayout {
                role: role.into(),
                bytes,
                ownership: ownership(role),
            })
            .collect::<Vec<_>>();
        let result = Self {
            config,
            lanes: phase.sequences(),
            buffers,
        };
        let expected_slots = if include_cached {
            CACHE_SLOTS
        } else {
            phase.sequences() + 1
        };
        if result.bytes(GdnRuntimeBuffer::CacheArena) != Some(expected_slots * CACHE_SLOT_BYTES)
            || (include_cached && result.config.geometry.cache_slots() != CACHE_SLOTS)
        {
            return Err(Error::State(
                "parameterized GDN runtime cache workspace".into(),
            ));
        }
        Ok(result)
    }

    pub fn config(&self) -> GdnRuntimeConfig {
        self.config
    }
    pub fn buffers(&self) -> &[GdnRuntimeBufferLayout] {
        &self.buffers
    }
    pub fn bytes(&self, role: GdnRuntimeBuffer) -> Option<usize> {
        self.buffers
            .iter()
            .find(|entry| entry.role == role)
            .map(|entry| entry.bytes)
    }
    pub fn cache_slots(&self) -> usize {
        self.bytes(GdnRuntimeBuffer::CacheArena)
            .map_or(0, |bytes| bytes / CACHE_SLOT_BYTES)
    }
    pub fn cache_slot_bytes(&self) -> usize {
        CACHE_SLOT_BYTES
    }
    /// Immutable workspace control bytes that may be uploaded once with the
    /// retained workspace and reused by every compatible invocation.
    ///
    /// This is a runtime-level contract rather than backend/model policy:
    /// consumers still validate each request-local control against this data.
    pub fn retained_control_bytes(&self, role: GdnRuntimeBuffer) -> Option<&'static [u8]> {
        match role {
            GdnRuntimeBuffer::CacheIndices => Some(GdnRuntimeCacheSlot::non_null_control_table()),
            _ => None,
        }
    }

    fn require_spec(&self, spec: &LaunchSpec) -> Result<()> {
        for binding in &spec.bindings {
            let available = self
                .bytes(binding.role.into())
                .ok_or_else(|| Error::State("parameterized GDN runtime workspace role".into()))?;
            if binding
                .offset
                .checked_add(binding.physical_bytes)
                .is_none_or(|end| end > available)
            {
                return Err(Error::State(
                    "parameterized GDN runtime workspace binding extent".into(),
                ));
            }
        }
        Ok(())
    }
}

fn bounded_stage_abi_bindings(
    phase: GdnPhase,
    workspace: &GdnRuntimeWorkspaceLayout,
    logical: &[GdnRuntimeBinding],
) -> Result<Vec<GdnRuntimeBinding>> {
    if !phase.is_text_prefill() {
        return Ok(logical.to_vec());
    }
    logical
        .iter()
        .map(|binding| {
            let available = workspace
                .bytes(binding.role)
                .ok_or_else(|| Error::State("parameterized GDN bounded ABI role absent".into()))?;
            let bytes = available.checked_sub(binding.offset).ok_or_else(|| {
                Error::State("parameterized GDN bounded ABI offset exceeds workspace".into())
            })?;
            if bytes < binding.bytes || bytes == 0 {
                return Err(Error::State(
                    "parameterized GDN bounded ABI narrows logical binding".into(),
                ));
            }
            Ok(GdnRuntimeBinding { bytes, ..*binding })
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GdnRuntimeStageKind {
    Conv,
    Prep,
    Cumsum,
    Kkt,
    Solve,
    Recompute,
    State,
    Output,
    Gated,
    Decode,
}
impl From<GdnStage> for GdnRuntimeStageKind {
    fn from(value: GdnStage) -> Self {
        match value {
            GdnStage::Conv => Self::Conv,
            GdnStage::Prep => Self::Prep,
            GdnStage::Cumsum => Self::Cumsum,
            GdnStage::Kkt => Self::Kkt,
            GdnStage::Solve => Self::Solve,
            GdnStage::Recompute => Self::Recompute,
            GdnStage::H => Self::State,
            GdnStage::Output => Self::Output,
            GdnStage::Gated => Self::Gated,
            GdnStage::Decode => Self::Decode,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GdnRuntimeAccess {
    ReadOnly,
    WriteOnly,
    ReadWrite,
    Dead,
}
impl From<BufferIOAttr> for GdnRuntimeAccess {
    fn from(value: BufferIOAttr) -> Self {
        match value {
            BufferIOAttr::ReadOnly => Self::ReadOnly,
            BufferIOAttr::WriteOnly => Self::WriteOnly,
            BufferIOAttr::ReadWrite => Self::ReadWrite,
            BufferIOAttr::Dead => Self::Dead,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GdnRuntimeBinding {
    role: GdnRuntimeBuffer,
    offset: usize,
    bytes: usize,
    access: GdnRuntimeAccess,
}
impl GdnRuntimeBinding {
    pub fn role(self) -> GdnRuntimeBuffer {
        self.role
    }
    pub fn offset(self) -> usize {
        self.offset
    }
    pub fn bytes(self) -> usize {
        self.bytes
    }
    pub fn access(self) -> GdnRuntimeAccess {
        self.access
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GdnRuntimeScalarType {
    U32,
    U64,
    F32Bits,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GdnRuntimeScalarField {
    ty: GdnRuntimeScalarType,
    offset: usize,
}
impl GdnRuntimeScalarField {
    pub fn ty(self) -> GdnRuntimeScalarType {
        self.ty
    }
    pub fn offset(self) -> usize {
        self.offset
    }
}

/// Exact selected source, ABI and launch geometry for one stage.
#[derive(Clone, PartialEq, Eq)]
pub struct GdnRuntimeStageIdentity {
    config: GdnRuntimeConfig,
    geometry: GdnRuntimeGeometry,
    kind: GdnRuntimeStageKind,
    entry: &'static str,
    source: &'static str,
    threads: u32,
    shared_bytes: usize,
    grid: [u32; 3],
    bindings: Vec<GdnRuntimeBinding>,
    scalar_fields: Vec<GdnRuntimeScalarField>,
    scalar_words: Vec<u64>,
}
impl fmt::Debug for GdnRuntimeStageIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GdnRuntimeStageIdentity")
            .field("config", &self.config)
            .field("geometry", &self.geometry)
            .field("kind", &self.kind)
            .field("entry", &self.entry)
            .field("source_bytes", &self.source.len())
            .field("threads", &self.threads)
            .field("shared_bytes", &self.shared_bytes)
            .field("grid", &self.grid)
            .field("bindings", &self.bindings)
            .field("scalar_fields", &self.scalar_fields)
            .field("scalar_words", &self.scalar_words)
            .finish()
    }
}
impl GdnRuntimeStageIdentity {
    pub fn config(&self) -> GdnRuntimeConfig {
        self.config
    }
    pub fn geometry(&self) -> GdnRuntimeGeometry {
        self.geometry
    }
    pub fn kind(&self) -> GdnRuntimeStageKind {
        self.kind
    }
    pub fn entry(&self) -> &'static str {
        self.entry
    }
    pub fn source(&self) -> &'static str {
        self.source
    }
    pub fn threads(&self) -> u32 {
        self.threads
    }
    pub fn shared_bytes(&self) -> usize {
        self.shared_bytes
    }
    pub fn grid(&self) -> [u32; 3] {
        self.grid
    }
    pub fn bindings(&self) -> &[GdnRuntimeBinding] {
        &self.bindings
    }
    pub fn scalar_fields(&self) -> &[GdnRuntimeScalarField] {
        &self.scalar_fields
    }
    pub fn scalar_words(&self) -> &[u64] {
        &self.scalar_words
    }
}

#[derive(Clone)]
pub struct GdnRuntimeStage {
    identity: GdnRuntimeStageIdentity,
    pub(super) spec: LaunchSpec,
    abi_bindings: Vec<GdnRuntimeBinding>,
}
impl GdnRuntimeStage {
    pub fn identity(&self) -> &GdnRuntimeStageIdentity {
        &self.identity
    }
}
impl fmt::Debug for GdnRuntimeStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.identity.fmt(f)
    }
}

/// One ordered operation in the complete executable schedule.
#[cfg(any(test, feature = "cuda-cublas"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum GdnRuntimePartition {
    Convolution,
    Recurrent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GdnRuntimeScheduleKind {
    PackA,
    PackB,
    PackZ,
    CopyQkvPrefix,
    Conv,
    Prep,
    Cumsum,
    Kkt,
    ZeroInverse,
    Solve,
    Recompute,
    ZeroInitialState,
    GatherInitialState,
    State,
    ScatterFinalState,
    Output,
    Gated,
    Decode,
}
impl From<GdnRuntimeStageKind> for GdnRuntimeScheduleKind {
    fn from(value: GdnRuntimeStageKind) -> Self {
        match value {
            GdnRuntimeStageKind::Conv => Self::Conv,
            GdnRuntimeStageKind::Prep => Self::Prep,
            GdnRuntimeStageKind::Cumsum => Self::Cumsum,
            GdnRuntimeStageKind::Kkt => Self::Kkt,
            GdnRuntimeStageKind::Solve => Self::Solve,
            GdnRuntimeStageKind::Recompute => Self::Recompute,
            GdnRuntimeStageKind::State => Self::State,
            GdnRuntimeStageKind::Output => Self::Output,
            GdnRuntimeStageKind::Gated => Self::Gated,
            GdnRuntimeStageKind::Decode => Self::Decode,
        }
    }
}

#[derive(Clone)]
enum GdnRuntimeScheduleSource {
    Static(&'static str),
    Owned(Arc<str>),
}
impl GdnRuntimeScheduleSource {
    fn as_str(&self) -> &str {
        match self {
            Self::Static(source) => source,
            Self::Owned(source) => source,
        }
    }
}

/// Public schedule identity; executable binding remains crate-private.
#[derive(Clone)]
pub struct GdnRuntimeScheduleStep {
    kind: GdnRuntimeScheduleKind,
    entry: &'static str,
    source: GdnRuntimeScheduleSource,
    threads: u32,
    shared_bytes: usize,
    grid: [u32; 3],
    // Logical bindings stay exact in `bindings`; this separate physical ABI may
    // retain a wider admitted workspace view so one compiled kernel serves
    // multiple active row counts without changing arithmetic or launch grids.
    abi_bindings: Vec<GdnRuntimeBinding>,
    bindings: Vec<GdnRuntimeBinding>,
    _kernel: crate::cuda::kernel::PinnedKernel,
}
impl GdnRuntimeScheduleStep {
    pub fn kind(&self) -> GdnRuntimeScheduleKind {
        self.kind
    }
    pub fn entry(&self) -> &'static str {
        self.entry
    }
    pub fn source(&self) -> &str {
        self.source.as_str()
    }
    pub fn threads(&self) -> u32 {
        self.threads
    }
    pub fn shared_bytes(&self) -> usize {
        self.shared_bytes
    }
    pub fn grid(&self) -> [u32; 3] {
        self.grid
    }
    pub fn bindings(&self) -> &[GdnRuntimeBinding] {
        &self.bindings
    }

    /// Caller must retain admitted leases and its physical flight through
    /// completion or quarantine. This grants no completion/publication right.
    #[cfg(feature = "cuda-cublas")]
    pub(crate) fn prepare_launch(
        &self,
        client: &cubecl::client::Client,
        handles: Vec<cubecl::server::Handle>,
    ) -> Result<GdnRuntimeLaunch> {
        Ok(GdnRuntimeLaunch {
            launch: self._kernel.prepare(client, self.grid, handles)?,
        })
    }
}
impl fmt::Debug for GdnRuntimeScheduleStep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GdnRuntimeScheduleStep")
            .field("kind", &self.kind)
            .field("entry", &self.entry)
            .field("source_bytes", &self.source.as_str().len())
            .field("threads", &self.threads)
            .field("shared_bytes", &self.shared_bytes)
            .field("grid", &self.grid)
            .field("bindings", &self.bindings)
            .finish()
    }
}

/// Bound low-level launch. It cannot complete or publish caller state.
#[cfg(feature = "cuda-cublas")]
#[derive(Clone)]
pub(crate) struct GdnRuntimeLaunch {
    launch: crate::cuda::kernel::PreparedPinnedLaunch,
}
#[cfg(feature = "cuda-cublas")]
impl GdnRuntimeLaunch {
    #[allow(dead_code)]
    pub(crate) fn launch(&self) -> Result<()> {
        self.launch.launch()
    }
}

/// Ordered launches retained by, and executable only under, the caller's flight.
#[cfg(feature = "cuda-cublas")]
#[derive(Clone)]
pub(crate) struct GdnRuntimeLaunchSchedule {
    launches: Vec<GdnRuntimeLaunch>,
}
#[cfg(feature = "cuda-cublas")]
impl GdnRuntimeLaunchSchedule {
    pub(crate) fn launch(&self) -> Result<usize> {
        for launch in &self.launches {
            launch.launch()?;
        }
        Ok(self.launches.len())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GdnRuntimeControl {
    role: GdnRuntimeBuffer,
    bytes: Vec<u8>,
    #[cfg(any(test, feature = "cuda-cublas"))]
    partitions: [bool; 2],
}
impl GdnRuntimeControl {
    pub fn role(&self) -> GdnRuntimeBuffer {
        self.role
    }
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    /// Byte offset of this exact control within an immutable retained workspace
    /// table. Returning the offset (rather than a boolean) keeps reuse correct
    /// for consumers that bind a single cache slot instead of the whole table.
    pub fn retained_offset(&self, workspace: &GdnRuntimeWorkspaceLayout) -> Option<usize> {
        let table = workspace.retained_control_bytes(self.role)?;
        if self.bytes.is_empty() || table.len() < self.bytes.len() {
            return None;
        }
        (0..=table.len() - self.bytes.len())
            .step_by(self.bytes.len())
            .find(|&offset| table[offset..offset + self.bytes.len()] == self.bytes)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GdnRuntimeStateKind {
    Convolution,
    RecurrentInitial,
    RecurrentFinal,
    RecurrentCache,
}

/// Exact state role and suballocation. Different roles require different owners.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GdnRuntimeStateView {
    role: GdnRuntimeBuffer,
    offset: usize,
    bytes: usize,
    kind: GdnRuntimeStateKind,
}
impl GdnRuntimeStateView {
    pub fn role(self) -> GdnRuntimeBuffer {
        self.role
    }
    pub fn offset(self) -> usize {
        self.offset
    }
    pub fn bytes(self) -> usize {
        self.bytes
    }
    pub fn kind(self) -> GdnRuntimeStateKind {
        self.kind
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnRuntimeInitialState {
    Zero {
        destination: GdnRuntimeStateView,
    },
    Copy {
        source: GdnRuntimeStateView,
        destination: GdnRuntimeStateView,
    },
    InPlace {
        state: GdnRuntimeStateView,
    },
    StridedCopy {
        source: GdnRuntimeStateView,
        source_stride_bytes: usize,
        destination: GdnRuntimeStateView,
        lanes: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnRuntimeFinalState {
    Scatter {
        source: GdnRuntimeStateView,
        destination: GdnRuntimeStateView,
    },
    InPlace {
        state: GdnRuntimeStateView,
    },
    StridedScatter {
        source: GdnRuntimeStateView,
        destination: GdnRuntimeStateView,
        destination_stride_bytes: usize,
        lanes: usize,
    },
}

/// Prepared source/ABI/geometry for one 1..=64-row chunk or cached token.
#[derive(Clone, Debug)]
pub struct GdnRuntimePlan {
    config: GdnRuntimeConfig,
    slot: GdnRuntimeCacheSlot,
    geometry: GdnRuntimeGeometry,
    workspace: Arc<GdnRuntimeWorkspaceLayout>,
    controls: Vec<GdnRuntimeControl>,
    stages: Vec<GdnRuntimeStage>,
    schedule: Vec<GdnRuntimeScheduleStep>,
    initial_state: GdnRuntimeInitialState,
    final_state: GdnRuntimeFinalState,
}
impl GdnRuntimePlan {
    pub fn prefill_chunk(
        config: GdnRuntimeConfig,
        slot: GdnRuntimeCacheSlot,
        frontier: usize,
        rows: usize,
        has_initial: bool,
    ) -> Result<Self> {
        let workspace = Arc::new(GdnRuntimeWorkspaceLayout::new(config)?);
        Self::prefill_with_workspace(config, slot, frontier, rows, has_initial, workspace)
    }

    pub(crate) fn prefill_cohort(
        config: GdnRuntimeConfig,
        frontier: usize,
        rows: usize,
        lanes: usize,
        has_initial: bool,
        workspace: Arc<GdnRuntimeWorkspaceLayout>,
    ) -> Result<Self> {
        let geometry = GdnRuntimeGeometry::prefill_cohort(frontier, rows, lanes, has_initial)?;
        Self::prepare(config, GdnRuntimeCacheSlot::new(1)?, geometry, workspace)
    }

    pub fn cached_decode(
        config: GdnRuntimeConfig,
        slot: GdnRuntimeCacheSlot,
        frontier: usize,
    ) -> Result<Self> {
        let workspace = Arc::new(GdnRuntimeWorkspaceLayout::new(config)?);
        Self::cached_with_workspace(config, slot, frontier, workspace)
    }

    pub(crate) fn prefill_with_workspace(
        config: GdnRuntimeConfig,
        slot: GdnRuntimeCacheSlot,
        frontier: usize,
        rows: usize,
        has_initial: bool,
        workspace: Arc<GdnRuntimeWorkspaceLayout>,
    ) -> Result<Self> {
        let geometry = GdnRuntimeGeometry::prefill(frontier, rows, has_initial)?;
        Self::prepare(config, slot, geometry, workspace)
    }

    pub(crate) fn cached_with_workspace(
        config: GdnRuntimeConfig,
        slot: GdnRuntimeCacheSlot,
        frontier: usize,
        workspace: Arc<GdnRuntimeWorkspaceLayout>,
    ) -> Result<Self> {
        let geometry = GdnRuntimeGeometry::cached(frontier)?;
        Self::prepare(config, slot, geometry, workspace)
    }

    fn prepare(
        config: GdnRuntimeConfig,
        slot: GdnRuntimeCacheSlot,
        geometry: GdnRuntimeGeometry,
        workspace: Arc<GdnRuntimeWorkspaceLayout>,
    ) -> Result<Self> {
        if workspace.config() != config || workspace.lanes != geometry.lanes {
            return Err(Error::State(
                "parameterized GDN runtime workspace configuration or lane width".into(),
            ));
        }
        let phase = geometry.phase();
        let controls = runtime_controls(phase, slot, geometry.has_initial)?;
        for control in &controls {
            if workspace
                .bytes(control.role)
                .is_none_or(|available| control.bytes.len() > available)
            {
                return Err(Error::State(
                    "parameterized GDN runtime control workspace extent".into(),
                ));
            }
        }
        let mut stages = Vec::with_capacity(phase.stages().len());
        for &stage in phase.stages() {
            let (mut spec, asset, scalars) = build_stage(config, phase, stage)?;
            workspace.require_spec(&spec)?;
            let scalar_fields = scalars
                .schema()
                .fields_with_offsets()
                .map(|(ty, offset)| GdnRuntimeScalarField {
                    ty: match ty {
                        crate::cuda::kernel::StaticScalarType::U32 => GdnRuntimeScalarType::U32,
                        crate::cuda::kernel::StaticScalarType::U64 => GdnRuntimeScalarType::U64,
                        crate::cuda::kernel::StaticScalarType::F32Bits => {
                            GdnRuntimeScalarType::F32Bits
                        }
                    },
                    offset,
                })
                .collect();
            let bindings = spec
                .bindings
                .iter()
                .map(|binding| GdnRuntimeBinding {
                    role: binding.role.into(),
                    offset: binding.offset,
                    bytes: binding.physical_bytes,
                    access: binding.io.into(),
                })
                .collect::<Vec<_>>();
            let abi_bindings = bounded_stage_abi_bindings(phase, &workspace, &bindings)?;
            if geometry.mode == GdnRuntimeMode::Prefill {
                spec.kernel = crate::cuda::kernel::PinnedKernel::new_with_static_scalars(
                    asset.entry,
                    Arc::from(asset.source),
                    asset.threads,
                    abi_bindings
                        .iter()
                        .zip(&spec.bindings)
                        .map(|(abi, logical)| (abi.bytes, logical.io))
                        .collect::<Vec<_>>()
                        .into(),
                    scalars,
                )?;
            }
            stages.push(GdnRuntimeStage {
                identity: GdnRuntimeStageIdentity {
                    config,
                    geometry,
                    kind: stage.into(),
                    entry: asset.entry,
                    source: asset.source,
                    threads: asset.threads,
                    shared_bytes: asset.shared as usize,
                    grid: asset.grid,
                    bindings,
                    scalar_fields,
                    scalar_words: scalars.words().to_vec(),
                },
                spec,
                abi_bindings,
            });
        }
        let initial_state = runtime_initial_state(slot, geometry);
        let final_state = runtime_final_state(slot, geometry);
        let schedule = build_schedule(phase, geometry, slot, &stages, &workspace)?;
        let result = Self {
            config,
            slot,
            geometry,
            workspace,
            controls,
            stages,
            schedule,
            initial_state,
            final_state,
        };
        result.require_schedule()?;
        #[cfg(any(test, feature = "cuda-cublas"))]
        let result = {
            let mut result = result;
            if result.geometry.mode == GdnRuntimeMode::Prefill {
                let split = result.partition_split()?;
                for (partition, steps) in [&result.schedule[..split], &result.schedule[split..]]
                    .into_iter()
                    .enumerate()
                {
                    for control in &mut result.controls {
                        control.partitions[partition] = steps
                            .iter()
                            .flat_map(|step| &step.abi_bindings)
                            .any(|binding| binding.role == control.role);
                    }
                }
            }
            result
        };
        Ok(result)
    }

    pub fn config(&self) -> GdnRuntimeConfig {
        self.config
    }
    pub fn slot(&self) -> GdnRuntimeCacheSlot {
        self.slot
    }
    pub fn geometry(&self) -> GdnRuntimeGeometry {
        self.geometry
    }
    pub fn workspace(&self) -> &GdnRuntimeWorkspaceLayout {
        &self.workspace
    }
    pub fn controls(&self) -> &[GdnRuntimeControl] {
        &self.controls
    }
    /// Prefill writes only bound controls; decode retains its full control set.
    #[cfg(any(test, feature = "cuda-cublas"))]
    pub(crate) fn partition_controls(
        &self,
        partition: GdnRuntimePartition,
    ) -> impl Iterator<Item = &GdnRuntimeControl> {
        self.controls
            .iter()
            .filter(move |control| control.partitions[partition as usize])
    }
    pub fn stages(&self) -> &[GdnRuntimeStage] {
        &self.stages
    }
    pub fn stage(&self, kind: GdnRuntimeStageKind) -> Option<&GdnRuntimeStage> {
        self.stages.iter().find(|stage| stage.identity.kind == kind)
    }
    pub fn schedule(&self) -> &[GdnRuntimeScheduleStep] {
        &self.schedule
    }

    #[cfg(any(test, feature = "cuda-cublas"))]
    fn partition_range(&self, partition: GdnRuntimePartition) -> Result<std::ops::Range<usize>> {
        self.require_schedule()?;
        let split = self.partition_split()?;
        Ok(match partition {
            GdnRuntimePartition::Convolution => 0..split,
            GdnRuntimePartition::Recurrent => split..self.schedule.len(),
        })
    }

    #[cfg(any(test, feature = "cuda-cublas"))]
    fn partition_split(&self) -> Result<usize> {
        let conv = self
            .schedule
            .iter()
            .position(|step| step.kind == GdnRuntimeScheduleKind::Conv)
            .ok_or_else(|| {
                Error::State("GDN runtime convolution schedule boundary absent".into())
            })?;
        let split = conv
            .checked_add(1)
            .ok_or_else(|| Error::Limit("GDN runtime partition boundary overflow".into()))?;
        if split >= self.schedule.len() {
            return Err(Error::State(
                "GDN runtime recurrent schedule partition absent".into(),
            ));
        }
        Ok(split)
    }

    #[cfg(test)]
    pub(crate) fn partition_kinds(
        &self,
        partition: GdnRuntimePartition,
    ) -> Result<Vec<GdnRuntimeScheduleKind>> {
        Ok(self.schedule[self.partition_range(partition)?]
            .iter()
            .map(|step| step.kind)
            .collect())
    }
    pub fn convolution_state(&self) -> GdnRuntimeStateView {
        GdnRuntimeStateView {
            role: GdnRuntimeBuffer::CacheArena,
            offset: self.slot.convolution_offset(),
            bytes: CONV_STATE_BYTES,
            kind: GdnRuntimeStateKind::Convolution,
        }
    }
    pub fn initial_recurrent_state(&self) -> GdnRuntimeInitialState {
        self.initial_state
    }
    pub fn final_recurrent_state(&self) -> GdnRuntimeFinalState {
        self.final_state
    }

    fn require_schedule(&self) -> Result<()> {
        require_schedule(self)
    }

    /// Bind caller-owned full allocation handles to exact operation views.
    /// Initial/final/cache state must be physically distinct allocations.
    #[allow(dead_code)]
    #[cfg(any(test, feature = "cuda-cublas"))]
    pub(crate) fn bind_schedule_handles(
        &self,
        handles: &BTreeMap<GdnRuntimeBuffer, cubecl::server::Handle>,
    ) -> Result<Vec<Vec<cubecl::server::Handle>>> {
        self.bind_schedule_range_handles_with(handles, 0..self.schedule.len(), false)
    }

    #[cfg(any(test, feature = "cuda-cublas"))]
    fn bind_schedule_range_handles(
        &self,
        handles: &BTreeMap<GdnRuntimeBuffer, cubecl::server::Handle>,
        range: std::ops::Range<usize>,
    ) -> Result<Vec<Vec<cubecl::server::Handle>>> {
        self.bind_schedule_range_handles_with(handles, range, false)
    }

    #[cfg(any(test, feature = "cuda-cublas"))]
    fn bind_schedule_range_handles_with(
        &self,
        handles: &BTreeMap<GdnRuntimeBuffer, cubecl::server::Handle>,
        range: std::ops::Range<usize>,
        compiled_abi: bool,
    ) -> Result<Vec<Vec<cubecl::server::Handle>>> {
        self.require_schedule()?;
        let schedule = self
            .schedule
            .get(range)
            .filter(|steps| !steps.is_empty())
            .ok_or_else(|| Error::State("GDN runtime binding schedule range".into()))?;
        let binds_recurrent_state = schedule
            .iter()
            .flat_map(|step| {
                if compiled_abi {
                    &step.abi_bindings
                } else {
                    &step.bindings
                }
            })
            .any(|binding| {
                matches!(
                    binding.role,
                    GdnRuntimeBuffer::InitialState | GdnRuntimeBuffer::FinalState
                )
            });
        if self.geometry.mode == GdnRuntimeMode::Prefill && binds_recurrent_state {
            let state_handle = |role| {
                handles
                    .get(&role)
                    .ok_or_else(|| Error::State("GDN runtime state owner absent".into()))
            };
            let cache = state_handle(GdnRuntimeBuffer::CacheArena)?;
            let initial = state_handle(GdnRuntimeBuffer::InitialState)?;
            let final_state = state_handle(GdnRuntimeBuffer::FinalState)?;
            let cache_id = cache.memory.descriptor().id;
            let initial_id = initial.memory.descriptor().id;
            let final_id = final_state.memory.descriptor().id;
            if cache_id == initial_id || cache_id == final_id || initial_id == final_id {
                return Err(Error::State(
                    "GDN runtime cache/initial/final state allocations alias".into(),
                ));
            }
        }
        schedule
            .iter()
            .map(|step| {
                let bindings = if compiled_abi {
                    &step.abi_bindings
                } else {
                    &step.bindings
                };
                bindings
                    .iter()
                    .map(|binding| {
                        let layout = self
                            .workspace
                            .buffers
                            .iter()
                            .find(|layout| layout.role == binding.role)
                            .ok_or_else(|| Error::State("GDN runtime bound role absent".into()))?;
                        let handle = handles.get(&binding.role).ok_or_else(|| {
                            Error::State(format!(
                                "GDN runtime allocation handle absent: stage={:?} role={:?}",
                                step.kind, binding.role
                            ))
                        })?;
                        let available = usize::try_from(handle.size_in_used()).map_err(|_| {
                            Error::Limit("GDN runtime allocation handle extent".into())
                        })?;
                        let end = binding
                            .offset
                            .checked_add(binding.bytes)
                            .filter(|end| *end <= layout.bytes && *end <= available)
                            .ok_or_else(|| {
                                Error::State(format!(
                                    "GDN runtime handle view extent: stage={:?} role={:?} offset={} bytes={} layout={} available={} compiled_abi={compiled_abi}",
                                    step.kind,
                                    binding.role,
                                    binding.offset,
                                    binding.bytes,
                                    layout.bytes,
                                    available
                                ))
                            })?;
                        Ok(handle
                            .clone()
                            .offset_start(binding.offset as u64)
                            .offset_end((available - end) as u64))
                    })
                    .collect()
            })
            .collect()
    }

    /// Low-level preparation only. The caller retains the admitted flight and
    /// every source/state owner; this capsule has no completion/publication API.
    #[allow(dead_code)]
    #[cfg(feature = "cuda-cublas")]
    pub(crate) fn prepare_launches(
        &self,
        client: &cubecl::client::Client,
        handles: &BTreeMap<GdnRuntimeBuffer, cubecl::server::Handle>,
    ) -> Result<GdnRuntimeLaunchSchedule> {
        let handles =
            self.bind_schedule_range_handles_with(handles, 0..self.schedule.len(), true)?;
        let launches = self
            .schedule
            .iter()
            .zip(handles)
            .map(|(step, handles)| step.prepare_launch(client, handles))
            .collect::<Result<Vec<_>>>()?;
        Ok(GdnRuntimeLaunchSchedule { launches })
    }

    #[cfg(feature = "cuda-cublas")]
    pub(crate) fn prepare_partition_launches(
        &self,
        client: &cubecl::client::Client,
        handles: &BTreeMap<GdnRuntimeBuffer, cubecl::server::Handle>,
        partition: GdnRuntimePartition,
    ) -> Result<GdnRuntimeLaunchSchedule> {
        let range = self.partition_range(partition)?;
        let handles = self.bind_schedule_range_handles_with(handles, range.clone(), true)?;
        let launches = self.schedule[range]
            .iter()
            .zip(handles)
            .map(|(step, handles)| step.prepare_launch(client, handles))
            .collect::<Result<Vec<_>>>()?;
        Ok(GdnRuntimeLaunchSchedule { launches })
    }
}

/// Lazy chunk construction supports checked token counts without large host vectors.
#[derive(Clone, Debug)]
pub struct GdnRuntimePrefill {
    config: GdnRuntimeConfig,
    slot: GdnRuntimeCacheSlot,
    frontier: usize,
    tokens: usize,
    has_initial: bool,
    workspace: Arc<GdnRuntimeWorkspaceLayout>,
}
impl GdnRuntimePrefill {
    pub fn new(
        config: GdnRuntimeConfig,
        slot: GdnRuntimeCacheSlot,
        frontier: usize,
        tokens: usize,
        has_initial: bool,
    ) -> Result<Self> {
        if tokens == 0 || has_initial != (frontier != 0) || frontier.checked_add(tokens).is_none() {
            return Err(Error::Unsupported(
                "parameterized GDN runtime prefill span/state".into(),
            ));
        }
        Ok(Self {
            config,
            slot,
            frontier,
            tokens,
            has_initial,
            workspace: Arc::new(GdnRuntimeWorkspaceLayout::new(config)?),
        })
    }

    pub fn config(&self) -> GdnRuntimeConfig {
        self.config
    }
    pub fn slot(&self) -> GdnRuntimeCacheSlot {
        self.slot
    }
    pub fn frontier(&self) -> usize {
        self.frontier
    }
    pub fn tokens(&self) -> usize {
        self.tokens
    }
    pub fn resulting_frontier(&self) -> usize {
        self.frontier + self.tokens
    }
    pub fn chunk_count(&self) -> usize {
        self.tokens.div_ceil(PREFILL_ROWS)
    }
    pub fn workspace(&self) -> &GdnRuntimeWorkspaceLayout {
        &self.workspace
    }
    pub fn chunk(&self, index: usize) -> Result<GdnRuntimePlan> {
        if index >= self.chunk_count() {
            return Err(Error::Unsupported(
                "parameterized GDN runtime prefill chunk index".into(),
            ));
        }
        let consumed = index
            .checked_mul(PREFILL_ROWS)
            .ok_or_else(|| Error::Limit("parameterized GDN chunk offset overflow".into()))?;
        let frontier = self
            .frontier
            .checked_add(consumed)
            .ok_or_else(|| Error::Limit("parameterized GDN chunk frontier overflow".into()))?;
        let rows = (self.tokens - consumed).min(PREFILL_ROWS);
        GdnRuntimePlan::prefill_with_workspace(
            self.config,
            self.slot,
            frontier,
            rows,
            self.has_initial || index != 0,
            self.workspace.clone(),
        )
    }
    pub fn cached_decode(&self, frontier: usize) -> Result<GdnRuntimePlan> {
        GdnRuntimePlan::cached_with_workspace(
            self.config,
            self.slot,
            frontier,
            self.workspace.clone(),
        )
    }
}

fn cache_recurrent_view(slot: GdnRuntimeCacheSlot) -> GdnRuntimeStateView {
    GdnRuntimeStateView {
        role: GdnRuntimeBuffer::CacheArena,
        offset: slot.recurrent_offset(),
        bytes: RECURRENT_STATE_BYTES,
        kind: GdnRuntimeStateKind::RecurrentCache,
    }
}

fn cache_recurrent_strided_view(slot: GdnRuntimeCacheSlot, lanes: usize) -> GdnRuntimeStateView {
    let bytes = (lanes - 1) * CACHE_SLOT_BYTES + RECURRENT_STATE_BYTES;
    GdnRuntimeStateView {
        role: GdnRuntimeBuffer::CacheArena,
        offset: slot.recurrent_offset(),
        bytes,
        kind: GdnRuntimeStateKind::RecurrentCache,
    }
}

fn local_state_view(
    role: GdnRuntimeBuffer,
    kind: GdnRuntimeStateKind,
    lanes: usize,
) -> GdnRuntimeStateView {
    GdnRuntimeStateView {
        role,
        offset: 0,
        bytes: lanes * RECURRENT_STATE_BYTES,
        kind,
    }
}

fn runtime_initial_state(
    slot: GdnRuntimeCacheSlot,
    geometry: GdnRuntimeGeometry,
) -> GdnRuntimeInitialState {
    match geometry.mode {
        GdnRuntimeMode::CachedDecode => GdnRuntimeInitialState::InPlace {
            state: cache_recurrent_view(slot),
        },
        GdnRuntimeMode::Prefill if geometry.lanes > 1 && geometry.has_initial => {
            GdnRuntimeInitialState::StridedCopy {
                source: cache_recurrent_strided_view(slot, geometry.lanes),
                source_stride_bytes: CACHE_SLOT_BYTES,
                destination: local_state_view(
                    GdnRuntimeBuffer::InitialState,
                    GdnRuntimeStateKind::RecurrentInitial,
                    geometry.lanes,
                ),
                lanes: geometry.lanes,
            }
        }
        GdnRuntimeMode::Prefill if geometry.has_initial => GdnRuntimeInitialState::Copy {
            source: cache_recurrent_view(slot),
            destination: local_state_view(
                GdnRuntimeBuffer::InitialState,
                GdnRuntimeStateKind::RecurrentInitial,
                1,
            ),
        },
        GdnRuntimeMode::Prefill => GdnRuntimeInitialState::Zero {
            destination: local_state_view(
                GdnRuntimeBuffer::InitialState,
                GdnRuntimeStateKind::RecurrentInitial,
                geometry.lanes,
            ),
        },
    }
}

fn runtime_final_state(
    slot: GdnRuntimeCacheSlot,
    geometry: GdnRuntimeGeometry,
) -> GdnRuntimeFinalState {
    match geometry.mode {
        GdnRuntimeMode::CachedDecode => GdnRuntimeFinalState::InPlace {
            state: cache_recurrent_view(slot),
        },
        GdnRuntimeMode::Prefill if geometry.lanes > 1 => GdnRuntimeFinalState::StridedScatter {
            source: local_state_view(
                GdnRuntimeBuffer::FinalState,
                GdnRuntimeStateKind::RecurrentFinal,
                geometry.lanes,
            ),
            destination: cache_recurrent_strided_view(slot, geometry.lanes),
            destination_stride_bytes: CACHE_SLOT_BYTES,
            lanes: geometry.lanes,
        },
        GdnRuntimeMode::Prefill => GdnRuntimeFinalState::Scatter {
            source: local_state_view(
                GdnRuntimeBuffer::FinalState,
                GdnRuntimeStateKind::RecurrentFinal,
                1,
            ),
            destination: cache_recurrent_view(slot),
        },
    }
}

fn stage_step(stage: &GdnRuntimeStage) -> GdnRuntimeScheduleStep {
    let identity = stage.identity();
    GdnRuntimeScheduleStep {
        kind: identity.kind().into(),
        entry: identity.entry(),
        source: GdnRuntimeScheduleSource::Static(identity.source()),
        threads: identity.threads(),
        shared_bytes: identity.shared_bytes(),
        grid: identity.grid(),
        abi_bindings: stage.abi_bindings.clone(),
        bindings: identity.bindings().to_vec(),
        _kernel: stage.spec.kernel.clone(),
    }
}

#[derive(Clone, Copy)]
struct RuntimeCopyGeometry {
    source: Option<GdnRuntimeBuffer>,
    destination: GdnRuntimeBuffer,
    rows: usize,
    words: usize,
    source_stride: usize,
    destination_stride: usize,
    source_offset: usize,
    destination_offset: usize,
}

fn runtime_copy_geometry(
    phase: GdnPhase,
    slot: GdnRuntimeCacheSlot,
    kind: GdnRuntimeScheduleKind,
) -> Result<RuntimeCopyGeometry> {
    use GdnRuntimeBuffer::*;
    let rows = phase.tokens();
    let value = match kind {
        GdnRuntimeScheduleKind::PackA | GdnRuntimeScheduleKind::PackB if rows > 1 => {
            RuntimeCopyGeometry {
                source: Some(PackedBa),
                destination: if kind == GdnRuntimeScheduleKind::PackA {
                    AContiguous
                } else {
                    BContiguous
                },
                rows,
                words: 8,
                source_stride: 16,
                destination_stride: 8,
                source_offset: if kind == GdnRuntimeScheduleKind::PackA {
                    8
                } else {
                    0
                },
                destination_offset: 0,
            }
        }
        GdnRuntimeScheduleKind::PackZ => RuntimeCopyGeometry {
            source: Some(PackedQkvz),
            destination: ZCompact,
            rows,
            words: 1024,
            source_stride: 4096,
            destination_stride: 1024,
            source_offset: 3072,
            destination_offset: 0,
        },
        GdnRuntimeScheduleKind::CopyQkvPrefix if phase == GdnPhase::CachedDecode => {
            RuntimeCopyGeometry {
                source: Some(PackedQkvz),
                destination: ConvOutput,
                rows: 1,
                words: 3072,
                source_stride: 4096,
                destination_stride: 3072,
                source_offset: 0,
                destination_offset: 0,
            }
        }
        GdnRuntimeScheduleKind::ZeroInverse if phase != GdnPhase::CachedDecode => {
            RuntimeCopyGeometry {
                source: None,
                destination: Inverse,
                rows: 1,
                words: GdnBuffer::Inverse.bytes(phase) / 4,
                source_stride: 0,
                destination_stride: GdnBuffer::Inverse.bytes(phase) / 4,
                source_offset: 0,
                destination_offset: 0,
            }
        }
        GdnRuntimeScheduleKind::ZeroInitialState if phase != GdnPhase::CachedDecode => {
            RuntimeCopyGeometry {
                source: None,
                destination: InitialState,
                rows: phase.sequences(),
                words: RECURRENT_STATE_BYTES / 4,
                source_stride: 0,
                destination_stride: RECURRENT_STATE_BYTES / 4,
                source_offset: 0,
                destination_offset: 0,
            }
        }
        GdnRuntimeScheduleKind::GatherInitialState if phase != GdnPhase::CachedDecode => {
            RuntimeCopyGeometry {
                source: Some(CacheArena),
                destination: InitialState,
                rows: phase.sequences(),
                words: RECURRENT_STATE_BYTES / 4,
                source_stride: CACHE_SLOT_BYTES / 4,
                destination_stride: RECURRENT_STATE_BYTES / 4,
                source_offset: slot.recurrent_offset() / 4,
                destination_offset: 0,
            }
        }
        GdnRuntimeScheduleKind::ScatterFinalState if phase != GdnPhase::CachedDecode => {
            RuntimeCopyGeometry {
                source: Some(FinalState),
                destination: CacheArena,
                rows: phase.sequences(),
                words: RECURRENT_STATE_BYTES / 4,
                source_stride: RECURRENT_STATE_BYTES / 4,
                destination_stride: CACHE_SLOT_BYTES / 4,
                source_offset: 0,
                destination_offset: slot.recurrent_offset() / 4,
            }
        }
        _ => {
            return Err(Error::Unsupported(
                "parameterized GDN runtime copy geometry".into(),
            ));
        }
    };
    Ok(value)
}

fn copy_binding(
    role: GdnRuntimeBuffer,
    offset_words: usize,
    rows: usize,
    stride_words: usize,
    words: usize,
    access: GdnRuntimeAccess,
) -> Result<GdnRuntimeBinding> {
    let offset = offset_words
        .checked_mul(4)
        .ok_or_else(|| Error::Limit("GDN runtime copy offset overflow".into()))?;
    let span_words = (rows - 1)
        .checked_mul(stride_words)
        .and_then(|n| n.checked_add(words))
        .ok_or_else(|| Error::Limit("GDN runtime copy span overflow".into()))?;
    let bytes = span_words
        .checked_mul(4)
        .ok_or_else(|| Error::Limit("GDN runtime copy bytes overflow".into()))?;
    Ok(GdnRuntimeBinding {
        role,
        offset,
        bytes,
        access,
    })
}

fn build_copy_step(
    phase: GdnPhase,
    slot: GdnRuntimeCacheSlot,
    kind: GdnRuntimeScheduleKind,
    workspace: &GdnRuntimeWorkspaceLayout,
) -> Result<GdnRuntimeScheduleStep> {
    let geometry = runtime_copy_geometry(phase, slot, kind)?;
    let mut bindings = Vec::with_capacity(2);
    if let Some(source) = geometry.source {
        bindings.push(copy_binding(
            source,
            geometry.source_offset,
            geometry.rows,
            geometry.source_stride,
            geometry.words,
            GdnRuntimeAccess::ReadOnly,
        )?);
    }
    bindings.push(copy_binding(
        geometry.destination,
        geometry.destination_offset,
        geometry.rows,
        geometry.destination_stride,
        geometry.words,
        GdnRuntimeAccess::WriteOnly,
    )?);
    let abi_bindings = bounded_stage_abi_bindings(phase, workspace, &bindings)?;
    let transport = if geometry.source.is_some() {
        crate::cuda::word_transport::RuntimeWordTransport::copy(
            abi_bindings[0].bytes,
            abi_bindings[1].bytes,
            geometry.rows,
            geometry.words,
            geometry.source_stride,
            geometry.destination_stride,
        )?
    } else {
        crate::cuda::word_transport::RuntimeWordTransport::zero(
            abi_bindings[0].bytes,
            geometry.rows,
            geometry.words,
            geometry.destination_stride,
        )?
    };
    Ok(GdnRuntimeScheduleStep {
        kind,
        entry: transport.entry,
        source: GdnRuntimeScheduleSource::Static(transport.source),
        threads: 128,
        shared_bytes: 0,
        grid: transport.grid,
        abi_bindings,
        bindings,
        _kernel: transport.kernel,
    })
}

fn build_schedule(
    phase: GdnPhase,
    geometry: GdnRuntimeGeometry,
    slot: GdnRuntimeCacheSlot,
    stages: &[GdnRuntimeStage],
    workspace: &GdnRuntimeWorkspaceLayout,
) -> Result<Vec<GdnRuntimeScheduleStep>> {
    let mut result = Vec::new();
    if geometry.mode == GdnRuntimeMode::CachedDecode {
        result.push(build_copy_step(
            phase,
            slot,
            GdnRuntimeScheduleKind::CopyQkvPrefix,
            workspace,
        )?);
    }
    result.push(build_copy_step(
        phase,
        slot,
        GdnRuntimeScheduleKind::PackZ,
        workspace,
    )?);
    for stage in stages {
        match stage.identity.kind {
            GdnRuntimeStageKind::Prep if geometry.rows > 1 => {
                // Shared coefficient scratch must be filled in the consuming lane's partition.
                for kind in [GdnRuntimeScheduleKind::PackA, GdnRuntimeScheduleKind::PackB] {
                    result.push(build_copy_step(phase, slot, kind, workspace)?);
                }
            }
            GdnRuntimeStageKind::Solve => result.push(build_copy_step(
                phase,
                slot,
                GdnRuntimeScheduleKind::ZeroInverse,
                workspace,
            )?),
            GdnRuntimeStageKind::State => result.push(build_copy_step(
                phase,
                slot,
                if geometry.has_initial {
                    GdnRuntimeScheduleKind::GatherInitialState
                } else {
                    GdnRuntimeScheduleKind::ZeroInitialState
                },
                workspace,
            )?),
            _ => {}
        }
        result.push(stage_step(stage));
        if stage.identity.kind == GdnRuntimeStageKind::State {
            result.push(build_copy_step(
                phase,
                slot,
                GdnRuntimeScheduleKind::ScatterFinalState,
                workspace,
            )?);
        }
    }
    Ok(result)
}

fn expected_schedule_kinds(geometry: GdnRuntimeGeometry) -> Vec<GdnRuntimeScheduleKind> {
    use GdnRuntimeScheduleKind::*;
    if geometry.mode == GdnRuntimeMode::CachedDecode {
        return vec![CopyQkvPrefix, PackZ, Conv, Decode, Gated];
    }
    let mut kinds = vec![PackZ, Conv];
    if geometry.rows > 1 {
        kinds.extend([PackA, PackB]);
    }
    kinds.extend([
        Prep,
        Cumsum,
        Kkt,
        ZeroInverse,
        Solve,
        Recompute,
        if geometry.has_initial {
            GatherInitialState
        } else {
            ZeroInitialState
        },
        State,
        ScatterFinalState,
        Output,
        Gated,
    ]);
    kinds
}

fn require_schedule(plan: &GdnRuntimePlan) -> Result<()> {
    let phase = plan.geometry.phase();
    let actual = plan
        .schedule
        .iter()
        .map(|step| step.kind)
        .collect::<Vec<_>>();
    if actual != expected_schedule_kinds(plan.geometry) {
        return Err(Error::State(
            "GDN runtime incomplete or reordered schedule".into(),
        ));
    }
    for step in &plan.schedule {
        for binding in &step.bindings {
            let available = plan.workspace.bytes(binding.role).ok_or_else(|| {
                Error::State("GDN runtime schedule role absent from workspace".into())
            })?;
            if binding
                .offset
                .checked_add(binding.bytes)
                .is_none_or(|end| end > available)
            {
                return Err(Error::State(format!(
                    "GDN runtime schedule {:?}/{:?} binding {}+{} exceeds {}",
                    step.kind, binding.role, binding.offset, binding.bytes, available
                )));
            }
        }
        if matches!(
            step.kind,
            GdnRuntimeScheduleKind::PackA
                | GdnRuntimeScheduleKind::PackB
                | GdnRuntimeScheduleKind::PackZ
                | GdnRuntimeScheduleKind::CopyQkvPrefix
                | GdnRuntimeScheduleKind::ZeroInverse
                | GdnRuntimeScheduleKind::ZeroInitialState
                | GdnRuntimeScheduleKind::GatherInitialState
                | GdnRuntimeScheduleKind::ScatterFinalState
        ) {
            let expected = build_copy_step(phase, plan.slot, step.kind, &plan.workspace)?;
            if step.bindings != expected.bindings {
                return Err(Error::State("GDN runtime copy access contract".into()));
            }
        } else {
            let stage_kind = plan
                .stages
                .iter()
                .find(|stage| GdnRuntimeScheduleKind::from(stage.identity.kind) == step.kind)
                .ok_or_else(|| Error::State("GDN runtime scheduled stage absent".into()))?;
            if step.bindings != stage_kind.identity.bindings {
                return Err(Error::State("GDN runtime stage access contract".into()));
            }
        }
    }
    let initial_layout = plan
        .workspace
        .buffers
        .iter()
        .find(|layout| layout.role == GdnRuntimeBuffer::InitialState);
    let final_layout = plan
        .workspace
        .buffers
        .iter()
        .find(|layout| layout.role == GdnRuntimeBuffer::FinalState);
    match (initial_layout, final_layout) {
        (
            Some(GdnRuntimeBufferLayout {
                ownership: GdnRuntimeBufferOwnership::RecurrentState,
                ..
            }),
            Some(GdnRuntimeBufferLayout {
                ownership: GdnRuntimeBufferOwnership::RecurrentState,
                ..
            }),
        ) => {}
        _ => return Err(Error::State("GDN runtime recurrent ownership".into())),
    }
    if plan.initial_state != runtime_initial_state(plan.slot, plan.geometry)
        || plan.final_state != runtime_final_state(plan.slot, plan.geometry)
    {
        return Err(Error::State("GDN runtime state view mutation".into()));
    }
    match plan.initial_state {
        GdnRuntimeInitialState::Zero { destination }
            if destination.role == GdnRuntimeBuffer::InitialState
                && destination.kind == GdnRuntimeStateKind::RecurrentInitial => {}
        GdnRuntimeInitialState::Copy {
            source,
            destination,
        } if source.role == GdnRuntimeBuffer::CacheArena
            && destination.role == GdnRuntimeBuffer::InitialState
            && source.role != destination.role
            && source.kind == GdnRuntimeStateKind::RecurrentCache
            && destination.kind == GdnRuntimeStateKind::RecurrentInitial => {}
        GdnRuntimeInitialState::StridedCopy {
            source,
            source_stride_bytes,
            destination,
            lanes,
        } if plan.geometry.mode == GdnRuntimeMode::Prefill
            && plan.geometry.lanes > 1
            && lanes == plan.geometry.lanes
            && source_stride_bytes == CACHE_SLOT_BYTES
            && source.role == GdnRuntimeBuffer::CacheArena
            && destination.role == GdnRuntimeBuffer::InitialState
            && source.kind == GdnRuntimeStateKind::RecurrentCache
            && destination.kind == GdnRuntimeStateKind::RecurrentInitial => {}
        GdnRuntimeInitialState::InPlace { state }
            if plan.geometry.mode == GdnRuntimeMode::CachedDecode
                && state.role == GdnRuntimeBuffer::CacheArena
                && state.kind == GdnRuntimeStateKind::RecurrentCache => {}
        _ => {
            return Err(Error::State(
                "GDN runtime initial-state ownership/alias".into(),
            ));
        }
    }
    match plan.final_state {
        GdnRuntimeFinalState::Scatter {
            source,
            destination,
        } if plan.geometry.mode == GdnRuntimeMode::Prefill
            && source.role == GdnRuntimeBuffer::FinalState
            && destination.role == GdnRuntimeBuffer::CacheArena
            && source.role != destination.role
            && source.kind == GdnRuntimeStateKind::RecurrentFinal
            && destination.kind == GdnRuntimeStateKind::RecurrentCache => {}
        GdnRuntimeFinalState::StridedScatter {
            source,
            destination,
            destination_stride_bytes,
            lanes,
        } if plan.geometry.mode == GdnRuntimeMode::Prefill
            && plan.geometry.lanes > 1
            && lanes == plan.geometry.lanes
            && destination_stride_bytes == CACHE_SLOT_BYTES
            && source.role == GdnRuntimeBuffer::FinalState
            && destination.role == GdnRuntimeBuffer::CacheArena
            && source.kind == GdnRuntimeStateKind::RecurrentFinal
            && destination.kind == GdnRuntimeStateKind::RecurrentCache => {}
        GdnRuntimeFinalState::InPlace { state }
            if plan.geometry.mode == GdnRuntimeMode::CachedDecode
                && state.role == GdnRuntimeBuffer::CacheArena
                && state.kind == GdnRuntimeStateKind::RecurrentCache => {}
        _ => {
            return Err(Error::State(
                "GDN runtime final-state ownership/alias".into(),
            ));
        }
    }
    let initial_destination = match plan.initial_state {
        GdnRuntimeInitialState::Copy { destination, .. }
        | GdnRuntimeInitialState::Zero { destination }
        | GdnRuntimeInitialState::StridedCopy { destination, .. } => Some(destination),
        GdnRuntimeInitialState::InPlace { .. } => None,
    };
    let final_source = match plan.final_state {
        GdnRuntimeFinalState::Scatter { source, .. }
        | GdnRuntimeFinalState::StridedScatter { source, .. } => Some(source),
        GdnRuntimeFinalState::InPlace { .. } => None,
    };
    if initial_destination
        .zip(final_source)
        .is_some_and(|(destination, source)| destination.role == source.role)
    {
        return Err(Error::State(
            "GDN runtime initial/final recurrent allocations alias".into(),
        ));
    }
    Ok(())
}

fn runtime_controls(
    phase: GdnPhase,
    slot: GdnRuntimeCacheSlot,
    has_initial: bool,
) -> Result<Vec<GdnRuntimeControl>> {
    let values = metadata(phase, GdnCacheSlot::One)?;
    let sequences = phase.sequences();
    values
        .into_iter()
        .map(|(role, mut bytes)| {
            match role {
                GdnBuffer::CacheIndices if sequences == 1 => {
                    bytes = (slot.index() as i32).to_le_bytes().to_vec()
                }
                GdnBuffer::HasInitial => bytes = vec![u8::from(has_initial); sequences],
                _ => {}
            }
            Ok(GdnRuntimeControl {
                role: role.into(),
                bytes,
                #[cfg(any(test, feature = "cuda-cublas"))]
                partitions: [true; 2],
            })
        })
        .collect()
}

fn build_stage_spec(
    config: GdnRuntimeConfig,
    phase: GdnPhase,
    stage: GdnStage,
) -> Result<LaunchSpec> {
    build_stage(config, phase, stage).map(|(spec, _, _)| spec)
}

fn build_stage(
    config: GdnRuntimeConfig,
    phase: GdnPhase,
    stage: GdnStage,
) -> Result<(
    LaunchSpec,
    assets::Asset,
    crate::cuda::kernel::StaticScalarBlock,
)> {
    let (asset, scalars, family_config) = match phase {
        phase if phase.is_text_prefill() => {
            let (asset, scalars) = match stage {
                GdnStage::Conv => {
                    let definition = parameterized_conv::prepare(
                        phase,
                        GdnCacheSlot::One,
                        config.geometry.conv(),
                    )?;
                    (definition.asset, definition.scalars)
                }
                GdnStage::Prep | GdnStage::Cumsum | GdnStage::Solve => {
                    let definition =
                        parameterized_prefill::prepare(phase, GdnCacheSlot::One, stage)?;
                    (definition.asset, definition.scalars)
                }
                GdnStage::Kkt | GdnStage::Recompute | GdnStage::H | GdnStage::Output => {
                    let definition = parameterized_prefill_variants::prepare(
                        config.kernels,
                        phase,
                        GdnCacheSlot::One,
                        stage,
                    )?;
                    (definition.asset, definition.scalars)
                }
                GdnStage::Gated => {
                    let definition = parameterized_gated::prepare(phase, GdnCacheSlot::One)?;
                    (definition.asset, definition.scalars)
                }
                GdnStage::Decode => {
                    return Err(Error::Unsupported(
                        "parameterized GDN runtime prefill stage".into(),
                    ));
                }
            };
            (asset, scalars, Some(config.kernels))
        }
        GdnPhase::CachedDecode => {
            let (asset, scalars) = match stage {
                GdnStage::Conv | GdnStage::Decode => {
                    let definition =
                        parameterized_cached::prepare(phase, GdnCacheSlot::One, stage)?;
                    (definition.asset, definition.scalars)
                }
                GdnStage::Gated => {
                    let definition = parameterized_gated::prepare(phase, GdnCacheSlot::One)?;
                    (definition.asset, definition.scalars)
                }
                _ => {
                    return Err(Error::Unsupported(
                        "parameterized GDN runtime cached stage".into(),
                    ));
                }
            };
            (asset, scalars, None)
        }
        _ => {
            return Err(Error::Unsupported("parameterized GDN runtime phase".into()));
        }
    };
    let spec = kernel_from_asset_with_scalars(
        phase,
        stage,
        true,
        asset,
        arithmetic::GdnArithmeticFamily::Text(family_config),
        scalars,
    )?;
    match stage {
        GdnStage::Gated => parameterized_gated::require_bindings(phase, scalars, &spec.bindings)?,
        GdnStage::Conv | GdnStage::Decode if phase == GdnPhase::CachedDecode => {
            parameterized_cached::require_bindings(phase, stage, scalars, &spec.bindings)?
        }
        _ => {}
    }
    Ok((spec, asset, scalars))
}

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "cuda-cublas"))]
pub(crate) fn qualify_zero_runtime_on_nvidia(device: cubecl::Device) -> Result<()> {
    use cubecl::bytes::Bytes;

    const GATED_WIDTH: usize = 2048;
    const BF16_ONE: [u8; 2] = 0x3f80u16.to_le_bytes();

    fn config() -> Result<GdnRuntimeConfig> {
        Ok(GdnRuntimeConfig::new(
            GdnKernelConfig::from_stages(
                GdnKktKernel::Bk32W8S3,
                GdnRecomputeKernel::Bk64Bv64W8S3,
                GdnStateKernel::Bv64W4S2,
                GdnOutputKernel::Bk32Bv64W4S3,
            )?,
            GdnRuntimeKernelGeometry::new(6144, 2048, 32, 4, 16, 128, 64, 5)?,
        ))
    }

    fn exact_prefix(
        handle: &cubecl::server::Handle,
        bytes: usize,
    ) -> Result<cubecl::server::Handle> {
        let available = usize::try_from(handle.size_in_used())
            .map_err(|_| Error::Limit("GDN runtime control handle extent".into()))?;
        if bytes == 0 || bytes > available {
            return Err(Error::State(
                "GDN runtime control prefix exceeds buffer".into(),
            ));
        }
        Ok(handle.clone().offset_end((available - bytes) as u64))
    }

    fn poison_gated(bytes: usize) -> Vec<u8> {
        let mut result = vec![0u8; bytes];
        for word in result.chunks_exact_mut(2) {
            word.copy_from_slice(&BF16_ONE);
        }
        result
    }

    let diagnostic =
        crate::cuda::test_support::CudaDiagnostic::new_on("ordinary-gdn-runtime", device)?;
    let client = diagnostic.service.client().clone();
    let config = config()?;
    let workspace = GdnRuntimeWorkspaceLayout::new(config)?;
    let mut handles = BTreeMap::new();
    for layout in workspace.buffers() {
        let initial = if layout.role() == GdnRuntimeBuffer::Gated {
            poison_gated(layout.bytes())
        } else {
            vec![0u8; layout.bytes()]
        };
        handles.insert(layout.role(), client.create_from_slice(&initial));
    }

    enum Case {
        Prefill {
            frontier: usize,
            rows: usize,
            has_initial: bool,
        },
        Decode {
            frontier: usize,
        },
    }
    let cases = [
        Case::Prefill {
            frontier: 0,
            rows: 1,
            has_initial: false,
        },
        Case::Prefill {
            frontier: 0,
            rows: 2,
            has_initial: false,
        },
        Case::Prefill {
            frontier: 0,
            rows: 17,
            has_initial: false,
        },
        Case::Prefill {
            frontier: 0,
            rows: 64,
            has_initial: false,
        },
        Case::Prefill {
            frontier: 64,
            rows: 17,
            has_initial: true,
        },
        Case::Decode { frontier: 71 },
    ];

    for case in cases {
        // Every case starts from an explicit all-zero input/parameter/cache state.
        for layout in workspace.buffers() {
            let handle = handles
                .get(&layout.role())
                .ok_or_else(|| Error::State("GDN runtime qualification handle absent".into()))?;
            let bytes = if layout.role() == GdnRuntimeBuffer::Gated {
                poison_gated(layout.bytes())
            } else {
                vec![0u8; layout.bytes()]
            };
            client.write(handle, Bytes::from_bytes_vec(bytes));
        }

        let plan = match case {
            Case::Prefill {
                frontier,
                rows,
                has_initial,
            } => GdnRuntimePlan::prefill_chunk(
                config,
                GdnRuntimeCacheSlot::new(1)?,
                frontier,
                rows,
                has_initial,
            )?,
            Case::Decode { frontier } => {
                GdnRuntimePlan::cached_decode(config, GdnRuntimeCacheSlot::new(1)?, frontier)?
            }
        };
        if plan.workspace() != &workspace {
            return Err(Error::State(
                "GDN runtime qualification workspace differs".into(),
            ));
        }
        for control in plan.controls() {
            let handle = handles
                .get(&control.role())
                .ok_or_else(|| Error::State("GDN runtime control handle absent".into()))?;
            let target = exact_prefix(handle, control.bytes().len())?;
            client.write(&target, Bytes::from_bytes_vec(control.bytes().to_vec()));
        }

        let conv = plan
            .prepare_partition_launches(&client, &handles, GdnRuntimePartition::Convolution)?
            .launch()?;
        let recurrent = plan
            .prepare_partition_launches(&client, &handles, GdnRuntimePartition::Recurrent)?
            .launch()?;
        if conv == 0 || recurrent == 0 {
            return Err(Error::State(
                "GDN runtime qualification partition launch count".into(),
            ));
        }

        let gated = handles
            .get(&GdnRuntimeBuffer::Gated)
            .ok_or_else(|| Error::State("GDN runtime Gated buffer absent".into()))?;
        let raw = client
            .read_one(gated.clone())
            .map_err(|error| Error::State(format!("GDN runtime Gated readback: {error}")))?;
        let rows = plan.geometry().rows();
        let active_words = rows
            .checked_mul(GATED_WIDTH)
            .ok_or_else(|| Error::Limit("GDN runtime active Gated words".into()))?;
        if raw.len() != workspace.bytes(GdnRuntimeBuffer::Gated).unwrap_or_default() {
            return Err(Error::State(
                "GDN runtime Gated workspace readback extent".into(),
            ));
        }
        for (index, word) in raw.chunks_exact(2).enumerate() {
            let bits = u16::from_le_bytes([word[0], word[1]]);
            if index < active_words {
                if bits & 0x7fff != 0 {
                    return Err(Error::State(format!(
                        "GDN zero fixture active output differs row_count={rows} index={index} bits={bits:#06x}"
                    )));
                }
            } else if bits != 0x3f80 {
                return Err(Error::State(format!(
                    "GDN zero fixture inactive tail overwritten row_count={rows} index={index} bits={bits:#06x}"
                )));
            }
        }
        println!(
            "ordinary-gdn-runtime mode={:?} frontier={} rows={} conv_launches={} recurrent_launches={} PASS",
            plan.geometry().mode(),
            plan.geometry().frontier(),
            rows,
            conv,
            recurrent
        );
    }

    drop(handles);
    client
        .memory_cleanup()
        .map_err(|error| Error::State(format!("GDN runtime qualification cleanup: {error}")))?;
    Ok(())
}
