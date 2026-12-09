//! Allocation-free lowering of the original CPU-arithmetic source template.
use super::*;
use zerogravity_core::accelerator::program::{
    GdnContract, NumericalProfile, SourceAttentionMask, SourceGamma, SourceGdnGeometry,
    SourceOperatorKind, SourceParameter, SourceRowSelection, SourceTensor, StandaloneExpProfile,
    ValueStorageBinding, ValueStorageLimits, ValueStorageRetention, ValueStorageReusePolicy,
};
use zerogravity_core::encoding::{ScalarDType, StoredTensorEncoding};

pub(super) const ALIGNMENT: usize = 256;
// GDN always retains its original ordered 64-row recurrence chunk.
pub(super) const GDN_CHUNK_ROWS: usize = 64;
pub(super) const STATE_CHAIN: usize = ATTENTION.start + 1;
pub(super) const RMS: std::ops::Range<usize> = 0..8;
pub(super) const PROJECT: usize = 8;
pub(super) const QUERY: usize = 9;
pub(super) const KEY: usize = 10;
pub(super) const VALUE: usize = 11;
pub(super) const BETA_INPUT: usize = 12;
pub(super) const BETA: usize = 13;
pub(super) const LOG_DECAY: usize = 14;
pub(super) const A_EXP: usize = 15;
pub(super) const CORE: usize = 16;
pub(super) const NORMAL: usize = 17;
pub(super) const DECAYED: usize = 18;
pub(super) const MEMORY: usize = 19;
pub(super) const DELTA: usize = 20;
pub(super) const DECAY: usize = 21;
pub(super) const ANGLES: usize = 22;
pub(super) const TRIG: usize = 23;
pub(super) const SIGMOID_SHIFT: usize = 24;
pub(super) const CHUNK: std::ops::Range<usize> = 25..44;
pub(super) const CHUNK_SCRATCH: std::ops::Range<usize> = 44..46;
pub(super) const ATTENTION: std::ops::Range<usize> = 46..53;

/// Optional per-flight prefill arena, priced after resident weights and all roots.
#[derive(Clone, Copy)]
pub(super) struct PackedGdn {
    pub max_width: usize,
    pub arena_bytes: usize,
    headroom: usize,
    largest: SourceGdnGeometry,
}
impl PackedGdn {
    fn price(
        largest: SourceGdnGeometry,
        rows: usize,
        max_width: usize,
        headroom: usize,
    ) -> Result<Option<Self>> {
        for &width in zerogravity_core::provider::cohort_widths(max_width)
            .iter()
            .filter(|&&w| w > 1)
        {
            let arena_bytes = word_bytes(super::math::cohort_gdn_words(rows, width, largest)?)?;
            if arena_bytes <= headroom {
                return Ok(Some(Self {
                    max_width: width,
                    arena_bytes,
                    headroom,
                    largest,
                }));
            }
        }
        Ok(None)
    }

    pub(super) fn flight_bytes(
        self,
        rows: usize,
        width: usize,
        mandatory: usize,
        available: usize,
    ) -> Result<Option<usize>> {
        if width > self.max_width {
            return Ok(None);
        }
        let bytes = word_bytes(super::math::cohort_gdn_words(rows, width, self.largest)?)?;
        if bytes > self.arena_bytes {
            return Err(Error::State("packed GDN exceeds prepared arena".into()));
        }
        Ok(
            (bytes <= self.headroom.saturating_sub(mandatory) && bytes <= available)
                .then_some(bytes),
        )
    }
}

/// One cold-admitted private packed attention scratch region. The
/// original widened KV roots and complete score plane remain authoritative.
#[derive(Clone, Copy)]
pub(super) struct PackedAttention {
    pub frontier: usize,
    pub values: usize,
    pub scores: [usize; 2],
}

pub(super) struct Layout {
    pub plan: Arc<ForwardPlan>,
    pub region_rows: usize,
    pub bindings: Vec<ValueStorageBinding>,
    pub slots: Vec<usize>,
    pub matrices: BTreeMap<String, SourceTensor>,
    pub parameters: BTreeMap<String, SourceParameter>,
    pub scratch: Vec<usize>,
    pub max_columns: usize,
    pub projection_scratch_words: usize,
    pub compact_ffn_starts: Vec<usize>,
    pub packed_projection_starts: Vec<usize>,
    pub vocabulary: usize,
    pub packed_gdn: Option<PackedGdn>,
    pub silu_lookup: bool,
    pub ordered_f32_products: bool,
    attention: crate::source_attention::rows::Geometry,
    pub packed_attention: Option<PackedAttention>,
    pub preflight: ResidentPreflight,
}

pub(super) fn word_bytes(words: usize) -> Result<usize> {
    words
        .checked_mul(size_of::<u32>())
        .ok_or_else(|| Error::Limit("text cohort word extent".into()))
}

pub(super) fn aligned(bytes: usize) -> Result<usize> {
    bytes
        .checked_add(ALIGNMENT - 1)
        .map(|n| n & !(ALIGNMENT - 1))
        .filter(|n| *n > 0)
        .ok_or_else(|| Error::Limit("text-execution aligned extent".into()))
}
pub(super) fn sum(values: impl IntoIterator<Item = usize>) -> Result<usize> {
    values.into_iter().try_fold(0usize, |a, b| {
        a.checked_add(b)
            .ok_or_else(|| Error::Limit("text-execution owner byte sum".into()))
    })
}

fn immutable_room(
    headroom: usize,
    extensions: usize,
    arena: usize,
    max_sessions: usize,
) -> Result<usize> {
    // Every configured session can retain its committed greedy input and its
    // next prepared output concurrently, independent of this launch's width.
    let packets = max_sessions
        .checked_mul(2 * 12)
        .ok_or_else(|| Error::Limit("text feedback extent".into()))?;
    Ok(headroom.saturating_sub(sum([extensions, arena, packets])?))
}

fn insert<T: PartialEq + Clone>(
    map: &mut BTreeMap<String, T>,
    name: &str,
    value: &T,
) -> Result<()> {
    if let Some(old) = map.get(name) {
        if old != value {
            return Err(Error::State(
                "text-execution immutable descriptor changed".into(),
            ));
        }
    } else {
        map.insert(name.to_owned(), value.clone());
    }
    Ok(())
}

impl Layout {
    pub(super) fn native_row_regions(&self) -> bool {
        self.plan.numerical_profile() == NumericalProfile::HipRocBlasBf16MixedV2
    }

    pub(super) fn gdn_geometries(&self) -> impl Iterator<Item = SourceGdnGeometry> + '_ {
        self.plan.nodes().iter().filter_map(|node| {
            if let PlanOperation::SourceOperatorTemplate { descriptor, .. } = &node.operation
                && let SourceOperatorKind::GatedDelta { geometry, .. } = descriptor.kind()
            {
                Some(geometry)
            } else {
                None
            }
        })
    }

    /// Width is a serving capability; model geometry comes from the original plan.
    /// A smaller packed width (or none) never reduces the ordinary cohort width.
    pub(super) fn prepare_packed_gdn(&mut self, max_width: usize, headroom: usize) -> Result<()> {
        let rows = GDN_CHUNK_ROWS.min(self.plan.prefix_capacity());
        if self.native_row_regions() && rows >= 2 && max_width >= 2 {
            // After Q/K repetition, every arena region scales with value_heads.
            let largest = self
                .gdn_geometries()
                .max_by_key(|g| g.value_heads)
                .ok_or_else(|| Error::State("text-execution GDN geometry absent".into()))?;
            self.packed_gdn = PackedGdn::price(largest, rows, max_width, headroom)?;
        }
        Ok(())
    }

    /// Optional immutable storage must not displace an otherwise admissible cohort.
    /// Bound the extensions in `cohort_buffers` for its largest active width:
    /// SSA slots, packed input, three projection buffers, selected input, logits, packets.
    pub(super) fn immutable_fits(
        &self,
        width: usize,
        max_sessions: usize,
        headroom: usize,
        bytes: usize,
    ) -> Result<bool> {
        if !self.native_row_regions() {
            return Ok(false);
        }
        Ok(bytes <= self.optional_room(width, max_sessions, headroom)?)
    }

    fn optional_room(&self, width: usize, max_sessions: usize, headroom: usize) -> Result<usize> {
        let extensions = if width == 0 {
            0 // singleton uses the cold slots, logits and projection buffers
        } else {
            let per_lane = sum([
                self.preflight.value_bytes,
                GDN_CHUNK_ROWS * self.max_columns * 2,
                3 * word_bytes(self.projection_scratch_words)?,
                word_bytes(self.max_columns)?,
                word_bytes(self.vocabulary)?,
            ])?;
            per_lane
                .checked_mul(width)
                .ok_or_else(|| Error::Limit("text cohort extension bound".into()))?
        };
        let arena = self.packed_gdn.map_or(0, |p| p.arena_bytes);
        immutable_room(headroom, extensions, arena, max_sessions)
    }

    /// Keep the original mandatory long-region scratch, and fill additional
    /// packed scratch only out of spare room after prior optional selections.
    pub(super) fn prepare_packed_attention(
        &mut self,
        width: usize,
        max_sessions: usize,
        headroom: usize,
    ) -> Result<usize> {
        if !self.native_row_regions() || self.packed_attention.is_some() {
            return Ok(0);
        }
        let room = self.optional_room(width, max_sessions, headroom)?;
        let Some((frontier, words)) = self.attention.packed_scratch(self.region_rows, room)? else {
            return Ok(0);
        };
        let bytes = words.map(|n| n * 4);
        let size = sum(bytes)?;
        let slot = self.scratch.len();
        self.scratch.extend(bytes);
        self.packed_attention = Some(PackedAttention {
            frontier,
            values: slot,
            scores: [slot + 1, slot + 2],
        });
        self.preflight.workspace_bytes = sum([self.preflight.workspace_bytes, size])?;
        self.consume_headroom(size);
        Ok(size)
    }

    pub(super) fn enable_silu_lookup(&mut self) -> Result<()> {
        self.silu_lookup = true;
        self.preflight.parameter_bytes = sum([self.preflight.parameter_bytes, SILU_TABLE_BYTES])?;
        self.consume_headroom(SILU_TABLE_BYTES);
        Ok(())
    }

    pub(super) fn consume_headroom(&mut self, bytes: usize) {
        if let Some(packed) = &mut self.packed_gdn {
            packed.headroom -= bytes;
        }
    }

    pub(super) fn derive(plan: Arc<ForwardPlan>) -> Result<Self> {
        if plan.text_invocation().is_some()
            || plan.frontier_delta() != 0
            || plan.is_operator_slice()
            || !matches!(
                plan.numerical_profile(),
                NumericalProfile::TorchCpuAvx2Bf16MixedV1
                    | NumericalProfile::HipRocBlasBf16MixedV1
                    | NumericalProfile::HipRocBlasBf16MixedV2
            )
            || plan.standalone_exp_profile()
                != Some(StandaloneExpProfile::MklExHaSse2HaFtzOffNormalV1)
            || !(1..=32768).contains(&plan.prefix_capacity())
            || plan.nodes().is_empty()
            || plan.nodes().len() > 8192
            || plan.values().is_empty()
            || plan.values().len() > 8192
            || plan.required_domains().is_empty()
            || plan.required_domains().len() > 128
            || plan.required_domains().len() != plan.proposed_domains().len()
            || plan.logits().is_none()
        {
            return Err(Error::Unsupported(
                "text-execution static CPU arithmetic/state template".into(),
            ));
        }
        let region_rows = plan
            .source_plan_geometry()
            .ok_or_else(|| Error::State("text-execution original region geometry absent".into()))?
            .max_rows();
        if region_rows != GDN_CHUNK_ROWS
            && (!matches!(region_rows, 128 | 256 | 512 | 1024)
                || plan.numerical_profile() != NumericalProfile::HipRocBlasBf16MixedV2)
        {
            return Err(Error::Unsupported(
                "text-execution prefill region capacity".into(),
            ));
        }
        let physical = plan
            .values()
            .iter()
            .map(|s| ResidentBufferLayout::new(ResidentPhysicalType::F32, s.capacity_elements()?))
            .collect::<Result<Vec<_>>>()?;
        let storage = ResidentBufferLayout::plan_values(
            &plan,
            &physical,
            ValueStorageRetention::Reuse {
                escaped: &[],
                pinned: &[],
                taps: &[],
            },
            ValueStorageLimits {
                max_nodes: 8192,
                max_values: 8192,
                max_slots: 512,
                max_slot_bytes: 16 * 1024 * 1024 * (region_rows / GDN_CHUNK_ROWS),
                max_total_bytes: 256 * 1024 * 1024 * (region_rows / GDN_CHUNK_ROWS),
                alignment: ALIGNMENT,
                reuse_policy: ValueStorageReusePolicy::ExactAlignedSize,
            },
        )?;
        storage.require_plan(&plan)?;
        let slots = storage
            .slots()
            .iter()
            .map(|s| s.reserved_bytes)
            .collect::<Vec<_>>();
        let bindings = storage.bindings().to_vec();
        let compact_ffn_starts = super::cohort::projections::compact_starts(&plan, &storage);
        let packed_projection_starts = super::cohort::projections::packed_starts(&plan);
        let mut matrices = BTreeMap::new();
        let mut parameters = BTreeMap::new();
        let mut max_columns = 0;
        let mut max_matrix_rows = 0;
        let mut project = 0;
        let mut sigmoid_width = 0;
        let mut channels = 0;
        let mut heads = 0;
        let mut qheads = 0;
        let mut kvheads = 0;
        let mut rms = 0;
        let mut vocabulary = 0;
        for node in plan.nodes() {
            let PlanOperation::SourceOperatorTemplate { descriptor: d, .. } = &node.operation
            else {
                return Err(Error::Unsupported(
                    "text-execution contains a non-template operation".into(),
                ));
            };
            if d.source() != plan.source()
                || d.numerical_contract().program_profile() != plan.numerical_profile()
                || d.max_rows() != region_rows
                || vocabulary != 0 && vocabulary != d.vocabulary()
            {
                return Err(Error::State(
                    "text-execution template source/contract/geometry".into(),
                ));
            }
            vocabulary = d.vocabulary();
            for m in d.matrices() {
                if m.kind != StoredTensorEncoding::Scalar(ScalarDType::Bf16)
                    || m.columns == 0
                    || !m.columns.is_multiple_of(64)
                {
                    return Err(Error::Unsupported(
                        "text-execution original BF16 full-K matrix".into(),
                    ));
                }
                insert(&mut matrices, &m.name, m)?;
                max_columns = max_columns.max(m.columns);
                max_matrix_rows = max_matrix_rows.max(m.rows);
            }
            for p in d.parameters() {
                if !matches!(
                    p.kind,
                    StoredTensorEncoding::Scalar(ScalarDType::Bf16 | ScalarDType::F32)
                ) {
                    return Err(Error::Unsupported(
                        "text-execution exact learned parameter codec".into(),
                    ));
                }
                insert(&mut parameters, &p.name, p)?;
            }
            match d.kind() {
                SourceOperatorKind::EmbeddingRows => {}
                SourceOperatorKind::Projection { selected_row: None } => {
                    project = project.max(d.output_elements()?.into_iter().max().unwrap_or(0));
                }
                SourceOperatorKind::Rms(g) | SourceOperatorKind::ResidualRms(g) => {
                    if g.width == 0
                        || g.width > 5120
                        || !g.width.is_multiple_of(32)
                        || g.epsilon.to_bits() != 1e-6f32.to_bits()
                        || g.gamma != SourceGamma::OnePlus
                    {
                        return Err(Error::Unsupported(
                            "text-execution source RMS geometry/gamma".into(),
                        ));
                    }
                    rms = rms.max(g.width);
                }
                SourceOperatorKind::CausalConvSplit { geometry: g, .. } => {
                    if g.kernel != 4
                        || g.qkv_channels == 0
                        || g.qkv_channels > 10240
                        || !g.qkv_channels.is_multiple_of(128)
                        || g.z_channels == 0
                        || g.z_channels > g.qkv_channels
                        || g.z_channels > 6144
                        || !g.z_channels.is_multiple_of(128)
                        || g.coefficient_channels != 2 * g.z_channels / 128
                    {
                        return Err(Error::Unsupported(
                            "text-execution complete Conv4 geometry".into(),
                        ));
                    }
                    channels = channels.max(g.qkv_channels);
                }
                SourceOperatorKind::GatedDelta { geometry: g, .. } => {
                    let expected = GdnContract::for_numerical(d.numerical_contract());
                    if g.contract != expected
                        || g.key_width != 128
                        || g.value_width != 128
                        || !(1..=16).contains(&g.key_heads)
                        || !(1..=48).contains(&g.value_heads)
                        || !g.value_heads.is_multiple_of(g.key_heads)
                        || !g.value_heads.is_multiple_of(16)
                        || g.epsilon.to_bits() != 1e-6f32.to_bits()
                    {
                        return Err(Error::Unsupported(
                            "text-execution original chunk/cached GDN geometry".into(),
                        ));
                    }
                    heads = heads.max(g.value_heads);
                    rms = rms.max(g.value_heads * 128);
                }
                SourceOperatorKind::QkRmsRotaryGated(g) => {
                    crate::source_attention::rows::Geometry::new(
                        g.attention.query_heads,
                        g.attention.kv_heads,
                        plan.prefix_capacity(),
                    )?;
                    if g.attention.width != 256
                        || g.rotary_dimensions != 64
                        || g.theta.to_bits() != 10_000_000f32.to_bits()
                        || g.epsilon.to_bits() != 1e-6f32.to_bits()
                    {
                        return Err(Error::Unsupported(
                            "text-execution source RMS/rotary profile".into(),
                        ));
                    }
                    qheads = qheads.max(g.attention.query_heads);
                    kvheads = kvheads.max(g.attention.kv_heads);
                    rms = rms.max(g.attention.query_heads * 256);
                }
                SourceOperatorKind::KvAppend {
                    key_width,
                    packed_value,
                    ..
                } => {
                    if key_width == 0
                        || key_width > 1024
                        || !key_width.is_multiple_of(256)
                        || packed_value.width != key_width
                    {
                        return Err(Error::Unsupported(
                            "text-execution original KV extent".into(),
                        ));
                    }
                }
                SourceOperatorKind::Attention {
                    geometry: g,
                    scale,
                    mask,
                    ..
                } => {
                    crate::source_attention::rows::Geometry::new(
                        g.query_heads,
                        g.kv_heads,
                        plan.prefix_capacity(),
                    )?;
                    if g.width != 256
                        || scale.to_bits() != 0.0625f32.to_bits()
                        || mask != SourceAttentionMask::Causal
                    {
                        return Err(Error::Unsupported(
                            "text-execution complete attention profile".into(),
                        ));
                    }
                    qheads = qheads.max(g.query_heads);
                    kvheads = kvheads.max(g.kv_heads);
                }
                SourceOperatorKind::Sigmoid { width }
                | SourceOperatorKind::Multiply { width }
                | SourceOperatorKind::SiluAndMul { width } => {
                    if width == 0 || width > 32768 || !width.is_multiple_of(32) {
                        return Err(Error::Unsupported(
                            "text-execution activation geometry".into(),
                        ));
                    }
                    if matches!(d.kind(), SourceOperatorKind::Sigmoid { .. }) {
                        sigmoid_width = sigmoid_width.max(width);
                    }
                }
                _ => {
                    return Err(Error::Unsupported(
                        "text-execution kernel implementation absent".into(),
                    ));
                }
            }
        }
        let ordered = plan
            .source_state_domains()?
            .into_iter()
            .map(|domain| StateRequirement::from_source_domain(domain, ResidentPhysicalType::F32))
            .collect::<Result<Vec<_>>>()?;
        if heads == 0 || qheads == 0 || channels == 0 || rms == 0 || matrices.is_empty() {
            return Err(Error::Unsupported(
                "text-execution incomplete source math population".into(),
            ));
        }
        let last = plan
            .nodes()
            .last()
            .ok_or_else(|| Error::State("text-execution head absent".into()))?;
        let PlanOperation::SourceOperatorTemplate {
            descriptor: head, ..
        } = &last.operation
        else {
            unreachable!()
        };
        if head.row_selection() != SourceRowSelection::LastActive
            || head.output_elements()? != [vocabulary]
            || last.outputs.as_slice() != [plan.logits().unwrap()]
        {
            return Err(Error::Unsupported(
                "text-execution last-row complete-vocabulary readout".into(),
            ));
        }
        let v = region_rows * heads * 128;
        let a = region_rows * qheads * 256;
        let rms = rms * region_rows;
        let mut scratch = vec![
            rms,
            64,
            64,
            64,
            64,
            64,
            rms,
            rms,
            project,
            v.max(a),
            v.max(region_rows * kvheads * 256),
            v.max(a),
            region_rows * heads,
            region_rows * heads,
            region_rows * heads,
            heads,
            v.max(a),
            v.max(a),
            heads * 16384,
            heads * 128,
            heads * 128,
            heads,
            32,
            // Position-only trig is shared by every attention layer in one
            // original forward. Native cohorts have at most64 private
            // positions, aligned prefill broadcasts its original row span.
            if plan.numerical_profile() == NumericalProfile::HipRocBlasBf16MixedV2 {
                region_rows * 64
            } else {
                64
            },
        ];
        // Shift words are F64, all other scratch words are F32.
        scratch.push(region_rows * sigmoid_width.max(heads) * 2);
        let g = crate::source_gdn::chunk::execution::Geometry::new(GDN_CHUNK_ROWS, heads)?;
        scratch.extend(g.output_words());
        scratch.extend(g.scratch_words());
        let attention =
            crate::source_attention::rows::Geometry::new(qheads, kvheads, plan.prefix_capacity())?;
        if scratch.len() != ATTENTION.start {
            return Err(Error::State("text-execution scratch schema".into()));
        }
        if plan.numerical_profile() == NumericalProfile::HipRocBlasBf16MixedV2 {
            scratch.push(attention.active_words());
            if region_rows > GDN_CHUNK_ROWS {
                // One independent recurrent plane alternates with the final
                // private candidate; neither the original prior nor a
                // published root is overwritten.
                scratch.push(heads * 16384);
            }
        } else {
            scratch.extend(attention.scratch_words());
        }
        // Preserve the existing mandatory roomy-plan charge; newly
        // supported geometries use only the optional cold scratch room.
        let packed_attention = if (qheads, kvheads) == (8, 2)
            && region_rows >= 256
            && plan.numerical_profile() == NumericalProfile::HipRocBlasBf16MixedV2
            && plan.prefix_capacity() >= 8192
        {
            attention
                .packed_scratch(region_rows, usize::MAX)?
                .map(|(frontier, words)| {
                    let slot = scratch.len();
                    scratch.extend(words);
                    PackedAttention {
                        frontier,
                        values: slot,
                        scores: [slot + 1, slot + 2],
                    }
                })
        } else {
            None
        };
        let scratch = scratch
            .into_iter()
            .map(|n| aligned(n * 4))
            .collect::<Result<Vec<_>>>()?;
        let source_bytes = sum(matrices
            .values()
            .map(|m| {
                usize::try_from(m.packed_bytes()?)
                    .map_err(|_| Error::Limit("text-execution matrix bytes".into()))
            })
            .collect::<Result<Vec<_>>>()?)?;
        let parameter_bytes = sum(parameters
            .values()
            .map(|p| {
                let n = p
                    .shape
                    .iter()
                    .try_fold(1usize, |a, b| {
                        a.checked_mul(usize::try_from(*b).ok()?).filter(|n| *n > 0)
                    })
                    .ok_or_else(|| Error::Limit("text-execution parameter shape".into()))?;
                aligned(
                    n.checked_mul(4)
                        .ok_or_else(|| Error::Limit("text-execution parameter bytes".into()))?,
                )
            })
            .collect::<Result<Vec<_>>>()?)?;
        let root_bytes = sum(ordered.iter().map(|s| s.bytes))?;
        // Largest complete projection output also bounds each constituent matrix.
        let projection_scratch_words = max_matrix_rows.max(project);
        let workspace_bytes = sum([
            sum(scratch.iter().copied())?,
            crate::resident_leases::source_page::PAGE_BYTES,
            aligned(region_rows * max_columns * 2)?,
            2 * aligned(projection_scratch_words * 4)?,
        ])?;
        let tables = super::tables()
            .into_iter()
            .map(|t| aligned(t.len()))
            .collect::<Result<Vec<_>>>()?;
        let preflight = ResidentPreflight {
            source: plan.source(),
            source_bytes,
            value_bytes: sum(slots.iter().copied())?,
            workspace_bytes,
            status_bytes: ALIGNMENT,
            parameter_bytes: sum([parameter_bytes, sum(tables)?, ALIGNMENT])?,
            prior_state_bytes: root_bytes,
            candidate_state_bytes: root_bytes,
            states: ordered,
            scratch: [0; super::super::SCRATCH_SLOTS],
        };
        preflight.total_with_state()?;
        Ok(Self {
            plan,
            region_rows,
            bindings,
            slots,
            matrices,
            parameters,
            scratch,
            max_columns,
            projection_scratch_words,
            compact_ffn_starts,
            packed_projection_starts,
            vocabulary,
            packed_gdn: None,
            silu_lookup: false,
            ordered_f32_products: false,
            attention,
            packed_attention,
            preflight,
        })
    }
}

#[cfg(test)]
mod packet_tests {
    use super::*;
    #[test]
    fn optional_storage_leaves_both_feedback_packets_per_session() {
        for extensions in [0, 131_072] {
            let mandatory = extensions + 32_768 + 24 * 8;
            let candidate = 4096;
            assert_eq!(
                immutable_room(mandatory + candidate, extensions, 32_768, 8).unwrap(),
                candidate
            );
            assert!(
                immutable_room(mandatory + candidate - 1, extensions, 32_768, 8).unwrap()
                    < candidate
            );
        }
    }
}
