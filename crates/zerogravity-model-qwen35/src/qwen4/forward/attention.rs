//! Append private KV before attention. Device queries share a causal suffix;
//! sparse omissions affect only the current query, never later selections.
use super::super::IndexSelection;
use super::{
    Error, IndexAttempt, Projection, Result, RootBinding, Rows, TextConfig, WindowProjector,
    WindowWorkspace,
    state::{StateReservation, extent, slots},
};
use crate::accelerator::{
    AttentionQkRegion, AttentionSoftmaxRegion, AttentionValueRegion, KvBank, KvBankGeometry,
    KvQuery, KvSlabs, RopeKvRegion, WindowTransform,
};
use std::sync::Arc;

pub(super) struct Attention<'m> {
    preserve_mask_lanes: bool,
    q: Projection,
    k: Projection,
    v: Projection,
    output: Projection,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    history: History<'m>,
    _workspace: WindowWorkspace,
}

enum History<'m> {
    Host(HostKv),
    Device(Box<dyn KvBank + 'm>),
}

struct HostKv {
    keys: KvSlabs,
    values: KvSlabs,
}

impl History<'_> {
    fn frontier(&self) -> usize {
        match self {
            Self::Host(host) => host.keys.len().min(host.values.len()),
            Self::Device(bank) => bank.frontier(),
        }
    }
}

fn geometry(c: &TextConfig, capacity: usize) -> KvBankGeometry {
    KvBankGeometry {
        capacity,
        heads: c.num_attention_heads as usize,
        kv_heads: c.num_key_value_heads as usize,
        width: c.head_dim as usize,
    }
}

impl<'m> Attention<'m> {
    #[cfg(feature = "diagnostic-cpu-checkpoint")]
    pub(super) fn project_import(
        &mut self,
        import: &super::checkpoint::Import<'m, '_>,
    ) -> Result<()> {
        let History::Host(host) = &self.history else {
            return Err(Error::State("Qwen4 expected CPU KV prefix".into()));
        };
        let end = extent(import.base.frontier().into())?;
        let shape = geometry(import.config, import.capacity);
        let width = shape.kv_heads * shape.width;
        if self.history.frontier() < end
            || host.keys.width() != Some(width)
            || host.values.width() != Some(width)
        {
            return Err(Error::State("Qwen4 incomplete KV prefix".into()));
        }
        // Stage just this layer's published slabs. Padding belongs to the bank.
        let words = extent(end as u128 * width as u128)?;
        let _workspace = import
            .projector
            .source()
            .reserve_transfer_workspace(extent(8 * words as u128)?)?;
        let mut keys = super::state::slots(words)?;
        let mut values = super::state::slots(words)?;
        for p in 0..end {
            keys.extend_from_slice(&host.keys[p]);
            values.extend_from_slice(&host.values[p]);
        }
        self.history = History::Device(import.projector.import_kv_bank(
            import.base,
            shape,
            (&keys, &values),
            import.cancel,
        )?);
        Ok(())
    }

    pub(super) fn bind(
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        i: usize,
        state: &StateReservation,
        preserve_mask_lanes: bool,
        projector: Option<&'m dyn WindowProjector>,
        base: RootBinding,
    ) -> Result<Self> {
        let d = u128::from(c.head_dim);
        let heads = u128::from(c.num_attention_heads);
        let selected = (state.capacity as u128)
            .min(u128::from(c.indexer_budget + c.indexer_compress_ratio - 1));
        // Q/gate, rotary, normalization and projection rows. Only CPU attention
        // builds selected slab lists and score planes on the host.
        let scratch = 12 * heads * d + 2 * u128::from(c.hidden_size) + 6 * heads;
        let views = if projector.is_none() {
            let handles = 2 * selected * size_of::<Arc<[f32]>>() as u128;
            handles + 4 * selected * heads * size_of::<f32>() as u128
        } else {
            0
        };
        // Even compact arithmetic needs absolute positions to address device KV.
        let positions = if projector.is_some() || preserve_mask_lanes {
            selected * size_of::<usize>() as u128
        } else {
            0
        };
        let workspace = rows
            .source
            .reserve_workspace(extent(views + positions + 4 * (scratch + 2 * d))?)?;
        let history = if let Some(projector) = projector {
            let shape = geometry(c, state.capacity);
            History::Device(projector.kv_bank(base, shape, rows.cancelled)?)
        } else {
            History::Host(HostKv {
                keys: KvSlabs::try_with_capacity(state.capacity)?,
                values: KvSlabs::try_with_capacity(state.capacity)?,
            })
        };
        Ok(Self {
            preserve_mask_lanes,
            q: rows.matrix(&format!("blk.{i}.attn_q"))?,
            k: rows.matrix(&format!("blk.{i}.attn_k"))?,
            v: rows.matrix(&format!("blk.{i}.attn_v"))?,
            output: rows.matrix(&format!("blk.{i}.attn_output"))?,
            q_norm: rows.parameter(&format!("blk.{i}.attn_q_norm"))?,
            k_norm: rows.parameter(&format!("blk.{i}.attn_k_norm"))?,
            history,
            _workspace: workspace,
        })
    }

    pub(super) fn begin(&mut self, authority: &super::SessionAuthority) -> Result<()> {
        // Drop any unpublished suffix from the last attempt.
        match &mut self.history {
            History::Host(host) => {
                let end = extent(authority.binding().frontier().into())?;
                if host.keys.len() < end || host.values.len() < end {
                    return Err(Error::State("Qwen4 incomplete KV prefix".into()));
                }
                host.keys.truncate(end);
                host.values.truncate(end);
                Ok(())
            }
            History::Device(bank) => bank.begin(authority),
        }
    }

    pub(super) fn complete(&self, end: usize) -> bool {
        match &self.history {
            History::Host(host) => host.keys.len() == end && host.values.len() == end,
            History::Device(bank) => bank.frontier() == end,
        }
    }

    pub(super) fn step(
        &mut self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        index: &mut IndexAttempt<'_>,
        input: &[f32],
        first_output: usize,
    ) -> Result<Vec<f32>> {
        let source_identity = rows.source.source_identity();
        let query_heads = c.num_attention_heads as usize;
        let kv_heads = c.num_key_value_heads as usize;
        let head_width = c.head_dim as usize;
        let (rotate, theta_scale) = c.rotary();
        // State-only and projected rows do not pass through RopeKvRegion::validate.
        if (first_output != 0 || rows.projector.is_some())
            && !(0.0 < theta_scale && theta_scale <= 1.0)
        {
            return Err(Error::Malformed("invalid source RoPE scale".into()));
        }
        let (count, mut projected, mut q, mut k, v) =
            rows.with_input(input, c.hidden_size as usize, |hidden| {
                let count = hidden.row_count();
                let projected = index.project(hidden, first_output)?;
                let k = hidden.project(&self.k)?;
                let v = hidden.project(&self.v)?;
                let q = if first_output == count {
                    Vec::new()
                } else {
                    hidden.project_suffix(&self.q, first_output)?
                };
                Ok((count, projected, q, k, v))
            })?;
        let first_sparse = projected.first_sparse();
        let sparse = count - first_sparse;
        let live = count - first_output;
        // The layer admits one mask. Only an actual sparse prompt needs more,
        // bounded by its selected groups and partial tail, not KV capacity.
        let selected = (c.indexer_budget + c.indexer_compress_ratio - 1) as usize;
        let mut positions = Vec::new();
        let mut row_ends = Vec::new();
        let (span, mask_workspace) = if rows.projector.is_none() {
            (1, None)
        } else if sparse == 0 || live <= 1 {
            (count, None)
        } else {
            let extra = ((sparse - 1) * selected + live) * size_of::<usize>();
            let admission = rows.source.reserve_workspace(extra).and_then(|lease| {
                (positions, row_ends) = (slots(sparse * selected)?, slots(live)?);
                Ok(lease)
            });
            match admission {
                Ok(lease) => (count, Some(lease)),
                // Keep the single-mask path on pressure, before advancing either bank.
                Err(Error::Resource(_) | Error::Limit(_)) => (1, None),
                Err(e) => return Err(e),
            }
        };
        let whole = rows.projector.is_some() && span == count;
        let mut attended = Vec::with_capacity(if whole { 0 } else { q.len() / 2 });
        for i in (0..count).step_by(span) {
            let end = i + span;
            let k = &mut k[i * self.k.rows()..end * self.k.rows()];
            let v = &v[i * self.v.rows()..end * self.v.rows()];
            let position = self.history.frontier();
            let visible = position
                .checked_add(span)
                .filter(|&n| n <= i32::MAX as usize + 1)
                .ok_or_else(|| Error::Malformed("invalid source RoPE position".into()))?;
            positions.clear();
            match (&mut self.history, rows.projector) {
                (History::Device(bank), Some(projector)) => {
                    // The selection borrows the indexer's reusable order buffer.
                    // Copy each sparse row before appending the next pooled key.
                    for row in i..end {
                        let selection = index.append(&mut projected, row)?;
                        if row < first_output {
                            continue;
                        }
                        let selection = selection
                            .ok_or_else(|| Error::State("missing Qwen4 QSA selection".into()))?;
                        if row >= first_sparse {
                            if !(1..=selected).contains(&selection.len()) {
                                return Err(Error::State("invalid Qwen4 sparse mask".into()));
                            }
                            positions.reserve_exact(selection.len());
                            positions.extend(selection.positions());
                        } else if selection.len() != position + (row - i) + 1 {
                            return Err(Error::State("Qwen4 dense KV prefix mismatch".into()));
                        }
                        if mask_workspace.is_some() {
                            row_ends.push(positions.len());
                        }
                    }
                    // K includes state-only rows. Q starts at the first live position.
                    let prepare = |values: &mut [f32], gamma: &[f32], heads: usize, skip: usize| {
                        if gamma.len() != head_width
                            || heads.checked_mul(head_width) != Some(values.len())
                        {
                            return Err(Error::Malformed("Qwen4 rotary head geometry".into()));
                        }
                        projector.transform(
                            WindowTransform::Rms {
                                width: head_width,
                                eps: c.rms_norm_eps,
                                gamma,
                                values,
                            },
                            rows.cancelled,
                        )?;
                        projector.transform(
                            WindowTransform::Rotary {
                                rows: span - skip,
                                width: head_width,
                                rotate,
                                theta_scale,
                                position: position + skip,
                                values,
                            },
                            rows.cancelled,
                        )?;
                        if !crate::all_finite_f32(values) {
                            return Err(Error::State("invalid Qwen4 rotary output".into()));
                        }
                        super::check_cancelled(rows.cancelled)
                    };
                    prepare(k, &self.k_norm, span * kv_heads, 0)?;
                    let suffix = if end <= first_output {
                        None
                    } else {
                        let first = i.max(first_output);
                        let heads = (end - first) * query_heads;
                        let start = (first - first_output) * self.q.rows();
                        let raw = &mut q[start..(end - first_output) * self.q.rows()];
                        let (mut query, gate) =
                            crate::split_interleaved_query_gate(raw, heads, head_width)?;
                        prepare(&mut query, &self.q_norm, heads, first - i)?;
                        // Reuse the consumed Q/gate plane for the causal PV suffix.
                        let output = &mut raw[..query.len()];
                        Some((query, gate, output))
                    };
                    bank.append(k, v, rows.cancelled)?;
                    super::check_cancelled(rows.cancelled)?;
                    if bank.frontier() != visible {
                        return Err(Error::State("Qwen4 KV append frontier".into()));
                    }
                    let Some((query, mut gate, output)) = suffix else {
                        continue;
                    };
                    bank.attend_suffix(
                        KvQuery {
                            query: &query,
                            positions: &positions,
                            preserve_lanes: self.preserve_mask_lanes,
                            scale: (head_width as f32).sqrt().recip(),
                        },
                        &row_ends,
                        output,
                        rows.cancelled,
                    )?;
                    if !crate::all_finite_f32(output) {
                        return Err(Error::State("invalid Qwen4 KV bank output".into()));
                    }
                    projector.transform(
                        WindowTransform::SigmoidMul {
                            gate: &mut gate,
                            value: output,
                        },
                        rows.cancelled,
                    )?;
                    if !crate::all_finite_f32(&gate) {
                        return Err(Error::State("invalid Qwen4 attention gate".into()));
                    }
                    if whole {
                        attended = gate;
                    } else {
                        attended.extend_from_slice(&gate);
                    }
                }
                (History::Host(host), None) => {
                    let selection = index.append(&mut projected, i)?;
                    let mut key =
                        rows.normalize_heads(k, &self.k_norm, kv_heads, c.rms_norm_eps)?;
                    if i < first_output {
                        // K and V persist even when no later layer consumes this row.
                        for head in key.chunks_exact_mut(head_width) {
                            crate::source_rope_head(head, position, rotate, theta_scale);
                        }
                        host.append(&key, v)?;
                        continue;
                    }
                    let selection = selection
                        .ok_or_else(|| Error::State("missing Qwen4 QSA selection".into()))?;
                    if self.preserve_mask_lanes && selection.len() != visible {
                        positions.reserve_exact(selection.len());
                        positions.extend(selection.positions());
                    }
                    let raw = &q[(i - first_output) * self.q.rows()..][..self.q.rows()];
                    let (query, gate) =
                        crate::split_interleaved_query_gate(raw, query_heads, head_width)?;
                    let kv = crate::source_rope_kv(RopeKvRegion {
                        source_identity,
                        operation: "attn_rope",
                        query: &rows.normalize_heads(
                            &query,
                            &self.q_norm,
                            query_heads,
                            c.rms_norm_eps,
                        )?,
                        key: &key,
                        value: v,
                        query_heads,
                        kv_heads,
                        head_width,
                        rotate,
                        theta_scale,
                        position,
                    })?;
                    host.append(&kv.key, &kv.value)?;
                    let mut output = host.attend(rows, c, &kv.query, &selection, &positions)?;
                    for (x, g) in output.iter_mut().zip(gate) {
                        *x *= crate::sigmoid(g);
                    }
                    attended.extend_from_slice(&output);
                }
                _ => return Err(Error::State("Qwen4 KV backend mismatch".into())),
            }
        }
        drop((positions, row_ends, mask_workspace));
        if attended.is_empty() {
            Ok(attended)
        } else {
            rows.project(&self.output, &attended)
        }
    }
}

impl HostKv {
    fn append(&mut self, key: &[f32], value: &[f32]) -> Result<()> {
        self.keys.append(key)?;
        self.values.append(value)
    }

    fn attend(
        &self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        query: &[f32],
        selection: &IndexSelection<'_>,
        positions: &[usize],
    ) -> Result<Vec<f32>> {
        let source_identity = rows.source.source_identity();
        let query_heads = c.num_attention_heads as usize;
        let kv_heads = c.num_key_value_heads as usize;
        let head_width = c.head_dim as usize;
        // Dense prefixes borrow the original slabs without a second list.
        let width = selection.len();
        let selected;
        let (keys, values) = if width == self.keys.len() {
            (&self.keys, &self.values)
        } else {
            selected = (
                self.keys.select(width, selection.positions())?,
                self.values.select(width, selection.positions())?,
            );
            (&selected.0, &selected.1)
        };
        let batch = rows.batch;
        let attend = || {
            let scores = crate::source_attention_qk_retained(
                AttentionQkRegion {
                    source_identity,
                    operation: "attn_qk",
                    query,
                    keys,
                    head_width,
                    query_heads,
                    kv_heads,
                    scale: (head_width as f32).sqrt().recip(),
                },
                keys,
            )?
            .scores;
            let softmax = AttentionSoftmaxRegion {
                source_identity,
                operation: "attn_softmax",
                scores: &scores,
                heads: query_heads,
                width,
            };
            let (weights, extent) = if positions.is_empty() {
                (crate::source_attention_softmax(softmax)?, width)
            } else {
                (
                    zerogravity_cpu::ops::source_attention_softmax_at(softmax, positions)?,
                    self.keys.len(),
                )
            };
            let pv = AttentionValueRegion {
                source_identity,
                operation: "attn_value",
                probabilities: &weights.probabilities,
                values,
                head_width,
                query_heads,
                kv_heads,
                padded_tokens: extent.next_multiple_of(32),
            };
            if positions.is_empty() {
                batch.attention_value_retained(pv, values)
            } else {
                batch.attention_value_at_retained(pv, values, positions)
            }
        };
        // Enter once for QK, head normalization and channel-parallel PV.
        if width >= 512 && head_width >= 64 {
            zerogravity_cpu::runtime::in_worker(attend)
        } else {
            attend()
        }
    }
}

#[cfg(feature = "diagnostic-cpu-checkpoint")]
impl Attention<'_> {
    pub(super) fn write_prefix(
        &self,
        base: RootBinding,
        writer: &mut crate::qwen4::checkpoint::Writer<'_>,
    ) -> Result<()> {
        let end = extent(base.frontier().into())?;
        let valid_width = match &self.history {
            History::Host(host) => {
                host.keys.width() == Some(self.k.rows())
                    && host.values.width() == Some(self.v.rows())
            }
            History::Device(_) => self.k.rows() == self.v.rows(),
        };
        // A failed attempt may have appended rows beyond the committed root.
        if self.history.frontier() < end || !valid_width {
            return Err(Error::State("Qwen4 incomplete KV prefix".into()));
        }
        let mut readback = Readback::new(self, base)?;
        for position in 0..end {
            let (key, value) = readback.row(position)?;
            writer.words(key)?;
            writer.words(value)?;
        }
        Ok(())
    }

    pub(super) fn read_prefix(
        &mut self,
        end: usize,
        reader: &mut crate::qwen4::checkpoint::Reader<'_>,
    ) -> Result<()> {
        let History::Host(host) = &mut self.history else {
            return Err(Error::Unsupported("Qwen4 device KV checkpoint".into()));
        };
        if !host.keys.is_empty() || !host.values.is_empty() {
            return Err(Error::State("Qwen4 nonempty KV restore target".into()));
        }
        // Reuse the layer's admitted attention scratch for a single KV row.
        if self.k.rows() != self.v.rows() {
            return Err(Error::State("Qwen4 inconsistent KV widths".into()));
        }
        let mut row = super::state::zeros(self.k.rows())?;
        for _ in 0..end {
            reader.words(&mut row)?;
            host.keys.append(&row)?;
            reader.words(&mut row)?;
            host.values.append(&row)?;
        }
        Ok(())
    }

    pub(super) fn same_prefix(
        &self,
        other: &Self,
        base: RootBinding,
        other_base: RootBinding,
    ) -> Result<bool> {
        let end = extent(base.frontier().into())?;
        if base.frontier() != other_base.frontier()
            || self.history.frontier() < end
            || other.history.frontier() < end
        {
            return Ok(false);
        }
        if end == 0 {
            return Ok(true);
        }
        let mut left = Readback::new(self, base)?;
        let mut right = Readback::new(other, other_base)?;
        for position in 0..end {
            let (ak, av) = left.row(position)?;
            let (bk, bv) = right.row(position)?;
            if !super::super::same_words(ak, bk) || !super::super::same_words(av, bv) {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

// Borrow host slabs directly. Refill a single source-admitted K/V chunk per
// projected side, never reading the unpublished suffix of a cancelled attempt.
#[cfg(feature = "diagnostic-cpu-checkpoint")]
struct Readback<'a> {
    layer: &'a Attention<'a>,
    base: RootBinding,
    valid: std::ops::Range<usize>,
    buffer: Vec<f32>,
    _workspace: Option<WindowWorkspace>,
}

#[cfg(feature = "diagnostic-cpu-checkpoint")]
impl<'a> Readback<'a> {
    fn new(layer: &'a Attention<'_>, base: RootBinding) -> Result<Self> {
        let (workspace, buffer) = match &layer.history {
            History::Host(_) => (None, Vec::new()),
            History::Device(_) => {
                let source = layer._workspace.source();
                let stride = 2 * layer.k.rows();
                let rows = (source.staging_chunk_bytes() / (stride * size_of::<f32>()))
                    .max(1)
                    .min(base.frontier() as usize);
                let words = rows * stride;
                let lease = source.reserve_workspace(words * size_of::<f32>())?;
                (Some(lease), super::state::zeros(words)?)
            }
        };
        Ok(Self {
            layer,
            base,
            valid: 0..0,
            buffer,
            _workspace: workspace,
        })
    }

    fn row(&mut self, position: usize) -> Result<(&[f32], &[f32])> {
        match &self.layer.history {
            History::Host(host) => Ok((&host.keys[position], &host.values[position])),
            History::Device(bank) => {
                let width = self.layer.k.rows();
                let half = self.buffer.len() / 2;
                let (keys, values) = self.buffer.split_at_mut(half);
                if !self.valid.contains(&position) {
                    let count = (half / width).min(self.base.frontier() as usize - position);
                    let n = count * width;
                    bank.readback(self.base, position, &mut keys[..n], &mut values[..n])?;
                    self.valid = position..position + count;
                }
                let start = (position - self.valid.start) * width;
                Ok((&keys[start..][..width], &values[start..][..width]))
            }
        }
    }
}
