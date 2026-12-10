//! Bind the original state pairs and active frontiers on the existing cohort flight.
use super::*;
use crate::{
    resident_program::StateBuffers,
    source_attention::rows::{
        Geometry,
        members::{self, MemberKv},
    },
};

fn kv(buffers: &StateBuffers, base: usize) -> Result<MemberKv<'_>> {
    let StateBuffers::Kv { keys, values } = buffers else {
        return Err(Error::State(
            "decode attention private KV pair absent".into(),
        ));
    };
    Ok(MemberKv {
        base,
        keys: &keys.handle,
        values: &values.handle,
    })
}

impl Cold {
    pub(super) fn member_attention_node(
        &self,
        flight: &mut crate::resident_leases::ResidentSubmission<'_>,
        node: &PlanNode,
        descriptors: &[&SourceOperator],
        maps: &[BTreeMap<StateSlot, &StateBinding>],
        buffers: &CohortBuffers<'_>,
    ) -> Result<Option<usize>> {
        let first = descriptors[0];
        let (domain, append) = match first.kind() {
            SourceOperatorKind::KvAppend { domain, .. } => (domain, true),
            SourceOperatorKind::Attention { domain, .. } => (domain, false),
            _ => unreachable!("validated decode attention operator"),
        };
        let capacity = self.layout.plan.prefix_capacity();
        let rows = first.invocation().tokens().len();
        if let Some(direct) = &self.direct {
            if maps.len() > direct.member_limit {
                return Ok(None);
            }
            let mut members = Vec::with_capacity(maps.len());
            for (map, d) in maps.iter().zip(descriptors) {
                let b = map
                    .get(&StateSlot::Kv(domain))
                    .ok_or_else(|| Error::State("direct cohort KV absent".into()))?;
                let span = d.invocation().tokens();
                if span.capacity() != capacity
                    || span.len() != rows
                    || span.base() != b.prior_tokens
                {
                    return Err(Error::State("direct cohort KV member span".into()));
                }
                members.push(
                    b.candidate
                        .direct_append()
                        .ok_or_else(|| Error::State("direct cohort KV append absent".into()))?,
                );
            }
            let status = self.status_view()?;
            let zero = self.zero_view()?;
            let value = |id, words: usize| {
                buffers.value(
                    self,
                    id,
                    words
                        .checked_mul(maps.len())
                        .ok_or_else(|| Error::Limit("direct cohort activation extent".into()))?,
                )
            };
            use crate::resident_inference::ResidentPagedKvAppend;
            return match first.kind() {
                SourceOperatorKind::KvAppend {
                    key_width,
                    packed_value,
                    ..
                } => {
                    let ([key, packed], []) = (node.inputs.as_slice(), node.outputs.as_slice())
                    else {
                        return Err(Error::State("direct cohort append operands".into()));
                    };
                    unsafe {
                        ResidentPagedKvAppend::enqueue_append_members_hip(
                            &members,
                            flight,
                            self.decode_attention,
                            &value(*key, rows * key_width)?,
                            &value(*packed, rows * packed_value.row_stride)?,
                            &status,
                            &zero,
                            packed_value.row_stride,
                            packed_value.offset,
                        )
                    }
                }
                SourceOperatorKind::Attention { geometry: g, .. } => {
                    // The new multi-query route is physically qualified on
                    // 8Q/2KV; retain six-head multi-query lowering for now.
                    if rows > 1 && (g.query_heads, g.kv_heads) != (8, 2) {
                        return Ok(None);
                    }
                    let ([query], [output]) = (node.inputs.as_slice(), node.outputs.as_slice())
                    else {
                        return Err(Error::State("direct cohort attention operands".into()));
                    };
                    let scores = self
                        .scratch
                        .get(layout::ATTENTION.start)
                        .ok_or_else(|| Error::State("direct cohort score scratch absent".into()))?;
                    let q = rows * g.query_heads * g.width;
                    let packed_query = if self.layout.packed_query.is_some()
                        && rows >= 32
                        && first.invocation().tokens().frontier() >= 128
                    {
                        // Projection's single-use packed input/output edge
                        // has ended before this attention node.
                        let bytes = q * maps.len() * 2;
                        if bytes > buffers.packed.bytes() {
                            return Ok(None);
                        }
                        Some(buffers.packed.view(0, bytes)?)
                    } else {
                        None
                    };
                    unsafe {
                        ResidentPagedKvAppend::enqueue_attention_members_hip(
                            &members,
                            flight,
                            self.native.prepared(),
                            &direct.host,
                            &direct.table,
                            g.query_heads,
                            &value(*query, q)?,
                            &value(*output, q)?,
                            &scores.handle(),
                            &status,
                            &zero,
                            packed_query.as_ref(),
                        )
                    }
                }
                _ => unreachable!("validated direct cohort operator"),
            };
        }
        // execute_cohort authenticated all distinct roots/leases and retained
        // their accesses. Never substitute row zero's state or position here.
        let mut priors = Vec::new();
        let mut candidates = Vec::with_capacity(maps.len());
        for (map, d) in maps.iter().zip(descriptors) {
            let b = map
                .get(&StateSlot::Kv(domain))
                .ok_or_else(|| Error::State("decode attention domain absent".into()))?;
            let span = d.invocation().tokens();
            if span.capacity() != capacity || span.len() != rows || span.base() != b.prior_tokens {
                return Err(Error::State("decode attention member span".into()));
            }
            if append {
                priors.push(kv(&b.prior, span.base())?);
            }
            candidates.push(kv(&b.candidate, span.base())?);
        }
        let launch = self.decode_attention.on(self.service.client());
        let status = self.status_view()?;
        let value = |id, words: usize| {
            buffers.value(
                self,
                id,
                words
                    .checked_mul(maps.len())
                    .ok_or_else(|| Error::Limit("decode attention activation extent".into()))?,
            )
        };
        match first.kind() {
            SourceOperatorKind::KvAppend {
                key_width,
                packed_value,
                ..
            } => {
                let ([key, packed], []) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
                    return Err(Error::State("decode append operands".into()));
                };
                let next = candidates
                    .iter()
                    .map(|c| [c.keys, c.values])
                    .collect::<Vec<_>>();
                let compact = self.layout.compact_kv();
                let write_tokens = if compact {
                    Some(
                        maps.iter()
                            .zip(descriptors)
                            .map(|(map, d)| {
                                map[&StateSlot::Kv(domain)]
                                    .candidate
                                    .compact_kv_write_tokens(
                                        capacity,
                                        key_width,
                                        d.invocation().tokens().frontier(),
                                    )
                            })
                            .collect::<Result<Vec<_>>>()?,
                    )
                } else {
                    None
                };
                members::launch_append_members(
                    launch,
                    capacity,
                    key_width,
                    packed_value.row_stride,
                    packed_value.offset,
                    rows,
                    &priors,
                    &next,
                    &value(*key, rows * key_width)?,
                    &value(*packed, rows * packed_value.row_stride)?,
                    &status,
                    compact,
                    write_tokens.as_deref(),
                )
            }
            SourceOperatorKind::Attention { geometry: g, .. } => {
                let ([query], [output]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
                    return Err(Error::State("decode attention operands".into()));
                };
                let Some(scores) = self.scratch.get(layout::ATTENTION.start) else {
                    return Ok(None);
                };
                let geometry = Geometry::new(g.query_heads, g.kv_heads, capacity)?
                    .with_compact_kv(self.layout.compact_kv());
                let q = rows * g.query_heads * g.width;
                members::launch_active_members(
                    launch,
                    geometry,
                    rows,
                    &candidates,
                    &value(*query, q)?,
                    &value(*output, q)?,
                    &scores.handle(),
                    &status,
                    &self.zero_view()?,
                )
            }
            _ => unreachable!("validated decode attention operator"),
        }
    }
}
