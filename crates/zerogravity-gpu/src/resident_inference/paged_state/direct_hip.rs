//! Direct compact KV, under the original page planner and submitted leases.
//! The page size changes physical addresses, not causal positions or math.
use super::*;
use crate::{
    resident_leases::ResidentSubmission,
    resident_program::{BufferRange, text_execution::append_kv},
    source_attention::rows,
};
use cubecl::{hip::PreparedHipNative, prelude::*};
use zerogravity_core::resource_arbiter::HostWorkspace;

impl ResidentPagedKvAppend {
    fn direct_geometry(&self) -> Result<(usize, usize, usize)> {
        let page_bytes = self.keys.candidate.geometry().page_bytes();
        let page_tokens = page_bytes / self.row_bytes;
        let tokens = self.keys.plan.final_bytes() / self.row_bytes;
        if self.physical != ResidentPhysicalType::Bf16
            || !page_bytes.is_multiple_of(self.row_bytes)
            || page_bytes != self.values.candidate.geometry().page_bytes()
            || self.keys.plan.final_bytes() != self.values.plan.final_bytes()
            || self.keys.plan.prior_bytes() != self.values.plan.prior_bytes()
            || self.keys.candidate.page_count() != tokens.div_ceil(page_tokens)
            || self.values.candidate.page_count() != self.keys.candidate.page_count()
            || !matches!(self.row_bytes / 2, 512 | 1024)
        {
            return Err(Error::Unsupported("direct compact KV page geometry".into()));
        }
        crate::hip::ordered_attention::page_geometry(true, Some(page_tokens), tokens)?;
        Ok((page_tokens, tokens, page_bytes))
    }

    /// Check the actual append against the prepared domain and causal call.
    pub(crate) fn require_direct_requirement(
        &self,
        requirement: &StateRequirement,
        base: usize,
        rows: usize,
    ) -> Result<()> {
        let StateLayout::Kv { slab, capacity } = requirement.layout else {
            return Err(Error::State("direct KV expected vector state".into()));
        };
        let (_, frontier, _) = self.direct_geometry()?;
        if self.slot != requirement.slot
            || self.physical != requirement.physical
            || self.capacity != capacity
            || self.row_bytes != slab * 2
            || self.tokens != rows
            || base.checked_add(rows) != Some(frontier)
        {
            return Err(Error::State(
                "direct KV prepared domain/causal extent differs".into(),
            ));
        }
        Ok(())
    }

    /// Include every inherited full-page read, not just the changed-page COW
    /// transport. New pages are both privately written and read on this flight.
    pub(crate) fn direct_accesses(&self) -> Result<&[(ResidentLease, DeviceAccess)]> {
        if let Some(bindings) = self.direct_bindings.get() {
            return Ok(bindings);
        }
        let (_, _, page_bytes) = self.direct_geometry()?;
        let mut accesses: BTreeMap<_, _> = self
            .accesses()?
            .into_iter()
            .map(|(lease, access)| (lease.id(), (lease, access)))
            .collect();
        for append in [&self.keys, &self.values] {
            for i in 0..append.candidate.page_count() {
                let (lease, valid) = append
                    .candidate
                    .page(i)
                    .ok_or_else(|| Error::State("direct KV candidate page absent".into()))?;
                if let Some((bound, access)) = accesses.get(&lease.id()) {
                    if !same_resident_lease(lease, bound) || *access != DeviceAccess::Write {
                        return Err(Error::State(
                            "direct KV candidate page aliases a read".into(),
                        ));
                    }
                } else {
                    if valid != page_bytes
                        || !lease.is_initialized()
                        || lease.bytes() != page_bytes
                        || lease.role() != BufferRole::RecurrentState
                    {
                        return Err(Error::State(
                            "direct KV inherited page is not full/Ready".into(),
                        ));
                    }
                    accesses.insert(lease.id(), (lease.clone(), DeviceAccess::Read));
                }
            }
        }
        let _ = self.direct_bindings.set(accesses.into_values().collect());
        Ok(self
            .direct_bindings
            .get()
            .expect("direct append bindings initialized"))
    }

    /// Combined K/V address table, no history-sized data staging.
    pub(crate) fn direct_table_bytes(&self) -> Result<usize> {
        let (page_tokens, tokens, _) = self.direct_geometry()?;
        Ok(tokens.div_ceil(page_tokens) * 16)
    }

    /// Upper bound for this binding's host handles, guards, access records,
    /// physical ranges and H2D staging. Cold callers reserve the sum across
    /// all domains/members retained together, not just the largest table.
    pub(crate) fn direct_binding_host_bytes(&self) -> Result<usize> {
        Self::binding_host_upper(self.direct_table_bytes()? / 16, 1)
    }

    pub(crate) fn binding_host_upper(page_pairs: usize, bindings: usize) -> Result<usize> {
        // The actor retains ordered handles, resources, ranges, touched
        // pages, guards and transfer sources. Two planes per page pair.
        page_pairs
            .checked_mul(2 * 1024)
            .and_then(|n| n.checked_add(4096))
            .and_then(|n| n.checked_mul(bindings))
            .ok_or_else(|| Error::Limit("direct KV host binding extent".into()))
    }

    fn append_pair(
        &self,
        index: usize,
        zero: &Handle,
        page_bytes: usize,
    ) -> Result<([Handle; 2], [Handle; 2], usize, usize)> {
        let k = self
            .keys
            .plan
            .writes()
            .get(index)
            .ok_or_else(|| Error::State("direct KV key write absent".into()))?;
        let v = self
            .values
            .plan
            .writes()
            .get(index)
            .ok_or_else(|| Error::State("direct KV value write absent".into()))?;
        let offset = k.offset();
        let bytes = k.bytes();
        if offset != v.offset()
            || bytes != v.bytes()
            || !offset.is_multiple_of(self.row_bytes)
            || !bytes.is_multiple_of(self.row_bytes)
            || bytes == 0
            || offset.checked_add(bytes).is_none_or(|n| n > page_bytes)
        {
            return Err(Error::State("direct KV page append extent differs".into()));
        }
        let prior = |append: &ResidentPagedAppend, target: &ResidentLease| -> Result<Handle> {
            let copy = append
                .plan
                .copies()
                .iter()
                .find(|c| same_resident_lease(c.target(), target));
            match (offset, copy) {
                (0, None) => Ok(zero.clone()),
                (n, Some(c)) if n == c.bytes() => Ok(c.source().handle()),
                _ => Err(Error::State("direct KV COW prefix differs".into())),
            }
        };
        let base = offset / self.row_bytes;
        let rows = bytes / self.row_bytes;
        Ok((
            [
                prior(&self.keys, k.target())?,
                prior(&self.values, v.target())?,
            ],
            [k.target().handle(), v.target().handle()],
            base,
            rows,
        ))
    }

    /// Batch the common single-changed-page case with the original compact
    /// member append arithmetic. Crossing a page boundary remains the
    /// existing independently validated per-member path.
    ///
    /// # Safety
    /// The original flight owns the aggregate activation/status/zero views.
    /// Every member is private, and caller preserves member order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn enqueue_append_members_hip(
        members: &[&Self],
        flight: &ResidentSubmission<'_>,
        limits: rows::members::Limits,
        key: &Handle,
        packed: &Handle,
        status: &Handle,
        zero: &Handle,
        stride: usize,
        value_offset: usize,
    ) -> Result<Option<usize>> {
        let Some(first) = members.first() else {
            return Ok(None);
        };
        let (page_tokens, _, page_bytes) = first.direct_geometry()?;
        let service = first.keys.candidate.pool.service();
        let width = first.row_bytes / 2;
        let mut bindings = Vec::with_capacity(members.len());
        for member in members {
            let (page, _, bytes) = member.direct_geometry()?;
            if page != page_tokens
                || bytes != page_bytes
                || member.tokens != first.tokens
                || member.capacity != first.capacity
                || member.slot != first.slot
                || !Arc::ptr_eq(member.keys.candidate.pool.service(), service)
            {
                return Err(Error::State("direct KV append member geometry".into()));
            }
            if member.keys.plan.writes().len() != 1 || member.values.plan.writes().len() != 1 {
                return Ok(None);
            }
            let accesses = member.direct_accesses()?;
            flight.require_accesses(accesses.iter().map(|(lease, access)| (lease, *access)))?;
            let (prior, next, base, rows) = member.append_pair(0, zero, page_bytes)?;
            if rows != member.tokens {
                return Err(Error::State("direct KV member append rows".into()));
            }
            bindings.push((prior, next, base));
        }
        let priors = bindings
            .iter()
            .map(|(p, _, base)| rows::members::MemberKv {
                base: *base,
                keys: &p[0],
                values: &p[1],
            })
            .collect::<Vec<_>>();
        let targets = bindings
            .iter()
            .map(|(_, n, _)| [&n[0], &n[1]])
            .collect::<Vec<_>>();
        rows::members::launch_append_members(
            limits.on(service.client()),
            page_tokens,
            width,
            stride,
            value_offset,
            first.tokens,
            &priors,
            &targets,
            key,
            packed,
            status,
            true,
            None,
        )
    }

    /// Exactly the existing append kernel with a page-local frontier and
    /// source subviews. No prior full page is ever read by the append.
    ///
    /// # Safety
    /// The original armed flight owns the supplied exact input/status/zero
    /// views (including producer ordering); all root writes are private.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn enqueue_compact_append_hip(
        &self,
        flight: &ResidentSubmission<'_>,
        key: &Handle,
        packed: &Handle,
        status: &Handle,
        zero: &Handle,
        stride: usize,
        value_offset: usize,
    ) -> Result<usize> {
        let (page_tokens, _, page_bytes) = self.direct_geometry()?;
        let width = self.row_bytes / 2;
        if value_offset.checked_add(width).is_none_or(|n| n > stride)
            || stride
                .checked_mul(self.tokens)
                .and_then(|n| n.checked_mul(4))
                .is_none()
        {
            return Err(Error::State("direct KV append source geometry".into()));
        }
        let service = self.keys.candidate.pool.service();
        let client = service.client();
        let accesses = self.direct_accesses()?;
        flight.require_accesses(accesses.iter().map(|(lease, access)| (lease, *access)))?;
        let inputs = [
            (key, self.tokens * width * 4),
            (packed, self.tokens * stride * 4),
            (status, 4),
            (zero, 4),
        ];
        for (handle, bytes) in inputs {
            let range = BufferRange::new(handle)?;
            range.require_exact_len(bytes)?;
            if handle.service != client.service_id()
                || accesses.iter().any(|(lease, _)| {
                    BufferRange::new(&lease.handle()).is_ok_and(|page| range.overlaps(&page))
                })
            {
                return Err(Error::State(
                    "direct KV append input aliases page/foreign service".into(),
                ));
            }
        }
        let status_range = BufferRange::new(status)?;
        for h in [key, packed, zero] {
            if status_range.overlaps(&BufferRange::new(h)?) {
                return Err(Error::State("direct KV append status alias".into()));
            }
        }
        let kwrites = self.keys.plan.writes();
        let vwrites = self.values.plan.writes();
        if kwrites.len() != vwrites.len() {
            return Err(Error::State("direct KV plane write counts differ".into()));
        }
        // Build the exact page-local work before the first enqueue. The
        // original planner has already acquired every private target.
        let mut work = Vec::with_capacity(kwrites.len());
        let mut consumed = 0usize;
        for index in 0..kwrites.len() {
            let (prior, next, base, rows) = self.append_pair(index, zero, page_bytes)?;
            let source_rows = consumed
                .checked_add(rows)
                .filter(|n| *n <= self.tokens)
                .ok_or_else(|| Error::State("direct KV append source frontier".into()))?;
            let source = |h: &Handle, pitch: usize| {
                h.clone()
                    .offset_start((consumed * pitch * 4) as u64)
                    .offset_end(((self.tokens - source_rows) * pitch * 4) as u64)
            };
            work.push((
                prior,
                next,
                source(key, width),
                source(packed, stride),
                base,
                rows,
            ));
            consumed = source_rows;
        }
        if consumed != self.tokens {
            return Err(Error::State("direct KV append incomplete source".into()));
        }
        let dispatches = work.len();
        let words = page_bytes / 4;
        let arg = |h: &Handle, n| unsafe { BufferArg::from_raw_parts(h.clone(), n) };
        for (prior, next, k, v, base, rows) in work {
            let prior_words = if base == 0 { 1 } else { words };
            // The compact branch is bounded by the next view, not the
            // original logical capacity. Keep the existing cold kernel ID.
            unsafe {
                append_kv::launch_unchecked(
                    client,
                    CubeCount::Static(words.div_ceil(32) as u32, 1, 1),
                    CubeDim::new_1d(32),
                    arg(&prior[0], prior_words),
                    arg(&prior[1], prior_words),
                    arg(&k, rows * width),
                    arg(&v, rows * stride),
                    arg(&next[0], words),
                    arg(&next[1], words),
                    arg(status, 1),
                    base as u32,
                    rows as u32,
                    value_offset as u32,
                    width,
                    stride,
                    self.capacity,
                    true,
                );
            }
        }
        debug_assert_eq!(page_tokens * self.row_bytes, page_bytes);
        Ok(dispatches)
    }

    fn append_page_handles(&self, pages: &mut Vec<Handle>) -> Result<()> {
        for append in [&self.keys, &self.values] {
            for i in 0..append.candidate.page_count() {
                let (lease, _) = append
                    .candidate
                    .page(i)
                    .ok_or_else(|| Error::State("direct KV candidate page absent".into()))?;
                pages.push(lease.handle());
            }
        }
        Ok(())
    }

    /// Bind all member page addresses once. The original flight must already
    /// own the page access plan, table and every supplied activation view.
    #[allow(clippy::too_many_arguments)]
    unsafe fn bind_page_table<'a>(
        service: &ResidentService,
        flight: &mut ResidentSubmission<'_>,
        native: &Arc<PreparedHipNative>,
        host: &Arc<HostWorkspace>,
        pages: Vec<Handle>,
        page_bytes: usize,
        whole: Handle,
        views: impl IntoIterator<Item = &'a Handle>,
    ) -> Result<()> {
        let table_range = BufferRange::new(&whole)?;
        for h in views {
            let range = BufferRange::new(h)?;
            if table_range.overlaps(&range)
                || pages
                    .iter()
                    .any(|p| BufferRange::new(p).is_ok_and(|page| page.overlaps(&range)))
            {
                return Err(Error::State(
                    "direct KV attention view aliases page/table".into(),
                ));
            }
        }
        flight.retain_completion_owner(host.clone())?;
        flight.retain_completion_owner(native.clone())?;
        let guards =
            unsafe { native.bind_read_addresses(service.client(), pages, page_bytes, whole) }
                .map_err(|e| Error::State(format!("direct KV address table: {e}")))?;
        flight.retain_completion_owner(Arc::new(guards))?;
        Ok(())
    }

    /// One table transfer for an independent member query tile traversal.
    /// The per-member score extents remain compact and disjoint.
    /// Return None only before enqueue when the prepared table/scratch
    /// cannot hold the actual members.
    ///
    /// # Safety
    /// Same original flight, private append completed in queue order,
    /// disjoint admitted activation views in member order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn enqueue_attention_members_hip(
        members: &[&Self],
        flight: &mut ResidentSubmission<'_>,
        native: &Arc<PreparedHipNative>,
        host: &Arc<HostWorkspace>,
        table: &ResidentLease,
        query_heads: usize,
        query: &Handle,
        output: &Handle,
        scores: &Handle,
        status: &Handle,
        zero: &Handle,
        packed_query: Option<&Handle>,
    ) -> Result<Option<usize>> {
        let Some(first) = members.first() else {
            return Ok(None);
        };
        let (page_tokens, _, page_bytes) = first.direct_geometry()?;
        let service = first.keys.candidate.pool.service();
        let kv_heads = first.row_bytes / (2 * 256);
        let geometry =
            rows::Geometry::new(query_heads, kv_heads, first.capacity)?.with_compact_kv(true);
        if !geometry.native_grouped()
            || !zerogravity_core::provider::is_cohort_width(members.len())
            || members.len() > 8
        {
            return Ok(None);
        }
        if host.source_identity() != service.source_identity()
            || table.role() != BufferRole::Scratch
        {
            return Err(Error::State(
                "direct KV member table admission differs".into(),
            ));
        }
        let mut frontiers = Vec::with_capacity(members.len());
        let mut table_bytes = 0usize;
        let mut score_words = 0usize;
        let mut host_bytes = 0usize;
        for member in members {
            let (page, tokens, bytes) = member.direct_geometry()?;
            if page != page_tokens
                || bytes != page_bytes
                || member.capacity != first.capacity
                || member.slot != first.slot
                || !Arc::ptr_eq(member.keys.candidate.pool.service(), service)
            {
                return Err(Error::State("direct KV attention member geometry".into()));
            }
            if member.tokens != first.tokens || member.tokens > 64 {
                return Ok(None);
            }
            frontiers.push(tokens);
            table_bytes += member.direct_table_bytes()?;
            score_words += tokens * query_heads;
            host_bytes += member.direct_binding_host_bytes()?;
        }
        // Avoid trading the original grouped K reuse for fewer launches.
        // At large frontiers a complete member tile may no longer fit.
        let score_rows = geometry.paged_score_tile_rows(
            first.tokens,
            frontiers.iter().copied().max().unwrap_or(0),
            packed_query.is_some(),
        );
        if table_bytes > table.bytes()
            || table_bytes / 8 > 4096
            || score_words as u64 * 4 * score_rows as u64 > scores.size_in_used()
        {
            return Ok(None);
        }
        if host_bytes > host.bytes() {
            return Err(Error::State(
                "direct KV member host admission differs".into(),
            ));
        }
        flight.require_accesses([(table, DeviceAccess::Write)])?;
        let mut pages = Vec::with_capacity(table_bytes / 8);
        for member in members {
            let accesses = member.direct_accesses()?;
            flight.require_accesses(accesses.iter().map(|(lease, access)| (lease, *access)))?;
            member.append_page_handles(&mut pages)?;
        }
        let whole = table.view(0, table_bytes)?;
        unsafe {
            Self::bind_page_table(
                service,
                flight,
                native,
                host,
                pages,
                page_bytes,
                whole.clone(),
                [query, output, scores, status, zero]
                    .into_iter()
                    .chain(packed_query),
            )?;
            Ok(Some(
                1 + rows::members::launch_paged_members(
                    service.client(),
                    geometry,
                    page_tokens,
                    &frontiers,
                    first.tokens,
                    query,
                    &whole,
                    output,
                    scores,
                    status,
                    zero,
                    packed_query,
                )?,
            ))
        }
    }

    /// Produce a flight-local address table and immediately consume it with
    /// exact ordered attention. Retain the actual backing guards before
    /// enqueueing any indirect read. No address escapes this adapter.
    ///
    /// # Safety
    /// The compact append has already been enqueued on this same stream.
    /// The original flight owns query/score/output/status/zero and optional
    /// packed Q views. The host charge covers all simultaneous direct bindings.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn enqueue_attention_hip(
        &self,
        flight: &mut ResidentSubmission<'_>,
        native: &Arc<PreparedHipNative>,
        host: &Arc<HostWorkspace>,
        table: &ResidentLease,
        query_heads: usize,
        query: &Handle,
        output: &Handle,
        scores: &Handle,
        status: &Handle,
        zero: &Handle,
        packed_query: Option<&Handle>,
    ) -> Result<usize> {
        let (page_tokens, tokens, page_bytes) = self.direct_geometry()?;
        let service = self.keys.candidate.pool.service();
        let kv_heads = self.row_bytes / (2 * 256);
        let geometry =
            rows::Geometry::new(query_heads, kv_heads, self.capacity)?.with_compact_kv(true);
        if !geometry.native_grouped()
            || host.source_identity() != service.source_identity()
            || host.bytes() < self.direct_binding_host_bytes()?
            || table.role() != BufferRole::Scratch
            || table.bytes() < self.direct_table_bytes()?
        {
            return Err(Error::Unsupported(
                "direct KV attention admission/geometry".into(),
            ));
        }
        let accesses = self.direct_accesses()?;
        flight.require_accesses(accesses.iter().map(|(lease, access)| (lease, *access)))?;
        flight.require_accesses([(table, DeviceAccess::Write)])?;
        let table_bytes = self.direct_table_bytes()?;
        let whole = table.view(0, table_bytes)?;
        let key_table = table.view(0, table_bytes / 2)?;
        let value_table = table.view(table_bytes / 2, table_bytes / 2)?;
        let mut pages = Vec::with_capacity(table_bytes / 8);
        self.append_page_handles(&mut pages)?;
        unsafe {
            Self::bind_page_table(
                service,
                flight,
                native,
                host,
                pages,
                page_bytes,
                whole,
                [query, output, scores, status, zero]
                    .into_iter()
                    .chain(packed_query),
            )?;
        }
        // Native table producer is one ordered transfer. Count it along with
        // actual attention commands rather than concealing it as a free view.
        Ok(1 + unsafe {
            rows::launch_active_paged(
                service.client(),
                geometry,
                tokens - self.tokens,
                self.tokens,
                page_tokens,
                query,
                &key_table,
                &value_table,
                output,
                scores,
                status,
                zero,
                packed_query,
            )?
        })
    }
}

#[cfg(all(test, feature = "qwen-source-qualification"))]
mod witness;
#[cfg(all(test, feature = "qwen-source-qualification"))]
pub(crate) use witness::{direct_kv_catalogue, direct_kv_witness};
