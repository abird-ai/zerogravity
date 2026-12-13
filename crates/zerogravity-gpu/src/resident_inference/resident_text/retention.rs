//! Cold-ordered prefix victims under actual direct-pool pressure.
//! Predictions only: the original owners still retire and allocate backing.
use super::*;
use crate::resident_inference::state_pool::{HybridPooledStates, PooledStateStorage};
use std::collections::BTreeMap;
use zerogravity_core::device_events::{BufferLeaseId, DeviceBackingId};

const MAX_CHECKPOINTS: usize = 8;

#[derive(Clone, Copy, Default)]
struct Slots {
    vectors: usize,
    pages: usize,
}

struct PoolFit {
    demand: Slots,
    pool: ResidentTextPagedPoolSnapshot,
    remaining_bytes: usize,
}
impl PoolFit {
    fn fits(&self, gain: Slots) -> bool {
        let p = self.pool;
        let vectors = p.vector_idle_sets + gain.vectors;
        let pages = p.idle_pages + gain.pages;
        self.demand.vectors <= p.max_vector_sets - p.vector_allocated_sets + vectors
            && self.demand.pages <= p.max_pages - p.allocated_pages + pages
            && self
                .demand
                .vectors
                .saturating_sub(vectors)
                .checked_mul(p.vector_set_bytes)
                .and_then(|bytes| {
                    bytes.checked_add(
                        self.demand
                            .pages
                            .saturating_sub(pages)
                            .checked_mul(p.page_bytes)?,
                    )
                })
                .is_some_and(|bytes| bytes <= self.remaining_bytes)
    }
}

struct CacheLease<'a> {
    lease: &'a ResidentLease,
    refs: usize,
    owners: u8,
    page: bool,
}
struct CacheSet {
    planes: usize,
    observed: usize,
    owners: u8,
    eligible: bool,
    page: bool,
}

impl ResidentTextModel {
    fn direct_prefix_pool(&self) -> Result<Option<&HybridPooledStates>> {
        if !self.supports_cached_continuations() {
            return Ok(None);
        }
        self.inner.service.ensure_usable()?;
        let states = self
            .inner
            .state_pool
            .get()
            .ok_or_else(|| Error::State("prefix pressure state pool absent".into()))?;
        match &states.storage {
            PooledStateStorage::Hybrid(pools) if pools.staging_pool.is_none() => Ok(Some(pools)),
            _ => Err(Error::State("prefix pressure direct pool absent".into())),
        }
    }

    fn prefix_pool_fit(&self, spans: &[(usize, usize)]) -> Result<Option<PoolFit>> {
        let Some(pools) = self.direct_prefix_pool()? else {
            return Ok(None);
        };
        let plan = &pools.plan;
        if spans.is_empty() || spans.len() > self.admission.max_sessions {
            return Err(Error::Limit("prefix pressure row count".into()));
        }
        let mut demand = Slots {
            vectors: spans.len(),
            pages: 0,
        };
        // Empty span = new zero-frontier session. Every append needs a
        // private vector set plus a replacement partial tail and new pages.
        let kv_planes = plan.staging_layout.len();
        for &(base, tokens) in spans {
            if tokens > plan.max_append_tokens
                || (tokens == 0 && base != 0)
                || base
                    .checked_add(tokens)
                    .is_none_or(|end| end > self.inner.capacity)
            {
                return Err(Error::Limit("prefix pressure append extent".into()));
            }
            if tokens != 0 {
                let pages =
                    (base % plan.page_tokens + tokens).div_ceil(plan.page_tokens) * kv_planes;
                demand.pages = demand
                    .pages
                    .checked_add(pages)
                    .ok_or_else(|| Error::Limit("prefix pressure page demand".into()))?;
            }
        }
        let pool = self
            .paged_pool_snapshot()?
            .ok_or_else(|| Error::State("prefix pressure pool observation absent".into()))?;
        Ok(Some(PoolFit {
            demand,
            pool,
            remaining_bytes: self.inner.service.remaining_capacity()?,
        }))
    }

    /// Actual slot and fresh-backing feasibility, re-observed after eviction.
    /// A successful observation is not a reservation; checkout remains authoritative.
    pub fn prefix_pool_fits(&self, spans: &[(usize, usize)]) -> Result<bool> {
        Ok(self
            .prefix_pool_fit(spans)?
            .is_some_and(|fit| fit.fits(Slots::default())))
    }

    /// Inspect only bounded cache-owned snapshots (None for pinned/host
    /// placements), in the caller's eviction
    /// order. No normal-token-path inspection or persistent reference ledger.
    /// Return the coldest sufficient group; if none can help, keep the cache.
    pub fn prefix_pressure_victims(
        &self,
        snapshots: &[Option<&ResidentTextSnapshot>],
        spans: &[(usize, usize)],
    ) -> Result<Vec<usize>> {
        self.prefix_pressure_victims_by_cost(snapshots, spans, |_| (0, 0))
    }

    /// Apply an advisory semantic cost only to physically sufficient groups.
    /// Compare (protected loss, replay units), with cold order for ties.
    /// Actual owners still retire and fit must be observed again.
    /// Zero cost preserves the cold-order control.
    pub fn prefix_pressure_victims_by_cost(
        &self,
        snapshots: &[Option<&ResidentTextSnapshot>],
        spans: &[(usize, usize)],
        mut cost: impl FnMut(u8) -> (u32, usize),
    ) -> Result<Vec<usize>> {
        let Some(fit) = self.prefix_pool_fit(spans)? else {
            return Ok(Vec::new());
        };
        if fit.fits(Slots::default()) || snapshots.is_empty() {
            return Ok(Vec::new());
        }
        let gains = self.prefix_retirement_gains(snapshots)?;
        let limit = 1usize << snapshots.len();
        let eligible = snapshots
            .iter()
            .enumerate()
            .fold(0usize, |mask, (i, value)| {
                if value.is_some_and(|s| Arc::strong_count(&s.0) == 1) {
                    mask | (1 << i)
                } else {
                    mask
                }
            });
        let mut best = ((u32::MAX, usize::MAX), 0usize);
        for (mask, &gain) in gains.iter().enumerate().take(limit).skip(1) {
            if mask & !eligible != 0 || !fit.fits(gain) {
                continue;
            }
            let candidate = (cost(mask as u8), mask);
            if best.1 == 0 || candidate < best {
                best = candidate;
                if best.0 == (0, 0) {
                    break;
                }
            }
        }
        Ok((0..snapshots.len())
            .filter(|&index| best.1 & (1 << index) != 0)
            .collect())
    }

    /// Choose one cold cache-only root predicted to release actual original
    /// pool backing. None denotes an unavailable, pinned or host placement.
    /// Actual retirement must still be observed after the owner's release.
    pub fn prefix_demotion_candidate(
        &self,
        snapshots: &[Option<&ResidentTextSnapshot>],
    ) -> Result<Option<usize>> {
        let gains = self.prefix_retirement_gains(snapshots)?;
        Ok((0..snapshots.len()).find(|&i| {
            let gain = gains[1 << i];
            gain.vectors != 0 || gain.pages != 0
        }))
    }

    /// Advisory idle placement rank: prefer roots without actual reuse,
    /// then greater independently reusable original backing. Do not count
    /// shared pages unless removing this singleton really retires them.
    /// Cold order breaks ties; physical ownership still decides retirement.
    pub fn prefix_demotion_candidate_by_value(
        &self,
        snapshots: &[Option<&ResidentTextSnapshot>],
        reused: impl Fn(usize) -> bool,
    ) -> Result<Option<usize>> {
        self.ranked_prefix_demotion(snapshots, reused, false)
    }

    /// Same best root, but only if its predicted release exceeds the
    /// current idle supply of pages or vector sets. Not a fit guarantee.
    pub fn prefix_demotion_candidate_beyond_idle(
        &self,
        snapshots: &[Option<&ResidentTextSnapshot>],
        reused: impl Fn(usize) -> bool,
    ) -> Result<Option<usize>> {
        self.ranked_prefix_demotion(snapshots, reused, true)
    }

    fn ranked_prefix_demotion(
        &self,
        snapshots: &[Option<&ResidentTextSnapshot>],
        reused: impl Fn(usize) -> bool,
        require_idle_shortfall: bool,
    ) -> Result<Option<usize>> {
        let gains = self.prefix_retirement_gains(snapshots)?;
        let Some(pool) = self.paged_pool_snapshot()? else {
            return Ok(None);
        };
        Ok((0..snapshots.len())
            .filter_map(|index| {
                let gain = gains[1 << index];
                let bytes = gain
                    .pages
                    .saturating_mul(pool.page_bytes)
                    .saturating_add(gain.vectors.saturating_mul(pool.vector_set_bytes));
                (bytes != 0).then_some((reused(index), std::cmp::Reverse(bytes), index))
            })
            .min()
            .map(|(_, _, index)| index)
            .filter(|&index| {
                let gain = gains[1 << index];
                !require_idle_shortfall
                    || gain.pages > pool.idle_pages
                    || gain.vectors > pool.vector_idle_sets
            }))
    }

    fn prefix_retirement_gains(
        &self,
        snapshots: &[Option<&ResidentTextSnapshot>],
    ) -> Result<[Slots; 1 << MAX_CHECKPOINTS]> {
        if snapshots.len() > MAX_CHECKPOINTS {
            return Err(Error::Limit(
                "direct prefix pressure checkpoint population".into(),
            ));
        }
        let Some(pools) = self.direct_prefix_pool()? else {
            return Ok([Slots::default(); 1 << MAX_CHECKPOINTS]);
        };
        let count = snapshots
            .iter()
            .flatten()
            .try_fold(0usize, |total, snapshot| {
                if !std::ptr::eq(self, snapshot.0.scope.model.as_ref()) {
                    return Err(Error::State("prefix pressure foreign snapshot".into()));
                }
                snapshot
                    .0
                    .inner
                    .domains
                    .iter()
                    .try_fold(total, |n, domain| {
                        n.checked_add(domain.leases.len())
                            .ok_or_else(|| Error::Limit("prefix pressure metadata count".into()))
                    })
            })?;
        // Two bounded temporary maps, with conservative node/allocator overhead.
        // Never allocate this on lookup, publication or ordinary decoding.
        let bytes = count
            .checked_mul(256)
            .and_then(|n| n.checked_add(CONTROL_BYTES))
            .ok_or_else(|| Error::Limit("prefix pressure metadata extent".into()))?;
        let _workspace = match self
            .prepared
            .model()
            .source()
            .reserve_backend_workspace(bytes)
        {
            Ok(workspace) => workspace,
            Err(Error::Resource(_)) => return Ok([Slots::default(); 1 << MAX_CHECKPOINTS]),
            Err(error) => return Err(error),
        };
        fn record<'a>(
            leases: &mut BTreeMap<BufferLeaseId, CacheLease<'a>>,
            lease: &'a ResidentLease,
            index: usize,
            page: bool,
        ) {
            let entry = leases.entry(lease.id()).or_insert(CacheLease {
                lease,
                refs: 0,
                owners: 0,
                page,
            });
            entry.refs += 1;
            entry.owners |= 1 << index;
        }
        let mut leases = BTreeMap::<BufferLeaseId, CacheLease<'_>>::new();
        for (index, snapshot) in snapshots.iter().enumerate() {
            // An escaping lookup/snapshot pins its complete owner. Exclude it
            // from the candidate set; other snapshots sharing its backing
            // will also fail the lease coverage hint below.
            let Some(snapshot) = snapshot else {
                continue;
            };
            if Arc::strong_count(&snapshot.0) != 1 {
                continue;
            }
            for domain in &snapshot.0.inner.domains {
                let page = domain.paged_kv.is_some();
                let mut visit = |lease| record(&mut leases, lease, index, page);
                // Enumerate actual borrowed references, including the second
                // owner in a vector binding or the immutable page table.
                for lease in &domain.leases {
                    visit(lease);
                }
                match &domain.buffers {
                    StateBuffers::Vector(value) => visit(value.original_lease()?),
                    StateBuffers::PagedKv => domain.paged_kv()?.visit_leases(visit)?,
                    _ => return Err(Error::State("prefix pressure noncanonical domain".into())),
                }
            }
        }
        let mut sets = BTreeMap::<DeviceBackingId, CacheSet>::new();
        for entry in leases.into_values() {
            let pool = if entry.page {
                pools.page_pool.backing_pool()
            } else {
                pools.vector_pool.as_ref()
            };
            let (key, planes, eligible) = entry.lease.pool_retirement_hint(pool, entry.refs)?;
            let set = sets.entry(key).or_insert(CacheSet {
                planes,
                observed: 0,
                owners: 0,
                eligible: true,
                page: entry.page,
            });
            if set.planes != planes || set.page != entry.page {
                return Err(Error::State(
                    "prefix pressure pool set identity differs".into(),
                ));
            }
            set.observed += 1;
            set.owners |= entry.owners;
            set.eligible &= eligible;
        }

        // At most eight retained roots: a mask identifies all cache references
        // that must be removed together to release one original complete set.
        // Unique shared pages are counted once, only with full view coverage.
        let mut gains = [Slots::default(); 1 << MAX_CHECKPOINTS];
        for set in sets
            .into_values()
            .filter(|set| set.eligible && set.observed == set.planes)
        {
            let gain = &mut gains[set.owners as usize];
            if set.page {
                gain.pages += 1;
            } else {
                gain.vectors += 1;
            }
        }
        // Sum subset gains. Numeric order preserves the coldest sufficient
        // group and skips unrelated or pinned entries; no speculative credit.
        let limit = 1usize << snapshots.len();
        for bit in 0..snapshots.len() {
            for mask in 1..limit {
                if mask & (1 << bit) != 0 {
                    let earlier = gains[mask ^ (1 << bit)];
                    gains[mask].vectors += earlier.vectors;
                    gains[mask].pages += earlier.pages;
                }
            }
        }
        Ok(gains)
    }
}
