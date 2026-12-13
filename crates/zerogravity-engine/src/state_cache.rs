//! Bounded semantic prefix lookup for complete-domain state snapshots.
//!
//! This module never decides that a payload is physically restorable. Callers
//! supply an exact typed compatibility key and retain the payload's
//! source/schema/completion authority. A cache hit is therefore only a candidate
//! for the caller's existing full-domain validation/restore path.

use crate::{Error, Result};
use std::{
    collections::VecDeque,
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

/// Explicit authorization domain for cross-request prefix reuse.
///
/// The engine never derives this from model/source equality. A trusted caller
/// must opt in by supplying a nonzero scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrefixSharingScope(ScopeIdentity);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ScopeIdentity {
    Caller(NonZeroU64),
    Issued(NonZeroU64),
}

impl PrefixSharingScope {
    pub fn new(value: u64) -> Result<Self> {
        NonZeroU64::new(value)
            .map(|id| Self(ScopeIdentity::Caller(id)))
            .ok_or_else(|| Error::State("prefix sharing scope must be nonzero".into()))
    }

    /// A new process-local authorization domain, disjoint from caller IDs.
    /// Use at trusted listener creation, never derive it from request data.
    pub fn fresh() -> Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| Error::Limit("prefix sharing scope exhausted".into()))?;
        Ok(Self(ScopeIdentity::Issued(
            NonZeroU64::new(id).expect("nonzero issued scope"),
        )))
    }

    /// Numeric component only; equality also includes the issuance namespace.
    pub const fn get(self) -> u64 {
        match self.0 {
            ScopeIdentity::Caller(id) | ScopeIdentity::Issued(id) => id.get(),
        }
    }
}

/// Original owner's exact state compatibility and explicit sharing scope.
/// The cache never interprets the key or grants restore/publication authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixCompatibility<K> {
    state: K,
    sharing: PrefixSharingScope,
}

impl<K> PrefixCompatibility<K> {
    pub fn new(state: K, sharing: PrefixSharingScope) -> Self {
        Self { state, sharing }
    }
    pub fn state(&self) -> &K {
        &self.state
    }
}

struct PrefixEntry<U, T, K> {
    compatibility: PrefixCompatibility<K>,
    units: Arc<[U]>,
    payload: Arc<T>,
    weight: usize,
    last_used: Option<Instant>,
    // Recompute protection, or actual reuse evidence for explicit cold
    // tier placement. Neither is an authoritative physical pin.
    protected: bool,
}

/// One immutable cache hit. frontier is the number of matched semantic units.
pub struct PrefixHit<T> {
    pub frontier: usize,
    pub payload: Arc<T>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixCacheEviction {
    pub entries: usize,
    pub weight: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixCacheSnapshot {
    pub entries: usize,
    pub weight: usize,
    pub max_entries: usize,
    pub max_weight: usize,
}

/// One required state domain's exact prefix checkpoint policy.
///
/// Every zero-based frontier that is a multiple of `checkpoint_alignment`
/// through `retained_through` is restorable. The backend owns the actual
/// checkpoint payloads; this type only reconciles their semantic frontiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixDomainCheckpoint {
    retained_through: usize,
    checkpoint_alignment: NonZeroUsize,
}

impl PrefixDomainCheckpoint {
    pub fn new(retained_through: usize, checkpoint_alignment: usize) -> Result<Self> {
        let checkpoint_alignment = NonZeroUsize::new(checkpoint_alignment)
            .ok_or_else(|| Error::Limit("prefix checkpoint alignment must be positive".into()))?;
        Ok(Self {
            retained_through,
            checkpoint_alignment,
        })
    }

    pub const fn retained_through(self) -> usize {
        self.retained_through
    }

    pub const fn checkpoint_alignment(self) -> usize {
        self.checkpoint_alignment.get()
    }
}

/// Largest exact frontier legal for every required domain and the request.
///
/// This is allocation-free and monotone in `requested`: it first caps by the
/// least retained domain frontier, then rounds down to the least common
/// multiple of every domain's checkpoint alignment. If that common alignment
/// exceeds the cap, only the empty frontier is common.
pub fn reconcile_prefix_frontier(
    requested: usize,
    domains: &[PrefixDomainCheckpoint],
) -> Result<usize> {
    let mut cap = requested;
    for domain in domains {
        cap = cap.min(domain.retained_through());
    }
    if domains.is_empty() {
        return Err(Error::State(
            "prefix reconciliation requires at least one state domain".into(),
        ));
    }
    if cap == 0 {
        return Ok(0);
    }

    let mut common_alignment = 1usize;
    for domain in domains {
        let alignment = domain.checkpoint_alignment();
        if alignment > cap {
            return Ok(0);
        }
        let divisor = gcd(common_alignment, alignment);
        let reduced = common_alignment / divisor;
        if reduced > cap / alignment {
            return Ok(0);
        }
        common_alignment = reduced * alignment;
    }
    Ok(cap - cap % common_alignment)
}

fn gcd(mut left: usize, mut right: usize) -> usize {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left
}

/// Replacement policy for a bounded semantic cache, not a physical allocator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PrefixCachePolicy {
    Fifo,
    #[default]
    Lru,
    /// Bounded marginal replay units; recency breaks equal-value ties.
    Recompute,
    /// Keep a bounded segment of actually reused checkpoints ahead of probation.
    #[serde(rename = "recompute-protected")]
    RecomputeProtected,
    /// Reuse protection ages with admitted publications as well as reuse.
    #[serde(rename = "recompute-aged")]
    RecomputeAged,
}
impl PrefixCachePolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fifo => "fifo",
            Self::Lru => "lru",
            Self::Recompute => "recompute",
            Self::RecomputeProtected => "recompute-protected",
            Self::RecomputeAged => "recompute-aged",
        }
    }

    pub const fn uses_replay_cost(self) -> bool {
        matches!(
            self,
            Self::Recompute | Self::RecomputeProtected | Self::RecomputeAged
        )
    }

    const fn protects_reuse(self) -> bool {
        matches!(self, Self::RecomputeProtected | Self::RecomputeAged)
    }
}

/// Cold model-owned controls. None selects the backend's existing Auto policy;
/// a positive entry count is an upper bound, not guaranteed physical capacity.
/// Zero disables retention. Idle seconds zero disables expiry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct PrefixRetention {
    pub policy: Option<PrefixCachePolicy>,
    pub max_entries: Option<usize>,
    pub idle_secs: u64,
    /// Explicit retained RAM quota; zero preserves resident-only behavior.
    pub host_mib: usize,
    /// Soft resident placement target, bounded by the total entry limit.
    pub resident_entries: Option<usize>,
    /// Explicit bounded promotion in selected fair prefill work.
    pub live_promotion: bool,
}
impl PrefixRetention {
    pub const MAX_EXPLICIT_ENTRIES: usize = 8;

    pub fn validate(self) -> Result<()> {
        if self
            .max_entries
            .is_some_and(|n| n > Self::MAX_EXPLICIT_ENTRIES)
        {
            return Err(Error::InvalidInput(
                "prefix cache entries must be auto or 0..=8".into(),
            ));
        }
        if self.policy.is_some_and(PrefixCachePolicy::uses_replay_cost) && self.host_mib != 0 {
            return Err(Error::InvalidInput(
                "recompute prefix retention currently requires resident-only backing".into(),
            ));
        }
        if self.host_mib.checked_mul(1024 * 1024).is_none()
            || self.host_mib > 1_048_576
            || (self.host_mib != 0 && self.max_entries == Some(0))
            || (self.live_promotion && self.host_mib == 0)
            || self.resident_entries.is_some_and(|n| {
                self.host_mib == 0
                    || n == 0
                    || n > self.max_entries.unwrap_or(Self::MAX_EXPLICIT_ENTRIES)
            })
        {
            return Err(Error::InvalidInput(
                "invalid prefix RAM quota or resident entry target".into(),
            ));
        }
        Ok(())
    }

    pub fn requires_cache(self) -> bool {
        self.max_entries != Some(0)
            && (self.policy.is_some()
                || self.max_entries.is_some()
                || self.idle_secs != 0
                || self.host_mib != 0)
    }

    pub fn host_bytes(self) -> usize {
        // Validated at cold admission.
        self.host_mib.saturating_mul(1024 * 1024)
    }

    pub fn resident_target(self, admitted: usize) -> usize {
        if self.host_mib == 0 {
            return admitted;
        }
        self.resident_entries
            .unwrap_or((admitted / 2).max(1))
            .min(admitted)
    }

    pub fn entry_bound(self, admitted: usize) -> usize {
        self.max_entries.map_or(admitted, |n| n.min(admitted))
    }

    pub fn idle_timeout(self) -> Option<Duration> {
        (self.idle_secs != 0).then(|| Duration::from_secs(self.idle_secs))
    }
}

/// Advisory replay loss for the existing bounded, resident semantic cache.
/// Built only at eviction pressure. Each removed frontier is priced as one
/// possible revisit, less its longest surviving compatible predecessor.
/// Units are not time, physical bytes, future request probabilities or
/// permission to restore. No retained index or payload references.
pub struct PrefixReplayCosts {
    frontiers: [usize; PrefixRetention::MAX_EXPLICIT_ENTRIES],
    predecessors: [u8; PrefixRetention::MAX_EXPLICIT_ENTRIES],
    incoming: [usize; PrefixRetention::MAX_EXPLICIT_ENTRIES],
    protected: u8,
}

impl PrefixReplayCosts {
    /// Compare protected-root losses before marginal replay units.
    /// Ordinary recompute has an empty protected segment.
    pub fn eviction_cost(&self, victims: u8) -> (u32, usize) {
        (
            (victims & self.protected).count_ones(),
            self.lost_units(victims),
        )
    }

    pub fn lost_units(&self, victims: u8) -> usize {
        let mut loss = 0usize;
        for (i, &frontier) in self.frontiers.iter().enumerate() {
            if victims & (1 << i) == 0 {
                continue;
            }
            let mut survivor = self.incoming[i];
            let mut candidates = self.predecessors[i] & !victims;
            while candidates != 0 {
                let j = candidates.trailing_zeros() as usize;
                survivor = survivor.max(self.frontiers[j]);
                candidates &= candidates - 1;
            }
            loss = loss.saturating_add(frontier - survivor);
        }
        loss
    }
}

/// Small bounded cache for complete-domain prefix candidates.
///
/// The deque is in eviction order. Lookup is a bounded linear scan with no
/// allocation; the longest exact prefix wins. Except under FIFO, a successful
/// restore moves the still-retained entry to the newest end. Recompute uses
/// cold order for equal marginal replay loss. RecomputeProtected additionally
/// prefers keeping actually reused roots, capped at half the admitted entries.
/// RecomputeAged clears protection outside the newest half of all entries
/// after an admitted publication or successful reuse.
/// Physical payload ownership and reclamation remain with the backend.
pub struct PrefixCache<U, T, K> {
    entries: VecDeque<PrefixEntry<U, T, K>>,
    max_entries: usize,
    max_weight: usize,
    weight: usize,
    policy: PrefixCachePolicy,
    idle_timeout: Option<Duration>,
    publication: u64,
}

impl<U: Eq, T, K: Eq> PrefixCache<U, T, K> {
    /// Cache-owned backing and semantic unit arrays, excluding payload owners.
    /// The caller bounds total retained units plus an incoming insertion.
    /// Arc/control and allocator rounding have a conservative small allowance.
    pub fn storage_bytes(max_entries: usize, peak_units: usize) -> Result<usize> {
        max_entries
            .checked_mul(std::mem::size_of::<PrefixEntry<U, T, K>>())
            .and_then(|slots| {
                max_entries
                    .checked_add(1)?
                    .checked_mul(64)?
                    .checked_add(slots)
            })
            .and_then(|bytes| {
                peak_units
                    .checked_mul(std::mem::size_of::<U>())?
                    .checked_add(bytes)
            })
            .and_then(|bytes| bytes.checked_add(64))
            .ok_or_else(|| Error::Limit("prefix cache storage overflow".into()))
    }

    pub fn new(max_entries: usize, max_weight: usize) -> Result<Self> {
        Self::with_policy(max_entries, max_weight, PrefixCachePolicy::default())
    }

    pub fn with_policy(
        max_entries: usize,
        max_weight: usize,
        policy: PrefixCachePolicy,
    ) -> Result<Self> {
        Self::with_idle_timeout(max_entries, max_weight, policy, None)
    }

    pub fn with_idle_timeout(
        max_entries: usize,
        max_weight: usize,
        policy: PrefixCachePolicy,
        idle_timeout: Option<Duration>,
    ) -> Result<Self> {
        if max_entries == 0 || max_weight == 0 {
            return Err(Error::Limit(
                "prefix cache requires positive entry and weight bounds".into(),
            ));
        }
        if policy.uses_replay_cost() && max_entries > PrefixRetention::MAX_EXPLICIT_ENTRIES {
            return Err(Error::Limit(
                "recompute prefix retention requires at most eight entries".into(),
            ));
        }
        Ok(Self {
            entries: VecDeque::with_capacity(max_entries),
            max_entries,
            max_weight,
            weight: 0,
            policy,
            idle_timeout: idle_timeout.filter(|duration| !duration.is_zero()),
            publication: 0,
        })
    }

    /// Changes only after inserting a complete candidate. Removing or
    /// touching entries cannot turn a previous exact miss into a hit.
    /// A hint for untouched rows, never a state or physical owner identity.
    pub fn publication(&self) -> u64 {
        self.publication
    }

    pub fn idle_timeout(&self) -> Option<Duration> {
        self.idle_timeout
    }

    /// Lazy, bounded expiry on cache access or physical pressure. No clock
    /// reads when disabled, and no periodic thread or per-token sweep.
    pub fn expire_idle(&mut self) -> PrefixCacheEviction {
        match self.idle_timeout {
            Some(timeout) => self.expire_at(Instant::now(), timeout),
            None => PrefixCacheEviction::default(),
        }
    }

    fn expire_at(&mut self, now: Instant, timeout: Duration) -> PrefixCacheEviction {
        let mut eviction = PrefixCacheEviction::default();
        self.entries.retain(|entry| {
            if entry
                .last_used
                .is_some_and(|used| now.saturating_duration_since(used) >= timeout)
            {
                eviction.entries += 1;
                eviction.weight += entry.weight;
                false
            } else {
                true
            }
        });
        self.weight -= eviction.weight;
        eviction
    }

    pub fn policy(&self) -> PrefixCachePolicy {
        self.policy
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn weight(&self) -> usize {
        self.weight
    }

    pub fn snapshot(&self) -> PrefixCacheSnapshot {
        PrefixCacheSnapshot {
            entries: self.entries.len(),
            weight: self.weight,
            max_entries: self.max_entries,
            max_weight: self.max_weight,
        }
    }

    /// Advisory logical headroom for optional retention. Does not reserve
    /// physical backing, metadata, or any future insertion.
    pub fn fits_without_eviction(&self, entries: usize, weight: usize) -> bool {
        self.entries
            .len()
            .checked_add(entries)
            .is_some_and(|n| n <= self.max_entries)
            && self
                .weight
                .checked_add(weight)
                .is_some_and(|n| n <= self.max_weight)
    }

    /// Conservative survivors of one ordinary cold-order insertion.
    /// Ignores duplicate replacement (which can only reduce eviction).
    /// Not a reservation or prediction of later publications/pressure.
    pub fn cold_admission_survivors(
        &self,
        weight: usize,
    ) -> Option<impl ExactSizeIterator<Item = &Arc<T>>> {
        if self.policy.uses_replay_cost() || weight == 0 || weight > self.max_weight {
            return None;
        }
        let mut remaining = self.weight;
        let mut skip = 0;
        while self.entries.len() - skip >= self.max_entries || remaining > self.max_weight - weight
        {
            remaining -= self.entries.get(skip)?.weight;
            skip += 1;
        }
        Some(self.payloads().skip(skip))
    }

    /// Exact compatible ancestor relations in the current cold order.
    /// The caller must use the same unchanged cache when applying a mask.
    pub fn replay_costs(&self) -> Option<PrefixReplayCosts> {
        self.replay_costs_with_incoming(None)
    }

    fn replay_costs_with_incoming(
        &self,
        incoming: Option<(&PrefixCompatibility<K>, &[U])>,
    ) -> Option<PrefixReplayCosts> {
        if self.entries.len() > PrefixRetention::MAX_EXPLICIT_ENTRIES {
            return None;
        }
        let mut costs = PrefixReplayCosts {
            frontiers: [0; PrefixRetention::MAX_EXPLICIT_ENTRIES],
            predecessors: [0; PrefixRetention::MAX_EXPLICIT_ENTRIES],
            incoming: [0; PrefixRetention::MAX_EXPLICIT_ENTRIES],
            protected: 0,
        };
        for (i, entry) in self.entries.iter().enumerate() {
            costs.frontiers[i] = entry.units.len();
            if entry.protected {
                costs.protected |= 1 << i;
            }
            for (j, other) in self.entries.iter().enumerate() {
                if i != j
                    && entry.compatibility == other.compatibility
                    && entry.units.starts_with(&other.units)
                {
                    costs.predecessors[i] |= 1 << j;
                }
            }
            if let Some((key, units)) = incoming
                && &entry.compatibility == key
                && entry.units.starts_with(units)
            {
                costs.incoming[i] = units.len();
            }
        }
        Some(costs)
    }

    fn recompute_insert_victims(
        &self,
        compatibility: &PrefixCompatibility<K>,
        units: &[U],
        weight: usize,
    ) -> Vec<usize> {
        let costs = self
            .replay_costs_with_incoming(Some((compatibility, units)))
            .expect("bounded recompute cache");
        let count = self.entries.len();
        let mut best = ((u32::MAX, usize::MAX), 0usize);
        for mask in 1..(1usize << count) {
            if count - mask.count_ones() as usize >= self.max_entries {
                continue;
            }
            let retired_weight: usize = self
                .entries
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, e)| e.weight)
                .sum();
            if self.weight - retired_weight > self.max_weight - weight {
                continue;
            }
            let candidate = (costs.eviction_cost(mask as u8), mask);
            if best.1 == 0 || candidate < best {
                best = candidate;
            }
        }
        (0..count).filter(|i| best.1 & (1 << i) != 0).collect()
    }

    pub fn insert(
        &mut self,
        compatibility: PrefixCompatibility<K>,
        units: Arc<[U]>,
        payload: Arc<T>,
        weight: usize,
    ) -> Result<()> {
        if units.is_empty() || weight == 0 || weight > self.max_weight {
            return Err(Error::Limit(
                "prefix cache entry exceeds semantic/weight bounds".into(),
            ));
        }

        let publication = self
            .publication
            .checked_add(1)
            .ok_or_else(|| Error::Limit("prefix publication counter exhausted".into()))?;
        self.expire_idle();
        let mut protected = false;
        if let Some(index) = self
            .entries
            .iter()
            .position(|entry| entry.compatibility == compatibility && entry.units == units)
        {
            let removed = self
                .entries
                .remove(index)
                .ok_or_else(|| Error::State("prefix cache duplicate removal".into()))?;
            // Exact replacement preserves evidence of an earlier real restore;
            // publication alone does not promote a previously unseen root.
            protected = removed.protected;
            self.weight = self
                .weight
                .checked_sub(removed.weight)
                .ok_or_else(|| Error::State("prefix cache weight underflow".into()))?;
        }

        if self.policy.uses_replay_cost() && !self.fits_without_eviction(1, weight) {
            let victims = self.recompute_insert_victims(&compatibility, &units, weight);
            self.evict_indices(&victims)?;
        }
        // Also retain the original cold eviction path for the other policies.
        while self.entries.len() >= self.max_entries
            || self
                .weight
                .checked_add(weight)
                .is_none_or(|total| total > self.max_weight)
        {
            let removed = self
                .entries
                .pop_front()
                .ok_or_else(|| Error::State("prefix cache eviction without entry".into()))?;
            self.weight = self
                .weight
                .checked_sub(removed.weight)
                .ok_or_else(|| Error::State("prefix cache weight underflow".into()))?;
        }

        self.weight = self
            .weight
            .checked_add(weight)
            .ok_or_else(|| Error::Limit("prefix cache weight overflow".into()))?;
        self.entries.push_back(PrefixEntry {
            compatibility,
            units,
            payload,
            weight,
            last_used: self.idle_timeout.map(|_| Instant::now()),
            protected,
        });
        self.publication = publication;
        if self.policy == PrefixCachePolicy::RecomputeAged {
            self.age_protection();
        }
        Ok(())
    }

    fn age_protection(&mut self) {
        let mut remaining = self.max_entries / 2;
        for entry in self.entries.iter_mut().rev() {
            if self.policy == PrefixCachePolicy::RecomputeAged || entry.protected {
                entry.protected &= remaining != 0;
                remaining = remaining.saturating_sub(1);
            }
        }
    }

    pub fn lookup(
        &mut self,
        compatibility: &PrefixCompatibility<K>,
        request: &[U],
    ) -> Option<PrefixHit<T>> {
        self.lookup_where(compatibility, request, |_| true)
    }

    /// The owner may exclude unavailable placements without changing the
    /// exact semantic match or granting physical restore authority.
    pub fn lookup_where(
        &mut self,
        compatibility: &PrefixCompatibility<K>,
        request: &[U],
        eligible: impl Fn(&T) -> bool,
    ) -> Option<PrefixHit<T>> {
        self.expire_idle();
        let mut best = None::<&PrefixEntry<U, T, K>>;
        for entry in self.entries.iter().rev() {
            if !eligible(&entry.payload)
                || &entry.compatibility != compatibility
                || entry.units.len() > request.len()
                || !request.starts_with(&entry.units)
            {
                continue;
            }
            if best.is_none_or(|current| entry.units.len() > current.units.len()) {
                best = Some(entry);
            }
        }
        best.map(|entry| PrefixHit {
            frontier: entry.units.len(),
            payload: entry.payload.clone(),
        })
    }

    /// Longest exact common semantic prefix in the current compatible
    /// entries. A caller may use this after a miss to request a future
    /// checkpoint; it does not imply that any earlier state is restorable.
    /// As with payloads(), this borrows the current entries without
    /// promoting, pinning, or expiring them. Expire via lookup first.
    pub fn common_prefix_len(
        &self,
        compatibility: &PrefixCompatibility<K>,
        request: &[U],
    ) -> usize {
        self.entries
            .iter()
            .filter(|entry| &entry.compatibility == compatibility)
            .map(|entry| {
                entry
                    .units
                    .iter()
                    .zip(request)
                    .take_while(|(a, b)| a == b)
                    .count()
            })
            .max()
            .unwrap_or(0)
    }

    /// Called only after the destination has restored the original hit. A
    /// concurrent invalidation or replacement may have removed it meanwhile;
    /// never recreate an entry or promote a different payload by token match.
    pub fn record_reuse(
        &mut self,
        compatibility: &PrefixCompatibility<K>,
        request: &[U],
        hit: &PrefixHit<T>,
    ) {
        self.record_reuse_inner(compatibility, request, hit, false);
    }

    /// The explicit tier route also remembers actual reuse, independently
    /// of FIFO/LRU replacement order. The existing bounded entry owns this
    /// evidence until eviction; it confers only an advisory movement rank.
    pub fn record_placement_reuse(
        &mut self,
        compatibility: &PrefixCompatibility<K>,
        request: &[U],
        hit: &PrefixHit<T>,
    ) {
        self.record_reuse_inner(compatibility, request, hit, !self.policy.uses_replay_cost());
    }

    pub fn placement_reused(&self, payload: &Arc<T>) -> bool {
        !self.policy.uses_replay_cost()
            && self
                .entries
                .iter()
                .any(|entry| entry.protected && Arc::ptr_eq(&entry.payload, payload))
    }

    fn record_reuse_inner(
        &mut self,
        compatibility: &PrefixCompatibility<K>,
        request: &[U],
        hit: &PrefixHit<T>,
        placement: bool,
    ) {
        if self.policy == PrefixCachePolicy::Fifo && self.idle_timeout.is_none() && !placement {
            return;
        }
        self.expire_idle();
        if let Some(index) = self.entries.iter().position(|entry| {
            &entry.compatibility == compatibility
                && entry.units.len() == hit.frontier
                && request.starts_with(&entry.units)
                && Arc::ptr_eq(&entry.payload, &hit.payload)
        }) {
            self.entries[index].last_used = self.idle_timeout.map(|_| Instant::now());
            if placement {
                self.entries[index].protected = true;
            }
            if self.policy != PrefixCachePolicy::Fifo {
                let mut entry = self.entries.remove(index).expect("retained prefix index");
                if self.policy.protects_reuse() {
                    entry.protected = true;
                }
                self.entries.push_back(entry);
                if self.policy.protects_reuse() {
                    self.age_protection();
                }
            }
        }
    }

    /// Revalidate an already selected exact hit after a cold transfer.
    /// Expiry, scope invalidation and replacement all make the old hit stale.
    pub fn contains_hit(
        &mut self,
        compatibility: &PrefixCompatibility<K>,
        request: &[U],
        hit: &PrefixHit<T>,
    ) -> bool {
        self.expire_idle();
        self.entries.iter().any(|entry| {
            &entry.compatibility == compatibility
                && entry.units.len() == hit.frontier
                && request.starts_with(&entry.units)
                && Arc::ptr_eq(&entry.payload, &hit.payload)
        })
    }

    /// Change only the placement of a single, still-retained immutable
    /// payload. The owner validates equivalence before calling. Never
    /// resurrect an expired/revoked/replaced entry, change its policy
    /// order/weight, or pretend this is a new semantic publication.
    pub fn replace_payload(&mut self, expected: &Arc<T>, replacement: Arc<T>) -> bool {
        self.expire_idle();
        let mut matches = self
            .entries
            .iter_mut()
            .filter(|entry| Arc::ptr_eq(&entry.payload, expected));
        let Some(entry) = matches.next() else {
            return false;
        };
        if matches.next().is_some() {
            return false;
        }
        entry.payload = replacement;
        true
    }

    /// Retire only the exact still-retained invalid physical payload.
    /// A concurrent replacement or expiry cannot be removed by an old hit.
    pub fn invalidate_hit(
        &mut self,
        compatibility: &PrefixCompatibility<K>,
        request: &[U],
        hit: &PrefixHit<T>,
    ) -> bool {
        if !self.contains_hit(compatibility, request, hit) {
            return false;
        }
        let index = self
            .entries
            .iter()
            .position(|entry| {
                &entry.compatibility == compatibility
                    && entry.units.len() == hit.frontier
                    && request.starts_with(&entry.units)
                    && Arc::ptr_eq(&entry.payload, &hit.payload)
            })
            .expect("validated exact retained hit");
        let entry = self.entries.remove(index).expect("validated index");
        self.weight -= entry.weight;
        true
    }

    /// Borrow payloads in coldest-first policy order. Selection cannot create
    /// a reader or change recency. The owner may inspect physical capacity.
    pub fn payloads(&self) -> impl ExactSizeIterator<Item = &Arc<T>> {
        self.entries.iter().map(|entry| &entry.payload)
    }

    /// Remove only the selected original entries while the caller still owns
    /// the cache lock. Physical credit is never implied by this result.
    pub fn evict_indices(&mut self, indices: &[usize]) -> Result<PrefixCacheEviction> {
        if indices
            .last()
            .is_some_and(|&index| index >= self.entries.len())
            || indices.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(Error::State("invalid prefix eviction selection".into()));
        }
        let mut eviction = PrefixCacheEviction::default();
        for &index in indices.iter().rev() {
            let entry = self
                .entries
                .remove(index)
                .expect("validated prefix eviction index");
            eviction.entries += 1;
            eviction.weight += entry.weight;
        }
        self.weight -= eviction.weight;
        Ok(eviction)
    }

    pub fn invalidate_scope(&mut self, sharing: PrefixSharingScope) -> PrefixCacheEviction {
        let mut eviction = PrefixCacheEviction::default();
        self.entries.retain(|entry| {
            if entry.compatibility.sharing == sharing {
                eviction.entries += 1;
                eviction.weight += entry.weight;
                false
            } else {
                true
            }
        });
        self.weight = self
            .weight
            .checked_sub(eviction.weight)
            .expect("prefix cache invalidation weight");
        eviction
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.weight = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use zerogravity_core::identity::SourceIdentity;

    fn compatibility(source: SourceIdentity, sharing: u64) -> PrefixCompatibility<SourceIdentity> {
        PrefixCompatibility::new(source, PrefixSharingScope::new(sharing).unwrap())
    }

    #[test]
    fn tier_reuse_is_exact_and_independent_of_cold_order() {
        let source = SourceIdentity::for_new_allocation().unwrap();
        let key = compatibility(source, 20);
        let foreign = compatibility(source, 21);
        for policy in [PrefixCachePolicy::Fifo, PrefixCachePolicy::Lru] {
            let mut cache = PrefixCache::with_policy(3, 16, policy).unwrap();
            for token in 1..=3 {
                cache
                    .insert(key, Arc::from([token]), Arc::new(token), 1)
                    .unwrap();
            }
            let hit = cache.lookup(&key, &[1]).unwrap();
            assert!(!cache.placement_reused(&hit.payload));
            cache.record_placement_reuse(&foreign, &[1], &hit);
            assert!(!cache.placement_reused(&hit.payload));
            cache.record_placement_reuse(&key, &[1], &hit);
            assert!(cache.placement_reused(&hit.payload));
            let order = cache.payloads().map(|p| **p).collect::<Vec<_>>();
            assert_eq!(
                order,
                if policy == PrefixCachePolicy::Fifo {
                    vec![1, 2, 3]
                } else {
                    vec![2, 3, 1]
                }
            );
            let replacement = Arc::new(1);
            assert!(cache.replace_payload(&hit.payload, replacement.clone()));
            assert!(cache.placement_reused(&replacement));
            assert!(!cache.placement_reused(&hit.payload));
            let fresh = Arc::new(4);
            cache.insert(key, Arc::from([4]), fresh.clone(), 1).unwrap();
            cache.record_placement_reuse(&key, &[1], &hit);
            assert!(!cache.placement_reused(&fresh));
            assert!(!cache.placement_reused(&hit.payload));
        }
    }

    #[test]
    fn cold_admission_survivors_match_ordinary_count_and_weight_retirement() {
        let key = compatibility(SourceIdentity::for_new_allocation().unwrap(), 20);
        for policy in [PrefixCachePolicy::Fifo, PrefixCachePolicy::Lru] {
            let mut cache = PrefixCache::with_policy(4, 20, policy).unwrap();
            for (token, weight) in [(1, 2), (2, 4), (3, 6), (4, 8)] {
                cache
                    .insert(key, Arc::from([token]), Arc::new(token), weight)
                    .unwrap();
            }
            let hit = cache.lookup(&key, &[1]).unwrap();
            cache.record_reuse(&key, &[1], &hit);
            let predicted = cache
                .cold_admission_survivors(9)
                .unwrap()
                .map(|p| **p)
                .collect::<Vec<_>>();
            assert_eq!(
                predicted,
                if policy == PrefixCachePolicy::Fifo {
                    vec![4]
                } else {
                    vec![4, 1]
                }
            );
            assert_eq!(cache.len(), 4);
            assert!(cache.cold_admission_survivors(21).is_none());
            cache.insert(key, Arc::from([5]), Arc::new(5), 9).unwrap();
            assert_eq!(
                cache.payloads().map(|p| **p).collect::<Vec<_>>(),
                predicted.into_iter().chain([5]).collect::<Vec<_>>()
            );
        }
        let cache: PrefixCache<u32, (), SourceIdentity> =
            PrefixCache::with_policy(4, 20, PrefixCachePolicy::RecomputeAged).unwrap();
        assert!(cache.cold_admission_survivors(1).is_none());
    }

    #[test]
    fn aged_recompute_expires_protection_on_admission_without_reviving_it() {
        let key = compatibility(SourceIdentity::for_new_allocation().unwrap(), 20);
        for policy in [
            PrefixCachePolicy::RecomputeProtected,
            PrefixCachePolicy::RecomputeAged,
        ] {
            let mut cache = PrefixCache::with_policy(4, 64, policy).unwrap();
            let retain = |cache: &mut PrefixCache<u32, (), SourceIdentity>, token, len| {
                cache
                    .insert(key, Arc::from(vec![token; len]), Arc::new(()), len)
                    .unwrap();
            };
            retain(&mut cache, 1, 2);
            let hit = cache.lookup(&key, &[1, 1]).unwrap();
            cache.record_reuse(&key, &[1, 1], &hit);
            retain(&mut cache, 2, 4);
            assert_eq!(cache.replay_costs().unwrap().protected, 1);
            retain(&mut cache, 3, 6);
            retain(&mut cache, 4, 8);
            assert_eq!(
                cache.replay_costs().unwrap().protected,
                u8::from(policy == PrefixCachePolicy::RecomputeProtected)
            );
            // Removing newer roots cannot revive aged protection.
            cache.evict_indices(&[2, 3]).unwrap();
            assert_eq!(
                cache.replay_costs().unwrap().protected,
                u8::from(policy == PrefixCachePolicy::RecomputeProtected)
            );
            // Both admit new roots; only the aged policy can retire the stale short root.
            retain(&mut cache, 3, 6);
            retain(&mut cache, 4, 8);
            retain(&mut cache, 5, 10);
            assert_eq!(
                cache.lookup(&key, &[1, 1]).is_some(),
                policy == PrefixCachePolicy::RecomputeProtected
            );
            if let Some(hit) = cache.lookup(&key, &[5; 10]) {
                cache.record_reuse(&key, &[5; 10], &hit);
            }
            assert_eq!(cache.invalidate_scope(key.sharing).entries, 4);
            assert!(cache.is_empty());
            assert_eq!(cache.replay_costs().unwrap().protected, 0);
        }
    }

    #[test]
    fn protected_recompute_requires_real_reuse_and_bounds_the_segment() {
        let source = SourceIdentity::for_new_allocation().unwrap();
        let key = compatibility(source, 20);
        let foreign = compatibility(source, 21);
        let mut cache = PrefixCache::with_idle_timeout(
            4,
            64,
            PrefixCachePolicy::RecomputeProtected,
            Some(Duration::from_secs(60)),
        )
        .unwrap();
        for (token, len) in [(1, 2), (2, 4), (3, 6), (4, 8)] {
            cache
                .insert(key, Arc::from(vec![token; len]), Arc::new(token), len)
                .unwrap();
        }
        let hit = cache.lookup(&key, &[1, 1]).unwrap();
        assert_eq!(cache.replay_costs().unwrap().protected, 0);
        cache.record_reuse(&foreign, &[1, 1], &hit);
        assert_eq!(cache.replay_costs().unwrap().protected, 0);
        cache.record_reuse(&key, &[1, 1], &hit);
        assert_eq!(cache.replay_costs().unwrap().protected, 0b1000);
        // Admit a cold long scan; the hot shorter root must survive.
        cache
            .insert(key, Arc::from([5; 10]), Arc::new(5), 10)
            .unwrap();
        assert!(cache.lookup(&key, &[1, 1]).is_some());
        assert!(cache.lookup(&key, &[2; 4]).is_none());
        // Exact publication does not lose actual reuse evidence.
        cache
            .insert(key, Arc::from([1, 1]), Arc::new(1), 2)
            .unwrap();
        assert_eq!(cache.replay_costs().unwrap().protected, 0b1000);
        let old = cache.lookup(&key, &[3; 6]).unwrap();
        cache
            .insert(key, Arc::from([3; 6]), Arc::new(3), 6)
            .unwrap();
        cache.record_reuse(&key, &[3; 6], &old);
        assert_eq!(cache.replay_costs().unwrap().protected.count_ones(), 1);
        for request in [&[3; 6][..], &[4; 8][..]] {
            let hit = cache.lookup(&key, request).unwrap();
            cache.record_reuse(&key, request, &hit);
        }
        // Two newer successful reuses age the old short root to probation.
        assert_eq!(cache.replay_costs().unwrap().protected, 0b1100);
        cache
            .insert(key, Arc::from([6; 12]), Arc::new(6), 12)
            .unwrap();
        assert!(cache.lookup(&key, &[1, 1]).is_none());
        // Protection cannot override expiry.
        assert_eq!(
            cache
                .expire_at(
                    Instant::now() + Duration::from_secs(61),
                    Duration::from_secs(60)
                )
                .entries,
            4
        );
        assert!(cache.is_empty());
        assert_eq!(cache.replay_costs().unwrap().protected, 0);
    }

    #[test]
    fn recompute_prices_surviving_prefixes_groups_and_exact_scope() {
        let source = SourceIdentity::for_new_allocation().unwrap();
        let key = compatibility(source, 20);
        let foreign = compatibility(source, 21);
        let mut cache = PrefixCache::with_policy(4, 18, PrefixCachePolicy::Recompute).unwrap();
        for (key, units, weight) in [
            (key, &[9, 8, 7][..], 3),
            (key, &[1, 2][..], 2),
            (key, &[1, 2, 3, 4, 5][..], 5),
            (foreign, &[1, 2, 3, 4, 5][..], 5),
        ] {
            cache
                .insert(key, Arc::from(units), Arc::new(()), weight)
                .unwrap();
        }
        let costs = cache.replay_costs().unwrap();
        assert_eq!(costs.lost_units(0b0100), 3);
        assert_eq!(costs.lost_units(0b0110), 7);
        assert_eq!(costs.lost_units(0b1000), 5);
        // Incoming compatible ancestor of the longer root is priced only
        // during insertion. It cannot reduce a foreign root's replay loss.
        let incoming = [1, 2, 3, 4];
        let costs = cache
            .replay_costs_with_incoming(Some((&key, &incoming)))
            .unwrap();
        assert_eq!(costs.lost_units(0b0100), 1);
        assert_eq!(costs.lost_units(0b1000), 5);
        cache
            .insert(key, Arc::from(incoming), Arc::new(()), 4)
            .unwrap();
        assert_eq!(cache.snapshot().weight, 14);
        assert_eq!(cache.len(), 4);
        assert_eq!(cache.lookup(&key, &[1, 2, 3, 4, 5]).unwrap().frontier, 4);
        assert_eq!(
            cache.lookup(&foreign, &[1, 2, 3, 4, 5]).unwrap().frontier,
            5
        );
        // A successful reuse retains cold order as the equal-cost tie break.
        let mut ties = PrefixCache::with_policy(2, 8, PrefixCachePolicy::Recompute).unwrap();
        for units in [[1, 2], [3, 4]] {
            ties.insert(key, Arc::from(units), Arc::new(()), 2).unwrap();
        }
        let hit = ties.lookup(&key, &[1, 2]).unwrap();
        ties.record_reuse(&key, &[1, 2], &hit);
        ties.insert(key, Arc::from([5, 6]), Arc::new(()), 2)
            .unwrap();
        assert!(ties.lookup(&key, &[1, 2]).is_some());
        assert!(ties.lookup(&key, &[3, 4]).is_none());
        // Multiple victims are needed for a logical weight deficit.
        let mut tight = PrefixCache::with_policy(3, 7, PrefixCachePolicy::Recompute).unwrap();
        for units in [[1, 2], [3, 4], [5, 6]] {
            tight
                .insert(key, Arc::from(units), Arc::new(()), 2)
                .unwrap();
        }
        tight
            .insert(key, Arc::from([7, 8, 9, 10, 11]), Arc::new(()), 5)
            .unwrap();
        assert_eq!(tight.snapshot().weight, 7);
        assert!(tight.lookup(&key, &[1, 2]).is_none());
        assert!(tight.lookup(&key, &[3, 4]).is_none());
        assert!(tight.lookup(&key, &[5, 6]).is_some());
        assert!(
            PrefixCache::<u32, (), SourceIdentity>::with_policy(
                9,
                64,
                PrefixCachePolicy::Recompute
            )
            .is_err()
        );
    }

    #[test]
    fn longest_exact_prefix_and_semantic_scope_win_without_allocation() {
        let source = SourceIdentity::for_new_allocation().unwrap();
        let exact = compatibility(source, 20);
        let foreign = compatibility(source, 21);
        let mut cache = PrefixCache::<u32, &'static str, SourceIdentity>::new(8, 64).unwrap();
        cache
            .insert(exact, Arc::from([1, 2]), Arc::new("two"), 8)
            .unwrap();
        cache
            .insert(exact, Arc::from([1, 2, 3]), Arc::new("three"), 8)
            .unwrap();
        cache
            .insert(foreign, Arc::from([1, 2, 3, 4]), Arc::new("foreign"), 8)
            .unwrap();

        let hit = cache.lookup(&exact, &[1, 2, 3, 9]).unwrap();
        assert_eq!(hit.frontier, 3);
        assert_eq!(*hit.payload, "three");
        assert!(cache.lookup(&exact, &[1, 8, 3]).is_none());
        // Matching semantic units and sharing scope do not establish owner equality.
        let unrelated = compatibility(SourceIdentity::for_new_allocation().unwrap(), 20);
        assert!(cache.lookup(&unrelated, &[1, 2, 3, 4]).is_none());

        assert_eq!(
            *cache.lookup(&foreign, &[1, 2, 3, 4]).unwrap().payload,
            "foreign"
        );
    }

    #[test]
    fn placement_replacement_preserves_semantics_and_cannot_revive_stale_entry() {
        let source = SourceIdentity::for_new_allocation().unwrap();
        let scope = PrefixSharingScope::new(20).unwrap();
        let key = PrefixCompatibility::new(source, scope);
        let other = compatibility(source, 21);
        let mut cache = PrefixCache::new(4, 16).unwrap();
        cache
            .insert(key, Arc::from([1, 2]), Arc::new("resident"), 2)
            .unwrap();
        cache
            .insert(key, Arc::from([1, 2, 3, 4]), Arc::new("long-resident"), 4)
            .unwrap();
        cache
            .insert(other, Arc::from([1, 2, 3, 4]), Arc::new("foreign"), 4)
            .unwrap();
        let request = [1, 2, 3, 4, 9];
        let original = cache.lookup(&key, &request).unwrap();
        let before = cache.snapshot();
        let publication = cache.publication();
        assert!(cache.replace_payload(&original.payload, Arc::new("host")));
        assert_eq!(cache.snapshot(), before);
        assert_eq!(cache.publication(), publication);
        assert_eq!(
            cache.payloads().map(|p| **p).collect::<Vec<_>>(),
            ["resident", "host", "foreign"]
        );
        assert!(!cache.contains_hit(&key, &request, &original));
        assert!(!cache.invalidate_hit(&key, &request, &original));
        assert!(!cache.replace_payload(&original.payload, Arc::new("stale")));
        let host = cache.lookup(&key, &request).unwrap();
        assert_eq!(*host.payload, "host");
        let mut invalid = PrefixCache::new(2, 16).unwrap();
        invalid
            .insert(key, Arc::from([1, 2, 3, 4]), host.payload.clone(), 4)
            .unwrap();
        assert!(invalid.invalidate_hit(&key, &request, &host));
        assert_eq!(invalid.len(), 0);
        assert!(!invalid.invalidate_hit(&key, &request, &host));
        assert_eq!(
            cache
                .lookup_where(&key, &request, |p| *p != "host")
                .unwrap()
                .frontier,
            2
        );
        assert!(!cache.contains_hit(&other, &request, &host));
        cache.invalidate_scope(scope);
        assert!(!cache.contains_hit(&key, &request, &host));
        assert!(!cache.replace_payload(&host.payload, Arc::new("revived")));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.publication(), publication);
    }

    #[test]
    fn common_miss_is_a_hint_not_a_hit_or_recency_change() {
        let source = SourceIdentity::for_new_allocation().unwrap();
        let key = compatibility(source, 20);
        let foreign = compatibility(source, 21);
        let other = compatibility(SourceIdentity::for_new_allocation().unwrap(), 20);
        let mut cache = PrefixCache::new(5, 40).unwrap();
        cache
            .insert(key, Arc::from([1, 2, 3, 8]), Arc::new(1), 4)
            .unwrap();
        cache
            .insert(foreign, Arc::from([1, 2, 3, 4, 5]), Arc::new(2), 5)
            .unwrap();
        cache
            .insert(other, Arc::from([1, 2, 3, 4, 6]), Arc::new(3), 5)
            .unwrap();
        let request = [1, 2, 3, 4, 7];
        assert!(cache.lookup(&key, &request).is_none());
        assert_eq!(cache.common_prefix_len(&key, &request), 3);
        assert_eq!(cache.common_prefix_len(&key, &[1, 2]), 2);
        assert_eq!(cache.publication(), 3);
        assert_eq!(cache.payloads().map(|p| **p).collect::<Vec<_>>(), [1, 2, 3]);
        assert!(cache.fits_without_eviction(2, 26));
        assert!(!cache.fits_without_eviction(3, 1));
        assert!(!cache.fits_without_eviction(2, 27));
        assert!(!cache.fits_without_eviction(usize::MAX, usize::MAX));
        cache.invalidate_scope(PrefixSharingScope::new(20).unwrap());
        assert_eq!(cache.common_prefix_len(&key, &request), 0);
        assert_eq!(cache.common_prefix_len(&foreign, &request), 4);
    }

    #[test]
    fn duplicate_refresh_and_fifo_bounds_are_exact() {
        let scope = compatibility(SourceIdentity::for_new_allocation().unwrap(), 20);
        let mut cache = PrefixCache::<u32, &'static str, SourceIdentity>::with_policy(
            2,
            10,
            PrefixCachePolicy::Fifo,
        )
        .unwrap();
        cache
            .insert(scope, Arc::from([1]), Arc::new("old"), 4)
            .unwrap();
        cache
            .insert(scope, Arc::from([1]), Arc::new("new"), 5)
            .unwrap();
        assert_eq!((cache.len(), cache.weight()), (1, 5));
        assert_eq!(*cache.lookup(&scope, &[1]).unwrap().payload, "new");

        cache
            .insert(scope, Arc::from([2]), Arc::new("two"), 5)
            .unwrap();
        cache
            .insert(scope, Arc::from([3]), Arc::new("three"), 5)
            .unwrap();
        assert_eq!((cache.len(), cache.weight()), (2, 10));
        assert_eq!(
            cache.snapshot(),
            PrefixCacheSnapshot {
                entries: 2,
                weight: 10,
                max_entries: 2,
                max_weight: 10,
            }
        );
        assert!(cache.lookup(&scope, &[1]).is_none());
        assert_eq!(*cache.lookup(&scope, &[2]).unwrap().payload, "two");
        assert_eq!(*cache.lookup(&scope, &[3]).unwrap().payload, "three");
        assert!(
            cache
                .insert(scope, Arc::from([4]), Arc::new("too-heavy"), 11)
                .is_err()
        );

        let evicted = cache.invalidate_scope(PrefixSharingScope::new(20).unwrap());
        assert_eq!(
            evicted,
            PrefixCacheEviction {
                entries: 2,
                weight: 10,
            }
        );
        assert!(cache.is_empty());
        assert_eq!(cache.weight(), 0);

        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.weight(), 0);
    }

    #[test]
    fn publication_tracks_insertions_not_recency_or_retirement() {
        let key = compatibility(SourceIdentity::for_new_allocation().unwrap(), 20);
        let mut cache = PrefixCache::with_policy(2, 10, PrefixCachePolicy::Lru).unwrap();
        assert_eq!(cache.publication(), 0);
        assert!(cache.lookup(&key, &[1, 2]).is_none());
        assert!(cache.insert(key, Arc::from([1]), Arc::new(1), 11).is_err());
        assert_eq!(cache.publication(), 0);
        cache.insert(key, Arc::from([1]), Arc::new(1), 1).unwrap();
        let hit = cache.lookup(&key, &[1, 2]).unwrap();
        cache.record_reuse(&key, &[1, 2], &hit);
        assert_eq!(cache.publication(), 1);
        cache.invalidate_scope(PrefixSharingScope::new(20).unwrap());
        assert_eq!(cache.publication(), 1);
        cache.insert(key, Arc::from([1]), Arc::new(2), 1).unwrap();
        cache.insert(key, Arc::from([1]), Arc::new(3), 1).unwrap();
        cache.clear();
        assert_eq!(cache.publication(), 3);
        assert_eq!(*hit.payload, 1);
    }

    #[test]
    fn recency_requires_successful_reuse_and_preserves_exact_hit_identity() {
        let key = compatibility(SourceIdentity::for_new_allocation().unwrap(), 20);
        for policy in [PrefixCachePolicy::Fifo, PrefixCachePolicy::Lru] {
            let mut cache = PrefixCache::with_policy(2, 10, policy).unwrap();
            cache
                .insert(key, Arc::from([1]), Arc::new("one"), 5)
                .unwrap();
            cache
                .insert(key, Arc::from([2]), Arc::new("two"), 5)
                .unwrap();
            let hit = cache.lookup(&key, &[1, 9]).unwrap();
            cache.record_reuse(&key, &[1, 9], &hit);
            cache
                .insert(key, Arc::from([3]), Arc::new("three"), 5)
                .unwrap();
            assert_eq!(
                cache.lookup(&key, &[1]).is_some(),
                policy == PrefixCachePolicy::Lru
            );
            assert_eq!(
                cache.lookup(&key, &[2]).is_some(),
                policy == PrefixCachePolicy::Fifo
            );
            // A reader pins its actual immutable payload through eviction.
            assert_eq!(*hit.payload, "one");
            cache.invalidate_scope(PrefixSharingScope::new(20).unwrap());
            cache.record_reuse(&key, &[1], &hit);
            assert!(cache.is_empty());
            cache
                .insert(key, Arc::from([1]), Arc::new("replacement"), 5)
                .unwrap();
            cache
                .insert(key, Arc::from([2]), Arc::new("two"), 5)
                .unwrap();
            cache.record_reuse(&key, &[1], &hit);
            let _unrestored = cache.lookup(&key, &[1]).unwrap();
            cache
                .insert(key, Arc::from([3]), Arc::new("three"), 5)
                .unwrap();
            assert!(cache.lookup(&key, &[1]).is_none());
            assert_eq!(cache.weight(), 10);
        }
    }

    #[test]
    fn idle_expiry_uses_successful_reuse_without_changing_fifo_order() {
        let key = compatibility(SourceIdentity::for_new_allocation().unwrap(), 20);
        let ttl = Duration::from_secs(60);
        for policy in [PrefixCachePolicy::Fifo, PrefixCachePolicy::Lru] {
            let mut cache = PrefixCache::with_idle_timeout(3, 10, policy, Some(ttl)).unwrap();
            for token in 1..=3u32 {
                cache
                    .insert(key, Arc::from([token]), Arc::new(token), 1)
                    .unwrap();
            }
            let old = Instant::now() - Duration::from_secs(45);
            for entry in &mut cache.entries {
                entry.last_used = Some(old);
            }
            let retained = cache.lookup(&key, &[1]).unwrap();
            let unread = cache.lookup(&key, &[2]).unwrap();
            cache.record_reuse(&key, &[1], &retained);
            assert_eq!(
                cache.payloads().map(|p| **p).collect::<Vec<_>>(),
                if policy == PrefixCachePolicy::Fifo {
                    vec![1, 2, 3]
                } else {
                    vec![2, 3, 1]
                }
            );
            let removed = cache.expire_at(old + ttl, ttl);
            assert_eq!(
                removed,
                PrefixCacheEviction {
                    entries: 2,
                    weight: 2
                }
            );
            assert!(cache.lookup(&key, &[2]).is_none());
            assert_eq!(*unread.payload, 2);
            cache.record_reuse(&key, &[2], &unread);
            assert_eq!(cache.len(), 1);
            assert_eq!(cache.weight(), 1);
            // Lookup must exclude and retire elapsed entries, not merely
            // rely on a periodic cleanup. An escaped payload remains valid.
            cache.entries[0].last_used = Some(Instant::now() - ttl);
            assert!(cache.lookup(&key, &[1]).is_none());
            assert_eq!(*retained.payload, 1);
            assert!(cache.is_empty());
        }
    }

    #[test]
    fn physical_policy_removes_only_selected_entries_in_original_order() {
        let key = compatibility(SourceIdentity::for_new_allocation().unwrap(), 20);
        let mut cache = PrefixCache::new(4, 16).unwrap();
        for token in 1..=4u32 {
            cache
                .insert(key, Arc::from([token]), Arc::new(token), token as usize)
                .unwrap();
        }
        assert!(cache.evict_indices(&[2, 1]).is_err());
        assert!(cache.evict_indices(&[1, 4]).is_err());
        assert_eq!(cache.weight(), 10);
        let reader = cache.lookup(&key, &[2]).unwrap();
        let evicted = cache.evict_indices(&[1, 2]).unwrap();
        assert_eq!(
            evicted,
            PrefixCacheEviction {
                entries: 2,
                weight: 5
            }
        );
        assert_eq!(
            cache.payloads().map(|p| **p).collect::<Vec<_>>(),
            vec![1, 4]
        );
        assert_eq!(*reader.payload, 2);
        assert_eq!(cache.weight(), 5);
    }

    #[test]
    fn common_frontier_intersects_retention_and_alignment_without_allocation() {
        let domains = [
            PrefixDomainCheckpoint::new(37, 1).unwrap(),
            PrefixDomainCheckpoint::new(35, 4).unwrap(),
            PrefixDomainCheckpoint::new(33, 8).unwrap(),
        ];
        assert_eq!(reconcile_prefix_frontier(40, &domains).unwrap(), 32);
        assert_eq!(reconcile_prefix_frontier(19, &domains).unwrap(), 16);
        assert_eq!(reconcile_prefix_frontier(7, &domains).unwrap(), 0);
    }

    #[test]
    fn common_frontier_handles_coprime_rules_and_refuses_invalid_policy() {
        let domains = [
            PrefixDomainCheckpoint::new(65, 6).unwrap(),
            PrefixDomainCheckpoint::new(65, 10).unwrap(),
        ];
        assert_eq!(reconcile_prefix_frontier(65, &domains).unwrap(), 60);
        assert_eq!(reconcile_prefix_frontier(29, &domains).unwrap(), 0);
        assert!(PrefixDomainCheckpoint::new(1, 0).is_err());
        assert!(reconcile_prefix_frontier(1, &[]).is_err());
    }
}
