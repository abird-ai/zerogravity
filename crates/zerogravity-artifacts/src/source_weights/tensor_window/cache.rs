//! Authenticated windows/chunks, paid from unused source metadata capacity.
//! No source owner backedge; outstanding evicted readers retain their budget.
use super::*;
use crate::ssd_extent::VerifiedSpan;
use std::sync::atomic::{AtomicUsize, Ordering};

const ENTRIES: usize = 512;
const MAX_WINDOW: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WindowCacheStats {
    pub budget_bytes: usize,
    pub live_payload_bytes: usize,
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Key(pub usize, pub u64, pub usize);
struct Budget {
    limit: usize,
    used: AtomicUsize,
}
struct Charge {
    budget: Arc<Budget>,
    bytes: usize,
}
impl Drop for Charge {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}
impl Budget {
    fn reserve(self: &Arc<Self>, bytes: usize) -> Option<Charge> {
        self.used
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes).filter(|n| *n <= self.limit)
            })
            .ok()?;
        Some(Charge {
            budget: self.clone(),
            bytes,
        })
    }
}
pub(super) struct Bytes {
    pub(super) span: VerifiedSpan<Vec<u8>>,
    _charge: Charge,
}
pub(super) enum Lookup {
    Hit(Storage),
    Miss(Option<Arc<Bytes>>),
}
pub(super) enum Storage {
    Staged(StagedSlice),
    Cached(Arc<Bytes>, u64, Range<usize>),
    Retained {
        bytes: Vec<u8>,
        offset: u64,
        _lease: GlobalResourceLease,
    },
}
impl Storage {
    /// Keep the verified subrange, not its enclosing authentication extents.
    pub(super) fn retain_exact(&self, admission: &TransferAdmission) -> Result<Self> {
        let exact = self.as_slice();
        let lease = admission.arbiter.admit(
            &admission.resource,
            admission.owner.clone(),
            &[AllocationRequest {
                kind: AllocationClass::ImmutableWeights,
                bytes: exact.len() as u64,
            }],
        )?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(exact.len())
            .map_err(|_| Error::Limit("retained tensor window allocation".into()))?;
        if bytes.capacity() != exact.len() {
            return Err(Error::State(
                "retained tensor window capacity changed".into(),
            ));
        }
        bytes.extend_from_slice(exact);
        Ok(Self::Retained {
            bytes,
            offset: self.source_offset(),
            _lease: lease,
        })
    }

    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Staged(s) => s.as_slice(),
            Self::Cached(b, _, range) => &b.span.as_slice()[range.clone()],
            Self::Retained { bytes, .. } => bytes,
        }
    }
    pub(super) fn source_offset(&self) -> u64 {
        match self {
            Self::Staged(s) => s.source_offset(),
            Self::Cached(_, offset, _) | Self::Retained { offset, .. } => *offset,
        }
    }
    pub(super) fn charged_bytes(&self) -> usize {
        match self {
            Self::Staged(s) => s.charged_bytes(),
            Self::Cached(b, _, _) => b._charge.bytes,
            Self::Retained { bytes, .. } => bytes.len(),
        }
    }
}
struct Entry {
    key: Key,
    data: Arc<Bytes>,
    touched: u64,
}
pub(super) struct Cache {
    entries: Vec<Entry>,
    budget: Option<Arc<Budget>>,
    prepaid: usize,
    clock: u64,
    hits: u64,
    misses: u64,
}
impl Cache {
    pub(super) fn max_window_bytes(&self) -> usize {
        if self.budget.is_some() { MAX_WINDOW } else { 0 }
    }
    pub(super) fn new(prepaid: usize) -> Result<Self> {
        let metadata = ENTRIES * std::mem::size_of::<Entry>() + 4096;
        let mut entries = Vec::new();
        let budget = if prepaid > metadata {
            entries
                .try_reserve_exact(ENTRIES)
                .map_err(|_| Error::Limit("source cache metadata allocation".into()))?;
            if entries.capacity() != ENTRIES {
                return Err(Error::Limit("source cache metadata capacity".into()));
            }
            Some(Arc::new(Budget {
                limit: prepaid - metadata,
                used: AtomicUsize::new(0),
            }))
        } else {
            None
        };
        Ok(Self {
            entries,
            budget,
            prepaid,
            clock: 0,
            hits: 0,
            misses: 0,
        })
    }
    pub(super) fn get(&mut self, key: Key) -> Lookup {
        if key.2 > MAX_WINDOW || self.budget.is_none() {
            return Lookup::Miss(None);
        }
        self.clock = self.clock.saturating_add(1);
        let mut boundary = None;
        for e in &mut self.entries {
            if e.key.0 != key.0 || key.1 < e.key.1 {
                continue;
            }
            let start = key.1 - e.key.1;
            if start >= e.key.2 as u64 {
                continue;
            }
            let start = start as usize;
            if key.2 <= e.key.2 - start {
                e.touched = self.clock;
                self.hits = self.hits.saturating_add(1);
                return Lookup::Hit(Storage::Cached(e.data.clone(), key.1, start..start + key.2));
            }
            // Prefer a later full hit; pin a partial match only on a miss.
            if e.data.span.in_last_extent(start) {
                boundary = Some(&e.data);
            }
        }
        self.misses = self.misses.saturating_add(1);
        Lookup::Miss(boundary.cloned())
    }
    pub(super) fn invalidate_shard(&mut self, shard: usize) {
        self.entries.retain(|e| e.key.0 != shard);
    }
    fn evict(&mut self) -> bool {
        let Some((i, _)) = self
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.touched)
        else {
            return false;
        };
        self.entries.swap_remove(i);
        true
    }
    pub(super) fn insert(&mut self, shard: usize, span: VerifiedSpan<&[u8]>) {
        let data = span.as_slice();
        let key = Key(shard, span.offset(), data.len());
        if data.is_empty() || data.len() > MAX_WINDOW || self.entries.iter().any(|e| e.key == key) {
            return;
        }
        let Some(budget) = self.budget.clone() else {
            return;
        };
        let bytes = data.len() + std::mem::size_of::<Bytes>() + 2 * std::mem::size_of::<usize>();
        if self.entries.len() == ENTRIES {
            self.evict();
        }
        let charge = loop {
            if let Some(charge) = budget.reserve(bytes) {
                break charge;
            }
            if !self.evict() {
                return;
            }
        };
        let Some(span) = span.try_copy() else {
            return;
        };
        self.clock = self.clock.saturating_add(1);
        self.entries.push(Entry {
            key,
            data: Arc::new(Bytes {
                span,
                _charge: charge,
            }),
            touched: self.clock,
        });
    }
    pub(super) fn stats(&self) -> WindowCacheStats {
        WindowCacheStats {
            budget_bytes: self.prepaid,
            live_payload_bytes: self
                .budget
                .as_ref()
                .map_or(0, |b| b.used.load(Ordering::Acquire)),
            entries: self.entries.len(),
            hits: self.hits,
            misses: self.misses,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn eviction_never_reclaims_a_live_reader_or_spends_its_capacity() {
        let mut c = Cache::new(128 * 1024).unwrap();
        let data = vec![0x5a; 64 * 1024];
        c.insert(0, VerifiedSpan::detached(1, &data));
        let Lookup::Hit(held) = c.get(Key(0, 1, data.len())) else {
            panic!("missing cached window");
        };
        let used = c.stats().live_payload_bytes;
        c.insert(0, VerifiedSpan::detached(2, &data));
        assert_eq!(c.stats().entries, 0);
        assert_eq!(c.stats().live_payload_bytes, used);
        assert_eq!(held.as_slice(), data);
        drop(held);
        assert_eq!(c.stats().live_payload_bytes, 0);
        c.insert(0, VerifiedSpan::detached(2, &data));
        assert!(matches!(c.get(Key(0, 2, data.len())), Lookup::Hit(_)));
        assert!(matches!(c.get(Key(1, 2, data.len())), Lookup::Miss(None)));
        assert!(matches!(c.get(Key(0, 1, data.len())), Lookup::Miss(None)));
        assert!(c.stats().live_payload_bytes <= c.stats().budget_bytes);
    }
    #[test]
    fn adjacent_windows_share_verified_bytes_without_extending_the_source_range() {
        let mut c = Cache::new(8 * 1024 * 1024).unwrap();
        let data: Vec<_> = (0..MAX_WINDOW).map(|n| (n % 251) as u8).collect();
        c.insert(1, VerifiedSpan::detached(64, &data));
        let used = c.stats().live_payload_bytes;
        for offset in [0, 1024 * 1024, 2 * 1024 * 1024, 3 * 1024 * 1024] {
            let Lookup::Hit(view) = c.get(Key(1, 64 + offset as u64, 1024 * 1024)) else {
                panic!("missing cached subrange");
            };
            assert_eq!(view.as_slice(), &data[offset..offset + 1024 * 1024]);
            assert_eq!(view.source_offset(), 64 + offset as u64);
            assert_eq!(c.stats().live_payload_bytes, used);
        }
        assert!(matches!(c.get(Key(0, 64, 1)), Lookup::Miss(None)));
        assert!(matches!(c.get(Key(1, 63, 1)), Lookup::Miss(None)));
        assert!(matches!(c.get(Key(1, u64::MAX, 2)), Lookup::Miss(None)));
        let Lookup::Miss(Some(boundary)) = c.get(Key(1, 65, data.len())) else {
            panic!("expected a pinned boundary, not a full hit");
        };
        let Lookup::Hit(held) = c.get(Key(1, 64, 1)) else {
            panic!("missing cached byte");
        };
        c.invalidate_shard(1);
        assert!(matches!(c.get(Key(1, 64, 1)), Lookup::Miss(None)));
        assert_eq!(held.as_slice(), &data[..1]);
        drop(held);
        assert_eq!(c.stats().live_payload_bytes, used);
        assert_eq!(boundary.span.as_slice(), data);
        drop(boundary);
        assert_eq!(c.stats().live_payload_bytes, 0);
    }
    #[test]
    fn disabled_and_large_streamed_windows_allocate_no_cache_payload() {
        let mut c = Cache::new(0).unwrap();
        c.insert(0, VerifiedSpan::detached(0, &[1]));
        assert_eq!(c.stats().live_payload_bytes, 0);
        let mut c = Cache::new(8 * 1024 * 1024).unwrap();
        let large = vec![1; MAX_WINDOW + 1];
        c.insert(0, VerifiedSpan::detached(0, &large));
        assert_eq!(c.stats().live_payload_bytes, 0);
        assert!(matches!(c.get(Key(0, 0, large.len())), Lookup::Miss(None)));
    }
}
