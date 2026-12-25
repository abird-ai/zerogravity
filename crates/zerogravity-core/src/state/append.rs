//! Contiguous, write-once host prefixes. Only the publishing coordinator
//! owns a cursor; snapshots and Bytes slices never acquire write authority.
use super::*;
use crate::numerics::ActivationPrecision;
use crate::resource_arbiter::GlobalResourceLease;
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Weak};

pub(super) type Cursors = BTreeMap<String, Cursor>;

struct Slab(Box<[UnsafeCell<MaybeUninit<u8>>]>);

// SAFETY: the sole, non-cloneable Cursor initializes disjoint ranges in
// order. Prefix exposes only initialized, immutable bytes below that cursor.
unsafe impl Sync for Slab {}

#[derive(Default)]
pub(super) struct Cursor {
    // Even a transient upgrade racing the last slice drop must hold a lease.
    latest: Weak<Prefix>,
    checked: [AtomicUsize; 2],
}

/// A numerical view of immutable host state. Only an exact, live prefix
/// of the current allocation can reuse validation. Copies scan in full.
pub struct HostPrefix<'a> {
    words: &'a [f32],
    checked: Option<&'a [AtomicUsize; 2]>,
}

impl TaskCoordinator {
    pub fn host_prefix<'a>(&'a self, name: &str, words: &'a [f32]) -> HostPrefix<'a> {
        let checked = self.append.get(name).and_then(|c| {
            let latest = c.latest.upgrade()?;
            (!words.is_empty()
                && latest.slab.0.as_ptr().cast::<f32>() == words.as_ptr()
                && std::mem::size_of_val(words) <= latest.len)
                .then_some(&c.checked)
        });
        HostPrefix { words, checked }
    }
}

impl<'a> HostPrefix<'a> {
    pub fn validate(self, precision: ActivationPrecision) -> Result<&'a [f32]> {
        let index = match precision {
            ActivationPrecision::F32 => 0,
            ActivationPrecision::Bf16WidenedF32 => 1,
        };
        let Some(checked) = self.checked.map(|c| &c[index]) else {
            precision.validate_values(self.words)?;
            return Ok(self.words);
        };
        // This is a memoized property of already published words, not
        // synchronization for the payload. No failed scan advances it.
        let start = checked.load(Ordering::Relaxed);
        if start < self.words.len() {
            precision.validate_values(&self.words[start..])?;
            checked.fetch_max(self.words.len(), Ordering::Relaxed);
        }
        Ok(self.words)
    }
}

struct Prefix {
    slab: Arc<Slab>,
    len: usize,
    // Each root covers the full allocation; never retain a previous
    // root's recurrent state charge through an appended prefix.
    _lease: Arc<GlobalResourceLease>,
}

struct View(Arc<Prefix>);

impl AsRef<[u8]> for View {
    fn as_ref(&self) -> &[u8] {
        let prefix = &self.0;
        // SAFETY: constructed only after initializing the entire prefix.
        unsafe {
            std::slice::from_raw_parts(
                UnsafeCell::raw_get(prefix.slab.0.as_ptr()).cast(),
                prefix.len,
            )
        }
    }
}

impl Cursor {
    pub(super) fn append(
        &mut self,
        prior: &[u8],
        suffix: &[u8],
        capacity: usize,
        lease: Arc<GlobalResourceLease>,
    ) -> Result<Bytes> {
        let len = prior
            .len()
            .checked_add(suffix.len())
            .filter(|&n| !suffix.is_empty() && n <= capacity)
            .ok_or_else(|| Error::State("invalid host append extent".into()))?;
        // A restored snapshot, cancelled append or replaced domain may no
        // longer end at the writable tail. Fork instead of overwriting it.
        let slab = match self.latest.upgrade() {
            Some(latest)
                if latest.len == prior.len()
                    && latest.slab.0.len() == capacity
                    && latest.slab.0.as_ptr().cast::<u8>() == prior.as_ptr() =>
            {
                latest.slab.clone()
            }
            _ => {
                let mut data = Vec::new();
                data.try_reserve_exact(capacity)
                    .map_err(|_| Error::Limit("host append allocation".into()))?;
                data.extend(prior.iter().map(|&x| UnsafeCell::new(MaybeUninit::new(x))));
                data.resize_with(capacity, || UnsafeCell::new(MaybeUninit::uninit()));
                self.checked = Default::default();
                Arc::new(Slab(data.into_boxed_slice()))
            }
        };
        // SAFETY: fresh or exactly at the unique cursor, within capacity.
        // Existing readers can see no byte in this uninitialized tail.
        unsafe {
            std::ptr::copy_nonoverlapping(
                suffix.as_ptr(),
                UnsafeCell::raw_get(slab.0.as_ptr().add(prior.len())).cast::<u8>(),
                suffix.len(),
            );
        }
        let prefix = Arc::new(Prefix {
            slab,
            len,
            _lease: lease,
        });
        self.latest = Arc::downgrade(&prefix);
        Ok(Bytes::from_owner(View(prefix)))
    }
}
