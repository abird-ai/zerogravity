//! Temporary exact-source code objects within one synchronous HIP catalogue.
use crate::prepared_native::{HipNativeAdmission, NativeRetention};
use cubecl_core::server::ServerError;

const CAPACITY_BYTES: usize = 16 * 1024 * 1024;
type Entry = (String, Vec<i8>);

pub(super) struct CatalogueCodeReuse {
    entries: Vec<Entry>,
    remaining: usize,
    // The separately admitted payload/table storage dies before its lease.
    _owner: NativeRetention,
}
impl CatalogueCodeReuse {
    pub(super) fn new(
        count: usize,
        admission: &dyn HipNativeAdmission,
    ) -> Result<Option<Self>, ServerError> {
        if count < 2 || count > CAPACITY_BYTES / size_of::<Entry>() {
            return Ok(None);
        }
        let Some(owner) = admission.reserve_catalogue_reuse(CAPACITY_BYTES)? else {
            return Ok(None);
        };
        let mut entries = Vec::new();
        if entries.try_reserve_exact(count).is_err() || entries.capacity() != count {
            return Ok(None);
        }
        Ok(Some(Self {
            entries,
            remaining: CAPACITY_BYTES - count * size_of::<Entry>(),
            _owner: owner,
        }))
    }

    pub(super) fn get(&self, source: &str) -> Option<&[i8]> {
        self.entries
            .iter()
            .find(|(text, _)| text == source)
            .map(|(_, code)| code.as_slice())
    }

    pub(super) fn insert(&mut self, source: String, code: Vec<i8>) {
        let Some(remaining) = source
            .capacity()
            .checked_add(code.capacity())
            .and_then(|bytes| self.remaining.checked_sub(bytes))
        else {
            return;
        };
        if self.entries.len() == self.entries.capacity() {
            return;
        }
        self.remaining = remaining;
        self.entries.push((source, code));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn exact_source_and_bounded_retention() {
        let mut reuse = CatalogueCodeReuse {
            entries: Vec::with_capacity(2),
            remaining: 100,
            _owner: Arc::new(()),
        };
        reuse.insert("source a".to_owned(), vec![1, 2]);
        assert_eq!(reuse.get("source a"), Some(&[1, 2][..]));
        assert!(reuse.get("source b").is_none());
        let remaining = reuse.remaining;
        reuse.insert("x".repeat(100), vec![3]);
        assert_eq!(reuse.remaining, remaining);
        assert_eq!(reuse.entries.len(), 1);
        reuse.insert("source b".to_owned(), vec![4]);
        reuse.insert("source c".to_owned(), vec![5]);
        assert_eq!(reuse.get("source b"), Some(&[4][..]));
        assert!(reuse.get("source c").is_none());
    }
}
