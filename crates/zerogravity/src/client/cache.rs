//! Supervised cache observations and explicit maintenance through original owners.
use super::Client;
#[cfg(unix)]
use crate::cache::{ByNameUpdate, ReclaimMode, ReclaimOutcome};
use crate::{
    cache::VerificationProgress,
    control::CachedModelDetail,
    run_policy::SourceSelector,
    service::{Operation, OperationKind, RetainedValue},
};
use std::{path::PathBuf, sync::Arc};

impl Client {
    pub fn inspect_cached(
        &self,
        root: PathBuf,
        selector: SourceSelector,
        pin: Option<String>,
    ) -> Operation<Arc<CachedModelDetail>> {
        self.shared.submit_recorded(
            OperationKind::CacheInspection,
            move |runtime, _| {
                Ok(Arc::new(runtime.control().inspect_cached(
                    &root,
                    &selector,
                    pin.as_deref(),
                )?))
            },
            |value| RetainedValue::Cached(Arc::clone(value)),
        )
    }
    pub fn verify_cached(
        &self,
        root: PathBuf,
        selector: SourceSelector,
        pin: Option<String>,
    ) -> Operation<Arc<CachedModelDetail>> {
        self.verify_cached_observed(root, selector, pin, |_| {})
    }
    pub fn verify_cached_observed(
        &self,
        root: PathBuf,
        selector: SourceSelector,
        pin: Option<String>,
        observe: impl FnMut(VerificationProgress) + Send + 'static,
    ) -> Operation<Arc<CachedModelDetail>> {
        self.shared.submit_recorded(
            OperationKind::CacheVerification,
            move |runtime, cancel| {
                Ok(Arc::new(runtime.control().verify_cached_observed(
                    &root,
                    &selector,
                    pin.as_deref(),
                    cancel,
                    observe,
                )?))
            },
            |value| RetainedValue::Cached(Arc::clone(value)),
        )
    }
    #[cfg(unix)]
    pub fn alias_cached(
        &self,
        root: PathBuf,
        digest: String,
        name: String,
    ) -> Operation<Arc<ByNameUpdate>> {
        self.shared.submit_recorded(
            OperationKind::CacheAlias,
            move |runtime, _| {
                Ok(Arc::new(
                    runtime.control().alias_cached(&root, &digest, &name)?,
                ))
            },
            |value| RetainedValue::CacheAlias(Arc::clone(value)),
        )
    }
    #[cfg(unix)]
    pub fn reclaim_cached(
        &self,
        root: PathBuf,
        digest: String,
        mode: ReclaimMode,
    ) -> Operation<Arc<ReclaimOutcome>> {
        self.shared.submit_recorded(
            OperationKind::CacheReclamation,
            move |runtime, cancel| {
                Ok(Arc::new(
                    runtime
                        .control()
                        .reclaim_cached(&root, &digest, mode, cancel)?,
                ))
            },
            |value| RetainedValue::Reclaimed(Arc::clone(value)),
        )
    }
}

pub(crate) fn cached_bytes(value: &CachedModelDetail) -> usize {
    let source = value.manifest.source();
    value.manifest.entries().iter().fold(
        std::mem::size_of::<CachedModelDetail>()
            .saturating_add(value.snapshot.capacity())
            .saturating_add(source.provider().len())
            .saturating_add(source.repository().len())
            .saturating_add(source.revision().len()),
        |bytes, entry| {
            bytes
                .saturating_add(std::mem::size_of_val(entry))
                .saturating_add(entry.path().len())
                .saturating_add(entry.digest().len())
        },
    )
}
#[cfg(unix)]
pub(crate) fn reclaim_bytes(value: &ReclaimOutcome) -> usize {
    let report = match value {
        ReclaimOutcome::DryRun(report)
        | ReclaimOutcome::Durable(report)
        | ReclaimOutcome::Incomplete { report, .. } => Some(report),
        ReclaimOutcome::Busy | ReclaimOutcome::Referenced { .. } => None,
    };
    let payload = report.map_or(0, |report| {
        report
            .snapshot()
            .len()
            .saturating_add(report.by_name_warning().map_or(0, str::len))
    });
    // An incomplete outcome preserves its original native cause. As with
    // retained failures, opaque causal allocations are not a physical measure.
    std::mem::size_of::<ReclaimOutcome>().saturating_add(payload)
}
