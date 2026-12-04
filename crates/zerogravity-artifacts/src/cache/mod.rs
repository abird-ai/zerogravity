//! Opt-in, offline artifact acquisition and explicit cache maintenance. A
//! `SnapshotLease` is verified data, never model/device readiness or a session
//! state authority. `SnapshotDescriptorLease` only binds a verified manifest to
//! held descriptors; its payloads require downstream authentication.
//!
//! Linux-local-filesystem first. Quotas coordinate cooperating writers within
//! this cache only, not arbitrary filesystem users or all process/UMA memory.
//! Read-only descriptors do not protect against a malicious same-UID writer;
//! the later model-loader bridge must verify the bytes of its owned copy.

#[cfg(unix)]
pub mod import_hf;
// Exact logical entry spelling on normalization-insensitive filesystems.
#[cfg(target_os = "linux")]
use rustix::fs;
#[cfg(target_os = "macos")]
#[path = "paths/namespace.rs"]
mod fs;
mod leases;
pub mod manifest;
pub mod paths;
pub mod provenance;
mod store;

pub use leases::{SnapshotDescriptorLease, SnapshotLease};
pub use manifest::{
    CacheLimits, DigestProvenance, FileRole, Manifest, ManifestEntry, ManifestSource, SourceLayout,
};
pub use store::{
    CacheMetadata, CacheStore, CacheTransaction, DiscoveredEntry, DiscoveredObject,
    DiscoveredTransaction, PartialObject, PartialSummary, SnapshotMetadata, VerificationProgress,
};

/// An established length or an explicit reservation bound. A bound is never
/// an observed object length; published manifest entries always contain exact
/// actual counts after the caller's source-completion checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByteLength {
    Exact(u64),
    AtMost(u64),
}

impl ByteLength {
    pub const fn exact(self) -> Option<u64> {
        match self {
            Self::Exact(bytes) => Some(bytes),
            Self::AtMost(_) => None,
        }
    }

    pub const fn maximum(self) -> u64 {
        match self {
            Self::Exact(bytes) | Self::AtMost(bytes) => bytes,
        }
    }
}

use crate::Error;
#[cfg(feature = "diagnostic-cache")]
use crate::Result;
use std::path::PathBuf;
use std::time::Duration;
pub use zerogravity_core::resource_arbiter::TransferAdmission;

#[derive(Clone, Debug)]
pub struct CacheOptions {
    pub root: Option<PathBuf>,
    pub disk_limit_bytes: u64,
    pub limits: CacheLimits,
    pub lock_timeout: Duration,
    pub buffer_bytes: usize,
}

impl CacheOptions {
    pub fn new(root: Option<PathBuf>, disk_limit_bytes: u64) -> Self {
        Self {
            root,
            disk_limit_bytes,
            limits: CacheLimits::default(),
            lock_timeout: Duration::from_secs(30),
            buffer_bytes: 64 * 1024,
        }
    }
}

/// Human-only cache name classification. Neither kind is model/source
/// authority; both always point at an immutable canonical snapshot digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByNameKind {
    Automatic,
    Alias,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByNameEntry {
    pub(crate) name: String,
    pub(crate) snapshot: String,
    pub(crate) kind: ByNameKind,
}

impl ByNameEntry {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn snapshot(&self) -> &str {
        &self.snapshot
    }

    pub const fn kind(&self) -> ByNameKind {
        self.kind
    }
}

/// Result of an explicit human-alias mutation. The alias metadata is the
/// human-layer source of truth; a projection warning means the by-name
/// directory should be refreshed, never that canonical model data changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByNameUpdate {
    pub(crate) name: String,
    pub(crate) snapshot: Option<String>,
    pub(crate) changed: bool,
    pub(crate) projection_warning: Option<String>,
}

impl ByNameUpdate {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn snapshot(&self) -> Option<&str> {
        self.snapshot.as_deref()
    }

    pub const fn changed(&self) -> bool {
        self.changed
    }

    pub fn projection_warning(&self) -> Option<&str> {
        self.projection_warning.as_deref()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishedSnapshot {
    pub(crate) digest: String,
    pub(crate) reference: Option<String>,
    pub(crate) by_name: Vec<String>,
    pub(crate) by_name_warning: Option<String>,
}

impl PublishedSnapshot {
    pub fn digest(&self) -> &str {
        &self.digest
    }

    pub fn reference(&self) -> Option<&str> {
        self.reference.as_deref()
    }

    /// Automatic flat lowercase human names materialized for this publication.
    /// Explicit user aliases are listed separately through the by-name APIs.
    /// Neither participates in model selection or snapshot authority.
    pub fn by_name(&self) -> &[String] {
        &self.by_name
    }

    /// A derived projection failure never downgrades an otherwise durable
    /// canonical snapshot/reference publication. Explicit refresh can repair it.
    pub fn by_name_warning(&self) -> Option<&str> {
        self.by_name_warning.as_deref()
    }
}

#[derive(Debug)]
pub enum CommitOutcome {
    Durable(PublishedSnapshot),
    /// The new complete binding is visible, but its durability was not proved.
    /// Never retry blindly or claim that the prior reference was rolled back.
    DurabilityUnknown {
        snapshot: PublishedSnapshot,
        reference: Option<String>,
        cause: Error,
    },
}

/// Filesystem allocation units for quota accounting, not preferred I/O sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilesystemProfile {
    pub block_bytes: u64,
    pub fragment_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskUsage {
    pub used_bytes: u64,
    pub reserved_bytes: u64,
    pub limit_bytes: u64,
}

/// Exact-target maintenance is explicit and never an automatic eviction policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimMode {
    DryRun,
    Apply,
}

/// Observed cooperative cache charge and namespace work, not filesystem free
/// space. Entry counts include hard links; they are not counts of freed inodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReclaimReport {
    pub(crate) snapshot: String,
    pub(crate) retired: bool,
    pub(crate) used_before_bytes: u64,
    pub(crate) used_after_bytes: Option<u64>,
    pub(crate) candidate_files: usize,
    pub(crate) candidate_directories: usize,
    pub(crate) removed_files: usize,
    pub(crate) removed_directories: usize,
    pub(crate) retained_blobs: usize,
    pub(crate) by_name_warning: Option<String>,
}

impl ReclaimReport {
    pub fn snapshot(&self) -> &str {
        &self.snapshot
    }

    /// Whether this request observed or began retirement. This does not mean a
    /// retired name still exists after successful completion.
    pub fn retired(&self) -> bool {
        self.retired
    }

    pub fn used_before_bytes(&self) -> u64 {
        self.used_before_bytes
    }

    /// None means a post-mutation inventory failed; no current charge or
    /// released charge was established for that incomplete operation.
    pub fn used_after_bytes(&self) -> Option<u64> {
        self.used_after_bytes
    }

    pub fn candidate_files(&self) -> usize {
        self.candidate_files
    }

    pub fn candidate_directories(&self) -> usize {
        self.candidate_directories
    }

    pub fn removed_files(&self) -> usize {
        self.removed_files
    }

    pub fn removed_directories(&self) -> usize {
        self.removed_directories
    }

    pub fn retained_blobs(&self) -> usize {
        self.retained_blobs
    }

    /// Human-only projection repair failure, if any. Canonical reclamation
    /// remains authoritative and can be followed by cache by-name refresh.
    pub fn by_name_warning(&self) -> Option<&str> {
        self.by_name_warning.as_deref()
    }
}

#[derive(Debug)]
pub enum ReclaimOutcome {
    DryRun(ReclaimReport),
    /// An activity or payload descriptor pin prevents this attempt. No target
    /// namespace entry has been changed.
    Busy,
    Referenced {
        references: usize,
    },
    Durable(ReclaimReport),
    /// Mutation began; retained names permit exact-target retry. Do not infer
    /// rollback or successful durability from a visible namespace change.
    Incomplete {
        report: ReclaimReport,
        cause: Error,
    },
}

#[cfg(feature = "diagnostic-cache")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheOperation {
    PartialFileSync,
    PartialRecordSync,
    PartialRecordInstall,
    PartialDirectorySync,
    DiscoveredManifestReady,
    ReservationFileSync,
    ReservationDirectorySync,
    StagingDirectorySync,
    ObjectFileSync,
    ObjectInstall,
    ObjectDirectorySync,
    ManifestFileSync,
    ManifestInstall,
    ManifestDirectorySync,
    SnapshotEntryInstall,
    SnapshotDirectorySync,
    SnapshotInstall,
    SnapshotParentSync,
    RefFileSync,
    ReferenceRecordInstall,
    ReferenceRecordDirectorySync,
    RefRename,
    RefDirectorySync,
    ByNameDirtyFileSync,
    ByNameDirtyDirectorySync,
    ByNameStateFileSync,
    ByNameStateInstall,
    ByNameStateDirectorySync,
    ByNameProjectionEntryInstall,
    ByNameProjectionDirectorySync,
    ByNameProjectionExchange,
    ByNameRootSync,
    ByNameDirtyRemove,
    RetirementRename,
    ReclaimUnlink,
    ReclaimDirectorySync,
}

#[cfg(feature = "diagnostic-cache")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheMoment {
    Before,
    After,
}

#[cfg(feature = "diagnostic-cache")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CachePoint {
    pub operation: CacheOperation,
    pub moment: CacheMoment,
    pub object: Option<usize>,
}

/// Explicit diagnostic callback; production has no environment-controlled
/// failure injection. Tests may return an I/O error or terminate their child.
#[cfg(feature = "diagnostic-cache")]
pub trait CacheHook: Send + Sync {
    fn point(&self, point: CachePoint) -> Result<()>;
}
