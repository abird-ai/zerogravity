use super::paths::{
    CacheLock, CacheNode, PayloadAccess, RootDir, process_root, stamp, validate_digest,
    validate_relative_path,
};
use super::{
    ByteLength, CacheOptions, CommitOutcome, DigestProvenance, DiskUsage, FileRole,
    FilesystemProfile, Manifest, ManifestEntry, ManifestSource, PublishedSnapshot,
    SnapshotDescriptorLease, SnapshotLease, TransferAdmission,
};
#[cfg(feature = "diagnostic-cache")]
use super::{CacheHook, CacheMoment, CacheOperation, CachePoint};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use zerogravity_core::resource_arbiter::{AllocationClass, AllocationRequest, GlobalResourceLease};

#[path = "store/metadata.rs"]
mod metadata;
#[cfg(unix)]
use super::{ByNameEntry, ByNameKind, ByNameUpdate};
pub use metadata::{CacheMetadata, SnapshotMetadata};
#[cfg(unix)]
#[path = "by_name.rs"]
mod by_name;

const UNIT: u64 = 4096;
pub(super) const MAX_NODES: usize = 131_072;
const CONTROL_LIMIT: usize = 4096;
const ROOT_DIRECTORIES: &[&str] = &[
    "locks",
    "blobs/sha256",
    "manifests",
    "snapshots",
    "refs",
    "reference-records",
    "staging",
];

#[path = "partials.rs"]
mod partials;
pub use partials::{DiscoveredObject, PartialObject, PartialSummary};
#[cfg(unix)]
#[path = "maintenance.rs"]
mod maintenance;

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Policy {
    schema: String,
    disk_limit_bytes: u64,
    block_allowance: u64,
    inode_allowance: u64,
    max_nodes: usize,
    filesystem_block_bytes: u64,
    filesystem_fragment_bytes: u64,
}

impl Policy {
    fn expected(disk_limit_bytes: u64, filesystem: FilesystemProfile) -> Self {
        Self {
            schema: "zerogravity.cache.policy.v2".into(),
            disk_limit_bytes,
            block_allowance: UNIT,
            inode_allowance: UNIT,
            max_nodes: MAX_NODES,
            filesystem_block_bytes: filesystem.block_bytes,
            filesystem_fragment_bytes: filesystem.fragment_bytes,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reservation {
    schema: String,
    remaining: u64,
    snapshot: String,
    objects: Vec<String>,
}

struct StagedObject<'a> {
    path: &'a str,
    file: &'a File,
    digest: &'a str,
    bytes: u64,
}

// One private payload per known digest, or per first-seen path. A capped
// alias shares the largest peak but cannot contradict a trusted exact size.
struct PayloadPeak {
    maximum: u64,
    smallest: u64,
    exact: Option<u64>,
}

impl PayloadPeak {
    fn new(bytes: u64, exact: Option<u64>) -> Self {
        Self {
            maximum: bytes,
            smallest: bytes,
            exact,
        }
    }

    fn include(&mut self, length: ByteLength, trusted: bool) -> Result<()> {
        self.maximum = self.maximum.max(length.maximum());
        self.smallest = self.smallest.min(length.maximum());
        if trusted
            && let Some(bytes) = length.exact()
            && self.exact.replace(bytes).is_some_and(|old| old != bytes)
        {
            return Err(Error::Malformed(
                "one digest has conflicting lengths".into(),
            ));
        }
        if self.exact.is_some_and(|bytes| bytes > self.smallest) {
            return Err(Error::Malformed(
                "exact digest length exceeds another entry's cap".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    schema: String,
    name: String,
    snapshot: String,
}

struct Inner {
    root: RootDir,
    options: CacheOptions,
    filesystem: FilesystemProfile,
    protected: bool,
}

#[derive(Clone)]
pub struct CacheStore {
    inner: Arc<Inner>,
    #[cfg(feature = "diagnostic-cache")]
    hook: Option<Arc<dyn CacheHook>>,
}

pub struct CacheTransaction {
    store: CacheStore,
    manifest: Manifest,
    digest: String,
    attempt: String,
    complete: BTreeSet<String>,
    credited: BTreeMap<String, (u64, u64)>,
    claims: BTreeMap<String, Option<String>>,
    cancel: Arc<AtomicBool>,
    buffer: Vec<u8>,
    // Keep ownership until cleanup has finished; kernel lock ownership, not a
    // PID test, determines whether an abandoned reservation may be recovered.
    owner_lock: Option<CacheLock>,
    // A durable checkpoint keeps this exact attempt's physical inodes named
    // after interruption. Dead-owner future reservations still end normally.
    retained_partials: BTreeSet<usize>,
    _memory: GlobalResourceLease,
    // Maintenance cannot reclaim a credited blob during import. Last
    // field: all transaction handles and cleanup finish before releasing it.
    _activity: Option<CacheLock>,
}

/// Reserve an exact length or an explicit full cap before payload I/O. A
/// missing raw SHA256 is first-seen content, never unbounded transfer authority.
#[derive(Clone, Debug)]
pub struct DiscoveredEntry {
    path: String,
    length: ByteLength,
    role: FileRole,
    sha256: Option<String>,
}
impl DiscoveredEntry {
    pub fn new(
        path: impl Into<String>,
        bytes: u64,
        role: FileRole,
        sha256: Option<String>,
    ) -> Result<Self> {
        Self::new_with_length(path, ByteLength::Exact(bytes), role, sha256)
    }

    pub fn new_with_length(
        path: impl Into<String>,
        length: ByteLength,
        role: FileRole,
        sha256: Option<String>,
    ) -> Result<Self> {
        if length == ByteLength::AtMost(0) {
            return Err(Error::Limit("capped cache length must be positive".into()));
        }
        let path = path.into();
        validate_relative_path(&path)?;
        if let Some(hash) = &sha256 {
            validate_digest(hash)?;
        }
        Ok(Self {
            path,
            length,
            role,
            sha256,
        })
    }
}

/// Same owned attempt, reservation, publisher and cleanup as A1. Planning
/// digests are private accounting keys: this type has no way to publish them.
/// Only the final actual-byte Manifest can reach CacheTransaction::commit.
pub struct DiscoveredTransaction {
    inner: CacheTransaction,
    entries: Vec<DiscoveredEntry>,
    verified: BTreeMap<String, ManifestEntry>,
}

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| Error::Limit("cache accounting overflow".into()))
}

fn charge(bytes: u64) -> Result<u64> {
    let rounded = bytes
        .checked_add(UNIT - 1)
        .ok_or_else(|| Error::Limit("cache size overflow".into()))?
        / UNIT
        * UNIT;
    add(rounded, UNIT)
}

// At most MAX_NODES borrowed pointers, independently bounded from inode
// payloads. Sorting avoids an allocator-dependent B-tree per cached inode.
fn inode_charge<'a>(nodes: impl Iterator<Item = &'a CacheNode>) -> Result<u64> {
    let mut ordered: Vec<_> = nodes.collect();
    ordered.sort_unstable_by_key(|node| (node.dev, node.ino));
    let mut total = 0;
    let mut previous = None;
    let mut largest = 0;
    for node in ordered {
        let key = (node.dev, node.ino);
        if previous != Some(key) {
            total = add(total, largest)?;
            largest = 0;
            previous = Some(key);
        }
        largest = largest.max(charge(node.bytes)?.max(add(node.allocated_bytes, UNIT)?));
    }
    add(total, largest)
}

/// Conservative cooperative quota accounting, not filesystem free bytes.
/// Caller owns publication; both observation and admission use the same
/// physical inode charge and live attempt-reservation calculation.
fn account_usage(
    root: &RootDir,
    limits: &super::CacheLimits,
    disk_limit_bytes: u64,
    attempt_lock_owner: impl Fn(&str) -> Result<CacheLock>,
    read: impl Fn(&str, usize) -> Result<Vec<u8>>,
) -> Result<(DiskUsage, Vec<CacheNode>)> {
    let mut nodes = root.walk_canonical_tree(MAX_NODES)?;
    let mut live = Vec::new();
    let mut refresh = false;
    for node in &nodes {
        if node.is_directory
            || !node.path.starts_with("staging/")
            || !node.path.ends_with("/reservation.json")
        {
            continue;
        }
        let parts: Vec<_> = node.path.split('/').collect();
        if parts.get(2..4) == Some(&["snapshot", "files"]) {
            continue; // A logical payload may itself be named reservation.json.
        }
        if parts.len() != 3 {
            return Err(Error::Malformed("foreign cache reservation path".into()));
        }
        match attempt_lock_owner(&format!("attempt-{}", parts[1])) {
            Ok(guard) => {
                guard.ensure_bound()?;
                refresh = true;
            }
            Err(Error::Limit(_)) => live.push(parts[1].to_owned()),
            Err(e) => return Err(e),
        }
    }
    if refresh {
        // A writer could have appended and exited during the first walk.
        // Publication excludes new attempts and cleanup. Keep charging every
        // observed live peak, but sample dead owners' final bytes anew.
        drop(nodes);
        nodes = root.walk_canonical_tree(MAX_NODES)?;
    }
    let used = inode_charge(nodes.iter())?;
    let mut reserved = 0;
    for attempt in live {
        let staging = format!("staging/{attempt}");
        let record: Reservation = serde_json::from_slice(&read(
            &format!("{staging}/reservation.json"),
            limits.max_manifest_bytes + CONTROL_LIMIT,
        )?)
        .map_err(|e| Error::Malformed(e.to_string()))?;
        if record.schema != "zerogravity.cache.reservation.v1"
            || record.objects.len() > limits.max_files
        {
            return Err(Error::Malformed("unknown cache reservation".into()));
        }
        validate_digest(&record.snapshot)?;
        for object in &record.objects {
            validate_digest(object)?;
        }
        // Neither legacy named cohorts nor snapshot payload links prove a
        // private allocation: a concurrent fill may be a different inode.
        let lock = format!("locks/attempt-{attempt}");
        let staging_prefix = staging.clone() + "/";
        let snapshot_files = format!("{staging}/snapshot/files/");
        let consumed = inode_charge(nodes.iter().filter(|node| {
            node.path == lock
                || node.path == staging
                || (node.path.starts_with(&staging_prefix)
                    && (node.is_directory || !node.path.starts_with(&snapshot_files)))
        }))?;
        reserved = add(reserved, record.remaining.saturating_sub(consumed))?;
    }
    Ok((
        DiskUsage {
            used_bytes: used,
            reserved_bytes: reserved,
            limit_bytes: disk_limit_bytes,
        },
        nodes,
    ))
}

#[cfg(unix)]
fn io(error: rustix::io::Errno) -> Error {
    Error::Io(error.into())
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Acquire) {
        Err(Error::State("cache operation canceled".into()))
    } else {
        Ok(())
    }
}

fn reference_key(name: &str) -> Result<String> {
    if name.is_empty() || name.len() > 4096 || name.chars().any(char::is_control) {
        return Err(Error::Malformed("invalid cache reference name".into()));
    }
    Ok(format!("refs/{}.json", digest(name.as_bytes())))
}

fn checked_filesystem(block_bytes: u64, fragment_bytes: u64) -> Result<FilesystemProfile> {
    if block_bytes == 0
        || fragment_bytes == 0
        || block_bytes > UNIT
        || fragment_bytes > UNIT
        || !block_bytes.is_power_of_two()
        || !fragment_bytes.is_power_of_two()
    {
        return Err(Error::Unsupported(format!(
            "cache quota requires power-of-two allocation units of at most {UNIT} bytes; observed block={block_bytes}, fragment={fragment_bytes} bytes"
        )));
    }
    Ok(FilesystemProfile {
        block_bytes,
        fragment_bytes,
    })
}

// A cooperative hardlink changes ctime/nlink without changing payload. Verify
// the bounded observed bytes and opened inode/length/mtime, not link metadata.
// This does not freeze a mutable same-UID inode: A3 must hash its owned copy.
// The private generic observer enables deterministic unit interleavings; the
// production instantiation is a zero-sized no-op, with no public hook/runtime.
fn verify_opened_file(
    mut file: File,
    expected: &str,
    bytes: u64,
    cancel: &AtomicBool,
    mut after_chunk: impl FnMut(&File, u64) -> Result<()>,
) -> Result<File> {
    check_cancel(cancel)?;
    let before = stamp(&file)?;
    if before.bytes != bytes {
        return Err(Error::Malformed("cache object length mismatch".into()));
    }
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut remaining = bytes;
    while remaining != 0 {
        check_cancel(cancel)?;
        let count = buffer.len().min(remaining.min(usize::MAX as u64) as usize);
        let read = file.read(&mut buffer[..count])?;
        check_cancel(cancel)?;
        if read == 0 {
            return Err(Error::Malformed(
                "cache object truncated while verifying".into(),
            ));
        }
        hasher.update(&buffer[..read]);
        remaining -= read as u64;
        after_chunk(&file, bytes - remaining)?;
        check_cancel(cancel)?;
    }
    check_cancel(cancel)?;
    if file.read(&mut buffer[..1])? != 0 {
        return Err(Error::Malformed("cache object grew while verifying".into()));
    }
    check_cancel(cancel)?;
    let after = stamp(&file)?;
    let actual = format!("{:x}", hasher.finalize());
    check_cancel(cancel)?;
    if before.identity != after.identity
        || before.bytes != after.bytes
        || before.modified != after.modified
        || actual != expected
    {
        return Err(Error::Malformed(
            "cache object digest or identity mismatch".into(),
        ));
    }
    file.seek(SeekFrom::Start(0))?;
    Ok(file)
}

// Verify the actual owned control bytes as they are copied, rather than hash
// the opened file and assume the later copy observed identical mutable bytes.
fn read_control_cancellable(
    reader: &mut impl Read,
    expected: &str,
    count: usize,
    cancel: &AtomicBool,
) -> Result<Vec<u8>> {
    check_cancel(cancel)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(count)
        .map_err(|_| Error::Limit("control object allocation refused".into()))?;
    bytes.resize(count, 0);
    let mut hasher = Sha256::new();
    let mut offset = 0;
    while offset < count {
        check_cancel(cancel)?;
        let end = count.min(offset + 64 * 1024);
        let read = reader.read(&mut bytes[offset..end])?;
        check_cancel(cancel)?;
        if read == 0 {
            return Err(Error::Malformed(
                "acquisition control content changed".into(),
            ));
        }
        hasher.update(&bytes[offset..offset + read]);
        offset += read;
    }
    check_cancel(cancel)?;
    let trailing = reader.read(&mut [0u8; 1])?;
    check_cancel(cancel)?;
    let actual = format!("{:x}", hasher.finalize());
    check_cancel(cancel)?;
    if trailing != 0 || actual != expected {
        return Err(Error::Malformed(
            "acquisition control content changed".into(),
        ));
    }
    Ok(bytes)
}

/// Bytes read for hashing are not yet authenticated; a file advances
/// files_verified only after its digest and descriptor checks succeed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct VerificationProgress {
    pub bytes_read: u64,
    pub total_bytes: u64,
    pub files_verified: usize,
    pub total_files: usize,
}

impl CacheStore {
    pub fn open(options: CacheOptions) -> Result<Self> {
        Self::open_inner(options, true)
    }

    /// Open an existing cache without adopting an absent or policy-less root.
    /// Explicit maintenance must never create the target it was asked to clean.
    pub fn open_existing(options: CacheOptions) -> Result<Self> {
        Self::open_inner(options, false)
    }

    /// Like `open_existing`, but an absent root is `None`. Missing contents of
    /// a present root remain errors.
    pub fn open_if_present(options: CacheOptions) -> Result<Option<Self>> {
        Self::validate_options(&options)?;
        let path = process_root(options.root.as_deref())?;
        match RootDir::open(&path, false) {
            Ok(root) => Self::initialize_root(options, root, false).map(Some),
            Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn open_inner(options: CacheOptions, create: bool) -> Result<Self> {
        Self::validate_options(&options)?;
        let path = process_root(options.root.as_deref())?;
        let root = RootDir::open(&path, create)?;
        Self::initialize_root(options, root, create)
    }

    pub(super) fn validate_options(options: &CacheOptions) -> Result<()> {
        options.limits.validate()?;
        if options.disk_limit_bytes == 0
            || options.buffer_bytes == 0
            || options.buffer_bytes > 1024 * 1024
            || options.lock_timeout.is_zero()
        {
            return Err(Error::Limit(
                "invalid cache quota, buffer or lock deadline".into(),
            ));
        }
        Ok(())
    }

    /// The explicit local importer proves disjointness using this same opened
    /// capability before allowing initialization. Never reopen its pathname.
    #[cfg(unix)]
    pub(super) fn initialize_import_root(options: CacheOptions, root: RootDir) -> Result<Self> {
        Self::initialize_root(options, root, true)
    }

    fn initialize_root(options: CacheOptions, root: RootDir, create: bool) -> Result<Self> {
        Self::validate_options(&options)?;
        let (block, fragment) = root.allocation_profile()?;
        let filesystem = checked_filesystem(block, fragment)?;
        for name in ROOT_DIRECTORIES {
            root.open_dir(name, create)?;
        }
        let mut result = Self {
            inner: Arc::new(Inner {
                root,
                options,
                filesystem,
                protected: false,
            }),
            #[cfg(feature = "diagnostic-cache")]
            hook: None,
        };
        let cancel = AtomicBool::new(false);
        let lock = match result.publication_lock(&cancel) {
            Ok(lock) => lock,
            Err(Error::Io(error)) if create && error.kind() == std::io::ErrorKind::NotFound => {
                // Only a policy-less initializer may bootstrap publication.
                // Racing fresh initializers still open the same stable inode.
                match result
                    .inner
                    .root
                    .payload("policy.json", PayloadAccess::Read)
                {
                    Err(Error::Io(policy_error))
                        if policy_error.kind() == std::io::ErrorKind::NotFound =>
                    {
                        result.inner.root.lock(
                            "publication",
                            result.inner.options.lock_timeout,
                            &cancel,
                        )?
                    }
                    // A concurrent initializer may have published the policy.
                    Ok(_) => result.publication_lock(&cancel)?,
                    Err(error) => return Err(error),
                }
            }
            Err(error) => return Err(error),
        };
        let mut expected = Policy::expected(result.inner.options.disk_limit_bytes, filesystem);
        let protected = match result.read("policy.json", CONTROL_LIMIT) {
            Ok(bytes) => {
                let actual: Policy =
                    serde_json::from_slice(&bytes).map_err(|e| Error::Malformed(e.to_string()))?;
                let protected = match actual.schema.as_str() {
                    "zerogravity.cache.policy.v1" => false,
                    "zerogravity.cache.policy.v2" => true,
                    _ => return Err(Error::State("unsupported cache root policy".into())),
                };
                expected.schema.clone_from(&actual.schema);
                if actual != expected {
                    return Err(Error::State(
                        "cache policy differs from persistent root policy".into(),
                    ));
                }
                if protected {
                    result.inner.root.open_dir("retirement", false)?;
                    result.inner.root.require_lock("activity")?;
                }
                protected
            }
            Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound && create => {
                // A missing policy is not evidence that previously written
                // payloads had protected readers. Only a genuinely fresh root
                // may enter v2; our empty initializer dirs/locks are harmless.
                for node in result.inner.root.walk_tree(MAX_NODES)? {
                    let allowed = if node.is_directory {
                        matches!(
                            node.path.as_str(),
                            "." | "locks"
                                | "blobs"
                                | "blobs/sha256"
                                | "manifests"
                                | "snapshots"
                                | "refs"
                                | "reference-records"
                                | "staging"
                                | "retirement"
                        )
                    } else {
                        matches!(node.path.as_str(), "locks/publication" | "locks/activity")
                    };
                    if !allowed {
                        return Err(Error::State(
                            "policy-less cache data cannot adopt protected reclamation".into(),
                        ));
                    }
                }
                result.inner.root.open_dir("retirement", true)?;
                // No protected policy/readers exist yet. Bootstrap the stable
                // activity inode under first-initializer publication ownership;
                // never add it to an existing v1 root merely by opening it.
                let initial_activity =
                    result
                        .inner
                        .root
                        .lock("activity", Duration::ZERO, &cancel)?;
                initial_activity.ensure_bound()?;
                result.sync_dir("locks")?;
                result.write_new(
                    "policy.json",
                    &serde_json::to_vec(&expected).map_err(|e| Error::Malformed(e.to_string()))?,
                )?;
                result.sync_dir("")?;
                true
            }
            Err(e) => return Err(e),
        };
        Arc::get_mut(&mut result.inner)
            .ok_or_else(|| Error::State("cache initialization unexpectedly aliased".into()))?
            .protected = protected;
        lock.ensure_bound()?;
        let usage = result.usage_locked()?;
        if add(usage.used_bytes, usage.reserved_bytes)? > usage.limit_bytes {
            return Err(Error::Limit(
                "cache already exceeds configured quota".into(),
            ));
        }
        Ok(result)
    }

    #[cfg(feature = "diagnostic-cache")]
    pub fn with_hook(mut self, hook: Arc<dyn CacheHook>) -> Self {
        self.hook = Some(hook);
        self
    }

    #[cfg(feature = "diagnostic-cache")]
    fn point(
        &self,
        operation: CacheOperation,
        moment: CacheMoment,
        object: Option<usize>,
    ) -> Result<()> {
        if let Some(hook) = &self.hook {
            hook.point(CachePoint {
                operation,
                moment,
                object,
            })?;
        }
        Ok(())
    }

    fn lock(&self, name: &str, cancel: &AtomicBool) -> Result<CacheLock> {
        self.inner
            .root
            .lock(name, self.inner.options.lock_timeout, cancel)
    }

    fn publication_lock(&self, cancel: &AtomicBool) -> Result<CacheLock> {
        self.inner
            .root
            .lock_existing("publication", self.inner.options.lock_timeout, cancel)
    }

    fn activity(&self, cancel: &AtomicBool) -> Result<Option<CacheLock>> {
        check_cancel(cancel)?;
        if !self.inner.protected {
            return Ok(None);
        }
        self.inner
            .root
            .lock_shared("activity", self.inner.options.lock_timeout, cancel)
            .map(Some)
    }

    #[cfg(unix)]
    fn require_protected_root(&self) -> Result<()> {
        if !self.inner.protected {
            return Err(Error::Unsupported(
                "reclamation requires an originally protected v2 cache root".into(),
            ));
        }
        Ok(())
    }

    #[cfg(unix)]
    fn try_maintenance_activity(&self, cancel: &AtomicBool) -> Result<Option<CacheLock>> {
        match self
            .inner
            .root
            .lock_existing("activity", Duration::ZERO, cancel)
        {
            Ok(guard) => Ok(Some(guard)),
            Err(Error::Limit(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn read(&self, path: &str, limit: usize) -> Result<Vec<u8>> {
        let file = self.inner.root.payload(path, PayloadAccess::Read)?;
        let mut bytes = Vec::new();
        file.take(limit as u64 + 1).read_to_end(&mut bytes)?;
        if bytes.len() > limit {
            return Err(Error::Limit("cache metadata exceeds bound".into()));
        }
        Ok(bytes)
    }

    fn write_new(&self, path: &str, bytes: &[u8]) -> Result<()> {
        let mut file = self.inner.root.payload(path, PayloadAccess::CreateWrite)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    }

    fn sync_dir(&self, path: &str) -> Result<()> {
        self.inner.root.sync_dir(path)
    }

    fn unlink(&self, path: &str, directory: bool) -> Result<()> {
        self.inner.root.unlink(path, directory)
    }

    fn link(&self, from: &str, to: &str) -> Result<()> {
        self.inner.root.publish(from, to, false, false)
    }

    fn rename(&self, from: &str, to: &str, replace: bool) -> Result<()> {
        self.inner.root.publish(from, to, true, replace)
    }

    fn verify_file_cancellable(
        &self,
        path: &str,
        expected: &str,
        bytes: u64,
        cancel: &AtomicBool,
    ) -> Result<File> {
        check_cancel(cancel)?;
        let file = self.inner.root.payload(path, PayloadAccess::Read)?;
        verify_opened_file(file, expected, bytes, cancel, |_, _| Ok(()))
    }

    fn usage_locked(&self) -> Result<DiskUsage> {
        Ok(self.inventory_locked()?.0)
    }

    fn inventory_locked(&self) -> Result<(DiskUsage, Vec<CacheNode>)> {
        account_usage(
            &self.inner.root,
            &self.inner.options.limits,
            self.inner.options.disk_limit_bytes,
            |name| {
                self.inner
                    .root
                    .lock_shared(name, Duration::ZERO, &AtomicBool::new(false))
            },
            |path, limit| self.read(path, limit),
        )
    }

    /// Identity of the pinned root capability, independent of later pathname
    /// replacement. It is not a model/source identity or disk-free attestation.
    pub fn root_identity(&self) -> (u64, u64) {
        self.inner.root.identity()
    }

    pub fn filesystem_profile(&self) -> FilesystemProfile {
        self.inner.filesystem
    }

    pub fn usage(&self) -> Result<DiskUsage> {
        let lock = self.publication_lock(&AtomicBool::new(false))?;
        lock.ensure_bound()?;
        self.usage_locked()
    }

    /// Bounded offline listing of complete immutable snapshots. This does not
    /// confer model readiness or authenticate a cached first-seen upstream.
    pub fn list_snapshots(&self) -> Result<Vec<String>> {
        let lock = self.publication_lock(&AtomicBool::new(false))?;
        lock.ensure_bound()?;
        let mut result = Vec::new();
        for node in self.inner.root.walk_canonical_tree(MAX_NODES)? {
            if let Some(name) = node.path.strip_prefix("snapshots/")
                && node.is_directory
                && !name.contains('/')
            {
                validate_digest(name)?;
                // A complete snapshot always has a valid bound manifest;
                // malformed/incomplete entries refuse rather than look ready.
                let manifest = Manifest::from_json(
                    &self.read(
                        &format!("snapshots/{name}/manifest.json"),
                        self.inner.options.limits.max_manifest_bytes,
                    )?,
                    &self.inner.options.limits,
                )?;
                if manifest.digest()? != name {
                    return Err(Error::Malformed(
                        "snapshot manifest identity mismatch".into(),
                    ));
                }
                result.push(name.to_string());
            }
        }
        result.sort_unstable();
        Ok(result)
    }

    pub fn begin_discovered(
        &self,
        source: ManifestSource,
        mut entries: Vec<DiscoveredEntry>,
        admission: &TransferAdmission,
        cancel: Arc<AtomicBool>,
    ) -> Result<DiscoveredTransaction> {
        check_cancel(&cancel)?;
        let memory = self.admit_transfer(admission)?;
        if entries.is_empty() || entries.len() > self.inner.options.limits.max_files {
            return Err(Error::Limit("discovered cache file count".into()));
        }
        entries.sort_unstable_by(|a, b| a.path.cmp(&b.path));
        let mut used: BTreeSet<String> = entries.iter().filter_map(|e| e.sha256.clone()).collect();
        let mut next = 0u64;
        let mut planned = Vec::new();
        let mut payloads = BTreeMap::new();
        for entry in &entries {
            let key = match (&entry.sha256, entry.length) {
                (Some(hash), ByteLength::Exact(_)) => hash.clone(),
                _ => loop {
                    let key = format!("{next:064x}");
                    next = next
                        .checked_add(1)
                        .ok_or_else(|| Error::Limit("planning keys exhausted".into()))?;
                    if used.insert(key.clone()) {
                        break key;
                    }
                },
            };
            payloads
                .entry(entry.sha256.as_ref().unwrap_or(&key).clone())
                .or_insert_with(|| PayloadPeak::new(entry.length.maximum(), None))
                .include(entry.length, entry.sha256.is_some())?;
            // Distinct unknown files reserve worst-case bytes independently.
            // The final fixed-width digest and provenance occupy exactly the
            // same metadata envelope as this non-publishable planned entry.
            planned.push(
                ManifestEntry::new(&entry.path, key, entry.length.maximum(), entry.role)?
                    .with_digest_provenance(if entry.sha256.is_some() {
                        DigestProvenance::TrustedSha256
                    } else {
                        DigestProvenance::FirstSeen
                    }),
            );
        }
        let manifest = Manifest::new(source, planned, &self.inner.options.limits)?;
        let inner = self.begin_admitted(manifest, cancel, memory, Some(payloads))?;
        Ok(DiscoveredTransaction {
            inner,
            entries,
            verified: BTreeMap::new(),
        })
    }

    pub fn begin(
        &self,
        manifest: Manifest,
        admission: &TransferAdmission,
        cancel: Arc<AtomicBool>,
    ) -> Result<CacheTransaction> {
        check_cancel(&cancel)?;
        let memory = self.admit_transfer(admission)?;
        self.begin_admitted(manifest, cancel, memory, None)
    }

    fn admit_transfer(&self, admission: &TransferAdmission) -> Result<GlobalResourceLease> {
        // Reserve a conservative operation-local envelope before creating
        // canonical/parsed control copies or a transfer buffer. Inventory is
        // independently bounded to 8MiB of reserved path characters (including
        // pending clones) and MAX_NODES nodes: <=16MiB node storage at our
        // checked128B ceiling, <=12MiB String capacity allowance, <=8MiB pending
        // directory work, <=2MiB sorted inode references, and <=4MiB planned
        // object/lock keys. 64MiB rounds these logical allocations up with
        // headroom. Another8x configured manifest bound covers serialization,
        // parsing, reservations and retained source/control copies. Allocator
        // overhead/kernel memory are not a global RAM or UMA census.
        if std::mem::size_of::<CacheNode>() > 128 {
            return Err(Error::Unsupported(
                "cache inventory node exceeds qualified control envelope".into(),
            ));
        }
        let envelope = add(
            add(
                64 * 1024 * 1024,
                (self.inner.options.limits.max_manifest_bytes as u64)
                    .checked_mul(8)
                    .ok_or_else(|| Error::Limit("cache control envelope overflow".into()))?,
            )?,
            add(self.inner.options.buffer_bytes as u64, 64 * 1024)?,
        )?;
        admission.arbiter.admit(
            &admission.resource,
            admission.owner.clone(),
            &[AllocationRequest {
                kind: AllocationClass::TransferStaging,
                bytes: envelope,
            }],
        )
    }

    fn begin_admitted(
        &self,
        manifest: Manifest,
        cancel: Arc<AtomicBool>,
        memory: GlobalResourceLease,
        discovery: Option<BTreeMap<String, PayloadPeak>>,
    ) -> Result<CacheTransaction> {
        let activity = self.activity(&cancel)?;
        // Revalidate against this store's bounds when a caller used wider
        // limits. No file mutation or input read precedes this validation.
        let manifest =
            Manifest::from_json(&manifest.canonical_bytes()?, &self.inner.options.limits)?;
        let digest = manifest.digest()?;
        for entry in manifest.entries() {
            validate_relative_path(&format!(
                "staging/{}-{}-{}/snapshot/files/{}",
                u32::MAX,
                u128::MAX,
                u64::MAX,
                entry.path()
            ))?;
        }
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(self.inner.options.buffer_bytes)
            .map_err(|_| Error::Limit("cache transfer buffer allocation refused".into()))?;
        buffer.resize(self.inner.options.buffer_bytes, 0);
        let mut peak = 64 * UNIT;
        let discovered = discovery.is_some();
        let mut payloads = discovery.unwrap_or_default();
        for entry in manifest.entries() {
            if !discovered {
                payloads.insert(
                    entry.digest().to_owned(),
                    PayloadPeak::new(entry.bytes(), Some(entry.bytes())),
                );
            }
            peak = add(
                peak,
                (entry.path().split('/').count() as u64 + 3) * 2 * UNIT,
            )?;
            if discovered {
                // A discovered transfer may keep one checkpoint, its atomic
                // replacement, and one stable partial lock per planned file.
                peak = add(peak, 3 * charge(CONTROL_LIMIT as u64)?)?;
            }
        }
        peak = add(
            peak,
            charge(manifest.canonical_bytes()?.len() as u64)?
                .checked_mul(3)
                .ok_or_else(|| Error::Limit("cache metadata peak overflow".into()))?,
        )?;
        let quota = self.publication_lock(&cancel)?;
        quota.ensure_bound()?;
        let (usage, nodes) = self.inventory_locked()?;
        let mut credited = BTreeMap::new();
        let mut inodes = BTreeSet::new();
        // Only exact, named hits from the same inventory that charged the
        // inode can replace a future payload. Verification is still mandatory.
        for (hash, payload) in payloads {
            let hit = payload.exact.and_then(|bytes| {
                let path = format!("blobs/sha256/{hash}");
                let index = nodes.binary_search_by(|node| node.path.cmp(&path)).ok()?;
                let node = &nodes[index];
                (!node.is_directory && node.bytes == bytes).then_some((node.dev, node.ino))
            });
            if let Some(identity) = hit {
                if !inodes.insert(identity) {
                    return Err(Error::Malformed("different digests share one inode".into()));
                }
                credited.insert(hash, identity);
            } else {
                peak = add(peak, charge(payload.maximum)?)?;
            }
        }
        drop(nodes);
        if add(add(usage.used_bytes, usage.reserved_bytes)?, peak)? > usage.limit_bytes {
            return Err(Error::Limit("cache disk peak admission refused".into()));
        }
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let nonce = NEXT
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| Error::Limit("cache attempt identifiers exhausted".into()))?;
        let time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| Error::State("cache clock precedes epoch".into()))?
            .as_nanos();
        let attempt = format!("{}-{time}-{nonce}", std::process::id());
        let owner_lock = self.lock(&format!("attempt-{attempt}"), &cancel)?;
        self.sync_dir("locks")?;
        self.inner
            .root
            .open_dir(&format!("staging/{attempt}"), true)?;
        let record = Reservation {
            schema: "zerogravity.cache.reservation.v1".into(),
            remaining: peak,
            snapshot: digest.clone(),
            // Keep the v1 field for existing readers, without named credits.
            objects: Vec::new(),
        };
        let mut reservation_file = self.inner.root.payload(
            &format!("staging/{attempt}/reservation.json"),
            PayloadAccess::CreateWrite,
        )?;
        reservation_file.write_all(
            &serde_json::to_vec(&record).map_err(|e| Error::Malformed(e.to_string()))?,
        )?;
        #[cfg(feature = "diagnostic-cache")]
        self.point(
            CacheOperation::ReservationFileSync,
            CacheMoment::Before,
            None,
        )?;
        reservation_file.sync_all()?;
        #[cfg(feature = "diagnostic-cache")]
        self.point(
            CacheOperation::ReservationFileSync,
            CacheMoment::After,
            None,
        )?;
        #[cfg(feature = "diagnostic-cache")]
        self.point(
            CacheOperation::ReservationDirectorySync,
            CacheMoment::Before,
            None,
        )?;
        self.sync_dir(&format!("staging/{attempt}"))?;
        #[cfg(feature = "diagnostic-cache")]
        self.point(
            CacheOperation::ReservationDirectorySync,
            CacheMoment::After,
            None,
        )?;
        #[cfg(feature = "diagnostic-cache")]
        self.point(
            CacheOperation::StagingDirectorySync,
            CacheMoment::Before,
            None,
        )?;
        self.sync_dir("staging")?;
        #[cfg(feature = "diagnostic-cache")]
        self.point(
            CacheOperation::StagingDirectorySync,
            CacheMoment::After,
            None,
        )?;
        owner_lock.ensure_bound()?;
        Ok(CacheTransaction {
            store: self.clone(),
            manifest,
            digest,
            attempt,
            complete: BTreeSet::new(),
            credited,
            claims: BTreeMap::new(),
            cancel,
            buffer,
            owner_lock: Some(owner_lock),
            retained_partials: BTreeSet::new(),
            _memory: memory,
            _activity: activity,
        })
    }

    pub fn open_snapshot(&self, digest: &str) -> Result<SnapshotLease> {
        self.open_snapshot_cancellable(digest, &AtomicBool::new(false))
    }

    /// Bind the exact snapshot manifest and read-only descriptors without hashing
    /// payload contents. The returned type deliberately carries no verified-data
    /// helpers: a downstream source loader must authenticate every consumed payload
    /// from these same descriptors before granting source/model authority.
    pub fn open_snapshot_descriptors(&self, digest: &str) -> Result<SnapshotDescriptorLease> {
        self.open_snapshot_descriptors_cancellable(digest, &AtomicBool::new(false))
    }

    pub fn open_snapshot_descriptors_cancellable(
        &self,
        digest: &str,
        cancel: &AtomicBool,
    ) -> Result<SnapshotDescriptorLease> {
        let _activity = self.activity(cancel)?;
        let manifest = self.snapshot_manifest(digest, cancel)?;
        let mut files = BTreeMap::new();
        for entry in manifest.entries() {
            check_cancel(cancel)?;
            let file = self.inner.root.payload(
                &format!("snapshots/{digest}/files/{}", entry.path()),
                PayloadAccess::Read,
            )?;
            if stamp(&file)?.bytes != entry.bytes() {
                return Err(Error::Malformed("snapshot object length mismatch".into()));
            }
            files.insert(entry.path().to_string(), file);
        }
        check_cancel(cancel)?;
        Ok(SnapshotDescriptorLease {
            manifest_sha256: digest.to_owned(),
            manifest,
            files,
        })
    }

    /// Cooperative cancellation between bounded object reads. Filesystem calls,
    /// parsing and inventory work do not gain a real-time interruption bound.
    pub fn open_snapshot_cancellable(
        &self,
        digest: &str,
        cancel: &AtomicBool,
    ) -> Result<SnapshotLease> {
        self.open_snapshot_observed(digest, cancel, |_| {})
    }

    /// Same authenticated reader and activity lease, with observational progress.
    pub fn open_snapshot_observed(
        &self,
        digest: &str,
        cancel: &AtomicBool,
        observe: impl FnMut(VerificationProgress),
    ) -> Result<SnapshotLease> {
        let _activity = self.activity(cancel)?;
        self.open_snapshot_bound_observed(digest, cancel, observe)
    }

    fn snapshot_manifest(&self, digest: &str, cancel: &AtomicBool) -> Result<Manifest> {
        check_cancel(cancel)?;
        validate_digest(digest)?;
        let manifest = Manifest::from_json(
            &self.read(
                &format!("snapshots/{digest}/manifest.json"),
                self.inner.options.limits.max_manifest_bytes,
            )?,
            &self.inner.options.limits,
        )?;
        if manifest.digest()? != digest {
            return Err(Error::Malformed("snapshot manifest digest mismatch".into()));
        }
        check_cancel(cancel)?;
        Ok(manifest)
    }

    // Caller owns activity, including a committing transaction that already
    // owns publication. Avoid acquiring another activity description there.
    fn open_snapshot_bound(&self, digest: &str, cancel: &AtomicBool) -> Result<SnapshotLease> {
        self.open_snapshot_bound_observed(digest, cancel, |_| {})
    }

    fn open_snapshot_bound_observed(
        &self,
        digest: &str,
        cancel: &AtomicBool,
        mut observe: impl FnMut(VerificationProgress),
    ) -> Result<SnapshotLease> {
        let manifest = self.snapshot_manifest(digest, cancel)?;
        let mut progress = VerificationProgress {
            total_bytes: manifest.total_bytes(),
            total_files: manifest.entries().len(),
            ..Default::default()
        };
        observe(progress);
        let mut files = BTreeMap::new();
        for entry in manifest.entries() {
            check_cancel(cancel)?;
            let file = self.inner.root.payload(
                &format!("snapshots/{digest}/files/{}", entry.path()),
                PayloadAccess::Read,
            )?;
            let before = progress.bytes_read;
            let file =
                verify_opened_file(file, entry.digest(), entry.bytes(), cancel, |_, read| {
                    observe(VerificationProgress {
                        bytes_read: before + read,
                        ..progress
                    });
                    Ok(())
                })?;
            files.insert(entry.path().to_string(), file);
            progress.bytes_read += entry.bytes();
            progress.files_verified += 1;
            observe(progress);
        }
        check_cancel(cancel)?;
        Ok(SnapshotLease(SnapshotDescriptorLease {
            manifest_sha256: digest.to_owned(),
            manifest,
            files,
        }))
    }

    pub fn verify_snapshot(&self, digest: &str) -> Result<SnapshotLease> {
        self.open_snapshot(digest)
    }

    pub fn resolve_ref(&self, name: &str) -> Result<SnapshotLease> {
        self.resolve_ref_cancellable(name, &AtomicBool::new(false))
    }

    pub fn resolve_ref_cancellable(
        &self,
        name: &str,
        cancel: &AtomicBool,
    ) -> Result<SnapshotLease> {
        let _activity = self.activity(cancel)?;
        check_cancel(cancel)?;
        let reference: Reference =
            serde_json::from_slice(&self.read(&reference_key(name)?, CONTROL_LIMIT * 2)?)
                .map_err(|e| Error::Malformed(e.to_string()))?;
        if reference.schema != "zerogravity.cache.reference.v1" || reference.name != name {
            return Err(Error::Malformed("cache reference identity mismatch".into()));
        }
        self.open_snapshot_bound(&reference.snapshot, cancel)
    }

    /// Legacy untyped removal is unsupported. Use reclaim_snapshot for explicit
    /// dry-run/apply outcomes on protected roots, including busy/incomplete work.
    pub fn remove_snapshot(&self, _digest: &str) -> Result<()> {
        Err(Error::Unsupported(
            "use typed reclaim_snapshot for protected cache root removal".into(),
        ))
    }
}

impl CacheTransaction {
    fn stage(&self, leaf: &str) -> String {
        format!("staging/{}/{}", self.attempt, leaf)
    }

    fn ensure_owner(&self) -> Result<()> {
        check_cancel(&self.cancel)?;
        if let Some(activity) = &self._activity {
            activity.ensure_bound()?;
        }
        self.owner_lock
            .as_ref()
            .ok_or_else(|| Error::State("cache transaction closed".into()))?
            .ensure_bound()
    }

    // A credited name is a required hit, not authority for a new transfer.
    fn open_blob(&self, hash: &str) -> Result<(File, u64)> {
        check_cancel(&self.cancel)?;
        let credited = self.credited.get(hash);
        let path = format!("blobs/sha256/{hash}");
        let file = match self.store.inner.root.payload(&path, PayloadAccess::Read) {
            Err(Error::Io(e)) if credited.is_some() && e.kind() == std::io::ErrorKind::NotFound => {
                return Err(Error::State("credited cache blob disappeared".into()));
            }
            result => result?,
        };
        let observed = stamp(&file)?;
        if credited.is_some_and(|id| *id != observed.identity) {
            return Err(Error::State("credited cache blob changed identity".into()));
        }
        Ok((file, observed.bytes))
    }

    fn verify_blob(&self, hash: &str, length: ByteLength) -> Result<(File, u64)> {
        let (file, bytes) = self.open_blob(hash)?;
        if bytes > length.maximum() || length.exact().is_some_and(|exact| bytes != exact) {
            return Err(Error::Malformed(
                "cache object length bound mismatch".into(),
            ));
        }
        Ok((
            verify_opened_file(file, hash, bytes, &self.cancel, |_, _| Ok(()))?,
            bytes,
        ))
    }

    fn claim_payload(
        &mut self,
        ordinal: usize,
        expected: Option<&str>,
        partial: Option<&str>,
    ) -> Result<()> {
        // A lock timeout can retry the same immutable binding. Exclusive
        // create still prevents reopening any previously allocated stage.
        let key = expected.unwrap_or(self.manifest.entries()[ordinal].digest());
        if self.credited.contains_key(key)
            || self
                .claims
                .get(key)
                .is_some_and(|prior| partial.is_none() || prior.as_deref() != partial)
        {
            return Err(Error::State("cache payload already accounted for".into()));
        }
        self.claims
            .insert(key.to_owned(), partial.map(str::to_owned));
        Ok(())
    }

    pub fn import_object(&mut self, logical_path: &str, reader: &mut impl Read) -> Result<()> {
        let entry = self
            .manifest
            .entries()
            .iter()
            .find(|e| e.path() == logical_path)
            .ok_or_else(|| Error::Malformed("object not in resolved cache manifest".into()))?;
        let hash = entry.digest().to_string();
        let length = ByteLength::Exact(entry.bytes());
        self.import_verified(logical_path, reader, Some(&hash), length)?;
        Ok(())
    }

    fn import_verified(
        &mut self,
        logical_path: &str,
        reader: &mut impl Read,
        expected: Option<&str>,
        length: ByteLength,
    ) -> Result<ManifestEntry> {
        self.ensure_owner()?;
        let ordinal = self
            .manifest
            .entries()
            .iter()
            .position(|x| x.path() == logical_path)
            .ok_or_else(|| Error::Malformed("object not in resolved cache manifest".into()))?;
        if self.complete.contains(logical_path) {
            return Err(Error::State("cache object already imported".into()));
        }
        let maximum = self.manifest.entries()[ordinal].bytes();
        if length.maximum() > maximum {
            return Err(Error::Limit("source length exceeds admitted bound".into()));
        }
        let role = self.manifest.entries()[ordinal].role();
        let object_lock = expected
            .map(|hash| self.store.lock(&format!("object-{hash}"), &self.cancel))
            .transpose()?;
        if let Some(lock) = &object_lock {
            lock.ensure_bound()?;
        }
        if let Some(hash) = expected {
            match self.verify_blob(hash, length) {
                Ok((_, bytes)) => {
                    self.complete.insert(logical_path.to_string());
                    return ManifestEntry::new(logical_path, hash, bytes, role);
                }
                Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        self.claim_payload(ordinal, expected, None)?;
        let temporary = self.stage(&format!("object-{ordinal}"));
        let mut target = self
            .store
            .inner
            .root
            .payload(&temporary, PayloadAccess::CreateWrite)?;
        let mut remaining = length.maximum();
        let mut ended = false;
        let mut hasher = Sha256::new();
        while remaining != 0 {
            self.ensure_owner()?;
            let count = self
                .buffer
                .len()
                .min(remaining.min(usize::MAX as u64) as usize);
            let read = reader.read(&mut self.buffer[..count])?;
            self.ensure_owner()?;
            if read == 0 {
                if length.exact().is_some() {
                    return Err(Error::Malformed("cache source truncated".into()));
                }
                ended = true;
                break;
            }
            hasher.update(&self.buffer[..read]);
            target.write_all(&self.buffer[..read])?;
            remaining -= read as u64;
        }
        self.ensure_owner()?;
        if !ended {
            let trailing = reader.read(&mut self.buffer[..1])?;
            self.ensure_owner()?;
            if trailing != 0 {
                return Err(Error::Malformed("cache source length mismatch".into()));
            }
        }
        let bytes = length.maximum() - remaining;
        let actual = format!("{:x}", hasher.finalize());
        if expected.is_some_and(|value| value != actual) {
            return Err(Error::Malformed("cache source digest mismatch".into()));
        }
        self.install_staged(
            logical_path,
            StagedObject {
                path: &temporary,
                file: &target,
                digest: &actual,
                bytes,
            },
            object_lock,
            expected.is_none(),
        )
    }

    // The reader importer and durable partial guard share this one A1 object
    // installer; neither creates a second payload file or publisher.
    fn install_staged(
        &mut self,
        logical_path: &str,
        staged: StagedObject<'_>,
        mut object_lock: Option<CacheLock>,
        check_existing: bool,
    ) -> Result<ManifestEntry> {
        let StagedObject {
            path: temporary,
            file: target,
            digest: actual,
            bytes,
        } = staged;
        self.ensure_owner()?;
        let ordinal = self
            .manifest
            .entries()
            .iter()
            .position(|entry| entry.path() == logical_path)
            .ok_or_else(|| Error::Malformed("object not in resolved cache manifest".into()))?;
        if bytes > self.manifest.entries()[ordinal].bytes() || stamp(target)?.bytes != bytes {
            return Err(Error::Malformed(
                "staged actual length exceeds bound or file length".into(),
            ));
        }
        let role = self.manifest.entries()[ordinal].role();
        #[cfg(feature = "diagnostic-cache")]
        self.store.point(
            CacheOperation::ObjectFileSync,
            CacheMoment::Before,
            Some(ordinal),
        )?;
        target.sync_all()?;
        #[cfg(feature = "diagnostic-cache")]
        self.store.point(
            CacheOperation::ObjectFileSync,
            CacheMoment::After,
            Some(ordinal),
        )?;
        if object_lock.is_none() {
            object_lock = Some(self.store.lock(&format!("object-{actual}"), &self.cancel)?);
        }
        let lock = object_lock.as_ref().expect("actual object lock acquired");
        lock.ensure_bound()?;
        self.ensure_owner()?;
        let blob = format!("blobs/sha256/{actual}");
        // Unknown checksums may converge after their single-pass downloads.
        // Verify an existing inode rather than replacing it or trusting its name.
        let exists = if check_existing {
            match self.verify_blob(actual, ByteLength::Exact(bytes)) {
                Ok(_) => true,
                Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => false,
                Err(e) => return Err(e),
            }
        } else {
            false
        };
        if !exists {
            #[cfg(feature = "diagnostic-cache")]
            self.store.point(
                CacheOperation::ObjectInstall,
                CacheMoment::Before,
                Some(ordinal),
            )?;
            lock.ensure_bound()?;
            self.ensure_owner()?;
            self.store.link(temporary, &blob)?;
            #[cfg(feature = "diagnostic-cache")]
            self.store.point(
                CacheOperation::ObjectInstall,
                CacheMoment::After,
                Some(ordinal),
            )?;
            #[cfg(feature = "diagnostic-cache")]
            self.store.point(
                CacheOperation::ObjectDirectorySync,
                CacheMoment::Before,
                Some(ordinal),
            )?;
            self.store.sync_dir("blobs/sha256")?;
            #[cfg(feature = "diagnostic-cache")]
            self.store.point(
                CacheOperation::ObjectDirectorySync,
                CacheMoment::After,
                Some(ordinal),
            )?;
        }
        // Keep the private staging link until attempt cleanup. Only this
        // inode can consume our peak, even if another publisher won dedup.
        self.complete.insert(logical_path.to_string());
        ManifestEntry::new(logical_path, actual, bytes, role)
    }

    pub fn commit(self, reference: Option<&str>) -> Result<CommitOutcome> {
        self.ensure_owner()?;
        let reference_path = reference.map(reference_key).transpose()?;
        let reference_bytes = reference
            .map(|name| -> Result<Vec<u8>> {
                let record = Reference {
                    schema: "zerogravity.cache.reference.v1".into(),
                    name: name.to_string(),
                    snapshot: self.digest.clone(),
                };
                let bytes =
                    serde_json::to_vec(&record).map_err(|e| Error::Malformed(e.to_string()))?;
                if bytes.len() > CONTROL_LIMIT * 2 {
                    return Err(Error::Limit("encoded cache reference exceeds bound".into()));
                }
                Ok(bytes)
            })
            .transpose()?;
        if self.complete.len() != self.manifest.entries().len() {
            return Err(Error::State("snapshot is incomplete".into()));
        }
        let manifest_bytes = self.manifest.canonical_bytes()?;
        let stage_manifest = self.stage("manifest.json");
        let mut file = self
            .store
            .inner
            .root
            .payload(&stage_manifest, PayloadAccess::CreateWrite)?;
        file.write_all(&manifest_bytes)?;
        #[cfg(feature = "diagnostic-cache")]
        self.store
            .point(CacheOperation::ManifestFileSync, CacheMoment::Before, None)?;
        file.sync_all()?;
        #[cfg(feature = "diagnostic-cache")]
        self.store
            .point(CacheOperation::ManifestFileSync, CacheMoment::After, None)?;
        let stage_snapshot = self.stage("snapshot");
        self.store.inner.root.open_dir(&stage_snapshot, true)?;
        self.store
            .link(&stage_manifest, &format!("{stage_snapshot}/manifest.json"))?;
        let mut directories = BTreeSet::from([stage_snapshot.clone()]);
        for (ordinal, entry) in self.manifest.entries().iter().enumerate() {
            self.ensure_owner()?;
            #[cfg(not(feature = "diagnostic-cache"))]
            let _ = ordinal;
            let blob = format!("blobs/sha256/{}", entry.digest());
            let (source, _) = self.verify_blob(entry.digest(), ByteLength::Exact(entry.bytes()))?;
            let destination = format!("{stage_snapshot}/files/{}", entry.path());
            #[cfg(feature = "diagnostic-cache")]
            self.store.point(
                CacheOperation::SnapshotEntryInstall,
                CacheMoment::Before,
                Some(ordinal),
            )?;
            self.store.link(&blob, &destination)?;
            #[cfg(feature = "diagnostic-cache")]
            self.store.point(
                CacheOperation::SnapshotEntryInstall,
                CacheMoment::After,
                Some(ordinal),
            )?;
            let linked = self
                .store
                .inner
                .root
                .payload(&destination, PayloadAccess::Read)?;
            if stamp(&source)?.identity != stamp(&linked)?.identity {
                return Err(Error::State(
                    "blob binding changed while preparing snapshot".into(),
                ));
            }
            let mut parent = destination.rsplit_once('/').expect("internal path").0;
            while parent.starts_with(&stage_snapshot) {
                directories.insert(parent.to_string());
                let Some((next, _)) = parent.rsplit_once('/') else {
                    break;
                };
                parent = next;
            }
        }
        let mut directories: Vec<_> = directories.into_iter().collect();
        directories.sort_by_key(|x| std::cmp::Reverse(x.len()));
        for directory in &directories {
            #[cfg(feature = "diagnostic-cache")]
            self.store.point(
                CacheOperation::SnapshotDirectorySync,
                CacheMoment::Before,
                None,
            )?;
            self.store.sync_dir(directory)?;
            #[cfg(feature = "diagnostic-cache")]
            self.store.point(
                CacheOperation::SnapshotDirectorySync,
                CacheMoment::After,
                None,
            )?;
        }
        let quota = self.store.publication_lock(&self.cancel)?;
        quota.ensure_bound()?;
        self.ensure_owner()?;
        if self.store.inner.protected {
            match self
                .store
                .inner
                .root
                .open_dir(&format!("retirement/{}", self.digest), false)
            {
                Ok(_) => {
                    return Err(Error::State(
                        "snapshot retirement must finish before publication".into(),
                    ));
                }
                Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
        // Human naming is non-authoritative, but a durable pending marker
        // written before canonical namespace installation lets the next process
        // finish the automatic name if this process exits after snapshot
        // durability but before the human projection update. Failure to prepare
        // this convenience marker must never block canonical publication.
        #[cfg(unix)]
        let _ = self.store.prepare_by_name_pending_locked(&self.digest);

        let manifest_target = format!("manifests/{}.json", self.digest);
        #[cfg(feature = "diagnostic-cache")]
        self.store
            .point(CacheOperation::ManifestInstall, CacheMoment::Before, None)?;
        quota.ensure_bound()?;
        match self.store.link(&stage_manifest, &manifest_target) {
            Ok(()) => {}
            Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if self.store.read(
                    &manifest_target,
                    self.store.inner.options.limits.max_manifest_bytes,
                )? != manifest_bytes
                {
                    return Err(Error::Malformed("immutable manifest collision".into()));
                }
            }
            Err(e) => return Err(e),
        }
        #[cfg(feature = "diagnostic-cache")]
        self.store
            .point(CacheOperation::ManifestInstall, CacheMoment::After, None)?;
        #[cfg(feature = "diagnostic-cache")]
        self.store.point(
            CacheOperation::ManifestDirectorySync,
            CacheMoment::Before,
            None,
        )?;
        self.store.sync_dir("manifests")?;
        #[cfg(feature = "diagnostic-cache")]
        self.store.point(
            CacheOperation::ManifestDirectorySync,
            CacheMoment::After,
            None,
        )?;
        #[cfg(feature = "diagnostic-cache")]
        self.store
            .point(CacheOperation::SnapshotInstall, CacheMoment::Before, None)?;
        quota.ensure_bound()?;
        self.ensure_owner()?;
        match self.store.rename(
            &stage_snapshot,
            &format!("snapshots/{}", self.digest),
            false,
        ) {
            Ok(()) => {}
            Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                self.store.open_snapshot_bound(&self.digest, &self.cancel)?;
            }
            Err(e) => return Err(e),
        }
        #[cfg(feature = "diagnostic-cache")]
        self.store
            .point(CacheOperation::SnapshotInstall, CacheMoment::After, None)?;
        #[cfg(feature = "diagnostic-cache")]
        self.store.point(
            CacheOperation::SnapshotParentSync,
            CacheMoment::Before,
            None,
        )?;
        self.store.sync_dir("snapshots")?;
        #[cfg(feature = "diagnostic-cache")]
        self.store
            .point(CacheOperation::SnapshotParentSync, CacheMoment::After, None)?;
        let mut published = PublishedSnapshot {
            digest: self.digest.clone(),
            reference: reference.map(str::to_string),
            by_name: Vec::new(),
            by_name_warning: None,
        };
        if let Some(path) = reference_path {
            let temporary = self.stage("reference.json");
            let mut file = self
                .store
                .inner
                .root
                .payload(&temporary, PayloadAccess::CreateWrite)?;
            file.write_all(reference_bytes.as_deref().expect("paired reference bytes"))?;
            #[cfg(feature = "diagnostic-cache")]
            self.store
                .point(CacheOperation::RefFileSync, CacheMoment::Before, None)?;
            file.sync_all()?;
            #[cfg(feature = "diagnostic-cache")]
            self.store
                .point(CacheOperation::RefFileSync, CacheMoment::After, None)?;
            drop(file);
            // Preserve a named immutable backing for every reference version.
            // Replacing the alias may unlink its old name while a resolver holds
            // that descriptor; retained backing keeps those bytes charged.
            let record_bytes = reference_bytes.as_deref().expect("paired reference bytes");
            let record_digest = digest(record_bytes);
            let record_target = format!("reference-records/{record_digest}.json");
            #[cfg(feature = "diagnostic-cache")]
            self.store.point(
                CacheOperation::ReferenceRecordInstall,
                CacheMoment::Before,
                None,
            )?;
            quota.ensure_bound()?;
            self.ensure_owner()?;
            match self.store.link(&temporary, &record_target) {
                Ok(()) => {}
                Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    self.store.verify_file_cancellable(
                        &record_target,
                        &record_digest,
                        record_bytes.len() as u64,
                        &self.cancel,
                    )?;
                    // Reuse the backing inode itself, not merely equal bytes:
                    // every published alias must retain a named second link.
                    self.store.unlink(&temporary, false)?;
                    self.store.link(&record_target, &temporary)?;
                }
                Err(error) => return Err(error),
            }
            #[cfg(feature = "diagnostic-cache")]
            self.store.point(
                CacheOperation::ReferenceRecordInstall,
                CacheMoment::After,
                None,
            )?;
            #[cfg(feature = "diagnostic-cache")]
            self.store.point(
                CacheOperation::ReferenceRecordDirectorySync,
                CacheMoment::Before,
                None,
            )?;
            self.store.sync_dir("reference-records")?;
            #[cfg(feature = "diagnostic-cache")]
            self.store.point(
                CacheOperation::ReferenceRecordDirectorySync,
                CacheMoment::After,
                None,
            )?;
            self.ensure_owner()?;
            quota.ensure_bound()?;
            #[cfg(feature = "diagnostic-cache")]
            self.store
                .point(CacheOperation::RefRename, CacheMoment::Before, None)?;
            quota.ensure_bound()?;
            self.ensure_owner()?;
            self.store.rename(&temporary, &path, true)?;
            let durability = (|| -> Result<()> {
                #[cfg(feature = "diagnostic-cache")]
                self.store
                    .point(CacheOperation::RefRename, CacheMoment::After, None)?;
                #[cfg(feature = "diagnostic-cache")]
                self.store
                    .point(CacheOperation::RefDirectorySync, CacheMoment::Before, None)?;
                self.store.sync_dir("refs")?;
                #[cfg(feature = "diagnostic-cache")]
                self.store
                    .point(CacheOperation::RefDirectorySync, CacheMoment::After, None)?;
                Ok(())
            })();
            if let Err(cause) = durability {
                published.by_name_warning = Some(
                    "by-name projection not refreshed because canonical reference durability is unknown"
                        .into(),
                );
                return Ok(CommitOutcome::DurabilityUnknown {
                    snapshot: published,
                    reference: reference.map(str::to_string),
                    cause,
                });
            }
        }
        #[cfg(unix)]
        match self
            .store
            .publish_by_name_locked(&self.manifest, &self.digest)
        {
            Ok(name) => published.by_name.push(name),
            Err(error) => published.by_name_warning = Some(error.to_string()),
        }
        #[cfg(windows)]
        {
            published.by_name_warning =
                Some("Windows human-name publication is not supported".into());
        }
        // Reservation is released by exact-owned staging cleanup. Installed
        // unreferenced snapshots/blobs remain in the next inventory charge.
        // The human-only by-name projection is independently rebuildable and
        // never changes canonical publication durability or authority.
        Ok(CommitOutcome::Durable(published))
    }
}

impl DiscoveredTransaction {
    fn entry(&self, logical_path: &str) -> Result<&DiscoveredEntry> {
        self.entries
            .iter()
            .find(|e| e.path == logical_path)
            .ok_or_else(|| Error::Malformed("object not in acquisition plan".into()))
    }

    pub fn try_cached(&mut self, logical_path: &str) -> Result<Option<ManifestEntry>> {
        self.inner.ensure_owner()?;
        if self.verified.contains_key(logical_path) {
            return Err(Error::State("cache object already imported".into()));
        }
        let entry = self.entry(logical_path)?;
        let Some(hash) = &entry.sha256 else {
            return Ok(None);
        };
        let lock = self
            .inner
            .store
            .lock(&format!("object-{hash}"), &self.inner.cancel)?;
        lock.ensure_bound()?;
        match self.inner.verify_blob(hash, entry.length) {
            Ok((_, bytes)) => {
                let actual = ManifestEntry::new(&entry.path, hash, bytes, entry.role)?
                    .with_digest_provenance(DigestProvenance::TrustedSha256);
                self.inner.complete.insert(logical_path.to_string());
                self.verified
                    .insert(logical_path.to_string(), actual.clone());
                Ok(Some(actual))
            }
            Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    pub fn import_object(
        &mut self,
        logical_path: &str,
        reader: &mut impl Read,
    ) -> Result<ManifestEntry> {
        let entry = self.entry(logical_path)?;
        let expected = entry.sha256.clone();
        let length = entry.length;
        let actual = self
            .inner
            .import_verified(logical_path, reader, expected.as_deref(), length)?
            .with_digest_provenance(if expected.is_some() {
                DigestProvenance::TrustedSha256
            } else {
                DigestProvenance::FirstSeen
            });
        self.verified
            .insert(logical_path.to_string(), actual.clone());
        Ok(actual)
    }

    /// Only small already-verified index/control bodies can be materialized.
    /// Model-weight objects never pass through a whole-file RAM buffer.
    pub fn read_object(&self, logical_path: &str, limit: usize) -> Result<Vec<u8>> {
        self.inner.ensure_owner()?;
        if limit > 8 * 1024 * 1024 {
            return Err(Error::Limit("acquisition control object bound".into()));
        }
        let entry = self
            .verified
            .get(logical_path)
            .ok_or_else(|| Error::State("object not verified".into()))?;
        if entry.bytes() > limit as u64 {
            return Err(Error::Limit("acquisition control object too large".into()));
        }
        let (mut file, _) = self
            .inner
            .verify_blob(entry.digest(), ByteLength::Exact(entry.bytes()))?;
        read_control_cancellable(
            &mut file,
            entry.digest(),
            entry.bytes() as usize,
            &self.inner.cancel,
        )
    }

    pub fn read_prefix(&self, logical_path: &str, output: &mut [u8]) -> Result<usize> {
        self.inner.ensure_owner()?;
        if output.len() > 4096 {
            return Err(Error::Limit("acquisition prefix bound".into()));
        }
        let entry = self
            .verified
            .get(logical_path)
            .ok_or_else(|| Error::State("object not verified".into()))?;
        let (mut file, _) = self.inner.open_blob(entry.digest())?;
        let count = output
            .len()
            .min(entry.bytes().min(usize::MAX as u64) as usize);
        file.read_exact(&mut output[..count])?;
        self.inner.ensure_owner()?;
        Ok(count)
    }

    pub fn manifest(&self) -> Result<Manifest> {
        self.inner.ensure_owner()?;
        if self.verified.len() != self.entries.len() {
            return Err(Error::State("acquisition snapshot incomplete".into()));
        }
        Manifest::new(
            self.inner.manifest.source().clone(),
            self.verified.values().cloned().collect(),
            &self.inner.store.inner.options.limits,
        )
    }

    pub fn commit(mut self, reference: Option<&str>) -> Result<CommitOutcome> {
        let manifest = self.manifest()?;
        // Fixed-width real digests and the same provenance fields cannot grow
        // beyond the exact planned metadata reservation. The reservation's
        // snapshot field is only a private accounting identity, never a ref or
        // a promise that a manifest exists.
        if manifest.canonical_bytes()?.len() > self.inner.manifest.canonical_bytes()?.len() {
            return Err(Error::Limit(
                "discovered manifest exceeds planned peak".into(),
            ));
        }
        #[cfg(feature = "diagnostic-cache")]
        self.inner.store.point(
            CacheOperation::DiscoveredManifestReady,
            CacheMoment::Before,
            None,
        )?;
        self.inner.digest = manifest.digest()?;
        self.inner.manifest = manifest;
        #[cfg(feature = "diagnostic-cache")]
        self.inner.store.point(
            CacheOperation::DiscoveredManifestReady,
            CacheMoment::After,
            None,
        )?;
        self.inner.commit(reference)
    }
}

impl Drop for CacheTransaction {
    fn drop(&mut self) {
        if !self.retained_partials.is_empty() {
            // No unlinked-open inode release claim: retain the whole exact
            // attempt, including crash tails and metadata. Recovery copies a
            // verified prefix only after admitting a separate full new peak.
            return;
        }
        // Best-effort cleanup ONLY this unique owned attempt. A failed unlink
        // leaves counted orphans; never infer released bytes from Drop alone.
        let Ok(_quota) = self.store.publication_lock(&AtomicBool::new(false)) else {
            return;
        };
        if self
            .owner_lock
            .as_ref()
            .is_none_or(|x| x.ensure_bound().is_err())
        {
            return;
        }
        let prefix = format!("staging/{}/", self.attempt);
        if let Ok(nodes) = self.store.inner.root.walk_canonical_tree(MAX_NODES) {
            let mut owned: Vec<_> = nodes
                .into_iter()
                .filter(|x| x.path.starts_with(&prefix))
                .collect();
            owned.sort_by_key(|x| std::cmp::Reverse(x.path.len()));
            for node in owned {
                let _ = self.store.unlink(&node.path, node.is_directory);
            }
            let _ = self
                .store
                .unlink(&format!("staging/{}", self.attempt), true);
        }
        self.owner_lock.take();
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn quota_profile_refuses_unqualified_or_zero_allocation_units() {
        for (block, fragment) in [
            (0, 4096),
            (4096, 0),
            (8192, 4096),
            (4096, 8192),
            (3000, 4096),
        ] {
            assert!(matches!(
                checked_filesystem(block, fragment),
                Err(Error::Unsupported(_))
            ));
        }
        assert_eq!(
            checked_filesystem(4096, 4096).unwrap(),
            FilesystemProfile {
                block_bytes: 4096,
                fragment_bytes: 4096
            }
        );
    }

    struct VerificationFixture {
        directory: std::path::PathBuf,
        path: std::path::PathBuf,
        bytes: Vec<u8>,
    }

    impl VerificationFixture {
        fn new() -> Self {
            use std::os::unix::fs::DirBuilderExt;
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let directory = std::env::temp_dir().join(format!(
                "zerogravity-cache-verify-{}-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::DirBuilder::new()
                .mode(0o700)
                .create(&directory)
                .unwrap();
            let path = directory.join("object");
            let bytes = vec![7u8; 128 * 1024];
            std::fs::write(&path, &bytes).unwrap();
            Self {
                directory,
                path,
                bytes,
            }
        }
    }

    impl Drop for VerificationFixture {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.directory).unwrap();
        }
    }

    #[test]
    fn verification_accepts_same_inode_hardlink_during_hash() {
        let fixture = VerificationFixture::new();
        let before = std::fs::metadata(&fixture.path).unwrap();
        let alias = fixture.directory.join("snapshot-link");
        let mut linked = false;
        let file = verify_opened_file(
            File::open(&fixture.path).unwrap(),
            &digest(&fixture.bytes),
            fixture.bytes.len() as u64,
            &AtomicBool::new(false),
            |_, _| {
                if !linked {
                    // Cross a kernel coarse-clock tick so the historical ctime
                    // guard demonstrably rejects this unchanged-payload operation.
                    std::thread::sleep(Duration::from_millis(20));
                    std::fs::hard_link(&fixture.path, &alias)?;
                    linked = true;
                }
                Ok(())
            },
        )
        .unwrap();
        let after = file.metadata().unwrap();
        assert!(linked);
        assert_eq!((before.dev(), before.ino()), (after.dev(), after.ino()));
        assert_eq!(after.nlink(), before.nlink() + 1);
        assert_eq!(
            (before.mtime(), before.mtime_nsec()),
            (after.mtime(), after.mtime_nsec())
        );
        assert_ne!(
            (before.ctime(), before.ctime_nsec()),
            (after.ctime(), after.ctime_nsec())
        );
        assert_eq!(std::fs::read(&alias).unwrap(), fixture.bytes);
    }

    #[test]
    fn verification_rejects_changed_payload_with_restored_mtime() {
        let fixture = VerificationFixture::new();
        let before = std::fs::metadata(&fixture.path).unwrap();
        let mut changed = false;
        let result = verify_opened_file(
            File::open(&fixture.path).unwrap(),
            &digest(&fixture.bytes),
            fixture.bytes.len() as u64,
            &AtomicBool::new(false),
            |_, _| {
                if !changed {
                    let mut writer = std::fs::OpenOptions::new()
                        .write(true)
                        .open(&fixture.path)?;
                    writer.seek(SeekFrom::Start(64 * 1024))?;
                    writer.write_all(&vec![9u8; 64 * 1024])?;
                    writer.set_times(std::fs::FileTimes::new().set_modified(before.modified()?))?;
                    changed = true;
                }
                Ok(())
            },
        );
        assert!(changed);
        let after = std::fs::metadata(&fixture.path).unwrap();
        assert_eq!(
            (before.mtime(), before.mtime_nsec()),
            (after.mtime(), after.mtime_nsec())
        );
        assert!(matches!(result, Err(Error::Malformed(_))));
    }

    #[test]
    fn verification_bounds_growth_and_truncation_during_hash() {
        for truncate in [false, true] {
            let fixture = VerificationFixture::new();
            let mut changed = false;
            let result = verify_opened_file(
                File::open(&fixture.path).unwrap(),
                &digest(&fixture.bytes),
                fixture.bytes.len() as u64,
                &AtomicBool::new(false),
                |_, _| {
                    if !changed {
                        let mut writer = std::fs::OpenOptions::new()
                            .write(true)
                            .open(&fixture.path)?;
                        if truncate {
                            writer.set_len(64 * 1024)?;
                        } else {
                            writer.seek(SeekFrom::End(0))?;
                            writer.write_all(&[0u8; 4096])?;
                        }
                        changed = true;
                    }
                    Ok(())
                },
            );
            assert!(changed);
            assert!(matches!(result, Err(Error::Malformed(_))));
        }
    }

    #[test]
    fn cancellation_interrupts_cached_hash_after_first_or_last_bounded_chunk() {
        for stop_after in [1, 2] {
            let fixture = VerificationFixture::new();
            let cancel = AtomicBool::new(false);
            let mut chunks = 0;
            let result = verify_opened_file(
                File::open(&fixture.path).unwrap(),
                &digest(&fixture.bytes),
                fixture.bytes.len() as u64,
                &cancel,
                |_, _| {
                    chunks += 1;
                    if chunks == stop_after {
                        cancel.store(true, Ordering::Release);
                    }
                    Ok(())
                },
            );
            assert_eq!(chunks, stop_after);
            assert!(matches!(result, Err(Error::State(_))));
            assert_eq!(std::fs::read(&fixture.path).unwrap(), fixture.bytes);
        }
    }

    #[test]
    fn control_copy_checks_cancellation_at_data_and_eof_boundaries() {
        struct CancelReader<'a> {
            bytes: std::io::Cursor<Vec<u8>>,
            cancel: &'a AtomicBool,
            stop_after: usize,
            reads: usize,
        }
        impl Read for CancelReader<'_> {
            fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
                assert!(output.len() <= 64 * 1024);
                let count = self.bytes.read(output)?;
                self.reads += 1;
                if self.reads == self.stop_after {
                    self.cancel.store(true, Ordering::Release);
                }
                Ok(count)
            }
        }
        let bytes = vec![7u8; 128 * 1024];
        for stop_after in [1, 2, 3] {
            let cancel = AtomicBool::new(false);
            let mut reader = CancelReader {
                bytes: std::io::Cursor::new(bytes.clone()),
                cancel: &cancel,
                stop_after,
                reads: 0,
            };
            assert!(matches!(
                read_control_cancellable(&mut reader, &digest(&bytes), bytes.len(), &cancel),
                Err(Error::State(_))
            ));
            assert_eq!(reader.reads, stop_after);
        }
    }

    #[test]
    fn control_copy_verifies_actual_length_and_digest_including_empty_files() {
        for bytes in [Vec::new(), vec![7u8; 128 * 1024]] {
            let cancel = AtomicBool::new(false);
            let copied = read_control_cancellable(
                &mut std::io::Cursor::new(&bytes),
                &digest(&bytes),
                bytes.len(),
                &cancel,
            )
            .unwrap();
            assert_eq!(copied, bytes);
            let mut oversized = bytes.clone();
            oversized.push(9);
            for (observed, expected) in [
                (oversized, digest(&bytes)),
                (bytes.clone(), digest(b"wrong")),
            ] {
                assert!(matches!(
                    read_control_cancellable(
                        &mut std::io::Cursor::new(observed),
                        &expected,
                        bytes.len(),
                        &cancel,
                    ),
                    Err(Error::Malformed(_))
                ));
            }
            if !bytes.is_empty() {
                assert!(matches!(
                    read_control_cancellable(
                        &mut std::io::Cursor::new(&bytes[..bytes.len() - 1]),
                        &digest(&bytes),
                        bytes.len(),
                        &cancel,
                    ),
                    Err(Error::Malformed(_))
                ));
            }
        }
    }
}
