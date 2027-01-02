//! Authenticated file windows; deliberately not a TensorSource.
//! No model permit, borrowed cache slice, GPU readiness or StateRoot publisher.
use super::SourceWeights;
use crate::artifact::{GgufValue, TensorInfo, parse_safetensors};
use crate::cache::TransferAdmission;
use crate::sharded::SafetensorsIndex;
use crate::ssd_extent::{ExtentSource, StagedSlice, source_not_cancelled};
use crate::verified_shards::{ExpectedSourceShard, source_bundle_sha256};
use crate::{Error, Result};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::sync::{Arc, Mutex, atomic::AtomicBool};
use zerogravity_core::accelerator::{
    SourceIdentity,
    program::{MatrixAxes, SourceParameter, SourceTensor},
};
use zerogravity_core::encoding::StoredTensorEncoding;
use zerogravity_core::resource_arbiter::{AllocationClass, AllocationRequest, GlobalResourceLease};

const METADATA_BASE: u64 = 8 * 1024 * 1024;
const METADATA_PER_CHUNK: u64 = 512;
const MAX_METADATA: u64 = 128 * 1024 * 1024;
const MAX_OPERATOR_BYTES: usize = 32 * 1024 * 1024;
mod backend_workspace;
mod cache;
mod gather;
mod gguf;
mod projection;
pub use cache::WindowCacheStats;
pub use gather::{GatheredRows, VerifiedGather, VerifiedLookup};
pub use projection::{ProjectionPlacement, ProjectionWindow, VerifiedExperts, VerifiedProjection};

#[derive(Clone, Copy, Debug)]
pub struct WindowOpenLimits {
    /// Source file bytes, not a promise to materialize them in RAM.
    pub max_source_bytes: u64,
    /// Conservative owned parser/index/extent metadata envelope, retained.
    pub max_metadata_bytes: u64,
    pub max_shards: usize,
    pub max_tensors: usize,
    pub scan_chunk_bytes: usize,
}
impl Default for WindowOpenLimits {
    fn default() -> Self {
        Self {
            max_source_bytes: 4 * 1024 * 1024 * 1024,
            max_metadata_bytes: MAX_METADATA,
            max_shards: 64,
            max_tensors: 200_000,
            scan_chunk_bytes: 4 * 1024 * 1024,
        }
    }
}

struct WindowInput {
    basename: String,
    file: std::fs::File,
    bytes: u64,
    sha256: String,
}

enum Directory {
    Safetensors(SafetensorsIndex),
    Gguf(gguf::Family),
}

#[must_use]
pub struct VerifiedWindowPlan {
    directory: Directory,
    index_sha256: String,
    bundle_sha256: String,
    shards: Vec<WindowInput>,
    limits: WindowOpenLimits,
    metadata_baseline: u64,
    source_bytes: u64,
    admission: TransferAdmission,
    reuse_windows: bool,
    // Last field: owned index/descriptors drop before their metadata charge.
    metadata: GlobalResourceLease,
}

struct WindowShard {
    basename: String,
    sha256: String,
    source: ExtentSource,
}
struct TensorLocation {
    info: TensorInfo,
    shard: usize,
}
struct SourceOwner {
    identity: SourceIdentity,
    gguf_architecture: Option<String>,
    scales: gguf::Scales,
    gguf_metadata: BTreeMap<String, GgufValue>,
    index_sha256: String,
    bundle_sha256: String,
    source_bytes: u64,
    tensors: BTreeMap<String, Arc<TensorLocation>>,
    shards: Vec<WindowShard>,
    admission: TransferAdmission,
    metadata_bytes: u64,
    staging_chunk_bytes: usize,
    cached_window_max_bytes: usize,
    windows: Mutex<cache::Cache>,
    _metadata: GlobalResourceLease,
}

/// Sealed original source owner. Backing is metadata plus opened descriptors;
/// complete borrowed tensor bytes are intentionally unavailable.
#[derive(Clone)]
pub struct VerifiedTensorSource(Arc<SourceOwner>);

impl zerogravity_core::source::ProgramSource for VerifiedTensorSource {
    fn source_identity(&self) -> SourceIdentity {
        self.source_identity()
    }
    fn same_issuer(&self, other: &Self) -> bool {
        self.same_issuer(other)
    }
}

/// Observes the actual backing owner without keeping source descriptors alive.
pub struct SourceOwnerWitness(std::sync::Weak<SourceOwner>);
impl SourceOwnerWitness {
    pub fn retained(&self) -> bool {
        self.0.strong_count() != 0
    }
    pub fn same_issuer(&self, source: &VerifiedTensorSource) -> bool {
        self.0.ptr_eq(&Arc::downgrade(&source.0))
    }
}

/// Exact matrix geometry from authenticated original headers.
/// A descriptor cannot be rebound to another source, name, codec or axes.
#[derive(Clone)]
pub struct VerifiedMatrix {
    location: Arc<TensorLocation>,
    owner: Arc<SourceOwner>,
    axes: MatrixAxes,
    columns: usize,
    rows: usize,
    row_bytes: usize,
    first_row: usize,
}

/// Owned immutable bytes plus the original source and real host staging lease.
pub struct TensorWindow {
    staged: cache::Storage,
    rows: Range<usize>,
    matrix: VerifiedMatrix,
}

/// Sealed full original rank1 or closed conv4 parameter; no adjusted values.
#[derive(Clone)]
pub struct VerifiedParameter {
    location: Arc<TensorLocation>,
    owner: Arc<SourceOwner>,
    elements: usize,
    element_bytes: usize,
    bytes: usize,
}

/// Owned contiguous raw element range, retaining its full original descriptor.
/// A partial range is never presented as a complete original tensor.
pub struct ParameterWindow {
    // Staged payload/offsets and their charge retire before source metadata.
    staged: cache::Storage,
    elements: Range<usize>,
    parameter: VerifiedParameter,
}

impl WindowOpenLimits {
    /// Prefer finer authentication for sparse reads when all shard manifests
    /// fit and at least a quarter of the budget remains for other metadata.
    /// Normal source admission still precedes any scan.
    pub fn prefer_sparse_reads(mut self, sizes: impl Iterator<Item = u64> + Clone) -> Self {
        for bytes in [128 << 10, 256 << 10] {
            if bytes >= self.scan_chunk_bytes {
                break;
            }
            let chunks = sizes.clone().try_fold(0u64, |total, size| {
                let (count, _) = ExtentSource::scan_geometry(size, bytes).ok()?;
                total.checked_add(count as u64)
            });
            if chunks.is_some_and(|n| n <= self.max_metadata_bytes / 4 * 3 / METADATA_PER_CHUNK) {
                self.scan_chunk_bytes = bytes;
                break;
            }
        }
        self
    }

    fn admit(
        self,
        sizes: impl ExactSizeIterator<Item = u64>,
        carried: u64,
        index_bytes: usize,
        admission: &TransferAdmission,
    ) -> Result<(u64, u64, GlobalResourceLease)> {
        if admission.resource.backend != "host"
            || [
                &admission.resource.backend,
                &admission.resource.device,
                &admission.owner.model,
                &admission.owner.session,
            ]
            .iter()
            .any(|label| label.is_empty() || label.len() > 256)
        {
            return Err(Error::State(
                "tensor windows require an existing host resource domain/owner".into(),
            ));
        }
        if self.max_source_bytes == 0
            || self.max_metadata_bytes == 0
            || self.max_metadata_bytes > MAX_METADATA
            || self.max_shards == 0
            || self.max_shards > 64
            || self.max_tensors == 0
            || self.max_tensors > 200_000
            || sizes.len() == 0
            || sizes.len() > self.max_shards
        {
            return Err(Error::Limit("verified window source limits".into()));
        }
        let mut source_bytes = 0u64;
        let mut chunk_count = 0u64;
        for bytes in sizes {
            source_bytes = source_bytes
                .checked_add(bytes)
                .ok_or_else(|| Error::Limit("window source byte sum overflow".into()))?;
            let (chunks, _) = ExtentSource::scan_geometry(bytes, self.scan_chunk_bytes)?;
            chunk_count = chunk_count
                .checked_add(chunks as u64)
                .ok_or_else(|| Error::Limit("window source chunk sum overflow".into()))?;
        }
        // The retained admission clone and its ledger owner/key labels are
        // bounded metadata; borrowed admission inputs remain caller-owned.
        let admission_labels = [
            &admission.resource.backend,
            &admission.resource.device,
            &admission.owner.model,
            &admission.owner.session,
        ]
        .into_iter()
        .map(|label| label.len() as u64)
        .sum::<u64>()
            * 4;
        let metadata_baseline = METADATA_BASE
            .checked_add(index_bytes as u64 * 16)
            .and_then(|n| n.checked_add(chunk_count * METADATA_PER_CHUNK))
            .and_then(|n| n.checked_add(carried))
            .and_then(|n| n.checked_add(admission_labels))
            .ok_or_else(|| Error::Limit("window metadata envelope overflow".into()))?;
        if source_bytes > self.max_source_bytes || metadata_baseline > self.max_metadata_bytes {
            return Err(Error::Limit(
                "source or retained metadata exceeds window budget".into(),
            ));
        }
        // The caller registers/attests this host pool. No inferred free-RAM claim.
        let metadata = admission.arbiter.admit(
            &admission.resource,
            admission.owner.clone(),
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: self.max_metadata_bytes,
            }],
        )?;
        Ok((source_bytes, metadata_baseline, metadata))
    }
}

impl SourceWeights {
    /// Authenticate the original index and reserve bounded host metadata.
    /// This alternative leaves complete owned-source and 4GiB APIs unchanged.
    pub fn prepare_verified_windows(
        index_json: &[u8],
        expected_index_sha256: &str,
        shards: Vec<ExpectedSourceShard>,
        limits: WindowOpenLimits,
        admission: &TransferAdmission,
    ) -> Result<VerifiedWindowPlan> {
        if index_json.len() > 8 * 1024 * 1024 || shards.len() > 64 {
            return Err(Error::Limit("verified window source limits".into()));
        }
        crate::cache::paths::validate_digest(expected_index_sha256)?;
        if format!("{:x}", Sha256::digest(index_json)) != expected_index_sha256 {
            return Err(Error::Malformed(
                "original window index SHA256 mismatch".into(),
            ));
        }
        let mut carried = (shards.capacity() as u64)
            .checked_mul(size_of::<ExpectedSourceShard>() as u64)
            .ok_or_else(|| Error::Limit("owned shard vector capacity overflow".into()))?;
        for shard in &shards {
            carried = carried
                .checked_add(shard.carried_metadata_bytes()?)
                .ok_or_else(|| Error::Limit("window carried metadata overflow".into()))?;
        }
        let budget = limits.admit(
            shards.iter().map(|s| s.binding().1),
            carried,
            index_json.len(),
            admission,
        )?;
        let shards = shards
            .into_iter()
            .map(|shard| {
                let (basename, opened, bytes, sha256) = shard.into_parts();
                let (_, file) = opened.into_open_parts();
                WindowInput {
                    basename,
                    file,
                    bytes,
                    sha256,
                }
            })
            .collect();
        VerifiedWindowPlan::indexed(
            index_json,
            expected_index_sha256,
            shards,
            limits,
            admission,
            budget,
        )
    }
}

impl crate::cache::SnapshotDescriptorLease {
    /// Charge the complete metadata envelope before copying the authenticated
    /// index. Only the verified scan in `open` parses shard headers.
    pub fn indexed_safetensors_windows(
        &self,
        index_path: &str,
        limits: WindowOpenLimits,
        admission: &TransferAdmission,
    ) -> Result<VerifiedWindowPlan> {
        let (index, entries) = self.indexed_entries(index_path, limits.max_shards.min(64))?;
        if index.bytes() > 8 << 20 {
            return Err(Error::Limit("verified window index size".into()));
        }
        let carried = entries
            .iter()
            .map(|e| (size_of::<WindowInput>() + e.path().len() + e.digest().len()) as u64)
            .sum();
        let budget = limits.admit(
            entries.iter().map(|e| e.bytes()),
            carried,
            index.bytes() as usize,
            admission,
        )?;
        let raw = self.read_verified(index_path, index.bytes())?;
        let mut shards = Vec::with_capacity(entries.len());
        for entry in entries {
            shards.push(WindowInput {
                basename: entry.path().to_owned(),
                file: self.file(entry.path())?.try_clone()?,
                bytes: entry.bytes(),
                sha256: entry.digest().to_owned(),
            });
        }
        VerifiedWindowPlan::indexed(&raw, index.digest(), shards, limits, admission, budget)
    }
}

impl VerifiedWindowPlan {
    fn indexed(
        index_json: &[u8],
        expected_index_sha256: &str,
        shards: Vec<WindowInput>,
        limits: WindowOpenLimits,
        admission: &TransferAdmission,
        (source_bytes, metadata_baseline, metadata): (u64, u64, GlobalResourceLease),
    ) -> Result<Self> {
        let index = SafetensorsIndex::from_json(index_json)?;
        if index.tensors().len() > limits.max_tensors {
            return Err(Error::Limit("window source tensor count".into()));
        }
        let mut basenames = BTreeSet::new();
        for shard in &shards {
            let basename = shard.basename.as_str();
            if !index.shards().contains(basename) || !basenames.insert(basename) {
                return Err(Error::Malformed(
                    "extra or duplicate original window shard".into(),
                ));
            }
        }
        if basenames != index.shards() {
            return Err(Error::Malformed(
                "incomplete original window shard set".into(),
            ));
        }
        let bundle_sha256 = source_bundle_sha256(
            expected_index_sha256,
            shards
                .iter()
                .map(|s| (s.basename.as_str(), s.bytes, s.sha256.as_str())),
        )?;
        Ok(VerifiedWindowPlan {
            directory: Directory::Safetensors(index),
            index_sha256: expected_index_sha256.into(),
            bundle_sha256,
            shards,
            limits,
            metadata_baseline,
            source_bytes,
            admission: admission.clone(),
            // NTFS may defer timestamps until writer close. Rehash each read.
            reuse_windows: cfg!(unix),
            metadata,
        })
    }

    /// Keep authenticated staging reads without retaining small windows.
    pub fn without_window_cache(mut self) -> Self {
        self.reuse_windows = false;
        self
    }
    pub fn source_bytes(&self) -> u64 {
        self.source_bytes
    }
    pub fn metadata_reserved_bytes(&self) -> u64 {
        self.limits.max_metadata_bytes
    }
    pub fn open(self) -> Result<VerifiedTensorSource> {
        self.open_inner(None, gguf::Consumers::default())
    }
    pub fn open_cancellable(self, cancelled: &AtomicBool) -> Result<VerifiedTensorSource> {
        self.open_inner(Some(cancelled), gguf::Consumers::default())
    }
    fn open_inner(
        mut self,
        cancelled: Option<&AtomicBool>,
        consumers: gguf::Consumers<'_>,
    ) -> Result<VerifiedTensorSource> {
        source_not_cancelled(cancelled)?;
        let mut tensors = BTreeMap::new();
        let mut shards = Vec::with_capacity(self.shards.len());
        let mut payload = 0u64;
        let mut remaining = self.limits.max_metadata_bytes - self.metadata_baseline;
        let mut names = Vec::with_capacity(self.shards.len());
        let mut inputs = Vec::with_capacity(self.shards.len());
        for WindowInput {
            basename,
            file,
            bytes,
            sha256,
        } in self.shards
        {
            inputs.push((file, bytes, sha256.clone()));
            names.push((basename, sha256));
        }
        let verified = ExtentSource::scan_verified_shards(
            inputs,
            self.limits.scan_chunk_bytes,
            &self.admission,
            cancelled,
        )?;
        let verified_count = verified.len();
        let mut gguf_metadata = BTreeMap::new();
        for ((basename, sha256), source) in names.into_iter().zip(verified) {
            source_not_cancelled(cancelled)?;
            let bytes = source.file_bytes();
            let mut reader = VerifiedReader {
                source: &source,
                admission: &self.admission,
                position: 0,
                chunk_bytes: self.limits.scan_chunk_bytes,
                cancelled,
                buffered: None,
            };
            // Only the authenticated scan supplies the directory and ranges.
            let shard = shards.len();
            let info = match &mut self.directory {
                Directory::Safetensors(_) => {
                    let prefix = source.read_window(0, 8, &self.admission)?;
                    let header_bytes = u64::from_le_bytes(
                        prefix.as_slice().try_into().expect("eight header bytes"),
                    );
                    remaining = header_bytes
                        .checked_mul(16)
                        .and_then(|n| remaining.checked_sub(n))
                        .ok_or_else(|| {
                            Error::Limit(
                                "verified headers exceed retained metadata envelope".into(),
                            )
                        })?;
                    drop(prefix);
                    parse_safetensors(&mut reader, bytes)?
                }
                Directory::Gguf(family) => {
                    let info = crate::artifact::parse_gguf_bounded(
                        &mut reader,
                        bytes,
                        self.limits.max_tensors - tensors.len(),
                        &mut remaining,
                        (shard == 0).then_some(&mut gguf_metadata),
                    )?;
                    family.accept(&info, shard, verified_count, self.limits.max_tensors)?;
                    info
                }
            };
            for info in info.tensors {
                if let Directory::Safetensors(index) = &self.directory
                    && index.tensors().get(&info.name) != Some(&basename)
                {
                    return Err(Error::Malformed(
                        "verified original window index/header mismatch".into(),
                    ));
                }
                if tensors.contains_key(&info.name) || tensors.len() >= self.limits.max_tensors {
                    return Err(Error::Malformed(
                        "duplicate or excess verified tensor".into(),
                    ));
                }
                payload = payload
                    .checked_add(info.byte_len)
                    .ok_or_else(|| Error::Limit("verified window payload sum overflow".into()))?;
                tensors.insert(info.name.clone(), Arc::new(TensorLocation { info, shard }));
            }
            shards.push(WindowShard {
                basename,
                sha256,
                source,
            });
        }
        let (gguf_architecture, scales) = match self.directory {
            Directory::Safetensors(index) => {
                if tensors.len() != index.tensors().len() || payload != index.declared_total_size()
                {
                    return Err(Error::Malformed(
                        "verified window tensors do not close original index".into(),
                    ));
                }
                (None, gguf::Scales::default())
            }
            Directory::Gguf(family) => {
                let architecture = family.finish(tensors.len())?;
                source_not_cancelled(cancelled)?;
                let scales = consumers.bind(
                    &tensors,
                    &shards,
                    &self.admission,
                    self.limits.scan_chunk_bytes,
                    cancelled,
                )?;
                (Some(architecture), scales)
            }
        };
        source_not_cancelled(cancelled)?;
        let identity = SourceIdentity::for_new_allocation()?;
        let cache_bytes = if self.reuse_windows {
            zerogravity_core::optimization::prepaid_window_cache_bytes(
                self.limits.max_metadata_bytes,
                self.limits.max_metadata_bytes - remaining,
            )
        } else {
            0
        };
        let windows = cache::Cache::new(cache_bytes)?;
        let cached_window_max_bytes = windows.max_window_bytes();
        let windows = Mutex::new(windows);
        Ok(VerifiedTensorSource(Arc::new(SourceOwner {
            identity,
            gguf_architecture,
            scales,
            gguf_metadata,
            index_sha256: self.index_sha256,
            bundle_sha256: self.bundle_sha256,
            source_bytes: self.source_bytes,
            tensors,
            shards,
            admission: self.admission,
            metadata_bytes: self.limits.max_metadata_bytes,
            staging_chunk_bytes: self.limits.scan_chunk_bytes,
            cached_window_max_bytes,
            windows,
            _metadata: self.metadata,
        })))
    }
}

/// Finite same-source host workspace charge; no execution or free-RAM permit.
/// Payload owners must retain this until their actual allocations are dropped.
pub struct WindowWorkspace {
    _lease: GlobalResourceLease,
    source: VerifiedTensorSource,
    bytes: usize,
}
impl WindowWorkspace {
    /// Transfer the same host charge and original source owner to shared engine
    /// metadata. No second reservation or source authenticity claim.
    pub fn into_host_workspace(self) -> Result<zerogravity_core::resource_arbiter::HostWorkspace> {
        let identity = self.source.source_identity();
        self._lease.into_host_workspace(identity, self.source.0)
    }
    /// Same observation charge; the probe itself must not keep backing alive.
    pub fn into_observation_workspace(
        self,
    ) -> Result<zerogravity_core::resource_arbiter::HostWorkspace> {
        let identity = self.source.source_identity();
        let witness = self.source.weak_owner();
        self._lease.into_host_workspace(identity, Arc::new(witness))
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn source(&self) -> &VerifiedTensorSource {
        &self.source
    }
}

impl VerifiedTensorSource {
    pub fn weak_owner(&self) -> SourceOwnerWitness {
        SourceOwnerWitness(Arc::downgrade(&self.0))
    }
    pub fn window_cache_stats(&self) -> Result<WindowCacheStats> {
        Ok(self
            .0
            .windows
            .lock()
            .map_err(|_| Error::State("source window cache poisoned".into()))?
            .stats())
    }
    fn read_window(&self, shard: usize, offset: u64, bytes: usize) -> Result<cache::Storage> {
        self.read_window_reusing(shard, offset, bytes, None)
    }
    fn read_window_reusing(
        &self,
        shard: usize,
        offset: u64,
        bytes: usize,
        previous: Option<StagedSlice>,
    ) -> Result<cache::Storage> {
        let source = &self.0.shards[shard].source;
        if bytes == 0 || bytes > self.0.cached_window_max_bytes {
            return source
                .read_window_reusing(offset, bytes, &self.0.admission, previous, None)
                .map(cache::Storage::Staged);
        }
        let key = cache::Key(shard, offset, bytes);
        let unchanged = source.cache_stamp_unchanged()?;
        let cached = {
            let mut windows = self
                .0
                .windows
                .lock()
                .map_err(|_| Error::State("source window cache poisoned".into()))?;
            if unchanged {
                windows.get(key)
            } else {
                // A rename/unlink may change ctime without changing this held
                // source. Never remint trust: use the original verified reads.
                windows.invalidate_shard(shard);
                cache::Lookup::Miss(None)
            }
        };
        let staged = match cached {
            cache::Lookup::Hit(window) => {
                if !source.cache_stamp_unchanged()? {
                    return Err(Error::Malformed("source changed during cached read".into()));
                }
                return Ok(window);
            }
            cache::Lookup::Miss(boundary) => source.read_window_reusing(
                offset,
                bytes,
                &self.0.admission,
                previous,
                boundary.as_ref().map(|b| &b.span),
            )?,
        };
        if unchanged && source.cache_stamp_unchanged()? {
            let span = staged.verified_span(self.0.cached_window_max_bytes);
            self.0
                .windows
                .lock()
                .map_err(|_| Error::State("source window cache poisoned".into()))?
                .insert(shard, span);
        }
        Ok(cache::Storage::Staged(staged))
    }
    /// Additional CPU state and scratch must compete on the source's host.
    pub fn host_admission(&self) -> Result<zerogravity_core::resource_arbiter::HostAdmission> {
        self.0._metadata.host_admission()
    }
    pub fn source_identity(&self) -> SourceIdentity {
        self.0.identity
    }
    /// Immutable authenticated headers only; never a partial TensorSource.
    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.0
            .tensors
            .get(name)
            .map(|location| &location.info)
            .ok_or_else(|| Error::Malformed("verified window tensor header missing".into()))
    }
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.0.tensors.keys().map(String::as_str)
    }
    pub fn same_issuer(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    /// Observe the original host domain limit; creates no admission or model permit.
    pub fn workspace_limit_bytes(&self) -> Result<u64> {
        Ok(self
            .0
            .admission
            .arbiter
            .snapshot(&self.0.admission.resource)?
            .limit)
    }
    /// Actual current reservations on the SAME admitted host domain.
    pub fn workspace_reserved_bytes(&self) -> Result<u64> {
        Ok(self
            .0
            .admission
            .arbiter
            .snapshot(&self.0.admission.resource)?
            .reserved)
    }
    /// Reserve retained session storage atomically on the original host.
    /// Capacity lives with the state, not in the per-operator scratch budget.
    /// A standalone component may need only one of the two classes.
    pub fn reserve_session_state(
        &self,
        kv_bytes: usize,
        recurrent_bytes: usize,
    ) -> Result<WindowWorkspace> {
        let bytes = kv_bytes
            .checked_add(recurrent_bytes)
            .filter(|&n| n > 0 && n <= isize::MAX as usize)
            .ok_or_else(|| Error::Limit("verified session state extent".into()))?;
        let requests = [
            AllocationRequest {
                kind: AllocationClass::KvCache,
                bytes: kv_bytes as u64,
            },
            AllocationRequest {
                kind: AllocationClass::RecurrentState,
                bytes: recurrent_bytes as u64,
            },
        ];
        let charges = match (kv_bytes, recurrent_bytes) {
            (0, _) => &requests[1..],
            (_, 0) => &requests[..1],
            _ => &requests[..],
        };
        self.admit_workspace(bytes, charges)
    }

    /// Reserve before allocating private operator buffers. Uses the original
    /// admitted host domain/owner; no alternate pool, GPU event or model permit.
    pub fn reserve_workspace(&self, bytes: usize) -> Result<WindowWorkspace> {
        if bytes == 0 || bytes > 32 * 1024 * 1024 {
            return Err(Error::Limit("verified source workspace bound".into()));
        }
        self.admit_workspace(
            bytes,
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: bytes as u64,
            }],
        )
    }
    /// Bulk transport copy and runtime bounce allowance. Distinct from
    /// operator scratch; actual bytes remain charged through physical completion.
    pub fn reserve_transfer_workspace(&self, bytes: usize) -> Result<WindowWorkspace> {
        if bytes == 0 || bytes > 2 * crate::ssd_extent::MAX_TRANSFER_WINDOW {
            return Err(Error::Limit(
                "verified source transfer workspace bound".into(),
            ));
        }
        self.admit_workspace(
            bytes,
            &[AllocationRequest {
                kind: AllocationClass::TransferStaging,
                bytes: bytes as u64,
            }],
        )
    }

    /// Probe simultaneous uncached windows alongside other host reservations.
    /// Drop before reading: each visitor still admits its own actual extents.
    pub fn reserve_window_staging(
        &self,
        lengths: impl IntoIterator<Item = usize>,
    ) -> Result<WindowWorkspace> {
        let chunk = self.staging_chunk_bytes();
        let per_chunk = chunk + size_of::<(usize, Range<usize>)>();
        let bytes = lengths.into_iter().try_fold(0usize, |total, len| {
            // Each window can start at the last byte of a different scan chunk.
            len.checked_add(chunk - 1)
                .and_then(|span| span.div_ceil(chunk).checked_mul(per_chunk))
                .and_then(|charge| total.checked_add(charge))
                .ok_or_else(|| Error::Limit("verified window staging extent".into()))
        })?;
        self.reserve_transfer_workspace(bytes)
    }

    /// Conservative private output + scratch envelope, under this same owner.
    pub fn reserve_operator_buffers(
        &self,
        output_bytes: usize,
        scratch_bytes: usize,
    ) -> Result<WindowWorkspace> {
        let bytes = output_bytes
            .checked_add(scratch_bytes)
            .filter(|n| *n > 0 && *n <= MAX_OPERATOR_BYTES)
            .ok_or_else(|| Error::Limit("verified source operator buffer bound".into()))?;
        if output_bytes == 0 || scratch_bytes == 0 {
            return Err(Error::Limit(
                "operator output/scratch must both be admitted".into(),
            ));
        }
        self.admit_workspace(
            bytes,
            &[
                AllocationRequest {
                    kind: AllocationClass::Output,
                    bytes: output_bytes as u64,
                },
                AllocationRequest {
                    kind: AllocationClass::Scratch,
                    bytes: scratch_bytes as u64,
                },
            ],
        )
    }
    /// Same bounded envelope, with independently owned output/scratch lifetimes.
    /// Both reservations precede payload allocation. Zero scratch is for
    /// operations such as zero-fill which allocate no transient numeric buffer.
    pub fn reserve_operator_buffers_split(
        &self,
        output_bytes: usize,
        scratch_bytes: usize,
    ) -> Result<(WindowWorkspace, Option<WindowWorkspace>)> {
        output_bytes
            .checked_add(scratch_bytes)
            .filter(|n| output_bytes > 0 && *n <= MAX_OPERATOR_BYTES)
            .ok_or_else(|| Error::Limit("verified split operator buffer bound".into()))?;
        let output = self.admit_workspace(
            output_bytes,
            &[AllocationRequest {
                kind: AllocationClass::Output,
                bytes: output_bytes as u64,
            }],
        )?;
        let scratch = if scratch_bytes == 0 {
            None
        } else {
            Some(self.admit_workspace(
                scratch_bytes,
                &[AllocationRequest {
                    kind: AllocationClass::Scratch,
                    bytes: scratch_bytes as u64,
                }],
            )?)
        };
        Ok((output, scratch))
    }
    fn admit_workspace(
        &self,
        bytes: usize,
        requests: &[AllocationRequest],
    ) -> Result<WindowWorkspace> {
        let lease = self.0.admission.arbiter.admit(
            &self.0.admission.resource,
            self.0.admission.owner.clone(),
            requests,
        )?;
        Ok(WindowWorkspace {
            _lease: lease,
            source: self.clone(),
            bytes,
        })
    }
    pub fn source_bytes(&self) -> u64 {
        self.0.source_bytes
    }
    /// SafeTensors index or, for split GGUF, the authenticated cache manifest.
    pub fn verified_shard_index_sha256(&self) -> &str {
        &self.0.index_sha256
    }
    pub fn verified_bundle_sha256(&self) -> &str {
        &self.0.bundle_sha256
    }
    /// Only the authenticated first part supplies model metadata.
    pub fn gguf_value(&self, key: &str) -> Option<&GgufValue> {
        self.0.gguf_metadata.get(key)
    }
    pub fn gguf_architecture(&self) -> Option<&str> {
        self.0.gguf_architecture.as_deref()
    }
    fn matrix_axes(&self) -> MatrixAxes {
        if self.gguf_architecture().is_some() {
            MatrixAxes::InputOutput
        } else {
            MatrixAxes::OutputInput
        }
    }
    /// Immutable authenticated scan geometry, never a capacity/Ready permit.
    pub fn staging_chunk_bytes(&self) -> usize {
        self.0.staging_chunk_bytes
    }
    pub fn metadata_reserved_bytes(&self) -> u64 {
        self.0.metadata_bytes
    }
    // Even independently decodable weights must not lose their companion.
    fn require_unscaled(&self, name: &str) -> Result<()> {
        if self.gguf_architecture().is_some()
            && (name.ends_with(".scale")
                || self.0.scales.projections.contains_key(name)
                || self.0.scales.is_lookup(name))
        {
            return Err(Error::Unsupported(
                "scaled GGUF operand requires its bound consumer".into(),
            ));
        }
        Ok(())
    }
    pub fn parameter(&self, name: &str) -> Result<VerifiedParameter> {
        self.require_unscaled(name)?;
        let location =
            self.0.tensors.get(name).ok_or_else(|| {
                Error::Malformed("original parameter window tensor missing".into())
            })?;
        let [elements] = location.info.shape.as_slice() else {
            return Err(Error::Malformed(
                "original parameter window requires raw rank1".into(),
            ));
        };
        // No block codec interpretation or numerical execution eligibility.
        if !matches!(
            location.info.kind,
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32)
                | StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F16)
                | StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16)
        ) {
            return Err(Error::Unsupported(
                "original parameter window raw dtype".into(),
            ));
        }
        let elements = usize::try_from(*elements)
            .map_err(|_| Error::Limit("parameter window element count overflow".into()))?;
        let element_bytes = usize::try_from(location.info.kind.byte_len(1)?)
            .map_err(|_| Error::Limit("parameter window element bytes overflow".into()))?;
        let bytes = usize::try_from(location.info.byte_len)
            .map_err(|_| Error::Limit("parameter window source length overflow".into()))?;
        if elements == 0 || elements.checked_mul(element_bytes) != Some(bytes) {
            return Err(Error::Malformed(
                "original parameter window geometry".into(),
            ));
        }
        Ok(VerifiedParameter {
            location: location.clone(),
            owner: self.0.clone(),
            elements,
            element_bytes,
            bytes,
        })
    }
    /// Complete small scalar/vector/convolution operand, preserving its
    /// original rank, dtype and source member. No flattened tensor identity,
    /// numerical eligibility or arbitrary byte-range authority.
    pub fn dense_parameter(&self, name: &str, shape: &[u64]) -> Result<VerifiedParameter> {
        self.dense_parameter_matching(name, shape, |kind| {
            matches!(kind, StoredTensorEncoding::Scalar(_))
        })
    }

    /// Complete small integer vector. The iterator owns the authenticated
    /// window; no floating parameter or partial integer binding escapes.
    pub fn read_i64_vector(
        &self,
        name: &str,
        len: usize,
        cancelled: &AtomicBool,
    ) -> Result<impl ExactSizeIterator<Item = i64> + use<>> {
        let parameter = self.dense_parameter_matching(name, &[len as u64], |kind| {
            kind == StoredTensorEncoding::I64
        })?;
        let window = self.read_complete_parameter(&parameter, Some(cancelled))?;
        Ok((0..len).map(move |i| i64::from_le_bytes(window.as_slice().as_chunks::<8>().0[i])))
    }

    fn dense_parameter_matching(
        &self,
        name: &str,
        shape: &[u64],
        accepts: impl FnOnce(StoredTensorEncoding) -> bool,
    ) -> Result<VerifiedParameter> {
        self.require_unscaled(name)?;
        let location = self
            .0
            .tensors
            .get(name)
            .ok_or_else(|| Error::Malformed("original dense parameter missing".into()))?;
        if shape.len() > 4 || location.info.shape != shape || !accepts(location.info.kind) {
            return Err(Error::Unsupported(
                "original dense parameter shape/dtype".into(),
            ));
        }
        let elements = shape
            .iter()
            .try_fold(1usize, |n, &d| {
                usize::try_from(d)
                    .ok()
                    .filter(|&d| d > 0)
                    .and_then(|d| n.checked_mul(d))
            })
            .ok_or_else(|| Error::Limit("dense parameter extent".into()))?;
        let element_bytes = usize::try_from(location.info.kind.byte_len(1)?)
            .map_err(|_| Error::Limit("dense parameter scalar bytes".into()))?;
        let bytes = elements
            .checked_mul(element_bytes)
            .filter(|&n| n > 0 && n <= 4 * 1024 * 1024 && n as u64 == location.info.byte_len)
            .ok_or_else(|| Error::Limit("dense parameter byte bound".into()))?;
        Ok(VerifiedParameter {
            location: location.clone(),
            owner: self.0.clone(),
            elements,
            element_bytes,
            bytes,
        })
    }

    /// Read the entire bound operand from its original shard. The caller
    /// retains the staging lease and chooses the numerical interpretation.
    pub fn read_complete_parameter(
        &self,
        parameter: &VerifiedParameter,
        cancelled: Option<&AtomicBool>,
    ) -> Result<ParameterWindow> {
        let window = self.read_parameter_inner(parameter, 0..parameter.elements(), cancelled)?;
        window.require_complete(parameter)?;
        Ok(window)
    }

    /// Original parameter elements are contiguous; arbitrary strides have no API.
    pub fn read_parameter(
        &self,
        parameter: &VerifiedParameter,
        elements: Range<usize>,
    ) -> Result<ParameterWindow> {
        self.read_parameter_inner(parameter, elements, None)
    }
    pub fn read_parameter_cancellable(
        &self,
        parameter: &VerifiedParameter,
        elements: Range<usize>,
        cancelled: &AtomicBool,
    ) -> Result<ParameterWindow> {
        self.read_parameter_inner(parameter, elements, Some(cancelled))
    }
    fn require_parameter_binding(&self, parameter: &VerifiedParameter) -> Result<()> {
        if !Arc::ptr_eq(&self.0, &parameter.owner)
            || parameter.source_identity() != self.source_identity()
            || !self
                .0
                .tensors
                .get(&parameter.location.info.name)
                .is_some_and(|location| Arc::ptr_eq(location, &parameter.location))
        {
            return Err(Error::State(
                "foreign original parameter window owner".into(),
            ));
        }
        Ok(())
    }

    pub fn require_current_parameter(&self, parameter: &VerifiedParameter) -> Result<()> {
        self.require_parameter_binding(parameter)?;
        self.require_current_shard(parameter.location.shard)
    }

    fn read_parameter_inner(
        &self,
        parameter: &VerifiedParameter,
        elements: Range<usize>,
        cancelled: Option<&AtomicBool>,
    ) -> Result<ParameterWindow> {
        self.require_parameter_binding(parameter)?;
        if elements.start >= elements.end || elements.end > parameter.elements {
            return Err(Error::Malformed(
                "original parameter window element range".into(),
            ));
        }
        source_not_cancelled(cancelled)?;
        let location = &parameter.location;
        let start = (elements.start as u64)
            .checked_mul(parameter.element_bytes as u64)
            .and_then(|n| location.info.byte_offset.checked_add(n))
            .ok_or_else(|| Error::Limit("parameter window source offset overflow".into()))?;
        let bytes = (elements.end - elements.start)
            .checked_mul(parameter.element_bytes)
            .ok_or_else(|| Error::Limit("parameter window byte length overflow".into()))?;
        let staged = self.read_window(location.shard, start, bytes)?;
        // Blocking authenticated IO has retired before cancelled staging drops.
        source_not_cancelled(cancelled)?;
        Ok(ParameterWindow {
            staged,
            elements,
            parameter: parameter.clone(),
        })
    }
    pub fn matrix(&self, name: &str, axes: MatrixAxes) -> Result<VerifiedMatrix> {
        self.require_unscaled(name)?;
        self.matrix_inner(name, axes)
    }
    fn matrix_inner(&self, name: &str, axes: MatrixAxes) -> Result<VerifiedMatrix> {
        if axes != self.matrix_axes() {
            return Err(Error::Unsupported(
                "matrix axes differ from source format".into(),
            ));
        }
        let location = self
            .0
            .tensors
            .get(name)
            .ok_or_else(|| Error::Malformed("original window tensor missing".into()))?;
        let [first, second] = location.info.shape.as_slice() else {
            return Err(Error::Malformed(
                "original window tensor is not a matrix".into(),
            ));
        };
        let (rows, columns) = match axes {
            MatrixAxes::OutputInput => (first, second),
            MatrixAxes::InputOutput => (second, first),
        };
        let rows = usize::try_from(*rows)
            .map_err(|_| Error::Limit("window matrix rows overflow".into()))?;
        let columns = usize::try_from(*columns)
            .map_err(|_| Error::Limit("window matrix columns overflow".into()))?;
        let row_bytes = usize::try_from(location.info.kind.byte_len(columns as u64)?)
            .map_err(|_| Error::Limit("window matrix row bytes overflow".into()))?;
        if rows == 0
            || columns == 0
            || (row_bytes as u64).checked_mul(rows as u64) != Some(location.info.byte_len)
        {
            return Err(Error::Malformed(
                "verified window matrix codec/geometry mismatch".into(),
            ));
        }
        Ok(VerifiedMatrix {
            owner: self.0.clone(),
            location: location.clone(),
            axes,
            columns,
            rows,
            row_bytes,
            first_row: 0,
        })
    }
    /// Bind a full rank-2 declaration to its exact authenticated member.
    /// No IO, staging or inferred expert plane.
    pub fn bind_declared_matrix(&self, descriptor: &SourceTensor) -> Result<VerifiedMatrix> {
        let bytes = descriptor.packed_bytes()?;
        let matrix = self.matrix(&descriptor.name, descriptor.axes)?;
        self.require_matrix_binding(&matrix)?;
        let range = matrix.byte_range()?;
        if descriptor.source != matrix.source_identity()
            || descriptor.kind != matrix.tensor().kind
            || descriptor.rows != matrix.rows()
            || descriptor.columns != matrix.columns()
            || bytes != range.end - range.start
        {
            return Err(Error::State(
                "declared matrix differs from original source".into(),
            ));
        }
        Ok(matrix)
    }

    /// Contiguous expert plane: GGUF [input,output,expert] or SafeTensors [expert,output,input].
    pub fn expert_matrix(&self, name: &str, expert: usize) -> Result<VerifiedMatrix> {
        self.require_unscaled(name)?;
        let (matrix, count) = self.expert_geometry(name)?;
        matrix.at_expert(expert, count)
    }

    /// Contiguous unscaled planes in source order for bounded bulk upload.
    /// Individual dot bindings still select their own authenticated row ranges.
    pub fn expert_rows(&self, name: &str) -> Result<VerifiedMatrix> {
        self.require_unscaled(name)?;
        let (mut matrix, count) = self.expert_geometry(name)?;
        matrix.rows = matrix
            .rows
            .checked_mul(count)
            .ok_or_else(|| Error::Limit("expert stack extent".into()))?;
        matrix.byte_range()?;
        Ok(matrix)
    }

    fn expert_geometry(&self, name: &str) -> Result<(VerifiedMatrix, usize)> {
        let location = self
            .0
            .tensors
            .get(name)
            .ok_or_else(|| Error::Malformed("original expert tensor missing".into()))?;
        let [first, rows, last] = location.info.shape.as_slice() else {
            return Err(Error::Malformed(
                "original expert matrix requires rank3".into(),
            ));
        };
        let axes = self.matrix_axes();
        let (experts, columns) = match axes {
            MatrixAxes::OutputInput => (first, last),
            MatrixAxes::InputOutput => (last, first),
        };
        if axes == MatrixAxes::OutputInput
            && !matches!(
                location.info.kind,
                StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16)
                    | StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32)
            )
        {
            return Err(Error::Unsupported(
                "original expert raw BF16/F32 only".into(),
            ));
        }
        let experts = usize::try_from(*experts).map_err(|_| Error::Limit("expert count".into()))?;
        let rows = usize::try_from(*rows).map_err(|_| Error::Limit("expert rows".into()))?;
        let columns =
            usize::try_from(*columns).map_err(|_| Error::Limit("expert columns".into()))?;
        let row_bytes = usize::try_from(location.info.kind.byte_len(columns as u64)?)
            .map_err(|_| Error::Limit("expert row bytes".into()))?;
        if experts == 0
            || rows == 0
            || columns == 0
            || (experts as u64)
                .checked_mul(rows as u64)
                .and_then(|n| n.checked_mul(row_bytes as u64))
                != Some(location.info.byte_len)
        {
            return Err(Error::Malformed("expert plane actual shape/extent".into()));
        }
        Ok((
            VerifiedMatrix {
                location: location.clone(),
                owner: self.0.clone(),
                axes,
                columns,
                rows,
                row_bytes,
                first_row: 0,
            },
            experts,
        ))
    }
    /// Exact sealed issuer/member/range, including a genuine expert plane.
    /// Metadata validation only; never materializes bytes or grants completion.
    pub fn require_matrix_binding(&self, matrix: &VerifiedMatrix) -> Result<()> {
        if !Arc::ptr_eq(&self.0, &matrix.owner)
            || !self
                .0
                .tensors
                .get(&matrix.location.info.name)
                .is_some_and(|location| Arc::ptr_eq(location, &matrix.location))
            || matrix.source_identity() != self.source_identity()
        {
            return Err(Error::State(
                "foreign original tensor matrix binding".into(),
            ));
        }
        matrix.byte_range()?;
        Ok(())
    }
    /// Reusing materialized immutable rows still checks the original held shard.
    /// Metadata only; no byte access, cache grant or completion authority.
    pub fn require_current_matrix(&self, matrix: &VerifiedMatrix) -> Result<()> {
        self.require_matrix_binding(matrix)?;
        self.require_current_shard(matrix.location.shard)
    }

    fn require_current_shard(&self, shard: usize) -> Result<()> {
        if !self.0.shards[shard].source.cache_stamp_unchanged()? {
            return Err(Error::Malformed(
                "cached matrix original source changed".into(),
            ));
        }
        Ok(())
    }
    pub fn read_rows(&self, matrix: &VerifiedMatrix, rows: Range<usize>) -> Result<TensorWindow> {
        self.read_rows_reusing(matrix, rows, None, None)
    }
    pub fn read_rows_cancellable(
        &self,
        matrix: &VerifiedMatrix,
        rows: Range<usize>,
        cancelled: &AtomicBool,
    ) -> Result<TensorWindow> {
        self.read_rows_reusing(matrix, rows, Some(cancelled), None)
    }
    /// Authenticated bulk rows for a resident transfer, not an operator tile.
    pub fn read_transfer_rows(
        &self,
        matrix: &VerifiedMatrix,
        rows: Range<usize>,
        cancelled: Option<&AtomicBool>,
    ) -> Result<TensorWindow> {
        self.read_transfer_rows_reusing(matrix, rows, cancelled, None)
    }

    /// Reuse a retired allocation under this exact source issuer; only adjacent
    /// bytes of the same held shard retain their original extent authority.
    /// Incompatible storage falls back to an authenticated bulk read.
    pub fn read_transfer_rows_reusing(
        &self,
        matrix: &VerifiedMatrix,
        rows: Range<usize>,
        cancelled: Option<&AtomicBool>,
        previous: Option<TensorWindow>,
    ) -> Result<TensorWindow> {
        self.read_rows_inner(matrix, rows, cancelled, true, previous, None)
    }

    /// Prepare the next bulk window using independently owned destination
    /// storage and, if adjacent on this held source, actual authenticated
    /// boundary bytes borrowed from an immutable preceding window.
    /// No digest-only permission or transfer completion authority is granted.
    pub fn read_transfer_rows_with_boundary(
        &self,
        matrix: &VerifiedMatrix,
        rows: Range<usize>,
        cancelled: Option<&AtomicBool>,
        previous: Option<TensorWindow>,
        boundary: &TensorWindow,
    ) -> Result<TensorWindow> {
        self.read_rows_inner(matrix, rows, cancelled, true, previous, Some(boundary))
    }

    /// Ordinary cached row reads with the same retired-allocation mechanism.
    /// Preserve ordinary read/extent caps and cache eligibility. Verify the
    /// exact binding, offsets and staging charge for every storage path.
    pub fn read_rows_reusing(
        &self,
        matrix: &VerifiedMatrix,
        rows: Range<usize>,
        cancelled: Option<&AtomicBool>,
        previous: Option<TensorWindow>,
    ) -> Result<TensorWindow> {
        let window =
            self.read_rows_inner(matrix, rows.clone(), cancelled, false, previous, None)?;
        window.require_rows(matrix, rows)?;
        Ok(window)
    }

    fn read_rows_inner(
        &self,
        matrix: &VerifiedMatrix,
        rows: Range<usize>,
        cancelled: Option<&AtomicBool>,
        transfer: bool,
        previous: Option<TensorWindow>,
        boundary: Option<&TensorWindow>,
    ) -> Result<TensorWindow> {
        self.require_matrix_binding(matrix)?;
        if rows.start >= rows.end || rows.end > matrix.rows {
            return Err(Error::Malformed("original tensor window row range".into()));
        }
        source_not_cancelled(cancelled)?;
        let location = &matrix.location;
        let start = (rows.start as u64)
            .checked_add(matrix.first_row as u64)
            .and_then(|row| row.checked_mul(matrix.row_bytes as u64))
            .and_then(|n| location.info.byte_offset.checked_add(n))
            .ok_or_else(|| Error::Limit("original tensor window byte offset overflow".into()))?;
        let bytes = (rows.end - rows.start)
            .checked_mul(matrix.row_bytes)
            .ok_or_else(|| Error::Limit("original tensor window length overflow".into()))?;
        let previous = previous.and_then(|p| {
            if !Arc::ptr_eq(&p.matrix.owner, &self.0) {
                return None;
            }
            let adjacent = p.matrix.location.shard == location.shard
                && p.source_offset().checked_add(p.as_slice().len() as u64) == Some(start);
            match p.staged {
                cache::Storage::Staged(stage) => Some(if adjacent {
                    stage
                } else {
                    stage.forget_extents()
                }),
                cache::Storage::Cached(..) | cache::Storage::Retained { .. } => None,
            }
        });
        let staged = if transfer {
            let boundary = boundary.and_then(|p| {
                if !Arc::ptr_eq(&p.matrix.owner, &self.0)
                    || p.matrix.location.shard != location.shard
                    || p.source_offset().checked_add(p.as_slice().len() as u64) != Some(start)
                {
                    return None;
                }
                match &p.staged {
                    cache::Storage::Staged(stage) => Some(stage),
                    cache::Storage::Cached(..) | cache::Storage::Retained { .. } => None,
                }
            });
            cache::Storage::Staged(
                self.0.shards[location.shard]
                    .source
                    .read_transfer_window_with_boundary(
                        start,
                        bytes,
                        &self.0.admission,
                        previous,
                        boundary,
                    )?,
            )
        } else {
            self.read_window_reusing(location.shard, start, bytes, previous)?
        };
        // Blocking IO has retired before cancellation may release its staging.
        source_not_cancelled(cancelled)?;
        Ok(TensorWindow {
            matrix: matrix.clone(),
            rows,
            staged,
        })
    }
}
impl zerogravity_core::source::RegionSource for VerifiedTensorSource {
    type Matrix<'a> = VerifiedMatrix;
    type Parameter<'a> = VerifiedParameter;

    fn bind_matrix(&self, descriptor: &SourceTensor) -> Result<Self::Matrix<'_>> {
        self.bind_declared_matrix(descriptor)
    }
    fn bind_parameter(&self, descriptor: &SourceParameter) -> Result<Self::Parameter<'_>> {
        self.bind_declared_parameter(descriptor)
    }
}

impl VerifiedParameter {
    /// Exact original issuer and member, not just equal metadata.
    pub fn same_binding(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.owner, &other.owner)
            && Arc::ptr_eq(&self.location, &other.location)
            && self.elements == other.elements
            && self.element_bytes == other.element_bytes
            && self.bytes == other.bytes
    }
    pub fn source_identity(&self) -> SourceIdentity {
        self.owner.identity
    }
    pub fn tensor(&self) -> &TensorInfo {
        &self.location.info
    }
    pub fn elements(&self) -> usize {
        self.elements
    }
    /// Full original metadata; this caller-owned copy grants no byte access.
    pub fn source_parameter(&self) -> SourceParameter {
        SourceParameter {
            source: self.source_identity(),
            name: self.location.info.name.clone(),
            kind: self.location.info.kind,
            shape: self.location.info.shape.clone(),
            bytes: self.bytes,
        }
    }
    /// Bind typed metadata to this same sealed original issuer/name/geometry.
    pub fn validate_source_parameter(&self, descriptor: &SourceParameter) -> Result<()> {
        let actual = &self.location.info;
        if descriptor.source != self.source_identity()
            || !zerogravity_core::source::exact_text_eq(&descriptor.name, &actual.name)
            || descriptor.kind != actual.kind
            || descriptor.shape != actual.shape
            || descriptor.bytes != self.bytes
        {
            return Err(Error::State(
                "typed parameter differs from original sealed source".into(),
            ));
        }
        Ok(())
    }
}
impl AsRef<[u8]> for ParameterWindow {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}
impl ParameterWindow {
    /// Exact complete authenticated operand; no device readiness is implied.
    pub fn require_complete(&self, parameter: &VerifiedParameter) -> Result<()> {
        if !self.parameter.same_binding(parameter)
            || !self.is_complete()
            || self.as_slice().len() != parameter.bytes
        {
            return Err(Error::State(
                "complete original parameter window binding differs".into(),
            ));
        }
        Ok(())
    }
    pub fn parameter(&self) -> &VerifiedParameter {
        &self.parameter
    }
    pub fn element_range(&self) -> Range<usize> {
        self.elements.clone()
    }
    pub fn is_complete(&self) -> bool {
        self.elements == (0..self.parameter.elements)
    }
    pub fn as_slice(&self) -> &[u8] {
        self.staged.as_slice()
    }
    pub fn source_offset(&self) -> u64 {
        self.staged.source_offset()
    }
    pub fn charged_staging_bytes(&self) -> usize {
        self.staged.charged_bytes()
    }
    pub fn verified_bundle_sha256(&self) -> &str {
        &self.parameter.owner.bundle_sha256
    }
    pub fn shard_basename(&self) -> &str {
        &self.shard().basename
    }
    pub fn shard_sha256(&self) -> &str {
        &self.shard().sha256
    }
    pub fn extent_index_sha256(&self) -> &str {
        self.shard().source.index_sha256()
    }
    fn shard(&self) -> &WindowShard {
        &self.parameter.owner.shards[self.parameter.location.shard]
    }
}
// Synchronous users borrow one window at a time. The reader can recycle
// the allocation only after the visit returns, never across a live flight.
fn visit_row_tiles<W>(
    total: usize,
    tile: usize,
    cancelled: Option<&AtomicBool>,
    mut read: impl FnMut(Range<usize>, Option<W>) -> Result<W>,
    mut visit: impl FnMut(Range<usize>, &W) -> Result<()>,
) -> Result<()> {
    source_not_cancelled(cancelled)?;
    if total == 0 || tile == 0 {
        return Err(Error::Malformed("empty matrix row tiling".into()));
    }
    let mut previous = None;
    for first in (0..total).step_by(tile) {
        let rows = first..first.saturating_add(tile).min(total);
        let window = read(rows.clone(), previous)?;
        visit(rows, &window)?;
        source_not_cancelled(cancelled)?;
        previous = Some(window);
    }
    Ok(())
}

impl VerifiedMatrix {
    /// Descriptor of a complete matrix. An expert plane is not a standalone tensor.
    pub fn source_tensor(&self) -> Result<SourceTensor> {
        if self.tensor().shape.len() != 2 {
            return Err(Error::Unsupported(
                "expert plane has no whole matrix descriptor".into(),
            ));
        }
        Ok(SourceTensor {
            source: self.source_identity(),
            name: self.tensor().name.clone(),
            kind: self.tensor().kind,
            axes: self.axes,
            columns: self.columns,
            rows: self.rows,
        })
    }

    /// Bound a tile by actual encoded row size and the caller's geometry.
    /// A single wide row still has to pass the source's ordinary read limits.
    pub fn tile_rows(&self, target_bytes: usize, max_rows: usize) -> usize {
        (target_bytes / self.row_bytes).max(1).min(max_rows)
    }

    /// Visit a complete matrix or expert plane with ordinary authenticated
    /// row reads. Scaled operands must use VerifiedProjection::visit_tiles.
    pub fn visit_tiles(
        &self,
        source: &VerifiedTensorSource,
        tile: usize,
        cancelled: Option<&AtomicBool>,
        visit: impl FnMut(Range<usize>, &TensorWindow) -> Result<()>,
    ) -> Result<()> {
        visit_row_tiles(
            self.rows,
            tile,
            cancelled,
            |rows, previous| source.read_rows_reusing(self, rows, cancelled, previous),
            visit,
        )
    }

    fn at_expert(mut self, expert: usize, count: usize) -> Result<Self> {
        if expert >= count {
            return Err(Error::Malformed("expert plane outside tensor".into()));
        }
        self.first_row = expert
            .checked_mul(self.rows)
            .ok_or_else(|| Error::Limit("expert offset".into()))?;
        Ok(self)
    }

    /// Same sealed issuer, actual shard-backed tensor and exact original rows.
    /// Equal geometry or source labels alone do not identify matrix contents.
    pub fn same_binding(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.owner, &other.owner)
            && Arc::ptr_eq(&self.location, &other.location)
            && self.axes == other.axes
            && self.columns == other.columns
            && self.rows == other.rows
            && self.row_bytes == other.row_bytes
            && self.first_row == other.first_row
    }
    /// First physical row in this tensor, including the selected expert offset.
    pub fn first_row(&self) -> usize {
        self.first_row
    }
    /// Actual contiguous authenticated operand range, not the containing expert tensor.
    pub fn byte_range(&self) -> Result<Range<u64>> {
        let start = (self.first_row as u64)
            .checked_mul(self.row_bytes as u64)
            .and_then(|n| self.location.info.byte_offset.checked_add(n))
            .ok_or_else(|| Error::Limit("verified matrix exact source start".into()))?;
        let end = (self.rows as u64)
            .checked_mul(self.row_bytes as u64)
            .and_then(|n| start.checked_add(n))
            .ok_or_else(|| Error::Limit("verified matrix exact source end".into()))?;
        if start >= end
            || self
                .location
                .info
                .byte_offset
                .checked_add(self.location.info.byte_len)
                .is_none_or(|limit| end > limit)
        {
            return Err(Error::State(
                "verified matrix outside actual member range".into(),
            ));
        }
        Ok(start..end)
    }
    pub fn source_identity(&self) -> SourceIdentity {
        self.owner.identity
    }
    pub fn tensor(&self) -> &TensorInfo {
        &self.location.info
    }
    pub fn axes(&self) -> MatrixAxes {
        self.axes
    }
    pub fn columns(&self) -> usize {
        self.columns
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
}
impl AsRef<[u8]> for TensorWindow {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}
impl TensorWindow {
    /// Exact retained source and row extent, not a physical completion witness.
    pub fn require_rows(&self, matrix: &VerifiedMatrix, rows: Range<usize>) -> Result<()> {
        if rows.is_empty()
            || rows.end > matrix.rows
            || !self.matrix.same_binding(matrix)
            || self.rows != rows
        {
            return Err(Error::State(
                "tensor window original matrix/rows differ".into(),
            ));
        }
        let start = matrix.byte_range()?.start;
        let offset = rows
            .start
            .checked_mul(matrix.row_bytes)
            .and_then(|n| start.checked_add(n as u64))
            .ok_or_else(|| Error::Limit("tensor window original row offset".into()))?;
        let bytes = rows
            .len()
            .checked_mul(matrix.row_bytes)
            .ok_or_else(|| Error::Limit("tensor window original row extent".into()))?;
        if self.source_offset() != offset
            || self.as_slice().len() != bytes
            || self.charged_staging_bytes() < bytes
        {
            return Err(Error::State(
                "tensor window original byte extent differs".into(),
            ));
        }
        Ok(())
    }

    pub fn matrix(&self) -> &VerifiedMatrix {
        &self.matrix
    }
    pub fn row_range(&self) -> Range<usize> {
        self.rows.clone()
    }
    pub fn as_slice(&self) -> &[u8] {
        self.staged.as_slice()
    }
    pub fn source_offset(&self) -> u64 {
        self.staged.source_offset()
    }
    pub fn charged_staging_bytes(&self) -> usize {
        self.staged.charged_bytes()
    }
    pub fn verified_bundle_sha256(&self) -> &str {
        &self.matrix.owner.bundle_sha256
    }
    pub fn shard_basename(&self) -> &str {
        &self.shard().basename
    }
    pub fn shard_sha256(&self) -> &str {
        &self.shard().sha256
    }
    pub fn extent_index_sha256(&self) -> &str {
        self.shard().source.index_sha256()
    }
    fn shard(&self) -> &WindowShard {
        &self.matrix.owner.shards[self.matrix.location.shard]
    }
}

struct VerifiedReader<'a> {
    source: &'a ExtentSource,
    admission: &'a TransferAdmission,
    position: u64,
    chunk_bytes: usize,
    cancelled: Option<&'a AtomicBool>,
    buffered: Option<StagedSlice>,
}
impl Read for VerifiedReader<'_> {
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        source_not_cancelled(self.cancelled).map_err(std::io::Error::other)?;
        let bytes = output
            .len()
            .min(self.chunk_bytes * 16)
            .min(16 * 1024 * 1024)
            .min((self.source.file_bytes() - self.position).min(usize::MAX as u64) as usize);
        if bytes == 0 {
            return Ok(0);
        }
        // GGUF walks many small fields and seeks over arrays. Retain a
        // single admitted scan chunk rather than rehashing it per field.
        if bytes < self.chunk_bytes {
            let offset = self.position % self.chunk_bytes as u64;
            let base = self.position - offset;
            if self
                .buffered
                .as_ref()
                .is_none_or(|s| s.source_offset() != base)
            {
                self.buffered = None;
                let len = (self.source.file_bytes() - base).min(self.chunk_bytes as u64);
                self.buffered = Some(
                    self.source
                        .read_window(base, len as usize, self.admission)
                        .map_err(std::io::Error::other)?,
                );
            }
            let chunk = &self.buffered.as_ref().unwrap().as_slice()[offset as usize..];
            let take = bytes.min(chunk.len());
            output[..take].copy_from_slice(&chunk[..take]);
            self.position += take as u64;
            return Ok(take);
        }
        self.buffered = None;
        let staged = self
            .source
            .read_window(self.position, bytes, self.admission)
            .map_err(std::io::Error::other)?;
        output[..bytes].copy_from_slice(staged.as_slice());
        self.position += bytes as u64;
        Ok(bytes)
    }
}
impl Seek for VerifiedReader<'_> {
    fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
        let position = match from {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::Current(n) => self.position.checked_add_signed(n),
            SeekFrom::End(n) => self.source.file_bytes().checked_add_signed(n),
        };
        self.position = position
            .filter(|n| *n <= self.source.file_bytes())
            .ok_or_else(|| std::io::Error::other("verified source seek out of range"))?;
        Ok(self.position)
    }
}

mod conv_parameter;

/// Model-declared use, not authority to read the named source. Backends
/// must bind the matching verified layout before admitting any weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowWeight {
    Projection,
    Experts,
    Lookup,
    Vector,
}

/// All reachable projection and lookup operands, once per model, not per session.
pub trait WindowModel {
    fn weight_source(&self) -> &VerifiedTensorSource;
    fn visit_weights(&self, visit: &mut dyn FnMut(&str, WindowWeight) -> Result<()>) -> Result<()>;
}

/// A projection view, preserving the issuer, orientation and row range.
#[derive(Clone, Copy)]
pub enum WindowMatrix<'a> {
    Gguf(&'a VerifiedProjection),
    Original(&'a VerifiedMatrix),
}

/// Stream RMS, scaled low-rank SiLU gate, then sigmoid-weighted stream sum.
/// The scatter logits are either appended to each down row or projected separately.
pub struct WindowMix<'a> {
    pub input: &'a [f32],
    pub width: usize,
    pub gamma: &'a [f32],
    pub eps: f32,
    pub down: WindowMatrix<'a>,
    pub scatter: Option<WindowMatrix<'a>>,
    pub up: WindowMatrix<'a>,
    pub scale: f32,
    pub scatter_gain: f32,
    pub vector_silu: bool,
}

/// Independent down(SiLU(gate(input)) * up(input)) chain. With no separate
/// `up`, the two halves are adjacent in each projected row.
#[derive(Clone, Copy)]
pub enum WindowSwiGlu<'a> {
    Gguf {
        gate: &'a VerifiedProjection,
        up: Option<&'a VerifiedProjection>,
        down: &'a VerifiedProjection,
        input: &'a [f32],
    },
    Original {
        gate: &'a VerifiedMatrix,
        up: Option<&'a VerifiedMatrix>,
        down: &'a VerifiedMatrix,
        input: &'a [f32],
    },
}

impl WindowSwiGlu<'_> {
    /// Bound dispatch metadata separately from per-flight activation and weight limits.
    pub const MAX_CHAINS: usize = 128;
}

/// Consume grouped down projections in token/rank order, without requiring
/// host materialization. `order[token * ranks + rank]` selects a row of the
/// concatenated chain outputs; weights are already in reduction order.
#[derive(Clone, Copy)]
pub struct WindowRankedSum<'a> {
    pub width: usize,
    pub ranks: usize,
    pub order: &'a [usize],
    pub weights: &'a [f32],
    pub shared: &'a [f32],
    pub gate: &'a [f32],
}

/// Synchronous source-arithmetic operators over authenticated operands.
/// Caller admits the token-major input and output; the backend pays for
/// staging and scratch and drains every submitted operation before return.
/// No fallback or state publication. A successful readback remains private
/// until the caller commits the complete transition on the unfenced device.
pub trait WindowProjector: Send + Sync {
    /// Preferred resident prompt span, subject to the caller's workspace admission.
    fn prompt_rows(&self) -> usize {
        1
    }
    /// Token-major mixed rows and scatter gates. Only a preflight decline
    /// permits the caller to execute the individual operations instead.
    fn try_mix(
        &self,
        _op: WindowMix<'_>,
        _cancelled: &AtomicBool,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        Ok(None)
    }
    fn gather(
        &self,
        batch: VerifiedGather<'_>,
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()>;
    fn ngram(
        &self,
        batch: zerogravity_core::accelerator::NgramRows<'_>,
        cancelled: &AtomicBool,
    ) -> Result<()>;
    fn transform(
        &self,
        op: zerogravity_core::accelerator::WindowTransform<'_>,
        cancelled: &AtomicBool,
    ) -> Result<()>;
    fn pool_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        shape: zerogravity_core::accelerator::PoolGeometry,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::PoolBank + '_>>;
    fn kv_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        shape: zerogravity_core::accelerator::KvBankGeometry,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::KvBank + '_>>;
    fn conv_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        channels: usize,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::ConvBank + '_>>;
    fn gdn_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        geometry: zerogravity_core::accelerator::GdnBankGeometry,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::GdnBank + '_>>;
    fn source(&self) -> &VerifiedTensorSource;
    fn physical_key(&self) -> Result<zerogravity_core::resource_arbiter::PhysicalDeviceKey>;
    /// Recheck local atomics under the physical fence. No arbiter calls,
    /// waits or resource drops while publication holds that lock.
    fn check_publication(&self) -> Result<()>;
    /// One authenticated rank-one parameter applied as a single output row.
    fn project_parameter(
        &self,
        weight: &VerifiedParameter,
        inputs: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Vec<f32>>;
    /// One token-major result per independent chain in request order. The
    /// caller admits all results. `None` declines the entire batch before
    /// execution. Never retry an error as individual chains.
    fn try_swiglu_batch(
        &self,
        _jobs: &[WindowSwiGlu<'_>],
        _cancelled: &AtomicBool,
    ) -> Result<Option<Vec<Vec<f32>>>> {
        Ok(None)
    }
    /// Preferred whole-token span for a grouped reduction, zero for separate operations.
    fn ranked_rows(&self, _ranks: usize) -> usize {
        0
    }
    /// Ordered weighted sum plus sigmoid(gate) * shared. Same admission and
    /// retry rules as `try_swiglu_batch`; only the reduced result is returned.
    fn try_swiglu_ranked(
        &self,
        _jobs: &[WindowSwiGlu<'_>],
        _sum: WindowRankedSum<'_>,
        _cancelled: &AtomicBool,
    ) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }
    /// Per token: down(SiLU(gate(input)) * up(input)) on contiguous input rows.
    /// Absent `up` means each token's gate and up halves are adjacent, each
    /// `down.columns()` wide. Returns token-major down rows. `None` declines
    /// before admission; errors never authorize a retry or fallback.
    fn try_swiglu_gguf(
        &self,
        gate: &VerifiedProjection,
        up: Option<&VerifiedProjection>,
        down: &VerifiedProjection,
        input: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Option<Vec<f32>>>;
    /// Same composition with output-first weights and scalar source SiLU.
    fn try_swiglu_original(
        &self,
        gate: &VerifiedMatrix,
        up: Option<&VerifiedMatrix>,
        down: &VerifiedMatrix,
        input: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Option<Vec<f32>>>;
    fn project_gguf(
        &self,
        weight: &VerifiedProjection,
        inputs: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Vec<f32>>;
    fn project_original(
        &self,
        weight: &VerifiedMatrix,
        inputs: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Vec<f32>>;
}

/// Construct new banks from the first verified import into a fresh session.
/// The model owns source, arithmetic and history validation. No existing bank
/// is rewritten; keep the complete candidate private through physical checks.
pub trait WindowStateImport: WindowProjector {
    /// Completed pooled keys followed by a separate unfinished sum.
    fn import_pool_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        shape: zerogravity_core::accelerator::PoolGeometry,
        seed: (&[f32], &[f32]),
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::PoolBank + '_>>;
    /// Token-major keys and values through the published frontier only.
    fn import_kv_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        shape: zerogravity_core::accelerator::KvBankGeometry,
        seed: (&[f32], &[f32]),
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::KvBank + '_>>;
    fn import_conv_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        channels: usize,
        seed: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::ConvBank + '_>>;
    fn import_gdn_bank(
        &self,
        base: zerogravity_core::session_root::RootBinding,
        geometry: zerogravity_core::accelerator::GdnBankGeometry,
        seed: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn zerogravity_core::accelerator::GdnBank + '_>>;
}
