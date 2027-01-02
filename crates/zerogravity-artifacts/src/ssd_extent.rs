//! Verified immutable SSD extents. Not yet a model TensorSource.
//!
//! One pinned source file descriptor and SHA256 per chunk; one bounded,
//! contiguous positional read group and physical staging lease. No mmap,
//! untrusted cache, dynamic model fallback, GPU submission or device readiness.

use crate::artifact::positioned_reader;
use crate::cache::TransferAdmission;
use crate::cache::paths::{FileStamp, stamp};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use zerogravity_core::resource_arbiter::{AllocationClass, AllocationRequest, GlobalResourceLease};

const SCHEMA: &str = "zerogravity.extents.v1";
const MAX_MANIFEST: usize = 16 * 1024 * 1024;
const MAX_CHUNKS: usize = 200_000;
const MAX_CHUNK: usize = 4 * 1024 * 1024;
const MAX_READ: usize = 32 * 1024 * 1024;
const MAX_READ_CHUNKS: usize = 32;
/// Logical bytes in one admitted bulk transfer; ordinary readers stay bounded
/// by their smaller existing contract.
pub const MAX_TRANSFER_WINDOW: usize = 128 * 1024 * 1024;
const MAX_TRANSFER_READ: usize = MAX_TRANSFER_WINDOW + 2 * MAX_CHUNK;
const MAX_TRANSFER_CHUNKS: usize = MAX_TRANSFER_WINDOW / (512 * 1024) + 2;
const MAX_FILE: u64 = 1024 * 1024 * 1024 * 1024;
// Measured cold authentication ceiling; actual available CPUs, independent
// work and admitted stacks/buffers can all reduce it.
const MAX_AUTH_WORKERS: usize = 32;

fn digest_ok(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ExtentManifest {
    schema: String,
    file_bytes: u64,
    // Whole-file expected SHA is a manifest claim, not verified on open.
    whole_sha256: String,
    chunks: Vec<ExtentChunk>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ExtentChunk {
    offset: u64,
    bytes: usize,
    sha256: String,
}
fn regular_file_stamp(file: &File) -> Result<FileStamp> {
    if !file.metadata()?.is_file() {
        return Err(Error::Malformed(
            "regular immutable source descriptor".into(),
        ));
    }
    stamp(file)
}
pub struct ExtentSource {
    file: Arc<File>,
    stamp: FileStamp,
    file_bytes: u64,
    index_sha256: String,
    claimed_whole_sha256: String,
    chunks: Vec<ExtentChunk>,
}
pub struct StagedExtents {
    bytes: Vec<u8>,
    offsets: Vec<(usize, Range<usize>)>,
    charged_bytes: usize,
    // Hold until any consuming device has an actual completion receipt.
    _lease: GlobalResourceLease,
}
impl StagedExtents {
    pub fn bytes_for(&self, index: usize) -> Option<&[u8]> {
        let (_, range) = self.offsets.iter().find(|(i, _)| *i == index)?;
        self.bytes.get(range.clone())
    }
    pub fn len(&self) -> usize {
        self.bytes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
    pub fn count(&self) -> usize {
        self.offsets.len()
    }
    /// Owned data plus retained offset-vector storage, excluding allocator
    /// rounding and generic arbiter bookkeeping.
    pub fn charged_bytes(&self) -> usize {
        self.charged_bytes
    }
}
/// Immutable, physical-admission-pinned tensor/window bytes.
pub struct StagedSlice {
    stage: StagedExtents,
    range: Range<usize>,
    source_offset: u64,
    issuer: Weak<File>,
}
impl StagedSlice {
    pub fn as_slice(&self) -> &[u8] {
        &self.stage.bytes[self.range.clone()]
    }
    pub fn source_offset(&self) -> u64 {
        self.source_offset
    }
    pub fn charged_bytes(&self) -> usize {
        self.stage.charged_bytes()
    }
    /// Keep the allocation and its charge, but no authenticated extent identity.
    pub(crate) fn forget_extents(mut self) -> Self {
        self.stage.offsets.clear();
        self
    }
    /// Prefer the whole authenticated span; an oversized span keeps only
    /// the exact window, which may not end in a complete extent.
    pub(crate) fn verified_span(&self, limit: usize) -> VerifiedSpan<&[u8]> {
        let (offset, range) = if self.stage.len() <= limit {
            let start = self.source_offset - self.range.start as u64;
            (start, 0..self.stage.len())
        } else {
            (self.source_offset, self.range.clone())
        };
        let last_start = self
            .stage
            .offsets
            .last()
            .filter(|(_, last)| range.start <= last.start && range.end == last.end)
            .map_or(range.len(), |(_, last)| last.start - range.start);
        VerifiedSpan {
            issuer: self.issuer.clone(),
            offset,
            last_start,
            bytes: &self.stage.bytes[range],
        }
    }
}

/// Only a staged window can issue these bytes. Keep the original descriptor
/// allocation identity without extending its lifetime or trusting a cache key.
pub(crate) struct VerifiedSpan<B> {
    issuer: Weak<File>,
    offset: u64,
    // Relative to bytes; bytes.len() if no complete trailing extent.
    last_start: usize,
    bytes: B,
}
impl<B: AsRef<[u8]>> VerifiedSpan<B> {
    pub(crate) fn as_slice(&self) -> &[u8] {
        self.bytes.as_ref()
    }
    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }
    pub(crate) fn in_last_extent(&self, start: usize) -> bool {
        self.last_start <= start && start < self.as_slice().len()
    }
    fn borrowed(&self) -> VerifiedSpan<&[u8]> {
        VerifiedSpan {
            issuer: self.issuer.clone(),
            offset: self.offset,
            last_start: self.last_start,
            bytes: self.as_slice(),
        }
    }
}
impl VerifiedSpan<&[u8]> {
    pub(crate) fn try_copy(self) -> Option<VerifiedSpan<Vec<u8>>> {
        let mut copy = Vec::new();
        copy.try_reserve_exact(self.bytes.len()).ok()?;
        if copy.capacity() != self.bytes.len() {
            return None;
        }
        copy.extend_from_slice(self.bytes);
        Some(VerifiedSpan {
            issuer: self.issuer,
            offset: self.offset,
            last_start: self.last_start,
            bytes: copy,
        })
    }
}

impl ExtentSource {
    /// Chunk count and exact compact JSON length, before admitting any shard.
    pub(crate) fn scan_geometry(file_bytes: u64, chunk_bytes: usize) -> Result<(usize, usize)> {
        if file_bytes == 0 || file_bytes > MAX_FILE || chunk_bytes == 0 || chunk_bytes > MAX_CHUNK {
            return Err(Error::Limit("verified source scan geometry".into()));
        }
        let count = file_bytes.div_ceil(chunk_bytes as u64);
        if count > MAX_CHUNKS as u64 {
            return Err(Error::Limit("verified source scan chunk count".into()));
        }
        // V1 has fixed-width hex digests and unescaped ASCII. Start with
        // one digit per number, then add the extra decimal places.
        const HEADER: usize = r#"{"schema":"","file_bytes":0,"whole_sha256":"","chunks":[]}"#.len()
            + SCHEMA.len()
            + 64;
        const ROW: usize = r#"{"offset":0,"bytes":0,"sha256":""}"#.len() + 64;
        let count = count as usize;
        let stride = chunk_bytes as u64;
        let tail = (file_bytes - 1) % stride + 1;
        let mut bytes = HEADER + file_bytes.ilog10() as usize
            + count * ROW
            + (count - 1) * (1 + chunk_bytes.ilog10() as usize) // commas and full chunks
            + tail.ilog10() as usize;
        // Every offset at or above each power of ten needs one more digit.
        // MAX_FILE bounds the powers; MAX_CHUNKS bounds the byte sum.
        let mut power = 10u64;
        while power < file_bytes {
            bytes += count - power.div_ceil(stride) as usize;
            power *= 10;
        }
        if bytes > MAX_MANIFEST {
            return Err(Error::Limit("verified extent manifest byte cap".into()));
        }
        Ok((count, bytes))
    }

    /// Authenticate independent held shards in bounded, admitted batches.
    /// No issuer is published until the complete original set has verified.
    pub(crate) fn scan_verified_shards(
        shards: Vec<(File, u64, String)>,
        chunk_bytes: usize,
        admission: &TransferAdmission,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Vec<Self>> {
        const SCAN_STACK_BYTES: usize = 1024 * 1024;
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_AUTH_WORKERS);
        let mut pending = shards.into_iter();
        let mut verified = Vec::with_capacity(pending.len());
        while pending.len() != 0 {
            source_not_cancelled(cancelled)?;
            let mut width = workers.min(pending.len());
            // One original HOST reservation before any buffers or worker stacks.
            // Tight admission preserves the sequential path and its exact charge.
            let staging = loop {
                let bytes = pending.as_slice()[..width]
                    .iter()
                    .map(|(_, bytes, _)| (*bytes).min(chunk_bytes as u64))
                    .sum::<u64>();
                let requests = [
                    AllocationRequest {
                        kind: AllocationClass::TransferStaging,
                        bytes,
                    },
                    AllocationRequest {
                        kind: AllocationClass::Scratch,
                        bytes: ((width - 1) * SCAN_STACK_BYTES) as u64,
                    },
                ];
                match admission.arbiter.admit(
                    &admission.resource,
                    admission.owner.clone(),
                    &requests[..if width == 1 { 1 } else { 2 }],
                ) {
                    Err(Error::Resource(_)) if width > 1 => width -= 1,
                    result => break result?,
                }
            };
            let scan = |(file, bytes, sha256): (File, u64, String)| {
                Self::scan_verified(file, bytes, &sha256, chunk_bytes, cancelled)
            };
            if width == 1 {
                verified.push(scan(pending.next().expect("one admitted shard"))?);
            } else {
                std::thread::scope(|scope| -> Result<()> {
                    let mut tasks = Vec::with_capacity(width - 1);
                    for shard in pending.by_ref().take(width - 1) {
                        tasks.push(
                            std::thread::Builder::new()
                                .stack_size(SCAN_STACK_BYTES)
                                .spawn_scoped(scope, move || scan(shard))?,
                        );
                    }
                    let last = scan(pending.next().expect("admitted caller shard"));
                    // Join all workers even if a sibling failed. Preserve input order.
                    let results = tasks
                        .into_iter()
                        .map(|task| {
                            task.join().unwrap_or_else(|_| {
                                Err(Error::State("source scan worker panicked".into()))
                            })
                        })
                        .collect::<Vec<_>>();
                    for result in results.into_iter().chain([last]) {
                        verified.push(result?);
                    }
                    Ok(())
                })?;
            }
            drop(staging);
        }
        Ok(verified)
    }

    /// All chunk hashes come from the same bounded scan whose whole-file
    /// digest matches the independently pinned original. Caller owns staging.
    fn scan_verified(
        file: File,
        expected_bytes: u64,
        expected_sha256: &str,
        chunk_bytes: usize,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Self> {
        let (count, manifest_bytes) = Self::scan_geometry(expected_bytes, chunk_bytes)?;
        let original_stamp = regular_file_stamp(&file)?;
        if !digest_ok(expected_sha256) || original_stamp.bytes != expected_bytes {
            return Err(Error::Malformed(
                "verified source descriptor length/digest".into(),
            ));
        }
        source_not_cancelled(cancelled)?;
        let buffer_bytes = (chunk_bytes as u64).min(expected_bytes) as usize;
        let mut buffer = vec![0u8; buffer_bytes];
        let mut chunks = Vec::with_capacity(count);
        let mut whole = Sha256::new();
        {
            let mut reader = positioned_reader(&file)?;
            let mut offset = 0u64;
            while offset < expected_bytes {
                source_not_cancelled(cancelled)?;
                let bytes = (buffer_bytes as u64).min(expected_bytes - offset) as usize;
                reader.read_exact(&mut buffer[..bytes])?;
                whole.update(&buffer[..bytes]);
                chunks.push(ExtentChunk {
                    offset,
                    bytes,
                    sha256: format!("{:x}", Sha256::digest(&buffer[..bytes])),
                });
                offset += bytes as u64;
            }
        }
        source_not_cancelled(cancelled)?;
        if stamp(&file)? != original_stamp || format!("{:x}", whole.finalize()) != expected_sha256 {
            return Err(Error::Malformed(
                "original source whole-file SHA256 mismatch".into(),
            ));
        }
        let manifest = ExtentManifest {
            schema: SCHEMA.into(),
            file_bytes: expected_bytes,
            whole_sha256: expected_sha256.into(),
            chunks,
        };
        let mut manifest_json = Vec::with_capacity(manifest_bytes);
        serde_json::to_writer(&mut manifest_json, &manifest)
            .map_err(|_| Error::State("verified extent manifest serialization".into()))?;
        debug_assert_eq!(manifest_json.len(), manifest_bytes);
        if manifest_json.len() > MAX_MANIFEST {
            return Err(Error::Limit("verified extent manifest byte cap".into()));
        }
        Ok(Self {
            file: Arc::new(file),
            stamp: original_stamp,
            file_bytes: expected_bytes,
            index_sha256: format!("{:x}", Sha256::digest(&manifest_json)),
            claimed_whole_sha256: manifest.whole_sha256,
            chunks: manifest.chunks,
        })
    }

    /// Manifest trust comes from caller-pinned independent SHA256.
    /// Requested ranges are verified before exposure, not at open time.
    pub fn from_open_file(
        file: File,
        manifest_json: &[u8],
        expected_manifest_sha256: &str,
    ) -> Result<Self> {
        let stamp = regular_file_stamp(&file)?;
        if !digest_ok(expected_manifest_sha256)
            || manifest_json.is_empty()
            || manifest_json.len() > MAX_MANIFEST
            || format!("{:x}", Sha256::digest(manifest_json)) != expected_manifest_sha256
        {
            return Err(Error::Malformed(
                "SSD extent manifest authentication mismatch".into(),
            ));
        }
        let manifest: ExtentManifest = serde_json::from_slice(manifest_json)
            .map_err(|_| Error::Malformed("invalid strict immutable extent index".into()))?;
        if manifest.schema != SCHEMA {
            return Err(Error::Unsupported(
                "immutable source extent manifest version".into(),
            ));
        }
        if !digest_ok(&manifest.whole_sha256)
            || manifest.file_bytes == 0
            || manifest.file_bytes > MAX_FILE
            || manifest.chunks.is_empty()
            || manifest.chunks.len() > MAX_CHUNKS
        {
            return Err(Error::Limit("extent source geometry, SHA or count".into()));
        }
        if file.metadata()?.len() != manifest.file_bytes {
            return Err(Error::Malformed(
                "opened file length differs from pinned extent index".into(),
            ));
        }
        let mut next = 0u64;
        for chunk in &manifest.chunks {
            if chunk.offset != next
                || chunk.bytes == 0
                || chunk.bytes > MAX_CHUNK
                || !digest_ok(&chunk.sha256)
            {
                return Err(Error::Malformed(
                    "noncontiguous or unsafe immutable source extent".into(),
                ));
            }
            next = next
                .checked_add(chunk.bytes as u64)
                .ok_or_else(|| Error::Limit("source extent offset overflow".into()))?;
            if next > manifest.file_bytes {
                return Err(Error::Malformed("source extent exceeds file length".into()));
            }
        }
        if next != manifest.file_bytes {
            return Err(Error::Malformed("source extent index incomplete".into()));
        }
        Ok(Self {
            file: Arc::new(file),
            stamp,
            file_bytes: manifest.file_bytes,
            index_sha256: expected_manifest_sha256.into(),
            claimed_whole_sha256: manifest.whole_sha256,
            chunks: manifest.chunks,
        })
    }
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }
    pub fn index_sha256(&self) -> &str {
        &self.index_sha256
    }
    pub fn claimed_whole_sha256(&self) -> &str {
        &self.claimed_whole_sha256
    }
    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }
    pub(crate) fn cache_stamp_unchanged(&self) -> Result<bool> {
        if cfg!(windows) {
            return Err(Error::Unsupported(
                "NTFS timestamps cannot revalidate a materialized window; reread verified bytes"
                    .into(),
            ));
        }
        Ok(stamp(&self.file)? == self.stamp)
    }

    /// Sorted unique source indices; adjacent chunks coalesce into one
    /// positional read. Stage memory charged before IO and allocation.
    /// Materialize only the source bytes needed by one exact tensor tile.
    /// Never returns a borrowed pointer to a mutable SSD inode. The
    /// returned StagedSlice retains its physical staging lease until Drop.
    /// Original trusted TensorInfo and source binding remain the
    /// higher-level model's responsibility (this is only a byte primitive).
    pub fn read_window(
        &self,
        offset: u64,
        bytes: usize,
        admission: &TransferAdmission,
    ) -> Result<StagedSlice> {
        self.read_window_reusing(offset, bytes, admission, None, None)
    }

    pub(crate) fn read_window_reusing(
        &self,
        offset: u64,
        bytes: usize,
        admission: &TransferAdmission,
        previous: Option<StagedSlice>,
        boundary: Option<&VerifiedSpan<Vec<u8>>>,
    ) -> Result<StagedSlice> {
        self.read_window_bounded::<MAX_READ_CHUNKS>(
            offset,
            bytes,
            MAX_READ,
            admission,
            previous,
            boundary.map(VerifiedSpan::borrowed),
        )
    }

    /// Bulk contiguous transfer, using the same authenticated extents and
    /// actual staging admission. No large ordinary operator/read allowance.
    pub fn read_transfer_window(
        &self,
        offset: u64,
        bytes: usize,
        admission: &TransferAdmission,
    ) -> Result<StagedSlice> {
        self.read_transfer_window_reusing(offset, bytes, admission, None)
    }

    /// The caller can supply uniquely owned staging from the same sealed
    /// source and admission, after its last consumer has physically retired.
    pub(crate) fn read_transfer_window_reusing(
        &self,
        offset: u64,
        bytes: usize,
        admission: &TransferAdmission,
        previous: Option<StagedSlice>,
    ) -> Result<StagedSlice> {
        self.read_transfer_window_with_boundary(offset, bytes, admission, previous, None)
    }

    /// Both allocations are independently owned. The boundary is a borrowed,
    /// still-admitted immutable stage of this same original shard.
    pub(crate) fn read_transfer_window_with_boundary(
        &self,
        offset: u64,
        bytes: usize,
        admission: &TransferAdmission,
        previous: Option<StagedSlice>,
        boundary: Option<&StagedSlice>,
    ) -> Result<StagedSlice> {
        if bytes > MAX_TRANSFER_WINDOW {
            return Err(Error::Limit("SSD bulk transfer window bound".into()));
        }
        self.read_window_bounded::<MAX_TRANSFER_CHUNKS>(
            offset,
            bytes,
            MAX_TRANSFER_READ,
            admission,
            previous,
            boundary.map(|p| p.verified_span(MAX_TRANSFER_READ)),
        )
    }

    fn read_window_bounded<const CHUNKS: usize>(
        &self,
        offset: u64,
        bytes: usize,
        max_read: usize,
        admission: &TransferAdmission,
        previous: Option<StagedSlice>,
        boundary: Option<VerifiedSpan<&[u8]>>,
    ) -> Result<StagedSlice> {
        let end = offset
            .checked_add(bytes as u64)
            .ok_or_else(|| Error::Limit("source tensor window byte offset overflow".into()))?;
        if bytes == 0 || bytes > max_read || end > self.file_bytes {
            return Err(Error::Limit(
                "SSD tensor tile outside source or byte cap".into(),
            ));
        }
        let first = self
            .chunks
            .partition_point(|chunk| chunk.offset <= offset)
            .checked_sub(1)
            .ok_or_else(|| Error::Malformed("source first extent missing".into()))?;
        let last = self
            .chunks
            .partition_point(|chunk| chunk.offset < end)
            .checked_sub(1)
            .ok_or_else(|| Error::Malformed("source last extent missing".into()))?;
        if last < first || last - first + 1 > CHUNKS {
            return Err(Error::Limit(
                "SSD tensor window crosses too many chunks".into(),
            ));
        }
        let selected = last - first + 1;
        let mut indices = [0usize; CHUNKS];
        for (index, slot) in indices[..selected].iter_mut().enumerate() {
            *slot = first + index;
        }
        let stage = self.read_verified_bounded(
            &indices[..selected],
            max_read,
            CHUNKS,
            admission,
            previous,
            boundary,
        )?;
        let start = usize::try_from(offset - self.chunks[first].offset)
            .map_err(|_| Error::Limit("source local tile offset overflow".into()))?;
        let tail = start
            .checked_add(bytes)
            .ok_or_else(|| Error::Limit("source tile length overflow".into()))?;
        if tail > stage.len() {
            return Err(Error::State("source tile staging range incomplete".into()));
        }
        Ok(StagedSlice {
            stage,
            range: start..tail,
            source_offset: offset,
            issuer: Arc::downgrade(&self.file),
        })
    }

    pub fn read_verified(
        &self,
        indices: &[usize],
        admission: &TransferAdmission,
    ) -> Result<StagedExtents> {
        self.read_verified_bounded(indices, MAX_READ, MAX_READ_CHUNKS, admission, None, None)
    }

    fn read_verified_bounded(
        &self,
        indices: &[usize],
        max_read: usize,
        max_chunks: usize,
        admission: &TransferAdmission,
        previous: Option<StagedSlice>,
        boundary: Option<VerifiedSpan<&[u8]>>,
    ) -> Result<StagedExtents> {
        if indices.is_empty()
            || indices.len() > max_chunks
            || indices.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(Error::Limit(
                "SSD request indices not strictly increasing or unbounded".into(),
            ));
        }
        let mut count = 0usize;
        for index in indices {
            let chunk = self
                .chunks
                .get(*index)
                .ok_or_else(|| Error::Malformed("unknown source extent index".into()))?;
            count = count
                .checked_add(chunk.bytes)
                .ok_or_else(|| Error::Limit("SSD staged bytes overflow".into()))?;
            if count > max_read {
                return Err(Error::Limit(
                    "SSD staged read exceeds bounded capacity".into(),
                ));
            }
        }
        if self.file.metadata()?.len() != self.file_bytes {
            return Err(Error::Malformed(
                "SSD source descriptor size mutated".into(),
            ));
        }

        // Reuse one unique, fully charged allocation. A smaller final read
        // keeps the original charge; an insufficient buffer is dropped before
        // admitting a new allocation. Never expose capacity as verified bytes.
        let (mut stage, mut reused) = match previous {
            Some(StagedSlice {
                mut stage, issuer, ..
            }) if stage.bytes.capacity() >= count && stage.offsets.capacity() >= indices.len() => {
                // Adjacent tensor windows can intersect one rounded extent.
                // Only reuse the actual immutable bytes, and only while the
                // original descriptor stamp still agrees. Windows must reread.
                let reused = if !cfg!(windows)
                    && issuer.as_ptr() == Arc::as_ptr(&self.file)
                    && stage.offsets.last().is_some_and(|(i, _)| *i == indices[0])
                    && self.cache_stamp_unchanged()?
                {
                    let range = stage.offsets.last().unwrap().1.clone();
                    stage.bytes.copy_within(range, 0);
                    1
                } else {
                    0
                };
                stage.bytes.resize(count, 0);
                stage.offsets.clear();
                (stage, reused)
            }
            other => {
                drop(other);
                let offset_bytes = indices
                    .len()
                    .checked_mul(std::mem::size_of::<(usize, Range<usize>)>())
                    .ok_or_else(|| Error::Limit("SSD staged offset metadata overflow".into()))?;
                let charged_bytes = count
                    .checked_add(offset_bytes)
                    .ok_or_else(|| Error::Limit("SSD staging total charge overflow".into()))?;
                let lease = admission.arbiter.admit(
                    &admission.resource,
                    admission.owner.clone(),
                    &[AllocationRequest {
                        kind: AllocationClass::TransferStaging,
                        bytes: charged_bytes as u64,
                    }],
                )?;
                let bytes = vec![0u8; count];
                let offsets = Vec::with_capacity(indices.len());
                if bytes.capacity() != count || offsets.capacity() != indices.len() {
                    return Err(Error::State(
                        "SSD staging allocator capacity changed".into(),
                    ));
                }
                (
                    StagedExtents {
                        bytes,
                        offsets,
                        charged_bytes,
                        _lease: lease,
                    },
                    0,
                )
            }
        };

        // A cached span or live adjacent transfer can lend its last complete
        // extent. The destination still owns and pays for the entire read.
        let first = &self.chunks[indices[0]];
        if reused == 0
            && !cfg!(windows)
            && let Some(span) = boundary
            && span.issuer.as_ptr() == Arc::as_ptr(&self.file)
            && span.offset + span.last_start as u64 == first.offset
            && span.bytes.len() - span.last_start == first.bytes
            && self.cache_stamp_unchanged()?
        {
            stage.bytes[..first.bytes].copy_from_slice(&span.bytes[span.last_start..]);
            reused = 1;
        }
        let mut offset = 0usize;
        for index in indices {
            let expected = &self.chunks[*index];
            let end = offset + expected.bytes;
            stage.offsets.push((*index, offset..end));
            offset = end;
        }
        let mut reader = positioned_reader(&self.file)?;
        let mut start = reused;
        while start < indices.len() {
            let mut end = start + 1;
            while end < indices.len() && indices[end] == indices[end - 1] + 1 {
                end += 1;
            }
            let range = stage.offsets[start].1.start..stage.offsets[end - 1].1.end;
            reader.seek(SeekFrom::Start(self.chunks[indices[start]].offset))?;
            reader.read_exact(&mut stage.bytes[range])?;
            start = end;
        }
        self.verify_staged(&stage.bytes, &stage.offsets[reused..], admission)?;
        if reused != 0 && !self.cache_stamp_unchanged()? {
            return Err(Error::Malformed(
                "SSD source changed during extent reuse".into(),
            ));
        }
        Ok(stage)
    }

    fn verify_ranges(&self, bytes: &[u8], ranges: &[(usize, Range<usize>)]) -> Result<()> {
        for (index, range) in ranges {
            let observed = format!("{:x}", Sha256::digest(&bytes[range.clone()]));
            if observed != self.chunks[*index].sha256 {
                return Err(Error::Malformed(
                    "SSD read changed expected source bytes".into(),
                ));
            }
        }
        Ok(())
    }

    /// Independent extent digests can share the already-admitted immutable bytes.
    /// Small reads and tight host budgets retain the serial path.
    fn verify_staged(
        &self,
        bytes: &[u8],
        ranges: &[(usize, Range<usize>)],
        admission: &TransferAdmission,
    ) -> Result<()> {
        const MIN_WORK_BYTES: usize = 1024 * 1024;
        let limit = ranges.len().min(bytes.len() / MIN_WORK_BYTES);
        source_workers(
            admission,
            limit,
            0,
            |_| Ok(()),
            |worker, width| {
                let boundary = |i| ranges.len() * i / width;
                self.verify_ranges(bytes, &ranges[boundary(worker)..boundary(worker + 1)])
            },
        )
    }
}

/// Split independent authenticated reads or digests. The caller owns lane
/// zero. Admit extra stacks and private buffers before probing live windows;
/// actual staging leases still belong to the individual reads.
pub(crate) fn source_workers(
    admission: &TransferAdmission,
    limit: usize,
    scratch: usize,
    probe: impl Fn(usize) -> Result<()>,
    work: impl Fn(usize, usize) -> Result<()> + Sync,
) -> Result<()> {
    const STACK_BYTES: usize = 1024 * 1024;
    if limit < 2 {
        return work(0, 1);
    }
    let mut width = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(MAX_AUTH_WORKERS)
        .min(limit);
    let _lease = loop {
        if width == 1 {
            return work(0, 1);
        }
        let bytes = STACK_BYTES
            .checked_add(scratch)
            .and_then(|n| n.checked_mul(width - 1))
            .ok_or_else(|| Error::Limit("source worker scratch".into()))?;
        let lease = admission.arbiter.admit(
            &admission.resource,
            admission.owner.clone(),
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: bytes as u64,
            }],
        );
        match lease.and_then(|lease| probe(width).map(|()| lease)) {
            Err(Error::Resource(_) | Error::Limit(_)) => width -= 1,
            result => break result?,
        }
    };
    let work = &work;
    std::thread::scope(|scope| {
        let mut tasks = Vec::with_capacity(width - 1);
        for worker in 1..width {
            tasks.push(
                std::thread::Builder::new()
                    .stack_size(STACK_BYTES)
                    .spawn_scoped(scope, move || work(worker, width))?,
            );
        }
        let mut result = work(0, width);
        for task in tasks {
            let checked = task.join().unwrap_or_else(|_| {
                Err(Error::State("source verification worker panicked".into()))
            });
            result = result.and(checked);
        }
        result
    })
}

pub(crate) fn source_not_cancelled(cancelled: Option<&AtomicBool>) -> Result<()> {
    if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(Error::State("source window operation cancelled".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Cache bookkeeping only: no descriptor can accept this boundary.
    impl<'a> VerifiedSpan<&'a [u8]> {
        pub(crate) fn detached(offset: u64, bytes: &'a [u8]) -> Self {
            Self {
                issuer: Weak::new(),
                offset,
                last_start: 0,
                bytes,
            }
        }
    }

    #[test]
    fn scan_rejects_one_byte_over_the_manifest_cap_without_a_new_chunk() {
        // A nine-byte tail fills the index exactly. Ten adds one JSON digit.
        let bytes = 158_729 * 23 + 9;
        assert_eq!(
            ExtentSource::scan_geometry(bytes, 23).unwrap(),
            (158_730, MAX_MANIFEST)
        );
        assert!(matches!(
            ExtentSource::scan_geometry(bytes + 1, 23),
            Err(Error::Limit(reason)) if reason == "verified extent manifest byte cap"
        ));
    }
}
