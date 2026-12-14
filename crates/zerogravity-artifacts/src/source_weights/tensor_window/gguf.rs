//! One role-bound split family from a single immutable snapshot manifest.
use super::*;
use crate::artifact::ArtifactInfo;
use crate::cache::{FileRole, SnapshotDescriptorLease};
use zerogravity_core::encoding::ScalarDType;

impl SnapshotDescriptorLease {
    /// Pin the complete set of GGUF weights, not a subset chosen by filename.
    /// Only opening this plan authenticates payloads and issues a source.
    pub fn prepare_split_gguf_windows(
        &self,
        limits: WindowOpenLimits,
        admission: &TransferAdmission,
    ) -> Result<VerifiedWindowPlan> {
        let manifest = self.manifest();
        let layout = manifest.source_layout();
        let count = layout.weights;
        if !(2..=64).contains(&count) || layout.gguf != count {
            return Err(Error::Unsupported(
                "expected one split GGUF weight family".into(),
            ));
        }

        // Manifest paths are sorted; five-digit ordinals sort numerically.
        let entries: Vec<_> = manifest
            .entries()
            .iter()
            .filter(|e| e.role() == FileRole::Weights)
            .collect();
        let prefix = entries[0]
            .path()
            .strip_suffix(&format!("-00001-of-{count:05}.gguf"))
            .filter(|s| !s.is_empty() && !s.ends_with('/'))
            .ok_or_else(|| {
                Error::Malformed("missing first GGUF part or mismatched count".into())
            })?;
        for (i, entry) in entries.iter().enumerate() {
            if entry.path() != format!("{prefix}-{:05}-of-{count:05}.gguf", i + 1) {
                return Err(Error::Malformed("incomplete or mixed GGUF family".into()));
            }
        }

        let carried = entries
            .iter()
            .map(|entry| {
                (entry.path().len() + entry.digest().len() + size_of::<WindowInput>()) as u64
            })
            .sum();
        let (source_bytes, metadata_baseline, metadata) = limits.admit(
            entries.iter().map(|entry| entry.bytes()),
            carried,
            0,
            admission,
        )?;
        // This digest already commits to revision, ordered paths, roles,
        // byte counts and whole-file hashes. Never synthesize a HF index.
        let index_sha256 = self.manifest_sha256.clone();
        let mut bundle = Sha256::new();
        bundle.update(b"zerogravity.gguf.split.v1\0");
        bundle.update(index_sha256.as_bytes());
        let mut shards = Vec::with_capacity(count);
        for entry in entries {
            shards.push(WindowInput {
                basename: entry.path().rsplit('/').next().unwrap().to_owned(),
                file: self.file(entry.path())?.try_clone()?,
                bytes: entry.bytes(),
                sha256: entry.digest().to_owned(),
            });
        }
        Ok(VerifiedWindowPlan {
            directory: Directory::SplitGguf(Family::default()),
            index_sha256,
            bundle_sha256: format!("{:x}", bundle.finalize()),
            shards,
            limits,
            metadata_baseline,
            source_bytes,
            admission: admission.clone(),
            reuse_windows: cfg!(unix),
            metadata,
        })
    }
}

#[derive(Default)]
pub(super) struct Family {
    architecture: Option<String>,
    total: usize,
}

impl Family {
    pub(super) fn accept(
        &mut self,
        info: &ArtifactInfo,
        ordinal: usize,
        count: usize,
        max_tensors: usize,
    ) -> Result<()> {
        let part = info
            .gguf_split
            .ok_or_else(|| Error::Malformed("missing GGUF split header".into()))?;
        if part.ordinal as usize != ordinal
            || part.count as usize != count
            || part.total_tensors > max_tensors
        {
            return Err(Error::Malformed(
                "GGUF split header differs from family".into(),
            ));
        }
        if ordinal == 0 {
            let architecture = info
                .architecture
                .as_deref()
                .filter(|a| !a.is_empty() && a.len() <= 256)
                .ok_or_else(|| {
                    Error::Malformed("missing or invalid GGUF split architecture".into())
                })?;
            self.architecture = Some(architecture.to_owned());
            self.total = part.total_tensors;
        } else if part.total_tensors != self.total
            || (info.architecture.is_some() && info.architecture != self.architecture)
        {
            return Err(Error::Malformed("inconsistent GGUF split directory".into()));
        }
        if info.tensors.iter().any(|t| t.byte_len == 0) {
            return Err(Error::Malformed("empty split GGUF tensor".into()));
        }
        Ok(())
    }

    pub(super) fn finish(self, tensors: usize) -> Result<String> {
        self.architecture
            .filter(|_| tensors == self.total)
            .ok_or_else(|| Error::Malformed("incomplete GGUF split tensor set".into()))
    }
}

impl VerifiedWindowPlan {
    /// A model may declare one rank-two GGUF lookup with an optional scalar.
    /// Ordinary opens still refuse every external scale. No projection,
    /// expert or input-scale binding follows from this declaration.
    pub fn open_with_gguf_lookup(
        self,
        weight: &str,
        cancelled: &AtomicBool,
    ) -> Result<VerifiedTensorSource> {
        if !matches!(self.directory, Directory::SplitGguf(_)) {
            return Err(Error::Unsupported("expected split GGUF lookup".into()));
        }
        self.open_inner(Some(cancelled), Some(weight))
    }
}

/// Both members of the pair belong to the same closed, verified directory.
/// Keep the immutable scalar, never a view of the backing inode.
pub(super) struct LookupScale {
    pub(super) weight: Arc<TensorLocation>,
    companion: Arc<TensorLocation>,
    pub(super) value: f32,
}

impl LookupScale {
    pub(super) fn contains(&self, name: &str) -> bool {
        name == self.weight.info.name || name == self.companion.info.name
    }
}

pub(super) fn bind_lookup_scale(
    tensors: &BTreeMap<String, Arc<TensorLocation>>,
    shards: &[WindowShard],
    admission: &TransferAdmission,
    name: Option<&str>,
) -> Result<Option<LookupScale>> {
    let mut scaled = tensors.values().filter(|t| t.info.uses_gguf_scaling());
    let Some(name) = name else {
        if scaled.next().is_some() {
            return Err(Error::Unsupported("undeclared split GGUF scale".into()));
        }
        return Ok(None);
    };
    let weight = tensors
        .get(name)
        .filter(|t| t.info.shape.len() == 2)
        .ok_or_else(|| Error::Malformed("missing or invalid GGUF lookup table".into()))?;
    let stem = name
        .strip_suffix(".weight")
        .filter(|s| !s.is_empty())
        .ok_or_else(|| Error::Malformed("expected GGUF lookup weight".into()))?;
    let key = format!("{stem}.scale");
    let fp8 = weight.info.kind == StoredTensorEncoding::F8E4M3;
    for t in scaled {
        if t.info.name != key && !(fp8 && Arc::ptr_eq(t, weight)) {
            return Err(Error::Unsupported(format!(
                "unsupported split GGUF scaling: {}",
                t.info.name
            )));
        }
    }
    let Some(companion) = tensors.get(&key) else {
        if fp8 {
            return Err(Error::Malformed("missing F8_E4M3 lookup scale".into()));
        }
        return Ok(None);
    };
    let info = &companion.info;
    if info.shape != [1] || info.kind != StoredTensorEncoding::Scalar(ScalarDType::F32) {
        return Err(Error::Malformed("GGUF lookup scale must be one F32".into()));
    }
    let window = shards[companion.shard]
        .source
        .read_window(info.byte_offset, 4, admission)?;
    let value = f32::from_le_bytes(window.as_slice().try_into().expect("one F32"));
    if !value.is_finite() {
        return Err(Error::Malformed("nonfinite GGUF lookup scale".into()));
    }
    Ok(Some(LookupScale {
        weight: weight.clone(),
        companion: companion.clone(),
        value,
    }))
}
