//! One role-bound split family from a single immutable snapshot manifest.
use super::*;
use crate::artifact::ArtifactInfo;
use crate::cache::{FileRole, SnapshotDescriptorLease};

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
        if info.tensors.iter().any(TensorInfo::uses_gguf_scaling) {
            return Err(Error::Unsupported(
                "split GGUF windows do not bind external scales".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn finish(self, tensors: usize) -> Result<String> {
        self.architecture
            .filter(|_| tensors == self.total)
            .ok_or_else(|| Error::Malformed("incomplete GGUF split tensor set".into()))
    }
}
