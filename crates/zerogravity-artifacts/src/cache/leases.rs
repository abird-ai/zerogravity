use super::{FileRole, Manifest, ManifestEntry, TransferAdmission};
use crate::SourceWeights;
use crate::artifact::{Artifact, copy_verified_file};
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

/// Pins exact opened, read-only object descriptors and their verified manifest.
/// Ref replacement cannot retarget these handles. Source and verified-copy
/// methods keep the original pin and never use the shared handle's cursor.
/// On POSIX, dup/try_clone and inherited child descriptors retain the shared
/// open-description lock until final close. Protected v2 maintenance observes
/// those pins; legacy roots and the Windows cache do not support reclamation.
#[derive(Debug)]
pub struct SnapshotLease {
    pub(crate) manifest_sha256: String,
    pub(crate) manifest: Manifest,
    pub(crate) files: BTreeMap<String, File>,
}

/// Pins the digest-authenticated snapshot manifest and exact read-only file
/// descriptors without claiming payload-digest verification. Consumers must
/// authenticate every payload they use from these same descriptors before the
/// bytes gain source/model authority. This avoids an otherwise redundant full
/// cache hash when a downstream source loader already performs that exact
/// authentication.
#[derive(Debug)]
pub struct SnapshotDescriptorLease {
    pub(crate) manifest_sha256: String,
    pub(crate) manifest: Manifest,
    pub(crate) files: BTreeMap<String, File>,
}

impl SnapshotDescriptorLease {
    /// Canonical digest checked when opening this manifest, not an upstream trust grant.
    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    pub fn file(&self, logical_path: &str) -> Result<&File> {
        self.files
            .get(logical_path)
            .ok_or_else(|| Error::Malformed("file is absent from snapshot".into()))
    }
}

impl SnapshotLease {
    /// Canonical digest checked when opening this manifest, not an upstream trust grant.
    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    pub fn file(&self, logical_path: &str) -> Result<&File> {
        self.files
            .get(logical_path)
            .ok_or_else(|| Error::Malformed("file is absent from snapshot".into()))
    }

    pub fn entry(&self, logical_path: &str) -> Result<&ManifestEntry> {
        let entries = self.manifest.entries();
        let index = entries
            .binary_search_by(|entry| entry.path().cmp(logical_path))
            .map_err(|_| Error::Malformed("file is absent from snapshot manifest".into()))?;
        Ok(&entries[index])
    }

    /// Retain this lease while hashing and reparsing the actual owned source
    /// copy from its original opened descriptor. The logical filename supplies
    /// the checked format hint; a digest-named blob path is never reopened.
    pub fn source_weights(
        &self,
        logical_path: &str,
        admission: &TransferAdmission,
    ) -> Result<SourceWeights> {
        let entry = self.entry(logical_path)?;
        if entry.role() != FileRole::Weights {
            return Err(Error::Unsupported(
                "cache source must be a weights entry".into(),
            ));
        }
        let parsed = Artifact::from_file(
            self.file(logical_path)?.try_clone()?,
            Path::new(logical_path),
        )?;
        SourceWeights::from_verified_artifact(parsed, entry.bytes(), entry.digest(), admission)
    }

    /// Complete single-file source from the same manifest-bound descriptor.
    pub fn single_safetensors(
        &self,
        logical_path: &str,
        maximum: u64,
        admission: &TransferAdmission,
    ) -> Result<SourceWeights> {
        let entry = self.entry(logical_path)?;
        if entry.role() != FileRole::Weights {
            return Err(Error::Unsupported(
                "cache source must be a weights entry".into(),
            ));
        }
        if entry.bytes() > maximum {
            return Err(Error::Limit("single source exceeds byte budget".into()));
        }
        if Path::new(logical_path).extension().and_then(|s| s.to_str()) != Some("safetensors") {
            return Err(Error::Unsupported(
                "single source requires Safetensors".into(),
            ));
        }
        SourceWeights::from_verified_single_safetensors(
            self.file(logical_path)?,
            entry.bytes(),
            entry.digest(),
            maximum,
            admission,
        )
    }

    /// Bounded config/tokenizer/control copy verified against the manifest
    /// after copying, before a caller's existing parser sees any bytes.
    pub fn read_verified(&self, logical_path: &str, maximum: u64) -> Result<Vec<u8>> {
        let entry = self.entry(logical_path)?;
        copy_verified_file(
            self.file(logical_path)?,
            entry.bytes(),
            entry.digest(),
            maximum,
        )
    }
}
