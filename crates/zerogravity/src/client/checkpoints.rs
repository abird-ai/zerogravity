//! Bounded observations of original checkpoint envelopes, never restore permits.
use super::Client;
use crate::service::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;
use zerogravity_core::resource_arbiter::TransferAdmission;
use zerogravity_model_qwen35::{CommittedCheckpointMetadata, LoadedQwenModel};

/// Exact Service-scoped metadata observation. No file or source authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CheckpointRef {
    pub service_id: u64,
    pub id: u64,
}

/// Immutable facts from one native source/envelope/integrity inspection.
/// The file may subsequently change. Restore must independently validate its
/// current bytes, numerical state and admission before publishing a root.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CheckpointSnapshot {
    pub reference: CheckpointRef,
    pub metadata: CommittedCheckpointMetadata,
}

/// Cold inspection over the existing model codec and bounded authoring collection.
pub struct Checkpoints<'a> {
    client: &'a Client,
}
impl Client {
    pub fn checkpoints(&self) -> Checkpoints<'_> {
        Checkpoints { client: self }
    }
}
impl Checkpoints<'_> {
    /// Inspect a trusted local CPU checkpoint and retain only its immutable facts.
    /// Reads the complete integrity stream with original admitted fixed scratch;
    /// neither neural state nor file/source owners are retained by this reference.
    pub fn import_cpu(
        &self,
        model: &LoadedQwenModel,
        path: &Path,
        host: &TransferAdmission,
    ) -> Result<CheckpointSnapshot> {
        self.client.shared.require_open()?;
        let metadata = model.inspect_committed_checkpoint(path, host)?;
        self.client.shared.authoring.insert_checkpoint(metadata)
    }

    pub fn get(&self, reference: CheckpointRef) -> Result<CheckpointSnapshot> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.checkpoint(reference)
    }

    /// Bounded observations in issue order. Does not reopen or restore files.
    pub fn list(&self) -> Result<Vec<CheckpointSnapshot>> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.checkpoints()
    }

    pub fn forget(&self, reference: CheckpointRef) -> Result<()> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.remove_checkpoint(reference)
    }

    /// Compare an observed envelope with an actual held native source's codec,
    /// numerical profile and state layout. Advisory only: current file bytes,
    /// numerical validity and resource admission remain original restore checks.
    pub fn compatible_cpu(
        &self,
        reference: CheckpointRef,
        model: &LoadedQwenModel,
    ) -> Result<bool> {
        let observed = self.get(reference)?;
        let current = model.committed_checkpoint_compatibility()?;
        self.client.shared.require_open()?;
        Ok(observed.metadata.compatibility == current)
    }
}
