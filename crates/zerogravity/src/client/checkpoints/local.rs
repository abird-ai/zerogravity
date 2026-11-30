//! Cold local inspection over the original model codec and authoring collection.
//! This entire API requires the original CPU/model/checkpoint feature intersection.
use super::{CheckpointRef, CheckpointSnapshot};
use crate::{client::Client, service::Result};
use std::path::Path;
use zerogravity_core::resource_arbiter::TransferAdmission;
use zerogravity_model_qwen35::LoadedQwenModel;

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
