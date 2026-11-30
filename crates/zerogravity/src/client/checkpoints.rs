//! Bounded observations of original checkpoint envelopes, never restore permits.
//! Metadata is available independently of any model, CPU codec or local API.
use serde::{Deserialize, Serialize};
pub use zerogravity_core::checkpoint::{
    CommittedCheckpointCompatibility, CommittedCheckpointMetadata,
};

#[cfg(all(
    feature = "cpu",
    feature = "model-qwen35",
    feature = "state-checkpoint"
))]
mod local;
#[cfg(all(
    feature = "cpu",
    feature = "model-qwen35",
    feature = "state-checkpoint"
))]
pub use local::Checkpoints;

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

#[cfg(test)]
mod tests;
