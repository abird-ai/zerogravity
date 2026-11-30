//! Inert observations of committed checkpoint envelopes, never restore permits.
//! Codec/profile interpretation, source identity generation and numerical state
//! validation belong to the model/codec owner, not this dependency-neutral schema.
//! These DTOs contain neither checkpoint payloads nor paths or live authority.

/// Exact supported codec and held source/geometry/numerical/state-layout identity.
/// Descriptive data, never authority to import or publish state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct CommittedCheckpointCompatibility {
    pub format_version: u32,
    pub numerical_profile: String,
    pub model_state_identity: [u8; 32],
}

/// Source envelope and SHA256 integrity observed on one held file descriptor.
/// Inspection does not establish finite-state or numerical fingerprint validity,
/// grant restore, or retain any session state. Restore validates the complete
/// state independently before its original authority publishes a replacement.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct CommittedCheckpointMetadata {
    pub compatibility: CommittedCheckpointCompatibility,
    pub position: u64,
    pub state_bytes: u64,
    /// Serialized body, excluding the 32-byte SHA256 trailer.
    pub payload_bytes: u64,
    pub file_bytes: u64,
    pub layer_count: u32,
}
