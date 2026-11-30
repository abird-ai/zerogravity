//! Portable transfer state metadata; native publication remains acquisition-bound.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DownloadStatus {
    Running,
    PauseRequested,
    Paused,
    Durable,
    DurabilityUnknown,
    Cancelled,
    Failed,
}
impl DownloadStatus {
    pub fn terminal(self) -> bool {
        matches!(
            self,
            Self::Durable | Self::DurabilityUnknown | Self::Cancelled | Self::Failed
        )
    }
}

/// Original transaction phase, portable without acquisition execution support.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DownloadPhase {
    Resolving,
    Planning,
    Transferring,
    Verifying,
    Publishing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DownloadCommand {
    Pause,
    Resume,
    Cancel,
}
