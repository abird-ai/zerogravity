//! Portable preparation observations; never a physical owner or replay authority.
use super::OperationId;
use crate::{
    authoring::StoreId,
    client::{RegionReference, RegionSnapshot},
};
use serde::{Deserialize, Serialize};

#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
mod records;
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
pub(crate) use records::PreparationRecord;
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
pub use records::PreparationState;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PreparationRef {
    pub store_id: StoreId,
    pub id: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PreparationFailure {
    Cancelled,
    PreparationFailed,
    PublicationFailed,
    ManagementUnavailable,
    Panicked,
}
/// Historical success preserves its old reference. CompletionUnknown never
/// establishes retirement or authorizes a replay.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PreparationStatus {
    Accepted,
    Started,
    Succeeded(RegionSnapshot),
    Failed(PreparationFailure),
    Interrupted,
    CompletionUnknown,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PreparationSnapshot {
    pub reference: PreparationRef,
    pub state: PreparationStatus,
    pub current_operation: Option<OperationId>,
    pub current_region: Option<RegionReference>,
}
