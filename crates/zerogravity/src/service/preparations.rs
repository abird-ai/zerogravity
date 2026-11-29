//! Durable facts for one CPU preparation attempt; never a physical owner.
use super::{OperationId, Result};
use crate::{
    authoring::{MappingRecipe, RevisionRef, StoreId},
    client::{RegionReference, RegionSnapshot},
    runtime::text::ServiceError,
};
use serde::{Deserialize, Serialize};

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
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PreparationState {
    Accepted,
    Started,
    Succeeded(RegionSnapshot),
    Failed(PreparationFailure),
    Interrupted,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PreparationRecord {
    pub reference: PreparationRef,
    pub operation: OperationId,
    pub submitted: RevisionRef,
    pub recipe: MappingRecipe,
    pub state: PreparationState,
}
impl PreparationRecord {
    pub(crate) fn validate(&self) -> Result<()> {
        self.recipe.validate()?;
        let mut valid = self.reference.store_id != [0; 16]
            && self.reference.id != 0
            && self.operation.service_id() != 0
            && self.operation.sequence() != 0
            && self.submitted.service_id == self.operation.service_id()
            && self.submitted.id != 0
            && self.recipe.selected
                == zerogravity_core::provider::RegionExecutionProvider::selected(
                    &zerogravity_cpu::region::CpuRmsProvider,
                );
        if let PreparationState::Succeeded(region) = &self.state {
            valid &= region.reference.service_id == self.operation.service_id()
                && region.reference.preparation_id != 0
                && region.reference.revision == self.submitted
                && region.model.service_id == self.operation.service_id()
                && region.model.id != 0
                && region.nodes == self.recipe.nodes
                && region.selected == self.recipe.selected
                && region.width != 0
                && !region.supported_rows.is_empty();
        }
        if valid {
            Ok(())
        } else {
            Err(ServiceError::new(
                409,
                "invalid_preparation_record",
                "durable preparation identity is inconsistent",
            )
            .into())
        }
    }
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
