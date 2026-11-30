//! Portable partial-region observations; never source or execution authority.
use crate::authoring::RevisionRef;
use serde::{Deserialize, Serialize};
use std::ops::{Range, RangeInclusive};
use zerogravity_core::provider::SelectedMode;

/// Exact live preparation. A reference alone grants no source or execution access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RegionReference {
    pub service_id: u64,
    pub preparation_id: u64,
    pub revision: RevisionRef,
}

/// Partial preparation facts; no tensor values, source paths or complete route.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RegionSnapshot {
    pub reference: RegionReference,
    pub model: RevisionRef,
    pub nodes: Range<usize>,
    pub selected: SelectedMode,
    pub width: usize,
    pub supported_rows: RangeInclusive<usize>,
    /// Conservative per-execution host admission bounds, not resident allocations.
    pub max_host_output_bytes: usize,
    pub max_host_scratch_bytes: usize,
}
