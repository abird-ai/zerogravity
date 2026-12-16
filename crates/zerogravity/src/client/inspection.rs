//! Bounded metadata from retained original recordings; no source reader or executable.
use crate::authoring::RevisionRef;
use serde::{Deserialize, Serialize};
use std::ops::Range;
use zerogravity_core::{
    accelerator::program::{
        MatrixAxes, SourceOperatorKind, SourceRowSelection, SourceStateAccess, StandaloneExpProfile,
    },
    encoding::StoredTensorEncoding,
    numerics::{ActivationPrecision, NumericalContract, NumericalProfile},
    semantic::{
        InvocationPorts, RegionPort, RegionStatePort, StateEffect, StateVersion, ValueId,
        ValueShape,
    },
};

pub const MAX_PROGRAM_PAGE: usize = 64;
pub const MAX_PROGRAM_PORTS: usize = 256;
pub const MAX_PROGRAM_OPERANDS: usize = 256;
pub const MAX_PROGRAM_METADATA_BYTES: usize = 256 * 1024;
pub const MAX_PROGRAM_NAME_BYTES: usize = 4096;
pub const MAX_PROGRAM_PARAMETER_RANK: usize = 8;

/// Exclusive original node/flattened-boundary index. Reuse with the same revision
/// and query kind; these indices are observations, never source authority.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProgramQuery {
    pub after: Option<usize>,
    pub limit: usize,
}
impl Default for ProgramQuery {
    fn default() -> Self {
        Self {
            after: None,
            limit: MAX_PROGRAM_PAGE,
        }
    }
}
impl ProgramQuery {
    pub const MAX_PAGE: usize = MAX_PROGRAM_PAGE;
}

/// Scalar geometry and original topology only. Equality grants no binding rights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProgramPage {
    pub revision: RevisionRef,
    pub node_count: usize,
    pub value_count: usize,
    /// Nodes before this boundary execute even when logits are not requested.
    pub state_node_count: usize,
    pub numerical_profile: NumericalProfile,
    pub standalone_exp_profile: Option<StandaloneExpProfile>,
    pub nodes: Vec<ProgramNode>,
    pub next_after: Option<usize>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProgramNode {
    pub index: usize,
    pub name: String,
    /// Ordered operands, retaining duplicates and their original SSA identity.
    pub inputs: Vec<ProgramPort>,
    pub outputs: Vec<ProgramPort>,
    pub state_effect: Option<StateEffect>,
    pub operation: ProgramOperation,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProgramPort {
    pub value: ValueId,
    pub shape: ValueShape,
    pub precision: ActivationPrecision,
}
/// Complete supported template semantics. Other recordings retain their topology
/// and operation kind while explicitly reporting unavailable detailed metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ProgramOperation {
    SourceTemplate {
        operator: SourceOperatorKind,
        numerical_contract: NumericalContract,
        rows: SourceRowSelection,
        vocabulary: usize,
        max_rows: usize,
        source_matches_program: bool,
        matrices: Vec<ProgramMatrix>,
        parameters: Vec<ProgramParameter>,
        state_access: SourceStateAccess,
        state_read: Option<StateVersion>,
        /// None means this operator has no supported closed-region input/effect
        /// contract. Inspection itself never grants region/provider eligibility.
        invocation_ports: Option<InvocationPorts>,
        /// Original producer sites; values are not captured or retained here.
        producer_observation_ports: bool,
    },
    Other {
        operation: ProgramOperationKind,
        details_available: bool,
        /// An explicit state read retained by this operation, when represented.
        state_read: Option<StateVersion>,
    },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ProgramOperationKind {
    SourceOperator,
    TextMoe,
    TextElementwise,
    TextRotary,
    TextWindowQk,
    TypedBulkF32Input,
    TypedBulkF32Matmul,
    TypedEmbed,
    TypedProject,
    TypedSourceStateRead,
    TypedSourceStateWrite,
    TypedTorchGdn,
    TypedTorchFullConvolution,
    TypedTorchAttention,
    TypedCausalConvSilu,
    TypedZeroCenteredRms,
    Embed,
    Project,
    GgufScaledProject,
    View,
    Contiguous,
    Rms,
    Silu,
    Add,
    SigmoidGate,
    Conv,
    Coefficients,
    Recurrent,
    KvPrefixGuard,
    Rope,
    AppendKv,
    AttentionQk,
    AttentionSoftmax,
    AttentionValue,
    CheckFinite,
    Observe,
    ObserveState,
}
/// Original logical tensor key, never a filesystem path or learned payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProgramMatrix {
    pub ordinal: usize,
    pub name: String,
    pub source_matches_program: bool,
    pub encoding: StoredTensorEncoding,
    pub axes: MatrixAxes,
    pub columns: usize,
    pub rows: usize,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProgramParameter {
    pub ordinal: usize,
    pub name: String,
    pub source_matches_program: bool,
    pub encoding: StoredTensorEncoding,
    pub shape: Vec<u64>,
    pub bytes: usize,
}

/// A page of the exact canonical ClosedRegion boundary, flattened in the order:
/// inputs, outputs, state inputs, state outputs, producer observations.
/// Canonical region derivation is cold work proportional to the original plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProgramRegionInspection {
    /// Exact model or mapping revision requested.
    pub revision: RevisionRef,
    pub model: RevisionRef,
    pub nodes: Range<usize>,
    pub input_count: usize,
    pub output_count: usize,
    pub state_input_count: usize,
    pub state_output_count: usize,
    pub observation_count: usize,
    pub invocation_ports: InvocationPorts,
    pub max_rows: usize,
    pub numerical_profile: NumericalProfile,
    pub standalone_exp_profile: Option<StandaloneExpProfile>,
    pub ports: Vec<RegionPortView>,
    pub next_after: Option<usize>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum RegionPortView {
    Input(RegionPort),
    Output(RegionPort),
    StateInput(RegionStatePort),
    StateOutput(RegionStatePort),
    Observation { node: usize, port: RegionPort },
}

#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
mod native;
#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
pub(crate) use native::{inspect_program, inspect_region};

#[cfg(test)]
mod metadata_tests;
