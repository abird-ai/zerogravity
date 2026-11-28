//! Native stateless RMS regions over original source-template plans.
//! Diagnostic partial execution only; no graph interpreter, roots or route activation.
use crate::{Error, Result};
use std::{mem::size_of, sync::Arc};
use zerogravity_artifacts::source_weights::{
    VerifiedParameter, VerifiedTensorSource, WindowWorkspace,
};
use zerogravity_core::{
    accelerator::program::{
        SourceGamma, SourceOperatorKind, SourceRowSelection, ValueId, ValueStorageFormat,
    },
    encoding::{ScalarDType, StoredTensorEncoding},
    identity::SourceIdentity,
    model::{ModelProgram, ModelRegion},
    numerics::{ActivationPrecision, NumericalContract, NumericalProfile},
    provider::{
        ExecutionMode, PhysicalRegionPort, PreparedExecutable, PreparedRegion, ProviderKind,
        ProviderRequirements, RegionExecutionProvider, SelectedMode,
    },
    semantic::{BoundTextCall, ForwardPlan},
    source::SourceTensorRef,
};

const MAX_ELEMENTS: usize = 1_048_576;
const SELECTED: SelectedMode = SelectedMode {
    provider: ProviderKind::Cpu,
    mode: ExecutionMode::Native,
};

#[derive(Clone, Copy, Debug, Default)]
pub struct CpuRmsProvider;

/// Retains the original closed region and actual immutable gamma binding.
/// Construction/preparation never allocates execution buffers or publishes state.
pub struct PreparedCpuRms {
    contract: PreparedRegion<VerifiedTensorSource>,
    gamma: VerifiedParameter,
    width: usize,
    _metadata: WindowWorkspace,
}

/// Completed private output, retaining its original host charge until dropped.
pub struct CpuRmsOutput {
    values: Vec<f32>,
    source: SourceIdentity,
    value: ValueId,
    rows: usize,
    _output: WindowWorkspace,
}
impl CpuRmsOutput {
    pub fn as_slice(&self) -> &[f32] {
        &self.values
    }
    pub fn source_identity(&self) -> SourceIdentity {
        self.source
    }
    pub fn value(&self) -> ValueId {
        self.value
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
}

impl CpuRmsProvider {
    /// Synchronous form of the same native preparation used by the provider trait.
    pub fn prepare_region_blocking(
        &self,
        region: ModelRegion<VerifiedTensorSource>,
    ) -> Result<PreparedCpuRms> {
        let logical = region.region();
        if logical.nodes().len() != 1
            || logical.inputs().len() != 1
            || logical.outputs().len() != 1
            || !logical.state_inputs().is_empty()
            || !logical.state_outputs().is_empty()
            || logical.invocation_ports().token_ids
            || logical.invocation_ports().positions
            || region.program().numerical_profile() != NumericalProfile::TorchCpuAvx2Bf16MixedV1
        {
            return Err(unsupported());
        }
        let operator = region.operators().next().ok_or_else(unsupported)?;
        let template = operator.template();
        let SourceOperatorKind::Rms(geometry) = template.kind() else {
            return Err(unsupported());
        };
        if geometry.gamma != SourceGamma::OnePlus
            || geometry.epsilon.to_bits() != 1e-6f32.to_bits()
            || !matches!(geometry.width, 256 | 1024 | 2048 | 5120)
            || template.numerical_contract() != NumericalContract::TorchCpuAvx2Bf16MixedV1
            || template.row_selection() != SourceRowSelection::AllActive
            || !template.matrices().is_empty()
            || template.parameters().len() != 1
            || operator.node().inputs.len() != 1
            || operator.node().outputs.len() != 1
        {
            return Err(unsupported());
        }
        let width = geometry.width;
        for port in logical.inputs().iter().chain(logical.outputs()) {
            if port.width != width
                || port.rows != SourceRowSelection::AllActive
                || port.precision != ActivationPrecision::Bf16WidenedF32
            {
                return Err(unsupported());
            }
        }
        let descriptor = &template.parameters()[0];
        if !matches!(
            descriptor.kind,
            StoredTensorEncoding::Scalar(ScalarDType::Bf16 | ScalarDType::F32)
        ) {
            return Err(unsupported());
        }
        if descriptor.shape.as_slice() != [width as u64] {
            return Err(Error::Malformed(
                "CPU RMS gamma width differs from region".into(),
            ));
        }
        let gamma = region.source().parameter(&descriptor.name)?;
        gamma.validate_source_parameter(descriptor)?;
        let rows = logical.max_rows().min(MAX_ELEMENTS / width);
        if rows == 0 {
            return Err(unsupported());
        }
        // All newly allocated preparation storage; original plan/source metadata
        // stays with its existing owner. Gamma binding itself only clones Arcs.
        let metadata = region.source().reserve_workspace(
            size_of::<PreparedCpuRms>() + 2 * size_of::<PhysicalRegionPort>() + 64,
        )?;
        // ProviderRequirements covers additional device workspace. This CPU
        // provider uses none; host_buffer_bytes reports separately admitted host work.
        let contract = PreparedRegion::new(
            region,
            SELECTED,
            ProviderRequirements::original_queue(0, 0),
            1..=rows,
            &[ValueStorageFormat::F32],
            &[ValueStorageFormat::F32],
        )?;
        Ok(PreparedCpuRms {
            contract,
            gamma,
            width,
            _metadata: metadata,
        })
    }
}
impl RegionExecutionProvider for CpuRmsProvider {
    type Executable = PreparedCpuRms;
    fn selected(&self) -> SelectedMode {
        SELECTED
    }
    async fn prepare(
        &self,
        _program: ModelProgram<VerifiedTensorSource>,
    ) -> Result<Self::Executable> {
        Err(Error::Unsupported(
            "CPU RMS provider prepares diagnostic regions only".into(),
        ))
    }
    async fn prepare_region(
        &self,
        region: ModelRegion<VerifiedTensorSource>,
    ) -> Result<Self::Executable> {
        self.prepare_region_blocking(region)
    }
}
impl PreparedExecutable for PreparedCpuRms {
    type Source = VerifiedTensorSource;
    async fn source(&self) -> Result<Self::Source> {
        Ok(self.contract.model().source().clone())
    }
    async fn program(&self) -> Result<Arc<ForwardPlan>> {
        Ok(Arc::clone(self.contract.model().program()))
    }
    fn prepared_region(&self) -> Option<&PreparedRegion<Self::Source>> {
        Some(&self.contract)
    }
}
impl PreparedCpuRms {
    pub fn contract(&self) -> &PreparedRegion<VerifiedTensorSource> {
        &self.contract
    }
    /// Original source-owned host output/scratch envelope for the active shape.
    /// These are not device bytes, preallocated storage or a capacity guarantee.
    pub fn host_buffer_bytes(&self, rows: usize) -> Result<(usize, usize)> {
        self.contract.shape(rows)?;
        let elements = rows
            .checked_mul(self.width)
            .ok_or_else(|| Error::Limit("CPU RMS active element bound".into()))?;
        buffer_bytes(elements, self.width, rows)
    }
    pub fn max_host_buffer_bytes(&self) -> Result<(usize, usize)> {
        self.host_buffer_bytes(*self.contract.supported_rows().end())
    }
    /// Caller supplies the declared dense input. The original call fixes its
    /// plan, active rows and port identity; no state or capture can be requested.
    pub fn execute(&self, call: BoundTextCall<'_>, input: &[f32]) -> Result<CpuRmsOutput> {
        let (logical, shape) = self.contract.bind_call(call, false)?;
        let rows = call.input().token_count();
        let elements = rows
            .checked_mul(self.width)
            .filter(|elements| *elements <= MAX_ELEMENTS)
            .ok_or_else(|| Error::Limit("CPU RMS active element bound".into()))?;
        if input.len() != elements
            || input
                .iter()
                .any(|value| !value.is_finite() || value.to_bits() & 0xffff != 0)
            || shape.input(0)?.byte_len()? != elements * size_of::<f32>()
            || shape.output(0)?.byte_len()? != elements * size_of::<f32>()
        {
            return Err(Error::Malformed(
                "CPU RMS requires exact dense finite BF16 input".into(),
            ));
        }
        let output_port = logical
            .outputs()
            .next()
            .ok_or_else(|| Error::State("CPU RMS output binding absent".into()))?;
        let source = self.contract.model().source();
        let (output_bytes, scratch_bytes) = self.host_buffer_bytes(rows)?;
        // Reserve before primitive allocation. Split ownership lets scratch retire
        // on completion while the returned original output remains charged.
        let (output, _scratch) =
            source.reserve_operator_buffers_split(output_bytes, scratch_bytes)?;
        let window = source.read_parameter(&self.gamma, 0..self.gamma.elements())?;
        window.require_complete(&self.gamma)?;
        let tensor = self.gamma.tensor();
        let result = crate::numerics::torch_cpu::norm::zero_centered_rms(
            source.source_identity(),
            SourceTensorRef {
                kind: tensor.kind,
                shape: &tensor.shape,
                packed_bytes: window.as_slice(),
            },
            input,
            self.width,
        )?;
        let values = result.into_output_bf16();
        if values.len() != elements || values.capacity() * size_of::<f32>() > output_bytes {
            return Err(Error::State(
                "CPU RMS output exceeded admitted extent".into(),
            ));
        }
        Ok(CpuRmsOutput {
            values,
            source: source.source_identity(),
            value: output_port.value,
            rows,
            _output: output,
        })
    }
}

/// Flat-map/result collection can grow geometrically; cover its next power of
/// two before allocation, together with the primitive's retained stage vectors.
fn buffer_bytes(elements: usize, width: usize, rows: usize) -> Result<(usize, usize)> {
    let overflow = || Error::Limit("CPU RMS buffer extent overflow".into());
    let values = elements.checked_next_power_of_two().ok_or_else(overflow)?;
    let weights = width.checked_next_power_of_two().ok_or_else(overflow)?;
    let row_values = rows.checked_next_power_of_two().ok_or_else(overflow)?;
    let output = values.checked_mul(size_of::<f32>()).ok_or_else(overflow)?;
    let scratch = values
        .checked_mul(4)
        .and_then(|n| weights.checked_mul(2).and_then(|w| n.checked_add(w)))
        .and_then(|n| row_values.checked_mul(4).and_then(|r| n.checked_add(r)))
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(overflow)?;
    Ok((output, scratch))
}
fn unsupported() -> Error {
    Error::Unsupported("CPU RMS provider requires one stateless OnePlus RMS CPU BF16 region".into())
}

#[cfg(test)]
mod tests;
