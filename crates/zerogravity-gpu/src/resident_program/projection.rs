//! Cold projection bindings for a closed resident schedule. A pack lives only
//! in the current workspace, through adjacent consumers of the same SSA input.
use super::*;
use zerogravity_core::numerics::ProjectionContract;

pub(super) enum ProjectionRows {
    Single,
    Requests(usize),
    #[cfg(any(feature = "hip-source", feature = "qualification"))]
    Prompt(usize, Option<[Handle; 2]>),
}

pub(super) struct ProjectionStep<'a> {
    tensor: &'a SourceTensor,
    input: ValueId,
    packed: bool,
    pub(super) reuse: bool,
}

/// Each call starts a fresh run (one serial schedule, request cohort or
/// prompt width). Every other operation ends the run, including views.
pub(super) fn steps<'a>(
    nodes: &'a [PlanNode],
    packed: impl Fn(StoredTensorEncoding) -> bool + 'a,
) -> impl Iterator<Item = Result<Option<ProjectionStep<'a>>>> {
    let mut previous = None;
    nodes.iter().map(move |node| {
        let tensor = match &node.operation {
            PlanOperation::Project { tensor }
                if tensor.kind
                    != StoredTensorEncoding::Scalar(
                        zerogravity_core::encoding::ScalarDType::F32,
                    ) =>
            {
                tensor
            }
            _ => {
                previous = None;
                return Ok(None);
            }
        };
        let &[input] = node.inputs.as_slice() else {
            return Err(Error::State("resident projection input arity".into()));
        };
        let row = ProjectionContract::Source.activation_row(tensor.kind, tensor.columns)?;
        // Word-per-code and packed integer dots never consume each other's
        // buffers, even for identical Q8 codes and scales.
        let packed = packed(tensor.kind);
        let key = (input, row, packed);
        let reuse = previous.replace(key) == Some(key);
        Ok(Some(ProjectionStep {
            tensor,
            input,
            packed,
            reuse,
        }))
    })
}

pub(super) struct WordProjection {
    pub(super) dynamic: DeviceActivation,
    reuse: bool,
}

// Cold, already boxed per projection. Keep each binding in one allocation.
#[allow(clippy::large_enum_variant)]
pub(super) enum PreparedProjection {
    Portable(WordProjection),
    #[cfg(all(feature = "hip-source", target_os = "linux"))]
    Packed {
        pack: Option<crate::quantization::activation_fused::PreparedBlocks>,
        dot: crate::hip::packed_rows::PackedRows,
    },
}

impl PreparedProjection {
    pub(super) fn prepares_input(&self) -> bool {
        match self {
            Self::Portable(binding) => !binding.reuse,
            #[cfg(all(feature = "hip-source", target_os = "linux"))]
            Self::Packed { pack, .. } => pack.is_some(),
        }
    }

    pub(super) fn words(&self) -> Result<&WordProjection> {
        match self {
            Self::Portable(binding) => Ok(binding),
            #[cfg(all(feature = "hip-source", target_os = "linux"))]
            Self::Packed { .. } => Err(Error::State("expected word projection".into())),
        }
    }
}

impl WordProjection {
    /// One block certificate per producer, one composite certificate per
    /// matrix. The caller retains all original leases through completion.
    pub(super) fn prepare(
        &self,
        client: &Client,
        layout: &ActivationLayout,
        batch: usize,
        status: &Handle,
    ) -> Result<usize> {
        let a = &self.dynamic;
        let mut count = a.launch(client, layout, batch, self.reuse)?;
        let mut merge = |flags: &Handle, n| {
            // SAFETY: activation launch checked the bound layout, batch and
            // service. The status word belongs to this same resident body.
            unsafe {
                crate::resident_bindings::merge_status::launch_unchecked(
                    client,
                    grid(n),
                    threads(),
                    arg(flags, n),
                    arg(status, 1),
                    n,
                );
            }
            count += 1;
        };
        if !self.reuse {
            merge(&a.block_status, layout.blocks * batch);
        }
        if layout.composite_count != 0 {
            merge(&a.row_status, layout.rows * batch);
        }
        Ok(count)
    }
}

impl ResidentProgram {
    pub(super) fn projection_bindings(
        &self,
        client: &Client,
        values: &[DeviceBuffer],
        mode: ProjectionRows,
    ) -> Result<Vec<Option<Box<PreparedProjection>>>> {
        let (nodes, rows, prompt_flags) = match &mode {
            ProjectionRows::Single => (self.plan.nodes(), 1, None),
            ProjectionRows::Requests(rows) => (self.plan.nodes(), *rows, None),
            #[cfg(any(feature = "hip-source", feature = "qualification"))]
            ProjectionRows::Prompt(rows, flags) => (self.plan.state_nodes(), *rows, flags.as_ref()),
        };
        #[cfg(all(feature = "hip-source", target_os = "linux"))]
        let packed = |kind| {
            !matches!(mode, ProjectionRows::Requests(_))
                && prompt_flags.is_none()
                && crate::hip::packed_rows::Dot::select(client, kind).is_some()
        };
        #[cfg(not(all(feature = "hip-source", target_os = "linux")))]
        let packed = |_| false;
        // A prompt can finish its prefix in a different width and workspace.
        // The serial readout must never borrow that terminal tile's pack.
        let (prefix, suffix) = nodes.split_at(self.plan.state_nodes().len());
        steps(prefix, packed)
            .chain(steps(suffix, packed))
            .enumerate()
            .map(|(index, step)| {
                step?
                    .map(|step| {
                        #[cfg(any(feature = "hip-source", feature = "qualification"))]
                        if matches!(mode, ProjectionRows::Prompt(_, None)) && !step.packed {
                            return Err(Error::Unsupported(
                                "packed prefill projection unavailable".into(),
                            ));
                        }
                        self.projection_binding(client, index, step, values, rows, prompt_flags)
                            .map(Box::new)
                    })
                    .transpose()
            })
            .collect()
    }

    fn projection_binding(
        &self,
        client: &Client,
        index: usize,
        step: ProjectionStep<'_>,
        values: &[DeviceBuffer],
        rows: usize,
        prompt_flags: Option<&[Handle; 2]>,
    ) -> Result<PreparedProjection> {
        let legacy = self.legacy()?;
        let ProjectionStep {
            tensor,
            input,
            packed,
            reuse,
        } = step;
        let t = &legacy.tensors[&tensor.name];
        let layout = t
            .layout
            .ok_or_else(|| Error::State("resident quant projection layout absent".into()))?;
        let flags = &legacy.node_status[index];
        if packed {
            #[cfg(not(all(feature = "hip-source", target_os = "linux")))]
            return Err(Error::Unsupported(
                "native packed projection unavailable".into(),
            ));
            #[cfg(all(feature = "hip-source", target_os = "linux"))]
            {
                use crate::hip::packed_rows::PackedRows;
                use crate::quantization::activation_fused::{BlockBindings, PreparedBlocks};
                // All producers retain the original diagnostic planes. Where
                // an extra binding fits, also signal failures at the source.
                let certificate =
                    (client.properties().hardware.max_bindings >= 9).then_some(&self.status);
                let binding = BlockBindings {
                    input: &values[input.0 as usize].handle,
                    parameters: &legacy.scratch[0],
                    scaled: &legacy.scratch[1],
                    codes: &legacy.scratch[2],
                    block_status: if rows == 1 {
                        flags.block.as_ref().expect("quant block status")
                    } else {
                        &legacy.scratch[3]
                    },
                };
                let pack = if reuse {
                    None
                } else {
                    Some(
                        PreparedBlocks::prepare(client, &layout, rows, &binding)?
                            .for_packed_dot(certificate)?,
                    )
                };
                let status;
                let row_status = if rows == 1 {
                    flags.row.as_ref().expect("packed row status")
                } else {
                    status = physical_layout::subview(
                        &legacy.scratch[4],
                        0,
                        bytes(layout.rows, rows * 4)?,
                    )?;
                    &status
                };
                let dot = PackedRows::prepare(
                    client,
                    &layout,
                    rows,
                    [
                        &t.packed,
                        &t.scales,
                        &t.biases,
                        binding.parameters,
                        binding.codes,
                        &values[self.plan.nodes()[index].outputs[0].0 as usize].handle,
                        row_status,
                    ],
                    certificate,
                )?;
                return Ok(PreparedProjection::Packed { pack, dot });
            }
        }
        let (block_status, row_status) = if let Some([block, row]) = prompt_flags {
            (block, row)
        } else {
            (
                flags.block.as_ref().expect("quant block status"),
                flags.row.as_ref().expect("quant row status"),
            )
        };
        let dynamic = DeviceActivation::from_bound(
            client,
            &layout,
            values[input.0 as usize].handle.clone(),
            t.scales.clone(),
            t.biases.clone(),
            [
                legacy.scratch[0].clone(),
                legacy.scratch[1].clone(),
                legacy.scratch[2].clone(),
                legacy.scratch[3].clone(),
                legacy.scratch[4].clone(),
                block_status.clone(),
                row_status.clone(),
            ],
            rows,
        )?;
        Ok(PreparedProjection::Portable(WordProjection {
            dynamic,
            reuse,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_requires_an_unbroken_run_of_the_same_input_codec_and_storage() {
        use QuantScheme::*;
        use StoredTensorEncoding::Quantized;
        use zerogravity_core::accelerator::program::MatrixAxes;
        let source = SourceIdentity::for_new_allocation().unwrap();
        let project = |input, kind, columns, rows| {
            PlanNode::new(
                "projection".into(),
                PlanOperation::Project {
                    tensor: SourceTensor {
                        source,
                        name: format!("{kind:?}"),
                        kind: Quantized(kind),
                        axes: MatrixAxes::OutputInput,
                        columns,
                        rows,
                    },
                },
                vec![ValueId(input)],
                vec![ValueId(10)],
                None,
            )
        };
        let nodes = [
            project(0, Q4_0, 256, 7),
            project(0, Q8_0, 256, 5),
            project(0, Q8_0, 256, 9),
            project(0, Q4_1, 256, 9),
            project(1, Q4_1, 256, 9),
            PlanNode::new(
                "barrier".into(),
                PlanOperation::Add,
                vec![ValueId(1), ValueId(2)],
                vec![ValueId(3)],
                None,
            ),
            project(1, Q4_1, 256, 9),
            project(1, Q4_1, 512, 9),
            project(4, Q4K, 256, 7),
            project(4, Q6K, 256, 5),
        ];
        let reuse = |nodes: &[PlanNode], packed: fn(StoredTensorEncoding) -> bool| {
            steps(nodes, packed)
                .filter_map(|step| step.unwrap())
                .map(|step| step.reuse)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            reuse(&nodes, |_| false),
            [false, true, true, false, false, false, false, false, true]
        );
        // A packed Q8_0 cannot borrow the word-per-code Q4_0 buffer.
        // Packed K formats share signed input codes, not weight minima.
        let packed = |kind| kind != Quantized(Q4_0);
        assert_eq!(
            reuse(&nodes, packed),
            [false, false, true, false, false, false, false, false, true]
        );
        assert_eq!(reuse(&nodes[1..3], |_| false), [false, true]);
    }
}
