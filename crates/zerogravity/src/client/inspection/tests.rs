use super::*;
use std::sync::Arc;
use zerogravity_core::{
    accelerator::{
        SourceIdentity,
        program::{
            KvDomain, PlanBuilder, SourceGamma, SourceOperatorTemplate, SourcePlanGeometry,
            SourceRmsGeometry, StateSlot, TensorView,
        },
    },
    encoding::ScalarDType,
    model::ModelProgram,
    source::ProgramSource,
};

#[derive(Clone)]
struct MetadataSource(SourceIdentity);
impl ProgramSource for MetadataSource {
    fn source_identity(&self) -> SourceIdentity {
        self.0
    }
    fn same_issuer(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
fn revision() -> RevisionRef {
    RevisionRef {
        service_id: 71,
        id: 4,
    }
}
fn program(rms_count: usize) -> ModelProgram<MetadataSource> {
    padded_program(rms_count, 0)
}
fn padded_program(rms_count: usize, padding: usize) -> ModelProgram<MetadataSource> {
    let source = SourceIdentity::for_new_allocation().unwrap();
    let geometry = SourcePlanGeometry::new(source, 17, 8, 2).unwrap();
    let numerical = NumericalContract::TorchCpuAvx2Bf16MixedV1;
    let matrix = SourceTensor {
        source,
        name: "model.embedding.weight".into(),
        kind: StoredTensorEncoding::Scalar(ScalarDType::Bf16),
        axes: MatrixAxes::OutputInput,
        columns: 256,
        rows: 17,
    };
    let mut builder = PlanBuilder::new_source_template_with_contract(
        geometry,
        vec![StateSlot::Kv(KvDomain(0))],
        numerical,
    )
    .unwrap();
    let mut value = builder
        .record_source_template(
            "embedding",
            &SourceOperatorTemplate::new(
                geometry,
                SourceRowSelection::AllActive,
                SourceOperatorKind::EmbeddingRows,
                numerical,
                vec![matrix.clone()],
                vec![],
            )
            .unwrap(),
            &[],
        )
        .unwrap()[0];
    for index in 0..rms_count {
        value = builder
            .record_source_template(
                &format!("layers.{index}.rms{}", "x".repeat(padding)),
                &SourceOperatorTemplate::new(
                    geometry,
                    SourceRowSelection::AllActive,
                    SourceOperatorKind::Rms(SourceRmsGeometry {
                        width: 256,
                        epsilon: 1e-6,
                        gamma: SourceGamma::OnePlus,
                    }),
                    numerical,
                    vec![],
                    vec![SourceParameter {
                        source,
                        name: format!("layers.{index}.norm.weight"),
                        kind: StoredTensorEncoding::Scalar(ScalarDType::Bf16),
                        shape: vec![256],
                        bytes: 512,
                    }],
                )
                .unwrap(),
                &[value],
            )
            .unwrap()[0];
    }
    builder
        .record_source_template(
            "append",
            &SourceOperatorTemplate::new(
                geometry,
                SourceRowSelection::AllActive,
                SourceOperatorKind::KvAppend {
                    domain: KvDomain(0),
                    key_width: 256,
                    packed_value: TensorView {
                        offset: 0,
                        rows: 2,
                        width: 256,
                        row_stride: 256,
                    },
                },
                numerical,
                vec![],
                vec![],
            )
            .unwrap(),
            &[value, value],
        )
        .unwrap();
    let logits = builder
        .record_source_template(
            "head",
            &SourceOperatorTemplate::new(
                geometry,
                SourceRowSelection::LastActive,
                SourceOperatorKind::Projection { selected_row: None },
                numerical,
                vec![matrix],
                vec![],
            )
            .unwrap(),
            &[value],
        )
        .unwrap()[0];
    ModelProgram::from_recorded(
        MetadataSource(source),
        Arc::new(builder.finish_source_template(logits).unwrap()),
    )
    .unwrap()
}

#[test]
fn original_pages_preserve_topology_operands_math_and_serialized_metadata() {
    let model = program(66);
    let plan = model.program();
    let first = inspect_program(revision(), plan, ProgramQuery::default()).unwrap();
    assert_eq!(first.nodes.len(), MAX_PROGRAM_PAGE);
    assert_eq!(first.next_after, Some(63));
    assert_eq!(first.revision, revision());
    assert_eq!(first.state_node_count, plan.state_nodes().len());
    assert_eq!(first.numerical_profile, plan.numerical_profile());
    for projected in &first.nodes {
        let original = &plan.nodes()[projected.index];
        assert_eq!(projected.name, original.name);
        assert_eq!(
            projected.inputs.iter().map(|p| p.value).collect::<Vec<_>>(),
            original.inputs
        );
        assert_eq!(
            projected
                .outputs
                .iter()
                .map(|p| p.value)
                .collect::<Vec<_>>(),
            original.outputs
        );
        assert_eq!(projected.state_effect, original.state);
    }
    let ProgramOperation::SourceTemplate {
        operator,
        parameters,
        numerical_contract,
        invocation_ports,
        producer_observation_ports,
        ..
    } = &first.nodes[1].operation
    else {
        panic!("original template absent")
    };
    assert_eq!(
        *numerical_contract,
        NumericalContract::TorchCpuAvx2Bf16MixedV1
    );
    let SourceOperatorKind::Rms(geometry) = operator else {
        panic!("RMS absent")
    };
    assert_eq!(geometry.epsilon.to_bits(), 1e-6f32.to_bits());
    assert_eq!(geometry.gamma, SourceGamma::OnePlus);
    assert_eq!(parameters[0].name, "layers.0.norm.weight");
    assert_eq!(parameters[0].shape, [256]);
    assert_eq!(parameters[0].ordinal, 0);
    assert_eq!(parameters[0].bytes, 512);
    assert!(parameters[0].source_matches_program);
    assert_eq!(*invocation_ports, Some(InvocationPorts::default()));
    assert!(*producer_observation_ports);
    let second = inspect_program(
        revision(),
        plan,
        ProgramQuery {
            after: first.next_after,
            limit: MAX_PROGRAM_PAGE,
        },
    )
    .unwrap();
    assert_eq!(second.nodes.first().unwrap().index, 64);
    assert_eq!(second.nodes.last().unwrap().index + 1, plan.nodes().len());
    assert_eq!(second.next_after, None);
    let encoded = serde_json::to_vec(&first).unwrap();
    let decoded: ProgramPage = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(decoded, first);
    let text = String::from_utf8(encoded).unwrap();
    for excluded in [
        "source_identity",
        "packed_bytes",
        "tensor_path",
        "token_ids\":[",
        "\"values\"",
    ] {
        assert!(!text.contains(excluded), "{excluded}");
    }
}

#[test]
fn byte_limited_pages_return_complete_nodes_and_resume_without_skips() {
    let model = padded_program(66, 2048);
    let mut query = ProgramQuery::default();
    let mut indices = Vec::new();
    loop {
        let page = inspect_program(revision(), model.program(), query.clone()).unwrap();
        assert!(!page.nodes.is_empty());
        assert!(page.nodes.len() < MAX_PROGRAM_PAGE);
        assert!(serde_json::to_vec(&page).unwrap().len() <= MAX_PROGRAM_METADATA_BYTES);
        indices.extend(page.nodes.iter().map(|node| node.index));
        let Some(after) = page.next_after else { break };
        query.after = Some(after);
    }
    assert_eq!(
        indices,
        (0..model.program().nodes().len()).collect::<Vec<_>>()
    );
    let oversized = padded_program(1, MAX_PROGRAM_NAME_BYTES);
    assert!(
        inspect_program(
            revision(),
            oversized.program(),
            ProgramQuery {
                after: Some(0),
                limit: 1,
            }
        )
        .is_err()
    );
}

#[test]
fn invalid_limits_cursors_and_nested_metadata_refuse_before_copy() {
    let model = program(1);
    for query in [
        ProgramQuery {
            after: None,
            limit: 0,
        },
        ProgramQuery {
            after: None,
            limit: MAX_PROGRAM_PAGE + 1,
        },
        ProgramQuery {
            after: Some(model.program().nodes().len()),
            limit: 1,
        },
        ProgramQuery {
            after: Some(usize::MAX),
            limit: 1,
        },
    ] {
        assert!(inspect_program(revision(), model.program(), query).is_err());
    }
    let mut node = PlanNode::new(
        "x".repeat(MAX_PROGRAM_NAME_BYTES + 1),
        PlanOperation::Add,
        vec![],
        vec![],
        None,
    );
    assert!(preflight_node(&node, &mut Budget(0)).is_err());
    node.name = "bounded".into();
    node.inputs = vec![ValueId(0); MAX_PROGRAM_PORTS + 1];
    assert!(preflight_node(&node, &mut Budget(0)).is_err());
    node.inputs.clear();
    assert!(preflight_node(&node, &mut Budget(MAX_PROGRAM_METADATA_BYTES)).is_err());
}

#[test]
fn canonical_region_boundary_pages_preserve_all_observations_and_escaping_values() {
    let model = program(66);
    let region = model.closed_region(1..65).unwrap();
    let canonical = region.region();
    let first = inspect_region(revision(), revision(), canonical, ProgramQuery::default()).unwrap();
    assert_eq!(first.nodes, 1..65);
    assert_eq!(first.input_count, canonical.inputs().len());
    assert_eq!(first.output_count, canonical.outputs().len());
    assert_eq!(first.observation_count, 64);
    assert_eq!(first.ports.len(), MAX_PROGRAM_PAGE);
    assert_eq!(first.next_after, Some(63));
    let second = inspect_region(
        revision(),
        revision(),
        canonical,
        ProgramQuery {
            after: first.next_after,
            limit: MAX_PROGRAM_PAGE,
        },
    )
    .unwrap();
    assert_eq!(second.next_after, None);
    let ports: Vec<_> = first.ports.iter().chain(&second.ports).copied().collect();
    assert_eq!(ports[0], RegionPortView::Input(canonical.inputs()[0]));
    assert_eq!(ports[1], RegionPortView::Output(canonical.outputs()[0]));
    let observations = ports
        .iter()
        .filter_map(|p| match p {
            RegionPortView::Observation { node, port } => Some((*node, *port)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        observations,
        canonical
            .observation_ports()
            .iter()
            .map(|p| (p.node, p.port))
            .collect::<Vec<_>>()
    );
    let encoded = serde_json::to_vec(&first).unwrap();
    assert_eq!(
        serde_json::from_slice::<ProgramRegionInspection>(&encoded).unwrap(),
        first
    );
}

#[test]
fn unavailable_operator_details_do_not_infer_invocation_or_execution_support() {
    let model = program(1);
    let node = PlanNode::new(
        "explicit-observation".into(),
        PlanOperation::Observe {
            layer: 3,
            stage: "rms",
        },
        vec![ValueId(0)],
        vec![],
        None,
    );
    let view = operation(model.program(), &node);
    assert_eq!(
        view,
        ProgramOperation::Other {
            operation: ProgramOperationKind::Observe,
            details_available: false,
            state_read: None,
        }
    );
}

#[test]
fn stateful_region_reports_original_private_versions_and_position_dependency() {
    let model = program(1);
    let region = model.closed_region(2..3).unwrap();
    let canonical = region.region();
    let page = inspect_region(revision(), revision(), canonical, ProgramQuery::default()).unwrap();
    assert!(page.invocation_ports.positions);
    assert!(!page.invocation_ports.token_ids);
    assert_eq!(page.numerical_profile, model.program().numerical_profile());
    assert_eq!(page.state_input_count, 1);
    assert_eq!(page.state_output_count, 1);
    let input = page
        .ports
        .iter()
        .find_map(|port| match port {
            RegionPortView::StateInput(port) => Some(port),
            _ => None,
        })
        .unwrap();
    let output = page
        .ports
        .iter()
        .find_map(|port| match port {
            RegionPortView::StateOutput(port) => Some(port),
            _ => None,
        })
        .unwrap();
    assert_eq!(input, &canonical.state_inputs()[0]);
    assert_eq!(output, &canonical.state_outputs()[0]);
    assert_eq!(input.version.ordinal, 0);
    assert_eq!(output.version.ordinal, 1);
    assert_eq!(input.version.slot, output.version.slot);
    assert_eq!(input.precision(), ActivationPrecision::Bf16WidenedF32);
    let nodes = inspect_program(
        revision(),
        model.program(),
        ProgramQuery {
            after: Some(1),
            limit: 1,
        },
    )
    .unwrap();
    assert_eq!(nodes.nodes[0].state_effect.unwrap().read, input.version);
    assert_eq!(nodes.nodes[0].state_effect.unwrap().write, output.version);
    assert_eq!(nodes.nodes[0].inputs[0], nodes.nodes[0].inputs[1]);
}
