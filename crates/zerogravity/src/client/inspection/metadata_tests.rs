use super::*;
use zerogravity_core::{
    accelerator::program::{KvDomain, SourceGamma, StateSlot},
    encoding::ScalarDType,
};

#[test]
fn inspection_queries_decode_with_the_existing_closed_fields() {
    let query: ProgramQuery = serde_json::from_str(r#"{"after":63,"limit":64}"#).unwrap();
    assert_eq!(query.after, Some(63));
    assert_eq!(query.limit, ProgramQuery::MAX_PAGE);
    assert_eq!(ProgramQuery::default().limit, ProgramQuery::MAX_PAGE);
    assert!(serde_json::from_str::<ProgramQuery>(r#"{"after":null,"limit":1,"limt":1}"#).is_err());
}

#[test]
fn model_metadata_decodes_source_semantics_without_native_providers() {
    let page: ProgramPage = serde_json::from_str(
        r#"{
        "revision":{"service_id":71,"id":4},
        "node_count":4,"value_count":3,"state_node_count":3,
        "numerical_profile":"torch_cpu_avx2_bf16_mixed_v1",
        "standalone_exp_profile":"MklExHaSse2HaFtzOffNormalV1",
        "nodes":[
            {
                "index":0,"name":"embedding","inputs":[],
                "outputs":[{"value":0,"shape":{"Vector":512},"precision":"bf16_widened_f32"}],
                "state_effect":null,
                "operation":{
                    "kind":"source_template","operator":"EmbeddingRows",
                    "numerical_contract":"TorchCpuAvx2Bf16MixedV1",
                    "rows":"all_active","vocabulary":17,"max_rows":2,
                    "source_matches_program":true,
                    "matrices":[{
                        "ordinal":0,"name":"model.embedding.weight",
                        "source_matches_program":true,"encoding":{"Scalar":"Bf16"},
                        "axes":"OutputInput","columns":256,"rows":17
                    }],
                    "parameters":[],"state_access":"None","state_read":null,
                    "invocation_ports":{"token_ids":true,"positions":false},
                    "producer_observation_ports":true
                }
            },
            {
                "index":1,"name":"layers.0.rms",
                "inputs":[{"value":0,"shape":{"Vector":512},"precision":"bf16_widened_f32"}],
                "outputs":[{"value":1,"shape":{"Vector":512},"precision":"bf16_widened_f32"}],
                "state_effect":null,
                "operation":{
                    "kind":"source_template",
                    "operator":{"Rms":{"width":256,"epsilon":0.000001,"gamma":"OnePlus"}},
                    "numerical_contract":"TorchCpuAvx2Bf16MixedV1",
                    "rows":"all_active","vocabulary":17,"max_rows":2,
                    "source_matches_program":true,"matrices":[],
                    "parameters":[{
                        "ordinal":0,"name":"layers.0.norm.weight","source_matches_program":true,
                        "encoding":{"Scalar":"Bf16"},"shape":[256],"bytes":512
                    }],
                    "state_access":"None","state_read":null,
                    "invocation_ports":{"token_ids":false,"positions":false},
                    "producer_observation_ports":true
                }
            }
        ],
        "next_after":1
    }"#,
    )
    .unwrap();
    assert_eq!(
        page.revision,
        RevisionRef {
            service_id: 71,
            id: 4
        }
    );
    assert_eq!(
        page.numerical_profile,
        NumericalProfile::TorchCpuAvx2Bf16MixedV1
    );
    assert_eq!(page.next_after, Some(1));
    let ProgramOperation::SourceTemplate {
        matrices,
        invocation_ports,
        ..
    } = &page.nodes[0].operation
    else {
        panic!("source template absent")
    };
    assert_eq!(matrices[0].name, "model.embedding.weight");
    assert_eq!(matrices[0].axes, MatrixAxes::OutputInput);
    assert_eq!(
        matrices[0].encoding,
        StoredTensorEncoding::Scalar(ScalarDType::Bf16)
    );
    assert!(invocation_ports.unwrap().token_ids);
    let ProgramOperation::SourceTemplate {
        operator,
        parameters,
        ..
    } = &page.nodes[1].operation
    else {
        panic!("source template absent")
    };
    let SourceOperatorKind::Rms(geometry) = operator else {
        panic!("RMS absent")
    };
    assert_eq!(geometry.epsilon.to_bits(), 1e-6f32.to_bits());
    assert_eq!(geometry.gamma, SourceGamma::OnePlus);
    assert_eq!(parameters[0].shape, [256]);
    assert_eq!(parameters[0].bytes, 512);
    assert_eq!(page.nodes[1].inputs, page.nodes[0].outputs);
    assert_eq!(
        serde_json::from_slice::<ProgramPage>(&serde_json::to_vec(&page).unwrap()).unwrap(),
        page
    );
}

#[test]
fn region_metadata_decodes_canonical_value_state_and_observation_ports() {
    let region: ProgramRegionInspection = serde_json::from_str(r#"{
        "revision":{"service_id":71,"id":5},"model":{"service_id":71,"id":4},
        "nodes":{"start":2,"end":4},
        "input_count":1,"output_count":1,"state_input_count":1,"state_output_count":1,
        "observation_count":1,"invocation_ports":{"token_ids":false,"positions":true},
        "max_rows":2,"numerical_profile":"torch_cpu_avx2_bf16_mixed_v1",
        "standalone_exp_profile":null,
        "ports":[
            {"kind":"input","value":{"value":1,"precision":"bf16_widened_f32","width":256,"rows":"all_active"}},
            {"kind":"output","value":{"value":2,"precision":"bf16_widened_f32","width":17,"rows":"last_active"}},
            {"kind":"state_input","value":{"version":{"slot":{"kv":0},"ordinal":0},"layout":{"kv":{"slab":256,"capacity":8}}}},
            {"kind":"state_output","value":{"version":{"slot":{"kv":0},"ordinal":1},"layout":{"kv":{"slab":256,"capacity":8}}}},
            {"kind":"observation","value":{"node":3,"port":{"value":2,"precision":"bf16_widened_f32","width":17,"rows":"last_active"}}}
        ],
        "next_after":null
    }"#).unwrap();
    assert_eq!(region.nodes, 2..4);
    assert_eq!(region.model.id, 4);
    assert_eq!(region.revision.id, 5);
    assert!(region.invocation_ports.positions);
    let RegionPortView::StateInput(input) = region.ports[2] else {
        panic!("state input absent")
    };
    let RegionPortView::StateOutput(output) = region.ports[3] else {
        panic!("state output absent")
    };
    assert_eq!(input.version.slot, StateSlot::Kv(KvDomain(0)));
    assert_eq!(input.version.ordinal, 0);
    assert_eq!(output.version.ordinal, 1);
    assert_eq!(input.layout, output.layout);
    let RegionPortView::Output(value) = region.ports[1] else {
        panic!("output absent")
    };
    assert_eq!(
        region.ports[4],
        RegionPortView::Observation {
            node: 3,
            port: value
        }
    );
    assert_eq!(
        serde_json::from_slice::<ProgramRegionInspection>(&serde_json::to_vec(&region).unwrap())
            .unwrap(),
        region
    );
}
