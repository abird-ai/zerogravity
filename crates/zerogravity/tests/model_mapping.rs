//! Cached authenticated model -> immutable mapping -> original CPU region.
#![cfg(all(
    feature = "cpu",
    feature = "cache",
    feature = "model-qwen35",
    target_os = "linux"
))]

#[allow(dead_code)]
#[path = "support/qwen_source.rs"]
mod source;
#[allow(dead_code)]
#[path = "support/qwen_source_import.rs"]
mod source_import;

use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use zerogravity::{
    Service,
    accelerator::program::{InvocationPhase, PlanOperation, SourceOperatorKind},
    authoring::{MappingDefinition, MappingEdit},
    client::{
        adapter::{Command, CommandResult, Grants, Query, QueryResult, TaskOperationState},
        inspection::{ProgramOperation, ProgramQuery, RegionPortView},
    },
    provider::{ObservationSupport, RegionExecutionProvider},
    qwen35::source::binding::OriginalWindowModelSource,
    resource_arbiter::{AllocationClass, AllocationRequest, ResourceOwner},
};
type TestResult = Result<(), Box<dyn std::error::Error>>;

struct RecipeDirectory(std::path::PathBuf);
impl RecipeDirectory {
    fn new() -> std::io::Result<Self> {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("zg-model-recipes-{}-{stamp}", std::process::id()));
        std::fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
impl Drop for RecipeDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
#[ignore = "requires the approved cached Qwen 0.8B original HF source; CPU only"]
fn cached_model_mapping_region_lifecycle() -> TestResult {
    let directory = RecipeDirectory::new()?;
    let store_path = directory.0.join("recipes.json");
    let loaded = source::Loaded::open_with_chunk(
        "08",
        &source_import::canonical_root("08")?,
        true,
        1024 * 1024,
    )?;
    let host = loaded.host.clone();
    let original = OriginalWindowModelSource::from_owner(loaded.model.owner().clone())?;
    let seal = original.bind_cpu_forward_source()?;
    let plan = seal.build_plan(512)?;
    let original_first = plan
        .plan()
        .nodes()
        .iter()
        .position(|node| {
            matches!(
                &node.operation,
                PlanOperation::SourceOperatorTemplate { descriptor, .. }
                    if matches!(descriptor.kind(), SourceOperatorKind::Rms(_))
            )
        })
        .expect("original input RMS");
    let first_source = plan.plan().source();
    let service = Service::builder()
        .recipe_store(&store_path, Default::default())
        .build_blocking()?;
    let client = service.client();
    let other = Service::embedded_blocking()?;
    let readonly = client.restricted(Grants {
        observe: true,
        ..Default::default()
    });
    let adapter = client.restricted(Grants {
        observe: true,
        author: true,
        prepare: true,
        activate: false,
        private_details: false,

        ..Grants::default()
    });

    let inspector = client.restricted(Grants {
        observe: true,
        private_details: true,
        ..Default::default()
    });
    let draft = client.model_drafts().import(plan.model_program()?)?;
    let model = client.model_drafts().freeze(draft)?;
    let CommandResult::SavedRecipe(saved_model) = adapter.command(Command::SaveModelRecipe {
        key: "model".into(),
        reference: model,
    })?
    else {
        panic!("saved model recipe")
    };
    let model_recipe = client.recipes().get_model(saved_model)?;
    assert_eq!(client.recipes().save_model("model", model)?, saved_model);
    assert!(client.recipes().get(saved_model).is_err());
    assert!(
        readonly
            .query(Query::SavedModelRecipe {
                reference: saved_model
            })
            .is_err()
    );
    let QueryResult::SavedModelRecipe(observed) = inspector.query(Query::SavedModelRecipe {
        reference: saved_model,
    })?
    else {
        panic!("model recipe metadata")
    };
    assert_eq!(observed, model_recipe);

    // Discover the actual region through owned adapter pages, without a source reader.
    let mut after = None;
    let mut nodes = Vec::new();
    loop {
        let query = ProgramQuery { after, limit: 17 };
        let response = inspector.query(Query::ModelNodes {
            reference: model,
            query: query.clone(),
        })?;
        let encoded = serde_json::to_vec(&response)?;
        let QueryResult::ProgramNodes(page) = serde_json::from_slice(&encoded)? else {
            panic!("program node page")
        };
        assert_eq!(page, client.model_drafts().inspect(model, query)?);
        assert_eq!(page.revision, model);
        assert_eq!(page.node_count, plan.plan().nodes().len());
        assert_eq!(page.numerical_profile, plan.plan().numerical_profile());
        assert!(page.nodes.len() <= 17);
        after = page.next_after;
        nodes.extend(page.nodes);
        if after.is_none() {
            break;
        }
    }
    assert_eq!(nodes.len(), plan.plan().nodes().len());
    for (index, node) in nodes.iter().enumerate() {
        let original = &plan.plan().nodes()[index];
        assert_eq!(node.index, index);
        assert_eq!(node.name, original.name);
        assert_eq!(
            node.inputs
                .iter()
                .map(|port| port.value)
                .collect::<Vec<_>>(),
            original.inputs
        );
        assert_eq!(
            node.outputs
                .iter()
                .map(|port| port.value)
                .collect::<Vec<_>>(),
            original.outputs
        );
        assert_eq!(node.state_effect, original.state);
        let (
            ProgramOperation::SourceTemplate {
                operator,
                numerical_contract,
                ..
            },
            PlanOperation::SourceOperatorTemplate { descriptor, .. },
        ) = (&node.operation, &original.operation)
        else {
            panic!("original source template metadata")
        };
        assert_eq!(*operator, descriptor.kind());
        assert_eq!(*numerical_contract, descriptor.numerical_contract());
    }
    let first = nodes
        .iter()
        .find_map(|node| {
            matches!(
                node.operation,
                ProgramOperation::SourceTemplate {
                    operator: SourceOperatorKind::Rms(_),
                    ..
                }
            )
            .then_some(node.index)
        })
        .expect("discovered original RMS");
    assert_eq!(first, original_first);
    assert!(
        readonly
            .query(Query::ModelNodes {
                reference: model,
                query: ProgramQuery::default(),
            })
            .is_err()
    );

    let mut after = None;
    let mut ports = Vec::new();
    loop {
        let query = ProgramQuery { after, limit: 1 };
        let QueryResult::ProgramRegion(boundary) = inspector.query(Query::ModelRegion {
            reference: model,
            nodes: first..first + 1,
            query: query.clone(),
        })?
        else {
            panic!("model region boundary")
        };
        assert_eq!(
            boundary,
            client
                .model_drafts()
                .inspect_region(model, first..first + 1, query)?
        );
        assert_eq!(boundary.revision, model);
        assert_eq!(boundary.model, model);
        assert_eq!(
            (
                boundary.input_count,
                boundary.output_count,
                boundary.observation_count
            ),
            (1, 1, 1)
        );
        assert_eq!(
            (boundary.state_input_count, boundary.state_output_count),
            (0, 0)
        );
        assert!(!boundary.invocation_ports.token_ids && !boundary.invocation_ports.positions);
        after = boundary.next_after;
        ports.extend(boundary.ports);
        if after.is_none() {
            break;
        }
    }
    assert!(
        matches!(ports.as_slice(), [RegionPortView::Input(_), RegionPortView::Output(_), RegionPortView::Observation { node, .. }] if *node == first)
    );
    assert!(other.client().model_drafts().revision(model).is_err());
    assert!(client.drafts().revision(model).is_err());
    let model_copy = client.model_drafts().derive(model)?;
    let replaced = client
        .model_drafts()
        .replace(model_copy, plan.model_program()?)?;
    assert!(client.model_drafts().get(model_copy).is_err());
    client.model_drafts().remove(replaced)?;

    let definition = MappingDefinition {
        model,
        nodes: first..first + 1,
        selected: zerogravity::cpu::region::CpuRmsProvider.selected(),
    };
    assert!(
        readonly
            .command(Command::CreateMappingDraft {
                definition: definition.clone(),
            })
            .is_err()
    );
    let CommandResult::Draft(mapping_draft) = adapter.command(Command::CreateMappingDraft {
        definition: definition.clone(),
    })?
    else {
        panic!("mapping draft response")
    };
    let CommandResult::Revision(mapping) = adapter.command(Command::FreezeMappingDraft {
        reference: mapping_draft,
    })?
    else {
        panic!("mapping revision response")
    };

    // Atomic draft changes do not retarget the frozen mapping.
    let unsupported = MappingDefinition {
        nodes: 0..1,
        ..definition.clone()
    };
    let edited = client.mapping_drafts().edit(
        mapping_draft,
        vec![MappingEdit::Replace(unsupported.clone())],
    )?;
    assert!(client.mapping_drafts().get(mapping_draft).is_err());
    assert!(
        client
            .mapping_drafts()
            .edit(
                edited,
                vec![
                    MappingEdit::Replace(definition.clone()),
                    MappingEdit::Replace(MappingDefinition {
                        nodes: usize::MAX..usize::MAX,
                        ..definition.clone()
                    }),
                ]
            )
            .is_err()
    );
    assert_eq!(
        client.mapping_drafts().get(edited)?.definition.nodes,
        unsupported.nodes
    );
    let unsupported_revision = client.mapping_drafts().freeze(edited)?;
    assert!(client.prepare_mapping(unsupported_revision).wait().is_err());
    client
        .mapping_drafts()
        .remove_revision(unsupported_revision)?;
    client.mapping_drafts().remove(edited)?;
    client.model_drafts().remove(draft)?;
    client.model_drafts().remove_revision(model)?;
    assert!(client.model_drafts().revision(model).is_err());
    assert!(
        client
            .model_drafts()
            .inspect(model, ProgramQuery::default())
            .is_err()
    );
    let QueryResult::ProgramRegion(retained_boundary) = inspector.query(Query::MappingRegion {
        reference: mapping,
        query: ProgramQuery::default(),
    })?
    else {
        panic!("retained mapping boundary")
    };
    assert_eq!(retained_boundary.revision, mapping);
    assert_eq!(retained_boundary.model, model);
    assert_eq!(retained_boundary.nodes, definition.nodes);
    assert_eq!(retained_boundary.ports, ports);
    assert_eq!(
        retained_boundary,
        client
            .mapping_drafts()
            .inspect(mapping, ProgramQuery::default())?
    );

    // A mapping saves through its original retained owner even after model removal.
    assert_eq!(client.recipes().save_model("model", model)?, saved_model);
    let CommandResult::SavedRecipe(saved_mapping) =
        adapter.command(Command::SaveMappingRecipe {
            key: "mapping".into(),
            reference: mapping,
        })?
    else {
        panic!("saved mapping recipe")
    };
    let mapping_recipe = client.recipes().get_mapping(saved_mapping)?;
    assert_eq!(mapping_recipe.model, model_recipe);
    assert_eq!(mapping_recipe.nodes, definition.nodes);
    let QueryResult::SavedMappingRecipe(observed) = inspector.query(Query::SavedMappingRecipe {
        reference: saved_mapping,
    })?
    else {
        panic!("mapping recipe metadata")
    };
    assert_eq!(observed, mapping_recipe);

    // Mapping retains the exact semantic/source owner after model record removal.
    let region = client.prepare_mapping(mapping).wait()?;
    let facts = region.snapshot()?;
    assert_eq!(facts.model, model);
    assert_eq!(facts.nodes, definition.nodes);
    let description = region.inspect()?;
    assert_eq!(description.program.unwrap().source, plan.plan().source());
    let physical = description.region.unwrap();
    assert_eq!(physical.inputs.len(), 1);
    assert_eq!(physical.outputs.len(), 1);
    assert!(physical.state_inputs.is_empty() && physical.state_outputs.is_empty());
    assert_eq!(physical.observations, ObservationSupport::None);
    assert!(other.client().region(region.reference()).is_err());

    // Estimates project original bounds without reserving source-owned host credit.
    for rows in [1, 4, *facts.supported_rows.end()] {
        let before = host.arbiter.snapshot(&host.resource)?.reserved;
        let original = region.host_buffer_bytes(rows)?;
        let estimate = client
            .resources()
            .estimate_region(region.reference(), rows)?;
        assert_eq!(estimate.reference, region.reference());
        assert_eq!(estimate.rows, rows);
        assert_eq!(
            (
                estimate.additional_host_output_bytes,
                estimate.additional_host_scratch_bytes,
            ),
            original
        );
        if rows == *facts.supported_rows.end() {
            assert_eq!(
                original,
                (facts.max_host_output_bytes, facts.max_host_scratch_bytes)
            );
        }
        let response = adapter.query(Query::RegionResourceEstimate {
            reference: region.reference(),
            rows,
        })?;
        let response: QueryResult = serde_json::from_slice(&serde_json::to_vec(&response)?)?;
        let QueryResult::RegionResourceEstimate(observed) = response else {
            panic!("region resource estimate")
        };
        assert_eq!(observed, estimate);
        assert_eq!(host.arbiter.snapshot(&host.resource)?.reserved, before);
    }
    let before = host.arbiter.snapshot(&host.resource)?.reserved;
    for rows in [0, *facts.supported_rows.end() + 1] {
        assert!(region.host_buffer_bytes(rows).is_err());
        assert!(
            client
                .resources()
                .estimate_region(region.reference(), rows)
                .is_err()
        );
        assert!(
            adapter
                .query(Query::RegionResourceEstimate {
                    reference: region.reference(),
                    rows,
                })
                .is_err()
        );
    }
    assert!(
        other
            .client()
            .resources()
            .estimate_region(region.reference(), 1)
            .is_err()
    );
    let QueryResult::RegionResourceEstimate(observed) =
        readonly.query(Query::RegionResourceEstimate {
            reference: region.reference(),
            rows: 1,
        })?
    else {
        panic!("observe-only region resource estimate")
    };
    assert_eq!(
        observed,
        client.resources().estimate_region(region.reference(), 1)?
    );
    assert_eq!(host.arbiter.snapshot(&host.resource)?.reserved, before);

    let token = OriginalWindowModelSource::fixed_prompt_ids()[0];
    let baseline = loaded.model.execute(token, None)?;
    let expected = baseline.normalized()?;
    for (phase, base, rows) in [
        (InvocationPhase::Prefill, 0, 1),
        (InvocationPhase::Prefill, 0, 4),
        (InvocationPhase::Decode, 4, 1),
    ] {
        let invocation = plan.bind_invocation(phase, base, Arc::from(vec![token; rows]), true)?;
        let input = baseline.embedding()?.repeat(rows);
        let before = host.arbiter.snapshot(&host.resource)?.reserved;
        let output = region.execute(invocation.bound_invocation().call(phase)?, &input)?;
        assert_eq!(output.rows(), rows);
        assert_eq!(output.source_identity(), plan.plan().source());
        assert_eq!(output.as_slice().len(), rows * expected.len());
        for row in output.as_slice().chunks_exact(expected.len()) {
            assert!(
                row.iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        assert!(host.arbiter.snapshot(&host.resource)?.reserved > before);
        drop(output);
        assert_eq!(host.arbiter.snapshot(&host.resource)?.reserved, before);
    }

    let invocation = plan.bind_invocation(InvocationPhase::Prefill, 0, Arc::from([token]), true)?;
    let call = invocation
        .bound_invocation()
        .call(InvocationPhase::Prefill)?;
    let input = baseline.embedding()?;
    assert!(region.execute(call, &input[..input.len() - 1]).is_err());
    let another_plan = seal.build_plan(512)?;
    let foreign =
        another_plan.bind_invocation(InvocationPhase::Prefill, 0, Arc::from([token]), true)?;
    assert!(
        region
            .execute(
                foreign.bound_invocation().call(InvocationPhase::Prefill)?,
                input
            )
            .is_err()
    );

    // Original physical admission refuses before execution allocation, then retries.
    let before = host.arbiter.snapshot(&host.resource)?;
    let blocker = host.arbiter.admit(
        &host.resource,
        ResourceOwner::new("region-test", "pressure")?,
        &[AllocationRequest {
            kind: AllocationClass::Scratch,
            bytes: before.remaining,
        }],
    )?;
    let pressured = host.arbiter.snapshot(&host.resource)?.reserved;
    let estimate = client.resources().estimate_region(region.reference(), 1)?;
    let QueryResult::RegionResourceEstimate(observed) =
        adapter.query(Query::RegionResourceEstimate {
            reference: region.reference(),
            rows: 1,
        })?
    else {
        panic!("pressured region resource estimate")
    };
    assert_eq!(observed, estimate);
    assert_eq!(
        (
            estimate.additional_host_output_bytes,
            estimate.additional_host_scratch_bytes,
        ),
        region.host_buffer_bytes(1)?
    );
    assert_eq!(host.arbiter.snapshot(&host.resource)?.reserved, pressured);
    assert!(region.execute(call, input).is_err());
    assert_eq!(host.arbiter.snapshot(&host.resource)?.reserved, pressured);
    drop(blocker);
    let output = region.execute(call, input)?;
    assert_eq!(output.source_identity(), plan.plan().source());
    assert_eq!(output.rows(), 1);
    assert_eq!(output.as_slice(), expected);
    drop(output);
    assert_eq!(
        host.arbiter.snapshot(&host.resource)?.reserved,
        before.reserved
    );

    // Adapter waits may disappear; the same retained preparation remains recoverable.
    let CommandResult::Accepted(id) =
        adapter.command(Command::PrepareMapping { reference: mapping })?
    else {
        panic!("accepted mapping operation")
    };
    let deadline = Instant::now() + Duration::from_secs(30);
    let prepared = loop {
        let response = adapter.query(Query::Operation { id })?;
        let response: QueryResult = serde_json::from_slice(&serde_json::to_vec(&response)?)?;
        match response {
            QueryResult::Operation(operation) => match operation.state {
                TaskOperationState::RegionSucceeded(snapshot) => break snapshot,
                TaskOperationState::Failed(error) => return Err(error.into()),
                TaskOperationState::Queued | TaskOperationState::Running => {}
                _ => panic!("unexpected mapping terminal"),
            },
            _ => panic!("operation response"),
        }
        assert!(Instant::now() < deadline, "mapping preparation deadline");
        std::thread::sleep(Duration::from_millis(5));
    };
    assert!(
        client
            .regions()?
            .iter()
            .any(|entry| entry.reference == prepared.reference)
    );
    let QueryResult::Regions(entries) = adapter.query(Query::Regions)? else {
        panic!("regions query")
    };
    assert!(
        entries
            .iter()
            .any(|entry| entry.reference == prepared.reference)
    );
    let recovered = client.region(prepared.reference)?;
    assert_eq!(recovered.snapshot()?, prepared);
    let QueryResult::Region(observed) = adapter.query(Query::Region {
        reference: prepared.reference,
    })?
    else {
        panic!("region query")
    };
    assert_eq!(observed, prepared);
    assert!(matches!(
        adapter.command(Command::ForgetRegion {
            reference: prepared.reference
        })?,
        CommandResult::Removed,
    ));
    assert!(client.region(prepared.reference).is_err());
    let before = host.arbiter.snapshot(&host.resource)?.reserved;
    assert!(
        client
            .resources()
            .estimate_region(prepared.reference, 1)
            .is_err()
    );
    assert!(
        adapter
            .query(Query::RegionResourceEstimate {
                reference: prepared.reference,
                rows: 1,
            })
            .is_err()
    );
    assert_eq!(host.arbiter.snapshot(&host.resource)?.reserved, before);
    assert_eq!(recovered.execute(call, input)?.as_slice(), expected);
    client.forget_region(region.reference())?;
    client.mapping_drafts().remove_revision(mapping)?;

    drop(recovered);
    drop(region);
    drop(foreign);
    drop(another_plan);
    drop(invocation);
    let saved_input = baseline.embedding()?.to_vec();
    let saved_expected = baseline.normalized()?.to_vec();
    drop(baseline);
    // Shutdown clears service source/preparation retention even with a client alive.
    let last = client.model_drafts().import(plan.model_program()?)?;
    let last_model = client.model_drafts().freeze(last)?;
    let last_mapping = client.mapping_drafts().create(MappingDefinition {
        model: last_model,
        ..definition
    })?;
    let last_mapping = client.mapping_drafts().freeze(last_mapping)?;
    drop(client.prepare_mapping(last_mapping).wait()?);
    service.shutdown_blocking()?;
    assert!(client.model_drafts().get(last).is_err());
    assert!(client.model_drafts().import(plan.model_program()?).is_err());
    other.shutdown_blocking()?;
    drop(plan);
    drop(seal);
    drop(original);
    loaded.close()?;
    assert_eq!(host.arbiter.snapshot(&host.resource)?.reserved, 0);
    // Reopen the durable store and authenticated source after every original
    // physical/source owner has retired. No prior live reference is rebound.
    let reopened = Service::builder()
        .recipe_store(&store_path, Default::default())
        .build_blocking()?;
    let restored = reopened.client();
    assert!(restored.model_drafts().revision(model).is_err());
    assert_eq!(restored.recipes().save_model("model", model)?, saved_model);
    assert_eq!(
        restored.recipes().save_mapping("mapping", mapping)?,
        saved_mapping
    );
    assert_eq!(restored.recipes().get_model(saved_model)?, model_recipe);
    assert_eq!(
        restored.recipes().get_mapping(saved_mapping)?,
        mapping_recipe
    );

    let fresh = source::Loaded::open_with_chunk(
        "08",
        &source_import::canonical_root("08")?,
        true,
        1024 * 1024,
    )?;
    let fresh_host = fresh.host.clone();
    let fresh_original = OriginalWindowModelSource::from_owner(fresh.model.owner().clone())?;
    let fresh_seal = fresh_original.bind_cpu_forward_source()?;
    let fresh_plan = fresh_seal.build_plan(512)?;
    assert_ne!(fresh_plan.plan().source(), first_source);

    let mut wrong_source = model_recipe.clone();
    let alternate = if wrong_source.bundle_sha256.starts_with('a') {
        "b"
    } else {
        "a"
    };
    wrong_source.bundle_sha256.replace_range(..1, alternate);
    assert!(
        restored
            .model_drafts()
            .restore(&wrong_source, fresh_plan.model_program()?)
            .is_err()
    );
    assert!(
        restored
            .model_drafts()
            .restore(&model_recipe, fresh_seal.build_plan(1024)?.model_program()?)
            .is_err()
    );

    let fresh_draft = restored
        .model_drafts()
        .restore(&model_recipe, fresh_plan.model_program()?)?;
    let fresh_model = restored.model_drafts().freeze(fresh_draft)?;
    assert_ne!(fresh_model.service_id, model.service_id);
    assert!(restored.recipes().save_model("model", fresh_model).is_err());
    let mut wrong_range = mapping_recipe.clone();
    wrong_range.nodes = usize::MAX - 1..usize::MAX;
    assert!(
        restored
            .mapping_drafts()
            .restore(&wrong_range, fresh_model)
            .is_err()
    );
    let fresh_mapping = restored
        .mapping_drafts()
        .restore(&mapping_recipe, fresh_model)?;
    let fresh_mapping = restored.mapping_drafts().freeze(fresh_mapping)?;
    let fresh_region = restored.prepare_mapping(fresh_mapping).wait()?;
    let fresh_call =
        fresh_plan.bind_invocation(InvocationPhase::Prefill, 0, Arc::from([token]), true)?;
    let output = fresh_region.execute(
        fresh_call
            .bound_invocation()
            .call(InvocationPhase::Prefill)?,
        &saved_input,
    )?;
    assert_eq!(output.source_identity(), fresh_plan.plan().source());
    assert!(
        output
            .as_slice()
            .iter()
            .zip(&saved_expected)
            .all(|(actual, expected)| actual.to_bits() == expected.to_bits())
    );
    assert_eq!(output.as_slice().len(), saved_expected.len());
    drop(output);
    drop(fresh_region);
    drop(fresh_call);
    reopened.shutdown_blocking()?;
    drop(fresh_plan);
    drop(fresh_seal);
    drop(fresh_original);
    fresh.close()?;
    assert_eq!(
        fresh_host.arbiter.snapshot(&fresh_host.resource)?.reserved,
        0
    );
    println!(
        "MODEL_MAPPING_CPU_PASS original_source=true node_discovery=true boundary_pages=true exact_rows=1,4 decode=true adapter=true resource_estimates=true observational_pressure=true pressure_retry=true durable_recipes=true fresh_source_recovery=true retired=true"
    );
    Ok(())
}
