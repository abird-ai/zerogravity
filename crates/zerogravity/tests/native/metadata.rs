//! Real admitted metadata only; numerical/provider/restore tests retain their own coverage.
use super::support::{Fixture, Oracle, READER_ENV, bounded, read_grants, run_reader, start};
#[allow(dead_code)]
#[path = "../support/qwen_source.rs"]
mod source;
#[allow(dead_code)]
#[path = "../support/qwen_source_import.rs"]
mod source_import;
use std::{path::PathBuf, time::Duration};
use zerogravity::{
    Service,
    accelerator::program::{PlanOperation, SourceOperatorKind},
    authoring::MappingDefinition,
    client::{
        ControlClient,
        adapter::{Query, TaskOperationState},
        inspection::ProgramQuery,
    },
    native::Server,
    provider::RegionExecutionProvider,
    qwen35::{LoadedQwenModel, source::binding::OriginalWindowModelSource},
    resource_arbiter::{PhysicalDeviceKey, ResourceArbiter, ResourceOwner, TransferAdmission},
};
#[tokio::test]
#[ignore = "two builds plus approved cached Qwen 0.8B HF and local GGUF fixtures; CPU only"]
async fn rich_host_minimal_reader() -> Result<(), Box<dyn std::error::Error>> {
    let reader = PathBuf::from(std::env::var_os(READER_ENV).expect(
        "set ZG_NATIVE_METADATA_READER to the separately built --no-default-features --features native test executable",
    ));
    assert!(reader.is_absolute() && reader.is_file());
    let fixture = Fixture::new();
    // Same accepted source/RMS selection as model_mapping and durable_preparation.
    let loaded = source::Loaded::open_with_chunk(
        "08",
        &source_import::canonical_root("08")?,
        true,
        1024 * 1024,
    )?;
    let original = OriginalWindowModelSource::from_owner(loaded.model.owner().clone())?;
    let seal = original.bind_cpu_forward_source()?;
    let plan = seal.build_plan(512)?;
    let first = plan
        .plan()
        .nodes()
        .iter()
        .position(|node| {
            matches!(
                &node.operation, PlanOperation::SourceOperatorTemplate { descriptor, .. }
                    if matches!(descriptor.kind(), SourceOperatorKind::Rms(_))
            )
        })
        .expect("original RMS");
    let service = Service::builder()
        .recipe_store(fixture.root.join("recipes.json"), Default::default())
        .build()
        .await?;
    let client = service.client();
    let model = client
        .model_drafts()
        .freeze(client.model_drafts().import(plan.model_program()?)?)?;
    let mapping = client
        .mapping_drafts()
        .freeze(client.mapping_drafts().create(MappingDefinition {
            model,
            nodes: first..first + 1,
            selected: zerogravity::cpu::region::CpuRmsProvider.selected(),
        })?)?;
    let saved_model = client.recipes().save_model("metadata-model", model)?;
    let saved_mapping = client.recipes().save_mapping("metadata-mapping", mapping)?;
    let accepted = client.prepare_mapping_keyed("metadata-rms", mapping)?;
    // No ManagementContext or settings/source configuration is exposed, including
    // the existing Fixture's local settings file. These are read-only grants.
    let adapter = client.restricted(read_grants());
    let direct = ControlClient::from(adapter.clone());
    let operation = bounded(async {
        loop {
            let snapshot = direct
                .operation(accepted.current_operation.unwrap())
                .await
                .unwrap();
            match &snapshot.state {
                TaskOperationState::Queued | TaskOperationState::Running => {}
                TaskOperationState::RegionSucceeded(region) => {
                    assert!(region.width > 0);
                    break snapshot;
                }
                _ => panic!("real CPU preparation must succeed"),
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    let preparation = client.preparation(accepted.reference)?;
    let region = preparation
        .current_region
        .expect("original prepared region");

    // Existing committed_checkpoint save/import path, not fabricated metadata.
    // This GGUF source is separate from the HF recording; no equivalence claim.
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/models/qwen35-0.8b");
    let gguf = LoadedQwenModel::open(&root.join("model.gguf"), &root.join("config.json"))?;
    let arbiter = ResourceArbiter::new();
    let resource = PhysicalDeviceKey::new("host", "native-metadata-checkpoint")?;
    arbiter.register(resource.clone(), 2 * 1024 * 1024 * 1024)?;
    let admission = TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("native-metadata", "checkpoint")?,
    };
    let mut session = gguf.new_reference_session()?;
    session.prefill_chunk_without_logits(&[11, 353])?;
    let path = fixture.root.join("committed.zg");
    session.save_committed_checkpoint(&path, &admission)?;
    let checkpoint = client.checkpoints().import_cpu(&gguf, &path, &admission)?;
    assert!(checkpoint.metadata.position > 0 && checkpoint.metadata.state_bytes > 0);

    // Direct adapter results are the oracle, preserving every returned identity,
    // range, byte count, source-operator descriptor and recipe field exactly.
    #[rustfmt::skip]
    let queries = vec![
        Query::Capabilities,
        Query::ModelRevision { reference: model },
        Query::ModelRevisions,
        Query::MappingRevision { reference: mapping },
        Query::MappingRevisions,
        Query::ModelNodes { reference: model,
            query: ProgramQuery { after: first.checked_sub(1), limit: 2 } },
        Query::ModelRegion { reference: model, nodes: first..first + 1, query: ProgramQuery::default() },
        Query::MappingRegion { reference: mapping, query: ProgramQuery::default() },
        Query::SavedModelRecipe { reference: saved_model },
        Query::SavedMappingRecipe { reference: saved_mapping },
        Query::SavedRecord { reference: saved_model },
        Query::SavedRecord { reference: saved_mapping },
        Query::Region { reference: region },
        Query::Regions,
        Query::RegionResourceEstimate { reference: region, rows: 1 },
        Query::Preparation { reference: preparation.reference },
        Query::PreparationCommand { key: "metadata-rms".into() },
        Query::Preparations {},
        Query::Checkpoint { reference: checkpoint.reference },
        Query::Checkpoints {},
    ];
    let reads = queries
        .into_iter()
        .map(|query| adapter.query(query.clone()).map(|result| (query, result)))
        .collect::<Result<Vec<_>, _>>()?;
    let oracle: Oracle = (reads, operation);
    let endpoint = fixture.endpoint();
    let host = start(Server::from_adapter(adapter), &endpoint).await;
    run_reader(
        &reader,
        &endpoint,
        &fixture.root.join("reads.json"),
        &oracle,
    )
    .await;
    bounded(host.shutdown()).await?;
    bounded(service.shutdown()).await?;
    drop(plan);
    drop(seal);
    drop(original);
    loaded.close()?;
    println!(
        "NATIVE_UNLIKE_METADATA_PASS real_region=true real_checkpoint=true minimal_typed_reads=true"
    );
    Ok(())
}
