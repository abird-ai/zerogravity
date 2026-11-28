//! Durable CPU preparation uses original native owners, output and retirement.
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
    Client, Service,
    accelerator::program::{InvocationPhase, PlanOperation, SourceOperatorKind},
    authoring::{MappingDefinition, RevisionRef},
    client::adapter::{Command, CommandResult, Grants, Query, QueryResult},
    provider::RegionExecutionProvider,
    qwen35::source::binding::OriginalWindowModelSource,
    service::{PreparationRef, PreparationSnapshot, PreparationStatus},
};
type TestResult = Result<(), Box<dyn std::error::Error>>;

struct StoreDirectory(std::path::PathBuf);
impl StoreDirectory {
    fn new() -> std::io::Result<Self> {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "zg-durable-preparation-{}-{stamp}",
            std::process::id()
        ));
        std::fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
impl Drop for StoreDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn completed(
    client: &Client,
    reference: PreparationRef,
) -> Result<PreparationSnapshot, Box<dyn std::error::Error>> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let snapshot = client.preparation(reference)?;
        match snapshot.state {
            PreparationStatus::Succeeded(_) => return Ok(snapshot),
            PreparationStatus::Accepted | PreparationStatus::Started => {}
            other => {
                return Err(format!("unexpected durable preparation outcome: {other:?}").into());
            }
        }
        assert!(Instant::now() < deadline, "durable preparation deadline");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
#[ignore = "requires approved cached Qwen 0.8B original HF source; CPU only"]
fn cached_durable_preparation_replay_reopen_and_retirement() -> TestResult {
    let directory = StoreDirectory::new()?;
    let path = directory.0.join("recipes.json");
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
        .recipe_store(&path, Default::default())
        .build_blocking()?;
    let client = service.client();
    let model = client
        .model_drafts()
        .freeze(client.model_drafts().import(plan.model_program()?)?)?;
    let definition = MappingDefinition {
        model,
        nodes: first..first + 1,
        selected: zerogravity::cpu::region::CpuRmsProvider.selected(),
    };
    let mapping = client
        .mapping_drafts()
        .freeze(client.mapping_drafts().create(definition.clone())?)?;
    // The established native path is the control for the new durable dispatch.
    let baseline = client.prepare_mapping(mapping).wait()?;
    let width = baseline.snapshot()?.width;
    let input = (0..width)
        .map(|i| ((i % 31) as f32 - 15.0) / 16.0)
        .collect::<Vec<_>>();
    let call = plan.bind_invocation(
        InvocationPhase::Prefill,
        0,
        Arc::from([OriginalWindowModelSource::fixed_prompt_ids()[0]]),
        true,
    )?;
    let expected = baseline
        .execute(
            call.bound_invocation().call(InvocationPhase::Prefill)?,
            &input,
        )?
        .as_slice()
        .to_vec();

    let peer = client.clone();
    let (a, b) = std::thread::scope(|scope| {
        let a = scope.spawn(|| client.prepare_mapping_keyed("rms-v1", mapping));
        let b = scope.spawn(|| peer.prepare_mapping_keyed("rms-v1", mapping));
        (a.join().unwrap(), b.join().unwrap())
    });
    let accepted = a?;
    let replay = b?;
    assert_eq!(accepted.reference, replay.reference);
    assert_eq!(accepted.current_operation, replay.current_operation);
    let saved = completed(&client, accepted.reference)?;
    assert_eq!(client.regions()?.len(), 2);
    let prepared = client.region(saved.current_region.expect("current preparation"))?;
    let output = prepared.execute(
        call.bound_invocation().call(InvocationPhase::Prefill)?,
        &input,
    )?;
    assert_eq!(output.as_slice().len(), expected.len());
    assert!(
        output
            .as_slice()
            .iter()
            .zip(&expected)
            .all(|(actual, expected)| actual.to_bits() == expected.to_bits())
    );
    drop(output);

    client.mapping_drafts().remove_revision(mapping)?;
    client.model_drafts().remove_revision(model)?;
    assert_eq!(
        client.prepare_mapping_keyed("rms-v1", mapping)?.reference,
        saved.reference
    );
    let invalid = RevisionRef {
        service_id: model.service_id,
        id: u64::MAX,
    };
    assert!(client.prepare_mapping_keyed("rms-v1", invalid).is_err());
    assert!(client.recipes().save_model("rms-v1", invalid).is_err());

    let readonly = client.restricted(Grants {
        observe: true,
        ..Default::default()
    });
    assert!(
        readonly
            .command(Command::PrepareMappingKeyed {
                key: "rms-v1".into(),
                reference: mapping,
            })
            .is_err()
    );
    let QueryResult::Preparation(observed) = readonly.query(Query::Preparation {
        reference: saved.reference,
    })?
    else {
        panic!("durable preparation query");
    };
    assert_eq!(observed, saved);
    let adapter = client.restricted(Grants {
        observe: true,
        prepare: true,
        ..Default::default()
    });
    let CommandResult::Preparation(replayed) = adapter.command(Command::PrepareMappingKeyed {
        key: "rms-v1".into(),
        reference: mapping,
    })?
    else {
        panic!("durable preparation replay");
    };
    assert_eq!(replayed, saved);

    client.forget_region(prepared.reference())?;
    assert!(
        client
            .preparation(saved.reference)?
            .current_region
            .is_none()
    );
    assert!(matches!(
        client.preparation(saved.reference)?.state,
        PreparationStatus::Succeeded(_)
    ));
    drop(prepared);
    drop(baseline);
    service.shutdown_blocking()?;

    let reopened = Service::builder()
        .recipe_store(&path, Default::default())
        .build_blocking()?;
    let fresh = reopened.client();
    let historical = fresh.preparation_command("rms-v1")?;
    assert_eq!(historical.reference, saved.reference);
    assert_eq!(historical.state, saved.state);
    assert!(historical.current_operation.is_none() && historical.current_region.is_none());
    assert_eq!(fresh.prepare_mapping_keyed("rms-v1", mapping)?, historical);
    assert!(fresh.regions()?.is_empty());
    assert_eq!(fresh.reconcile_preparation(saved.reference)?, historical);
    assert!(fresh.region(saved.current_region.unwrap()).is_err());

    // A new key is an explicit new attempt through fresh Service admission.
    let fresh_model = fresh
        .model_drafts()
        .freeze(fresh.model_drafts().import(plan.model_program()?)?)?;
    let fresh_mapping = fresh
        .mapping_drafts()
        .freeze(fresh.mapping_drafts().create(MappingDefinition {
            model: fresh_model,
            ..definition
        })?)?;
    assert!(
        fresh
            .prepare_mapping_keyed("rms-v1", fresh_mapping)
            .is_err()
    );
    let rerun = fresh.prepare_mapping_keyed("rms-v2", fresh_mapping)?;
    assert_ne!(rerun.reference, saved.reference);
    let rerun = completed(&fresh, rerun.reference)?;
    let region = fresh.region(rerun.current_region.unwrap())?;
    let output = region.execute(
        call.bound_invocation().call(InvocationPhase::Prefill)?,
        &input,
    )?;
    assert!(
        output
            .as_slice()
            .iter()
            .zip(&expected)
            .all(|(actual, expected)| actual.to_bits() == expected.to_bits())
    );
    assert_eq!(output.as_slice().len(), expected.len());
    drop(output);
    drop(region);
    reopened.shutdown_blocking()?;
    drop(call);
    drop(plan);
    drop(seal);
    drop(original);
    loaded.close()?;
    assert_eq!(host.arbiter.snapshot(&host.resource)?.reserved, 0);
    println!(
        "DURABLE_PREPARATION_CPU_PASS one_attempt=true exact_native_output=true replay_after_delete=true historical_reopen=true explicit_rerun=true retired=true"
    );
    Ok(())
}
