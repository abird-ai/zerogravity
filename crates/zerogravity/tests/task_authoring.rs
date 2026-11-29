//! Existing authorized CPU source: task recipes, adapter retention and original runs.
#![cfg(all(feature = "cpu", feature = "model-qwen35", feature = "text"))]

use std::{
    error::Error,
    io,
    task::Poll,
    time::{Duration, Instant},
};
use zerogravity::{
    Service,
    authoring::{RecipeRef, TaskBinding, TaskEdit, TaskRecipe},
    client::{
        ModelReference, ObservationKind, ResourceQuery, RunResult, TaskSnapshot, UsageScope,
        adapter::{Command, CommandResult, Grants, Query, QueryResult, TaskOperationState},
    },
    models::ModelLoadRequest,
    pipelines::{self, PipelinePatch},
    run::{
        config::{RunOverrides, resolve},
        cpu::Plan,
    },
    run_policy::{Backend, Origin},
};

type TestResult<T> = Result<T, Box<dyn Error>>;
fn unexpected(message: &str) -> Box<dyn Error> {
    io::Error::other(message).into()
}
struct Evidence {
    original_version: u64,
    edited_version: u64,
    stale_code: String,
    snapshot: TaskSnapshot,
    adapter_snapshot: TaskSnapshot,
    model: ModelReference,
    first: RunResult,
    baseline: RunResult,
    task: RunResult,
    streamed: RunResult,
    delivered: String,
    forgotten: String,
    retained: bool,
    retired: String,
    observed_preparation: bool,
    counters_advanced: bool,
}

struct RecipeDirectory(std::path::PathBuf);
impl Drop for RecipeDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn review_graph() -> TestResult<pipelines::Config> {
    let graph = pipelines::parse_document(
        br#"
schema: zerogravity.pipeline.v1
model:
  - id: writer
    target: qwen3.5-0.8b
  - id: reviewer
    target: qwen3.5-0.8b
pipeline:
  - name: review
    input: text
    output: text
    step:
      - id: draft
        kind: llm
        model: writer
      - id: review
        kind: llm
        model: reviewer
    link:
      - from: input.value
        to: draft.text
      - from: draft.text
        to: review.text
      - from: review.text
        to: output.value
"#,
    )?
    .check()?
    .config;
    Ok(graph)
}
fn save_then_close(path: std::path::PathBuf, recipe: TaskRecipe) -> TestResult<RecipeRef> {
    let service = Service::builder()
        .recipe_store(path, Default::default())
        .build_blocking()?;
    let result = (|| -> TestResult<RecipeRef> {
        let client = service.client();
        let adapter = client.restricted(Grants {
            author: true,
            ..Default::default()
        });
        let command = Command::SaveTaskRecipe {
            key: "review-v1".into(),
            recipe,
        };
        let command: Command = serde_json::from_slice(&serde_json::to_vec(&command)?)?;
        let CommandResult::SavedRecipe(reference) = adapter.command(command.clone())? else {
            return Err(unexpected(
                "recipe save did not return its durable reference",
            ));
        };
        let CommandResult::SavedRecipe(replayed) = adapter.command(command)? else {
            return Err(unexpected(
                "recipe replay did not return its original result",
            ));
        };
        if reference != replayed {
            return Err(unexpected("same command key created another recipe"));
        }
        Ok(reference)
    })();
    let cleanup = service.shutdown_blocking();
    let reference = result?;
    cleanup?;
    Ok(reference)
}

#[test]
#[ignore = "existing authorized local Qwen 0.8B GGUF; run alone; no download"]
fn cached_cpu_task_authoring_adapter_recovery_run_stream_and_retirement() {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let directory = RecipeDirectory(
        std::env::temp_dir().join(format!("zg-task-recipes-{}-{nonce}", std::process::id())),
    );
    std::fs::create_dir(&directory.0).unwrap();
    let path = directory.0.join("recipes.json");
    let graph = review_graph().unwrap();
    let mut initial = graph.clone();
    initial.pipelines[0].steps.truncate(1);
    initial.pipelines[0].links = vec![
        pipelines::PipelineEdge {
            from: "input.value".into(),
            to: "draft.text".into(),
        },
        pipelines::PipelineEdge {
            from: "draft.text".into(),
            to: "output.value".into(),
        },
    ];
    let saved = save_then_close(
        path.clone(),
        TaskRecipe {
            graph: initial,
            pipeline: "review".into(),
        },
    )
    .unwrap();
    let service = Service::builder()
        .recipe_store(path, Default::default())
        .build_blocking()
        .unwrap();
    let client = service.client();
    let result = (|| -> TestResult<Evidence> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let source = root.join("../../target/models/qwen35-0.8b/model.gguf");
        let input = "Continue: 1, 2, 3,";
        let request = resolve(
            None,
            RunOverrides {
                model: Some(source.to_string_lossy().into_owned()),
                backend: Some(Backend::Cpu),
                task: pipelines::TaskDoc {
                    prompt: Some(input.into()),
                    context: Some(64),
                    max_tokens: Some(2),
                    raw: Some(true),
                    prefill_chunk: Some(7),
                    ..Default::default()
                },
                ..Default::default()
            },
            root,
            Origin::Caller,
        )?;
        let plan = Plan::new(request, zerogravity::devices::discover()?)?;
        plan.require_proposal()?;
        let mut models = client
            .load_routes(ModelLoadRequest::CpuPlanned(plan))
            .wait()?;
        if models.len() != 1 {
            return Err(unexpected("expected one exact loaded model"));
        }
        let model = models.remove(0);
        let reference = model.reference();
        let adapter = client.restricted(Grants {
            observe: true,
            author: true,
            prepare: true,
            activate: false,
            private_details: false,

            ..Grants::default()
        });
        let reader = client.restricted(Grants {
            observe: true,
            private_details: true,
            ..Default::default()
        });
        let QueryResult::SavedRecipe(recipe) =
            reader.query(Query::SavedRecipe { reference: saved })?
        else {
            return Err(unexpected("reopened store did not recover the recipe"));
        };
        let QueryResult::SavedCommand(replayed) = reader.query(Query::SavedCommand {
            key: "review-v1".into(),
        })?
        else {
            return Err(unexpected(
                "reopened store did not recover the command result",
            ));
        };
        if saved != replayed {
            return Err(unexpected("reopened command changed its result"));
        }
        let create = Command::CreateDraft {
            definition: recipe.bind(vec![
                TaskBinding {
                    model: "writer".into(),
                    reference: reference.clone(),
                },
                TaskBinding {
                    model: "reviewer".into(),
                    reference: reference.clone(),
                },
            ]),
        };
        let create: Command = serde_json::from_slice(&serde_json::to_vec(&create)?)?;
        let response: CommandResult =
            serde_json::from_slice(&serde_json::to_vec(&adapter.command(create)?)?)?;
        let CommandResult::Draft(original) = response else {
            return Err(unexpected(
                "draft command did not return its exact reference",
            ));
        };
        let edited = client.drafts().edit(
            original,
            vec![TaskEdit::Graph(PipelinePatch {
                name: Some("review".into()),
                steps: Some(graph.pipelines[0].steps.clone()),
                links: Some(graph.pipelines[0].links.clone()),
                ..Default::default()
            })],
        )?;
        let stale_code = match client.drafts().freeze(original) {
            Err(error) => error.into_service().code.to_owned(),
            Ok(_) => return Err(unexpected("stale draft freeze succeeded")),
        };
        let CommandResult::Revision(revision) =
            adapter.command(Command::FreezeDraft { reference: edited })?
        else {
            return Err(unexpected("freeze did not return a revision"));
        };
        let QueryResult::ObservationStart(cursor) = adapter.query(Query::ObservationStart)? else {
            return Err(unexpected("observation start did not return a cursor"));
        };
        let before = client.resources().inspect(ResourceQuery::default())?;
        let before = before
            .scheduler
            .ok_or_else(|| unexpected("loaded scheduler is absent"))?;
        let CommandResult::Accepted(id) = adapter.command(Command::PrepareTask {
            reference: revision,
        })?
        else {
            return Err(unexpected("preparation was not accepted"));
        };
        // Adapter dispatch has dropped its native operation observer.
        let deadline = Instant::now() + Duration::from_secs(30);
        let snapshot = loop {
            let query: Query =
                serde_json::from_slice(&serde_json::to_vec(&Query::Operation { id })?)?;
            let response: QueryResult =
                serde_json::from_slice(&serde_json::to_vec(&adapter.query(query)?)?)?;
            match response {
                QueryResult::Operation(operation) => match operation.state {
                    TaskOperationState::Succeeded(snapshot) => break snapshot,
                    TaskOperationState::BindingSucceeded(_) => {
                        return Err(unexpected("task preparation returned a binding"));
                    }
                    TaskOperationState::ManagementSucceeded(_)
                    | TaskOperationState::RunSucceeded(_) => {
                        return Err(unexpected(
                            "task preparation returned another operation result",
                        ));
                    }
                    #[cfg(all(feature = "cache", target_os = "linux"))]
                    TaskOperationState::RegionSucceeded(_) => {
                        return Err(unexpected("task preparation returned a region"));
                    }
                    TaskOperationState::Failed(error) => return Err(error.into()),
                    TaskOperationState::Expired { .. } => {
                        return Err(unexpected("preparation result expired"));
                    }
                    TaskOperationState::Queued | TaskOperationState::Running => {}
                },
                _ => return Err(unexpected("operation query returned another payload")),
            }
            if Instant::now() >= deadline {
                return Err(unexpected("preparation did not finish before deadline"));
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let task = client.task(snapshot.reference)?;
        let QueryResult::Task(adapter_snapshot) = adapter.query(Query::Task {
            reference: snapshot.reference,
        })?
        else {
            return Err(unexpected("task query did not return retained preparation"));
        };
        let first = model.run(input).chat(false).max_tokens(2).wait()?;
        let baseline = model.run(first.text()).chat(false).max_tokens(2).wait()?;
        let answer = task.run(input).max_tokens(2).wait()?;
        let mut stream = task.run(input).max_tokens(2).stream_blocking()?;
        let mut delivered = String::new();
        loop {
            match stream.poll_next_timeout(Duration::from_secs(30)) {
                Poll::Pending => {}
                Poll::Ready(Some(event)) => {
                    let event = event?;
                    if let Some(delta) = event.text_delta() {
                        delivered.push_str(delta);
                    }
                }
                Poll::Ready(None) => break,
            }
        }
        let streamed = stream.wait()?;
        let QueryResult::Observations(page) = adapter.query(Query::Observations {
            cursor,
            limit: zerogravity::client::MAX_OBSERVATION_PAGE,
        })?
        else {
            return Err(unexpected("observation query returned another payload"));
        };
        let observed_preparation = page.missed == 0
            && page.events.iter().any(|event| {
                matches!(&event.kind, ObservationKind::OperationFinished {
                id: observed, kind: zerogravity::service::OperationKind::PrepareTask, success: true,
            } if *observed == id)
            });
        let QueryResult::ResourceInspection(after) = adapter.query(Query::ResourceInspection {
            query: ResourceQuery::default(),
        })?
        else {
            return Err(unexpected("resource query returned another payload"));
        };
        let after = after
            .scheduler
            .ok_or_else(|| unexpected("loaded scheduler disappeared"))?;
        let native = client
            .runtime()
            .scheduler_snapshot()?
            .ok_or_else(|| unexpected("original scheduler disappeared"))?;
        if after.counters != native.counters || after.queue.pending != native.queue.pending {
            return Err(unexpected(
                "resource projection differs from original idle scheduler",
            ));
        }
        let counters_advanced = after.counters.completed > before.counters.completed
            && after.counters.output_tokens > before.counters.output_tokens;
        adapter.command(Command::ForgetTask {
            reference: snapshot.reference,
        })?;
        let forgotten = match client.task(snapshot.reference) {
            Err(error) => error.into_service().code.to_owned(),
            Ok(_) => return Err(unexpected("forgotten preparation was reconstructed")),
        };
        let retained = task.inspect()?.reference == snapshot.reference;
        client.unload(reference.clone()).wait()?;
        let retired = match task.run(input).max_tokens(2).wait() {
            Err(error) => error.code.to_owned(),
            Ok(_) => return Err(unexpected("retired model was silently rebound")),
        };
        Ok(Evidence {
            original_version: original.version,
            edited_version: edited.version,
            stale_code,
            snapshot,
            adapter_snapshot,
            model: reference,
            first,
            baseline,
            task: answer,
            streamed,
            delivered,
            forgotten,
            retained,
            retired,
            observed_preparation,
            counters_advanced,
        })
    })();
    // Join cleanup before propagating any operation failure or checking evidence.
    let cleanup = service.shutdown_blocking();
    let evidence = result.unwrap();
    cleanup.unwrap();
    assert_eq!(evidence.edited_version, evidence.original_version + 1);
    assert_eq!(evidence.stale_code, "stale_draft_version");
    assert_eq!(evidence.snapshot, evidence.adapter_snapshot);
    assert_eq!(evidence.snapshot.stages.len(), 2);
    assert_eq!(evidence.snapshot.stages[0].id, "draft");
    assert_eq!(evidence.snapshot.stages[1].id, "review");
    for stage in &evidence.snapshot.stages {
        assert_eq!(stage.model, evidence.model);
    }
    assert!(evidence.first.usage().prompt_tokens > 7);
    for answer in [&evidence.task, &evidence.streamed] {
        assert_eq!(answer.text(), evidence.baseline.text());
        assert_eq!(answer.finish_reason, evidence.baseline.finish_reason);
        assert_eq!(answer.model, evidence.model);
        assert_eq!(answer.task, Some(evidence.snapshot.reference));
        assert_eq!(answer.usage().scope, UsageScope::FinalStage);
        assert_eq!(
            answer.usage().prompt_tokens,
            evidence.baseline.usage().prompt_tokens
        );
        assert_eq!(
            answer.usage().cached_prompt_tokens,
            evidence.baseline.usage().cached_prompt_tokens
        );
        assert_eq!(
            answer.usage().completion_tokens,
            evidence.baseline.usage().completion_tokens
        );
    }
    assert_eq!(evidence.delivered, evidence.baseline.text());
    assert_eq!(evidence.forgotten, "prepared_task_unavailable");
    assert!(evidence.retained);
    assert_eq!(evidence.retired, "stale_registration");
    assert!(evidence.observed_preparation);
    assert!(evidence.counters_advanced);
    assert!(client.inspect().unwrap().runtime.status.closed);
}
