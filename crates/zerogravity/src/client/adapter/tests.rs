use super::*;
use crate::{
    Service,
    authoring::{AuthoringLimits, TaskBinding},
    client::ModelReference,
    context_filter::{ContextFilter, FilterAction, MatchField},
    pipelines::{
        Config, ModelInstance, Pipeline, PipelineEdge, PipelineNode, PipelinePatch, ValueKind,
    },
};

fn definition(service_id: u64) -> TaskDefinition {
    TaskDefinition {
        graph: Config {
            models: vec![ModelInstance {
                id: "writer".into(),
                target: "qwen3.5-0.8b".into(),
                source: None,
                model_config: None,
                tokenizer: None,
                snapshot: None,
                native_artifacts: None,
            }],
            pipelines: vec![Pipeline {
                name: "chat".into(),
                input: ValueKind::Text,
                output: ValueKind::Text,
                realtime: false,
                chat_context: None,
                steps: vec![PipelineNode {
                    id: "answer".into(),
                    kind: "llm".into(),
                    model: Some("writer".into()),
                }],
                links: vec![
                    PipelineEdge {
                        from: "input.value".into(),
                        to: "answer.text".into(),
                    },
                    PipelineEdge {
                        from: "answer.text".into(),
                        to: "output.value".into(),
                    },
                ],
            }],
            routes: vec![],
        },
        pipeline: "chat".into(),
        bindings: vec![TaskBinding {
            model: "writer".into(),
            reference: ModelReference {
                alias: "original".into(),
                registration_id: 17,
                service_id,
            },
        }],
    }
}

#[test]
fn owned_wire_types_preserve_original_graph_patch_and_reject_unknown_semantics() {
    let request = Command::CreateDraft {
        definition: definition(7),
    };
    let encoded = serde_json::to_value(&request).unwrap();
    let decoded: Command = serde_json::from_value(encoded.clone()).unwrap();
    assert_eq!(encoded, serde_json::to_value(decoded).unwrap());
    let patch = Command::EditDraft {
        reference: DraftRef {
            service_id: 7,
            id: 1,
            version: 1,
        },
        edits: vec![TaskEdit::Graph(PipelinePatch {
            chat_context: Some(crate::pipelines::ChatContextPatch {
                from_model: Some("writer".into()),
                stages: Some(vec![ContextFilter::Match {
                    action: FilterAction::Exclude,
                    field: MatchField::TextContains,
                    values: vec!["private".into()],
                }]),
                ..Default::default()
            }),
            ..Default::default()
        })],
    };
    let encoded = serde_json::to_value(&patch).unwrap();
    let decoded: Command = serde_json::from_value(encoded.clone()).unwrap();
    assert_eq!(encoded, serde_json::to_value(decoded).unwrap());
    assert!(serde_json::from_str::<Command>(r#"{"kind":"remove_draft","reference":{"service_id":7,"id":1,"version":1},"grants":{"author":true}}"#).is_err());
    assert!(serde_json::from_str::<PipelinePatch>(r#"{"unknown_primitive":"execute"}"#).is_err());
    let query = Query::ValidateDraft {
        reference: DraftRef {
            service_id: 7,
            id: 1,
            version: 1,
        },
    };
    let encoded = serde_json::to_value(query).unwrap();
    assert_eq!(
        encoded,
        serde_json::to_value(serde_json::from_value::<Query>(encoded.clone()).unwrap()).unwrap()
    );
}

#[test]
fn grants_deny_before_mutation_and_private_inspection_is_separate() {
    let service = Service::builder()
        .authoring_limits(AuthoringLimits {
            max_count: 2,
            ..Default::default()
        })
        .build_blocking()
        .unwrap();
    let client = service.client();
    let recipe = definition(client.shared.id);
    assert_eq!(
        client
            .restricted(Grants::default())
            .query(Query::Tasks)
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );
    let restricted = client.restricted(Grants {
        observe: true,
        ..Default::default()
    });
    assert_eq!(
        restricted
            .command(Command::CreateDraft {
                definition: recipe.clone()
            })
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );
    assert!(
        matches!(restricted.query(Query::Tasks).unwrap(), QueryResult::Tasks(tasks) if tasks.is_empty())
    );
    let draft = client.drafts().create(recipe).unwrap();
    assert_eq!(draft.id, 1);
    assert_eq!(
        restricted
            .command(Command::RemoveDraft { reference: draft })
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );
    assert_eq!(
        restricted
            .command(Command::EditDraft {
                reference: draft,
                edits: vec![TaskEdit::Bindings(vec![])]
            })
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );
    assert_eq!(client.drafts().get(draft).unwrap().bindings.len(), 1);
    let revision = client.drafts().freeze(draft).unwrap();
    assert_eq!(
        restricted
            .command(Command::PrepareTask {
                reference: revision
            })
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );
    assert_eq!(
        restricted
            .command(Command::ForgetTask {
                reference: TaskReference {
                    service_id: client.shared.id,
                    preparation_id: 1,
                    revision,
                }
            })
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );
    assert!(
        client
            .operations()
            .list(None, 1)
            .unwrap()
            .entries
            .is_empty()
    );
    assert_eq!(
        restricted
            .query(Query::Draft { reference: draft })
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );
    assert!(matches!(
        restricted
            .query(Query::ValidateDraft { reference: draft })
            .unwrap(),
        QueryResult::Validation(_)
    ));
    let detailed = client.restricted(Grants {
        observe: true,
        private_details: true,
        ..Default::default()
    });
    assert!(matches!(
        detailed.query(Query::Draft { reference: draft }).unwrap(),
        QueryResult::Draft(_)
    ));
    let QueryResult::Capabilities(capabilities) = restricted.query(Query::Capabilities).unwrap()
    else {
        panic!("capabilities")
    };
    assert_eq!(capabilities.authoring_max_count, 2);
    assert_eq!(capabilities.durability, Durability::Ephemeral);
    assert!(!capabilities.command_deduplication);
    assert!(capabilities.recipe_store.is_none());
    assert!(capabilities.durable_commands.is_empty());
    service.shutdown_blocking().unwrap();
}

#[test]
fn public_errors_hide_native_causes_and_private_grant_never_changes_safe_message() {
    let service = Service::builder().build_blocking().unwrap();
    let client = service.client();
    let restricted = client.restricted(Grants::default());
    let detailed = client.restricted(Grants {
        private_details: true,
        ..Default::default()
    });
    let failure = std::sync::Arc::new(ControlError::Service(ServiceError::new(
        409,
        "stale_registration",
        "/secret/model.gguf PRIVATE_INPUT",
    )));
    let public = restricted.error(ControlError::Shared(failure.clone()), None);
    let private = detailed.error(ControlError::Shared(failure), None);
    assert_eq!(public.code.as_ref(), "stale_registration");
    assert_eq!(public.message, private.message);
    assert!(public.private_detail.is_none());
    assert!(private.private_detail.unwrap().contains("PRIVATE_INPUT"));
    assert!(
        !serde_json::to_string(&public)
            .unwrap()
            .contains("PRIVATE_INPUT")
    );
    let core = restricted.error(
        crate::Error::InvalidInput("PRIVATE_CORE".into()).into(),
        None,
    );
    assert_eq!(core.code.as_ref(), "invalid_input");
    assert!(!core.message.contains("PRIVATE_CORE"));
    service.shutdown_blocking().unwrap();
}

#[test]
fn operation_queries_and_cancellation_cannot_access_other_native_kinds_or_services() {
    let service = Service::builder().build_blocking().unwrap();
    let foreign_service = Service::builder().build_blocking().unwrap();
    let client = service.client();
    let restricted = client.restricted(Grants {
        observe: true,
        prepare: true,
        ..Default::default()
    });
    let native = client.shared.submit_recorded(
        OperationKind::Browse,
        |_, _| Ok(()),
        |()| RetainedValue::Done,
    );
    let id = native.id().unwrap();
    assert_eq!(
        restricted
            .query(Query::Operation { id })
            .unwrap_err()
            .code
            .as_ref(),
        "operation_scope_denied"
    );
    assert_eq!(
        restricted
            .command(Command::CancelOperation { id })
            .unwrap_err()
            .code
            .as_ref(),
        "operation_scope_denied"
    );
    native.wait().unwrap();
    assert!(!client.operations().get(id).unwrap().cancellation_requested);
    let foreign = foreign_service.client().restricted(Grants {
        observe: true,
        prepare: true,
        ..Default::default()
    });
    assert!(foreign.query(Query::Operation { id }).is_err());
    assert!(foreign.command(Command::CancelOperation { id }).is_err());
    foreign_service.shutdown_blocking().unwrap();
    service.shutdown_blocking().unwrap();
}

#[test]
fn durable_recipe_save_replay_reopen_and_scopes_obey_current_grants() {
    use crate::authoring::RecipeStoreLimits;
    struct StoreDirectory(std::path::PathBuf);
    impl Drop for StoreDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let directory = std::env::temp_dir().join(format!(
        "zerogravity-adapter-recipes-{}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
    ));
    std::fs::create_dir(&directory).unwrap();
    let directory = StoreDirectory(directory);
    let path = directory.0.join("recipes.json");
    let limits = RecipeStoreLimits::default();
    let service = Service::builder()
        .recipe_store(path.clone(), limits)
        .build_blocking()
        .unwrap();
    let client = service.client();
    let recipe = definition(client.shared.id).recipe();
    let command = Command::SaveTaskRecipe {
        key: "save-chat".into(),
        recipe: recipe.clone(),
    };
    let denied = client.restricted_scoped(
        Grants {
            observe: true,
            ..Default::default()
        },
        "alpha",
    );
    assert_eq!(
        denied.command(command.clone()).unwrap_err().code.as_ref(),
        "permission_denied"
    );
    assert!(client.recipes().list().unwrap().is_empty());
    let grants = Grants {
        author: true,
        observe: true,
        ..Default::default()
    };
    let alpha = client.restricted_scoped(grants, "alpha");
    let CommandResult::SavedRecipe(first) = alpha.command(command.clone()).unwrap() else {
        panic!("saved recipe")
    };
    let CommandResult::SavedRecipe(replay) = alpha.command(command.clone()).unwrap() else {
        panic!("saved recipe")
    };
    assert_eq!(first, replay);
    assert_eq!(
        denied.command(command).unwrap_err().code.as_ref(),
        "permission_denied"
    );
    assert_eq!(
        alpha
            .query(Query::SavedRecipe { reference: first })
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );
    let QueryResult::SavedCommand(found) = alpha
        .query(Query::SavedCommand {
            key: "save-chat".into(),
        })
        .unwrap()
    else {
        panic!("command lookup")
    };
    assert_eq!(found, first);
    let mut changed = recipe.clone();
    changed.graph.models[0].target = "qwen3.5-2b".into();
    assert!(
        alpha
            .command(Command::SaveTaskRecipe {
                key: "save-chat".into(),
                recipe: changed.clone()
            })
            .is_err()
    );
    let beta = client.restricted_scoped(grants, "beta");
    let CommandResult::SavedRecipe(second) = beta
        .command(Command::SaveTaskRecipe {
            key: "save-chat".into(),
            recipe: changed,
        })
        .unwrap()
    else {
        panic!("saved recipe")
    };
    assert_ne!(first, second);
    let QueryResult::SavedRecipes(all) = alpha.query(Query::SavedRecipes).unwrap() else {
        panic!("saved recipes")
    };
    assert_eq!(all.len(), 2); // Namespaces do not provide tenant isolation.
    let QueryResult::Capabilities(capabilities) = alpha.query(Query::Capabilities).unwrap() else {
        panic!("capabilities")
    };
    assert_eq!(capabilities.recipe_store.unwrap().entries, 2);
    assert_eq!(
        capabilities.durable_commands,
        [DurableCommand::SaveTaskRecipe]
    );
    assert_eq!(capabilities.durability, Durability::Ephemeral);
    assert!(!capabilities.command_deduplication);
    service.shutdown_blocking().unwrap();
    let reopened = Service::builder()
        .recipe_store(path, limits)
        .build_blocking()
        .unwrap();
    let client = reopened.client();
    let detailed = client.restricted_scoped(
        Grants {
            observe: true,
            private_details: true,
            ..Default::default()
        },
        "alpha",
    );
    let QueryResult::SavedRecipe(restored) = detailed
        .query(Query::SavedRecipe { reference: first })
        .unwrap()
    else {
        panic!("saved recipe")
    };
    assert_eq!(
        serde_json::to_value(restored).unwrap(),
        serde_json::to_value(recipe).unwrap()
    );
    let QueryResult::SavedCommand(found) = detailed
        .query(Query::SavedCommand {
            key: "save-chat".into(),
        })
        .unwrap()
    else {
        panic!("command lookup")
    };
    assert_eq!(found, first);
    assert!(
        detailed
            .command(Command::SaveTaskRecipe {
                key: "save-chat".into(),
                recipe: definition(client.shared.id).recipe()
            })
            .is_err()
    );
    reopened.shutdown_blocking().unwrap();
}
