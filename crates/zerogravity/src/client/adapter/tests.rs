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
fn activation_commands_require_separate_grant_and_keep_strict_wire_contracts() {
    let service = Service::embedded_blocking().unwrap();
    let client = service.client();
    let task = TaskReference {
        service_id: client.shared.id,
        preparation_id: 1,
        revision: RevisionRef {
            service_id: client.shared.id,
            id: 1,
        },
    };
    let binding = TaskBindingReference {
        service_id: client.shared.id,
        name: "assistant".into(),
        generation: 0,
    };
    let preparer = client.restricted(Grants {
        observe: true,
        author: true,
        prepare: true,
        ..Default::default()
    });
    let commands = [
        Command::ActivateTask {
            name: "assistant".into(),
            reference: task,
            expected_generation: 0,
        },
        Command::DeactivateTask {
            reference: binding.clone(),
        },
        Command::ActivateTaskKeyed {
            key: "publish".into(),
            name: "assistant".into(),
            reference: task,
            expected_generation: 0,
        },
        Command::DeactivateTaskKeyed {
            key: "retire".into(),
            reference: binding,
        },
        Command::ReconcileActivation {
            reference: ActivationRef {
                store_id: [1; 16],
                id: 1,
            },
        },
    ];
    for command in commands {
        let encoded = serde_json::to_value(&command).unwrap();
        let decoded: Command = serde_json::from_value(encoded.clone()).unwrap();
        assert_eq!(encoded, serde_json::to_value(decoded).unwrap());
        let mut injected = encoded;
        injected["grant"] = true.into();
        assert!(serde_json::from_value::<Command>(injected).is_err());
        assert_eq!(
            preparer.command(command).unwrap_err().code.as_ref(),
            "permission_denied"
        );
    }
    assert!(client.task_bindings().unwrap().is_empty());
    let QueryResult::TaskBinding(absent) = preparer
        .query(Query::TaskBinding {
            name: "assistant".into(),
        })
        .unwrap()
    else {
        panic!("task binding")
    };
    assert_eq!(absent.reference.generation, 0);
    assert_eq!(absent.task, None);
    let encoded = serde_json::to_value(&absent).unwrap();
    assert_eq!(
        serde_json::from_value::<TaskBindingSnapshot>(encoded).unwrap(),
        absent
    );
    let QueryResult::Capabilities(capabilities) = preparer.query(Query::Capabilities).unwrap()
    else {
        panic!("capabilities")
    };
    assert!(capabilities.task_activation);
    assert!(!capabilities.grants.activate);
    service.shutdown_blocking().unwrap();
}

#[test]
fn cancellation_uses_the_original_operation_publication_or_preparation_grant() {
    use std::sync::{atomic::Ordering, mpsc};
    let service = Service::embedded_blocking().unwrap();
    let client = service.client();
    let (started, ready) = mpsc::channel();
    let (release, released) = mpsc::channel();
    let operation = client.shared.submit_recorded(
        OperationKind::ActivateTask,
        move |_, cancel| -> crate::service::Result<TaskBindingSnapshot> {
            started.send(()).unwrap();
            released.recv().unwrap();
            assert!(cancel.load(Ordering::Acquire));
            Err(ServiceError::new(499, "cancelled", "task activation was cancelled").into())
        },
        |binding| RetainedValue::TaskBinding(binding.clone()),
    );
    let id = operation.id().unwrap();
    ready.recv().unwrap();
    let preparer = client.restricted(Grants {
        prepare: true,
        ..Default::default()
    });
    assert_eq!(
        preparer
            .command(Command::CancelOperation { id })
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );
    assert!(!client.operations().get(id).unwrap().cancellation_requested);
    let publisher = client.restricted(Grants {
        activate: true,
        ..Default::default()
    });
    assert!(matches!(
        publisher.command(Command::CancelOperation { id }).unwrap(),
        CommandResult::Cancellation(Cancellation::Requested)
    ));
    release.send(()).unwrap();
    assert_eq!(operation.wait().unwrap_err().into_service().status, 499);

    let operation = client.shared.submit_recorded(
        OperationKind::PrepareTask,
        |_, _| Ok(()),
        |_| RetainedValue::Done,
    );
    let id = operation.id().unwrap();
    operation.wait().unwrap();
    assert_eq!(
        publisher
            .command(Command::CancelOperation { id })
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );
    service.shutdown_blocking().unwrap();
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
    assert_eq!(
        capabilities.program_inspection.is_some(),
        cfg!(all(
            feature = "cache",
            any(target_os = "linux", target_os = "macos")
        ))
    );
    assert_eq!(
        capabilities.checkpoint_inspection,
        cfg!(all(
            feature = "cpu",
            feature = "model-qwen35",
            feature = "state-checkpoint"
        ))
    );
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
        "permission_denied"
    );
    assert_eq!(
        restricted
            .command(Command::CancelOperation { id })
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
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
    let query = Query::SavedRecord { reference: first };
    let encoded = serde_json::to_value(&query).unwrap();
    let decoded: Query = serde_json::from_value(encoded.clone()).unwrap();
    assert_eq!(encoded, serde_json::to_value(decoded).unwrap());
    let mut injected = encoded;
    injected["source_authority"] = 7.into();
    assert!(serde_json::from_value::<Query>(injected).is_err());
    for grants in [
        Grants {
            observe: true,
            ..Default::default()
        },
        Grants {
            private_details: true,
            ..Default::default()
        },
    ] {
        assert_eq!(
            client
                .restricted(grants)
                .query(query.clone())
                .unwrap_err()
                .code
                .as_ref(),
            "permission_denied"
        );
    }
    let detailed = client.restricted(Grants {
        observe: true,
        private_details: true,
        ..Default::default()
    });
    let encoded = serde_json::to_value(detailed.query(query).unwrap()).unwrap();
    let decoded: QueryResult = serde_json::from_value(encoded.clone()).unwrap();
    assert_eq!(encoded, serde_json::to_value(&decoded).unwrap());
    let QueryResult::SavedRecord(StoredRecipe::Task(observed)) = decoded else {
        panic!("saved task record")
    };
    assert_eq!(
        serde_json::to_value(observed).unwrap(),
        serde_json::to_value(&recipe).unwrap()
    );
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    {
        // A prior key must conflict before this foreign, nonexistent ref is resolved.
        let foreign = RevisionRef {
            service_id: client.shared.id.wrapping_add(1),
            id: u64::MAX,
        };
        for command in [
            Command::SaveModelRecipe {
                key: "save-chat".into(),
                reference: foreign,
            },
            Command::SaveMappingRecipe {
                key: "save-chat".into(),
                reference: foreign,
            },
        ] {
            assert_eq!(
                denied.command(command.clone()).unwrap_err().code.as_ref(),
                "permission_denied"
            );
            assert_eq!(
                alpha.command(command).unwrap_err().code.as_ref(),
                "command_conflict"
            );
        }
        let detailed = client.restricted(Grants {
            observe: true,
            private_details: true,
            ..Default::default()
        });
        for query in [
            Query::SavedModelRecipe { reference: first },
            Query::SavedMappingRecipe { reference: first },
        ] {
            assert_eq!(
                alpha.query(query.clone()).unwrap_err().code.as_ref(),
                "permission_denied"
            );
            assert_eq!(
                detailed.query(query).unwrap_err().code.as_ref(),
                "wrong_recipe_kind"
            );
        }
        assert_eq!(client.recipes().list().unwrap(), [first]);
    }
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
    let durable_commands = vec![
        DurableCommand::SaveTaskRecipe,
        DurableCommand::ActivateTask,
        DurableCommand::DeactivateTask,
    ];
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    let durable_commands = {
        let mut commands = durable_commands;
        commands.extend([
            DurableCommand::SaveModelRecipe,
            DurableCommand::SaveMappingRecipe,
        ]);
        commands
    };
    #[cfg(all(
        feature = "cpu",
        feature = "cache",
        any(target_os = "linux", target_os = "macos")
    ))]
    let durable_commands = {
        let mut commands = durable_commands;
        commands.push(DurableCommand::PrepareMapping);
        commands
    };
    assert_eq!(capabilities.durable_commands, durable_commands);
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

#[test]
fn observation_queries_enforce_grants_cursor_scope_bounds_and_retained_gaps() {
    use crate::client::observations::ObservationKind;
    let service = Service::builder().build_blocking().unwrap();
    let client = service.client();
    let denied = client.restricted(Grants::default());
    let cursor = ObservationCursor {
        service_id: client.shared.id,
        next_sequence: 0,
    };
    for query in [
        Query::ObservationStart,
        Query::Observations { cursor, limit: 1 },
        Query::ResourceInspection {
            query: ResourceQuery::default(),
        },
    ] {
        assert_eq!(
            denied.query(query).unwrap_err().code.as_ref(),
            "permission_denied"
        );
    }
    let observer = client.restricted(Grants {
        observe: true,
        ..Default::default()
    });
    let QueryResult::ObservationStart(start) = observer.query(Query::ObservationStart).unwrap()
    else {
        panic!("observation cursor")
    };
    assert!(
        observer
            .query(Query::Observations {
                cursor: ObservationCursor {
                    service_id: start.service_id + 1,
                    ..start
                },
                limit: 1
            })
            .is_err()
    );
    assert!(
        observer
            .query(Query::Observations {
                cursor: ObservationCursor {
                    next_sequence: start.next_sequence + 1,
                    ..start
                },
                limit: 1
            })
            .is_err()
    );
    for limit in [0, MAX_OBSERVATION_PAGE + 1] {
        assert!(
            observer
                .query(Query::Observations {
                    cursor: start,
                    limit
                })
                .is_err()
        );
    }
    // Start before inspecting current owners; a later completion remains replayable.
    observer
        .query(Query::ResourceInspection {
            query: ResourceQuery::default(),
        })
        .unwrap();
    let operation = client.shared.submit_recorded(
        OperationKind::Browse,
        |_, _| Ok(()),
        |()| RetainedValue::Done,
    );
    let id = operation.id().unwrap();
    operation.wait().unwrap();
    let page = observer
        .query(Query::Observations {
            cursor: start,
            limit: 1,
        })
        .unwrap();
    let encoded = serde_json::to_vec(&page).unwrap();
    let QueryResult::Observations(page) = serde_json::from_slice::<QueryResult>(&encoded).unwrap()
    else {
        panic!("observation page")
    };
    assert_eq!(page.missed, 0);
    assert!(
        matches!(&page.events[0].kind, ObservationKind::OperationFinished {
        id: finished, kind: OperationKind::Browse, success: true,
    } if *finished == id)
    );
    assert_eq!(client.operational().snapshot().entries().len(), 1);
    let failed = client.shared.submit_recorded(
        OperationKind::Browse,
        |_, _| -> crate::service::Result<()> {
            Err(ServiceError::new(409, "private_fixture", "PRIVATE_CAUSE/source.gguf").into())
        },
        |()| RetainedValue::Done,
    );
    failed.wait().unwrap_err();
    let failure_page = observer
        .query(Query::Observations {
            cursor: page.next,
            limit: 1,
        })
        .unwrap();
    assert!(
        !serde_json::to_string(&failure_page)
            .unwrap()
            .contains("PRIVATE_CAUSE")
    );
    let QueryResult::Observations(failure_page) = failure_page else {
        panic!("observation page")
    };
    assert!(matches!(
        &failure_page.events[0].kind,
        ObservationKind::OperationFinished { success: false, .. }
    ));
    for _ in 0..OBSERVATION_CAPACITY + 1 {
        client
            .shared
            .runtime
            .control()
            .emit(crate::control::ControlEventKind::RequestAccepted {
                registration_id: 17,
            });
    }
    let QueryResult::Observations(lagged) = observer
        .query(Query::Observations {
            cursor: start,
            limit: 5,
        })
        .unwrap()
    else {
        panic!("observation page")
    };
    assert_eq!(lagged.events.len(), 5);
    assert!(lagged.missed > 0);
    assert!(lagged.more);
    assert!(lagged.next.next_sequence > start.next_sequence);
    let OperationState::Completed(retained) = client.operations().get(id).unwrap().state else {
        panic!("original terminal result remains retained")
    };
    assert!(matches!(retained.as_ref(), Ok(RetainedValue::Done)));
    service.shutdown_blocking().unwrap();
}

#[test]
fn resource_inspection_projects_original_limits_ledger_and_safe_metadata() {
    use crate::resource_arbiter::{
        AllocationClass, AllocationRequest, PhysicalDeviceKey, ResourceOwner,
    };
    let service = Service::builder().build_blocking().unwrap();
    let client = service.client();
    let observer = client.restricted(Grants {
        observe: true,
        ..Default::default()
    });
    let arbiter = client.shared.runtime.engine.resources();
    let key = PhysicalDeviceKey::new(
        "adapter-inspection",
        &format!("service-{}", client.shared.id),
    )
    .unwrap();
    arbiter.register(key.clone(), 4096).unwrap();
    let lease = arbiter
        .admit(
            &key,
            ResourceOwner::new("PRIVATE_OWNER/source.gguf", "PRIVATE_SESSION").unwrap(),
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: 32,
            }],
        )
        .unwrap();
    client.operational().append(crate::operational::Entry::new(
        crate::operational::Level::Error,
        crate::operational::Component::Control,
        "PRIVATE_CORRELATION".into(),
        "PRIVATE_DIAGNOSTIC/source.gguf",
    ));
    let result = observer
        .query(Query::ResourceInspection {
            query: ResourceQuery::default(),
        })
        .unwrap();
    let encoded = serde_json::to_vec(&result).unwrap();
    let wire = String::from_utf8(encoded.clone()).unwrap();
    for private in [
        "PRIVATE_OWNER",
        "PRIVATE_SESSION",
        "PRIVATE_CORRELATION",
        "PRIVATE_DIAGNOSTIC",
    ] {
        assert!(!wire.contains(private));
    }
    let QueryResult::ResourceInspection(sample) =
        serde_json::from_slice::<QueryResult>(&encoded).unwrap()
    else {
        panic!("resources")
    };
    assert_eq!(sample.service_id, client.shared.id);
    assert_eq!(
        serde_json::to_value(&sample.configured_limits).unwrap(),
        serde_json::to_value(client.shared.runtime.engine.limits()).unwrap()
    );
    assert_eq!(
        sample.scheduler.is_some(),
        client
            .shared
            .runtime
            .scheduler_snapshot()
            .unwrap()
            .is_some()
    );
    assert!(sample.ledger.entries.len() <= ResourceQuery::default().limit);
    let row = sample
        .ledger
        .entries
        .iter()
        .find(|row| row.key == key)
        .expect("fixture budget in first page");
    let original = arbiter.snapshot(&key).unwrap();
    assert_eq!(row.limit_bytes, original.limit);
    assert_eq!(row.reserved_bytes, original.reserved);
    assert_eq!(row.remaining_bytes, original.remaining);
    assert_eq!(row.reservations, original.reservations);
    assert_eq!(row.fenced, original.fenced);
    assert_eq!(row.per_class, original.per_class);
    for limit in [0, ResourceQuery::MAX_PAGE + 1] {
        assert!(
            observer
                .query(Query::ResourceInspection {
                    query: ResourceQuery { after: None, limit }
                })
                .is_err()
        );
    }
    let QueryResult::Capabilities(capabilities) = observer.query(Query::Capabilities).unwrap()
    else {
        panic!("capabilities")
    };
    assert_eq!(
        capabilities.resource_operations,
        [
            ResourceOperation::Inspect,
            #[cfg(all(
                feature = "cpu",
                feature = "cache",
                any(target_os = "linux", target_os = "macos")
            ))]
            ResourceOperation::EstimatePreparedRegion,
        ]
    );
    assert_eq!(capabilities.resource_max_page, ResourceQuery::MAX_PAGE);
    assert_eq!(
        capabilities.observations.stream,
        ObservationStream::ControlInvalidations
    );
    assert_eq!(
        capabilities.observations.retained_events,
        OBSERVATION_CAPACITY
    );
    assert_eq!(capabilities.observations.max_page, MAX_OBSERVATION_PAGE);
    drop(lease);
    service.shutdown_blocking().unwrap();
}

#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
#[test]
fn imported_model_and_mapping_wire_lifecycles_deny_before_native_domain_checks() {
    use crate::provider::{ExecutionMode, ProviderKind, SelectedMode};
    let service = Service::builder().build_blocking().unwrap();
    let client = service.client();
    let task = client
        .drafts()
        .create(definition(client.shared.id))
        .unwrap();
    let task_revision = client.drafts().freeze(task).unwrap();
    let mapping = MappingDefinition {
        model: task_revision,
        nodes: 0..1,
        selected: SelectedMode {
            provider: ProviderKind::Cpu,
            mode: ExecutionMode::Portable,
        },
    };
    let denied = client.restricted(Grants::default());
    let commands = vec![
        Command::CreateMappingDraft {
            definition: mapping.clone(),
        },
        Command::EditMappingDraft {
            reference: task,
            edits: vec![MappingEdit::Replace(mapping.clone())],
        },
        Command::FreezeModelDraft { reference: task },
        Command::DeriveModelDraft {
            reference: task_revision,
        },
        Command::RemoveModelDraft { reference: task },
        Command::RemoveModelRevision {
            reference: task_revision,
        },
        Command::FreezeMappingDraft { reference: task },
        Command::DeriveMappingDraft {
            reference: task_revision,
        },
        Command::RemoveMappingDraft { reference: task },
        Command::RemoveMappingRevision {
            reference: task_revision,
        },
    ];
    let author = client.restricted(Grants {
        author: true,
        observe: true,
        ..Default::default()
    });
    for command in commands {
        let encoded = serde_json::to_vec(&command).unwrap();
        let decoded: Command = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(
            denied.command(decoded).unwrap_err().code.as_ref(),
            "permission_denied"
        );
        // A valid task reference never becomes a model or mapping through a wire tag.
        assert!(author.command(command).is_err());
        assert!(client.drafts().get(task).is_ok());
        assert!(client.drafts().revision(task_revision).is_ok());
    }
    for query in [
        Query::ModelDraft { reference: task },
        Query::ModelValidation { reference: task },
        Query::ModelRevision {
            reference: task_revision,
        },
        Query::ModelRevisions,
        Query::MappingDraft { reference: task },
        Query::MappingValidation { reference: task },
        Query::MappingRevision {
            reference: task_revision,
        },
        Query::MappingRevisions,
    ] {
        assert_eq!(
            denied.query(query).unwrap_err().code.as_ref(),
            "permission_denied"
        );
    }
    assert!(author.query(Query::ModelDraft { reference: task }).is_err());
    assert!(
        author
            .query(Query::MappingRevision {
                reference: task_revision
            })
            .is_err()
    );
    assert!(
        matches!(author.query(Query::ModelRevisions).unwrap(), QueryResult::ModelRevisions(refs) if refs.is_empty())
    );
    assert!(
        matches!(author.query(Query::MappingRevisions).unwrap(), QueryResult::MappingRevisions(refs) if refs.is_empty())
    );
    assert!(
        serde_json::from_str::<Command>(
            r#"{"kind":"import_model","source":"/private/model.gguf","program":{}}"#
        )
        .is_err()
    );
    let QueryResult::Capabilities(capabilities) = author.query(Query::Capabilities).unwrap() else {
        panic!("capabilities")
    };
    assert!(
        capabilities
            .definition_domains
            .contains(&DefinitionDomain::ImportedModel)
    );
    assert!(
        capabilities
            .definition_domains
            .contains(&DefinitionDomain::Mapping)
    );
    assert_eq!(
        capabilities.program_inspection,
        Some(ProgramInspectionCapabilities {
            immutable_model_revisions: true,
            private_details_required: true,
            max_page: MAX_PROGRAM_PAGE,
            max_metadata_bytes: MAX_PROGRAM_METADATA_BYTES,
            max_node_ports: MAX_PROGRAM_PORTS,
            max_node_operands: MAX_PROGRAM_OPERANDS,
            max_name_bytes: MAX_PROGRAM_NAME_BYTES,
            max_parameter_rank: MAX_PROGRAM_PARAMETER_RANK,
        })
    );
    #[cfg(feature = "cpu")]
    {
        let region = RegionReference {
            service_id: client.shared.id,
            preparation_id: 1,
            revision: task_revision,
        };
        for command in [
            Command::PrepareMapping {
                reference: task_revision,
            },
            Command::PrepareMappingKeyed {
                key: "prepare".into(),
                reference: task_revision,
            },
            Command::ForgetRegion { reference: region },
        ] {
            assert_eq!(
                author.command(command).unwrap_err().code.as_ref(),
                "permission_denied"
            );
        }
        assert_eq!(
            denied
                .query(Query::Region { reference: region })
                .unwrap_err()
                .code
                .as_ref(),
            "permission_denied"
        );
        assert!(
            capabilities
                .preparation_kinds
                .contains(&PreparationKind::MappingRegion)
        );
    }
    service.shutdown_blocking().unwrap();
}

#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
#[test]
fn saved_model_and_mapping_wire_types_require_exact_refs_and_native_rebinding() {
    let reference = RevisionRef {
        service_id: 7,
        id: 2,
    };
    for command in [
        Command::SaveModelRecipe {
            key: "save-model".into(),
            reference,
        },
        Command::SaveMappingRecipe {
            key: "save-mapping".into(),
            reference,
        },
    ] {
        let encoded = serde_json::to_value(&command).unwrap();
        let decoded: Command = serde_json::from_value(encoded.clone()).unwrap();
        assert_eq!(encoded, serde_json::to_value(decoded).unwrap());
        for field in ["source", "program", "recipe", "grants"] {
            let mut injected = encoded.clone();
            injected[field] = serde_json::json!({});
            assert!(serde_json::from_value::<Command>(injected).is_err());
        }
        let mut draft = encoded;
        draft["reference"]["version"] = 1.into();
        assert!(serde_json::from_value::<Command>(draft).is_err());
    }
    let saved = RecipeRef {
        store_id: [3; 16],
        id: 1,
    };
    for query in [
        Query::SavedModelRecipe { reference: saved },
        Query::SavedMappingRecipe { reference: saved },
    ] {
        let encoded = serde_json::to_value(query).unwrap();
        let decoded: Query = serde_json::from_value(encoded.clone()).unwrap();
        assert_eq!(encoded, serde_json::to_value(decoded).unwrap());
    }
    // Saved metadata cannot enroll a source or construct an execution owner over the wire.
    for kind in [
        "reopen_model_recipe",
        "reopen_mapping_recipe",
        "import_model",
    ] {
        assert!(
            serde_json::from_value::<Command>(serde_json::json!({
                "kind": kind,
                "reference": saved,
                "program": {},
            }))
            .is_err()
        );
    }
    let service = Service::builder().build_blocking().unwrap();
    let client = service.client();
    for query in [
        Query::SavedModelRecipe { reference: saved },
        Query::SavedMappingRecipe { reference: saved },
    ] {
        for grants in [
            Grants {
                observe: true,
                ..Default::default()
            },
            Grants {
                private_details: true,
                ..Default::default()
            },
        ] {
            assert_eq!(
                client
                    .restricted(grants)
                    .query(query.clone())
                    .unwrap_err()
                    .code
                    .as_ref(),
                "permission_denied"
            );
        }
    }
    service.shutdown_blocking().unwrap();
}

#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
#[test]
fn model_description_wire_view_has_no_source_constructor_or_parameter_payload() {
    let source = crate::identity::SourceIdentity::for_new_allocation().unwrap();
    let description = crate::provider::ProgramDescription {
        source,
        node_count: 3,
        value_count: 4,
        state_node_count: 1,
        state_domain_count: 1,
        context_capacity: 16,
        logits: Some(crate::accelerator::program::ValueId(3)),
        frontier_delta: 1,
        source_template: None,
    };
    let view = ProgramView::from(description);
    let result = QueryResult::ModelRevision {
        reference: RevisionRef {
            service_id: 7,
            id: 2,
        },
        description: view,
    };
    let encoded = serde_json::to_value(&result).unwrap();
    let QueryResult::ModelRevision {
        reference,
        description,
    } = serde_json::from_value::<QueryResult>(encoded.clone()).unwrap()
    else {
        panic!("model revision")
    };
    assert_eq!(
        reference,
        RevisionRef {
            service_id: 7,
            id: 2
        }
    );
    assert!(description.source_bound);
    assert_eq!(description.node_count, 3);
    assert_eq!(description.logits, Some(3));
    let fields = encoded["value"]["description"].as_object().unwrap();
    for private in ["source", "path", "parameters", "weights", "program"] {
        assert!(!fields.contains_key(private));
    }
}

#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
#[test]
fn program_inspection_checks_grants_before_resolution_and_preserves_exact_refusals() {
    let service = Service::builder().build_blocking().unwrap();
    let client = service.client();
    let task = client
        .drafts()
        .create(definition(client.shared.id))
        .unwrap();
    let revision = client.drafts().freeze(task).unwrap();
    let denied = client.restricted(Grants::default());
    let detail_denied = client.restricted(Grants {
        observe: true,
        ..Default::default()
    });
    let observe_denied = client.restricted(Grants {
        private_details: true,
        ..Default::default()
    });
    let inspector = client.restricted(Grants {
        observe: true,
        private_details: true,
        ..Default::default()
    });
    let queries = |reference, query: ProgramQuery| {
        [
            Query::ModelNodes {
                reference,
                query: query.clone(),
            },
            Query::ModelRegion {
                reference,
                nodes: 0..1,
                query: query.clone(),
            },
            Query::MappingRegion { reference, query },
        ]
    };
    let foreign = RevisionRef {
        service_id: client.shared.id.wrapping_add(1),
        ..revision
    };
    let unknown = RevisionRef {
        id: u64::MAX,
        ..revision
    };
    for reference in [revision, foreign, unknown] {
        for limit in [0, MAX_PROGRAM_PAGE + 1, usize::MAX] {
            for query in queries(reference, ProgramQuery { after: None, limit }) {
                for adapter in [&denied, &detail_denied, &observe_denied] {
                    let error = adapter.query(query.clone()).unwrap_err();
                    assert_eq!(
                        (error.status, error.code.as_ref()),
                        (403, "permission_denied")
                    );
                    assert_eq!(
                        error.private_detail.is_some(),
                        adapter.grants().private_details
                    );
                }
            }
        }
    }
    for (reference, status, code) in [
        (revision, 409, "authoring_kind_mismatch"),
        (
            RevisionRef {
                id: task.id,
                ..revision
            },
            409,
            "authoring_kind_mismatch",
        ),
        (foreign, 409, "foreign_authoring_reference"),
        (unknown, 404, "authoring_not_found"),
    ] {
        for query in queries(
            reference,
            ProgramQuery {
                after: None,
                limit: 1,
            },
        ) {
            let encoded = serde_json::to_value(&query).unwrap();
            let decoded = serde_json::from_value::<Query>(encoded.clone()).unwrap();
            assert_eq!(encoded, serde_json::to_value(&decoded).unwrap());
            let error = inspector.query(decoded).unwrap_err();
            assert_eq!((error.status, error.code.as_ref()), (status, code));
            assert!(error.operation.is_none());
            assert!(error.private_detail.is_some());
            assert_eq!(
                error,
                serde_json::from_value::<ErrorInfo>(serde_json::to_value(&error).unwrap()).unwrap()
            );
        }
    }
    client.drafts().remove_revision(revision).unwrap();
    for query in queries(
        revision,
        ProgramQuery {
            after: None,
            limit: 1,
        },
    ) {
        let error = inspector.query(query).unwrap_err();
        assert_eq!(
            (error.status, error.code.as_ref()),
            (410, "authoring_expired")
        );
    }
    assert!(client.drafts().get(task).is_ok());
    assert!(client.model_drafts().list().unwrap().is_empty());
    assert!(client.mapping_drafts().list().unwrap().is_empty());
    service.shutdown_blocking().unwrap();
}

#[test]
fn program_inspection_wire_queries_reject_constructor_fields_and_draft_versions() {
    let reference = RevisionRef {
        service_id: 7,
        id: 11,
    };
    for query in [
        Query::ModelNodes {
            reference,
            query: ProgramQuery {
                after: Some(3),
                limit: 2,
            },
        },
        Query::ModelRegion {
            reference,
            nodes: 2..5,
            query: ProgramQuery {
                after: Some(0),
                limit: 1,
            },
        },
        Query::MappingRegion {
            reference,
            query: ProgramQuery {
                after: None,
                limit: ProgramQuery::MAX_PAGE,
            },
        },
    ] {
        let encoded = serde_json::to_value(&query).unwrap();
        for field in ["source", "program", "parameters", "execute", "grants"] {
            let mut forged = encoded.clone();
            forged[field] = serde_json::json!({});
            assert!(serde_json::from_value::<Query>(forged).is_err());
        }
        let mut forged = encoded.clone();
        forged["reference"]["version"] = serde_json::json!(1);
        assert!(serde_json::from_value::<Query>(forged).is_err());
        let mut forged = encoded;
        forged["query"]["execute"] = serde_json::json!(true);
        assert!(serde_json::from_value::<Query>(forged).is_err());
    }
}

#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
#[test]
fn keyed_preparation_checks_current_grants_and_shared_key_intent_before_resolution() {
    use crate::authoring::RecipeStoreLimits;
    struct StoreDirectory(std::path::PathBuf);
    impl Drop for StoreDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let directory = std::env::temp_dir().join(format!(
        "zerogravity-adapter-preparations-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    ));
    std::fs::create_dir(&directory).unwrap();
    let directory = StoreDirectory(directory);
    let service = Service::builder()
        .recipe_store(
            directory.0.join("recipes.json"),
            RecipeStoreLimits::default(),
        )
        .build_blocking()
        .unwrap();
    let client = service.client();
    let grants = Grants {
        observe: true,
        prepare: true,
        ..Default::default()
    };
    let adapter = client.restricted_scoped(grants, "alpha");
    let denied = client.restricted_scoped(
        Grants {
            observe: true,
            author: true,
            ..Default::default()
        },
        "alpha",
    );
    client
        .recipes_in("alpha")
        .save("same-key", definition(client.shared.id).recipe())
        .unwrap();
    let foreign = RevisionRef {
        service_id: client.shared.id.wrapping_add(1),
        id: u64::MAX,
    };
    let command = Command::PrepareMappingKeyed {
        key: "same-key".into(),
        reference: foreign,
    };
    assert_eq!(
        denied.command(command.clone()).unwrap_err().code.as_ref(),
        "permission_denied"
    );
    assert_eq!(
        adapter.command(command).unwrap_err().code.as_ref(),
        "command_conflict"
    );
    // A different scope has no prior key: ordinary native reference validation applies.
    assert_ne!(
        client
            .restricted_scoped(grants, "beta")
            .command(Command::PrepareMappingKeyed {
                key: "same-key".into(),
                reference: foreign,
            })
            .unwrap_err()
            .code
            .as_ref(),
        "command_conflict"
    );
    assert!(
        client
            .operations()
            .list(None, 1)
            .unwrap()
            .entries
            .is_empty()
    );
    let reference = PreparationRef {
        store_id: [3; 16],
        id: 1,
    };
    assert_eq!(
        denied
            .command(Command::ReconcilePreparation { reference })
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );
    for query in [
        Query::Preparation { reference },
        Query::PreparationCommand {
            key: "same-key".into(),
        },
    ] {
        assert_eq!(
            client
                .restricted(Grants {
                    prepare: true,
                    private_details: true,
                    ..Default::default()
                })
                .query(query.clone())
                .unwrap_err()
                .code
                .as_ref(),
            "permission_denied"
        );
        // Safe outcomes need observation only; a lookup failure is not a grant denial.
        assert_ne!(
            denied.query(query).unwrap_err().code.as_ref(),
            "permission_denied"
        );
    }
    assert_eq!(
        client
            .restricted(Grants::default())
            .query(Query::Preparations {})
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );
    assert!(matches!(
        denied.query(Query::Preparations {}).unwrap(),
        QueryResult::Preparations(preparations) if preparations.is_empty()
    ));
    let QueryResult::Capabilities(capabilities) = adapter.query(Query::Capabilities).unwrap()
    else {
        panic!("capabilities")
    };
    assert!(
        capabilities
            .durable_commands
            .contains(&DurableCommand::PrepareMapping)
    );
    assert_eq!(capabilities.durability, Durability::Ephemeral);
    assert!(!capabilities.command_deduplication);
    service.shutdown_blocking().unwrap();
}

#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
#[test]
fn keyed_preparation_wire_types_reject_authority_and_wrong_reference_fields() {
    use crate::service::{PreparationFailure, PreparationStatus};
    let reference = PreparationRef {
        store_id: [3; 16],
        id: 1,
    };
    for command in [
        Command::PrepareMappingKeyed {
            key: "prepare-rms".into(),
            reference: RevisionRef {
                service_id: 7,
                id: 2,
            },
        },
        Command::ReconcilePreparation { reference },
    ] {
        let encoded = serde_json::to_value(command).unwrap();
        let decoded: Command = serde_json::from_value(encoded.clone()).unwrap();
        assert_eq!(encoded, serde_json::to_value(decoded).unwrap());
        for field in ["grants", "source", "recipe", "operation", "region"] {
            let mut injected = encoded.clone();
            injected[field] = serde_json::json!({});
            assert!(serde_json::from_value::<Command>(injected).is_err());
        }
        let mut wrong_reference = encoded;
        wrong_reference["reference"]["version"] = 1.into();
        assert!(serde_json::from_value::<Command>(wrong_reference).is_err());
    }
    for query in [
        Query::Preparation { reference },
        Query::PreparationCommand {
            key: "prepare-rms".into(),
        },
        Query::Preparations {},
    ] {
        let encoded = serde_json::to_value(query).unwrap();
        let decoded: Query = serde_json::from_value(encoded.clone()).unwrap();
        assert_eq!(encoded, serde_json::to_value(decoded).unwrap());
        let mut injected = encoded;
        injected["grants"] = serde_json::json!({"prepare": true});
        assert!(serde_json::from_value::<Query>(injected).is_err());
    }
    assert!(
        serde_json::from_value::<Command>(serde_json::json!({
            "kind": "prepare_mapping_keyed",
            "key": "prepare-rms",
            "reference": reference,
        }))
        .is_err()
    );
    assert!(
        serde_json::from_value::<Query>(serde_json::json!({
            "kind": "preparation",
            "reference": {"service_id": 7, "sequence": 1},
        }))
        .is_err()
    );
    let snapshot = PreparationSnapshot {
        reference,
        state: PreparationStatus::Failed(PreparationFailure::Panicked),
        current_operation: None,
        current_region: None,
    };
    let result = QueryResult::Preparation(snapshot.clone());
    let encoded = serde_json::to_value(result).unwrap();
    let decoded: QueryResult = serde_json::from_value(encoded.clone()).unwrap();
    assert_eq!(encoded, serde_json::to_value(decoded).unwrap());
    let result = QueryResult::Preparations(vec![snapshot.clone()]);
    let encoded = serde_json::to_value(result).unwrap();
    let decoded: QueryResult = serde_json::from_value(encoded.clone()).unwrap();
    assert_eq!(encoded, serde_json::to_value(decoded).unwrap());
    assert!(encoded["value"][0].get("recipe").is_none());
    assert!(encoded["value"][0].get("key").is_none());
    let result = CommandResult::Preparation(snapshot);
    let encoded = serde_json::to_value(result).unwrap();
    let decoded: CommandResult = serde_json::from_value(encoded.clone()).unwrap();
    assert_eq!(encoded, serde_json::to_value(decoded).unwrap());
    for private in ["private_detail", "recipe", "source", "program", "grants"] {
        assert!(encoded["value"].get(private).is_none());
    }
}

#[cfg(all(
    feature = "cpu",
    feature = "model-qwen35",
    feature = "state-checkpoint"
))]
#[test]
fn checkpoint_inspection_checks_grants_before_retained_reference_resolution() {
    let service = Service::builder().build_blocking().unwrap();
    let client = service.client();
    let draft = client
        .drafts()
        .create(definition(client.shared.id))
        .unwrap();
    let revision = client.drafts().freeze(draft).unwrap();
    let wrong_kind = CheckpointRef {
        service_id: client.shared.id,
        id: revision.id,
    };
    let foreign = CheckpointRef {
        service_id: client.shared.id.wrapping_add(1),
        ..wrong_kind
    };
    let unknown = CheckpointRef {
        id: u64::MAX,
        ..wrong_kind
    };
    for grants in [
        Grants::default(),
        Grants {
            observe: true,
            ..Default::default()
        },
        Grants {
            private_details: true,
            ..Default::default()
        },
    ] {
        let adapter = client.restricted(grants);
        for query in [
            Query::Checkpoints {},
            Query::Checkpoint {
                reference: wrong_kind,
            },
            Query::Checkpoint { reference: foreign },
            Query::Checkpoint { reference: unknown },
        ] {
            let error = adapter.query(query).unwrap_err();
            assert_eq!(
                (error.status, error.code.as_ref()),
                (403, "permission_denied")
            );
            assert_eq!(error.private_detail.is_some(), grants.private_details);
        }
    }
    let inspector = client.restricted(Grants {
        observe: true,
        private_details: true,
        ..Default::default()
    });
    assert!(matches!(
        inspector.query(Query::Checkpoints {}).unwrap(),
        QueryResult::Checkpoints(checkpoints) if checkpoints.is_empty()
    ));
    for (reference, status, code) in [
        (wrong_kind, 409, "authoring_kind_mismatch"),
        (foreign, 409, "foreign_authoring_reference"),
        (unknown, 404, "authoring_not_found"),
    ] {
        let error = inspector
            .query(Query::Checkpoint { reference })
            .unwrap_err();
        assert_eq!((error.status, error.code.as_ref()), (status, code));
        assert!(error.operation.is_none());
        assert!(error.private_detail.is_some());
    }
    client.drafts().remove_revision(revision).unwrap();
    let error = inspector
        .query(Query::Checkpoint {
            reference: wrong_kind,
        })
        .unwrap_err();
    assert_eq!(
        (error.status, error.code.as_ref()),
        (410, "authoring_expired")
    );
    assert!(client.drafts().get(draft).is_ok());
    service.shutdown_blocking().unwrap();
}

#[test]
fn checkpoint_wire_queries_accept_only_retained_references_and_no_ingestion_or_restore() {
    let reference = CheckpointRef {
        service_id: 7,
        id: 11,
    };
    for query in [Query::Checkpoints {}, Query::Checkpoint { reference }] {
        let encoded = serde_json::to_value(&query).unwrap();
        let decoded: Query = serde_json::from_value(encoded.clone()).unwrap();
        assert_eq!(encoded, serde_json::to_value(decoded).unwrap());
        for field in ["path", "file", "source", "metadata", "execute", "grants"] {
            let mut forged = encoded.clone();
            forged[field] = serde_json::json!({});
            assert!(serde_json::from_value::<Query>(forged).is_err());
        }
    }
    let encoded = serde_json::to_value(Query::Checkpoint { reference }).unwrap();
    for field in ["version", "path", "source", "metadata", "permit"] {
        let mut forged = encoded.clone();
        forged["reference"][field] = serde_json::json!(1);
        assert!(serde_json::from_value::<Query>(forged).is_err());
    }
    for kind in [
        "import_checkpoint",
        "restore_checkpoint",
        "resume_checkpoint",
        "checkpoint_compatibility",
    ] {
        let forged = serde_json::json!({ "kind": kind, "reference": reference });
        assert!(serde_json::from_value::<Query>(forged.clone()).is_err());
        assert!(serde_json::from_value::<Command>(forged).is_err());
    }
}

#[test]
fn region_resource_wire_preserves_exact_request_and_rejects_unknown_fields() {
    let reference = RegionReference {
        service_id: 7,
        preparation_id: 3,
        revision: RevisionRef {
            service_id: 7,
            id: 2,
        },
    };
    let query = Query::RegionResourceEstimate { reference, rows: 3 };
    let encoded = serde_json::to_value(&query).unwrap();
    let Query::RegionResourceEstimate {
        reference: decoded,
        rows,
    } = serde_json::from_value::<Query>(encoded.clone()).unwrap()
    else {
        panic!("region resource query")
    };
    assert_eq!((decoded, rows), (reference, 3));
    assert_eq!(encoded["kind"], "region_resource_estimate");
    let mut injected = encoded.clone();
    injected["grants"] = serde_json::json!({"observe": true});
    assert!(serde_json::from_value::<Query>(injected).is_err());
    let mut injected = encoded;
    injected["reference"]["source"] = "PRIVATE_SOURCE".into();
    assert!(serde_json::from_value::<Query>(injected).is_err());
    let estimate = RegionResourceEstimate {
        reference,
        rows: 3,
        additional_host_output_bytes: 128,
        additional_host_scratch_bytes: 256,
    };
    let result = QueryResult::RegionResourceEstimate(estimate);
    let encoded = serde_json::to_value(&result).unwrap();
    let QueryResult::RegionResourceEstimate(decoded) =
        serde_json::from_value::<QueryResult>(encoded.clone()).unwrap()
    else {
        panic!("region resource result")
    };
    assert_eq!(decoded, estimate);
    assert_eq!(encoded["value"].as_object().unwrap().len(), 4);
    let mut injected = encoded;
    injected["value"]["device_bytes"] = 0.into();
    assert!(serde_json::from_value::<QueryResult>(injected).is_err());
}

#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
#[test]
fn region_resource_grants_precede_reference_and_row_checks() {
    let service = Service::builder().build_blocking().unwrap();
    let client = service.client();
    let draft = client
        .drafts()
        .create(definition(client.shared.id))
        .unwrap();
    let revision = client.drafts().freeze(draft).unwrap();
    let wrong_kind = RegionReference {
        service_id: client.shared.id,
        preparation_id: revision.id,
        revision,
    };
    let foreign = RegionReference {
        service_id: client.shared.id.wrapping_add(1),
        ..wrong_kind
    };
    let unknown = RegionReference {
        preparation_id: u64::MAX,
        ..wrong_kind
    };
    let denied = client.restricted(Grants::default());
    let observer = client.restricted(Grants {
        observe: true,
        ..Default::default()
    });
    for (reference, status, code) in [
        (wrong_kind, 409, "authoring_kind_mismatch"),
        (foreign, 409, "foreign_authoring_reference"),
        (unknown, 404, "authoring_not_found"),
    ] {
        for rows in [0, 1, usize::MAX] {
            let query = Query::RegionResourceEstimate { reference, rows };
            let error = denied.query(query.clone()).unwrap_err();
            assert_eq!(
                (error.status, error.code.as_ref()),
                (403, "permission_denied")
            );
            let error = observer.query(query).unwrap_err();
            assert_eq!((error.status, error.code.as_ref()), (status, code));
            assert!(error.private_detail.is_none());
            let error = client
                .resources()
                .estimate_region(reference, rows)
                .unwrap_err()
                .into_service();
            assert_eq!(error.status, status);
            assert_eq!(error.details().code, code);
        }
    }
    service.shutdown_blocking().unwrap();
}
