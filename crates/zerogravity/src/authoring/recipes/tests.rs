#![cfg(unix)]
use super::*;
use crate::pipelines::{Config, ModelInstance, Pipeline, PipelineEdge, PipelineNode, ValueKind};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "zg-recipes-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn file(&self) -> PathBuf {
        self.0.join("recipes.json")
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn recipe() -> TaskRecipe {
    TaskRecipe {
        graph: Config {
            models: vec![ModelInstance {
                id: "model".into(),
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
                    id: "generate".into(),
                    kind: "llm".into(),
                    model: Some("model".into()),
                }],
                links: vec![
                    PipelineEdge {
                        from: "input.value".into(),
                        to: "generate.text".into(),
                    },
                    PipelineEdge {
                        from: "generate.text".into(),
                        to: "output.value".into(),
                    },
                ],
            }],
            routes: Vec::new(),
        },
        pipeline: "chat".into(),
    }
}
fn code<T>(result: Result<T>) -> &'static str {
    match result {
        Err(error) => error.into_service().code,
        Ok(_) => panic!("expected recipe refusal"),
    }
}

#[test]
fn independent_handles_deduplicate_scoped_intent_and_reopen_without_live_authority() {
    let temp = Temp::new();
    let a = Arc::new(RecipeStore::open(temp.file(), RecipeStoreLimits::default()).unwrap());
    let b = Arc::new(RecipeStore::open(temp.file(), RecipeStoreLimits::default()).unwrap());
    let mut joins = Vec::new();
    for store in [Arc::clone(&a), Arc::clone(&b)] {
        joins.push(std::thread::spawn(move || {
            store.save("owner", "save", recipe()).unwrap()
        }));
    }
    let first = joins.remove(0).join().unwrap();
    assert_eq!(first, joins.remove(0).join().unwrap());
    assert_eq!(a.info().unwrap().entries, 1);
    let mut changed = recipe();
    changed.pipeline = "invalid-new-intent".into();
    assert_eq!(code(a.save("owner", "save", changed)), "command_conflict");
    let second = b.save("other-owner", "save", recipe()).unwrap();
    assert_ne!(first, second);
    assert_eq!(a.lookup("owner", "save").unwrap(), first);
    drop((a, b));
    let reopened = RecipeStore::open(temp.file(), RecipeStoreLimits::default()).unwrap();
    assert_eq!(reopened.save("owner", "save", recipe()).unwrap(), first);
    assert_eq!(reopened.get(first).unwrap().validate().unwrap(), 1);
    assert_eq!(reopened.list().unwrap(), vec![first, second]);
    let encoded = serde_json::to_string(&reopened.get(first).unwrap()).unwrap();
    assert!(!encoded.contains("registration_id"));
    assert!(!encoded.contains("service_id"));
    let unbound = reopened.get(first).unwrap().bind(Vec::new());
    assert_eq!(code(unbound.validate(1)), "invalid_task_bindings");
    assert_eq!(
        code(reopened.get(RecipeRef {
            store_id: [9; 16],
            ..first
        })),
        "wrong_recipe_store"
    );
    assert_eq!(code(reopened.lookup("missing", "save")), "recipe_not_found");
}

#[test]
fn capacity_corruption_replacement_and_nonregular_paths_fail_closed() {
    let failure = publication(atomic_file::PublicationError::Unknown(crate::Error::Io(
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, "/private/recipe-sync"),
    )))
    .into_service();
    assert_eq!(failure.status, 503);
    assert_eq!(failure.code, "recipe_publication_unknown");
    assert!(
        failure
            .message
            .contains("reconcile the original command key")
    );
    assert!(!failure.message.contains("private"));
    assert!(!failure.details().public_message().contains("private"));
    assert!(
        std::error::Error::source(&failure)
            .unwrap()
            .to_string()
            .contains("/private/recipe-sync")
    );
    let temp = Temp::new();
    let store = RecipeStore::open(
        temp.file(),
        RecipeStoreLimits {
            max_count: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let first = store.save("owner", "first", recipe()).unwrap();
    assert_eq!(
        code(store.save("owner", "second", recipe())),
        "authoring_capacity"
    );
    assert_eq!(store.save("owner", "first", recipe()).unwrap(), first);
    let original = fs::read(temp.file()).unwrap();
    let exact = RecipeStore::open(
        temp.file(),
        RecipeStoreLimits {
            max_count: 64,
            max_bytes: original.len(),
        },
    )
    .unwrap();
    assert_eq!(
        code(exact.save("owner", "second", recipe())),
        "authoring_capacity"
    );
    assert_eq!(fs::read(temp.file()).unwrap(), original);
    let mut corruptions = vec![
        b"{".to_vec(),
        vec![b' '; RecipeStoreLimits::default().max_bytes + 1],
    ];
    let mut duplicate: serde_json::Value = serde_json::from_slice(&original).unwrap();
    let entry = duplicate["entries"][0].clone();
    duplicate["entries"].as_array_mut().unwrap().push(entry);
    corruptions.push(serde_json::to_vec(&duplicate).unwrap());
    let mut wrong_id: serde_json::Value = serde_json::from_slice(&original).unwrap();
    wrong_id["entries"][0]["id"] = 17.into();
    corruptions.push(serde_json::to_vec(&wrong_id).unwrap());
    for bytes in corruptions {
        fs::write(temp.file(), bytes).unwrap();
        assert_eq!(code(store.get(first)), "invalid_recipe_store");
        assert_eq!(
            code(RecipeStore::open(temp.file(), RecipeStoreLimits::default())),
            "invalid_recipe_store"
        );
    }
    fs::write(temp.file(), &original).unwrap();
    let mut replaced: serde_json::Value = serde_json::from_slice(&original).unwrap();
    replaced["store_id"] = serde_json::to_value([8u8; 16]).unwrap();
    fs::write(temp.file(), serde_json::to_vec(&replaced).unwrap()).unwrap();
    assert_eq!(code(store.get(first)), "recipe_store_changed");
    fs::remove_file(temp.file()).unwrap();
    assert_eq!(
        code(store.save("owner", "first", recipe())),
        "recipe_store_unavailable"
    );
    assert!(!temp.file().exists());
    std::os::unix::fs::symlink(temp.0.join("target"), temp.file()).unwrap();
    assert_eq!(
        code(RecipeStore::open(temp.file(), RecipeStoreLimits::default())),
        "invalid_recipe_store"
    );
    fs::remove_file(temp.file()).unwrap();
    fs::create_dir(temp.file()).unwrap();
    assert_eq!(
        code(RecipeStore::open(temp.file(), RecipeStoreLimits::default())),
        "invalid_recipe_store"
    );
}

#[test]
fn legacy_task_records_replay_without_rewrite_and_migrate_only_on_successful_append() {
    let temp = Temp::new();
    let store_id = [7u8; 16];
    let original = serde_json::to_vec(&serde_json::json!({
        "version": 1,
        "store_id": store_id,
        "entries": [{"scope": "owner", "key": "legacy", "recipe": recipe(), "id": 1}],
    }))
    .unwrap();
    fs::write(temp.file(), &original).unwrap();
    let first = RecipeRef { store_id, id: 1 };
    let bounded = RecipeStore::open(
        temp.file(),
        RecipeStoreLimits {
            max_count: 64,
            max_bytes: original.len(),
        },
    )
    .unwrap();
    assert_eq!(bounded.save("owner", "legacy", recipe()).unwrap(), first);
    assert_eq!(bounded.get(first).unwrap().validate().unwrap(), 1);
    assert_eq!(bounded.list().unwrap(), [first]);
    assert_eq!(bounded.info().unwrap().bytes, original.len());
    assert_eq!(fs::read(temp.file()).unwrap(), original);
    assert_eq!(
        code(bounded.save("owner", "new", recipe())),
        "authoring_capacity"
    );
    assert_eq!(fs::read(temp.file()).unwrap(), original);
    drop(bounded);

    let store = RecipeStore::open(temp.file(), RecipeStoreLimits::default()).unwrap();
    let second = store.save("owner", "new", recipe()).unwrap();
    assert_eq!(second, RecipeRef { store_id, id: 2 });
    assert_eq!(store.lookup("owner", "legacy").unwrap(), first);
    assert_eq!(store.save("owner", "legacy", recipe()).unwrap(), first);
    let migrated: serde_json::Value =
        serde_json::from_slice(&fs::read(temp.file()).unwrap()).unwrap();
    assert_eq!(migrated["version"], 4);
    assert_eq!(migrated["preparations"], serde_json::json!([]));
    assert_eq!(migrated["entries"][0]["recipe"]["kind"], "task");
    assert!(migrated["entries"][0].get("submitted").is_none());
    drop(store);
    let reopened = RecipeStore::open(temp.file(), RecipeStoreLimits::default()).unwrap();
    assert_eq!(reopened.list().unwrap(), [first, second]);
    assert_eq!(reopened.get(first).unwrap().validate().unwrap(), 1);

    let mut unknown: serde_json::Value = serde_json::from_slice(&original).unwrap();
    unknown["entries"][0]["submitted"] = serde_json::json!({"service_id": 1, "id": 1});
    fs::write(temp.file(), serde_json::to_vec(&unknown).unwrap()).unwrap();
    assert_eq!(
        code(RecipeStore::open(temp.file(), RecipeStoreLimits::default())),
        "invalid_recipe_store"
    );
}

fn model_recipe() -> ModelRecipe {
    ModelRecipe {
        version: 1,
        index_sha256: "a".repeat(64),
        bundle_sha256: "b".repeat(64),
        source_bytes: 128,
        semantic_revision: [1; 32],
        program_sha256: [2; 32],
    }
}
fn mapping_recipe() -> MappingRecipe {
    MappingRecipe {
        model: model_recipe(),
        nodes: 0..1,
        selected: zerogravity_core::provider::SelectedMode {
            provider: zerogravity_core::provider::ProviderKind::Cpu,
            mode: zerogravity_core::provider::ExecutionMode::Native,
        },
    }
}

#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
#[test]
fn model_mapping_commands_replay_original_intent_before_fresh_resolution() {
    use std::cell::Cell;
    let temp = Temp::new();
    let limits = RecipeStoreLimits {
        max_count: 3,
        ..Default::default()
    };
    let store = RecipeStore::open(temp.file(), limits).unwrap();
    let native = RevisionRef {
        service_id: 51,
        id: 1,
    };
    let calls = Cell::new(0);
    let model = store
        .save_model("owner", "model", native, || {
            calls.set(calls.get() + 1);
            Ok(model_recipe())
        })
        .unwrap();
    assert_eq!(calls.get(), 1);
    assert_eq!(
        store
            .save_model("owner", "model", native, || panic!("replay resolved"))
            .unwrap(),
        model
    );
    let another_epoch = RevisionRef {
        service_id: 52,
        ..native
    };
    assert_eq!(
        code(store.save_model("owner", "model", another_epoch, || panic!(
            "conflict resolved"
        ))),
        "command_conflict"
    );
    assert_eq!(
        code(store.save_mapping("owner", "model", native, || panic!("wrong kind resolved"))),
        "command_conflict"
    );
    let mut invalid = recipe();
    invalid.pipeline.clear();
    assert_eq!(
        code(store.save("owner", "model", invalid)),
        "command_conflict"
    );
    assert_eq!(code(store.get(model)), "wrong_recipe_kind");
    assert_eq!(code(store.get_mapping(model)), "wrong_recipe_kind");
    assert_eq!(store.get_model(model).unwrap(), model_recipe());
    let original = fs::read(temp.file()).unwrap();
    assert_eq!(
        code(
            store.save_mapping("owner", "mapping", native, || Err(refusal(
                422,
                "source_unavailable",
                "source is unavailable"
            )))
        ),
        "source_unavailable"
    );
    assert_eq!(code(store.lookup("owner", "mapping")), "recipe_not_found");
    assert_eq!(fs::read(temp.file()).unwrap(), original);
    let mut invalid = mapping_recipe();
    invalid.nodes = 1..1;
    assert!(
        store
            .save_mapping("owner", "mapping", native, || Ok(invalid))
            .is_err()
    );
    assert_eq!(fs::read(temp.file()).unwrap(), original);
    let mapping = store
        .save_mapping("owner", "mapping", native, || Ok(mapping_recipe()))
        .unwrap();
    let task = store.save("owner", "task", recipe()).unwrap();
    assert_eq!(store.list().unwrap(), [model, mapping, task]);
    assert_eq!(code(store.get_model(task)), "wrong_recipe_kind");
    assert_eq!(store.get_mapping(mapping).unwrap(), mapping_recipe());
    assert!(matches!(
        store.get_record(mapping).unwrap(),
        StoredRecipe::Mapping(_)
    ));
    assert_eq!(
        code(store.save_model("owner", "full", native, || panic!("full store resolved"))),
        "authoring_capacity"
    );
    drop(store);

    let reopened = RecipeStore::open(temp.file(), limits).unwrap();
    assert_eq!(
        reopened
            .save_model("owner", "model", native, || panic!(
                "restart replay resolved"
            ))
            .unwrap(),
        model
    );
    assert_eq!(
        reopened
            .save_mapping("owner", "mapping", native, || panic!(
                "restart replay resolved"
            ))
            .unwrap(),
        mapping
    );
    assert_eq!(reopened.lookup("owner", "mapping").unwrap(), mapping);
    for reference in [model, mapping] {
        let portable = serde_json::to_string(&reopened.get_record(reference).unwrap()).unwrap();
        assert!(!portable.contains("service_id"));
        assert!(!portable.contains("registration_id"));
        assert!(!portable.contains("source_identity"));
    }
    let encoded: serde_json::Value =
        serde_json::from_slice(&fs::read(temp.file()).unwrap()).unwrap();
    assert_eq!(
        encoded["entries"][0]["submitted"],
        serde_json::to_value(native).unwrap()
    );
    assert!(encoded["entries"][2].get("submitted").is_none());
}

#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
#[test]
fn mixed_recipe_bytes_and_submitted_intent_corruption_fail_closed() {
    let temp = Temp::new();
    let store = RecipeStore::open(temp.file(), RecipeStoreLimits::default()).unwrap();
    let native = RevisionRef {
        service_id: 61,
        id: 1,
    };
    let first = store
        .save_model("owner", "model", native, || Ok(model_recipe()))
        .unwrap();
    let task = store.save("owner", "task", recipe()).unwrap();
    let original = fs::read(temp.file()).unwrap();
    let bounded = RecipeStore::open(
        temp.file(),
        RecipeStoreLimits {
            max_count: 64,
            max_bytes: original.len(),
        },
    )
    .unwrap();
    assert_eq!(
        code(bounded.save_mapping("owner", "mapping", native, || Ok(mapping_recipe()))),
        "authoring_capacity"
    );
    assert_eq!(fs::read(temp.file()).unwrap(), original);
    assert_eq!(
        bounded
            .save_model("owner", "model", native, || panic!(
                "bounded replay resolved"
            ))
            .unwrap(),
        first
    );

    let base: serde_json::Value = serde_json::from_slice(&original).unwrap();
    let mut corruptions = Vec::new();
    let mut value = base.clone();
    value["entries"][0]
        .as_object_mut()
        .unwrap()
        .remove("submitted");
    corruptions.push(value);
    let mut value = base.clone();
    value["entries"][0]["submitted"]["service_id"] = 0.into();
    corruptions.push(value);
    let mut value = base.clone();
    value["entries"][1]["submitted"] = serde_json::to_value(native).unwrap();
    corruptions.push(value);
    let mut value = base.clone();
    value["entries"][0]["recipe"]["kind"] = "unknown".into();
    corruptions.push(value);
    let mut value = base.clone();
    value["entries"][0]["recipe"]["unexpected"] = true.into();
    corruptions.push(value);
    let mut value = base.clone();
    value["entries"][0]["recipe"]["value"]["index_sha256"] = "invalid".into();
    corruptions.push(value);
    for value in corruptions {
        fs::write(temp.file(), serde_json::to_vec(&value).unwrap()).unwrap();
        assert_eq!(code(store.get_record(first)), "invalid_recipe_store");
        assert_eq!(code(store.get(task)), "invalid_recipe_store");
        assert_eq!(
            code(RecipeStore::open(temp.file(), RecipeStoreLimits::default())),
            "invalid_recipe_store"
        );
    }
}

#[test]
fn version_two_reads_without_rewrite_and_rejects_future_fields() {
    let temp = Temp::new();
    let store_id = [5; 16];
    let legacy = serde_json::json!({
        "version": 2, "store_id": store_id,
        "entries": [{"scope": "owner", "key": "old", "id": 1,
            "recipe": {"kind": "task", "value": recipe()}}],
    });
    let bytes = serde_json::to_vec(&legacy).unwrap();
    fs::write(temp.file(), &bytes).unwrap();
    let store = RecipeStore::open(temp.file(), RecipeStoreLimits::default()).unwrap();
    assert_eq!(
        store.save("owner", "old", recipe()).unwrap(),
        RecipeRef { store_id, id: 1 }
    );
    assert_eq!(fs::read(temp.file()).unwrap(), bytes);
    let mut future = legacy;
    future["preparations"] = serde_json::json!([]);
    fs::write(temp.file(), serde_json::to_vec(&future).unwrap()).unwrap();
    assert_eq!(code(store.info()), "invalid_recipe_store");
    fs::write(temp.file(), bytes).unwrap();
    store.save("owner", "new", recipe()).unwrap();
    let migrated: serde_json::Value =
        serde_json::from_slice(&fs::read(temp.file()).unwrap()).unwrap();
    assert_eq!(migrated["version"], 4);
    assert_eq!(migrated["preparations"], serde_json::json!([]));
}

#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
fn operation(service: u64, sequence: u64) -> OperationId {
    serde_json::from_value(serde_json::json!({"service": service, "sequence": sequence})).unwrap()
}

#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
#[test]
fn preparation_acceptance_deduplicates_before_native_resolution_and_shares_bounds() {
    let temp = Temp::new();
    let limits = RecipeStoreLimits {
        max_count: 2,
        ..Default::default()
    };
    let a = Arc::new(RecipeStore::open(temp.file(), limits).unwrap());
    let b = Arc::new(RecipeStore::open(temp.file(), limits).unwrap());
    let resolves = Arc::new(AtomicU64::new(0));
    let submitted = RevisionRef {
        service_id: 81,
        id: 2,
    };
    let mut joins = Vec::new();
    for store in [Arc::clone(&a), Arc::clone(&b)] {
        let resolves = Arc::clone(&resolves);
        joins.push(std::thread::spawn(move || {
            store
                .accept_preparation("owner", "prepare", submitted, || {
                    resolves.fetch_add(1, Ordering::Relaxed);
                    Ok((operation(81, 1), mapping_recipe(), 7usize))
                })
                .unwrap()
        }));
    }
    let first = joins.remove(0).join().unwrap();
    let second = joins.remove(0).join().unwrap();
    assert_eq!(resolves.load(Ordering::Relaxed), 1);
    assert_eq!(first.0, second.0);
    assert_eq!(
        usize::from(first.1.is_some()) + usize::from(second.1.is_some()),
        1
    );
    let record = first.0;
    assert!(matches!(record.state, PreparationState::Accepted));
    assert_eq!(a.preparation_lookup("owner", "prepare").unwrap(), record);
    assert_eq!(
        code(a.save("owner", "prepare", recipe())),
        "command_conflict"
    );
    let changed = RevisionRef {
        service_id: 82,
        ..submitted
    };
    assert_eq!(
        code(
            a.accept_preparation::<()>("owner", "prepare", changed, || panic!("conflict resolved"))
        ),
        "command_conflict"
    );
    a.save("owner", "recipe", recipe()).unwrap();
    assert_eq!(a.info().unwrap().entries, 2);
    assert_eq!(
        code(
            a.accept_preparation::<()>("owner", "recipe", submitted, || panic!(
                "recipe key resolved"
            ))
        ),
        "command_conflict"
    );
    assert_eq!(
        code(
            a.accept_preparation::<()>("owner", "full", submitted, || panic!(
                "full store resolved"
            ))
        ),
        "authoring_capacity"
    );
    drop((a, b));
    let reopened = RecipeStore::open(temp.file(), limits).unwrap();
    let (replayed, native) = reopened
        .accept_preparation::<()>("owner", "prepare", submitted, || {
            panic!("restart replay resolved")
        })
        .unwrap();
    assert_eq!(replayed, record);
    assert!(native.is_none());
}

#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
#[test]
fn preparation_dispatch_and_interruption_are_atomic_and_terminals_immutable() {
    use crate::service::PreparationFailure;
    let temp = Temp::new();
    let a = Arc::new(RecipeStore::open(temp.file(), RecipeStoreLimits::default()).unwrap());
    let b = Arc::new(RecipeStore::open(temp.file(), RecipeStoreLimits::default()).unwrap());
    let submitted = RevisionRef {
        service_id: 91,
        id: 3,
    };
    let op = operation(91, 1);
    assert!(a.preparations().unwrap().is_empty());
    assert_eq!(
        code(a.preparation_get(PreparationRef {
            store_id: a.info().unwrap().store_id,
            id: 1,
        })),
        "preparation_not_found"
    );
    let (record, _) = a
        .accept_preparation("owner", "race", submitted, || {
            Ok((op, mapping_recipe(), ()))
        })
        .unwrap();
    let reference = record.reference;
    let starter = {
        let a = Arc::clone(&a);
        std::thread::spawn(move || a.start_preparation(reference, op).unwrap())
    };
    let interrupter = {
        let b = Arc::clone(&b);
        std::thread::spawn(move || b.interrupt_preparation(reference).unwrap())
    };
    let started = starter.join().unwrap();
    let interrupted = interrupter.join().unwrap();
    assert_eq!(
        matches!(interrupted.state, PreparationState::Started),
        started
    );
    if started {
        assert_eq!(
            code(a.start_preparation(reference, op)),
            "preparation_state_conflict"
        );
        let failed = PreparationState::Failed(PreparationFailure::PreparationFailed);
        let terminal = a.finish_preparation(reference, op, failed.clone()).unwrap();
        assert_eq!(
            a.finish_preparation(reference, op, failed).unwrap(),
            terminal
        );
        assert_eq!(
            code(a.finish_preparation(
                reference,
                op,
                PreparationState::Failed(PreparationFailure::Cancelled)
            )),
            "preparation_state_conflict"
        );
        assert_eq!(b.interrupt_preparation(reference).unwrap(), terminal);
    } else {
        assert!(matches!(interrupted.state, PreparationState::Interrupted));
        assert!(!a.start_preparation(reference, op).unwrap());
        assert_eq!(
            code(a.finish_preparation(
                reference,
                op,
                PreparationState::Failed(PreparationFailure::PreparationFailed)
            )),
            "preparation_state_conflict"
        );
    }
    assert_eq!(
        code(a.start_preparation(reference, operation(92, 1))),
        "preparation_state_conflict"
    );
    let (pending, _) = a
        .accept_preparation("owner", "pending", submitted, || {
            Ok((operation(91, 2), mapping_recipe(), ()))
        })
        .unwrap();
    assert!(
        a.start_preparation(pending.reference, pending.operation)
            .unwrap()
    );
    let records = a.preparations().unwrap();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0], a.preparation_get(reference).unwrap());
    assert_eq!(records[1].reference, pending.reference);
    assert!(matches!(records[1].state, PreparationState::Started));
    let reopened = RecipeStore::open(temp.file(), RecipeStoreLimits::default()).unwrap();
    assert_eq!(reopened.preparations().unwrap(), records);
    let mut corrupt: serde_json::Value =
        serde_json::from_slice(&fs::read(temp.file()).unwrap()).unwrap();
    corrupt["preparations"][0]["record"]["operation"]["service"] = 92.into();
    fs::write(temp.file(), serde_json::to_vec(&corrupt).unwrap()).unwrap();
    assert_eq!(code(a.preparation_get(reference)), "invalid_recipe_store");
    assert_eq!(code(a.preparations()), "invalid_recipe_store");
}

#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
#[test]
fn recipe_appends_preserve_preparation_terminal_headroom() {
    use crate::service::PreparationFailure;
    let temp = Temp::new();
    let limits = RecipeStoreLimits {
        max_bytes: 6000,
        ..Default::default()
    };
    let store = RecipeStore::open(temp.file(), limits).unwrap();
    let op = operation(101, 1);
    let submitted = RevisionRef {
        service_id: 101,
        id: 4,
    };
    let (record, _) = store
        .accept_preparation("owner", "prepare", submitted, || {
            Ok((op, mapping_recipe(), ()))
        })
        .unwrap();
    let mut saved = 0;
    for index in 0..64 {
        match store.save("owner", &format!("recipe-{index}"), recipe()) {
            Ok(_) => saved += 1,
            Err(error) => {
                assert_eq!(error.into_service().code, "authoring_capacity");
                break;
            }
        }
    }
    assert!(saved > 0);
    assert!(
        fs::metadata(temp.file()).unwrap().len() as usize + PREPARATION_RESERVE <= limits.max_bytes
    );
    assert!(store.start_preparation(record.reference, op).unwrap());
    let terminal = store
        .finish_preparation(
            record.reference,
            op,
            PreparationState::Failed(PreparationFailure::PreparationFailed),
        )
        .unwrap();
    assert!(matches!(terminal.state, PreparationState::Failed(_)));
    store.save("owner", "after-terminal", recipe()).unwrap();
    assert!(fs::metadata(temp.file()).unwrap().len() as usize <= limits.max_bytes);
}

#[cfg(not(all(feature = "cache", any(target_os = "linux", target_os = "macos"))))]
#[test]
fn portable_decode_does_not_admit_unsupported_local_model_mapping_records() {
    let temp = Temp::new();
    let limits = RecipeStoreLimits::default();
    let store = RecipeStore::open(temp.file(), limits).unwrap();
    let task = store.save("owner", "task", recipe()).unwrap();
    let original = fs::read(temp.file()).unwrap();
    for version in [2, 3, 4] {
        for stored in [
            StoredRecipe::Model(model_recipe()),
            StoredRecipe::Mapping(mapping_recipe()),
        ] {
            // Remote metadata remains decodable and purely valid on this host.
            let encoded = serde_json::to_value(stored).unwrap();
            let portable: StoredRecipe = serde_json::from_value(encoded.clone()).unwrap();
            portable.validate().unwrap();
            let mut state: serde_json::Value = serde_json::from_slice(&original).unwrap();
            state["version"] = version.into();
            if version < 4 {
                state.as_object_mut().unwrap().remove("activations");
            }
            if version < 3 {
                state.as_object_mut().unwrap().remove("preparations");
            }
            state["entries"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({
                    "scope": "owner", "key": "unsupported", "id": 2,
                    "recipe": encoded, "submitted": {"service_id": 51, "id": 1},
                }));
            let bytes = serde_json::to_vec(&state).unwrap();
            fs::write(temp.file(), &bytes).unwrap();
            assert_eq!(
                code(RecipeStore::open(temp.file(), limits)),
                "invalid_recipe_store"
            );
            assert_eq!(code(store.get_record(task)), "invalid_recipe_store");
            assert_eq!(
                code(store.save("owner", "new", recipe())),
                "invalid_recipe_store"
            );
            assert_eq!(fs::read(temp.file()).unwrap(), bytes);
        }
    }
    fs::write(temp.file(), &original).unwrap();
    assert_eq!(store.save("owner", "task", recipe()).unwrap(), task);
    assert_eq!(fs::read(temp.file()).unwrap(), original);
}

#[cfg(not(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
)))]
#[test]
fn unsupported_build_accepts_only_empty_preparation_journals() {
    let temp = Temp::new();
    let store = RecipeStore::open(temp.file(), RecipeStoreLimits::default()).unwrap();
    let mut state: serde_json::Value =
        serde_json::from_slice(&fs::read(temp.file()).unwrap()).unwrap();
    assert_eq!(state["version"], 4);
    assert_eq!(state["preparations"], serde_json::json!([]));
    state["preparations"] = serde_json::json!([{}]);
    fs::write(temp.file(), serde_json::to_vec(&state).unwrap()).unwrap();
    assert_eq!(code(store.info()), "invalid_recipe_store");
}

fn activation_operation(service: u64, sequence: u64) -> OperationId {
    serde_json::from_value(serde_json::json!({"service": service, "sequence": sequence})).unwrap()
}
fn activation_intent(service: u64, generation: u64) -> ActivationIntent {
    ActivationIntent::Activate {
        name: "review".into(),
        task: crate::client::TaskReference {
            service_id: service,
            preparation_id: 1,
            revision: RevisionRef {
                service_id: service,
                id: 1,
            },
        },
        expected_generation: generation,
    }
}
fn activation_published(intent: &ActivationIntent) -> ActivationState {
    let ActivationIntent::Activate {
        name,
        task,
        expected_generation,
    } = intent
    else {
        panic!("activate fixture")
    };
    ActivationState::Published(crate::client::TaskBindingSnapshot {
        reference: crate::client::TaskBindingReference {
            service_id: task.service_id,
            name: name.clone(),
            generation: expected_generation + 1,
        },
        task: Some(*task),
    })
}
#[test]
fn activation_replay_precedes_resolution_and_shares_command_keys_and_capacity() {
    let temp = Temp::new();
    let limits = RecipeStoreLimits {
        max_count: 2,
        ..Default::default()
    };
    let a = Arc::new(RecipeStore::open(temp.file(), limits).unwrap());
    let b = Arc::new(RecipeStore::open(temp.file(), limits).unwrap());
    let resolves = Arc::new(AtomicU64::new(0));
    let intent = activation_intent(121, 0);
    let mut joins = Vec::new();
    for store in [Arc::clone(&a), Arc::clone(&b)] {
        let resolves = Arc::clone(&resolves);
        let intent = intent.clone();
        joins.push(std::thread::spawn(move || {
            store
                .accept_activation("owner", "activate", intent, || {
                    resolves.fetch_add(1, Ordering::Relaxed);
                    Ok((activation_operation(121, 1), ()))
                })
                .unwrap()
        }));
    }
    let first = joins.remove(0).join().unwrap();
    let second = joins.remove(0).join().unwrap();
    assert_eq!(first.0, second.0);
    assert_eq!(resolves.load(Ordering::Relaxed), 1);
    assert_eq!(
        usize::from(first.1.is_some()) + usize::from(second.1.is_some()),
        1
    );
    assert_eq!(
        code(a.save("owner", "activate", recipe())),
        "command_conflict"
    );
    assert_eq!(
        code(
            a.accept_activation::<()>("owner", "activate", activation_intent(121, 1), || panic!(
                "changed intent resolved"
            ))
        ),
        "command_conflict"
    );
    a.save("owner", "recipe", recipe()).unwrap();
    assert_eq!(
        code(
            a.accept_activation::<()>("owner", "recipe", intent.clone(), || panic!(
                "recipe resolved"
            ))
        ),
        "command_conflict"
    );
    assert_eq!(
        code(
            a.accept_activation::<()>("owner", "full", intent.clone(), || panic!("full resolved"))
        ),
        "authoring_capacity"
    );
    let reopened = RecipeStore::open(temp.file(), limits).unwrap();
    assert_eq!(
        reopened
            .accept_activation::<()>("owner", "activate", intent, || panic!("restart resolved"))
            .unwrap(),
        (first.0.clone(), None)
    );
    assert_eq!(
        reopened.activation_lookup("owner", "activate").unwrap(),
        first.0
    );
}
#[test]
fn activation_dispatch_fence_publication_and_historical_receipts_are_immutable() {
    let temp = Temp::new();
    let store = RecipeStore::open(temp.file(), RecipeStoreLimits::default()).unwrap();
    let intent = activation_intent(131, 0);
    let op = activation_operation(131, 1);
    let (record, _) = store
        .accept_activation("owner", "activate", intent.clone(), || Ok((op, ())))
        .unwrap();
    assert!(store.start_activation(record.reference, op).unwrap());
    assert_eq!(
        code(store.start_activation(record.reference, op)),
        "activation_state_conflict"
    );
    assert!(matches!(
        store.interrupt_activation(record.reference).unwrap().state,
        ActivationState::Started
    ));
    let terminal = store
        .finish_activation(record.reference, op, activation_published(&intent))
        .unwrap();
    assert_eq!(
        store
            .finish_activation(record.reference, op, terminal.state.clone())
            .unwrap(),
        terminal
    );
    assert_eq!(
        code(store.finish_activation(
            record.reference,
            op,
            ActivationState::Failed(ActivationFailure::Panicked)
        )),
        "activation_state_conflict"
    );
    assert_eq!(
        code(store.finish_activation(
            record.reference,
            activation_operation(132, 1),
            terminal.state.clone()
        )),
        "activation_state_conflict"
    );
    let (pending, _) = store
        .accept_activation("owner", "pending", activation_intent(131, 1), || {
            Ok((activation_operation(131, 2), ()))
        })
        .unwrap();
    assert!(matches!(
        store.interrupt_activation(pending.reference).unwrap().state,
        ActivationState::Interrupted
    ));
    assert!(
        !store
            .start_activation(pending.reference, pending.operation)
            .unwrap()
    );
    let reopened = RecipeStore::open(temp.file(), RecipeStoreLimits::default()).unwrap();
    assert_eq!(reopened.activation_get(record.reference).unwrap(), terminal);
    let mut corrupt: serde_json::Value =
        serde_json::from_slice(&fs::read(temp.file()).unwrap()).unwrap();
    corrupt["activations"][0]["record"]["state"]["value"]["reference"]["generation"] = 99.into();
    fs::write(temp.file(), serde_json::to_vec(&corrupt).unwrap()).unwrap();
    assert_eq!(code(store.activations()), "invalid_recipe_store");
}
#[test]
fn activation_preserves_terminal_headroom_and_migrates_version_three_on_mutation() {
    let temp = Temp::new();
    let store_id = [9; 16];
    let legacy =
        serde_json::json!({"version":3,"store_id":store_id,"entries":[],"preparations":[]});
    let bytes = serde_json::to_vec(&legacy).unwrap();
    fs::write(temp.file(), &bytes).unwrap();
    let limits = RecipeStoreLimits {
        max_bytes: 6000,
        ..Default::default()
    };
    let store = RecipeStore::open(temp.file(), limits).unwrap();
    assert!(store.activations().unwrap().is_empty());
    assert_eq!(fs::read(temp.file()).unwrap(), bytes);
    let intent = activation_intent(141, 0);
    let op = activation_operation(141, 1);
    let (record, _) = store
        .accept_activation("owner", "activate", intent.clone(), || Ok((op, ())))
        .unwrap();
    for index in 0..64 {
        if let Err(error) = store.save("owner", &format!("recipe-{index}"), recipe()) {
            assert_eq!(error.into_service().code, "authoring_capacity");
            break;
        }
    }
    assert!(
        fs::metadata(temp.file()).unwrap().len() as usize + ACTIVATION_RESERVE <= limits.max_bytes
    );
    assert!(store.start_activation(record.reference, op).unwrap());
    store
        .finish_activation(record.reference, op, activation_published(&intent))
        .unwrap();
    store.save("owner", "after-terminal", recipe()).unwrap();
    let migrated: serde_json::Value =
        serde_json::from_slice(&fs::read(temp.file()).unwrap()).unwrap();
    assert_eq!(migrated["version"], 4);
    assert_eq!(migrated["activations"].as_array().unwrap().len(), 1);
}
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
#[test]
fn activation_and_preparation_refuse_each_others_command_keys() {
    let temp = Temp::new();
    let store = RecipeStore::open(temp.file(), RecipeStoreLimits::default()).unwrap();
    let intent = activation_intent(151, 0);
    store
        .accept_activation("owner", "activate", intent.clone(), || {
            Ok((activation_operation(151, 1), ()))
        })
        .unwrap();
    let submitted = RevisionRef {
        service_id: 151,
        id: 1,
    };
    assert_eq!(
        code(
            store.accept_preparation::<()>("owner", "activate", submitted, || panic!(
                "activation key resolved"
            ))
        ),
        "command_conflict"
    );
    store
        .accept_preparation("owner", "prepare", submitted, || {
            Ok((operation(151, 2), mapping_recipe(), ()))
        })
        .unwrap();
    assert_eq!(
        code(
            store.accept_activation::<()>("owner", "prepare", intent, || panic!(
                "preparation key resolved"
            ))
        ),
        "command_conflict"
    );
}
