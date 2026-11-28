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
