use super::*;
use crate::pipelines::{ModelInstance, Pipeline, PipelineEdge, PipelineNode, ValueKind};

fn definition() -> TaskDefinition {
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
                name: "review".into(),
                input: ValueKind::Text,
                output: ValueKind::Text,
                realtime: false,
                chat_context: None,
                steps: vec![
                    PipelineNode {
                        id: "draft".into(),
                        kind: "llm".into(),
                        model: Some("writer".into()),
                    },
                    PipelineNode {
                        id: "review".into(),
                        kind: "llm".into(),
                        model: Some("writer".into()),
                    },
                ],
                links: vec![
                    PipelineEdge {
                        from: "input.value".into(),
                        to: "draft.text".into(),
                    },
                    PipelineEdge {
                        from: "draft.text".into(),
                        to: "review.text".into(),
                    },
                    PipelineEdge {
                        from: "review.text".into(),
                        to: "output.value".into(),
                    },
                ],
            }],
            routes: Vec::new(),
        },
        pipeline: "review".into(),
        bindings: vec![TaskBinding {
            model: "writer".into(),
            reference: ModelReference {
                alias: "original".into(),
                registration_id: 17,
                service_id: 7,
            },
        }],
    }
}
fn bindings(registration: u64) -> Vec<TaskBinding> {
    let mut bindings = definition().bindings;
    bindings[0].reference.registration_id = registration;
    bindings
}
fn code<T>(result: Result<T>) -> &'static str {
    match result {
        Err(error) => error.into_service().code,
        Ok(_) => panic!("expected a structured authoring refusal"),
    }
}
fn registration(definition: &TaskDefinition) -> u64 {
    definition.bindings[0].reference.registration_id
}

#[test]
fn exact_serial_recipe_lifecycle_is_atomic_immutable_scoped_and_bounded() {
    let registry = Arc::new(Registry::new(7, AuthoringLimits::default()).unwrap());
    let original = registry.create(definition()).unwrap();
    assert_eq!(
        registry.validate(original).unwrap(),
        ValidationReport {
            stages: 2,
            retention: Retention::ServiceLifetime,
        }
    );
    let snapshot = registry.get_draft(original).unwrap();
    let frozen = registry.freeze(original).unwrap();
    let decoded: TaskDefinition =
        serde_json::from_slice(&serde_json::to_vec(snapshot.as_ref()).unwrap()).unwrap();
    assert_eq!(decoded.validate(7).unwrap().stages, 2);

    let invalid = vec![
        TaskEdit::Bindings(bindings(99)),
        TaskEdit::Graph(PipelinePatch {
            output: Some(ValueKind::AudioPcm),
            ..Default::default()
        }),
    ];
    assert_eq!(
        code(registry.edit(original, invalid)),
        "unsupported_task_definition"
    );
    assert_eq!(registration(&registry.get_draft(original).unwrap()), 17);
    // Two simultaneous writers have exactly one successful compare-and-swap.
    let mut attempts = Vec::new();
    for registration in [18, 19] {
        let registry = Arc::clone(&registry);
        attempts.push(std::thread::spawn(move || {
            registry.edit(original, vec![TaskEdit::Bindings(bindings(registration))])
        }));
    }
    let results: Vec<_> = attempts
        .into_iter()
        .map(|attempt| attempt.join().unwrap())
        .collect();
    assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
    let updated = results.into_iter().find_map(Result::ok).unwrap();
    assert_eq!(updated.version, 2);
    assert_eq!(code(registry.freeze(original)), "stale_draft_version");
    assert_eq!(
        code(registry.edit(original, vec![TaskEdit::Bindings(bindings(20))])),
        "stale_draft_version"
    );
    assert_eq!(registration(&registry.revision(frozen).unwrap()), 17);
    assert_eq!(registration(&snapshot), 17);
    let derived = registry.derive(frozen).unwrap();
    let derived = registry
        .edit(derived, vec![TaskEdit::Bindings(bindings(21))])
        .unwrap();
    assert_eq!(registration(&registry.get_draft(derived).unwrap()), 21);
    assert_ne!(registration(&registry.get_draft(updated).unwrap()), 21);
    assert_eq!(registration(&registry.revision(frozen).unwrap()), 17);

    assert_eq!(
        code(registry.get_draft(DraftRef {
            service_id: 8,
            ..updated
        })),
        "foreign_authoring_reference"
    );
    let mut foreign = definition();
    foreign.bindings[0].reference.service_id = 8;
    assert_eq!(code(registry.create(foreign)), "foreign_task_binding");
    let mut duplicate = definition();
    duplicate.bindings.push(duplicate.bindings[0].clone());
    assert_eq!(code(registry.create(duplicate)), "invalid_task_bindings");
    let mut pinned = definition();
    pinned.graph.models[0].source = Some("/private/not-opened.gguf".into());
    let error = registry.create(pinned).unwrap_err().into_service();
    assert_eq!(error.code, "unsupported_task_definition");
    assert!(!error.message.contains("private"));
    assert_eq!(
        code(registry.edit(updated, vec![TaskEdit::Bindings(bindings(22)); 65])),
        "invalid_task_edit_batch"
    );
    assert_eq!(
        code(registry.get_draft(DraftRef {
            service_id: 7,
            id: frozen.id,
            version: 1
        })),
        "authoring_kind_mismatch"
    );
    registry.remove_draft(updated).unwrap();
    assert_eq!(code(registry.get_draft(updated)), "authoring_expired");
    registry.remove_revision(frozen).unwrap();
    assert_eq!(code(registry.revision(frozen)), "authoring_expired");
    assert_eq!(
        code(registry.revision(RevisionRef {
            service_id: 7,
            id: u64::MAX
        })),
        "authoring_not_found"
    );

    let limited = Registry::new(
        7,
        AuthoringLimits {
            max_count: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let first = limited.create(definition()).unwrap();
    assert_eq!(code(limited.freeze(first)), "authoring_capacity");
    limited.remove_draft(first).unwrap();
    assert!(limited.create(definition()).unwrap().id > first.id);
    let bytes = encoded_bytes(&definition(), usize::MAX).unwrap() + RECORD_BYTES;
    let limited = Registry::new(
        7,
        AuthoringLimits {
            max_count: 64,
            max_bytes: bytes,
        },
    )
    .unwrap();
    let first = limited.create(definition()).unwrap();
    let mut larger = bindings(23);
    larger[0].reference.alias.push_str("-larger");
    assert_eq!(
        code(limited.edit(first, vec![TaskEdit::Bindings(larger)])),
        "authoring_capacity"
    );
    assert_eq!(registration(&limited.get_draft(first).unwrap()), 17);
}
