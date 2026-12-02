use super::*;
use serde_json::json;

#[test]
fn checkpoint_metadata_preserves_exact_shape_and_full_width_byte_counts() {
    let original = CheckpointSnapshot {
        reference: CheckpointRef {
            service_id: u64::MAX,
            id: u64::MAX - 1,
        },
        metadata: CommittedCheckpointMetadata {
            compatibility: CommittedCheckpointCompatibility {
                format_version: 2,
                numerical_profile: "qwen35/gguf/reference-cpu-v1".into(),
                model_state_identity: std::array::from_fn(|i| 255 - i as u8),
            },
            position: (1 << 53) + 1,
            state_bytes: u64::MAX - 64,
            payload_bytes: u64::MAX - 32,
            file_bytes: u64::MAX,
            layer_count: 24,
        },
    };
    let expected = json!({
        "reference": { "service_id": u64::MAX, "id": u64::MAX - 1 },
        "metadata": {
            "compatibility": {
                "format_version": 2,
                "numerical_profile": "qwen35/gguf/reference-cpu-v1",
                "model_state_identity": original.metadata.compatibility.model_state_identity,
            },
            "position": (1u64 << 53) + 1,
            "state_bytes": u64::MAX - 64,
            "payload_bytes": u64::MAX - 32,
            "file_bytes": u64::MAX,
            "layer_count": 24,
        },
    });
    assert_eq!(serde_json::to_value(&original).unwrap(), expected);
    assert_eq!(
        serde_json::from_value::<CheckpointSnapshot>(expected.clone()).unwrap(),
        original,
    );

    #[cfg(all(
        feature = "native",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    {
        let mut wire = expected;
        for pointer in [
            "/reference/service_id",
            "/reference/id",
            "/metadata/position",
            "/metadata/state_bytes",
            "/metadata/payload_bytes",
            "/metadata/file_bytes",
        ] {
            let value = wire.pointer_mut(pointer).unwrap();
            *value = json!(value.as_u64().unwrap().to_string());
        }
        assert_eq!(crate::wire::encode(&original).unwrap(), wire);
        assert_eq!(
            crate::wire::decode_response::<CheckpointSnapshot>(wire).unwrap(),
            original,
        );
    }

    #[cfg(all(
        feature = "cpu",
        feature = "model-qwen35",
        feature = "state-checkpoint"
    ))]
    {
        // Old model exports and minimal-client DTOs are the same types.
        let model: zerogravity_model_qwen35::CommittedCheckpointMetadata = original.metadata;
        let _: zerogravity_model_qwen35::CommittedCheckpointCompatibility = model.compatibility;
    }
}
