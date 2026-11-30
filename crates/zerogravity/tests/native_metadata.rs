//! Opt-in self-hosted two-build gate; never invokes Cargo from a running test.
//!
//! Build a minimal observer (use `native` instead of `native,mcp` for typed-only):
//! ```sh
//! cargo test -p zerogravity --no-default-features --features native,mcp \
//!   --test native_metadata --no-run --message-format=json > /tmp/zg-native-metadata-build.jsonl
//! reader=$(python3 -c 'import json; rows=[json.loads(s) for s in open("/tmp/zg-native-metadata-build.jsonl")]; print(next(r["executable"] for r in rows if r.get("reason")=="compiler-artifact" and r["target"]["name"]=="native_metadata" and r.get("executable")))')
//! ZG_NATIVE_METADATA_READER="$reader" cargo test -p zerogravity \
//!   --no-default-features --features native,cpu,cache,model-qwen35,state-checkpoint \
//!   --test native_metadata metadata::rich_host_minimal_reader \
//!   -- --ignored --exact --nocapture --test-threads=1
//! ```
//! Cargo's hashed executables allow both builds in the same target directory.
//! Linux only. The rich host needs the approved cached HF 0.8B source used by
//! model_mapping/durable_preparation and target/models/qwen35-0.8b/{model.gguf,
//! config.json} used by committed_checkpoint. No downloads or GPU are needed.
//!
//! Real coverage: admitted CPU region preparation, immutable authoring and saved
//! recipes, native committed checkpoint save/import, typed queries and operation().
//! Numerical RMS execution, restored continuation, synthetic integer/schema edges
//! and HF/GGUF equivalence are not this gate's claims; existing tests own them.
//! With `mcp`, also verify the actual exposed-tools/remote-capability intersection;
//! portable native reads do not invent local MCP tools or execution capabilities.
#![cfg(all(feature = "native", target_os = "linux"))]

#[cfg(all(
    feature = "cpu",
    feature = "cache",
    feature = "model-qwen35",
    feature = "state-checkpoint"
))]
#[path = "native/metadata.rs"]
mod metadata;
#[allow(dead_code)]
#[path = "support/native_metadata.rs"]
mod support;

// No backend-enabled executable even contains the reader entry point.
#[cfg(not(any(
    feature = "cpu",
    feature = "cache",
    feature = "text",
    feature = "model-qwen35",
    feature = "model-gemma4",
    feature = "state-checkpoint",
    feature = "cuda",
    feature = "hip",
    feature = "vulkan"
)))]
#[path = "support"]
mod lean {
    use super::support;
    #[cfg(feature = "mcp")]
    #[path = "metadata_mcp.rs"]
    mod metadata_mcp;

    #[tokio::test]
    #[ignore = "observer entry point; launched only by the separately built rich host"]
    async fn unlike_feature_metadata_reader() {
        use zerogravity::native::Endpoint;
        let path = std::path::PathBuf::from(
            std::env::var_os(support::EVIDENCE_ENV).expect("host-provided native evidence"),
        );
        let endpoint = Endpoint::new(
            std::env::var_os(support::ENDPOINT_ENV).expect("host-provided private native endpoint"),
        )
        .unwrap();
        let original: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let oracle: support::Oracle = serde_json::from_value(original.clone()).unwrap();
        // Compare the same JSON writer on both builds. `to_value` widens f32 to
        // f64; the writer preserves its shortest round-trip decimal (e.g. RMS epsilon).
        let observed: serde_json::Value =
            serde_json::from_slice(&serde_json::to_vec(&oracle).unwrap()).unwrap();
        assert_eq!(
            observed, original,
            "reader discarded or changed host metadata"
        );
        let _control = support::read_from(&oracle, &endpoint).await;
        #[cfg(feature = "mcp")]
        {
            use zerogravity::client::adapter::TaskOperationState;
            let TaskOperationState::RegionSucceeded(region) = &oracle.1.state else {
                panic!("original successful region operation required")
            };
            metadata_mcp::verify(_control, oracle.1.id, region.model).await;
        }
        // Written only after typed reads, operation(), and optional MCP verification.
        std::fs::write(path.with_extension("ok"), support::COMPLETED).unwrap();
    }
}
