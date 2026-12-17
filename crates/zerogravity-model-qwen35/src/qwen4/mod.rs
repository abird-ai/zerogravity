//! Source-bound Qwen4 MoE text traversal. No product generation route.
//! Keep the original configuration separate from the converted GGUF identity.
mod config;
#[cfg(feature = "cpu")]
mod forward;
#[cfg(all(feature = "cpu", feature = "text"))]
mod generation;
#[cfg(feature = "cpu")]
mod indexer;
mod lookup;
#[cfg(feature = "cpu")]
mod residual;
#[cfg(feature = "cpu")]
mod rows;
#[cfg(feature = "cpu")]
mod state;
mod tensors;
#[cfg(feature = "text")]
mod tokenize;
#[cfg(feature = "text")]
pub use tokenize::{EncodedPrompt, NativeTokenizer, PromptSize, TextSnapshotIds, TokenFile};
#[cfg(test)]
mod tests;

use crate::{Error, Result};
pub use config::{LayerType, TextConfig};
#[cfg(feature = "cpu")]
pub use forward::{TextAttempt, TextSession};
#[cfg(all(feature = "cpu", feature = "text"))]
pub use generation::{
    FinishReason, Greedy, GreedySession, OwnedGreedy, Prefill, TextStep, TextStream,
};
#[cfg(feature = "cpu")]
pub use indexer::{IndexAttempt, IndexSelection, Indexer};
pub use lookup::{Lookup, LookupHistory};
#[cfg(feature = "cpu")]
pub use residual::{ResidualAttempt, ResidualStack};
use sha2::{Digest, Sha256};
use zerogravity_artifacts::{
    artifact::GgufValue,
    source_weights::{VerifiedTensorSource, VerifiedWindowPlan},
};

/// Authenticated trunk layout. The optional draft block is not a trunk layer.
pub struct TextSource {
    source: VerifiedTensorSource,
    config_sha256: String,
    config: TextConfig,
    lookup: lookup::Table,
    #[cfg(feature = "cpu")]
    output: zerogravity_artifacts::source_weights::VerifiedProjection,
}

// A cached session retains the original metadata charge and verified source.
// Direct component callers still borrow their caller-owned source.
#[cfg(any(feature = "cpu", feature = "text"))]
#[derive(Clone)]
enum Binding<'m> {
    Borrowed(&'m TextSource),
    #[cfg(feature = "text")]
    Cached(std::sync::Arc<Cached>),
}

#[cfg(feature = "text")]
struct Cached {
    model: TextSource,
    original_sha256: String,
    _metadata: zerogravity_artifacts::source_weights::WindowWorkspace,
}

#[cfg(any(feature = "cpu", feature = "text"))]
impl Binding<'_> {
    fn model(&self) -> &TextSource {
        match self {
            Self::Borrowed(model) => model,
            #[cfg(feature = "text")]
            Self::Cached(cached) => &cached.model,
        }
    }
}

impl TextSource {
    /// Bind the post-gather PLE scalar separately from the post-dot
    /// scales of the declared dense and routed projections.
    pub fn open(
        plan: VerifiedWindowPlan,
        config_json: &[u8],
        expected_config_sha256: &str,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<Self> {
        let source = plan.open_with_gguf_experts(Some(lookup::WEIGHT), cancelled)?;
        Self::bind(source, config_json, expected_config_sha256)
    }

    /// The caller supplies the independently approved original config digest.
    pub fn bind(
        source: VerifiedTensorSource,
        config_json: &[u8],
        expected_config_sha256: &str,
    ) -> Result<Self> {
        if source.gguf_architecture() != Some("qwen4exp") {
            return Err(Error::Unsupported("expected split qwen4exp GGUF".into()));
        }
        if config_json.len() as u64 > crate::config::MAX_CONFIG {
            return Err(Error::Limit("Qwen4 configuration size".into()));
        }
        let config_sha256 = format!("{:x}", Sha256::digest(config_json));
        if config_sha256 != expected_config_sha256 {
            return Err(Error::Malformed("Qwen4 config SHA256 mismatch".into()));
        }
        let header = Header(&source);
        let (config, drafts) = config::bind(&header, config_json)?;
        let lookup = lookup::Table::bind(&header, &config)?;
        tensors::validate(&source, &config, drafts, &lookup)?;
        Ok(Self {
            #[cfg(feature = "cpu")]
            output: source.gguf_projection("output.weight")?,
            source,
            config_sha256,
            config,
            lookup,
        })
    }

    pub fn source(&self) -> &VerifiedTensorSource {
        &self.source
    }
    pub fn config(&self) -> &TextConfig {
        &self.config
    }
    pub fn config_sha256(&self) -> &str {
        &self.config_sha256
    }
    /// Zero-based, unlike the original config.
    pub fn lookup_layer(&self) -> usize {
        self.config.ple_layer_ids[0] as usize - 1
    }
}

#[cfg(any(feature = "cpu", feature = "text"))]
fn check_cancelled(flag: &std::sync::atomic::AtomicBool) -> Result<()> {
    if flag.load(std::sync::atomic::Ordering::Acquire) {
        Err(Error::State("Qwen4 execution cancelled".into()))
    } else {
        Ok(())
    }
}

struct Header<'a>(&'a VerifiedTensorSource);
impl Header<'_> {
    fn get(&self, key: &str) -> Option<&GgufValue> {
        self.0.gguf_value(&format!("qwen4exp.{key}"))
    }
    fn require(&self, key: &str, expected: GgufValue) -> Result<()> {
        if self.get(key) != Some(&expected) {
            return Err(Error::Malformed(format!(
                "Qwen4 GGUF/config mismatch: {key}"
            )));
        }
        Ok(())
    }
    fn dimension(&self, key: &str, expected: u64) -> Result<()> {
        self.require(
            key,
            GgufValue::U32(
                u32::try_from(expected)
                    .map_err(|_| Error::Limit(format!("Qwen4 dimension: {key}")))?,
            ),
        )
    }
}
