//! Private CPU preparation from one independently approved Base snapshot.
//! No source discovery, catalog registration or request scheduling.
use super::arc_owner_bytes;
use crate::{
    cache::{FileRole, ManifestEntry, SnapshotLease},
    tokenize::QwenTokenizer,
    tokenize_admission::{self, Retained},
};
use std::sync::Arc;
use yoke::{Yoke, Yokeable};
use zerogravity_artifacts::SourceWeights;
use zerogravity_core::{
    Error, Result,
    identity::SourceIdentity,
    resource_arbiter::{AllocationClass, GlobalResourceLease},
};
use zerogravity_engine::{
    model_instance::{PreparedModel, TextTokenizer},
    router::{ServiceError, pending::ServingHost, validate_alias},
};
use zerogravity_model_qwen35::reference::{
    layer::LayerMath, source::CpuSource, state::StateBridge,
};

struct Tokens {
    native: QwenTokenizer,
    eos: u32,
    _retained: Retained,
    _charge: GlobalResourceLease,
}
impl TextTokenizer for Tokens {
    // Base completion stops at text_config.eos_token_id, NOT the chat delimiter.
    fn eos(&self) -> u32 {
        self.eos
    }
    fn prompt_token_bound(&self, n: usize, chat: bool) -> usize {
        self.native.prompt_token_bound(n, chat)
    }
    fn admitted_prompt_scratch_bound(&self, n: usize, chat: bool) -> Result<u64> {
        if chat {
            return Err(Error::Unsupported("raw FP8 completion only".into()));
        }
        self.native.admitted_prompt_scratch_bound(n, false)
    }
    fn prompt_tokens(&self, text: &str, chat: bool) -> Result<Vec<u32>> {
        if chat {
            return Err(Error::Unsupported("raw FP8 completion only".into()));
        }
        self.native.prompt_tokens(text, false)
    }
    fn decode_scratch_bound(&self, n: usize) -> usize {
        self.native.decode_scratch_bound(n)
    }
    fn decode(&self, ids: &[u32], skip: bool) -> Result<String> {
        self.native.decode(ids, skip)
    }
}

// The worker outlives setup. Keep the once-bound views and original weight
// leases together until the last model handle is gone.
#[derive(Yokeable)]
struct Bound<'a>(CpuSource<'a>);
pub(crate) struct Model {
    bound: Yoke<Bound<'static>, Box<SourceWeights>>,
    tokens: Arc<Tokens>,
    context: usize,
    max_token_bytes: usize,
    _charge: GlobalResourceLease,
}
impl Model {
    pub(crate) fn cpu(&self) -> &CpuSource<'_> {
        &self.bound.get().0
    }
}

impl PreparedModel for Model {
    fn source(&self) -> SourceIdentity {
        self.cpu().binding().source_identity()
    }
    fn tokenizer(&self) -> Arc<dyn TextTokenizer> {
        self.tokens.clone()
    }
    fn max_context(&self) -> usize {
        self.context
    }
    fn max_token_bytes(&self) -> usize {
        self.max_token_bytes
    }
    fn vocabulary_size(&self) -> u64 {
        self.cpu().binding().config().geometry().vocab_size
    }
    fn validate_chat(&self) -> std::result::Result<(), ServiceError> {
        Err(ServiceError::new(
            400,
            "raw_only",
            "raw FP8 completion only",
        ))
    }
}

// Paths are unique in a verified manifest. Other config and tokenizer
// entries (e.g. preprocessor_config.json and vocab.json) are not substitutes.
fn assets(entries: &[ManifestEntry]) -> Result<[&ManifestEntry; 3]> {
    if entries
        .iter()
        .filter(|e| e.role() == FileRole::Weights)
        .count()
        != 1
        || entries.iter().any(|e| e.role() == FileRole::Index)
    {
        return Err(Error::Unsupported(
            "expected one unindexed Qwen FP8 weight file".into(),
        ));
    }
    let asset = |path: &str, role| {
        entries
            .iter()
            .find(|e| e.path() == path && e.role() == role && e.bytes() != 0)
            .ok_or_else(|| Error::Malformed(format!("missing or invalid Qwen FP8 asset: {path}")))
    };
    Ok([
        asset("model.safetensors", FileRole::Weights)?,
        asset("config.json", FileRole::Config)?,
        asset("tokenizer.json", FileRole::Tokenizer)?,
    ])
}

/// The approved manifest binds paths, roles, extents and component digests.
/// Read only from the original lease; no cache refs or paths are reopened.
#[cfg_attr(not(test), expect(dead_code, reason = "no public FP8 route"))]
pub(crate) fn prepare(
    host: &ServingHost,
    alias: &str,
    lease: &SnapshotLease,
    approved_snapshot: &str,
    context: usize,
) -> std::result::Result<Arc<Model>, ServiceError> {
    validate_alias(alias)?;
    if lease.manifest_sha256() != approved_snapshot {
        return Err(Error::Malformed("Qwen FP8 snapshot identity mismatch".into()).into());
    }
    let [file, config, tokenizer] = assets(lease.manifest().entries())?;
    const CONFIG_LIMIT: u64 = 1 << 20;
    const TOKENIZER_LIMIT: u64 = 16 << 20;
    let admission = host.transfer_admission(alias, "source")?;
    let _inputs = host.admit(
        alias,
        "inputs",
        AllocationClass::Scratch,
        CONFIG_LIMIT + TOKENIZER_LIMIT,
    )?;
    let cfg = lease.read_verified(config.path(), CONFIG_LIMIT)?;
    let (retained, native) = {
        let bytes = lease.read_verified(tokenizer.path(), TOKENIZER_LIMIT)?;
        let boot =
            tokenize_admission::approve_arbiter(&admission, "bootstrap")?.for_source(&bytes)?;
        let retained = boot.retain_arbiter(&admission, "tokenizer")?;
        let _constructor = boot.constructor_of_arbiter(&admission, "constructor", &bytes)?;
        let native = QwenTokenizer::from_approved_bytes(&bytes)?;
        boot.verify(&native)?;
        (retained, native)
    };
    let max_token_bytes = native.max_token_bytes()?;
    let charge = host.admit(
        alias,
        "model",
        AllocationClass::ImmutableWeights,
        arc_owner_bytes::<Model>()? + size_of::<SourceWeights>() as u64,
    )?;
    let weights = lease.single_safetensors(file.path(), 2 << 30, &admission)?;
    let bound = Yoke::<Bound<'static>, _>::try_attach_to_cart(Box::new(weights), |w| {
        CpuSource::bind_dynamic_fp8(w, &cfg, config.digest(), file.digest()).map(Bound)
    })?;
    let cpu = &bound.get().0;
    let eos = native.base_completion_eos(cpu.binding().config())?;
    let math = LayerMath::dynamic_fp8_diagnostic(cpu)?;
    StateBridge::new(&math).diagnostic_state_bytes(context as u64)?;
    let token_charge = host.admit(
        alias,
        "tokens",
        AllocationClass::ImmutableWeights,
        arc_owner_bytes::<Tokens>()?,
    )?;
    let tokens = Arc::new(Tokens {
        native,
        eos,
        _retained: retained,
        _charge: token_charge,
    });
    Ok(Arc::new(Model {
        bound,
        tokens,
        context,
        max_token_bytes,
        _charge: charge,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_roles_and_single_weight_are_required() {
        use FileRole::*;
        let entry = |path, role| ManifestEntry::new(path, "a".repeat(64), 1, role).unwrap();
        let mut files = vec![
            entry("preprocessor_config.json", Config),
            entry("vocab.json", Tokenizer),
            entry("model.safetensors", Weights),
            entry("config.json", Config),
            entry("tokenizer.json", Tokenizer),
        ];
        assert!(assets(&files).is_ok());
        files.push(entry("shard.safetensors", Weights));
        assert!(assets(&files).is_err());
        files.pop();
        files[4] = entry("tokenizer.json", Auxiliary);
        assert!(assets(&files).is_err());
        files[4] = entry("tokenizer.json", Tokenizer);
        files.remove(3);
        assert!(assets(&files).is_err());
    }
}
