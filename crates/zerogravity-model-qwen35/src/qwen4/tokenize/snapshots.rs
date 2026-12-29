//! Pair original text files with an independently approved weight family.
use super::super::Cached;
use super::{
    AtomicBool, Binding, Error, MAX_CONFIG, MAX_RANK_BYTES, NativeTokenizer, Result, TextSource,
    check_cancelled,
};
use std::sync::Arc;
use zerogravity_artifacts::{
    cache::{FileRole, SnapshotDescriptorLease, SnapshotLease, TransferAdmission},
    source_weights::WindowOpenLimits,
};
use zerogravity_core::resource_arbiter::{AllocationClass, AllocationRequest};

/// Each canonical manifest SHA-256 covers its own source revision, paths,
/// roles, lengths and file digests. Approval must come from outside the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextSnapshotIds<'a> {
    pub original: &'a str,
    pub weights: &'a str,
}

impl NativeTokenizer<'_> {
    pub fn snapshot_ids(&self) -> Option<TextSnapshotIds<'_>> {
        let Binding::Cached(cached) = &self.binding else {
            return None;
        };
        Some(TextSnapshotIds {
            original: &cached.original_sha256,
            weights: &cached.weights_sha256,
        })
    }
}

impl NativeTokenizer<'static> {
    /// Load from held descriptors only. The parsed vocabulary owns its model;
    /// neither input lease nor raw text copies are needed for generation.
    pub fn from_snapshots(
        original: &SnapshotLease,
        weights: &SnapshotDescriptorLease,
        expected: TextSnapshotIds<'_>,
        limits: WindowOpenLimits,
        host: &TransferAdmission,
        cancelled: &AtomicBool,
    ) -> Result<Self> {
        check_cancelled(cancelled)?;
        if expected.original == expected.weights
            || original.manifest_sha256() != expected.original
            || weights.manifest_sha256() != expected.weights
        {
            return Err(Error::Malformed("Qwen4 snapshot identity mismatch".into()));
        }
        let asset = |path, role, limit| {
            let entry = original.entry(path)?;
            if entry.role() != role || entry.bytes() == 0 {
                return Err(Error::Malformed(format!("invalid Qwen4 asset: {path}")));
            }
            if entry.bytes() > limit {
                return Err(Error::Limit(format!("Qwen4 asset size: {path}")));
            }
            Ok(entry)
        };
        let config = asset("config.json", FileRole::Config, MAX_CONFIG)?;
        // The HF resolver classifies .model as auxiliary, not tokenizer JSON.
        let ranks = asset("tiktoken.model", FileRole::Auxiliary, MAX_RANK_BYTES as u64)?;
        let tokens = asset("tokenizer_config.json", FileRole::Tokenizer, MAX_CONFIG)?;
        let generation = asset("generation_config.json", FileRole::Config, MAX_CONFIG)?;
        let index = weights
            .manifest()
            .entries()
            .iter()
            .find(|e| e.role() == FileRole::Index);
        let plan = if let Some(index) = index {
            if weights.manifest().source() != original.manifest().source()
                || weights.entry("config.json")?.digest() != config.digest()
            {
                return Err(Error::Malformed(
                    "Qwen4 original weights/config mismatch".into(),
                ));
            }
            weights.indexed_safetensors_windows(index.path(), limits, host)?
        } else {
            weights.prepare_split_gguf_windows(limits, host)?
        };
        // File copies only. The model admits its parser and retained metadata.
        let _staging = host.arbiter.admit(
            &host.resource,
            host.owner.clone(),
            &[AllocationRequest {
                kind: AllocationClass::TransferStaging,
                bytes: config.bytes() + ranks.bytes() + tokens.bytes() + generation.bytes(),
            }],
        )?;
        let read = |entry: &zerogravity_artifacts::cache::ManifestEntry| {
            check_cancelled(cancelled)?;
            original.read_verified(entry.path(), entry.bytes())
        };
        let json = read(config)?;
        let ranks = read(ranks)?;
        let tokens = read(tokens)?;
        let generation = read(generation)?;
        let model = if index.is_some() {
            TextSource::bind_cancellable(
                plan.open_cancellable(cancelled)?,
                &json,
                config.digest(),
                cancelled,
            )?
        } else {
            TextSource::open(plan, &json, config.digest(), cancelled)?
        };
        check_cancelled(cancelled)?;
        // Cached owner, Arc counts and both manifest digests.
        let metadata = model
            .source()
            .reserve_workspace(size_of::<Cached>() + 2 * size_of::<usize>() + 2 * 64)?;
        let binding = Binding::Cached(Arc::new(Cached {
            model,
            original_sha256: expected.original.to_owned(),
            weights_sha256: expected.weights.to_owned(),
            _metadata: metadata,
        }));
        Self::build(binding, &ranks, &tokens, &generation, cancelled)
    }
}
