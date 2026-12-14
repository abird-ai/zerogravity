//! Pair original text files with one independently approved split weight family.
use super::{
    AtomicBool, Error, MAX_CONFIG, MAX_RANK_BYTES, NativeTokenizer, Result, TextSource,
    WindowWorkspace, check_cancelled,
};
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

pub(super) enum Binding<'m> {
    Borrowed(&'m TextSource),
    Cached(Box<Cached>),
}

pub(super) struct Cached {
    model: TextSource,
    original_sha256: String,
    _metadata: WindowWorkspace,
}

impl Binding<'_> {
    pub(super) fn model(&self) -> &TextSource {
        match self {
            Self::Borrowed(model) => model,
            Self::Cached(cached) => &cached.model,
        }
    }
}

impl NativeTokenizer<'_> {
    pub fn snapshot_ids(&self) -> Option<TextSnapshotIds<'_>> {
        let Binding::Cached(cached) = &self.binding else {
            return None;
        };
        Some(TextSnapshotIds {
            original: &cached.original_sha256,
            weights: cached.model.source().verified_shard_index_sha256(),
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
        let plan = weights.prepare_split_gguf_windows(limits, host)?;
        // Bounded above by 19 MiB. Account config parsing and the bounded
        // PLE head directory until the retained model takes over.
        let _staging = host.arbiter.admit(
            &host.resource,
            host.owner.clone(),
            &[
                AllocationRequest {
                    kind: AllocationClass::TransferStaging,
                    bytes: config.bytes() + ranks.bytes() + tokens.bytes() + generation.bytes(),
                },
                AllocationRequest {
                    kind: AllocationClass::Scratch,
                    bytes: 16 * config.bytes() + (64 << 10),
                },
            ],
        )?;
        let read = |entry: &zerogravity_artifacts::cache::ManifestEntry| {
            check_cancelled(cancelled)?;
            original.read_verified(entry.path(), entry.bytes())
        };
        let json = read(config)?;
        let ranks = read(ranks)?;
        let tokens = read(tokens)?;
        let generation = read(generation)?;
        let model = TextSource::open(plan, &json, config.digest(), cancelled)?;
        check_cancelled(cancelled)?;
        // Config bytes bound the retained strings and layer tags. Keep the
        // two original digests and one (offset, size) per lookup head.
        let metadata = model.source().reserve_workspace(
            size_of::<Cached>()
                + json.len()
                + 2 * 64
                + 2 * model.config().heads_per_ngram as usize * size_of::<(u64, u64)>(),
        )?;
        let binding = Binding::Cached(Box::new(Cached {
            model,
            original_sha256: expected.original.to_owned(),
            _metadata: metadata,
        }));
        Self::build(binding, &ranks, &tokens, &generation, cancelled)
    }
}
