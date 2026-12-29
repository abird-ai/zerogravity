//! Private raw Safetensors completion on the existing sequential CPU worker.
//! No public route, automatic selection or fallback.
use super::arc_owner_bytes;
use crate::{
    Runtime,
    cache::{CacheOptions, CacheStore, FileRole, ManifestEntry, SnapshotDescriptorLease},
    runtime::TextConfig,
    tokenize::QwenTokenizer,
    tokenize_admission::{self, Retained},
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};
use yoke::{Yoke, Yokeable};
use zerogravity_artifacts::{SourceWeights, artifact::ArtifactFormat};
use zerogravity_core::{
    Error, Result,
    identity::SourceIdentity,
    resource_arbiter::{AllocationClass, GlobalResourceLease},
};
use zerogravity_engine::{
    diagnostics::{ArtifactDescription, ModelDetails},
    model_instance::{PreparedModel, TextTokenizer, execution::*},
    router::{
        Router, ServiceError,
        pending::{self, ServingHost},
        validate_alias, validate_config,
        worker::{Active, SchedulerSnapshot},
    },
};
use zerogravity_model_qwen35::reference::{
    OriginalCpuSession, layer::LayerMath, source::CpuSource, state::StateBridge,
};

type Service<T> = std::result::Result<T, ServiceError>;

/// Explicit arithmetic and source authority. Never infer a different
/// checkpoint or quantization from the files found in a cache.
#[derive(Clone, Copy)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum Source<'a> {
    IndexedBf16(&'a str),
    DynamicFp8(&'a str),
}
impl<'a> Source<'a> {
    fn snapshot(self) -> &'a str {
        match self {
            Self::IndexedBf16(pin) | Self::DynamicFp8(pin) => pin,
        }
    }
}

struct Tokens {
    native: QwenTokenizer,
    stops: [u32; 2],
    _retained: Retained,
    _charge: GlobalResourceLease,
}
impl TextTokenizer for Tokens {
    fn eos(&self) -> u32 {
        self.stops[0]
    }
    fn is_stop(&self, id: u32) -> bool {
        self.stops.contains(&id)
    }
    fn prompt_token_bound(&self, n: usize, chat: bool) -> usize {
        self.native.prompt_token_bound(n, chat)
    }
    fn admitted_prompt_scratch_bound(&self, n: usize, chat: bool) -> Result<u64> {
        if chat {
            return Err(Error::Unsupported("raw completion only".into()));
        }
        self.native.admitted_prompt_scratch_bound(n, false)
    }
    fn prompt_tokens(&self, text: &str, chat: bool) -> Result<Vec<u32>> {
        if chat {
            return Err(Error::Unsupported("raw completion only".into()));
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
    bound: Yoke<Bound<'static>, Option<Box<SourceWeights>>>,
    tokens: Arc<Tokens>,
    snapshot: Box<str>,
    context: usize,
    single_slot: bool,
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
    fn describe(&self) -> Result<ModelDetails> {
        Ok(super::cpu::direct_details(
            ArtifactDescription {
                family: "qwen35".into(),
                format: ArtifactFormat::Safetensors,
                cache_snapshot: Some(self.snapshot.to_string()),
                // The manifest verifies local contents, not an upstream revision.
                revision: None,
            },
            self.cpu().binding().config().geometry().layers.len(),
            self.cpu().binding().host_reserved_bytes()?,
        ))
    }
    fn validate_chat(&self) -> Service<()> {
        Err(ServiceError::new(400, "raw_only", "raw completion only"))
    }
}

// Paths are unique in a verified manifest. Other config and tokenizer
// entries (e.g. preprocessor_config.json and vocab.json) are not substitutes.
fn assets<'a>(entries: &'a [ManifestEntry], source: Source<'_>) -> Result<[&'a ManifestEntry; 3]> {
    let asset = |path: &str, role| {
        entries
            .iter()
            .find(|e| e.path() == path && e.role() == role && e.bytes() != 0)
            .ok_or_else(|| Error::Malformed(format!("missing or invalid Qwen asset: {path}")))
    };
    let weights = match source {
        Source::IndexedBf16(_) => asset("model.safetensors.index.json", FileRole::Index)?,
        Source::DynamicFp8(_) => {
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
            asset("model.safetensors", FileRole::Weights)?
        }
    };
    Ok([
        weights,
        asset("config.json", FileRole::Config)?,
        asset("tokenizer.json", FileRole::Tokenizer)?,
    ])
}

/// The approved manifest binds paths, roles, extents and component digests.
/// Read only from the original lease; no cache refs or paths are reopened.
pub(super) fn prepare(
    host: &ServingHost,
    alias: &str,
    lease: &SnapshotDescriptorLease,
    source: Source<'_>,
    context: usize,
    active: usize,
    cancelled: &AtomicBool,
) -> Service<Arc<Model>> {
    check_cancelled(cancelled)?;
    let approved_snapshot = source.snapshot();
    if lease.manifest_sha256() != approved_snapshot {
        return Err(Error::Malformed("Qwen snapshot identity mismatch".into()).into());
    }
    let [file, config, tokenizer] = assets(lease.manifest().entries(), source)?;
    let indexed = match source {
        Source::IndexedBf16(pin) => {
            let spec = crate::models::qwen_source_inventory::for_snapshot(pin)
                .ok_or_else(|| Error::Unsupported("unapproved indexed Qwen source".into()))?;
            if config.digest() != spec.config_sha || file.digest() != spec.index_sha {
                return Err(Error::Malformed("indexed Qwen source mismatch".into()).into());
            }
            Some(spec)
        }
        Source::DynamicFp8(_) => None,
    };
    const CONFIG_LIMIT: u64 = 1 << 20;
    const TOKENIZER_LIMIT: u64 = 16 << 20;
    let admission = host.transfer_admission(alias, "source")?;
    let _inputs = host.admit(
        alias,
        "inputs",
        AllocationClass::Scratch,
        pending::checked_sum(&[
            CONFIG_LIMIT,
            TOKENIZER_LIMIT,
            indexed.map_or(0, |_| file.bytes()),
        ])?,
    )?;
    let cfg = lease.read_verified(config.path(), CONFIG_LIMIT)?;
    let (retained, native) = {
        let bytes = lease.read_verified(tokenizer.path(), TOKENIZER_LIMIT)?;
        let boot =
            tokenize_admission::approve_arbiter(&admission, "bootstrap")?.for_source(&bytes)?;
        let retained = boot.retain_arbiter(&admission, "tokenizer")?;
        let _constructor = boot.constructor_of_arbiter(&admission, "constructor", &bytes)?;
        check_cancelled(cancelled)?;
        let native = QwenTokenizer::from_approved_bytes(&bytes)?;
        boot.verify(&native)?;
        (retained, native)
    };
    check_cancelled(cancelled)?;
    let max_token_bytes = native.max_token_bytes()?;
    let charge = host.admit(
        alias,
        "model",
        AllocationClass::ImmutableWeights,
        pending::checked_sum(&[
            arc_owner_bytes::<Model>()?,
            size_of::<SourceWeights>() as u64,
            approved_snapshot.len() as u64,
        ])?,
    )?;
    // Select by immutable source extent and configured capacity, never by
    // transient pressure. Both paths retain this lease's exact descriptors
    // through authentication; a failed admission does not switch strategies.
    let limit = host
        .budget_snapshot()
        .ok_or_else(|| Error::State("missing host budget".into()))?
        .limit_bytes;
    let weight_bytes = lease
        .manifest()
        .entries()
        .iter()
        .filter(|e| e.role() == FileRole::Weights)
        .try_fold(0u64, |n, e| {
            n.checked_add(e.bytes())
                .ok_or_else(|| Error::Limit("indexed weight extent".into()))
        })?;
    let bound = if let Some(spec) = indexed
        && weight_bytes > limit
    {
        let plan = lease.indexed_safetensors_windows(
            file.path(),
            zerogravity_artifacts::source_weights::WindowOpenLimits {
                max_source_bytes: spec.max_source,
                max_metadata_bytes: 64 << 20,
                max_shards: spec.shard_count,
                max_tensors: spec.tensor_limit,
                scan_chunk_bytes: 1 << 20,
            },
            &admission,
        )?;
        let verified = plan
            .without_window_cache()
            .open_cancellable(cancelled)
            .map_err(|e| execution_error(e, cancelled))?;
        let text = zerogravity_model_qwen35::source::owned::QwenOriginalWindowText::bind(
            verified,
            &cfg,
            config.digest(),
            file.digest(),
        )?;
        let cpu = CpuSource::bind_windowed_bf16(text, cancelled)
            .map_err(|e| execution_error(e, cancelled))?;
        Yoke::new_owned(Bound(cpu))
    } else {
        let weights = if let Some(spec) = indexed {
            lease.indexed_safetensors(
                file.path(),
                zerogravity_artifacts::source_weights::SourceOpenLimits {
                    max_owned_bytes: spec.max_source,
                    max_metadata_bytes: 64 << 20,
                    max_shards: spec.shard_count,
                    max_tensors: spec.tensor_limit,
                },
                &admission,
            )?
        } else {
            lease.single_safetensors(file.path(), 2 << 30, &admission)?
        };
        check_cancelled(cancelled)?;
        Yoke::<Bound<'static>, _>::try_attach_to_cart(Box::new(weights), |w| {
            match source {
                Source::IndexedBf16(_) => {
                    CpuSource::bind_indexed_bf16(w, &cfg, config.digest(), file.digest())
                }
                Source::DynamicFp8(_) => {
                    CpuSource::bind_dynamic_fp8(w, &cfg, config.digest(), file.digest())
                }
            }
            .map(Bound)
        })?
        .wrap_cart_in_option()
    };
    check_cancelled(cancelled)?;
    let cpu = &bound.get().0;
    let config = cpu.binding().config();
    let (math, stops) = match source {
        Source::IndexedBf16(_) => (
            LayerMath::bf16_cpu_avx2_diagnostic(cpu),
            native.indexed_completion_stops(config)?,
        ),
        Source::DynamicFp8(_) => (
            LayerMath::dynamic_fp8_diagnostic(cpu)?,
            [native.base_completion_eos(config)?; 2],
        ),
    };
    StateBridge::new(&math).diagnostic_state_bytes(context as u64)?;
    let token_charge = host.admit(
        alias,
        "tokens",
        AllocationClass::ImmutableWeights,
        arc_owner_bytes::<Tokens>()?,
    )?;
    let tokens = Arc::new(Tokens {
        native,
        stops,
        _retained: retained,
        _charge: token_charge,
    });
    Ok(Arc::new(Model {
        bound,
        tokens,
        snapshot: approved_snapshot.into(),
        context,
        single_slot: active == 1,
        max_token_bytes,
        _charge: charge,
    }))
}

fn check_cancelled(cancelled: &AtomicBool) -> Service<()> {
    if cancelled.load(Ordering::Acquire) {
        return Err(ServiceError::new(
            499,
            "cancelled",
            "CPU preparation cancelled",
        ));
    }
    Ok(())
}

fn execution_error(error: Error, cancelled: &AtomicBool) -> ServiceError {
    if cancelled.load(Ordering::Acquire) {
        ServiceError::from_core(499, "cancelled", error)
    } else {
        ServiceError::inference(error)
    }
}

struct OriginalCpu;
impl Executor for OriginalCpu {
    type Model = Arc<Model>;
    type State = OriginalCpuSession;
    type Lease = ();
    type Ready = std::convert::Infallible;
    fn open(
        model: &Self::Model,
        _: &str,
        _: &Arc<AtomicBool>,
        _: &ServingHost,
    ) -> Service<(Self::State, ())> {
        let session = OriginalCpuSession::for_completion(model.cpu(), 1, model.tokens.stops)?;
        Ok((
            if model.single_slot {
                session.with_prompt_window()
            } else {
                session
            },
            (),
        ))
    }
    fn prefill(_: &Self::Model) -> Prefill {
        Prefill::Chunks(1)
    }
    fn group(_: &Self::Model) -> usize {
        0
    }
    fn frontier(s: &Self::State) -> usize {
        s.binding().frontier() as usize
    }
    fn selected(s: &mut Self::State) -> Service<u32> {
        s.selected()
            .ok_or_else(|| ServiceError::new(500, "missing_feedback", "no committed readout"))
    }
    fn has_feedback(s: &Self::State) -> bool {
        s.selected().is_some()
    }
    fn single(row: &mut Active<Self>) -> Service<SingleCompleted> {
        crate::cpu::runtime::in_worker(|| {
            row.state
                .advance(row.model.cpu(), &row.prompt, &row.cancelled)
        })
        .map_err(|e| execution_error(e, &row.cancelled))?;
        let readout = Self::has_feedback(&row.state);
        Ok(SingleCompleted {
            completion: Completion {
                model_tokens: 1,
                committed_roots: 1,
                state_only: !readout,
                ..Default::default()
            },
            published: Ok(Published {
                consumed: 1,
                readout,
                observed_at: Instant::now(),
                observation: None,
            }),
        })
    }
    fn diagnostics(
        _: &BTreeMap<String, Self::Model>,
        snapshot: &SchedulerSnapshot,
    ) -> Service<serde_json::Value> {
        Ok(serde_json::json!({"host":snapshot.host}))
    }
}

/// The runtime holds its load slot through verification, startup and any
/// unpublished worker retirement. The snapshot must be approved by the caller.
#[cfg_attr(not(test), expect(dead_code, reason = "no public original CPU route"))]
pub(crate) fn load(
    runtime: &Runtime,
    alias: &str,
    cache: CacheOptions,
    source: Source<'_>,
    config: TextConfig,
    cancelled: &AtomicBool,
) -> Service<()> {
    runtime.engine.configure_text_cancellable(cancelled, || {
        config.validate_limits(runtime.engine.limits())?;
        validate_alias(alias)?;
        validate_config(
            1,
            config.workers,
            config.active_per_worker,
            config.max_context,
            config.max_output,
            config.max_pending,
        )?;
        if config.workers != 1 {
            return Err(ServiceError::new(
                400,
                "invalid_config",
                "original CPU requires one sequential worker",
            ));
        }
        let host = ServingHost::new(config.host_mib)?;
        let model = {
            let store = CacheStore::open_existing(cache)?;
            let lease = store
                .open_snapshot_descriptors_cancellable(source.snapshot(), cancelled)
                .map_err(|e| execution_error(e, cancelled))?;
            crate::cpu::runtime::admit_global_rayon(
                &host.transfer_admission(alias, "global-rayon")?,
            )?;
            prepare(
                &host,
                alias,
                &lease,
                source,
                config.max_context,
                config.active_per_worker,
                cancelled,
            )?
        };
        check_cancelled(cancelled)?;
        Router::with_executor::<OriginalCpu>(
            BTreeMap::from([(alias.to_owned(), model)]),
            host,
            WorkerConfig {
                workers: config.workers,
                active: config.active_per_worker,
                context: config.max_context,
                output: config.max_output,
                max_pending: config.max_pending,
                policy: WorkPolicy::Sequential,
            },
        )
    })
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
        assert!(assets(&files, Source::DynamicFp8("")).is_ok());
        assert!(assets(&files, Source::IndexedBf16("")).is_err());
        files.push(entry("model.safetensors.index.json", Index));
        assert!(assets(&files, Source::DynamicFp8("")).is_err());
        assert!(assets(&files, Source::IndexedBf16("")).is_ok());
        files.pop();
        files.push(entry("shard.safetensors", Weights));
        assert!(assets(&files, Source::DynamicFp8("")).is_err());
        files.pop();
        files[4] = entry("tokenizer.json", Auxiliary);
        assert!(assets(&files, Source::DynamicFp8("")).is_err());
        files[4] = entry("tokenizer.json", Tokenizer);
        files.remove(3);
        assert!(assets(&files, Source::DynamicFp8("")).is_err());
    }
}
