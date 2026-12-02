#![cfg(all(
    feature = "cache",
    feature = "cpu",
    feature = "model-qwen35",
    feature = "text",
    any(target_os = "linux", windows)
))]
//! Tiny ordinary gates plus explicitly ignored, original-checkpoint A3 parity.
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::{
    fs::File,
    io::Cursor,
    path::{Path, PathBuf},
};
#[cfg(target_os = "linux")]
use std::{fs::OpenOptions, io::Write};
use zerogravity::cache::{
    CacheLimits, CacheOptions, CacheStore, FileRole, Manifest, ManifestEntry, ManifestSource,
    TransferAdmission,
};
#[cfg(target_os = "linux")]
use zerogravity::cache::{ReclaimMode, ReclaimOutcome};
use zerogravity::prepare::PreparedQwen;
use zerogravity::resource_arbiter::{PhysicalDeviceKey, ResourceArbiter, ResourceOwner};

const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
fn admission(bytes: u64) -> TransferAdmission {
    let arbiter = ResourceArbiter::new();
    let resource = PhysicalDeviceKey::new("host", "cache-prepare").unwrap();
    arbiter.register(resource.clone(), bytes).unwrap();
    TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("fixture", "prepare").unwrap(),
    }
}
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "zg-a3-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        assert!(!root.exists());
        Self(root)
    }
    fn store(&self) -> CacheStore {
        CacheStore::open(CacheOptions::new(
            Some(self.0.clone()),
            16 * 1024 * 1024 * 1024,
        ))
        .unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if self.0.exists() {
            std::fs::remove_dir_all(&self.0).unwrap();
        }
    }
}

#[test]
fn repeated_cached_source_clients_share_one_unchanged_budget() {
    use zerogravity::resource_arbiter::{AllocationClass, AllocationRequest};
    let bytes = 128 * 1024 * 1024;
    let a = zerogravity::prepare::cached_source_admission(bytes).unwrap();
    let b = zerogravity::prepare::cached_source_admission(bytes).unwrap();
    assert_eq!(a.resource, b.resource);
    assert!(zerogravity::prepare::cached_source_admission(bytes + 1).is_err());
    assert!(zerogravity::prepare::cached_source_admission(0).is_err());
    let held = a
        .arbiter
        .admit(
            &a.resource,
            a.owner.clone(),
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes,
            }],
        )
        .unwrap();
    assert!(
        b.arbiter
            .admit(
                &b.resource,
                b.owner.clone(),
                &[AllocationRequest {
                    kind: AllocationClass::Scratch,
                    bytes: 1
                }]
            )
            .is_err()
    );
    drop(held);
    assert_eq!(b.arbiter.snapshot(&b.resource).unwrap().reserved, 0);
    assert_eq!(b.arbiter.snapshot(&b.resource).unwrap().limit, bytes);
    drop(
        b.arbiter
            .admit(
                &b.resource,
                b.owner.clone(),
                &[AllocationRequest {
                    kind: AllocationClass::Scratch,
                    bytes: 1,
                }],
            )
            .unwrap(),
    );
}

#[test]
fn role_and_staging_admission_fail_without_model_source_allocation() {
    let fixture = Fixture::new();
    let store = fixture.store();
    let memory = admission(128 * 1024 * 1024);
    let entries = [
        ("model.gguf", FileRole::Weights),
        ("config.json", FileRole::Config),
        ("tokenizer.json", FileRole::Tokenizer),
    ]
    .into_iter()
    .map(|(path, role)| ManifestEntry::new(path, ABC, 3, role).unwrap())
    .collect();
    let manifest = Manifest::new(
        ManifestSource::new("local", "fixture", "v1").unwrap(),
        entries,
        &CacheLimits::default(),
    )
    .unwrap();
    let mut tx = store
        .begin(manifest, &memory, Arc::new(AtomicBool::new(false)))
        .unwrap();
    for path in ["model.gguf", "config.json", "tokenizer.json"] {
        tx.import_object(path, &mut Cursor::new(b"abc")).unwrap();
    }
    tx.commit(Some("fixture")).unwrap();
    let snapshot = store.resolve_ref("fixture").unwrap();
    let denied = admission(1);
    let assert_staging_denied = |result: zerogravity::Result<PreparedQwen>| {
        match result {
            Err(zerogravity::Error::Resource(limit)) => {
                assert_eq!(limit.available, 1);
                assert!(limit.requested > limit.available);
            }
            Err(error) => panic!("expected resource admission refusal: {error}"),
            Ok(_) => panic!("unexpected preparation with insufficient staging budget"),
        }
        assert_eq!(
            denied.arbiter.snapshot(&denied.resource).unwrap().reserved,
            0
        );
    };
    use zerogravity::artifacts::SnapshotFile;
    let selected = |path| SnapshotFile {
        snapshot: "fixture",
        path,
    };
    assert_staging_denied(PreparedQwen::from_cache(
        &store,
        selected("model.gguf"),
        selected("config.json"),
        selected("tokenizer.json"),
        &denied,
    ));
    assert!(matches!(
        PreparedQwen::from_cache(
            &store,
            selected("config.json"),
            selected("config.json"),
            selected("tokenizer.json"),
            &memory
        ),
        Err(zerogravity::Error::Malformed(_))
    ));
    assert!(
        PreparedQwen::from_cache(
            &store,
            selected("../model.gguf"),
            selected("config.json"),
            selected("tokenizer.json"),
            &memory
        )
        .is_err()
    );

    assert_staging_denied(PreparedQwen::from_snapshots(
        &snapshot,
        "model.gguf",
        &snapshot,
        "config.json",
        &snapshot,
        "tokenizer.json",
        &denied,
    ));
    assert_eq!(
        denied.arbiter.snapshot(&denied.resource).unwrap().reserved,
        0
    );
    assert!(matches!(
        PreparedQwen::from_snapshots(
            &snapshot,
            "config.json",
            &snapshot,
            "config.json",
            &snapshot,
            "tokenizer.json",
            &memory
        ),
        Err(zerogravity::Error::Malformed(_))
    ));
    assert!(
        PreparedQwen::from_snapshots(
            &snapshot,
            "model.gguf",
            &snapshot,
            "config.json",
            &snapshot,
            "tokenizer.json",
            &memory
        )
        .is_err()
    );
    assert_eq!(
        memory.arbiter.snapshot(&memory.resource).unwrap().reserved,
        0
    );
}

fn import_real(
    store: &CacheStore,
    original: &Path,
    hashes: [&str; 3],
    memory: &TransferAdmission,
) -> String {
    let paths = [
        ("model.gguf", FileRole::Weights),
        ("config.json", FileRole::Config),
        ("tokenizer.json", FileRole::Tokenizer),
    ];
    let entries = paths
        .iter()
        .zip(hashes)
        .map(|((path, role), hash)| {
            ManifestEntry::new(
                *path,
                hash,
                std::fs::metadata(original.join(path)).unwrap().len(),
                *role,
            )
            .unwrap()
        })
        .collect();
    let manifest = Manifest::new(
        ManifestSource::new("local", "approved/qwen35", hashes[0]).unwrap(),
        entries,
        &CacheLimits::default(),
    )
    .unwrap();
    let digest = manifest.digest().unwrap();
    let mut tx = store
        .begin(manifest, memory, Arc::new(AtomicBool::new(false)))
        .unwrap();
    for (path, _) in paths {
        tx.import_object(path, &mut File::open(original.join(path)).unwrap())
            .unwrap();
    }
    tx.commit(Some("model")).unwrap();
    digest
}
#[derive(Clone, Copy)]
enum ImportRoute {
    Original,
    #[cfg(target_os = "linux")]
    HfCache,
}
#[cfg(target_os = "linux")]
fn import_hf_real(
    store: &CacheStore,
    destination: &Path,
    original: &Path,
    hashes: [&str; 3],
    memory: &TransferAdmission,
) -> String {
    use zerogravity::cache::import_hf::{HfImportEntry, HfImportRequest};
    let external = Fixture::new();
    let repository = external.0.join("models--approved--qwen35");
    let commit = "1".repeat(40);
    let snapshot = repository.join("snapshots").join(&commit);
    std::fs::create_dir_all(&snapshot).unwrap();
    let entries = [
        ("model.gguf", FileRole::Weights),
        ("config.json", FileRole::Config),
        ("tokenizer.json", FileRole::Tokenizer),
    ];
    for (path, _) in entries {
        let copied = std::fs::copy(original.join(path), snapshot.join(path)).unwrap();
        assert_eq!(
            copied,
            std::fs::metadata(original.join(path)).unwrap().len()
        );
    }
    let request = HfImportRequest::new(
        repository,
        "approved/qwen35",
        commit,
        entries
            .into_iter()
            .zip(hashes)
            .map(|((path, role), hash)| {
                HfImportEntry::new(path, role, Some(hash.to_string())).unwrap()
            })
            .collect(),
    )
    .unwrap();
    let plan = request
        .prepare(
            &CacheLimits::default(),
            memory,
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
    let receipt = plan
        .apply(CacheOptions::new(
            Some(destination.to_owned()),
            16 * 1024 * 1024 * 1024,
        ))
        .unwrap();
    let zerogravity::cache::CommitOutcome::Durable(imported) = receipt.outcome() else {
        panic!("approved local import must be durable");
    };
    let digest = imported.digest().to_string();
    let lease = store.open_snapshot(&digest).unwrap();
    assert_eq!(lease.manifest().source().provider(), "local-hf-cache");
    for ((path, _), hash) in entries.into_iter().zip(hashes) {
        let entry = lease
            .manifest()
            .entries()
            .iter()
            .find(|e| e.path() == path)
            .unwrap();
        assert_eq!(entry.digest(), hash);
        assert_eq!(
            entry.bytes(),
            std::fs::metadata(original.join(path)).unwrap().len()
        );
    }
    // Bind the initial test alias through the existing publisher/cache-hit path;
    // the importer itself exposes no ref operation. Empty input must not be read.
    let mut alias = store
        .begin(
            lease.manifest().clone(),
            memory,
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
    for (path, _) in entries {
        alias.import_object(path, &mut std::io::empty()).unwrap();
    }
    let zerogravity::cache::CommitOutcome::Durable(bound) = alias.commit(Some("model")).unwrap()
    else {
        panic!("fixture alias must be durable");
    };
    assert_eq!(bound.digest(), digest);
    drop(lease);
    drop(receipt);
    // Remove all synthetic source bodies before preparation/inference. Keep the
    // empty owned outer directory for the existing Fixture destructor.
    std::fs::remove_dir_all(external.0.join("models--approved--qwen35")).unwrap();
    assert_eq!(std::fs::read_dir(&external.0).unwrap().count(), 0);
    digest
}
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "requires the approved original Qwen3.5 .8B/2B GGUF/config/tokenizers; sequential CPU only"]
fn approved_cached_models_match_direct_source_exactly() {
    qualify_approved_models(ImportRoute::Original);
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires approved original checkpoints; creates private HF source copies; sequential CPU only"]
fn approved_hf_import_models_match_direct_source_exactly() {
    qualify_approved_models(ImportRoute::HfCache);
}

fn qualify_approved_models(route: ImportRoute) {
    for (name, model_hash, config_hash) in [
        (
            "qwen35-0.8b",
            "57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf",
            "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
        ),
        (
            "qwen35-2b",
            "91c102fc9a86de80e427057ee938e1e34fcaf3bba956b7296e252406e05f36f6",
            "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4",
        ),
    ] {
        let original = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/models")
            .join(name);
        let fixture = Fixture::new();
        let store = fixture.store();
        let memory = admission(5 * 1024 * 1024 * 1024);
        let hashes = [
            model_hash,
            config_hash,
            "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
        ];
        let digest = match route {
            ImportRoute::Original => import_real(&store, &original, hashes, &memory),
            #[cfg(target_os = "linux")]
            ImportRoute::HfCache => import_hf_real(&store, &fixture.0, &original, hashes, &memory),
        };
        let lease = match route {
            ImportRoute::Original => store.resolve_ref("model").unwrap(),
            #[cfg(target_os = "linux")]
            ImportRoute::HfCache => store.open_snapshot(&digest).unwrap(),
        };
        for path in ["config.json", "tokenizer.json"] {
            let entry = lease
                .manifest()
                .entries()
                .iter()
                .find(|entry| entry.path() == path)
                .unwrap()
                .clone();
            let sidecar = Manifest::new(
                ManifestSource::new("local", format!("approved/{path}"), entry.digest()).unwrap(),
                vec![entry],
                &CacheLimits::default(),
            )
            .unwrap();
            let mut tx = store
                .begin(sidecar, &memory, Arc::new(AtomicBool::new(false)))
                .unwrap();
            tx.import_object(path, &mut File::open(original.join(path)).unwrap())
                .unwrap();
            tx.commit(Some(path)).unwrap();
        }
        let config_lease = store.resolve_ref("config.json").unwrap();
        let tokenizer_lease = store.resolve_ref("tokenizer.json").unwrap();
        assert_ne!(
            config_lease.manifest().digest().unwrap(),
            lease.manifest().digest().unwrap()
        );
        assert_ne!(
            tokenizer_lease.manifest().digest().unwrap(),
            config_lease.manifest().digest().unwrap()
        );
        let denied = admission(64 * 1024 * 1024);
        match PreparedQwen::from_snapshots(
            &lease,
            "model.gguf",
            &config_lease,
            "config.json",
            &tokenizer_lease,
            "tokenizer.json",
            &denied,
        ) {
            Err(zerogravity::Error::Resource(limit)) => {
                assert_eq!(limit.resource, "host memory");
                assert!(limit.requested > limit.available);
            }
            Err(error) => panic!("expected resource admission refusal: {error}"),
            Ok(_) => panic!("unexpected preparation with insufficient source budget"),
        }
        assert_eq!(
            denied.arbiter.snapshot(&denied.resource).unwrap().reserved,
            0
        );
        let cached = PreparedQwen::from_snapshots(
            &lease,
            "model.gguf",
            &config_lease,
            "config.json",
            &tokenizer_lease,
            "tokenizer.json",
            &memory,
        )
        .unwrap();
        let direct = PreparedQwen::from_paths(
            &original.join("model.gguf"),
            &original.join("config.json"),
            &original.join("tokenizer.json"),
        )
        .unwrap();
        assert_eq!(cached.model().geometry().vocab_size, 248320);
        assert_eq!(
            cached.model().source_bytes() as u64,
            std::fs::metadata(original.join("model.gguf"))
                .unwrap()
                .len()
        );
        assert_ne!(
            cached.model().source_identity(),
            direct.model().source_identity()
        );
        assert_eq!(
            cached.tokenizer().prompt_tokens("Hi", false).unwrap(),
            direct.tokenizer().prompt_tokens("Hi", false).unwrap()
        );
        assert_eq!(
            memory.arbiter.snapshot(&memory.resource).unwrap().reserved,
            cached.model().source_bytes() as u64
        );
        let retained_model = cached.model().clone();
        let mut actual = cached.model().new_session().unwrap();
        let sibling = cached.model().new_session().unwrap();
        let sibling_state = sibling.state_fingerprint();
        let mut expected = direct.model().new_session().unwrap();
        // Retarget the cache alias to independent metadata-only data; opened
        // lease and prepared immutable source remain the original identities.
        let sidecar = Manifest::new(
            ManifestSource::new("local", "approved/sidecar", config_hash).unwrap(),
            vec![
                lease
                    .manifest()
                    .entries()
                    .iter()
                    .find(|e| e.path() == "config.json")
                    .unwrap()
                    .clone(),
            ],
            &CacheLimits::default(),
        )
        .unwrap();
        let mut update = store
            .begin(sidecar, &memory, Arc::new(AtomicBool::new(false)))
            .unwrap();
        update
            .import_object(
                "config.json",
                &mut File::open(original.join("config.json")).unwrap(),
            )
            .unwrap();
        update.commit(Some("model")).unwrap();
        assert_ne!(
            store
                .resolve_ref("model")
                .unwrap()
                .manifest()
                .digest()
                .unwrap(),
            digest
        );
        assert_eq!(lease.manifest().digest().unwrap(), digest);
        drop(lease);
        drop(config_lease);
        drop(tokenizer_lease);
        // Mutate only the newly imported PRIVATE cache copy, never originals.
        // Opened immutable model bytes must remain independent of cache inodes.
        #[cfg(target_os = "linux")]
        {
            OpenOptions::new()
                .write(true)
                .open(fixture.0.join("blobs/sha256").join(model_hash))
                .unwrap()
                .write_all(b"X")
                .unwrap();
            assert!(store.open_snapshot(&digest).is_err());
            let before_reclamation = store.usage().unwrap().used_bytes;
            let ReclaimOutcome::Durable(reclaimed) = store
                .reclaim_snapshot(&digest, ReclaimMode::Apply, &AtomicBool::new(false))
                .unwrap()
            else {
                panic!("private cached weights must be reclaimable after source copying");
            };
            assert!(!fixture.0.join("snapshots").join(&digest).exists());
            assert!(!fixture.0.join("blobs/sha256").join(model_hash).exists());
            assert_eq!(reclaimed.used_before_bytes(), before_reclamation);
            assert_eq!(
                reclaimed.used_after_bytes(),
                Some(store.usage().unwrap().used_bytes)
            );
            assert!(reclaimed.used_after_bytes().unwrap() < before_reclamation);
        }
        assert_eq!(
            memory.arbiter.snapshot(&memory.resource).unwrap().reserved,
            retained_model.source_bytes() as u64
        );
        drop(cached);
        assert_eq!(
            memory.arbiter.snapshot(&memory.resource).unwrap().reserved,
            retained_model.source_bytes() as u64
        );
        for (position, token) in [11, 353].into_iter().enumerate() {
            let actual_logits = actual.forward(token).unwrap();
            let expected_logits = expected.forward(token).unwrap();
            assert_eq!(actual_logits.len(), 248320);
            assert_eq!(expected_logits.len(), 248320);
            assert_eq!(
                bits(&actual_logits),
                bits(&expected_logits),
                "{name} token{token} full vocabulary"
            );
            assert_eq!(actual.position(), position + 1);
            assert_eq!(expected.position(), position + 1);
            let actual_domains = actual.snapshot().domain_values();
            let expected_domains = expected.snapshot().domain_values();
            assert_eq!(actual_domains.len(), 42);
            assert_eq!(actual_domains.len(), expected_domains.len());
            for ((a_slot, a), (e_slot, e)) in actual_domains.iter().zip(&expected_domains) {
                assert_eq!(a_slot, e_slot);
                assert_eq!(bits(a), bits(e), "{name} {a_slot:?}");
            }
            assert_eq!(sibling.position(), 0);
            assert_eq!(sibling.root_id(), 0);
            assert_eq!(sibling.state_fingerprint(), sibling_state);
        }
        assert!(
            actual
                .snapshot()
                .domain_values()
                .iter()
                .any(|(_, v)| v.iter().any(|v| *v != 0.0))
        );
        assert!(expected.restore(&actual.snapshot()).is_err());
        drop(actual);
        drop(sibling);
        assert_eq!(
            memory.arbiter.snapshot(&memory.resource).unwrap().reserved,
            retained_model.source_bytes() as u64
        );
        drop(retained_model);
        assert_eq!(
            memory.arbiter.snapshot(&memory.resource).unwrap().reserved,
            0
        );
        println!(
            "A3_CACHE_CPU_PASS model={name} tokens=2 full_vocab=exact all_state_domains=exact independent_sessions=1 rawlease_lifetime=exact mutation_isolated={maintenance} reclamation_isolated={maintenance}",
            maintenance = if cfg!(target_os = "linux") {
                "1"
            } else {
                "untested"
            }
        );
    }
}

// Reuse the approved real import and the existing public language-chain
// comparison. The environment selects only which already-qualified backend
// executes this ignored test, never an automatic runtime fallback.
#[cfg(target_os = "linux")]
#[path = "support/language_pipeline.rs"]
mod language_pipeline;

#[cfg(target_os = "linux")]
#[test]
#[ignore = "actual approved Qwen 0.8B GGUF cache import; explicit CPU or CUDA policy"]
fn declared_cached_sources_reuse_exact_snapshot_and_refuse_retargeted_pin() {
    use zerogravity::{
        Runtime,
        models::TextLoadPolicy,
        pipelines::ModelInstance,
        run::{ResponseEvent, TaskTarget, TextControls, TextTask},
        runtime::TextConfig,
    };
    let original = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/models/qwen35-0.8b");
    let fixture = Fixture::new();
    let store = fixture.store();
    let memory = admission(5 * 1024 * 1024 * 1024);
    let hashes = [
        "57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf",
        "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
        "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    ];
    let digest = import_real(&store, &original, hashes, &memory);
    let declarations = [
        ModelInstance {
            id: "first".into(),
            target: "qwen3.5-0.8b".into(),
            source: Some("catalog:model".into()),
            snapshot: None,
            model_config: None,
            tokenizer: None,
            native_artifacts: None,
        },
        ModelInstance {
            id: "alias".into(),
            target: "qwen3.5-0.8b".into(),
            source: Some("catalog:model".into()),
            snapshot: Some(digest.clone()),
            model_config: None,
            tokenizer: None,
            native_artifacts: None,
        },
    ];
    let policy = || {
        if std::env::var_os("ZG_CACHED_DECLARED_CUDA").is_some() {
            #[cfg(feature = "qwen35-cuda-serving")]
            {
                return TextLoadPolicy::Gpu {
                    backend: zerogravity::devices::GpuBackend::Cuda,
                    profile: zerogravity::builtins::text::GpuProfile {
                        workers: 1,
                        active: 1,
                        context: 512,
                        output: 3,
                        host_mib: 8192,
                        provider_mib: 2048,
                        device_mib: 5120,
                        cohort_width: 0,
                        max_pending: Some(16),
                    },
                };
            }
            #[cfg(not(feature = "qwen35-cuda-serving"))]
            panic!("explicit CUDA qualification feature required");
        }
        TextLoadPolicy::Cpu(TextConfig {
            max_context: 128,
            max_output: 3,
            host_mib: 8192,
            ..Default::default()
        })
    };
    // Direct CLI selection uses the very same immutable snapshot and actual
    // target metadata. Keep this selection across a later reference change.
    let selected =
        zerogravity::prepare::selection::Selection::resolve(&declarations[0], 32, Some(&fixture.0))
            .unwrap();
    assert_eq!(selected.model_target(), "qwen3.5-0.8b");
    assert!(selected.source_label().contains(&digest));
    let runtime = Runtime::builder().build().unwrap();
    let snapshot_owner = || {
        let snapshot = runtime.snapshot().unwrap();
        assert_eq!(
            (snapshot.status.loaded_models, snapshot.status.loaded_owners),
            (2, 1)
        );
        let owner = &snapshot.catalog[0];
        assert_eq!(owner.aliases, ["alias", "first"]);
        let details = &owner.capabilities.as_ref().unwrap().details;
        assert_eq!(
            details.artifact.as_ref().unwrap().cache_snapshot.as_deref(),
            Some(digest.as_str())
        );
        assert!(
            details.source_host_reserved_bytes.unwrap()
                >= std::fs::metadata(original.join("model.gguf"))
                    .unwrap()
                    .len()
        );
        (owner.registration_id, owner.source)
    };
    let run = |alias| {
        let mut stream = runtime
            .submit_task(TextTask {
                target: TaskTarget::Model(alias),
                input: "1, 2, 3,",
                controls: TextControls::new(3.try_into().unwrap()),
            })
            .unwrap();
        loop {
            match stream.next().unwrap().expect("terminal event") {
                ResponseEvent::Done { output, .. } => return output,
                ResponseEvent::Error(error) => panic!("{error}"),
                _ => {}
            }
        }
    };
    runtime
        .models()
        .load_declared(&declarations, policy(), Some(&fixture.0))
        .unwrap();
    let first = snapshot_owner();
    let output = run("first");
    assert_eq!(run("alias"), output);
    let owner = runtime.models().resolve("first").unwrap();
    runtime.models().unload(&owner).unwrap();
    drop(owner);
    assert_eq!(
        runtime.status().phase,
        zerogravity::diagnostics::RuntimePhase::Empty
    );

    let graph = language_pipeline::graph(declarations.to_vec());
    let plan = runtime
        .load_pipeline_with_cache(&graph, "chain", policy(), Some(&fixture.0))
        .unwrap();
    let second = snapshot_owner();
    assert_ne!(first, second);
    assert_eq!(
        plan.stages()[0].registration_id(),
        plan.stages()[1].registration_id()
    );
    // Retarget the mutable ref while the already prepared owner is live.
    let lease = store.open_snapshot(&digest).unwrap();
    let entry = lease
        .manifest()
        .entries()
        .iter()
        .find(|e| e.path() == "config.json")
        .unwrap()
        .clone();
    let sidecar = Manifest::new(
        ManifestSource::new("local", "approved/sidecar", entry.digest()).unwrap(),
        vec![entry],
        &CacheLimits::default(),
    )
    .unwrap();
    let mut update = store
        .begin(sidecar, &memory, Arc::new(AtomicBool::new(false)))
        .unwrap();
    update
        .import_object(
            "config.json",
            &mut File::open(original.join("config.json")).unwrap(),
        )
        .unwrap();
    update.commit(Some("model")).unwrap();
    drop(lease);
    assert_eq!(snapshot_owner(), second);
    assert_eq!(run("first"), output);
    language_pipeline::compare_prepared(&runtime, &plan, "1, 2, 3,", 3);
    let owner = runtime.models().resolve("alias").unwrap();
    runtime.models().unload(&owner).unwrap();
    drop((owner, plan));
    assert!(
        runtime
            .models()
            .load_declared(&declarations, policy(), Some(&fixture.0))
            .is_err()
    );
    assert_eq!(
        runtime.status().phase,
        zerogravity::diagnostics::RuntimePhase::Empty
    );
    runtime.shutdown().unwrap();

    // No new ref lookup: the earlier dry-run's exact selected snapshot can
    // still materialize under its original bounded direct-CPU envelope.
    // Avoid a redundant CPU model materialization in the physical CUDA run.
    if std::env::var_os("ZG_CACHED_DECLARED_CUDA").is_none() {
        let direct = admission(selected.planning_bytes());
        let prepared = selected.prepare(&direct).unwrap();
        drop(prepared);
        assert_eq!(
            direct.arbiter.snapshot(&direct.resource).unwrap().reserved,
            0
        );
    }
    println!(
        "DECLARED_CACHED_SOURCE_PASS snapshot={digest} cuda={}",
        std::env::var_os("ZG_CACHED_DECLARED_CUDA").is_some()
    );
}
