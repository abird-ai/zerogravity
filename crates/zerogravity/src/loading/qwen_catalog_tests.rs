//! Source-only qualification, never a GPU/device request. The 2B replay needs
//! ZEROGRAVITY_QWEN2B_TRUSTED_CACHE and ~5 GiB scratch. The 0.8B replay needs
//! ZG_QWEN08_TRUSTED_CACHE pointing at a read-only input cache containing legacy
//! d7c7... and about 4 GiB temporary disk. Optionally retain the result for a
//! physical test via ZG_QWEN08_QUALIFIED_CACHE (new path under a private parent).
//! Run with acquisition,model-qwen35; compiling hip or cuda additionally checks
//! the normal original-source authenticator, still without initializing a GPU.
use super::*;
use crate::{
    acquisition::http::{HttpRequest, HttpResponse},
    cache::{CacheLimits, DigestProvenance, Manifest},
    models::find_named_cached,
    pipeline::ModelInstance,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs::File, io::Cursor, path::PathBuf, sync::Mutex};

const TARGET: &str = "qwen3.5-0.8b";
const LEGACY: &str = "d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c";
const MODERN: &str = "2814682c31ff3b26be3edd5cbef59f2c01246021ee6523b18a9e6d9e76151634";
const PIN: &str = "2fc06364715b967f1860aea9cf38778875588b17";
const REPO: &str = "Qwen/Qwen3.5-0.8B";
const TREE: &[u8] = include_bytes!("../../tests/fixtures/qwen08_hf_tree.json");
const MODERN_MANIFEST: &[u8] = include_bytes!("../../tests/fixtures/qwen08_modern_manifest.json");
const DISK: u64 = 8 * 1024 * 1024 * 1024;

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("zg-qwen-catalog-{}-{stamp}", std::process::id()));
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn model(pin: Option<&str>) -> ModelInstance {
    ModelInstance {
        id: "main".into(),
        target: TARGET.into(),
        source: Some(TARGET.into()),
        model_config: None,
        tokenizer: None,
        native_artifacts: None,
        snapshot: pin.map(str::to_owned),
    }
}

#[test]
fn qwen08_missing_source_and_preview_expect_modern_without_cache_effects() {
    let directory = Directory::new();
    let root = directory.0.join("absent");
    let crate::loading::source::Selection::Missing(missing) =
        crate::loading::source::select_model_in(&mut model(None), Some(&root)).unwrap()
    else {
        panic!("missing catalog source")
    };
    assert_eq!(missing.expected_snapshot().unwrap(), MODERN);
    assert_eq!(
        crate::models::qwen_target_for_snapshot(LEGACY),
        Some(TARGET)
    );
    assert_eq!(
        crate::models::qwen_target_for_snapshot(MODERN),
        Some(TARGET)
    );
    let runtime = Runtime::builder().build().unwrap();
    let mut request = PullRequest::catalog(TARGET).unwrap();
    request.offline = true;
    assert_eq!(
        request
            .preview(&runtime, &Arc::new(AtomicBool::new(false)))
            .unwrap(),
        PullPreview::Catalog {
            repository: REPO.into(),
            revision: PIN.into(),
            snapshot: MODERN.into(),
            total_bytes: 1_769_917_190
        }
    );
    assert!(
        request
            .execute(&runtime, &Arc::new(AtomicBool::new(false)))
            .is_err()
    );
    for pin in [LEGACY, MODERN, &"0".repeat(64)] {
        let mut pinned = model(Some(pin));
        assert!(crate::loading::source::select_model_in(&mut pinned, Some(&root)).is_err());
        assert_eq!(pinned.snapshot.as_deref(), Some(pin));
    }
    assert!(!root.exists());
    assert!(runtime.control().download().is_none());
    runtime.shutdown().unwrap();
}

// No HTTP fallback: serve only the pinned index and approved cached files.
struct OriginalHttp {
    files: PathBuf,
    expected: Manifest,
    tree: Value,
    corrupt_config: bool,
    objects: Mutex<Vec<String>>,
}
impl OriginalHttp {
    fn new(files: PathBuf) -> Self {
        Self {
            files,
            expected: Manifest::from_json(MODERN_MANIFEST, &CacheLimits::default()).unwrap(),
            tree: serde_json::from_slice(TREE).unwrap(),
            corrupt_config: false,
            objects: Mutex::new(Vec::new()),
        }
    }
}
impl HttpTransport for OriginalHttp {
    fn get(&self, request: &HttpRequest, _: &AtomicBool) -> Result<HttpResponse> {
        let source = self.expected.source();
        let repo = source.repository();
        let pin = source.revision();
        let api = format!("https://huggingface.co/api/models/{repo}");
        let (body, length): (Box<dyn std::io::Read + Send>, u64) = if request.url
            == format!("{api}/revision/{pin}")
        {
            let bytes = serde_json::to_vec(&json!({"sha":pin})).unwrap();
            let length = bytes.len() as u64;
            (Box::new(Cursor::new(bytes)), length)
        } else if request.url == format!("{api}/tree/{pin}?recursive=true&expand=false&limit=1000")
        {
            let bytes = serde_json::to_vec(&self.tree).unwrap();
            let length = bytes.len() as u64;
            (Box::new(Cursor::new(bytes)), length)
        } else {
            let prefix = format!("https://huggingface.co/{repo}/resolve/{pin}/");
            let name = request
                .url
                .strip_prefix(&prefix)
                .expect("only pinned original HF URLs");
            let entry = self
                .expected
                .entries()
                .iter()
                .find(|e| e.path() == name)
                .expect("only approved members");
            self.objects.lock().unwrap().push(name.into());
            if self.corrupt_config && name == "config.json" {
                let mut bytes = std::fs::read(self.files.join(name))?;
                bytes[0] ^= 1; // same extent; final manifest must reject first-seen byte drift
                (Box::new(Cursor::new(bytes)), entry.bytes())
            } else {
                (Box::new(File::open(self.files.join(name))?), entry.bytes())
            }
        };
        Ok(HttpResponse {
            status: 200,
            headers: BTreeMap::from([("content-length".into(), length.to_string())]),
            body,
        })
    }
}

#[test]
#[ignore = "approved indexed Qwen 2B bytes; temporary cache, no network or GPU"]
fn cached_qwen2b_catalog_acquisition_preserves_native_manifest() {
    let target = "qwen3.5-2b";
    let recipe = crate::models::QwenPullRecipe::for_target(target).unwrap();
    let original = PathBuf::from(
        std::env::var_os("ZEROGRAVITY_QWEN2B_TRUSTED_CACHE")
            .expect("explicit read-only trusted input cache"),
    )
    .join("snapshots")
    .join(recipe.snapshot());
    let bytes = std::fs::read(original.join("manifest.json")).unwrap();
    let expected = Manifest::from_json(&bytes, &CacheLimits::default()).unwrap();
    assert_eq!(expected.digest().unwrap(), recipe.snapshot());

    // Replay the recorded lengths and provider attestations, not a live Hub observation.
    let tree = expected
        .entries()
        .iter()
        .map(|file| {
            let mut entry = json!({"type":"file", "path":file.path(), "size":file.bytes()});
            if file.digest_provenance() == DigestProvenance::TrustedSha256 {
                entry["lfs"] = json!({"size":file.bytes(), "oid":file.digest()});
            }
            entry
        })
        .collect();
    let transport = Arc::new(OriginalHttp {
        files: original.join("files"),
        expected,
        tree: Value::Array(tree),
        corrupt_config: false,
        objects: Mutex::new(Vec::new()),
    });
    let directory = Directory::new();
    let root = directory.0.join("cache");
    let runtime = Runtime::builder().build().unwrap();
    let mut pull = PullRequest::catalog(target).unwrap();
    pull.cache = Some(CacheOptions::new(Some(root.clone()), DISK));
    pull.transport = Some(transport.clone());
    let acquired = pull
        .execute(&runtime, &Arc::new(AtomicBool::new(false)))
        .unwrap();
    assert_eq!(acquired.receipt().manifest(), &transport.expected);
    let store = CacheStore::open_existing(CacheOptions::new(Some(root), DISK)).unwrap();
    assert_eq!(
        store.open_snapshot(recipe.snapshot()).unwrap().manifest(),
        &transport.expected
    );
    runtime.shutdown().unwrap();
}

fn import_legacy(store: &CacheStore, original: &std::path::Path, manifest: &Manifest) {
    let admission = transfer_admission(DEFAULT_MEMORY_BYTES).unwrap();
    let mut transaction = store
        .begin(
            manifest.clone(),
            &admission,
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
    for entry in manifest.entries() {
        transaction
            .import_object(
                entry.path(),
                &mut File::open(original.join("files").join(entry.path())).unwrap(),
            )
            .unwrap();
    }
    assert!(matches!(
        transaction.commit(None).unwrap(),
        CommitOutcome::Durable(_)
    ));
}

#[cfg(any(feature = "hip", feature = "cuda"))]
fn authenticate_exact(store: &CacheStore, snapshot: &str) {
    use crate::{
        qwen35_source::{self, Inputs, source_inventory::select_snapshot},
        resource_arbiter::{PhysicalDeviceKey, ResourceArbiter, ResourceOwner, TransferAdmission},
    };
    let arbiter = ResourceArbiter::new();
    let resource = PhysicalDeviceKey::new("host", "qwen08-source-test").unwrap();
    arbiter
        .register(resource.clone(), 2 * 1024 * 1024 * 1024)
        .unwrap();
    let admission = TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("qwen08", "source-only").unwrap(),
    };
    let held = store.open_snapshot_descriptors(snapshot).unwrap();
    let opened = qwen35_source::authenticate(
        Inputs::Snapshot(&held, select_snapshot(snapshot).unwrap()),
        &admission,
        None,
    )
    .unwrap();
    assert_eq!(held.manifest().digest().unwrap(), snapshot);
    assert_eq!(opened.metadata.family, "0.8b");
    assert!(!opened.tokenizer.unwrap().is_empty());
}

#[test]
#[ignore = "approved local legacy Qwen 0.8B bytes; temporary caches, no network or GPU"]
fn cached_qwen08_catalog_acquisition_preserves_both_exact_identities() {
    let trusted = PathBuf::from(
        std::env::var_os("ZG_QWEN08_TRUSTED_CACHE")
            .expect("explicit read-only trusted input cache"),
    );
    let original = trusted.join("snapshots").join(LEGACY);
    let legacy_bytes = std::fs::read(original.join("manifest.json")).unwrap();
    let legacy = Manifest::from_json(&legacy_bytes, &CacheLimits::default()).unwrap();
    assert_eq!(legacy.digest().unwrap(), LEGACY);
    let expected = Manifest::from_json(MODERN_MANIFEST, &CacheLimits::default()).unwrap();
    assert_eq!(expected.digest().unwrap(), MODERN);
    // Independently captured HF metadata still has exactly the approved hashes,
    // git OIDs and extents (plus README/.gitattributes, neither selected).
    let inventory: Value = serde_json::from_str(
        crate::models::qwen_source_inventory::for_target(TARGET)
            .unwrap()
            .inventory,
    )
    .unwrap();
    let tree: Value = serde_json::from_slice(TREE).unwrap();
    for member in inventory["files"].as_array().unwrap() {
        let row = tree
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["path"] == member["name"])
            .unwrap();
        assert_eq!(row["size"], member["bytes"]);
        assert_eq!(row["oid"], member["pinned_git_blob"]);
        if let Some(lfs) = row.get("lfs") {
            assert_eq!(lfs["oid"], member["sha256"]);
        }
    }
    let directory = Directory::new();
    let legacy_root = directory.0.join("legacy");
    let legacy_store =
        CacheStore::open(CacheOptions::new(Some(legacy_root.clone()), DISK)).unwrap();
    // Import the ACTUAL old manifest, not a modern manifest with facts stripped.
    import_legacy(&legacy_store, &original, &legacy);
    let metadata = CacheMetadata::open(&legacy_root).unwrap();
    assert_eq!(
        find_named_cached(&metadata, TARGET, None)
            .unwrap()
            .unwrap()
            .digest,
        LEGACY
    );
    assert!(
        find_named_cached(&metadata, TARGET, Some(MODERN))
            .unwrap()
            .is_none()
    );

    let root = std::env::var_os("ZG_QWEN08_QUALIFIED_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| directory.0.join("modern"));
    assert!(root.is_absolute() && !root.exists());
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(
        std::fs::metadata(root.parent().unwrap())
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o700
    );
    let transport = Arc::new(OriginalHttp::new(original.join("files")));
    let runtime = Runtime::builder().build().unwrap();
    let mut pull = PullRequest::catalog(TARGET).unwrap();
    pull.cache = Some(CacheOptions::new(Some(root.clone()), DISK));
    pull.transport = Some(transport.clone());
    let acquired = pull
        .execute(&runtime, &Arc::new(AtomicBool::new(false)))
        .unwrap();
    assert_eq!(acquired.snapshot(), MODERN);
    assert_eq!(acquired.receipt().manifest(), &expected);
    assert_eq!(
        transport
            .objects
            .lock()
            .unwrap()
            .iter()
            .filter(|p| p.ends_with(".safetensors"))
            .count(),
        1
    );
    let store = CacheStore::open_existing(CacheOptions::new(Some(root.clone()), DISK)).unwrap();
    assert_eq!(store.open_snapshot(MODERN).unwrap().manifest(), &expected);
    import_legacy(&store, &original, &legacy);
    for (pin, wanted) in [
        (None, MODERN),
        (Some(LEGACY), LEGACY),
        (Some(MODERN), MODERN),
    ] {
        let mut declaration = model(pin);
        let crate::loading::source::Selection::Cached(selected) =
            crate::loading::source::select_model_in(&mut declaration, Some(&root)).unwrap()
        else {
            panic!("exact cached source")
        };
        assert_eq!(selected.digest, wanted);
        assert_eq!(declaration.snapshot.as_deref(), Some(wanted));
        assert_eq!(
            store
                .open_snapshot_descriptors(wanted)
                .unwrap()
                .manifest()
                .digest()
                .unwrap(),
            wanted
        );
        let mut provider = model(pin);
        provider.source = Some(format!("hf:{REPO}@{PIN}"));
        let result = crate::loading::source::select_model_in(&mut provider, Some(&root));
        if pin.is_none() {
            // A repository + commit alone does not identify which snapshot the user wants.
            assert!(
                matches!(result, Err(Error::Unsupported(ref message)) if message.contains("matches 2 acquired snapshots"))
            );
        } else {
            let crate::loading::source::Selection::Cached(selected) = result.unwrap() else {
                panic!("exact provider source")
            };
            assert_eq!(selected.digest, wanted);
        }
    }
    #[cfg(any(feature = "hip", feature = "cuda"))]
    for snapshot in [LEGACY, MODERN] {
        authenticate_exact(&store, snapshot);
    }
    assert!(
        find_named_cached(
            &CacheMetadata::open(&root).unwrap(),
            TARGET,
            Some(&"0".repeat(64))
        )
        .is_err()
    );

    // Provider metadata drift refuses BEFORE a cache is opened/payload fetched.
    let mut changed = OriginalHttp::new(original.join("files"));
    changed
        .tree
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|r| r["path"] == "tokenizer.json")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove("lfs");
    let changed = Arc::new(changed);
    let refused_root = directory.0.join("refused");
    pull.cache = Some(CacheOptions::new(Some(refused_root.clone()), DISK));
    pull.transport = Some(changed.clone());
    assert!(
        pull.execute(&runtime, &Arc::new(AtomicBool::new(false)))
            .is_err()
    );
    assert!(!refused_root.exists());
    assert!(
        changed
            .objects
            .lock()
            .unwrap()
            .iter()
            .all(|p| p.ends_with(".index.json"))
    );
    // Metadata can match while first-seen payload bytes drift. Exercise refusal
    // in the disposable legacy cache, never modifying the qualified scratch.
    let mut corrupt = OriginalHttp::new(original.join("files"));
    corrupt.corrupt_config = true;
    pull.cache = Some(CacheOptions::new(Some(legacy_root), DISK));
    pull.transport = Some(Arc::new(corrupt));
    assert!(
        pull.execute(&runtime, &Arc::new(AtomicBool::new(false)))
            .is_err()
    );
    assert_eq!(store.open_snapshot(MODERN).unwrap().manifest(), &expected);
    assert_eq!(store.open_snapshot(LEGACY).unwrap().manifest(), &legacy);
    runtime.shutdown().unwrap();
    println!(
        "QWEN08_CATALOG_SOURCE_PASS modern={MODERN} legacy={LEGACY} members=11 no_network=true no_gpu=true normal_auth={} retained_cache={}",
        cfg!(any(feature = "hip", feature = "cuda")),
        root.display()
    );
}
