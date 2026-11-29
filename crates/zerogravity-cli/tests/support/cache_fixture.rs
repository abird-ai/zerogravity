//! Original cache transactions shared by CLI integration fixtures.
use std::path::Path;

#[cfg(all(feature = "cache", target_os = "linux"))]
pub fn cache_store(
    root: &Path,
) -> (
    zerogravity::cache::CacheStore,
    zerogravity::cache::TransferAdmission,
) {
    use zerogravity::cache::*;
    use zerogravity::resource_arbiter::*;
    let cache = root.join("cache/abird/zerogravity/models");
    let store = CacheStore::open(CacheOptions::new(Some(cache), 16 * 1024u64.pow(3))).unwrap();
    let arbiter = ResourceArbiter::new();
    let resource = PhysicalDeviceKey::new("host", "test-cache").unwrap();
    arbiter
        .register(resource.clone(), 128 * 1024 * 1024)
        .unwrap();
    let memory = TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("fixture", "import").unwrap(),
    };
    (store, memory)
}

/// Commit one snapshot built from the fixture components plus optional extra
/// role-typed files; weights/config/tokenizer stay exactly one each so
/// select-level ambiguity, never the role error, is what surfaces.
#[cfg(all(feature = "cache", target_os = "linux"))]
pub fn commit_snapshot(
    root: &Path,
    store: &zerogravity::cache::CacheStore,
    memory: &zerogravity::cache::TransferAdmission,
    source: zerogravity::cache::ManifestSource,
    extra: &[(&str, zerogravity::cache::FileRole)],
    reference: Option<&str>,
) -> String {
    use zerogravity::cache::FileRole;
    let mut components = vec![
        ("model.gguf", FileRole::Weights),
        ("config.json", FileRole::Config),
        ("tokenizer.json", FileRole::Tokenizer),
    ];
    components.extend_from_slice(extra);
    commit_components(root, store, memory, source, &components, reference)
}

#[cfg(all(feature = "cache", target_os = "linux"))]
pub fn commit_components(
    root: &Path,
    store: &zerogravity::cache::CacheStore,
    memory: &zerogravity::cache::TransferAdmission,
    source: zerogravity::cache::ManifestSource,
    components: &[(&str, zerogravity::cache::FileRole)],
    reference: Option<&str>,
) -> String {
    use sha2::{Digest, Sha256};
    use std::sync::{Arc, atomic::AtomicBool};
    use zerogravity::cache::*;
    let entries = components
        .iter()
        .map(|(name, role)| {
            let raw = std::fs::read(root.join(name)).unwrap();
            ManifestEntry::new(
                *name,
                format!("{:x}", Sha256::digest(&raw)),
                raw.len() as u64,
                *role,
            )
            .unwrap()
        })
        .collect();
    let manifest = Manifest::new(source, entries, &CacheLimits::default()).unwrap();
    let digest = manifest.digest().unwrap();
    let mut tx = store
        .begin(manifest, memory, Arc::new(AtomicBool::new(false)))
        .unwrap();
    for (name, _) in components {
        tx.import_object(name, &mut std::fs::File::open(root.join(name)).unwrap())
            .unwrap();
    }
    tx.commit(reference).unwrap();
    digest
}
