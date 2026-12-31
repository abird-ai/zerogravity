//! Synthetic verified cache-to-owned-source boundary. No model/provider/device.
#![cfg(all(feature = "cache", any(target_os = "linux", windows)))]

use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use zerogravity_artifacts::artifact::Artifact;
use zerogravity_artifacts::cache::{
    CacheOptions, CacheStore, CommitOutcome, FileRole, Manifest, ManifestEntry, ManifestSource,
    SnapshotLease, TransferAdmission,
};
use zerogravity_artifacts::{Error, SourceWeights};
use zerogravity_core::resource_arbiter::{
    AllocationClass, PhysicalDeviceKey, ResourceArbiter, ResourceOwner,
};

const MODEL: &str = "original/model.gguf";
const CONFIG: &str = "original/config.json";
const TOKENIZER: &str = "original/tokenizer.json";
const CONFIG_BYTES: &[u8] = b"{\"unchanged\":true}\n";
const TOKENIZER_BYTES: &[u8] = b"{\"tokens\":[\"a\",\"b\"]}\n";

struct Fixture {
    base: PathBuf,
    root: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let base = std::env::temp_dir().join(format!(
            "zerogravity-cache-source-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        #[cfg(unix)]
        fs::DirBuilder::new().mode(0o700).create(&base).unwrap();
        #[cfg(windows)]
        fs::create_dir(&base).unwrap();
        Self {
            root: base.join("cache"),
            base,
        }
    }
    fn open(&self) -> CacheStore {
        CacheStore::open(CacheOptions::new(Some(self.root.clone()), 8 * 1024 * 1024)).unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.base);
    }
}
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn string(output: &mut Vec<u8>, value: &str) {
    output.extend((value.len() as u64).to_le_bytes());
    output.extend(value.as_bytes());
}
fn gguf(name: &str, values: [f32; 2]) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    string(&mut bytes, "general.architecture");
    bytes.extend(8u32.to_le_bytes());
    string(&mut bytes, "fixture");
    string(&mut bytes, name);
    bytes.extend(1u32.to_le_bytes());
    bytes.extend(2u64.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    while !bytes.len().is_multiple_of(32) {
        bytes.push(0);
    }
    for value in values {
        bytes.extend(value.to_le_bytes());
    }
    bytes
}
fn admission() -> TransferAdmission {
    let arbiter = ResourceArbiter::new();
    let resource = PhysicalDeviceKey::new("host", "source-bridge").unwrap();
    arbiter
        .register(resource.clone(), 128 * 1024 * 1024)
        .unwrap();
    TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("fixture", "source-bridge").unwrap(),
    }
}
fn denied_admission() -> TransferAdmission {
    let arbiter = ResourceArbiter::new();
    let resource = PhysicalDeviceKey::new("host", "source-denied").unwrap();
    arbiter.register(resource.clone(), 1).unwrap();
    TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("fixture", "source-denied").unwrap(),
    }
}
fn publish(store: &CacheStore, model: &[u8], role: FileRole) -> (String, SnapshotLease) {
    publish_named(store, MODEL, model, role)
}

fn publish_named(
    store: &CacheStore,
    name: &str,
    model: &[u8],
    role: FileRole,
) -> (String, SnapshotLease) {
    let files = [
        (name, model, role),
        (CONFIG, CONFIG_BYTES, FileRole::Config),
        (TOKENIZER, TOKENIZER_BYTES, FileRole::Tokenizer),
    ];
    publish_files(store, files)
}

fn publish_files<const N: usize>(
    store: &CacheStore,
    files: [(&str, &[u8], FileRole); N],
) -> (String, SnapshotLease) {
    let manifest = Manifest::new(
        ManifestSource::new("local", "synthetic-original", "immutable-v1").unwrap(),
        files
            .iter()
            .map(|(path, bytes, role)| {
                ManifestEntry::new(*path, hash(bytes), bytes.len() as u64, *role).unwrap()
            })
            .collect(),
        &Default::default(),
    )
    .unwrap();
    let digest = manifest.digest().unwrap();
    let mut transaction = store
        .begin(manifest, &admission(), Arc::new(AtomicBool::new(false)))
        .unwrap();
    for (path, mut bytes, _) in files {
        transaction.import_object(path, &mut bytes).unwrap();
    }
    assert!(matches!(
        transaction.commit(Some("source")).unwrap(),
        CommitOutcome::Durable(_)
    ));
    (digest, store.resolve_ref("source").unwrap())
}

mod split {
    use super::*;
    use zerogravity_artifacts::source_weights::WindowOpenLimits;
    use zerogravity_core::accelerator::program::MatrixAxes::{InputOutput, OutputInput};

    const A: &str = "family/model-00001-of-00002.gguf";
    const B: &str = "family/model-00002-of-00002.gguf";
    fn part(index: u16, name: &str, total: i32) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend((3 + u64::from(index == 0)).to_le_bytes());
        if index == 0 {
            string(&mut b, "general.architecture");
            b.extend(8u32.to_le_bytes());
            string(&mut b, "fixture");
        }
        for (key, value) in [("split.no", index), ("split.count", 2)] {
            string(&mut b, key);
            b.extend(2u32.to_le_bytes());
            b.extend(value.to_le_bytes());
        }
        string(&mut b, "split.tensors.count");
        b.extend(5u32.to_le_bytes());
        b.extend(total.to_le_bytes());
        string(&mut b, name);
        let mut shape = vec![32u64, 2];
        if index != 0 {
            shape.push(3);
        }
        b.extend((shape.len() as u32).to_le_bytes());
        b.extend(shape.iter().flat_map(|d| d.to_le_bytes()));
        b.extend(8u32.to_le_bytes()); // Q8_0
        b.extend(0u64.to_le_bytes()); // both local to their own data section
        b.resize(b.len().next_multiple_of(32), 0);
        for row in 0..(if index == 0 { 2 } else { 6 }) {
            b.extend(0x3c00u16.to_le_bytes());
            b.extend([row + 10 * index as u8; 32]);
        }
        b
    }
    fn merged_matrix() -> (Vec<u8>, usize) {
        let mut merged = part(0, "matrix.weight", 1);
        let key = b"split.count";
        let ty = merged.windows(key.len()).position(|w| w == key).unwrap() + key.len();
        merged[ty + 4] = 0; // llama-gguf-split --merge retains ordinal and total
        (merged, ty)
    }

    #[test]
    fn merged_marker_requires_a_complete_directory_and_exact_types() {
        use zerogravity_artifacts::artifact::parse_gguf;
        let (mut merged, ty) = merged_matrix();
        let parse = |b: &[u8]| parse_gguf(&mut std::io::Cursor::new(b), b.len() as u64);
        SourceWeights::validate_gguf_info(&parse(&merged).unwrap()).unwrap();
        merged[ty] = 3; // int16 is not uint16
        assert!(parse(&merged).is_err());
        let mut partial = part(0, "matrix.weight", 2);
        partial[ty + 4] = 0;
        assert!(parse(&partial).is_err());
    }

    fn host() -> TransferAdmission {
        let resource = PhysicalDeviceKey::new("host", "split").unwrap();
        let arbiter = ResourceArbiter::new();
        arbiter.register(resource.clone(), 32 << 20).unwrap();
        TransferAdmission {
            arbiter,
            resource,
            owner: ResourceOwner::new("fixture", "split").unwrap(),
        }
    }
    fn limits() -> WindowOpenLimits {
        WindowOpenLimits {
            max_metadata_bytes: 16 << 20,
            scan_chunk_bytes: 64,
            ..Default::default()
        }
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn single_gguf_keeps_the_manifest_role_and_authenticated_extents() {
        let fixture = Fixture::new();
        let store = fixture.open();
        let bytes = gguf("gamma", [1.0, -2.0]);
        let (id, _) = publish(&store, &bytes, FileRole::Weights);
        let snapshot = store.open_snapshot_descriptors(&id).unwrap();
        let h = host();
        assert!(snapshot.prepare_split_gguf_windows(limits(), &h).is_err());
        let plan = || snapshot.prepare_gguf_windows(limits(), &h).unwrap();
        assert!(SourceWeights::from_windowed_gguf(plan(), &AtomicBool::new(true)).is_err());
        let source = SourceWeights::from_windowed_gguf(plan(), &AtomicBool::new(false)).unwrap();
        assert_eq!(source.vector("gamma").unwrap(), [1.0, -2.0]);
        assert!(source.tensor_bytes("gamma").is_err());
        drop(source);
        assert_eq!(h.arbiter.snapshot(&h.resource).unwrap().reserved, 0);
        let (id, _) = publish(&store, &bytes, FileRole::Auxiliary);
        assert!(
            store
                .open_snapshot_descriptors(&id)
                .unwrap()
                .prepare_gguf_windows(limits(), &h)
                .is_err()
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn retained_projection_rechecks_bytes_after_another_publication() {
        let fixture = Fixture::new();
        let store = fixture.open();
        let (mut bytes, _) = merged_matrix();
        let (id, _) = publish(&store, &bytes, FileRole::Weights);
        let snapshot = store.open_snapshot_descriptors(&id).unwrap();
        let h = host();
        let plan = snapshot.prepare_gguf_windows(limits(), &h).unwrap();
        let cancel = AtomicBool::new(false);
        let weights = SourceWeights::from_windowed_gguf(plan, &cancel).unwrap();
        let retained = weights
            .retain_gguf_projections(1 << 20, &cancel, |_| true)
            .unwrap();
        assert!(retained > 0);
        let visit = || {
            weights.with_gguf_projection("matrix.weight", |p| {
                p.visit_tiles(weights.gguf_windows().unwrap(), &cancel, |_, window| {
                    assert_eq!(window.operands().0.last(), Some(&1));
                    Ok(())
                })
            })
        };
        visit().unwrap();
        let _other = publish_named(&store, "other/model.gguf", &bytes, FileRole::Weights);
        visit().unwrap();
        let blob = fixture.root.join(format!("blobs/sha256/{}", hash(&bytes)));
        *bytes.last_mut().unwrap() = 2;
        fs::write(blob, &bytes).unwrap();
        assert!(visit().is_err());
        drop(weights);
        assert_eq!(h.arbiter.snapshot(&h.resource).unwrap().reserved, 0);
    }

    #[test]
    fn verified_rows_and_experts_retain_their_actual_shard() {
        let fixture = Fixture::new();
        let store = fixture.open();
        let a = part(0, "matrix.weight", 2);
        let b = part(1, "experts.weight", 2);
        let (id, lease) = publish_files(
            &store,
            [(B, &b, FileRole::Weights), (A, &a, FileRole::Weights)],
        );
        let h = host();
        let reserved = || h.arbiter.snapshot(&h.resource).unwrap().reserved;
        assert!(lease.source_weights(A, &h).is_err());
        drop(lease);
        let snapshot = store.open_snapshot_descriptors(&id).unwrap();
        let plan = || snapshot.prepare_split_gguf_windows(limits(), &h).unwrap();
        assert!(plan().open_cancellable(&AtomicBool::new(true)).is_err());
        assert_eq!(reserved(), 0);
        let source = plan().open().unwrap();
        drop(snapshot);
        assert_eq!(source.gguf_architecture(), Some("fixture"));
        assert_eq!(source.verified_shard_index_sha256(), id);
        assert_eq!(source.source_bytes(), (a.len() + b.len()) as u64);
        assert!(source.matrix("matrix.weight", OutputInput).is_err());
        let matrix = source.matrix("matrix.weight", InputOutput).unwrap();
        assert_eq!((matrix.columns(), matrix.rows()), (32, 2));
        let row = source.read_rows(&matrix, 1..2).unwrap();
        assert_eq!(row.as_slice(), &a[a.len() - 34..]);
        assert_eq!(row.shard_sha256(), hash(&a));
        let expert = source.expert_matrix("experts.weight", 2).unwrap();
        assert_eq!(expert.axes(), InputOutput);
        assert!(source.expert_matrix("experts.weight", 3).is_err());
        assert!(source.read_rows(&expert, 1..3).is_err());
        // Expert 1 warms 256..384. Expert 2 needs 320..384 plus the 12-byte tail.
        let warm = {
            let previous = source.expert_matrix("experts.weight", 1).unwrap();
            drop(source.read_rows(&previous, 0..2).unwrap());
            source.window_cache_stats().unwrap()
        };
        let window = source
            .read_rows_reusing(&expert, 0..2, None, Some(row))
            .unwrap();
        window.require_rows(&expert, 0..2).unwrap();
        assert_eq!(window.as_slice(), &b[b.len() - 68..]);
        assert_eq!(window.shard_sha256(), hash(&b));
        let charge = 64 + 12 + 2 * size_of::<(usize, std::ops::Range<usize>)>();
        assert_eq!(window.charged_staging_bytes(), charge);
        assert_eq!(reserved(), limits().max_metadata_bytes + charge as u64);
        if cfg!(unix) {
            let stats = source.window_cache_stats().unwrap();
            assert_eq!(stats.misses, warm.misses + 1);
            assert_eq!(stats.hits, warm.hits);
            let hit = source.read_rows(&expert, 0..2).unwrap();
            assert_eq!(hit.as_slice(), window.as_slice());
            assert_eq!(source.window_cache_stats().unwrap().hits, warm.hits + 1);
        }
        // A valid directory is not proof of an unchanged payload.
        let mut changed = b.clone();
        *changed.last_mut().unwrap() ^= 1;
        fs::write(
            fixture.root.join(format!("blobs/sha256/{}", hash(&b))),
            changed,
        )
        .unwrap();
        assert!(source.read_rows(&expert, 1..2).is_err());
        assert_eq!(window.as_slice(), &b[b.len() - 68..]);
        let witness = source.weak_owner();
        drop((source, matrix, expert));
        assert!(witness.retained());
        assert!(reserved() >= limits().max_metadata_bytes);
        drop(window);
        assert!(!witness.retained());
        let snapshot = store.open_snapshot_descriptors(&id).unwrap();
        assert!(
            snapshot
                .prepare_split_gguf_windows(limits(), &h)
                .unwrap()
                .open()
                .is_err()
        );
        assert_eq!(reserved(), 0);
    }

    #[test]
    fn verified_parts_must_close_one_consistent_unscaled_directory() {
        let fixture = Fixture::new();
        let store = fixture.open();
        let h = host();
        let a = part(0, "first.weight", 2);
        let (id, _) = publish_files(&store, [(A, &a, FileRole::Weights)]);
        assert!(
            store
                .open_snapshot_descriptors(&id)
                .unwrap()
                .prepare_split_gguf_windows(limits(), &h)
                .is_err()
        );
        let mut truncated = part(1, "second.weight", 2);
        truncated.pop();
        for (path, b) in [
            (B, truncated),
            (
                "different/model-00002-of-00002.gguf",
                part(1, "second.weight", 2),
            ),
            (B, part(0, "second.weight", 2)),
            (B, part(1, "first.weight", 2)),
            (B, part(1, "second.weight", 3)),
            (B, part(1, "first.scale", 2)),
        ] {
            let (id, _) = publish_files(
                &store,
                [(A, &a, FileRole::Weights), (path, &b, FileRole::Weights)],
            );
            let snapshot = store.open_snapshot_descriptors(&id).unwrap();
            assert!(
                snapshot
                    .prepare_split_gguf_windows(limits(), &h)
                    .and_then(|p| p.open())
                    .is_err()
            );
            assert_eq!(h.arbiter.snapshot(&h.resource).unwrap().reserved, 0);
        }
    }
}

#[test]
fn original_logical_format_and_actual_owned_bytes_reach_only_existing_source_issuer() {
    let fixture = Fixture::new();
    let store = fixture.open();
    let bytes = gguf("value", [1., 2.]);
    let (_, lease) = publish(&store, &bytes, FileRole::Weights);
    let blob = fixture.root.join(format!("blobs/sha256/{}", hash(&bytes)));
    assert!(matches!(Artifact::open(&blob), Err(Error::Unsupported(_))));
    let source = lease.source_weights(MODEL, &admission()).unwrap();
    assert_eq!(source.architecture(), "fixture");
    assert_eq!(source.source_len(), bytes.len());
    assert_eq!(source.vector("value").unwrap(), [1., 2.]);
    let second = lease.source_weights(MODEL, &admission()).unwrap();
    assert_ne!(source.source_identity(), second.source_identity());
    assert_eq!(lease.read_verified(CONFIG, 4096).unwrap(), CONFIG_BYTES);
    assert_eq!(
        lease.read_verified(TOKENIZER, 4096).unwrap(),
        TOKENIZER_BYTES
    );
    assert!(matches!(
        lease.read_verified(CONFIG, 1),
        Err(Error::Limit(_))
    ));
    assert!(matches!(
        lease.source_weights(MODEL, &denied_admission()),
        Err(Error::Resource(limit)) if limit.requested > limit.available
    ));
    assert!(lease.source_weights(CONFIG, &admission()).is_err());
    assert!(lease.read_verified("absent", 4096).is_err());
}

#[cfg(unix)]
#[test]
fn original_open_descriptors_survive_object_and_root_path_replacement() {
    let fixture = Fixture::new();
    let store = fixture.open();
    let original = gguf("value", [1., 2.]);
    let (snapshot, lease) = publish(&store, &original, FileRole::Weights);
    let replacement = gguf("value", [3., 4.]);
    let object = fixture
        .root
        .join(format!("snapshots/{snapshot}/files/{MODEL}"));
    let inode = lease.file(MODEL).unwrap().metadata().unwrap().ino();
    fs::rename(&object, fixture.base.join("retained-original")).unwrap();
    fs::write(&object, replacement).unwrap();
    fs::set_permissions(&object, fs::Permissions::from_mode(0o600)).unwrap();
    assert_ne!(fs::metadata(&object).unwrap().ino(), inode);
    assert_eq!(
        lease
            .source_weights(MODEL, &admission())
            .unwrap()
            .vector("value")
            .unwrap(),
        [1., 2.]
    );
    fs::rename(&fixture.root, fixture.base.join("pinned-root")).unwrap();
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&fixture.root)
        .unwrap();
    assert_eq!(
        lease
            .source_weights(MODEL, &admission())
            .unwrap()
            .vector("value")
            .unwrap(),
        [1., 2.]
    );
    assert_eq!(lease.read_verified(CONFIG, 4096).unwrap(), CONFIG_BYTES);
}

#[test]
fn descriptor_lease_binds_files_without_claiming_payload_digest_verification() {
    let fixture = Fixture::new();
    let store = fixture.open();
    let original = gguf("value", [1., 2.]);
    let (snapshot, verified) = publish(&store, &original, FileRole::Weights);
    drop(verified);

    let model_blob = fixture
        .root
        .join(format!("blobs/sha256/{}", hash(&original)));
    let replacement = gguf("other", [3., 4.]);
    assert_eq!(replacement.len(), original.len());
    fs::write(&model_blob, &replacement).unwrap();

    let descriptors = store.open_snapshot_descriptors(&snapshot).unwrap();
    assert_eq!(descriptors.manifest().digest().unwrap(), snapshot);
    assert_eq!(
        descriptors.file(MODEL).unwrap().metadata().unwrap().len(),
        original.len() as u64
    );
    let artifact = Artifact::from_file(
        descriptors.file(MODEL).unwrap().try_clone().unwrap(),
        Path::new(MODEL),
    )
    .unwrap();
    assert!(matches!(
        SourceWeights::from_verified_artifact(
            artifact,
            original.len() as u64,
            &hash(&original),
            &admission(),
        ),
        Err(Error::Malformed(_))
    ));
    assert!(matches!(
        store.open_snapshot(&snapshot),
        Err(Error::Malformed(_))
    ));
}

#[test]
fn same_inode_changes_after_lease_verification_refuse_and_owned_copy_stays_immutable() {
    let fixture = Fixture::new();
    let store = fixture.open();
    let original = gguf("value", [1., 2.]);
    let (_, lease) = publish(&store, &original, FileRole::Weights);
    let owned = lease.source_weights(MODEL, &admission()).unwrap();
    let config = lease.read_verified(CONFIG, 4096).unwrap();
    let model_blob = fixture
        .root
        .join(format!("blobs/sha256/{}", hash(&original)));
    fs::write(&model_blob, gguf("value", [3., 4.])).unwrap();
    assert!(matches!(
        lease.source_weights(MODEL, &admission()),
        Err(Error::Malformed(_))
    ));
    assert_eq!(owned.vector("value").unwrap(), [1., 2.]);
    let config_blob = fixture
        .root
        .join(format!("blobs/sha256/{}", hash(CONFIG_BYTES)));
    let mut changed = CONFIG_BYTES.to_vec();
    changed[2] = b'x';
    fs::write(&config_blob, changed).unwrap();
    assert!(matches!(
        lease.read_verified(CONFIG, 4096),
        Err(Error::Malformed(_))
    ));
    assert_eq!(config, CONFIG_BYTES);
    let tokenizer_blob = fixture
        .root
        .join(format!("blobs/sha256/{}", hash(TOKENIZER_BYTES)));
    fs::write(&tokenizer_blob, b"short").unwrap();
    assert!(matches!(
        lease.read_verified(TOKENIZER, 4096),
        Err(Error::Malformed(_))
    ));
}

#[test]
fn verified_copy_reparses_actual_bytes_instead_of_original_inspection_metadata() {
    let fixture = Fixture::new();
    let path = fixture.base.join("opened");
    let before = gguf("first", [1., 2.]);
    let after = gguf("other", [3., 4.]);
    assert_eq!(before.len(), after.len());
    fs::write(&path, &before).unwrap();
    let mut held = File::open(&path).unwrap();
    held.seek(SeekFrom::Start(7)).unwrap();
    let inspect =
        || Artifact::from_file(held.try_clone().unwrap(), Path::new("original.gguf")).unwrap();
    let mut ordinary = inspect();
    assert_eq!(ordinary.read_reference_f32("first").unwrap(), [1., 2.]);
    assert_eq!(ordinary.into_bounded_source(4096).unwrap().1, before);
    let artifact = inspect();
    let local = inspect();
    assert_eq!(held.stream_position().unwrap(), 7);
    assert_eq!(artifact.info.tensors[0].name, "first");
    fs::write(&path, &after).unwrap();
    // Local routing binds the inspected directory; cache identity binds the digest.
    let host = admission();
    assert!(SourceWeights::from_admitted_gguf(local, &host).is_err());
    assert_eq!(host.arbiter.snapshot(&host.resource).unwrap().reserved, 0);
    let source = SourceWeights::from_verified_artifact(
        artifact,
        after.len() as u64,
        &hash(&after),
        &admission(),
    )
    .unwrap();
    assert!(!source.contains("first"));
    assert_eq!(source.vector("other").unwrap(), [3., 4.]);
}

#[test]
fn positioned_parse_and_copy_do_not_share_cursor_even_during_concurrent_seeks() {
    let fixture = Fixture::new();
    let store = fixture.open();
    let (_, lease) = publish(&store, &gguf("value", [1., 2.]), FileRole::Weights);
    let mut descriptor = lease.file(MODEL).unwrap().try_clone().unwrap();
    descriptor.seek(SeekFrom::Start(7)).unwrap();
    lease.source_weights(MODEL, &admission()).unwrap();
    assert_eq!(descriptor.stream_position().unwrap(), 7);
    let mut config_descriptor = lease.file(CONFIG).unwrap().try_clone().unwrap();
    config_descriptor.seek(SeekFrom::Start(3)).unwrap();
    lease.read_verified(CONFIG, 4096).unwrap();
    assert_eq!(config_descriptor.stream_position().unwrap(), 3);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for offset in 0..2000 {
                descriptor.seek(SeekFrom::Start(offset % 13)).unwrap();
            }
        });
        scope.spawn(|| {
            for offset in 0..2000 {
                config_descriptor.seek(SeekFrom::Start(offset % 7)).unwrap();
            }
        });
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..50 {
                    assert_eq!(
                        lease
                            .source_weights(MODEL, &admission())
                            .unwrap()
                            .vector("value")
                            .unwrap(),
                        [1., 2.]
                    );
                    assert_eq!(lease.read_verified(CONFIG, 4096).unwrap(), CONFIG_BYTES);
                }
            });
        }
    });
}

#[test]
fn source_caps_format_roles_length_and_digest_never_gain_loading_support() {
    let fixture = Fixture::new();
    let store = fixture.open();
    let original = gguf("value", [1., 2.]);
    let (_, lease) = publish(&store, &original, FileRole::Auxiliary);
    assert!(matches!(
        lease.source_weights(MODEL, &admission()),
        Err(Error::Unsupported(_))
    ));
    let path = fixture.base.join("source");
    fs::write(&path, &original).unwrap();
    for (length, digest) in [
        (original.len() as u64 + 1, hash(&original)),
        (original.len() as u64, "0".repeat(64)),
        (original.len() as u64, "invalid".into()),
    ] {
        let artifact =
            Artifact::from_file(File::open(&path).unwrap(), Path::new("model.gguf")).unwrap();
        assert!(
            SourceWeights::from_verified_artifact(artifact, length, &digest, &admission()).is_err()
        );
    }
    assert!(
        Artifact::from_file(File::open(&path).unwrap(), Path::new("model.safetensors")).is_err()
    );
}

#[cfg(unix)] // set_len on NTFS does not by itself make a sparse file.
#[test]
fn nonregular_and_oversized_sources_are_refused() {
    use std::io::Write;
    use zerogravity_artifacts::artifact::ArtifactFormat;
    let fixture = Fixture::new();
    let path = fixture.base.join("source");
    fs::write(&path, gguf("value", [1., 2.])).unwrap();
    assert!(
        Artifact::from_file(File::open(&fixture.base).unwrap(), Path::new("model.gguf")).is_err()
    );
    let mut large = fs::OpenOptions::new().write(true).open(&path).unwrap();
    large.set_len(4 * 1024 * 1024 * 1024 + 1).unwrap();
    large.flush().unwrap();
    let inspect =
        || Artifact::from_file(File::open(&path).unwrap(), Path::new("model.gguf")).unwrap();
    let artifact = inspect();
    assert_eq!(artifact.info.format, ArtifactFormat::Gguf);
    assert!(matches!(
        SourceWeights::from_inspected_artifact(inspect()),
        Err(Error::Limit(_))
    ));
    let bytes = artifact.info.file_len;
    assert!(matches!(
        SourceWeights::from_verified_artifact(artifact, bytes, &"0".repeat(64), &admission()),
        Err(Error::Resource(limit)) if limit.requested == bytes && limit.available < bytes
    ));
}

#[test]
fn raw_owned_source_reservation_precedes_copy_and_lasts_until_all_model_owners_drop() {
    let fixture = Fixture::new();
    let store = fixture.open();
    let bytes = gguf("value", [1., 2.]);
    let (_, lease) = publish(&store, &bytes, FileRole::Weights);
    let admission = admission();
    assert_eq!(
        admission
            .arbiter
            .snapshot(&admission.resource)
            .unwrap()
            .reserved,
        0
    );
    let source = Arc::new(lease.source_weights(MODEL, &admission).unwrap());
    let reservation = admission.arbiter.snapshot(&admission.resource).unwrap();
    assert_eq!(reservation.reserved, bytes.len() as u64);
    assert_eq!(reservation.reservations, 1);
    assert_eq!(
        reservation.per_class[&AllocationClass::ImmutableWeights],
        bytes.len() as u64
    );
    assert!(!reservation.fenced);
    drop(lease);
    let retained = source.clone();
    drop(source);
    assert_eq!(
        admission
            .arbiter
            .snapshot(&admission.resource)
            .unwrap()
            .reserved,
        bytes.len() as u64
    );
    assert_eq!(retained.vector("value").unwrap(), [1., 2.]);
    drop(retained);
    assert_eq!(
        admission
            .arbiter
            .snapshot(&admission.resource)
            .unwrap()
            .reserved,
        0
    );
    let lease = store.resolve_ref("source").unwrap();
    let denied = denied_admission();
    let mut descriptor = lease.file(MODEL).unwrap().try_clone().unwrap();
    descriptor.seek(SeekFrom::Start(11)).unwrap();
    assert!(matches!(
        lease.source_weights(MODEL, &denied),
        Err(Error::Resource(limit)) if limit.requested > limit.available
    ));
    assert_eq!(descriptor.stream_position().unwrap(), 11);
    assert_eq!(
        denied.arbiter.snapshot(&denied.resource).unwrap().reserved,
        0
    );
    let blob = fixture.root.join(format!("blobs/sha256/{}", hash(&bytes)));
    fs::write(blob, gguf("value", [3., 4.])).unwrap();
    assert!(lease.source_weights(MODEL, &admission).is_err());
    assert_eq!(
        admission
            .arbiter
            .snapshot(&admission.resource)
            .unwrap()
            .reserved,
        0
    );
}

#[test]
fn indexed_windows_admit_before_shard_parsing_and_keep_the_owned_bundle_identity() {
    use zerogravity_artifacts::source_weights::WindowOpenLimits;
    let fixture = Fixture::new();
    let store = fixture.open();
    let path = "model.safetensors.index.json";
    let index = br#"{"metadata":{"total_size":8},"weight_map":{"value":"model.safetensors"}}"#;
    let header = br#"{"value":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let mut shard = (header.len() as u64).to_le_bytes().to_vec();
    shard.extend(header);
    shard.extend([0; 8]);
    let (_, lease) = publish_files(
        &store,
        [
            (path, index, FileRole::Index),
            ("model.safetensors", &shard, FileRole::Weights),
        ],
    );
    let host = admission();
    let limits = WindowOpenLimits {
        max_metadata_bytes: 16 << 20,
        ..Default::default()
    };
    let plan = |host: &TransferAdmission| lease.indexed_safetensors_windows(path, limits, host);
    let owned = lease
        .indexed_safetensors(path, Default::default(), &host)
        .unwrap();
    let source = plan(&host).unwrap().open().unwrap();
    assert_eq!(
        owned.verified_bundle_sha256(),
        Some(source.verified_bundle_sha256())
    );
    assert_eq!(source.verified_shard_index_sha256(), hash(index));
    drop((owned, source));

    // A same-length corrupt header must not be parsed while planning.
    let blob = fixture.root.join(format!("blobs/sha256/{}", hash(&shard)));
    fs::write(blob, vec![0xff; shard.len()]).unwrap();
    assert!(matches!(plan(&denied_admission()), Err(Error::Resource(_))));
    assert!(plan(&host).unwrap().open().is_err());
    assert_eq!(host.arbiter.snapshot(&host.resource).unwrap().reserved, 0);
}

#[test]
fn single_safetensors_authenticates_owned_bytes_and_prices_directory() {
    let fixture = Fixture::new();
    let store = fixture.open();
    let name = "original/model.safetensors";
    let header = br#"{"value":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"positions":{"dtype":"I64","shape":[1],"data_offsets":[8,16]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(1f32.to_le_bytes());
    bytes.extend(2f32.to_le_bytes());
    bytes.extend(1i64.to_le_bytes());
    let (_, lease) = publish_named(&store, name, &bytes, FileRole::Weights);
    let a = admission();
    let before = a.arbiter.snapshot(&a.resource).unwrap().reserved;
    let mut cursor = lease.file(name).unwrap().try_clone().unwrap();
    cursor.seek(SeekFrom::Start(3)).unwrap();
    let owned = lease.single_safetensors(name, 4096, &a).unwrap();
    assert_eq!(cursor.stream_position().unwrap(), 3);
    assert_eq!(owned.vector("value").unwrap(), [1., 2.]);
    assert_eq!(owned.verified_single_sha256(), Some(hash(&bytes).as_str()));
    assert!(owned.verified_bundle_sha256().is_none());
    assert_eq!(
        owned.tensor("positions").unwrap().kind,
        zerogravity_core::encoding::StoredTensorEncoding::I64
    );
    assert!(matches!(
        owned.vector("positions"),
        Err(Error::Unsupported(_))
    ));
    let reserved = a.arbiter.snapshot(&a.resource).unwrap().reserved;
    assert!(reserved > before + bytes.len() as u64);
    assert!(matches!(
        lease.single_safetensors(name, 1, &a),
        Err(Error::Limit(_))
    ));
    assert!(matches!(
        lease.single_safetensors(name, 4096, &denied_admission()),
        Err(Error::Resource(_))
    ));
    let blob = fixture.root.join(format!("blobs/sha256/{}", hash(&bytes)));
    // Same opened inode, unchanged header and extent, different payload.
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    fs::write(&blob, &bytes).unwrap();
    assert!(matches!(
        lease.single_safetensors(name, 4096, &a),
        Err(Error::Malformed(_))
    ));
    assert_eq!(a.arbiter.snapshot(&a.resource).unwrap().reserved, reserved);
    assert_eq!(owned.vector("value").unwrap(), [1., 2.]);
    drop(owned);
    assert_eq!(a.arbiter.snapshot(&a.resource).unwrap().reserved, before);
}
