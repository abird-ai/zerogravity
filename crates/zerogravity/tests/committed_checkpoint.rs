//! Real local-source continuation through the opt-in production SDK feature.
#![cfg(all(
    feature = "cpu",
    feature = "model-qwen35",
    feature = "state-checkpoint"
))]
use std::{
    fs,
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};
use zerogravity::{
    Error, Service,
    client::adapter::{Grants, Query, QueryResult},
    qwen35::LoadedQwenModel,
    resource_arbiter::{PhysicalDeviceKey, ResourceArbiter, ResourceOwner, TransferAdmission},
};

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn admission(bytes: u64) -> TransferAdmission {
    let arbiter = ResourceArbiter::new();
    let resource = PhysicalDeviceKey::new("host", "checkpoint-test").unwrap();
    arbiter.register(resource.clone(), bytes).unwrap();
    TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("qwen", "checkpoint").unwrap(),
    }
}
fn reserved(host: &TransferAdmission) -> u64 {
    host.arbiter.snapshot(&host.resource).unwrap().reserved
}

#[test]
#[ignore = "actual approved local Qwen GGUF 0.8B/2B files; no download"]
fn committed_cpu_checkpoint_restores_exact_continuation_and_retains_import_charge() {
    let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/models"));
    let directory = std::env::temp_dir().join(format!("zg-committed-cpu-{}", std::process::id()));
    fs::create_dir(&directory).unwrap();
    let _cleanup = Temp(directory.clone());
    let host = admission(2 * 1024 * 1024 * 1024);
    let short = admission(1024 * 1024);
    let io_short = admission(1);
    let service = Service::embedded_blocking().unwrap();
    let client = service.client();
    let checkpoints = client.checkpoints();
    let observer = client.restricted(Grants {
        observe: true,
        private_details: true,
        ..Default::default()
    });
    let public = client.restricted(Grants {
        observe: true,
        ..Default::default()
    });
    assert_eq!(
        public
            .query(Query::Checkpoints {})
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );
    assert!(checkpoints.list().unwrap().is_empty());
    let path = directory.join("session.zg");
    let open = |name: &str| {
        let folder = root.join(name);
        LoadedQwenModel::open(&folder.join("model.gguf"), &folder.join("config.json")).unwrap()
    };
    for name in ["qwen35-0.8b", "qwen35-2b"] {
        let source = open(name);
        let mut original = source.new_reference_session().unwrap();
        original.prefill_chunk_without_logits(&[11, 353]).unwrap();
        let committed = original.state_fingerprint();
        // This uncommitted candidate must not enter the persisted state.
        let (_, pending) = original.next_logits(17).unwrap();
        original.save_committed_checkpoint(&path, &host).unwrap();
        assert_eq!(reserved(&host), 0);
        assert_eq!(original.state_fingerprint(), committed);
        let reloaded = open(name);
        assert_ne!(source.source_identity(), reloaded.source_identity());
        let mut default = reloaded.new_session().unwrap();
        assert!(matches!(
            default.restore_committed_checkpoint(&path, &host),
            Err(Error::Unsupported(_))
        ));
        assert_eq!(default.position(), 0);
        assert_eq!(reserved(&host), 0);
        let mut receiving = reloaded.new_reference_session().unwrap();
        let (_, stale) = receiving.next_logits(17).unwrap();
        let before = receiving.state_fingerprint();
        // Retained source-envelope/integrity facts carry no numerical restore grant.
        let snapshot = checkpoints.import_cpu(&source, &path, &host).unwrap();
        let metadata = &snapshot.metadata;
        assert_eq!(metadata.compatibility.format_version, 2);
        assert_eq!(
            metadata.compatibility.numerical_profile,
            "qwen35/gguf/reference-cpu-v1"
        );
        assert_eq!(
            metadata.compatibility,
            source.committed_checkpoint_compatibility().unwrap()
        );
        assert_eq!(metadata.position, 2);
        assert_eq!(metadata.state_bytes, original.state_bytes() as u64);
        assert_eq!(
            metadata.layer_count as usize,
            source.geometry().layers.len()
        );
        assert_eq!(metadata.file_bytes, fs::metadata(&path).unwrap().len());
        assert_eq!(metadata.payload_bytes + 32, metadata.file_bytes);
        assert_eq!(reserved(&host), 0);
        assert_eq!(original.state_fingerprint(), committed);
        assert_eq!(
            (
                receiving.root_id(),
                receiving.position(),
                receiving.state_fingerprint()
            ),
            (0, 0, before)
        );
        assert!(
            checkpoints
                .compatible_cpu(snapshot.reference, &reloaded)
                .unwrap()
        );
        assert_eq!(
            checkpoints.get(snapshot.reference).unwrap().metadata,
            *metadata
        );
        let QueryResult::Checkpoint(observed) = observer
            .query(Query::Checkpoint {
                reference: snapshot.reference,
            })
            .unwrap()
        else {
            panic!("checkpoint metadata");
        };
        assert_eq!(observed.reference, snapshot.reference);
        assert_eq!(observed.metadata, *metadata);
        let QueryResult::Checkpoints(inventory) = observer.query(Query::Checkpoints {}).unwrap()
        else {
            panic!("checkpoint inventory");
        };
        assert_eq!(inventory.len(), 1);
        assert_eq!(inventory[0].reference, snapshot.reference);
        assert_eq!(inventory[0].metadata, *metadata);
        assert_eq!(
            public
                .query(Query::Checkpoint {
                    reference: snapshot.reference
                })
                .unwrap_err()
                .code
                .as_ref(),
            "permission_denied"
        );
        assert!(checkpoints.import_cpu(&source, &path, &io_short).is_err());
        assert_eq!(reserved(&io_short), 0);
        assert_eq!(checkpoints.list().unwrap().len(), 1);
        assert!(matches!(
            receiving.restore_committed_checkpoint(&path, &short),
            Err(Error::Resource(_))
        ));
        assert_eq!(reserved(&short), 0);
        assert_eq!(
            (
                receiving.root_id(),
                receiving.position(),
                receiving.state_fingerprint()
            ),
            (0, 0, before)
        );

        // Corrupt only the trailer: the full candidate must remain private,
        // and all temporary/retained charges must retire on failure.
        let mut file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        file.seek(SeekFrom::End(-1)).unwrap();
        let mut last = [0u8; 1];
        file.read_exact(&mut last).unwrap();
        file.seek(SeekFrom::End(-1)).unwrap();
        file.write_all(&[last[0] ^ 1]).unwrap();
        drop(file);
        assert!(checkpoints.import_cpu(&source, &path, &host).is_err());
        assert_eq!(checkpoints.list().unwrap().len(), 1);
        assert_eq!(
            checkpoints.get(snapshot.reference).unwrap().metadata,
            *metadata
        );
        assert!(
            receiving
                .restore_committed_checkpoint(&path, &host)
                .is_err()
        );
        assert_eq!(reserved(&host), 0);
        assert_eq!(
            (
                receiving.root_id(),
                receiving.position(),
                receiving.state_fingerprint()
            ),
            (0, 0, before)
        );
        original.save_committed_checkpoint(&path, &host).unwrap();

        // A different schema/profile cannot become inspected or restored state.
        let mut file = fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.seek(SeekFrom::Start(16)).unwrap();
        file.write_all(&3u32.to_le_bytes()).unwrap();
        drop(file);
        assert!(checkpoints.import_cpu(&source, &path, &host).is_err());
        assert!(matches!(
            receiving.restore_committed_checkpoint(&path, &host),
            Err(Error::Unsupported(_))
        ));
        assert_eq!(reserved(&host), 0);
        assert_eq!(checkpoints.list().unwrap().len(), 1);
        assert_eq!(
            (
                receiving.root_id(),
                receiving.position(),
                receiving.state_fingerprint()
            ),
            (0, 0, before)
        );
        original.save_committed_checkpoint(&path, &host).unwrap();

        if name == "qwen35-0.8b" {
            let foreign = open("qwen35-2b");
            assert!(
                !checkpoints
                    .compatible_cpu(snapshot.reference, &foreign)
                    .unwrap()
            );
            assert!(checkpoints.import_cpu(&foreign, &path, &host).is_err());
            assert_eq!(checkpoints.list().unwrap().len(), 1);
            let mut other = foreign.new_reference_session().unwrap();
            assert!(matches!(
                other.restore_committed_checkpoint(&path, &host),
                Err(Error::State(_))
            ));
            assert_eq!(other.root_id(), 0);
            assert_eq!(reserved(&host), 0);
        }

        receiving
            .restore_committed_checkpoint(&path, &host)
            .unwrap();
        assert_eq!(
            (
                receiving.root_id(),
                receiving.position(),
                receiving.state_fingerprint()
            ),
            (1, 2, committed)
        );
        assert!(receiving.commit(stale).is_err());
        let imported = receiving.snapshot();
        let charge = reserved(&host);
        assert!(charge >= receiving.state_bytes() as u64);
        let expected = original.forward(17).unwrap();
        let actual = receiving.forward(17).unwrap();
        assert_eq!(expected.len(), actual.len());
        assert!(
            expected
                .iter()
                .zip(&actual)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{name} continuation logits"
        );
        assert_eq!(receiving.state_fingerprint(), original.state_fingerprint());
        assert!(original.commit(pending).is_err());
        assert_eq!(reserved(&host), charge);
        receiving.reset().unwrap();
        assert_eq!(
            reserved(&host),
            charge,
            "last immutable reader retains import"
        );
        drop(imported);
        assert_eq!(reserved(&host), 0);
        checkpoints.forget(snapshot.reference).unwrap();
        assert!(checkpoints.get(snapshot.reference).is_err());
        assert!(checkpoints.list().unwrap().is_empty());
        assert_eq!(metadata.position, 2);
        drop(snapshot);
        println!(
            "COMMITTED_CHECKPOINT_PASS model={name} vocab={} frontier=3",
            actual.len()
        );
    }
    service.shutdown_blocking().unwrap();
    assert!(client.inspect().unwrap().runtime.status.closed);
    assert_eq!(reserved(&host), 0);
}
