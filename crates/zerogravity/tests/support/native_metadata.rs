//! Typed direct-query oracle and bounded launcher for the two-build diagnostic.
use serde::Serialize;
use std::time::Duration;
use zerogravity::{
    client::{
        ControlClient,
        adapter::{Grants, Query, QueryResult, TaskOperation},
    },
    native::Endpoint,
};

// The existing native fixture imports these contracts from its parent. Keep
// them and the fixture itself out of the minimal reader's compilation path.
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    feature = "model-qwen35",
    feature = "state-checkpoint"
))]
use {
    serde_json::{Value, json},
    zerogravity::{
        client::adapter::{AdapterClient, ManagementContext, TaskOperationState},
        native::{Connection, RunningServer, Server},
    },
};
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    feature = "model-qwen35",
    feature = "state-checkpoint"
))]
#[path = "native.rs"]
mod fixture;
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    feature = "model-qwen35",
    feature = "state-checkpoint"
))]
pub use fixture::{Fixture, bounded, start};

pub const READER_TEST: &str = "lean::unlike_feature_metadata_reader";
pub const READER_ENV: &str = "ZG_NATIVE_METADATA_READER";
pub const EVIDENCE_ENV: &str = "ZG_NATIVE_METADATA_EVIDENCE";
pub const ENDPOINT_ENV: &str = "ZG_NATIVE_METADATA_ENDPOINT";
pub const COMPLETED: &[u8] = b"typed-metadata-reads-complete\n";
pub type Oracle = (Vec<(Query, QueryResult)>, TaskOperation);

pub fn read_grants() -> Grants {
    // Program boundaries/checkpoints/recipes require private_details, not mutation.
    Grants {
        observe: true,
        private_details: true,
        ..Default::default()
    }
}

pub fn same(actual: &impl Serialize, expected: &impl Serialize) {
    assert_eq!(
        serde_json::to_value(actual).unwrap(),
        serde_json::to_value(expected).unwrap()
    );
}

pub async fn read_from((queries, operation): &Oracle, endpoint: &Endpoint) -> ControlClient {
    tokio::time::timeout(Duration::from_secs(20), async {
        let control = ControlClient::connect(endpoint).await.unwrap();
        assert_eq!(control.service_id(), operation.id.service_id());
        assert_eq!(control.grants(), read_grants());
        assert!(!queries.is_empty());
        for (query, expected) in queries {
            same(&control.query(query.clone()).await.unwrap(), expected);
        }
        // Must decode the retained rich terminal variant via the convenience API too.
        same(&control.operation(operation.id).await.unwrap(), operation);
        control
    })
    .await
    .expect("minimal typed metadata reader deadline")
}

/// Launch a prebuilt test executable without blocking the current-thread runtime
/// hosting HTTP. A completion marker prevents a zero-test --exact false pass.
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    feature = "model-qwen35",
    feature = "state-checkpoint"
))]
pub async fn run_reader(
    reader: &std::path::Path,
    endpoint: &Endpoint,
    evidence_path: &std::path::Path,
    oracle: &Oracle,
) {
    use std::{
        io::Write,
        os::unix::fs::OpenOptionsExt,
        process::{Child, Command, Stdio},
        time::Instant,
    };
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(evidence_path)
        .unwrap();
    file.write_all(&serde_json::to_vec(oracle).unwrap())
        .unwrap();
    drop(file);
    let marker = evidence_path.with_extension("ok");
    assert!(!marker.exists());
    let mut command = Command::new(reader);
    command
        .env_clear() // No source/cache configuration or credentials in the observer.
        .env(ENDPOINT_ENV, endpoint.path())
        .env(EVIDENCE_ENV, evidence_path)
        .args([
            "--ignored",
            "--exact",
            READER_TEST,
            "--nocapture",
            "--test-threads=1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    // Cargo-built dynamic test dependencies may still need their library path.
    if let Some(path) = std::env::var_os("LD_LIBRARY_PATH") {
        command.env("LD_LIBRARY_PATH", path);
    }
    struct Peer(Child);
    impl Drop for Peer {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let mut peer = Peer(
        command
            .spawn()
            .expect("launch separately built minimal reader"),
    );
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(status) = peer.0.try_wait().unwrap() {
            assert!(status.success(), "minimal reader failed: {status}");
            break;
        }
        assert!(Instant::now() < deadline, "minimal reader process deadline");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        std::fs::read(&marker).expect("reader test must actually execute"),
        COMPLETED
    );
    std::fs::remove_file(marker).unwrap();
    std::fs::remove_file(evidence_path).unwrap();
}
