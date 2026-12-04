use std::{path::PathBuf, process::Command};

/// Run the same integration cases against Cargo's CLI or the verified release asset.
#[track_caller]
pub(super) fn command() -> Command {
    let binary = std::env::var_os("ZG_RELEASE_TEST_BINARY")
        .map(PathBuf::from)
        .unwrap_or_else(|| env!("CARGO_BIN_EXE_zerogravity").into());
    assert!(
        binary.is_absolute(),
        "expected absolute CLI path: {binary:?}"
    );
    Command::new(binary)
}
