//! Shared cold metadata observations, deliberately not recoverable payloads.
use serde_json::json;
use std::{
    fs::Permissions,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
};

/// Preserve duplicate rows across the 32-entry page boundary and wide integers.
pub fn cold_records(root: &Path) -> (String, String, PathBuf) {
    let duplicate = "0".repeat(64);
    for index in 0..33 {
        checkpoint(root, index, &duplicate, 4, 20);
    }
    checkpoint(root, 33, &duplicate, 5, 20);
    let wide_key = "f".repeat(64);
    let wide = checkpoint(root, 34, &wide_key, (1_u64 << 53) + 1, u64::MAX);
    (duplicate, wide_key, wide)
}

fn checkpoint(root: &Path, index: usize, key: &str, bytes: u64, total: u64) -> PathBuf {
    let directory = root.join("staging").join(format!("observation-{index:03}"));
    std::fs::create_dir(&directory).unwrap();
    std::fs::set_permissions(&directory, Permissions::from_mode(0o700)).unwrap();
    let path = directory.join("partial-0.json");
    std::fs::write(
        &path,
        serde_json::to_vec(&json!({
            "schema": "zerogravity.cache.partial.v1",
            "key": key,
            "ordinal": 0,
            "bytes": bytes,
            "total": total,
            "sha256": "b".repeat(64),
            "validator": "\"PRIVATE_HOST_VALIDATOR\"",
            "device": 0,
            "inode": 0
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::set_permissions(&path, Permissions::from_mode(0o600)).unwrap();
    path
}
