//! Native Windows qualification of the existing canonical cache scenario.
#![cfg(all(feature = "cache", windows))]

#[allow(dead_code)]
mod cache_transaction_support;
use cache_transaction_support::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use zerogravity_artifacts::{
    Error,
    cache::{CacheStore, FileRole},
};

#[path = "cache_transaction_support/canonical.rs"]
mod canonical;

#[test]
fn exact_names_and_private_root_are_required() {
    let fixture = Fixture::new();
    // Existing inherited ACLs must not become a trusted cache root.
    std::fs::create_dir(&fixture.root).unwrap();
    assert!(CacheStore::open(options(&fixture.root)).is_err());
    std::fs::remove_dir(&fixture.root).unwrap();
    let store = fixture.open();
    let admission = admission(128 * 1024 * 1024);
    let mut transaction = store
        .begin(
            manifest(&[
                ("Model.bin", NEW, FileRole::Auxiliary),
                ("model.bin", OLD, FileRole::Auxiliary),
            ]),
            &admission,
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
    transaction
        .import_object("Model.bin", &mut { NEW })
        .unwrap();
    transaction
        .import_object("model.bin", &mut { OLD })
        .unwrap();
    assert!(transaction.commit(Some("case-alias")).is_err());
    assert_not_found(store.resolve_ref("case-alias"));
}
