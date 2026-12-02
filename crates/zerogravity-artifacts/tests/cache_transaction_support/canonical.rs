use super::*;

#[test]
fn local_multifile_snapshot_ref_replacement_and_retained_lease() {
    let fixture = Fixture::new();
    let store = fixture.open();
    let admission = admission(128 * 1024 * 1024);
    let files: &[(&str, &[u8], FileRole)] = &[
        ("config.json", b"{\"model\":\"fixture\"}", FileRole::Config),
        (
            "tokenizer.json",
            b"{\"tokens\":[\"a\",\"b\"]}",
            FileRole::Tokenizer,
        ),
        ("LICENSE", b"synthetic fixture only", FileRole::License),
    ];
    let expected = manifest(files);
    let expected_digest = expected.digest().unwrap();
    let mut transaction = store
        .begin(expected, &admission, Arc::new(AtomicBool::new(false)))
        .unwrap();
    for (path, bytes, _) in files {
        let mut reader = *bytes;
        transaction.import_object(path, &mut reader).unwrap();
    }
    assert_eq!(
        durable(transaction.commit(Some("fixture")).unwrap()),
        expected_digest
    );
    let mut progress = Vec::new();
    let lease = store
        .open_snapshot_observed(&expected_digest, &AtomicBool::new(false), |sample| {
            progress.push(sample)
        })
        .unwrap();
    assert_eq!(progress.first().unwrap().bytes_read, 0);
    assert_eq!(progress.first().unwrap().files_verified, 0);
    let complete = progress.last().unwrap();
    assert_eq!(complete.bytes_read, complete.total_bytes);
    assert_eq!(complete.files_verified, files.len());
    assert_eq!(complete.total_files, files.len());
    assert!(
        progress
            .windows(2)
            .all(|pair| pair[0].bytes_read <= pair[1].bytes_read
                && pair[0].files_verified <= pair[1].files_verified)
    );
    let cancel = AtomicBool::new(false);
    let mut last = None;
    assert!(
        store
            .open_snapshot_observed(&expected_digest, &cancel, |sample| {
                if sample.bytes_read > 0 {
                    cancel.store(true, Ordering::Release);
                }
                last = Some(sample);
            })
            .is_err()
    );
    assert_eq!(last.unwrap().files_verified, 0);
    for (path, bytes, _) in files {
        assert_eq!(file_bytes(lease.file(path).unwrap()), *bytes);
    }
    let replacement = durable(publish(&store, &admission, NEW, Some("fixture")).unwrap());
    assert_payload(&store.resolve_ref("fixture").unwrap(), NEW);
    assert_payload(&store.open_snapshot(&replacement).unwrap(), NEW);
    assert_payload(&store.verify_snapshot(&replacement).unwrap(), NEW);
    for (path, bytes, _) in files {
        assert_eq!(file_bytes(lease.file(path).unwrap()), *bytes);
    }
    assert!(matches!(
        store.remove_snapshot(&expected_digest),
        Err(Error::Unsupported(_))
    ));
    assert_not_found(store.resolve_ref("not-present"));
    assert_no_host_reservation(&admission);
    assert_eq!(store.usage().unwrap().reserved_bytes, 0);
    #[cfg(unix)]
    assert_eq!(
        fs::metadata(&fixture.root).unwrap().permissions().mode() & 0o777,
        0o700
    );
}
