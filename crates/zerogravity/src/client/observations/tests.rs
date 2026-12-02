use super::*;
use crate::{
    Service,
    control::{ControlEventKind, ControlPoll},
};
use std::time::Duration;

#[test]
fn download_events_decode_all_native_states_without_acquisition_support() {
    use crate::control::DownloadStatus;
    for (wire, status, terminal) in [
        ("running", DownloadStatus::Running, false),
        ("pause_requested", DownloadStatus::PauseRequested, false),
        ("paused", DownloadStatus::Paused, false),
        ("durable", DownloadStatus::Durable, true),
        (
            "durability_unknown",
            DownloadStatus::DurabilityUnknown,
            true,
        ),
        ("cancelled", DownloadStatus::Cancelled, true),
        ("failed", DownloadStatus::Failed, true),
    ] {
        let encoded = serde_json::json!({
            "sequence": 9,
            "timestamp_unix_ms": 123,
            "kind": "download_changed",
            "id": 7,
            "status": wire,
        });
        let event: ObservationEvent = serde_json::from_value(encoded.clone()).unwrap();
        assert_eq!(event.sequence, 9);
        assert_eq!(event.timestamp_unix_ms, 123);
        assert_eq!(
            event.kind,
            ObservationKind::DownloadChanged { id: 7, status }
        );
        assert_eq!(status.terminal(), terminal);
        assert_eq!(serde_json::to_value(event).unwrap(), encoded);
    }
    assert!(
        serde_json::from_value::<ObservationKind>(serde_json::json!({
            "kind": "download_changed", "id": 7, "status": "completed",
        }))
        .is_err()
    );
}

fn code<T>(result: Result<T>) -> &'static str {
    match result {
        Err(error) => error.into_service().code,
        Ok(_) => panic!("expected cursor refusal"),
    }
}

#[test]
fn owned_pages_preserve_order_independent_readers_gaps_scope_and_snapshot_handoff() {
    let service = Service::embedded_blocking().unwrap();
    let client = service.client();
    let observations = client.observations();
    let start = observations.start().unwrap();
    let plane = client.runtime().control();
    let mut borrowed = plane.subscribe();
    // Registration precedes owner inspection; these events invalidate that observation.
    client.inspect().unwrap();
    for registration_id in 0..5 {
        plane.emit(ControlEventKind::RequestAccepted { registration_id });
    }
    let first = observations.page(start, 2).unwrap();
    assert_eq!(first.missed, 0);
    assert!(first.more);
    assert_eq!(
        first
            .events
            .iter()
            .map(|event| event.sequence)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(first, observations.page(start, 2).unwrap());
    assert!(
        matches!(borrowed.poll(Duration::ZERO), ControlPoll::Event(event) if event.sequence == 0)
    );
    let rest = observations.page(first.next, 64).unwrap();
    assert_eq!(
        rest.events
            .iter()
            .map(|event| event.sequence)
            .collect::<Vec<_>>(),
        vec![2, 3, 4]
    );
    assert!(!rest.more);
    assert!(observations.page(rest.next, 64).unwrap().events.is_empty());
    assert!(first.events.iter().all(|event| event.timestamp_unix_ms > 0));

    let lagging = observations.start().unwrap();
    for registration_id in 0..OBSERVATION_CAPACITY + 3 {
        plane.emit(ControlEventKind::RequestAccepted {
            registration_id: registration_id as u64,
        });
    }
    let gap = observations.page(lagging, 2).unwrap();
    assert_eq!(gap.missed, 3);
    assert_eq!(gap.events[0].sequence, lagging.next_sequence + 3);
    assert!(gap.more);
    let recovered = observations.page(gap.next, 64).unwrap();
    assert_eq!(recovered.missed, 0);
    assert_eq!(recovered.events.len(), OBSERVATION_CAPACITY - 2);
    assert!(!recovered.more);
    assert_eq!(
        code(observations.page(
            ObservationCursor {
                next_sequence: recovered.next.next_sequence + 1,
                ..start
            },
            1
        )),
        "future_observation_cursor"
    );
    assert_eq!(
        code(observations.page(recovered.next, 0)),
        "invalid_observation_limit"
    );
    assert_eq!(
        code(observations.page(recovered.next, 65)),
        "invalid_observation_limit"
    );
    let other = Service::embedded_blocking().unwrap();
    assert_eq!(
        code(other.client().observations().page(start, 1)),
        "wrong_service"
    );
    other.shutdown_blocking().unwrap();
    service.shutdown_blocking().unwrap();
    assert_eq!(code(observations.start()), "service_closed");
}

#[test]
fn owned_failure_and_operation_facts_roundtrip_without_private_diagnostics() {
    let service = Service::embedded_blocking().unwrap();
    let client = service.client();
    let observations = client.observations();
    let cursor = observations.start().unwrap();
    let plane = client.runtime().control();
    let details =
        zerogravity_engine::router::FailureDetails::core(&crate::Error::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "/PRIVATE/credential-path",
        )));
    plane.emit(ControlEventKind::ServeRequestFailed {
        generation: 42,
        details,
    });
    let id: crate::service::OperationId = serde_json::from_value(serde_json::json!({
        "service": client.shared.id, "sequence": 9,
    }))
    .unwrap();
    plane.emit(ControlEventKind::OperationFinished {
        id,
        kind: crate::service::OperationKind::PrepareTask,
        success: true,
    });
    #[cfg(all(
        feature = "acquisition",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    plane.emit(ControlEventKind::DownloadChanged {
        id: 7,
        status: crate::control::DownloadStatus::DurabilityUnknown,
    });
    let page = observations.page(cursor, 64).unwrap();
    let encoded = serde_json::to_string(&page).unwrap();
    assert!(!encoded.contains("PRIVATE"));
    assert!(!encoded.contains("credential"));
    assert!(encoded.contains("operation_kind"));
    let decoded: ObservationPage = serde_json::from_str(&encoded).unwrap();
    assert_eq!(page, decoded);
    assert!(
        matches!(&decoded.events[0].kind, ObservationKind::ServeRequestFailed { generation: 42, details }
        if details.code == "io_error" && details.category == zerogravity_engine::router::FailureCategory::Io)
    );
    assert!(
        matches!(&decoded.events[1].kind, ObservationKind::OperationFinished { id: observed, kind: crate::service::OperationKind::PrepareTask, success: true } if *observed == id)
    );
    service.shutdown_blocking().unwrap();
}
