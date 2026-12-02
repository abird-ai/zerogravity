//! Bounded transient notifications, not a second state store or task stream.
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    sync::{Condvar, Mutex, MutexGuard},
    time::Duration,
};

pub const OBSERVATION_CAPACITY: usize = 64;
pub const MAX_OBSERVATION_PAGE: usize = OBSERVATION_CAPACITY;
const CAPACITY: usize = OBSERVATION_CAPACITY;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ReclaimStatus {
    DryRun,
    Busy,
    Referenced,
    Durable,
    Incomplete,
    Failed,
}

/// Notifications report original action outcomes, never inferred readiness.
/// No prompts, response text, paths, credentials or model handles are retained.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlEventKind {
    /// Terminal facts are queryable separately through the original operation registry.
    OperationFinished {
        id: crate::service::OperationId,
        #[serde(rename = "operation_kind")]
        kind: crate::service::OperationKind,
        success: bool,
    },
    #[cfg(all(
        feature = "acquisition",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    DownloadChanged {
        id: u64,
        // Status at emission; a later operation may replace this observation.
        status: super::DownloadStatus,
    },
    ModelLoadFinished {
        success: bool,
    },
    ModelUnloadFinished {
        registration_id: u64,
        success: bool,
    },
    RequestAccepted {
        registration_id: u64,
    },
    CacheAliasFinished {
        success: bool,
    },
    CacheVerificationFinished {
        success: bool,
    },
    CacheReclamationFinished {
        outcome: ReclaimStatus,
    },
    ServeStartFinished {
        success: bool,
    },
    ServeRequestFailed {
        generation: u64,
        details: zerogravity_engine::router::FailureDetails,
    },
    ServeStopFinished {
        generation: u64,
        success: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ControlEvent {
    pub sequence: u64,
    pub timestamp_unix_ms: u64,
    #[serde(flatten)]
    pub kind: ControlEventKind,
}

/// Opaque position in one Service's transient control stream. It names no owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ObservationCursor {
    pub service_id: u64,
    pub next_sequence: u64,
}
/// Owned invalidations, not a complete activity history or reliable output stream.
/// Timestamps are wall-clock samples; ordering is by sequence within this Service.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct ControlEventPage {
    pub events: Vec<ControlEvent>,
    pub next: ObservationCursor,
    /// Events evicted before this page's first retained position. Resnapshot views.
    pub missed: u64,
    pub more: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlPoll {
    Event(ControlEvent),
    /// Missed transient notifications: reload the relevant authoritative views.
    Resync {
        missed: u64,
    },
    Pending,
}

#[derive(Default)]
struct Log {
    next: u64,
    exhausted: bool,
    events: VecDeque<ControlEvent>,
}

#[derive(Default)]
pub(super) struct Events {
    log: Mutex<Log>,
    changed: Condvar,
    operational: Mutex<Option<crate::operational::Log>>,
}
impl Events {
    fn lock(&self) -> MutexGuard<'_, Log> {
        self.log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn set_operational(&self, operational: crate::operational::Log) {
        *self
            .operational
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(operational);
    }

    pub(super) fn publish(&self, kind: ControlEventKind) {
        let mut log = self.lock();
        let sequence = log.next;
        let Some(next) = log.next.checked_add(1) else {
            // Never alias a previous cursor after sequence exhaustion.
            log.exhausted = true;
            self.changed.notify_all();
            return;
        };
        log.next = next;
        if log.events.len() == CAPACITY {
            log.events.pop_front();
        }
        let timestamp_unix_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
            .min(u64::MAX as u128) as u64;
        let event = ControlEvent {
            sequence,
            timestamp_unix_ms,
            kind,
        };
        log.events.push_back(event);
        self.changed.notify_all();
        drop(log);
        let operational = self
            .operational
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        // Explicit cold observers run outside notification/control locks.
        if let Some(operational) = operational {
            operational.event(event);
        }
    }

    pub(super) fn start(&self, service_id: u64) -> crate::service::Result<ObservationCursor> {
        let log = self.lock();
        if log.exhausted {
            return Err(exhausted());
        }
        Ok(ObservationCursor {
            service_id,
            next_sequence: log.next,
        })
    }

    pub(super) fn page(
        &self,
        service_id: u64,
        cursor: ObservationCursor,
        limit: usize,
    ) -> crate::service::Result<ControlEventPage> {
        if cursor.service_id != service_id {
            return Err(failure(
                409,
                "wrong_service",
                "observation cursor belongs to another Service",
            ));
        }
        if limit == 0 || limit > MAX_OBSERVATION_PAGE {
            return Err(failure(
                400,
                "invalid_observation_limit",
                "observation page limit must be 1..=64",
            ));
        }
        let log = self.lock();
        if log.exhausted {
            return Err(exhausted());
        }
        if cursor.next_sequence > log.next {
            return Err(failure(
                400,
                "future_observation_cursor",
                "observation cursor is ahead of the current stream",
            ));
        }
        let oldest = log.events.front().map_or(log.next, |event| event.sequence);
        let first = cursor.next_sequence.max(oldest);
        let missed = oldest.saturating_sub(cursor.next_sequence);
        let offset = (first - oldest) as usize;
        let events: Vec<_> = log
            .events
            .iter()
            .skip(offset)
            .take(limit)
            .copied()
            .collect();
        let next_sequence = first + events.len() as u64;
        Ok(ControlEventPage {
            events,
            next: ObservationCursor {
                service_id,
                next_sequence,
            },
            missed,
            more: next_sequence < log.next,
        })
    }

    pub(super) fn subscribe(&self) -> ControlEvents<'_> {
        ControlEvents {
            events: self,
            next: self.lock().next,
        }
    }
}

/// A borrowed independent cursor. Subscribe before reading initial snapshots;
/// events invalidate views, so an event may already be reflected in a snapshot.
/// Dropping a cursor does not cancel or retain any execution owner.
pub struct ControlEvents<'a> {
    events: &'a Events,
    next: u64,
}

impl ControlEvents<'_> {
    /// Wait at most 30s (zero is nonblocking). A lagging subscriber never
    /// blocks the action owner and receives an explicit resnapshot signal.
    pub fn poll(&mut self, timeout: Duration) -> ControlPoll {
        let (log, _) = self
            .events
            .changed
            .wait_timeout_while(
                self.events.lock(),
                timeout.min(Duration::from_secs(30)),
                |log| log.next == self.next && !log.exhausted,
            )
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if log.exhausted {
            self.next = log.next;
            return ControlPoll::Resync { missed: u64::MAX };
        }
        let pending = log.next - self.next;
        if pending == 0 {
            return ControlPoll::Pending;
        }
        if pending > log.events.len() as u64 {
            self.next = log.next;
            return ControlPoll::Resync { missed: pending };
        }
        let event = log.events[log.events.len() - pending as usize];
        self.next += 1;
        ControlPoll::Event(event)
    }
}

fn failure(status: u16, code: &'static str, message: &'static str) -> super::ControlError {
    super::ServiceError::new(status, code, message).into()
}
fn exhausted() -> super::ControlError {
    failure(
        503,
        "observation_sequence_exhausted",
        "control stream sequence exhausted; start a new Service",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn service_log_observes_original_publication_without_a_polling_client() {
        struct Observer(std::sync::Weak<Events>);
        impl crate::operational::Sink for Observer {
            fn record(&self, _record: &crate::operational::Record<'_>) -> std::io::Result<()> {
                // A sink may read control observations; publication must release its lock.
                assert_eq!(self.0.upgrade().unwrap().lock().next, 1);
                Ok(())
            }
        }
        let events = std::sync::Arc::new(Events::default());
        let operational = crate::operational::Log::with_sink(std::sync::Arc::new(Observer(
            std::sync::Arc::downgrade(&events),
        )));
        events.set_operational(operational.clone());
        events.publish(ControlEventKind::ModelLoadFinished { success: true });
        let history = operational.snapshot();
        assert_eq!(history.entries().len(), 1);
        assert_eq!(
            history.entries()[0].component,
            crate::operational::Component::Models
        );
        assert_eq!(history.entries()[0].message, "Load succeeded");
    }

    #[test]
    fn independent_bounded_cursors_and_explicit_resync() {
        let events = Events::default();
        let mut fast = events.subscribe();
        let mut slow = events.subscribe();
        for i in 0..CAPACITY + 1 {
            let kind = ControlEventKind::RequestAccepted {
                registration_id: i as u64,
            };
            events.publish(kind);
            assert!(
                matches!(fast.poll(Duration::ZERO), ControlPoll::Event(event)
                if event.sequence == i as u64 && event.kind == kind && event.timestamp_unix_ms > 0)
            );
        }
        assert_eq!(
            slow.poll(Duration::ZERO),
            ControlPoll::Resync {
                missed: (CAPACITY + 1) as u64
            }
        );
        assert_eq!(slow.poll(Duration::ZERO), ControlPoll::Pending);
        let kind = ControlEventKind::ModelLoadFinished { success: true };
        events.publish(kind);
        assert_eq!(slow.poll(Duration::ZERO), fast.poll(Duration::ZERO));
        assert_eq!(fast.poll(Duration::ZERO), ControlPoll::Pending);
    }
    #[test]
    fn exhausted_sequence_never_reuses_an_owned_cursor() {
        let events = Events::default();
        events.lock().next = u64::MAX;
        let cursor = events.start(1).unwrap();
        let mut borrowed = events.subscribe();
        events.publish(ControlEventKind::ModelLoadFinished { success: true });
        assert_eq!(events.lock().next, u64::MAX);
        assert_eq!(
            events.start(1).unwrap_err().into_service().code,
            "observation_sequence_exhausted"
        );
        assert_eq!(
            events.page(1, cursor, 1).unwrap_err().into_service().code,
            "observation_sequence_exhausted"
        );
        assert_eq!(
            borrowed.poll(Duration::ZERO),
            ControlPoll::Resync { missed: u64::MAX }
        );
    }
}
