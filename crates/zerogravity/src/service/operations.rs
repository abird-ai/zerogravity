//! Bounded ephemeral management records. Values contain facts, never live owners.
use super::{Result, ServiceError};
use crate::{client::ModelReference, control::ControlError};
use std::{
    collections::VecDeque,
    mem::size_of,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    task::Waker,
    time::{Duration, Instant},
};

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct OperationId {
    service: u64,
    sequence: u64,
}
impl OperationId {
    pub fn service_id(self) -> u64 {
        self.service
    }
    pub fn sequence(self) -> u64 {
        self.sequence
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum OperationKind {
    Run,
    PrepareTask,
    ActivateTask,
    DeactivateTask,
    PrepareMapping,
    Load,
    LoadCheck,
    Pull,
    PullPreview,
    Unload,
    Serve,
    StopServing,
    Settings,
    Sources,
    Browse,
    Repository,
    CacheInspection,
    CacheVerification,
    CacheAlias,
    CacheReclamation,
}
/// Native terminal payloads contain only owned metadata and exact references.
#[derive(Clone, Debug)]
pub enum RetainedValue {
    Run(Arc<crate::client::RunResult>),
    Done,
    Task(crate::client::TaskSnapshot),
    TaskBinding(crate::client::TaskBindingSnapshot),
    #[cfg(all(
        feature = "cpu",
        feature = "cache",
        any(target_os = "linux", target_os = "macos")
    ))]
    Region(crate::client::RegionSnapshot),
    Serving(crate::control::ServeBinding),
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    Cached(Arc<crate::control::CachedModelDetail>),
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    CacheAlias(Arc<crate::cache::ByNameUpdate>),
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    Reclaimed(Arc<crate::cache::ReclaimOutcome>),
    Models(Vec<ModelReference>),
    Listener {
        binding: crate::control::ServeBinding,
        model: ModelReference,
    },
    Settings(Arc<crate::client::ConfigurationSnapshot>),
    Sources(Arc<crate::client::SourceSnapshot>),
    Browse(Arc<crate::client::SourcePage>),
    #[cfg(all(
        feature = "acquisition",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    Repository(Arc<crate::discovery::Repository>),
    #[cfg(all(
        feature = "acquisition",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    Pulled(Arc<crate::loading::pull::AcquiredSource>),
    #[cfg(all(
        feature = "acquisition",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    PullPreview(Arc<crate::loading::pull::PullPreview>),
}
impl RetainedValue {
    fn accounted_bytes(&self) -> usize {
        let payload = match self {
            Self::Run(result) => result.accounted_bytes(),
            Self::Done | Self::Serving(_) => 0,
            Self::TaskBinding(binding) => binding.reference.name.capacity(),
            #[cfg(all(
                feature = "cpu",
                feature = "cache",
                any(target_os = "linux", target_os = "macos")
            ))]
            Self::Region(_) => 0,
            Self::Task(task) => task
                .name
                .capacity()
                .saturating_add(
                    task.stages
                        .capacity()
                        .saturating_mul(size_of::<crate::client::TaskStageSnapshot>()),
                )
                .saturating_add(
                    task.stages
                        .iter()
                        .map(|stage| {
                            stage
                                .id
                                .capacity()
                                .saturating_add(stage.model.alias.capacity())
                        })
                        .sum::<usize>(),
                ),
            #[cfg(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Self::Cached(value) => crate::client::cache::cached_bytes(value),
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            Self::CacheAlias(value) => std::mem::size_of_val(value.as_ref())
                .saturating_add(value.name().len())
                .saturating_add(value.snapshot().map_or(0, str::len))
                .saturating_add(value.projection_warning().map_or(0, str::len)),
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            Self::Reclaimed(value) => crate::client::cache::reclaim_bytes(value),
            Self::Models(models) => models
                .capacity()
                .saturating_mul(size_of::<ModelReference>())
                .saturating_add(
                    models
                        .iter()
                        .map(|model| model.alias.capacity())
                        .sum::<usize>(),
                ),
            Self::Listener { model, .. } => model.alias.capacity(),
            Self::Settings(value) => value.accounted_bytes(),
            Self::Sources(value) => value.accounted_bytes(),
            Self::Browse(value) => value.accounted_bytes(),
            #[cfg(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Self::Repository(repository) => size_of::<crate::discovery::Repository>()
                .saturating_add(repository.locator.capacity())
                .saturating_add(repository.curated.as_ref().map_or(0, String::capacity))
                .saturating_add(
                    repository
                        .files
                        .capacity()
                        .saturating_mul(size_of::<crate::discovery::File>()),
                )
                .saturating_add(
                    repository
                        .files
                        .iter()
                        .map(|file| file.path.capacity().saturating_add(file.role.capacity()))
                        .sum::<usize>(),
                ),
            #[cfg(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Self::Pulled(value) => value.accounted_bytes(),
            #[cfg(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Self::PullPreview(value) => value.accounted_bytes(),
        };
        size_of::<Self>().saturating_add(payload)
    }
}
pub type RetainedResult = std::result::Result<RetainedValue, Arc<ControlError>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminalState {
    Succeeded,
    Failed,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpiryReason {
    ResultTooLarge,
}
#[derive(Clone, Debug)]
pub enum OperationState {
    Queued,
    Running,
    Completed(Arc<RetainedResult>),
    /// The action finished; its payload exceeded retention, without truncation.
    Expired {
        terminal: TerminalState,
        reason: ExpiryReason,
    },
}
#[derive(Clone, Debug)]
pub struct OperationSnapshot {
    pub id: OperationId,
    pub kind: OperationKind,
    pub accepted_at: Instant,
    pub completed_at: Option<Instant>,
    pub cancellation_requested: bool,
    pub state: OperationState,
}
#[derive(Clone, Debug)]
pub struct OperationPage {
    pub entries: Vec<OperationSnapshot>,
    pub next: Option<OperationId>,
    pub more: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelStatus {
    Requested,
    AlreadyFinished,
}
/// Retained count and known payload/control bytes. Original opaque native error
/// causes are shared; their private allocations are not an exact physical measure.
#[derive(Clone, Copy, Debug)]
pub struct OperationRetention {
    pub max_count: usize,
    pub max_bytes: usize,
    pub ttl: Duration,
}
impl Default for OperationRetention {
    fn default() -> Self {
        Self {
            max_count: 64,
            max_bytes: 4 * 1024 * 1024,
            ttl: Duration::from_secs(600),
        }
    }
}
impl OperationRetention {
    pub(crate) fn validate(self) -> Result<Self> {
        if self.max_count == 0 || self.max_bytes < RECORD_BYTES || self.ttl.is_zero() {
            return Err(ServiceError::new(
                400,
                "invalid_retention",
                "operation retention requires a positive count/TTL and sufficient control bytes",
            )
            .into());
        }
        Ok(self)
    }
}
struct Record {
    snapshot: OperationSnapshot,
    cancel: Arc<AtomicBool>,
    wake: Option<Waker>,
    bytes: usize,
}
const RECORD_BYTES: usize = size_of::<Record>() + 2 * size_of::<usize>();
struct Records {
    issued: u64,
    entries: VecDeque<Record>,
    bytes: usize,
}
pub(crate) struct Registry {
    service: u64,
    policy: OperationRetention,
    records: Mutex<Records>,
}
impl Registry {
    pub(crate) fn retention(&self) -> OperationRetention {
        self.policy
    }
    pub(crate) fn new(service: u64, policy: OperationRetention) -> Self {
        Self {
            service,
            policy,
            records: Mutex::new(Records {
                issued: 0,
                entries: VecDeque::new(),
                bytes: 0,
            }),
        }
    }
    pub(crate) fn reserve(
        &self,
        kind: OperationKind,
        cancel: Arc<AtomicBool>,
    ) -> Result<OperationId> {
        self.reserve_at(kind, cancel, Instant::now())
    }
    fn reserve_at(
        &self,
        kind: OperationKind,
        cancel: Arc<AtomicBool>,
        now: Instant,
    ) -> Result<OperationId> {
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        self.expire(&mut records, now);
        while records.entries.len() >= self.policy.max_count
            || records.bytes.saturating_add(RECORD_BYTES) > self.policy.max_bytes
        {
            if !evict_terminal(&mut records, None) {
                return Err(ServiceError::new(
                    429,
                    "operation_retention_full",
                    "active operation retention is at capacity",
                )
                .into());
            }
        }
        records.issued = records.issued.checked_add(1).ok_or_else(|| {
            ServiceError::new(
                500,
                "operation_id_exhausted",
                "operation sequence exhausted",
            )
        })?;
        let id = OperationId {
            service: self.service,
            sequence: records.issued,
        };
        records.entries.push_back(Record {
            snapshot: OperationSnapshot {
                id,
                kind,
                accepted_at: now,
                completed_at: None,
                cancellation_requested: false,
                state: OperationState::Queued,
            },
            cancel,
            wake: None,
            bytes: RECORD_BYTES,
        });
        records.bytes = records.bytes.saturating_add(RECORD_BYTES);
        Ok(id)
    }
    pub(crate) fn started(&self, id: OperationId) {
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(record) = records
            .entries
            .iter_mut()
            .find(|record| record.snapshot.id == id)
            && matches!(record.snapshot.state, OperationState::Queued)
        {
            record.snapshot.state = OperationState::Running;
        }
    }
    pub(crate) fn finish(&self, id: OperationId, result: RetainedResult) {
        self.finish_at(id, result, Instant::now());
    }
    fn finish_at(&self, id: OperationId, result: RetainedResult, now: Instant) {
        let terminal = if result.is_ok() {
            TerminalState::Succeeded
        } else {
            TerminalState::Failed
        };
        let payload = match &result {
            Ok(value) => value.accounted_bytes(),
            Err(error) => size_of::<ControlError>().saturating_add(error.to_string().len()),
        }
        .saturating_add(size_of::<RetainedResult>() + 2 * size_of::<usize>());
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let Some(index) = records
            .entries
            .iter()
            .position(|record| record.snapshot.id == id)
        else {
            return;
        };
        if !matches!(
            records.entries[index].snapshot.state,
            OperationState::Queued | OperationState::Running
        ) {
            return;
        }
        while records.bytes.saturating_add(payload) > self.policy.max_bytes {
            if !evict_terminal(&mut records, Some(id)) {
                break;
            }
        }
        let fits = records.bytes.saturating_add(payload) <= self.policy.max_bytes;
        let record = records
            .entries
            .iter_mut()
            .find(|record| record.snapshot.id == id)
            .expect("active record retained");
        record.wake = None;
        record.snapshot.completed_at = Some(now);
        record.snapshot.cancellation_requested = record.cancel.load(Ordering::Acquire);
        if fits {
            record.snapshot.state = OperationState::Completed(Arc::new(result));
            record.bytes = record.bytes.saturating_add(payload);
            records.bytes = records.bytes.saturating_add(payload);
        } else {
            record.snapshot.state = OperationState::Expired {
                terminal,
                reason: ExpiryReason::ResultTooLarge,
            };
        }
    }
    pub(crate) fn get(&self, id: OperationId) -> Result<OperationSnapshot> {
        self.get_at(id, Instant::now())
    }
    fn get_at(&self, id: OperationId, now: Instant) -> Result<OperationSnapshot> {
        self.check_scope(id)?;
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        self.expire(&mut records, now);
        let record = records
            .entries
            .iter()
            .find(|record| record.snapshot.id == id)
            .ok_or_else(|| missing(id, records.issued))?;
        Ok(snapshot(record))
    }
    pub(crate) fn list(&self, after: Option<OperationId>, limit: usize) -> Result<OperationPage> {
        if let Some(id) = after {
            self.check_scope(id)?;
        }
        if limit == 0 || limit > self.policy.max_count {
            return Err(ServiceError::new(
                400,
                "invalid_page",
                "operation page limit exceeds retention bounds",
            )
            .into());
        }
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        self.expire(&mut records, Instant::now());
        if let Some(id) = after
            && !records
                .entries
                .iter()
                .any(|record| record.snapshot.id == id)
        {
            return Err(missing(id, records.issued));
        }
        let mut entries = records
            .entries
            .iter()
            .filter(|record| after.is_none_or(|id| record.snapshot.id.sequence > id.sequence));
        let result: Vec<_> = entries.by_ref().take(limit).map(snapshot).collect();
        let more = entries.next().is_some();
        let next = more.then(|| result.last().expect("nonempty bounded page").id);
        Ok(OperationPage {
            entries: result,
            next,
            more,
        })
    }
    pub(crate) fn cancel(&self, id: OperationId) -> Result<CancelStatus> {
        self.check_scope(id)?;
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        self.expire(&mut records, Instant::now());
        let issued = records.issued;
        let record = records
            .entries
            .iter_mut()
            .find(|record| record.snapshot.id == id)
            .ok_or_else(|| missing(id, issued))?;
        if record.snapshot.completed_at.is_some() {
            return Ok(CancelStatus::AlreadyFinished);
        }
        record.cancel.store(true, Ordering::Release);
        record.snapshot.cancellation_requested = true;
        let wake = record.wake.clone();
        drop(records);
        if let Some(wake) = wake {
            wake.wake();
        }
        Ok(CancelStatus::Requested)
    }
    /// A collector shares the original cancellation flag and receives prompt wakeups.
    pub(crate) fn set_cancel_waker(&self, id: OperationId, wake: Waker) {
        let mut records = self.records.lock().unwrap_or_else(|e| e.into_inner());
        let cancelled = if let Some(record) = records
            .entries
            .iter_mut()
            .find(|record| record.snapshot.id == id)
        {
            if record.snapshot.completed_at.is_some() {
                return;
            }
            record.wake = Some(wake.clone());
            record.cancel.load(Ordering::Acquire)
        } else {
            false
        };
        drop(records);
        if cancelled {
            wake.wake();
        }
    }
    fn check_scope(&self, id: OperationId) -> Result<()> {
        if id.service != self.service {
            Err(
                ServiceError::new(409, "wrong_service", "operation belongs to another Service")
                    .into(),
            )
        } else {
            Ok(())
        }
    }
    fn expire(&self, records: &mut Records, now: Instant) {
        let mut index = 0;
        while index < records.entries.len() {
            if records.entries[index]
                .snapshot
                .completed_at
                .is_some_and(|at| now.saturating_duration_since(at) >= self.policy.ttl)
            {
                let record = records.entries.remove(index).expect("known index");
                records.bytes = records.bytes.saturating_sub(record.bytes);
            } else {
                index += 1;
            }
        }
    }
}
fn missing(id: OperationId, issued: u64) -> ControlError {
    if id.sequence <= issued {
        ServiceError::new(
            410,
            "operation_expired",
            "operation result expired or was evicted",
        )
        .into()
    } else {
        ServiceError::new(
            404,
            "operation_not_found",
            "operation was not accepted by this Service",
        )
        .into()
    }
}
fn snapshot(record: &Record) -> OperationSnapshot {
    let mut snapshot = record.snapshot.clone();
    snapshot.cancellation_requested = record.cancel.load(Ordering::Acquire);
    snapshot
}
fn evict_terminal(records: &mut Records, except: Option<OperationId>) -> bool {
    let Some(index) = records.entries.iter().position(|record| {
        record.snapshot.completed_at.is_some() && Some(record.snapshot.id) != except
    }) else {
        return false;
    };
    let record = records.entries.remove(index).expect("known index");
    records.bytes = records.bytes.saturating_sub(record.bytes);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    fn registry(count: usize, bytes: usize) -> Registry {
        Registry::new(
            11,
            OperationRetention {
                max_count: count,
                max_bytes: bytes,
                ttl: Duration::from_secs(10),
            },
        )
    }
    #[test]
    fn count_and_time_expiry_are_explicit_and_scoped() {
        let registry = registry(2, 1024 * 1024);
        let now = Instant::now();
        let first = registry
            .reserve_at(OperationKind::Load, Arc::new(AtomicBool::new(false)), now)
            .unwrap();
        registry.finish_at(first, Ok(RetainedValue::Done), now);
        let second = registry
            .reserve_at(
                OperationKind::Settings,
                Arc::new(AtomicBool::new(false)),
                now,
            )
            .unwrap();
        registry.finish_at(second, Ok(RetainedValue::Done), now);
        let third = registry
            .reserve_at(OperationKind::Unload, Arc::new(AtomicBool::new(false)), now)
            .unwrap();
        assert!(
            matches!(registry.get_at(first, now), Err(ControlError::Service(error)) if error.code == "operation_expired")
        );
        assert!(
            matches!(registry.get_at(OperationId {service: 12, sequence: second.sequence}, now), Err(ControlError::Service(error)) if error.code == "wrong_service")
        );
        assert!(
            matches!(registry.get_at(OperationId {service: 11, sequence: third.sequence + 1}, now), Err(ControlError::Service(error)) if error.code == "operation_not_found")
        );
        assert!(
            matches!(registry.get_at(second, now + Duration::from_secs(11)), Err(ControlError::Service(error)) if error.code == "operation_expired")
        );
        // A running action never expires merely because its result TTL elapsed.
        registry.started(third);
        assert!(matches!(
            registry
                .get_at(third, now + Duration::from_secs(11))
                .unwrap()
                .state,
            OperationState::Running
        ));
        let records = registry.records.lock().unwrap();
        assert!(records.entries.len() <= 2 && records.bytes <= registry.policy.max_bytes);
    }
    #[test]
    fn oversized_success_records_terminal_expiry_without_truncating_or_failing_action() {
        let registry = registry(2, RECORD_BYTES + 512);
        let id = registry
            .reserve(OperationKind::Browse, Arc::new(AtomicBool::new(false)))
            .unwrap();
        let page = crate::client::SourcePage {
            source: crate::discovery::defaults().remove(0),
            query: crate::client::SourceQuery {
                query: "x".repeat(4096),
                ..Default::default()
            },
            result: crate::discovery::Page {
                entries: vec![],
                more: false,
                next_cursor: None,
            },
        };
        registry.finish(id, Ok(RetainedValue::Browse(Arc::new(page))));
        assert!(matches!(
            registry.get(id).unwrap().state,
            OperationState::Expired {
                terminal: TerminalState::Succeeded,
                reason: ExpiryReason::ResultTooLarge
            }
        ));
        let records = registry.records.lock().unwrap();
        assert!(records.bytes <= registry.policy.max_bytes);
    }
    #[test]
    fn cancellation_is_request_only_and_never_retargets_later_work() {
        let registry = registry(2, 1024 * 1024);
        let first_cancel = Arc::new(AtomicBool::new(false));
        let first = registry
            .reserve(OperationKind::Load, first_cancel.clone())
            .unwrap();
        assert_eq!(registry.cancel(first).unwrap(), CancelStatus::Requested);
        assert!(first_cancel.load(Ordering::Acquire));
        registry.finish(first, Ok(RetainedValue::Done));
        let second_cancel = Arc::new(AtomicBool::new(false));
        let second = registry
            .reserve(OperationKind::Unload, second_cancel.clone())
            .unwrap();
        assert_eq!(
            registry.cancel(first).unwrap(),
            CancelStatus::AlreadyFinished
        );
        assert!(!second_cancel.load(Ordering::Acquire));
        let page = registry.list(None, 1).unwrap();
        assert!(page.more && page.next == Some(first));
        assert_eq!(registry.list(page.next, 1).unwrap().entries[0].id, second);
    }
}
