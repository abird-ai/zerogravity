//! Bounded owner facts. Inspection never grants capacity or changes policy.
use super::Client;
#[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
use super::RegionReference;
use crate::{
    resource_arbiter::{MAX_RESOURCE_SUMMARY_PAGE, PhysicalDeviceKey, ResourceSummaryPage},
    service::Result,
};
use serde::{Deserialize, Serialize};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ResourceQuery {
    pub after: Option<PhysicalDeviceKey>,
    pub limit: usize,
}
impl ResourceQuery {
    pub const MAX_PAGE: usize = MAX_RESOURCE_SUMMARY_PAGE;
}
impl Default for ResourceQuery {
    fn default() -> Self {
        Self {
            after: None,
            limit: Self::MAX_PAGE,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ResourceAccountingScope {
    ServiceScheduler,
    ProcessLedger,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ResourceConsistency {
    /// Scheduler counters and the ledger are sampled components, not one atomic state.
    SampledComponents,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ResourceSampleWindow {
    /// Wall-clock observation start, absent if the clock predates Unix time.
    pub started_unix_ms: Option<u64>,
    /// Monotonic elapsed time covering the component reads.
    pub elapsed_nanos: u64,
    pub consistency: ResourceConsistency,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ResourceLimits {
    pub max_active: usize,
    /// None removes the count ceiling; original host admission still applies.
    pub max_queued: Option<usize>,
    pub max_input_bytes: usize,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ResourceObservation {
    pub service_id: u64,
    pub sample: ResourceSampleWindow,
    pub scheduler_scope: ResourceAccountingScope,
    /// Immutable Runtime configuration; live policy updates are not implemented.
    pub configured_limits: ResourceLimits,
    /// None when no scheduler is currently installed; unknown is not zero.
    pub scheduler: Option<SchedulerObservation>,
    pub ledger_scope: ResourceAccountingScope,
    /// Process-wide original accounting, including other Services and retained/fenced
    /// owners. Host backing is a parent constraint, never an additional byte total.
    pub ledger: ResourceSummaryPage,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SchedulerObservation {
    pub workers: usize,
    pub worker_active_limit: usize,
    pub active_limit: usize,
    pub cohort_width: usize,
    pub context_tokens: usize,
    pub output_tokens: usize,
    pub queue: ResourceQueue,
    /// Existing scheduler host scope; overlaps the process ledger, not extra backing.
    pub host: Option<SchedulerHostBudget>,
    /// Independent atomic counters for the current scheduler. Replacement resets them.
    pub counters: ResourceCounters,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ResourceQueue {
    pub limit: Option<usize>,
    pub pending: usize,
    pub in_progress: usize,
    pub capacity: usize,
    pub backing_bytes: u64,
    pub consumers: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SchedulerHostBudget {
    pub limit_bytes: u64,
    pub reserved_bytes: u64,
    pub remaining_bytes: u64,
    /// A view within reserved_bytes, not an additional allocation.
    pub serving_reserved_bytes: u64,
}
impl From<zerogravity_engine::router::worker::SchedulerSnapshot> for SchedulerObservation {
    fn from(snapshot: zerogravity_engine::router::worker::SchedulerSnapshot) -> Self {
        Self {
            workers: snapshot.config.workers,
            worker_active_limit: snapshot.config.active,
            active_limit: snapshot.active_limit,
            cohort_width: snapshot.cohort_width,
            context_tokens: snapshot.config.context,
            output_tokens: snapshot.config.output,
            queue: ResourceQueue {
                limit: snapshot.queue.limit,
                pending: snapshot.queue.pending,
                in_progress: snapshot.queue.in_progress,
                capacity: snapshot.queue.capacity,
                backing_bytes: snapshot.queue.backing_bytes,
                consumers: snapshot.queue.consumers,
            },
            host: snapshot.host.map(|host| SchedulerHostBudget {
                limit_bytes: host.limit_bytes,
                reserved_bytes: host.reserved_bytes,
                remaining_bytes: host.remaining_bytes,
                serving_reserved_bytes: host.serving_reserved_bytes,
            }),
            counters: snapshot.counters,
        }
    }
}

/// Original fixed-size native counters, with their original coverage and reset scope.
pub use zerogravity_engine::router::statistics::Counters as ResourceCounters;

/// Original conservative host admission bounds for one prepared invocation.
/// Excludes retained weights, caller input, device allocations and total process
/// memory. Inspection reserves no capacity and grants no admission guarantee.
#[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RegionResourceEstimate {
    pub reference: RegionReference,
    pub rows: usize,
    pub additional_host_output_bytes: usize,
    pub additional_host_scratch_bytes: usize,
}

pub struct Resources<'a> {
    client: &'a Client,
}
impl Client {
    pub fn resources(&self) -> Resources<'_> {
        Resources { client: self }
    }
}
impl Resources<'_> {
    /// Reuse the retained original preparation's conservative host allocation
    /// envelopes for these rows. No preparation, reservation or policy mutation.
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    pub fn estimate_region(
        &self,
        reference: RegionReference,
        rows: usize,
    ) -> Result<RegionResourceEstimate> {
        let (additional_host_output_bytes, additional_host_scratch_bytes) =
            self.client.region(reference)?.host_buffer_bytes(rows)?;
        Ok(RegionResourceEstimate {
            reference,
            rows,
            additional_host_output_bytes,
            additional_host_scratch_bytes,
        })
    }

    pub fn inspect(&self, query: ResourceQuery) -> Result<ResourceObservation> {
        if query.limit == 0 || query.limit > ResourceQuery::MAX_PAGE {
            return Err(
                crate::Error::Limit("resource summary page limit must be 1..=64".into()).into(),
            );
        }
        self.client.shared.require_open()?;
        let started = Instant::now();
        let started_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .and_then(|duration| u64::try_from(duration.as_millis()).ok());
        let limits = self.client.shared.runtime.engine.limits();
        let scheduler = self
            .client
            .shared
            .runtime
            .scheduler_snapshot()?
            .map(SchedulerObservation::from);
        let ledger = self
            .client
            .shared
            .runtime
            .engine
            .resources()
            .summary_page(query.after.as_ref(), query.limit)?;
        Ok(ResourceObservation {
            service_id: self.client.shared.id,
            sample: ResourceSampleWindow {
                started_unix_ms,
                elapsed_nanos: u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                consistency: ResourceConsistency::SampledComponents,
            },
            scheduler_scope: ResourceAccountingScope::ServiceScheduler,
            configured_limits: ResourceLimits {
                max_active: limits.max_active,
                max_queued: limits.max_queued,
                max_input_bytes: limits.max_input_bytes,
            },
            scheduler,
            ledger_scope: ResourceAccountingScope::ProcessLedger,
            ledger,
        })
    }
}
