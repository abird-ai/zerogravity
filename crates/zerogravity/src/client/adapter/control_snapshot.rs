//! Portable observations of the original runtime and registration owners.
//! These values carry no executable model, source identity or configuration path.
use super::{AdapterClient, ListenerView, Result};
use crate::client::SchedulerObservation;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ControlSnapshot {
    pub service_id: u64,
    pub runtime: ControlRuntime,
    /// None when the host does not include serving support.
    pub serving: Option<ListenerView>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ControlRuntime {
    pub status: ControlStatus,
    pub models: Vec<ControlModel>,
    /// Original scheduler observation; absence is not a zero-valued scheduler.
    pub scheduler: Option<SchedulerObservation>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ControlStatus {
    pub closed: bool,
    pub phase: String,
    pub failed: bool,
    pub loaded_models: usize,
    pub loaded_owners: usize,
    pub execution_adapters: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ControlModel {
    pub registration_id: u64,
    pub aliases: Vec<String>,
    pub lifecycle: String,
    pub admitted_requests: usize,
    pub independent_retirement: bool,
    pub performance: ControlPerformance,
    pub capabilities: Option<ControlModelCapabilities>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ControlPerformance {
    pub loaded_ms: u64,
    pub output_tokens: u64,
    pub completed_requests: u64,
    pub avg_decode_tps: Option<f64>,
    pub avg_ttft_ms: Option<f64>,
    pub ttft_samples: u64,
    pub decode_intervals: u64,
    pub last_completed: Option<ControlRequestPerformance>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ControlRequestPerformance {
    pub decode_tps: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub output_tokens: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ControlModelCapabilities {
    pub context: usize,
    pub vocabulary: u64,
    pub chat: bool,
    pub embedding_dimensions: Option<usize>,
    pub transcription: bool,
    pub translation: bool,
    pub realtime_text: bool,
    pub provider: Option<String>,
    pub family: Option<String>,
    /// Verified cache snapshot label, never a path or reconstructed source grant.
    pub snapshot: Option<String>,
    pub source_host_reserved_bytes: Option<u64>,
}
impl AdapterClient {
    pub(super) fn control_snapshot(&self) -> Result<ControlSnapshot> {
        use zerogravity_engine::diagnostics::{ModelLifecycle, RuntimePhase};
        self.client
            .shared
            .require_open()
            .map_err(|e| self.error(e, None))?;
        let snapshot = self
            .client
            .runtime()
            .control()
            .snapshot()
            .map_err(|e| self.error(e.into(), None))?;
        let status = snapshot.runtime.status;
        let models = snapshot
            .runtime
            .catalog
            .into_iter()
            .map(|model| {
                let performance = model.performance;
                ControlModel {
                    registration_id: model.registration_id,
                    aliases: model.aliases,
                    lifecycle: match model.lifecycle {
                        ModelLifecycle::Ready => "ready",
                        ModelLifecycle::Draining => "draining",
                        ModelLifecycle::Retiring => "retiring",
                        ModelLifecycle::Retired => "retired",
                        ModelLifecycle::Failed => "failed",
                    }
                    .into(),
                    admitted_requests: model.admitted_requests,
                    independent_retirement: model.independent_retirement,
                    performance: ControlPerformance {
                        loaded_ms: performance.loaded_ms,
                        output_tokens: performance.output_tokens,
                        completed_requests: performance.completed_requests,
                        avg_decode_tps: performance.decode_tps(),
                        avg_ttft_ms: performance.mean_ttft_ms(),
                        ttft_samples: performance.ttft_samples,
                        decode_intervals: performance.decode_intervals,
                        last_completed: performance.last_completed.map(|sample| {
                            ControlRequestPerformance {
                                decode_tps: sample.decode_tps(),
                                ttft_ms: sample.ttft_ms(),
                                output_tokens: sample.output_tokens,
                            }
                        }),
                    },
                    capabilities: model.capabilities.map(|cap| ControlModelCapabilities {
                        context: cap.max_context,
                        vocabulary: cap.vocabulary_size,
                        chat: cap.chat_allowed,
                        embedding_dimensions: cap.embedding_dimensions,
                        transcription: cap.transcription,
                        translation: cap.translation,
                        realtime_text: cap.realtime_text,
                        provider: cap
                            .details
                            .execution
                            .as_ref()
                            .map(|execution| format!("{:?}", execution.selected.provider)),
                        family: cap
                            .details
                            .artifact
                            .as_ref()
                            .map(|artifact| artifact.family.clone()),
                        snapshot: cap
                            .details
                            .artifact
                            .and_then(|artifact| artifact.cache_snapshot),
                        source_host_reserved_bytes: cap.details.source_host_reserved_bytes,
                    }),
                }
            })
            .collect();
        #[cfg(feature = "serve")]
        let serving = Some(self.listener_view()?);
        #[cfg(not(feature = "serve"))]
        let serving = None;
        self.bounded_management(ControlSnapshot {
            service_id: self.service_id(),
            runtime: ControlRuntime {
                status: ControlStatus {
                    closed: status.closed,
                    phase: match status.phase {
                        RuntimePhase::Empty => "empty",
                        RuntimePhase::Loading => "loading",
                        RuntimePhase::Ready => "ready",
                        RuntimePhase::Retiring => "retiring",
                        RuntimePhase::Joining => "joining",
                        RuntimePhase::Closed => "closed",
                    }
                    .into(),
                    failed: status.failed,
                    loaded_models: status.loaded_models,
                    loaded_owners: status.loaded_owners,
                    execution_adapters: status.execution_adapters,
                },
                models,
                scheduler: snapshot.runtime.scheduler.map(SchedulerObservation::from),
            },
            serving,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Service,
        client::adapter::{Grants, Query, QueryResult},
    };

    #[test]
    fn control_observation_preserves_empty_owner_facts_and_requires_observe() {
        let service = Service::embedded_blocking().unwrap();
        let client = service.client();
        let denied = client.restricted(Grants::default());
        assert!(denied.query(Query::ControlSnapshot {}).is_err());
        let adapter = client.restricted(Grants {
            observe: true,
            ..Grants::default()
        });
        let QueryResult::ControlSnapshot(snapshot) =
            adapter.query(Query::ControlSnapshot {}).unwrap()
        else {
            panic!("snapshot")
        };
        assert_eq!(snapshot.service_id, adapter.service_id());
        assert_eq!(snapshot.runtime.status.phase, "empty");
        assert!(!snapshot.runtime.status.closed);
        assert_eq!(snapshot.runtime.status.loaded_owners, 0);
        assert!(snapshot.runtime.models.is_empty());
        assert!(snapshot.runtime.scheduler.is_none());
        let value = serde_json::to_value(snapshot).unwrap();
        assert!(value.get("source").is_none());
        assert!(value.get("configuration").is_none());
        let decoded: ControlSnapshot = serde_json::from_value(value).unwrap();
        assert_eq!(decoded.runtime.status.loaded_models, 0);
        service.shutdown_blocking().unwrap();
    }
}
