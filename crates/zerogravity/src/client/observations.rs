//! Owned cursors over the original bounded control notification ring.
//! Start before inspecting resources, then page to detect invalidations during
//! inspection. Resource samples keep their own clocks; this is not an atomic
//! snapshot of every runtime owner or an inventory of direct/HTTP activity.
use super::Client;
pub use crate::control::{MAX_OBSERVATION_PAGE, OBSERVATION_CAPACITY, ObservationCursor};
use crate::{
    control::{ControlEvent, ControlEventKind},
    service::Result,
};
use serde::{Deserialize, Serialize};

/// Safe original failure facts. No native diagnostic message or error cause.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ObservationFailure {
    pub status: Option<u16>,
    pub code: String,
    pub category: zerogravity_engine::router::FailureCategory,
    pub requested_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub os_error: Option<i32>,
}
impl From<zerogravity_engine::router::FailureDetails> for ObservationFailure {
    fn from(details: zerogravity_engine::router::FailureDetails) -> Self {
        Self {
            status: details.status,
            code: details.code.into(),
            category: details.category,
            requested_bytes: details.requested_bytes,
            available_bytes: details.available_bytes,
            os_error: details.os_error,
        }
    }
}
/// Owned projection of the original ring's typed payloads, outside execution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ObservationKind {
    OperationFinished {
        id: crate::service::OperationId,
        #[serde(rename = "operation_kind")]
        kind: crate::service::OperationKind,
        success: bool,
    },
    DownloadChanged {
        id: u64,
        status: crate::control::DownloadStatus,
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
        outcome: crate::control::ReclaimStatus,
    },
    ServeStartFinished {
        success: bool,
    },
    ServeRequestFailed {
        generation: u64,
        details: ObservationFailure,
    },
    ServeStopFinished {
        generation: u64,
        success: bool,
    },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ObservationEvent {
    pub sequence: u64,
    /// Original wall-clock publication sample. Per-stream sequence defines order.
    pub timestamp_unix_ms: u64,
    #[serde(flatten)]
    pub kind: ObservationKind,
}
impl From<ControlEvent> for ObservationEvent {
    fn from(event: ControlEvent) -> Self {
        use ControlEventKind as E;
        let kind = match event.kind {
            E::OperationFinished { id, kind, success } => {
                ObservationKind::OperationFinished { id, kind, success }
            }
            #[cfg(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            E::DownloadChanged { id, status } => ObservationKind::DownloadChanged { id, status },
            E::ModelLoadFinished { success } => ObservationKind::ModelLoadFinished { success },
            E::ModelUnloadFinished {
                registration_id,
                success,
            } => ObservationKind::ModelUnloadFinished {
                registration_id,
                success,
            },
            E::RequestAccepted { registration_id } => {
                ObservationKind::RequestAccepted { registration_id }
            }
            E::CacheAliasFinished { success } => ObservationKind::CacheAliasFinished { success },
            E::CacheVerificationFinished { success } => {
                ObservationKind::CacheVerificationFinished { success }
            }
            E::CacheReclamationFinished { outcome } => {
                ObservationKind::CacheReclamationFinished { outcome }
            }
            E::ServeStartFinished { success } => ObservationKind::ServeStartFinished { success },
            E::ServeRequestFailed {
                generation,
                details,
            } => ObservationKind::ServeRequestFailed {
                generation,
                details: details.into(),
            },
            E::ServeStopFinished {
                generation,
                success,
            } => ObservationKind::ServeStopFinished {
                generation,
                success,
            },
        };
        Self {
            sequence: event.sequence,
            timestamp_unix_ms: event.timestamp_unix_ms,
            kind,
        }
    }
}
/// Owned invalidations. A gap requires fresh authoritative owner observations.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ObservationPage {
    pub events: Vec<ObservationEvent>,
    pub next: ObservationCursor,
    /// Positions evicted before this page's first retained event.
    pub missed: u64,
    pub more: bool,
}

pub struct Observations<'a> {
    client: &'a Client,
}
impl Client {
    pub fn observations(&self) -> Observations<'_> {
        Observations { client: self }
    }
}
impl Observations<'_> {
    /// Register a position before reading authoritative owner snapshots. A later
    /// event may already be reflected in that snapshot; it still invalidates it.
    pub fn start(&self) -> Result<ObservationCursor> {
        self.client.shared.require_open()?;
        self.client
            .shared
            .runtime
            .control()
            .observation_start(self.client.shared.id)
    }
    /// Nonblocking bounded read. A gap reports exactly the evicted positions and
    /// returns retained events plus a usable next cursor; resnapshot on any gap.
    pub fn page(&self, cursor: ObservationCursor, limit: usize) -> Result<ObservationPage> {
        self.client.shared.require_open()?;
        let page = self.client.shared.runtime.control().observation_page(
            self.client.shared.id,
            cursor,
            limit,
        )?;
        Ok(ObservationPage {
            events: page
                .events
                .into_iter()
                .map(ObservationEvent::from)
                .collect(),
            next: page.next,
            missed: page.missed,
            more: page.more,
        })
    }
}

#[cfg(test)]
mod tests;
