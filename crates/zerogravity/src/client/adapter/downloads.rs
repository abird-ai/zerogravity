//! Portable views of the original single download slot; no transfer executor.
use super::{AdapterClient, CommandResult, Result};
use crate::control::{DownloadCommand, DownloadPhase, DownloadStatus};
use serde::{Deserialize, Serialize};

/// Native download identity, independent of management operations and UI actions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DownloadRef {
    pub service_id: u64,
    pub id: u64,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DownloadSource {
    pub provider: String,
    pub repository: String,
    pub revision: String,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DownloadView {
    pub reference: DownloadRef,
    pub phase: DownloadPhase,
    pub status: DownloadStatus,
    pub cancel_requested: bool,
    pub source: Option<DownloadSource>,
    pub selected_files: usize,
    pub completed_files: usize,
    pub path: Option<String>,
    pub file_complete: bool,
    pub file_bytes: u64,
    pub file_expected_bytes: Option<u64>,
    pub file_maximum_bytes: u64,
    pub total_bytes: u64,
    pub total_expected_bytes: Option<u64>,
    pub total_maximum_bytes: u64,
    pub cached_bytes: u64,
    pub resumed_bytes: u64,
    /// Last proper-prefix checkpoint observation, not a disk/recovery guarantee.
    pub checkpoint_bytes: u64,
    /// Newly accepted logical bytes, not network throughput.
    pub logical_bytes_per_second: Option<u64>,
    pub snapshot: Option<String>,
}
impl AdapterClient {
    pub(super) fn download_view(&self) -> Result<Option<DownloadView>> {
        self.require(self.grants.observe)?;
        #[cfg(all(
            feature = "acquisition",
            any(target_os = "linux", target_os = "macos", windows)
        ))]
        {
            self.client
                .shared
                .require_open()
                .map_err(|e| self.error(e, None))?;
            let Some(row) = self.client.runtime().control().download() else {
                return Ok(None);
            };
            let source = if self.grants.private_details {
                row.source.as_ref().map(|source| DownloadSource {
                    provider: source.provider().into(),
                    repository: source.repository().into(),
                    revision: source.revision().into(),
                })
            } else {
                None
            };
            let path = self.grants.private_details.then_some(row.path).flatten();
            if let Some(source) = &source {
                self.management_text(&source.provider, false)?;
                self.management_text(&source.repository, false)?;
                self.management_text(&source.revision, false)?;
            }
            if let Some(path) = &path {
                self.management_text(path, false)?;
            }
            self.bounded_management(Some(DownloadView {
                reference: DownloadRef {
                    service_id: self.service_id(),
                    id: row.id,
                },
                phase: row.phase,
                status: row.status,
                cancel_requested: row.cancel_requested,
                source,
                selected_files: row.selected_files,
                completed_files: row.completed_files,
                path,
                file_complete: row.file_complete,
                file_bytes: row.file_bytes,
                file_expected_bytes: row.file_expected_bytes,
                file_maximum_bytes: row.file_maximum_bytes,
                total_bytes: row.total_bytes,
                total_expected_bytes: row.total_expected_bytes,
                total_maximum_bytes: row.total_maximum_bytes,
                cached_bytes: row.cached_bytes,
                resumed_bytes: row.resumed_bytes,
                checkpoint_bytes: row.checkpoint_bytes,
                logical_bytes_per_second: row.logical_bytes_per_second,
                snapshot: row.snapshot,
            }))
        }
        #[cfg(not(all(
            feature = "acquisition",
            any(target_os = "linux", target_os = "macos", windows)
        )))]
        {
            Err(self.error(
                crate::Error::Unsupported("download observation is not compiled".into()).into(),
                None,
            ))
        }
    }
    pub(super) fn control_download(
        &self,
        reference: DownloadRef,
        command: DownloadCommand,
    ) -> Result<CommandResult> {
        self.require(self.grants.observe && self.grants.control_download)?;
        if reference.service_id != self.service_id() || reference.id == 0 {
            return Err(
                self.invalid_management("download reference does not belong to this Service")
            );
        }
        #[cfg(all(
            feature = "acquisition",
            any(target_os = "linux", target_os = "macos", windows)
        ))]
        {
            self.client
                .shared
                .require_open()
                .map_err(|e| self.error(e, None))?;
            self.client
                .runtime()
                .control()
                .control_download(reference.id, command)
                .map_err(|error| {
                    let error = if matches!(&error, crate::Error::State(_)) {
                        crate::runtime::text::ServiceError::from_core(
                            409,
                            "download_conflict",
                            error,
                        )
                        .into()
                    } else {
                        error.into()
                    };
                    self.error(error, None)
                })?;
            Ok(CommandResult::DownloadControlled(reference))
        }
        #[cfg(not(all(
            feature = "acquisition",
            any(target_os = "linux", target_os = "macos", windows)
        )))]
        {
            let _ = command;
            Err(self.error(
                crate::Error::Unsupported("download control is not compiled".into()).into(),
                None,
            ))
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Service,
        client::adapter::{Command, Grants, Query, QueryResult},
    };

    #[test]
    fn download_metadata_and_authority_are_portable_and_default_denied() {
        let reference = DownloadRef {
            service_id: u64::MAX,
            id: u64::MAX,
        };
        let value = serde_json::to_value(Command::ControlDownload {
            reference,
            command: DownloadCommand::Pause,
        })
        .unwrap();
        let Command::ControlDownload {
            reference: decoded, ..
        } = serde_json::from_value(value).unwrap()
        else {
            panic!("download command")
        };
        assert_eq!(reference, decoded);
        let mut grants = serde_json::to_value(Grants::default()).unwrap();
        grants.as_object_mut().unwrap().remove("control_download");
        assert!(
            !serde_json::from_value::<Grants>(grants)
                .unwrap()
                .control_download
        );
        let service = Service::embedded_blocking().unwrap();
        let adapter = service.client().restricted(Grants::default());
        assert!(adapter.query(Query::Download {}).is_err());
        assert!(
            adapter
                .command(Command::ControlDownload {
                    reference,
                    command: DownloadCommand::Pause,
                })
                .is_err()
        );
        service.shutdown_blocking().unwrap();
    }

    #[test]
    fn download_view_preserves_full_width_nullable_metadata_without_execution_features() {
        let view = DownloadView {
            reference: DownloadRef {
                service_id: u64::MAX,
                id: 9_007_199_254_740_993,
            },
            phase: DownloadPhase::Transferring,
            status: DownloadStatus::Paused,
            cancel_requested: false,
            source: None,
            selected_files: 2,
            completed_files: 1,
            path: None,
            file_complete: false,
            file_bytes: 9_007_199_254_740_993,
            file_expected_bytes: None,
            file_maximum_bytes: u64::MAX,
            total_bytes: 9_007_199_254_740_993,
            total_expected_bytes: Some(u64::MAX),
            total_maximum_bytes: u64::MAX,
            cached_bytes: 0,
            resumed_bytes: 9_007_199_254_740_992,
            checkpoint_bytes: 9_007_199_254_740_993,
            logical_bytes_per_second: None,
            snapshot: None,
        };
        let original = QueryResult::Download(Some(view.clone()));
        let value = serde_json::to_value(&original).unwrap();
        let QueryResult::Download(Some(decoded)) = serde_json::from_value(value).unwrap() else {
            panic!("download metadata")
        };
        assert_eq!(decoded, view);
        #[cfg(all(
            feature = "native",
            any(target_os = "linux", target_os = "macos", windows)
        ))]
        {
            let encoded = crate::wire::encode(&original).unwrap();
            assert_eq!(encoded["value"]["reference"]["id"], "9007199254740993");
            assert_eq!(
                encoded["value"]["total_maximum_bytes"],
                u64::MAX.to_string()
            );
            assert!(encoded["value"]["file_expected_bytes"].is_null());
            let QueryResult::Download(Some(decoded)) =
                crate::wire::decode_response(encoded).unwrap()
            else {
                panic!("exact download metadata")
            };
            assert_eq!(decoded, view);
        }
    }

    #[cfg(all(
        feature = "acquisition",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    #[test]
    fn download_controls_exact_original_slot_without_management_admission() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let service = Service::embedded_blocking().unwrap();
        let client = service.client();
        let observer = client.restricted(Grants {
            observe: true,
            ..Grants::default()
        });
        let controller = client.restricted(Grants {
            observe: true,
            control_download: true,
            ..Grants::default()
        });
        let cancel = Arc::new(AtomicBool::new(false));
        let control = client.runtime().control();
        let operation = control.begin_download(cancel.clone()).unwrap();
        let QueryResult::Download(Some(view)) = observer.query(Query::Download {}).unwrap() else {
            panic!("download view")
        };
        assert_eq!(view.reference.id, operation.id());
        assert_eq!(view.phase, DownloadPhase::Resolving);
        assert_eq!(view.status, DownloadStatus::Running);
        assert!(view.source.is_none() && view.path.is_none());
        let command = |reference, command| Command::ControlDownload { reference, command };
        assert_eq!(
            observer
                .command(command(view.reference, DownloadCommand::Pause))
                .unwrap_err()
                .status,
            403
        );
        for reference in [
            DownloadRef {
                service_id: view.reference.service_id.wrapping_add(1),
                ..view.reference
            },
            DownloadRef {
                id: 0,
                ..view.reference
            },
            DownloadRef {
                id: view.reference.id + 1,
                ..view.reference
            },
        ] {
            assert!(
                controller
                    .command(command(reference, DownloadCommand::Pause))
                    .is_err()
            );
        }
        assert!(
            matches!(controller.command(command(view.reference, DownloadCommand::Pause)).unwrap(),
            CommandResult::DownloadControlled(reference) if reference == view.reference)
        );
        assert_eq!(
            control.download().unwrap().status,
            DownloadStatus::PauseRequested
        );
        controller
            .command(command(view.reference, DownloadCommand::Resume))
            .unwrap();
        assert_eq!(control.download().unwrap().status, DownloadStatus::Running);
        controller
            .command(command(view.reference, DownloadCommand::Cancel))
            .unwrap();
        assert!(cancel.load(Ordering::Acquire));
        let conflict = controller
            .command(command(view.reference, DownloadCommand::Pause))
            .unwrap_err();
        assert_eq!(conflict.status, 409);
        assert_eq!(&*conflict.code, "download_conflict");
        assert!(conflict.operation.is_none() && conflict.private_detail.is_none());
        drop(operation);
        assert!(control.download().unwrap().status.terminal());
        assert_eq!(
            controller
                .command(command(view.reference, DownloadCommand::Resume))
                .unwrap_err()
                .status,
            409
        );
        let replacement = control
            .begin_download(Arc::new(AtomicBool::new(false)))
            .unwrap();
        assert_ne!(replacement.id(), view.reference.id);
        assert_eq!(
            controller
                .command(command(view.reference, DownloadCommand::Cancel))
                .unwrap_err()
                .status,
            409
        );
        assert!(!replacement.cancel_flag().load(Ordering::Acquire));
        drop(replacement);
        service.shutdown_blocking().unwrap();
        let closed = controller
            .command(command(view.reference, DownloadCommand::Cancel))
            .unwrap_err();
        assert_eq!(closed.status, 503);
        assert_eq!(&*closed.code, "service_closed");
    }
}
