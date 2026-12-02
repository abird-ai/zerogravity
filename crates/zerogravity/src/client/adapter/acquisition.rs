//! Explicit acquisition over native source, transfer and retained-operation owners.
use super::*;
#[cfg(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
use crate::{
    acquisition::{self, PullLimits, http::HttpTransport},
    cache::CacheOptions,
    loading::pull::{AcquiredSource, PullPreview, PullRequest},
};
#[cfg(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
use std::{sync::Arc, time::Duration};

/// Bounds native provider inventory and selected closure, as well as wire paths.
pub const MAX_ACQUISITION_FILES: usize = 64;

/// Fixed trusted host policy; never deserialized from an adapter request.
#[cfg(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
#[derive(Clone)]
pub struct AcquisitionContext {
    pub cache: CacheOptions,
    pub limits: PullLimits,
    pub memory_bytes: u64,
    pub timeout: Option<Duration>,
    pub transport: Option<Arc<dyn HttpTransport>>,
}
#[cfg(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
impl AcquisitionContext {
    pub fn new(cache: CacheOptions) -> Self {
        let limits = PullLimits {
            cache: cache.limits,
            ..PullLimits::default()
        };
        Self {
            cache,
            limits,
            memory_bytes: crate::loading::pull::DEFAULT_MEMORY_BYTES,
            timeout: None,
            transport: None,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum AcquisitionProvider {
    HuggingFace,
    Github,
}
#[cfg(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
impl From<AcquisitionProvider> for acquisition::Provider {
    fn from(provider: AcquisitionProvider) -> Self {
        match provider {
            AcquisitionProvider::HuggingFace => Self::HuggingFace,
            AcquisitionProvider::Github => Self::GitHub,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum AcquisitionRequest {
    Catalog {
        target: String,
    },
    Files {
        provider: AcquisitionProvider,
        repository: String,
        revision: String,
        paths: Vec<String>,
        subfolder: Option<String>,
    },
    /// Explicit GGUF filename tag, not a claim about tensor contents or loadability.
    Quant {
        provider: AcquisitionProvider,
        repository: String,
        revision: String,
        tag: String,
        subfolder: Option<String>,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum AcquisitionPreview {
    UnresolvedOffline,
    Catalog {
        repository: Option<String>,
        revision: String,
        snapshot: String,
        total_bytes: u64,
    },
    Resolved {
        revision: String,
        total_bytes: Option<u64>,
        maximum_bytes: u64,
        file_count: usize,
        files: Option<Vec<String>>,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct AcquisitionView {
    pub snapshot: String,
    pub selector: String,
    pub provider: Option<String>,
    pub repository: Option<String>,
    pub revision: String,
    pub total_bytes: u64,
    pub files: usize,
}
#[cfg(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
impl AdapterClient {
    /// Fix native cache, limits and transport policy in the trusted embedding host.
    pub fn with_acquisition(mut self, context: AcquisitionContext) -> Self {
        self.acquisition = Some(context);
        self
    }
    fn check_acquisition_source(
        &self,
        repository: &str,
        revision: &str,
        subfolder: Option<&str>,
        pinned: bool,
    ) -> Result<()> {
        self.management_text(repository, false)?;
        self.management_text(revision, false)?;
        if pinned && (revision.len() != 40 || !revision.bytes().all(|b| b.is_ascii_hexdigit())) {
            return Err(
                self.invalid_management("pull requires an immutable 40-digit commit revision")
            );
        }
        if let Some(folder) = subfolder {
            self.management_text(folder, false)?;
        }
        Ok(())
    }
    fn acquisition_request(
        &self,
        request: AcquisitionRequest,
        pinned: bool,
    ) -> Result<PullRequest> {
        // Bound the aggregate before cloning it into native retained work.
        self.bounded_management(&request)?;
        let context = self
            .acquisition
            .as_ref()
            .ok_or_else(|| self.invalid_management("host has not configured acquisition policy"))?;
        let mut request = match request {
            #[cfg(feature = "model-qwen35")]
            AcquisitionRequest::Catalog { target } => {
                self.management_text(&target, false)?;
                PullRequest::catalog(target).map_err(|e| self.error(e.into(), None))?
            }
            #[cfg(not(feature = "model-qwen35"))]
            AcquisitionRequest::Catalog { .. } => {
                return Err(self.error(
                    ServiceError::new(
                        400,
                        "catalog_acquisition_not_compiled",
                        "catalog acquisition is not compiled on this host",
                    )
                    .into(),
                    None,
                ));
            }
            AcquisitionRequest::Files {
                provider,
                repository,
                revision,
                paths,
                subfolder,
            } => {
                self.check_acquisition_source(
                    &repository,
                    &revision,
                    subfolder.as_deref(),
                    pinned,
                )?;
                if paths.is_empty() || paths.len() > MAX_ACQUISITION_FILES {
                    return Err(self
                        .invalid_management("acquisition file selection exceeds its count limit"));
                }
                for path in &paths {
                    self.management_text(path, false)?;
                }
                PullRequest::from(acquisition::PullRequest {
                    provider: provider.into(),
                    repository,
                    revision,
                    selection: acquisition::Selection::Files { paths, subfolder },
                })
            }
            AcquisitionRequest::Quant {
                provider,
                repository,
                revision,
                tag,
                subfolder,
            } => {
                self.check_acquisition_source(
                    &repository,
                    &revision,
                    subfolder.as_deref(),
                    pinned,
                )?;
                let quant = acquisition::CandidateRequest::new(
                    provider.into(),
                    &repository,
                    &revision,
                    subfolder.as_deref(),
                )
                .and_then(|source| acquisition::GgufQuantRequest::new(source, &tag))
                .map_err(|error| self.error(error.into(), None))?;
                PullRequest::new(crate::loading::pull::Selection::Quant(quant))
            }
        };
        let mut limits = context.limits;
        limits.cache.max_files = limits.cache.max_files.min(MAX_ACQUISITION_FILES);
        limits.cache.max_snapshot_bytes = limits
            .cache
            .max_snapshot_bytes
            .min(context.cache.disk_limit_bytes);
        limits.cache.max_file_bytes = limits
            .cache
            .max_file_bytes
            .min(limits.cache.max_snapshot_bytes);
        limits.validate().map_err(|e| self.error(e.into(), None))?;
        request.limits = limits;
        request.cache = Some(context.cache.clone());
        request.memory_bytes = context.memory_bytes;
        request.timeout = context.timeout;
        request.transport = context.transport.clone();
        Ok(request)
    }
    pub(super) fn preview_acquisition(
        &self,
        request: AcquisitionRequest,
        offline: bool,
    ) -> Result<CommandResult> {
        self.require(self.grants.preview_acquisition && (offline || self.grants.online_sources))?;
        let mut request = self.acquisition_request(request, false)?;
        request.offline = offline;
        self.accept_task_operation(self.client.preview_pull(request))
    }
    pub(super) fn acquire(
        &self,
        request: AcquisitionRequest,
        consent: bool,
    ) -> Result<CommandResult> {
        self.require(self.grants.acquire)?;
        if !consent {
            return Err(self.invalid_management("acquisition requires explicit consent"));
        }
        let request = self.acquisition_request(request, true)?;
        self.accept_task_operation(self.client.pull(request).start())
    }
    pub(super) fn load_acquired(&self, observed: OperationId) -> Result<CommandResult> {
        self.require(self.grants.acquire && self.grants.manage_models)?;
        let snapshot = self.require_task_operation(observed)?;
        if snapshot.kind != OperationKind::Pull {
            return Err(self.invalid_management("load requires an original acquisition operation"));
        }
        let value = self.observed_value(observed)?;
        let RetainedValue::Pulled(source) = value.as_ref() else {
            return Err(self.invalid_management("load requires a retained acquired source"));
        };
        self.accept_task_operation(self.client.load(source.as_ref().clone()).start())
    }
    pub(super) fn acquisition_preview(&self, preview: &PullPreview) -> Result<AcquisitionPreview> {
        let preview = match preview {
            PullPreview::UnresolvedOffline => AcquisitionPreview::UnresolvedOffline,
            PullPreview::Catalog {
                repository,
                revision,
                snapshot,
                total_bytes,
            } => AcquisitionPreview::Catalog {
                repository: self.grants.private_details.then(|| repository.clone()),
                revision: revision.clone(),
                snapshot: snapshot.clone(),
                total_bytes: *total_bytes,
            },
            PullPreview::Resolved {
                revision,
                total_bytes,
                maximum_bytes,
                files,
            } => {
                if files.len() > MAX_ACQUISITION_FILES {
                    return Err(
                        self.invalid_management("acquisition preview exceeds its file limit")
                    );
                }
                AcquisitionPreview::Resolved {
                    revision: revision.clone(),
                    total_bytes: *total_bytes,
                    maximum_bytes: *maximum_bytes,
                    file_count: files.len(),
                    files: self.grants.private_details.then(|| files.clone()),
                }
            }
        };
        self.bounded_management(preview)
    }
    pub(super) fn acquisition_view(&self, acquired: &AcquiredSource) -> Result<AcquisitionView> {
        let manifest = acquired.receipt().manifest();
        if manifest.entries().len() > MAX_ACQUISITION_FILES {
            return Err(self.invalid_management("acquisition result exceeds its file limit"));
        }
        self.bounded_management(AcquisitionView {
            snapshot: acquired.snapshot().into(),
            selector: acquired.selector(),
            provider: self
                .grants
                .private_details
                .then(|| manifest.source().provider().into()),
            repository: self
                .grants
                .private_details
                .then(|| manifest.source().repository().into()),
            revision: manifest.source().revision().into(),
            total_bytes: manifest.total_bytes(),
            files: manifest.entries().len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn catalog() -> AcquisitionRequest {
        AcquisitionRequest::Catalog {
            target: "qwen35/0.8b".into(),
        }
    }

    #[test]
    fn portable_quant_tag_checks_filename_syntax_only() {
        for tag in ["q4_K_M", "Future_9", &"A".repeat(32)] {
            assert!(valid_quant_tag(tag));
        }
        for tag in [
            "",
            "9Q",
            "_Q",
            " Q4",
            "Q*",
            "Q-4",
            "Q/4",
            "Ｑ4",
            &"A".repeat(33),
        ] {
            assert!(!valid_quant_tag(tag));
        }
    }

    #[test]
    fn acquisition_commands_require_independent_grants_before_admission() {
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let preview = ManagementCommand::PreviewPull {
            request: catalog(),
            offline: true,
        };
        let online = ManagementCommand::PreviewPull {
            request: catalog(),
            offline: false,
        };
        let pull = ManagementCommand::Pull {
            request: catalog(),
            consent: true,
        };
        let grants = Grants {
            observe: true,
            preview_acquisition: true,
            ..Default::default()
        };
        assert!(preview.is_allowed(grants));
        assert!(!online.is_allowed(grants));
        assert!(!pull.is_allowed(grants));
        assert!(online.is_allowed(Grants {
            online_sources: true,
            ..grants
        }));
        assert!(pull.is_allowed(Grants {
            acquire: true,
            ..Default::default()
        }));
        let denied = client.restricted(Grants::default());
        for command in [preview.clone(), pull.clone()] {
            let error = denied.command(Command::Management { command }).unwrap_err();
            assert_eq!(error.status, 403);
            assert!(error.operation.is_none());
        }
        let adapter = client.restricted(Grants {
            acquire: true,
            manage_models: true,
            ..grants
        });
        for command in [preview, pull] {
            let error = adapter
                .command(Command::Management { command })
                .unwrap_err();
            assert!(error.operation.is_none());
            #[cfg(not(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            )))]
            assert_eq!(error.code.as_ref(), "acquisition_not_compiled");
        }
        let QueryResult::Capabilities(caps) = adapter.query(Query::Capabilities).unwrap() else {
            panic!("capabilities")
        };
        assert!(!caps.acquisition_quant);
        #[cfg(all(
            feature = "native",
            any(target_os = "linux", target_os = "macos", windows)
        ))]
        {
            let mut legacy = crate::wire::encode(&caps).unwrap();
            legacy.as_object_mut().unwrap().remove("acquisition_quant");
            assert!(
                !crate::wire::decode_response::<Capabilities>(legacy)
                    .unwrap()
                    .acquisition_quant
            );
        }
        assert!(
            !caps
                .management_commands
                .iter()
                .any(|kind| matches!(kind.as_str(), "preview_pull" | "pull"))
        );
        assert_eq!(
            caps.management_commands
                .iter()
                .any(|kind| kind == "load_acquired"),
            cfg!(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))
        );
        #[cfg(all(
            feature = "acquisition",
            any(target_os = "linux", target_os = "macos", windows)
        ))]
        {
            let configured = adapter
                .clone()
                .with_acquisition(AcquisitionContext::new(CacheOptions::new(None, 1024)));
            let QueryResult::Capabilities(caps) = configured.query(Query::Capabilities).unwrap()
            else {
                panic!("capabilities")
            };
            assert!(caps.acquisition_quant);
            for command in ["preview_pull", "pull", "load_acquired"] {
                assert!(caps.management_commands.iter().any(|kind| kind == command));
            }
            for (preview_acquisition, acquire) in [(false, false), (true, false), (false, true)] {
                let adapter = client
                    .restricted(Grants {
                        preview_acquisition,
                        acquire,
                        ..Grants::default()
                    })
                    .with_acquisition(AcquisitionContext::new(CacheOptions::new(None, 1024)));
                let QueryResult::Capabilities(caps) = adapter.query(Query::Capabilities).unwrap()
                else {
                    panic!("capabilities")
                };
                assert_eq!(caps.acquisition_quant, preview_acquisition || acquire);
            }
        }
        assert!(
            client
                .operations()
                .list(None, 64)
                .unwrap()
                .entries
                .is_empty()
        );
        service.shutdown_blocking().unwrap();
    }

    #[cfg(all(
        feature = "native",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    #[test]
    fn acquisition_wire_is_portable_and_preserves_exact_sizes_and_selection() {
        let files = AcquisitionRequest::Files {
            provider: AcquisitionProvider::Github,
            repository: "owner/repository".into(),
            revision: "a".repeat(40),
            paths: vec!["LICENSE".into()],
            subfolder: Some("assets".into()),
        };
        let quant = AcquisitionRequest::Quant {
            provider: AcquisitionProvider::Github,
            repository: "owner/repository".into(),
            revision: "b".repeat(40),
            tag: "q4_K_M".into(),
            subfolder: None,
        };
        for request in [catalog(), files, quant] {
            for command in [
                ManagementCommand::PreviewPull {
                    request: request.clone(),
                    offline: true,
                },
                ManagementCommand::Pull {
                    request,
                    consent: true,
                },
            ] {
                let command = Command::Management { command };
                let encoded = crate::wire::request_command(&command).unwrap();
                let decoded =
                    crate::wire::decode_command(encoded.as_object().unwrap().clone()).unwrap();
                assert_eq!(
                    serde_json::to_value(decoded).unwrap(),
                    serde_json::to_value(command).unwrap()
                );
            }
        }
        for outcome in [
            ManagementOutcome::PullPreview(AcquisitionPreview::Resolved {
                revision: "a".repeat(40),
                total_bytes: Some(u64::MAX),
                maximum_bytes: u64::MAX,
                file_count: 1,
                files: None,
            }),
            ManagementOutcome::Acquired(AcquisitionView {
                snapshot: "b".repeat(64),
                selector: format!("sha256:{}", "b".repeat(64)),
                provider: None,
                repository: None,
                revision: "a".repeat(40),
                total_bytes: u64::MAX,
                files: 1,
            }),
        ] {
            let encoded = crate::wire::encode(&outcome).unwrap();
            assert_eq!(encoded["value"]["total_bytes"], u64::MAX.to_string());
            let decoded: ManagementOutcome = crate::wire::decode_response(encoded).unwrap();
            assert_eq!(
                serde_json::to_value(decoded).unwrap(),
                serde_json::to_value(outcome).unwrap()
            );
        }
        assert!(
            serde_json::from_value::<AcquisitionRequest>(serde_json::json!({
                "kind":"catalog", "target":"qwen35/0.8b", "cache_root":"/tmp"
            }))
            .is_err()
        );
    }
}
