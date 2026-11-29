//! Explicit acquisition over native source, transfer and retained-operation owners.
use super::*;
use crate::{
    acquisition::{self, PullLimits, http::HttpTransport},
    cache::CacheOptions,
    loading::pull::{AcquiredSource, PullPreview, PullRequest},
};
use std::{sync::Arc, time::Duration};

/// Bounds native provider inventory and selected closure, as well as wire paths.
pub const MAX_ACQUISITION_FILES: usize = 64;

/// Fixed trusted host policy; never deserialized from an adapter request.
#[derive(Clone)]
pub struct AcquisitionContext {
    pub cache: CacheOptions,
    pub limits: PullLimits,
    pub memory_bytes: u64,
    pub timeout: Option<Duration>,
    pub transport: Option<Arc<dyn HttpTransport>>,
}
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
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum AcquisitionProvider {
    HuggingFace,
    Github,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum AcquisitionRequest {
    #[cfg(feature = "model-qwen35")]
    Catalog { target: String },
    Files {
        provider: AcquisitionProvider,
        repository: String,
        revision: String,
        paths: Vec<String>,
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
impl AdapterClient {
    /// Fix native cache, limits and transport policy in the trusted embedding host.
    pub fn with_acquisition(mut self, context: AcquisitionContext) -> Self {
        self.acquisition = Some(context);
        self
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
            AcquisitionRequest::Files {
                provider,
                repository,
                revision,
                paths,
                subfolder,
            } => {
                self.management_text(&repository, false)?;
                self.management_text(&revision, false)?;
                if pinned
                    && (revision.len() != 40 || !revision.bytes().all(|b| b.is_ascii_hexdigit()))
                {
                    return Err(self.invalid_management(
                        "pull requires an immutable 40-digit commit revision",
                    ));
                }
                if paths.is_empty() || paths.len() > MAX_ACQUISITION_FILES {
                    return Err(self
                        .invalid_management("acquisition file selection exceeds its count limit"));
                }
                for path in &paths {
                    self.management_text(path, false)?;
                }
                if let Some(folder) = &subfolder {
                    self.management_text(folder, false)?;
                }
                PullRequest::from(acquisition::PullRequest {
                    provider: match provider {
                        AcquisitionProvider::HuggingFace => acquisition::Provider::HuggingFace,
                        AcquisitionProvider::Github => acquisition::Provider::GitHub,
                    },
                    repository,
                    revision,
                    selection: acquisition::Selection::Files { paths, subfolder },
                })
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
