//! Owned explicit acquisition over the original hub, transfer and publication owners.
use crate::{
    Error, Result, Runtime,
    acquisition::{
        self, Provider, PullLimits,
        http::{HttpOptions, HttpTransport, HttpsClient},
    },
    artifacts::{HubSelection, PullMode, transfer_admission},
    cache::{CacheMetadata, CacheOptions, CacheStore, CommitOutcome},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

pub const DEFAULT_DISK_BYTES: u64 = 16 * 1024 * 1024 * 1024;
pub const DEFAULT_MEMORY_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Debug, PartialEq, Eq)]
pub enum Selection {
    Files(acquisition::PullRequest),
    Quant(acquisition::GgufQuantRequest),
    Filters(acquisition::filters::FilterRequest),
    #[cfg(feature = "model-qwen35")]
    Catalog(String),
}

/// A cold explicit transfer request. Credentials remain in the native HTTP
/// transport; cache defaults retain any existing disk policy.
pub struct PullRequest {
    pub selection: Selection,
    pub limits: PullLimits,
    pub reference: Option<String>,
    pub native: Option<acquisition::xet::XetOptions>,
    pub cache: Option<CacheOptions>,
    pub memory_bytes: u64,
    pub timeout: Option<Duration>,
    pub offline: bool,
    /// Trusted native transport; protocol requests cannot select endpoints or credentials.
    pub transport: Option<Arc<dyn HttpTransport>>,
}

/// Metadata-only preview; no credentials, signed URLs, cache leases or transfer authority.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PullPreview {
    UnresolvedOffline,
    Catalog {
        repository: String,
        revision: String,
        snapshot: String,
        total_bytes: u64,
    },
    Resolved {
        revision: String,
        total_bytes: Option<u64>,
        maximum_bytes: u64,
        files: Vec<String>,
    },
}
impl PullPreview {
    pub(crate) fn accounted_bytes(&self) -> usize {
        std::mem::size_of::<Self>().saturating_add(match self {
            Self::UnresolvedOffline => 0,
            Self::Catalog {
                repository,
                revision,
                snapshot,
                ..
            } => repository
                .capacity()
                .saturating_add(revision.capacity())
                .saturating_add(snapshot.capacity()),
            Self::Resolved {
                revision, files, ..
            } => revision
                .capacity()
                .saturating_add(
                    files
                        .capacity()
                        .saturating_mul(std::mem::size_of::<String>()),
                )
                .saturating_add(files.iter().map(String::capacity).sum::<usize>()),
        })
    }
}

#[derive(Clone, Debug)]
pub struct AcquiredSource {
    snapshot: String,
    receipt: Arc<acquisition::PullReceipt>,
    cache: CacheOptions,
}
impl AcquiredSource {
    pub fn snapshot(&self) -> &str {
        &self.snapshot
    }
    pub fn selector(&self) -> String {
        format!("sha256:{}", self.snapshot)
    }
    pub fn cache_options(&self) -> &CacheOptions {
        &self.cache
    }
    pub fn receipt(&self) -> &acquisition::PullReceipt {
        &self.receipt
    }
    pub fn shared_receipt(&self) -> Arc<acquisition::PullReceipt> {
        Arc::clone(&self.receipt)
    }
    /// Preserve the original receipt when this acquisition result is shared.
    pub fn into_receipt(self) -> Arc<acquisition::PullReceipt> {
        self.receipt
    }
    /// Retained native metadata payload, independent of model weight bytes.
    pub(crate) fn accounted_bytes(&self) -> usize {
        let manifest = self.receipt.manifest();
        let source = manifest.source();
        let mut bytes = std::mem::size_of::<Self>()
            .saturating_add(std::mem::size_of::<acquisition::PullReceipt>())
            .saturating_add(self.snapshot.len())
            .saturating_add(
                self.cache
                    .root
                    .as_ref()
                    .map_or(0, |root| root.as_os_str().len()),
            )
            .saturating_add(source.provider().len())
            .saturating_add(source.repository().len())
            .saturating_add(source.revision().len());
        for entry in manifest.entries() {
            bytes = bytes
                .saturating_add(std::mem::size_of_val(entry))
                .saturating_add(entry.path().len())
                .saturating_add(entry.digest().len());
        }
        for file in self.receipt.files() {
            bytes = bytes
                .saturating_add(std::mem::size_of_val(file))
                .saturating_add(file.path().len())
                .saturating_add(file.digest().len())
                .saturating_add(file.identity().len());
        }
        let snapshot = match self.receipt.outcome() {
            CommitOutcome::Durable(snapshot)
            | CommitOutcome::DurabilityUnknown { snapshot, .. } => snapshot,
        };
        bytes = bytes
            .saturating_add(snapshot.digest().len())
            .saturating_add(snapshot.reference().map_or(0, str::len))
            .saturating_add(snapshot.by_name_warning().map_or(0, str::len));
        for name in snapshot.by_name() {
            bytes = bytes
                .saturating_add(std::mem::size_of_val(name))
                .saturating_add(name.len());
        }
        bytes
    }
}

impl PullRequest {
    pub fn new(selection: Selection) -> Self {
        Self {
            selection,
            limits: PullLimits::default(),
            reference: None,
            native: None,
            cache: None,
            memory_bytes: DEFAULT_MEMORY_BYTES,
            timeout: None,
            offline: false,
            transport: None,
        }
    }

    /// Recognized exact catalog recipes only. Other providers require explicit
    /// files, quantization or filter selection through `new`.
    pub fn catalog(target: impl Into<String>) -> Result<Self> {
        let target = target.into();
        let target = target.strip_prefix("catalog:").unwrap_or(&target);
        #[cfg(feature = "model-qwen35")]
        {
            let recipe = crate::models::QwenPullRecipe::for_target(target)?;
            let mut request = Self::new(Selection::Catalog(target.to_owned()));
            request.limits.cache.max_snapshot_bytes = recipe.bytes();
            Ok(request)
        }
        #[cfg(not(feature = "model-qwen35"))]
        {
            let _ = target;
            Err(Error::Unsupported(
                "catalog acquisition recipe is not compiled".into(),
            ))
        }
    }

    /// Resolve only provider metadata through the original inspect plan validation.
    /// Offline returns an explicit unresolved observation; exact recipes remain inspectable.
    pub fn preview(&self, runtime: &Runtime, cancel: &Arc<AtomicBool>) -> Result<PullPreview> {
        runtime.engine.require_open()?;
        if cancel.load(Ordering::Acquire) {
            return Err(Error::State("acquisition preview canceled".into()));
        }
        self.limits.validate()?;
        if self.memory_bytes == 0 {
            return Err(Error::Limit(
                "acquisition transfer memory must be nonzero".into(),
            ));
        }
        #[cfg(feature = "model-qwen35")]
        if let Selection::Catalog(target) = &self.selection {
            if self.native.is_some() || self.reference.is_some() {
                return Err(Error::Unsupported(
                    "exact catalog acquisition does not accept native or reference overrides"
                        .into(),
                ));
            }
            let recipe = crate::models::QwenPullRecipe::for_target(target)?;
            recipe.request().validate(&self.limits)?;
            if recipe.bytes() > self.limits.cache.max_snapshot_bytes {
                return Err(Error::Limit(
                    "approved source exceeds caller snapshot bound".into(),
                ));
            }
            return Ok(PullPreview::Catalog {
                repository: recipe.repository().into(),
                revision: recipe.revision().into(),
                snapshot: recipe.snapshot().into(),
                total_bytes: recipe.bytes(),
            });
        }
        let selection = match &self.selection {
            Selection::Files(request) => HubSelection::Files(request),
            Selection::Quant(request) => HubSelection::Quant(request),
            Selection::Filters(request) => HubSelection::Filters(request),
            #[cfg(feature = "model-qwen35")]
            Selection::Catalog(_) => unreachable!(),
        };
        refuse_payload_hold(selection)?;
        let hub = runtime.artifacts().hub(
            selection,
            self.limits,
            self.reference.clone(),
            self.native.clone(),
        )?;
        if self.offline {
            return Ok(PullPreview::UnresolvedOffline);
        }
        let client = self.hub_client(
            selection.provider(),
            self.timeout.or(Some(Duration::from_secs(20))),
        )?;
        let admission = transfer_admission(self.memory_bytes)?;
        let prepared = hub.resolve(&client, &admission, cancel, PullMode::Inspect)?;
        let plan = prepared.plan();
        Ok(PullPreview::Resolved {
            revision: plan.source().revision().into(),
            total_bytes: plan.total_bytes(),
            maximum_bytes: plan.maximum_bytes(),
            files: plan
                .files()
                .iter()
                .map(|file| file.path().to_owned())
                .collect(),
        })
    }

    pub fn execute(&self, runtime: &Runtime, cancel: &Arc<AtomicBool>) -> Result<AcquiredSource> {
        self.execute_with_progress(runtime, cancel, &mut |_| {})
    }

    pub fn execute_with_progress(
        &self,
        runtime: &Runtime,
        cancel: &Arc<AtomicBool>,
        progress: &mut impl FnMut(&acquisition::PullProgress<'_>),
    ) -> Result<AcquiredSource> {
        runtime.engine.require_open()?;
        if self.offline {
            return Err(Error::Unsupported(
                "Offline mode prohibits acquisition".into(),
            ));
        }
        if cancel.load(Ordering::Acquire) {
            return Err(Error::State("acquisition canceled".into()));
        }
        self.limits.validate()?;
        if self.memory_bytes == 0 {
            return Err(Error::Limit(
                "acquisition transfer memory must be nonzero".into(),
            ));
        }
        let cache = self.cache_options()?;
        let acquired_cache = cache.clone();
        let control = runtime.control();
        let receipt = match &self.selection {
            #[cfg(feature = "model-qwen35")]
            Selection::Catalog(target) => {
                if self.native.is_some() || self.reference.is_some() {
                    return Err(Error::Unsupported(
                        "exact catalog acquisition does not accept native or reference overrides"
                            .into(),
                    ));
                }
                let recipe = crate::models::QwenPullRecipe::for_target(target)?;
                if recipe.bytes() > cache.disk_limit_bytes {
                    return Err(Error::Limit("approved source exceeds existing cache disk policy; acquire explicitly with sufficient disk limit".into()));
                }
                let request = recipe.request();
                let filtered = recipe.filter_request()?;
                let selection = filtered
                    .as_ref()
                    .map_or(HubSelection::Files(&request), HubSelection::Filters);
                let limits = self.limits;
                if recipe.bytes() > limits.cache.max_snapshot_bytes {
                    return Err(Error::Limit(
                        "approved source exceeds caller snapshot bound".into(),
                    ));
                }
                let hub = runtime.artifacts().hub(selection, limits, None, None)?;
                let client = self.hub_client(Provider::HuggingFace, self.timeout)?;
                let admission = transfer_admission(self.memory_bytes)?;
                let operation = control
                    .begin_download(cancel.clone())?
                    .expect_snapshot(recipe.snapshot())?;
                let prepared = match hub
                    .resolve(&client, &admission, cancel, PullMode::Transfer)
                    .and_then(|prepared| {
                        recipe.validate_plan(prepared.plan())?;
                        Ok(prepared)
                    }) {
                    Ok(prepared) => prepared,
                    Err(error) => {
                        operation.fail(&error);
                        return Err(error);
                    }
                };
                let store = match CacheStore::open(cache) {
                    Ok(store) => store,
                    Err(error) => {
                        operation.fail(&error);
                        return Err(error);
                    }
                };
                operation.execute_plan(
                    &store,
                    prepared.plan(),
                    &client,
                    &admission,
                    None,
                    progress,
                )?
            }
            selection => {
                let selection = match selection {
                    Selection::Files(request) => HubSelection::Files(request),
                    Selection::Quant(request) => HubSelection::Quant(request),
                    Selection::Filters(request) => HubSelection::Filters(request),
                    #[cfg(feature = "model-qwen35")]
                    Selection::Catalog(_) => unreachable!(),
                };
                refuse_payload_hold(selection)?;
                let hub = runtime.artifacts().hub(
                    selection,
                    self.limits,
                    self.reference.clone(),
                    self.native.clone(),
                )?;
                let client = self.hub_client(selection.provider(), self.timeout)?;
                let admission = transfer_admission(self.memory_bytes)?;
                let operation = control.begin_download(cancel.clone())?;
                let prepared = match hub.resolve(&client, &admission, cancel, PullMode::Transfer) {
                    Ok(prepared) => prepared,
                    Err(error) => {
                        operation.fail(&error);
                        return Err(error);
                    }
                };
                let mut cache = cache;
                cache.limits = self.limits.cache;
                let store = match CacheStore::open(cache) {
                    Ok(store) => store,
                    Err(error) => {
                        operation.fail(&error);
                        return Err(error);
                    }
                };
                operation.execute_prepared(&prepared, &store, &client, &admission, progress)?
            }
        };
        let snapshot = match receipt.outcome() {
            CommitOutcome::Durable(snapshot) => snapshot.digest().to_owned(),
            CommitOutcome::DurabilityUnknown { .. } => {
                return Err(Error::State(
                    "Cache publication durability unknown; inspect before retrying".into(),
                ));
            }
        };
        Ok(AcquiredSource {
            snapshot,
            receipt: Arc::new(receipt),
            cache: acquired_cache,
        })
    }

    fn hub_client(&self, provider: Provider, timeout: Option<Duration>) -> Result<SharedTransport> {
        Ok(SharedTransport(match &self.transport {
            Some(transport) => Arc::clone(transport),
            None => Arc::new(hub_client(provider, timeout)?),
        }))
    }

    fn cache_options(&self) -> Result<CacheOptions> {
        if let Some(cache) = &self.cache {
            let mut cache = cache.clone();
            cache.root = Some(crate::cache::paths::resolve_root(
                cache.root.as_deref(),
                std::env::var_os("XDG_CACHE_HOME").as_deref(),
                std::env::var_os("HOME").as_deref(),
            )?);
            return Ok(cache);
        }
        let root = crate::cache::paths::resolve_root(
            None,
            std::env::var_os("XDG_CACHE_HOME").as_deref(),
            std::env::var_os("HOME").as_deref(),
        )?;
        let disk = match CacheMetadata::open(&root) {
            Ok(metadata) => metadata.disk_limit_bytes()?,
            Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
                DEFAULT_DISK_BYTES
            }
            Err(error) => return Err(error),
        };
        Ok(CacheOptions::new(Some(root), disk))
    }
}

impl From<acquisition::PullRequest> for PullRequest {
    fn from(request: acquisition::PullRequest) -> Self {
        Self::new(Selection::Files(request))
    }
}
impl TryFrom<&str> for PullRequest {
    type Error = Error;
    fn try_from(target: &str) -> Result<Self> {
        Self::catalog(target)
    }
}
impl TryFrom<String> for PullRequest {
    type Error = Error;
    fn try_from(target: String) -> Result<Self> {
        Self::catalog(target)
    }
}

struct SharedTransport(Arc<dyn HttpTransport>);
impl HttpTransport for SharedTransport {
    fn get(
        &self,
        request: &acquisition::http::HttpRequest,
        cancel: &AtomicBool,
    ) -> Result<acquisition::http::HttpResponse> {
        self.0.get(request, cancel)
    }
    fn get_target(
        &self,
        request: &acquisition::http::HttpRequest,
        target: &acquisition::http::HttpTarget,
        cancel: &AtomicBool,
    ) -> Result<acquisition::http::HttpResponse> {
        self.0.get_target(request, target, cancel)
    }
    fn head_target(
        &self,
        request: &acquisition::http::HttpRequest,
        target: &acquisition::http::HttpTarget,
        cancel: &AtomicBool,
    ) -> Result<acquisition::http::HttpResponse> {
        self.0.head_target(request, target, cancel)
    }
    fn get_without_redirects(
        &self,
        request: &acquisition::http::HttpRequest,
        cancel: &AtomicBool,
    ) -> Result<acquisition::http::HttpResponse> {
        self.0.get_without_redirects(request, cancel)
    }
    fn head(
        &self,
        request: &acquisition::http::HttpRequest,
        cancel: &AtomicBool,
    ) -> Result<acquisition::http::HttpResponse> {
        self.0.head(request, cancel)
    }
}

fn hub_client(provider: Provider, timeout: Option<Duration>) -> Result<HttpsClient> {
    let (origin, token) = match provider {
        Provider::HuggingFace => ("https://huggingface.co", "HF_TOKEN"),
        Provider::GitHub => ("https://api.github.com", "GITHUB_TOKEN"),
    };
    let mut options = HttpOptions::default();
    if let Some(timeout) = timeout {
        options.total_timeout = timeout;
    }
    let mut client = HttpsClient::from_env(origin, provider.label(), Some(token), options)?;
    if provider == Provider::GitHub {
        client = client.with_credential_origin("https://raw.githubusercontent.com")?;
    }
    Ok(client)
}

fn refuse_payload_hold(selection: HubSelection<'_>) -> Result<()> {
    let repository = match selection {
        HubSelection::Files(request) => request.repository.as_str(),
        HubSelection::Quant(request) => request.source().repository(),
        HubSelection::Filters(request) => request.source().repository(),
    };
    if selection.provider() == Provider::HuggingFace
        && crate::targets::MODEL_TARGETS.iter().any(|target| {
            target.payload_hold
                && target
                    .repository
                    .is_some_and(|held| held.eq_ignore_ascii_case(repository))
        })
    {
        return Err(Error::Unsupported(
            "Repository is on an explicit model payload hold".into(),
        ));
    }
    Ok(())
}

#[cfg(all(test, feature = "model-qwen35"))]
#[path = "qwen08_tests.rs"]
mod qwen08_tests;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn offline_and_pre_cancelled_pulls_do_not_open_a_download_operation() {
        let runtime = Runtime::builder().build().unwrap();
        let mut pull = PullRequest::from(acquisition::PullRequest {
            provider: Provider::HuggingFace,
            repository: "org/model".into(),
            revision: "a".repeat(40),
            selection: acquisition::Selection::Files {
                paths: vec!["model.gguf".into()],
                subfolder: None,
            },
        });
        pull.offline = true;
        assert_eq!(
            pull.preview(&runtime, &Arc::new(AtomicBool::new(false)))
                .unwrap(),
            PullPreview::UnresolvedOffline
        );
        assert!(
            pull.preview(&runtime, &Arc::new(AtomicBool::new(true)))
                .is_err()
        );
        assert!(
            pull.execute(&runtime, &Arc::new(AtomicBool::new(false)))
                .is_err()
        );
        pull.offline = false;
        assert!(
            pull.execute(&runtime, &Arc::new(AtomicBool::new(true)))
                .is_err()
        );
        assert!(runtime.control().download().is_none());
        runtime.shutdown().unwrap();
    }
}
