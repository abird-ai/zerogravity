//! Exact cold source selection; no credentials, download or execution admission.
use crate::{Error, Result, run_policy::SourceSelector};

fn bad(message: impl Into<String>) -> Error {
    Error::Malformed(message.into())
}

/// Cold unresolved catalog source. No credentials, transfer admission or
/// cache initialization occurs until every serving route has been checked.
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub struct MissingSource {
    pub target: String,
    pub root: std::path::PathBuf,
    pub disk: Option<u64>,
}
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
impl MissingSource {
    #[cfg(all(feature = "model-qwen35", feature = "text"))]
    // A missing source acquires the preferred native manifest, not a recreated
    // legacy manifest. Existing legacy snapshots are resolved before this path.
    pub fn expected_snapshot(&self) -> Result<&'static str> {
        #[cfg(feature = "model-qwen35")]
        if let Some(digest) = crate::models::qwen_source_snapshot(&self.target) {
            return Ok(digest);
        }
        Err(self.not_cached())
    }

    pub fn not_cached(&self) -> Error {
        let name = &self.target;
        Error::Unsupported(format!(
            "model {name} is not cached; use model list or explicit model pull{}",
            if crate::targets::find(name).is_some() {
                "; --pull requires a supported exact catalog recipe"
            } else {
                ""
            }
        ))
    }
}

#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub enum Selection {
    Local,
    Cached(crate::cache::SnapshotMetadata),
    Missing(MissingSource),
}

#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub fn select_model(model: &mut crate::pipeline::ModelInstance) -> Result<Selection> {
    select_model_in(model, None)
}

/// Select within an explicit host cache namespace when supplied.
pub fn select_model_in(
    model: &mut crate::pipeline::ModelInstance,
    cache_root: Option<&std::path::Path>,
) -> Result<Selection> {
    use crate::cache::{CacheMetadata, paths};
    let Some(source) = model.source.as_deref() else {
        return Ok(Selection::Local);
    };
    let selector = SourceSelector::parse(source)?;
    if matches!(selector, SourceSelector::Local(_)) {
        return Ok(Selection::Local);
    }
    match &selector {
        SourceSelector::HuggingFace(value) => {
            crate::cache::provenance::ProviderLocator::parse("huggingface", value)?;
        }
        SourceSelector::GitHub(value) => {
            crate::cache::provenance::ProviderLocator::parse("github", value)?;
        }
        SourceSelector::Http(url) => {
            #[cfg(feature = "acquisition")]
            crate::acquisition::object::HttpsObjectSpec::validate_cached_locator(url)?;
            #[cfg(not(feature = "acquisition"))]
            {
                let _ = url;
                return Err(Error::Unsupported(
                    "HTTP source form requires compiled acquisition contract parser; no request is performed".into(),
                ));
            }
        }
        _ => {}
    }
    let root = paths::process_root(cache_root)?;
    let metadata = match CacheMetadata::open(&root) {
        Ok(metadata) => Some(metadata),
        Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };
    let selected = if let SourceSelector::Name(name) = &selector {
        let selected = metadata
            .as_ref()
            .map(|metadata| {
                crate::models::find_named_cached(metadata, name, model.snapshot.as_deref())
            })
            .transpose()?
            .flatten();
        if let Some(selected) = selected {
            selected
        } else {
            if model.snapshot.is_some() {
                return Err(Error::Unsupported(
                    "explicitly pinned model is not cached; acquire its exact snapshot separately"
                        .into(),
                ));
            }
            if !model.target.is_empty() && model.target != *name {
                return Err(bad(
                    "declared model target differs from requested missing catalog name",
                ));
            }
            return Ok(Selection::Missing(MissingSource {
                target: name.clone(),
                root,
                disk: metadata
                    .as_ref()
                    .map(CacheMetadata::disk_limit_bytes)
                    .transpose()?,
            }));
        }
    } else if matches!(
        selector,
        SourceSelector::HuggingFace(_) | SourceSelector::GitHub(_)
    ) && model.snapshot.is_none()
    {
        let selected = metadata
            .as_ref()
            .map(|metadata| metadata.provider_optional(&selector))
            .transpose()?
            .flatten();
        if let Some(selected) = selected {
            selected
        } else {
            #[cfg(feature = "model-qwen35")]
            if let SourceSelector::HuggingFace(locator) = &selector
                && let Some(target) = crate::models::qwen_target_for_locator(locator)?
            {
                if !model.target.is_empty() && model.target != target {
                    return Err(bad(
                        "declared model target differs from requested exact catalog source",
                    ));
                }
                return Ok(Selection::Missing(MissingSource {
                    target: target.into(),
                    root,
                    disk: metadata
                        .as_ref()
                        .map(CacheMetadata::disk_limit_bytes)
                        .transpose()?,
                }));
            }
            return Err(Error::Unsupported("provider source is not acquired; use models/pull then an explicit --snapshot or catalog reference".into()));
        }
    } else {
        let metadata = metadata.ok_or_else(|| {
            Error::Unsupported(
                "model source is not cached; use model pull with explicit source selection".into(),
            )
        })?;
        crate::models::select_cached(&metadata, &selector, model.snapshot.as_deref())?
    };
    bind(model, selected.digest.clone())?;
    Ok(Selection::Cached(selected))
}

#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub fn bind(model: &mut crate::pipeline::ModelInstance, digest: String) -> Result<()> {
    #[cfg(feature = "model-qwen35")]
    if let Some(target) = crate::models::qwen_target_for_snapshot(&digest).or_else(|| {
        crate::models::qwen4::for_snapshot(&digest).map(|_| crate::models::qwen4::TARGET)
    }) {
        if !model.target.is_empty() && model.target != target {
            return Err(bad(
                "declared model target differs from exact approved source",
            ));
        }
        model.target = target.into();
    }
    model.source = Some(format!("sha256:{digest}"));
    model.snapshot = Some(digest);
    Ok(())
}
