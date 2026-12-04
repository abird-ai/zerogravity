//! Explicit native configuration operations over the original optimistic file owner.
use super::Client;
use crate::{
    Error,
    configuration::{self, ConfigDocument, ConfigFile, Setting},
    service::{Operation, OperationKind, RetainedValue},
};
use std::{
    collections::BTreeMap,
    ffi::OsStr,
    fmt,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigurationTarget {
    path: PathBuf,
    allow_missing: bool,
    profile: Option<String>,
}
impl ConfigurationTarget {
    /// Resolve the original document namespace from explicit caller context.
    pub fn selected(
        selection: crate::run::config::DocumentSelection<'_>,
        cwd: &Path,
        xdg: Option<&OsStr>,
        home: Option<&OsStr>,
    ) -> crate::Result<Self> {
        use crate::run::config::{DocumentSelection, select_document};
        let path = select_document(selection, cwd, xdg, home)?
            .ok_or_else(|| Error::Malformed("configuration selection required".into()))?;
        let mut target = Self::new(path, selection == DocumentSelection::Default)?;
        target.profile = match selection {
            DocumentSelection::Default => Some("default".into()),
            DocumentSelection::Profile(name) => Some(name.into()),
            _ => None,
        };
        Ok(target)
    }
    /// Select a profile in an explicitly supplied configuration directory.
    pub fn profile_in(root: &Path, name: &str) -> crate::Result<Self> {
        crate::run::config::validate_profile_name(name)?;
        let path = if name == "default" {
            root.join("config.yaml")
        } else {
            root.join("profiles").join(format!("{name}.yaml"))
        };
        let mut target = Self::new(path, name == "default")?;
        target.profile = Some(name.into());
        Ok(target)
    }
    pub fn profile_name(&self) -> Option<&str> {
        self.profile.as_deref()
    }
    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn require_existing(mut self) -> Self {
        self.allow_missing = false;
        self
    }
    pub fn allow_missing(&self) -> bool {
        self.allow_missing
    }
    pub fn new(path: PathBuf, allow_missing: bool) -> crate::Result<Self> {
        if !path.is_absolute() || path.file_name().is_none() {
            return Err(Error::Malformed(
                "configuration file requires an absolute path".into(),
            ));
        }
        Ok(Self {
            path,
            allow_missing,
            profile: None,
        })
    }
}

/// Exact observed file bytes; cloning retains no Runtime, Client or live permit.
#[derive(Clone)]
pub struct ConfigurationSnapshot {
    target: ConfigurationTarget,
    file: Arc<ConfigFile>,
}
impl fmt::Debug for ConfigurationSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConfigurationSnapshot")
            .field("target", &self.target)
            .field("exists", &self.exists())
            .finish_non_exhaustive()
    }
}
impl ConfigurationSnapshot {
    pub fn read(target: ConfigurationTarget) -> crate::Result<Self> {
        let file = ConfigFile::open(target.path.clone())?;
        if !target.allow_missing {
            file.require_existing()?;
        }
        Ok(Self {
            target,
            file: Arc::new(file),
        })
    }
    pub(super) fn from_file(target: ConfigurationTarget, file: ConfigFile) -> Self {
        Self {
            target,
            file: Arc::new(file),
        }
    }
    pub fn target(&self) -> &ConfigurationTarget {
        &self.target
    }
    pub fn path(&self) -> &Path {
        self.file.path()
    }
    pub fn exists(&self) -> bool {
        self.file.exists()
    }
    pub fn bytes(&self) -> &[u8] {
        self.file.bytes()
    }
    /// Edit a local draft without locking or changing the observed document.
    /// Submit the result with this snapshot to validate and publish it.
    pub fn edit_draft(
        &self,
        editor: impl FnOnce(&Path) -> crate::Result<()>,
    ) -> crate::Result<SettingChange> {
        self.file.edited_bytes(editor).map(SettingChange::Replace)
    }
    pub fn document(&self) -> crate::Result<ConfigDocument> {
        crate::pipelines::parse_document(self.file.bytes())
    }
    pub fn effective(&self) -> crate::Result<BTreeMap<String, Setting>> {
        configuration::explain(self.file.path(), self.file.bytes())
    }
    pub(crate) fn accounted_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(std::mem::size_of::<ConfigFile>())
            .saturating_add(self.file.bytes().len())
            .saturating_add(self.target.path.as_os_str().len().saturating_mul(2))
            .saturating_add(self.target.profile.as_ref().map_or(0, String::len))
    }
    pub(super) fn file(&self) -> &ConfigFile {
        &self.file
    }
    fn require_current(&self) -> crate::Result<()> {
        let current = Self::read(self.target.clone())?;
        if current.exists() != self.exists() || current.bytes() != self.bytes() {
            return Err(Error::State(
                "configuration changed since it was read; reload before saving".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub enum SettingChange {
    Set {
        path: String,
        yaml: String,
    },
    Unset {
        path: String,
    },
    Replace(Vec<u8>),
    /// Initialize a missing observed document; never overwrite an existing file.
    Create(Vec<u8>),
}
#[derive(Clone)]
pub struct Settings {
    client: Client,
    target: ConfigurationTarget,
}
impl Settings {
    pub(crate) fn new(client: Client, target: ConfigurationTarget) -> Self {
        Self { client, target }
    }
    /// Create a named profile without overwriting an existing document.
    pub fn create_profile(&self) -> Operation<ConfigurationSnapshot> {
        self.publish_profile(None)
    }
    /// Copy an exact current document, preserving relative source identities.
    pub fn copy_profile(&self, source: ConfigurationSnapshot) -> Operation<ConfigurationSnapshot> {
        self.publish_profile(Some(source))
    }
    fn publish_profile(
        &self,
        source: Option<ConfigurationSnapshot>,
    ) -> Operation<ConfigurationSnapshot> {
        let target = self.target.clone();
        self.client.shared.submit_recorded(
            OperationKind::Settings,
            move |_, cancel| {
                check_cancel(cancel)?;
                require_named_profile(&target)?;
                let file = ConfigFile::open(target.path.clone())?;
                if file.exists() {
                    return Err(Error::State("configuration already exists".into()).into());
                }
                let bytes = if let Some(source) = source {
                    source.require_current()?;
                    configuration::copy_document(source.path(), file.path(), source.bytes())?
                } else {
                    configuration::INITIAL.as_bytes().to_vec()
                };
                let file = file.replace_observed(&bytes)?;
                Ok(ConfigurationSnapshot::from_file(target, file))
            },
            |value| RetainedValue::Settings(Arc::new(value.clone())),
        )
    }
    /// Validate a current selection for future actions. The adapter owns selection.
    pub fn activate(&self, snapshot: ConfigurationSnapshot) -> Operation<ConfigurationSnapshot> {
        self.validate(snapshot)
    }
    /// Remove only an inactive named profile; portable/default files are protected.
    pub fn remove_profile(
        &self,
        snapshot: ConfigurationSnapshot,
        active: ConfigurationTarget,
    ) -> Operation<()> {
        let target = self.target.clone();
        self.client.shared.submit_recorded(
            OperationKind::Settings,
            move |_, cancel| {
                check_cancel(cancel)?;
                require_target(&target, &snapshot)?;
                if target.profile_name().is_none_or(|name| name == "default") || target.path == active.path {
                    return Err(Error::Unsupported("Select another active profile before removing a named profile; default and portable files are protected".into()).into());
                }
                snapshot.file.remove()?;
                Ok(())
            },
            |()| RetainedValue::Done,
        )
    }
    pub fn read(&self) -> Operation<ConfigurationSnapshot> {
        let target = self.target.clone();
        self.client.shared.submit_recorded(
            OperationKind::Settings,
            move |_, cancel| {
                check_cancel(cancel)?;
                Ok(ConfigurationSnapshot::read(target)?)
            },
            |value| RetainedValue::Settings(Arc::new(value.clone())),
        )
    }
    pub fn validate(&self, snapshot: ConfigurationSnapshot) -> Operation<ConfigurationSnapshot> {
        let target = self.target.clone();
        self.client.shared.submit_recorded(
            OperationKind::Settings,
            move |_, cancel| {
                check_cancel(cancel)?;
                require_target(&target, &snapshot)?;
                snapshot.require_current()?;
                configuration::validate(snapshot.path(), snapshot.bytes())?;
                Ok(snapshot)
            },
            |value| RetainedValue::Settings(Arc::new(value.clone())),
        )
    }
    pub fn update(
        &self,
        snapshot: ConfigurationSnapshot,
        change: SettingChange,
    ) -> Operation<ConfigurationSnapshot> {
        let target = self.target.clone();
        self.client.shared.submit_recorded(
            OperationKind::Settings,
            move |_, cancel| {
                check_cancel(cancel)?;
                require_target(&target, &snapshot)?;
                let bytes = match change {
                    SettingChange::Set { path, yaml } => configuration::changed(
                        snapshot.path(),
                        snapshot.bytes(),
                        configuration::Change::Set {
                            path: &path,
                            yaml: &yaml,
                        },
                    )?,
                    SettingChange::Unset { path } => configuration::changed(
                        snapshot.path(),
                        snapshot.bytes(),
                        configuration::Change::Unset { path: &path },
                    )?,
                    SettingChange::Replace(bytes) => bytes,
                    SettingChange::Create(bytes) => {
                        if snapshot.exists() {
                            return Err(Error::State("configuration already exists".into()).into());
                        }
                        bytes
                    }
                };
                let file = snapshot.file.replace_observed(&bytes)?;
                Ok(ConfigurationSnapshot::from_file(target, file))
            },
            |value| RetainedValue::Settings(Arc::new(value.clone())),
        )
    }
}
fn require_named_profile(target: &ConfigurationTarget) -> crate::Result<()> {
    match target.profile_name() {
        Some("default") => Err(Error::Malformed(
            "default is config.yaml; edit it instead".into(),
        )),
        Some(_) => Ok(()),
        None => Err(Error::Unsupported(
            "portable files are not named profiles".into(),
        )),
    }
}

pub(super) fn require_target(
    target: &ConfigurationTarget,
    snapshot: &ConfigurationSnapshot,
) -> crate::Result<()> {
    if snapshot.target() != target {
        return Err(Error::State(
            "configuration observation belongs to another target".into(),
        ));
    }
    Ok(())
}
pub(super) fn check_cancel(cancel: &AtomicBool) -> crate::Result<()> {
    if cancel.load(Ordering::Acquire) {
        return Err(Error::State("configuration operation cancelled".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn supervised_settings_preserve_exact_optimistic_publication() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "zg-service-settings-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let service = crate::Service::embedded_blocking().unwrap();
        let target = ConfigurationTarget::new(root.join("config.yaml"), true).unwrap();
        let settings = Settings::new(service.client(), target);
        let first = settings.read().wait().unwrap();
        assert!(!first.exists());
        let saved = settings
            .update(
                first.clone(),
                SettingChange::Set {
                    path: "ui.theme".into(),
                    yaml: "dark".into(),
                },
            )
            .wait()
            .unwrap();
        assert!(saved.exists());
        assert_eq!(
            saved.document().unwrap().ui.unwrap().theme,
            Some(configuration::ThemeMode::Dark)
        );
        assert!(
            settings
                .update(
                    first,
                    SettingChange::Set {
                        path: "ui.theme".into(),
                        yaml: "light".into()
                    }
                )
                .wait()
                .is_err()
        );
        let current = settings.read().wait().unwrap();
        assert_eq!(current.bytes(), saved.bytes());
        assert!(settings.validate(current).wait().is_ok());
        service.shutdown_blocking().unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn supervised_initialization_refuses_existing_and_stale_documents() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "zg-service-init-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let service = crate::Service::embedded_blocking().unwrap();
        let target = ConfigurationTarget::new(root.join("portable.yaml"), true).unwrap();
        let settings = service.client().settings(target);
        let missing = settings.read().wait().unwrap();
        assert!(
            settings
                .update(
                    missing.clone(),
                    SettingChange::Create(b"schema: wrong\n".to_vec()),
                )
                .wait()
                .is_err()
        );
        assert!(!root.exists());
        let created = settings
            .update(
                missing.clone(),
                SettingChange::Create(configuration::INITIAL.as_bytes().to_vec()),
            )
            .wait()
            .unwrap();
        assert_eq!(created.bytes(), configuration::INITIAL.as_bytes());
        let replacement = format!("{}ui:\n  theme: dark\n", configuration::INITIAL).into_bytes();
        // Both a current existing observation and a stale missing observation
        // must refuse; neither can overwrite the exact published document.
        for observed in [created.clone(), missing] {
            assert!(
                settings
                    .update(observed, SettingChange::Create(replacement.clone()))
                    .wait()
                    .is_err()
            );
            assert_eq!(std::fs::read(created.path()).unwrap(), created.bytes());
        }
        service.shutdown_blocking().unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn profile_targets_preserve_explicit_selection_policy() {
        use crate::run::config::DocumentSelection;
        let cwd = Path::new("/work");
        let xdg = OsStr::new("/settings");
        let default =
            ConfigurationTarget::selected(DocumentSelection::Default, cwd, Some(xdg), None)
                .unwrap();
        assert_eq!(
            default.path(),
            Path::new("/settings/abird/zerogravity/config.yaml")
        );
        assert_eq!(default.profile_name(), Some("default"));
        assert!(default.allow_missing());
        let explicit = ConfigurationTarget::selected(
            DocumentSelection::Profile("default"),
            cwd,
            Some(xdg),
            None,
        )
        .unwrap();
        assert_eq!(explicit.path(), default.path());
        assert!(!explicit.allow_missing());
        let portable = ConfigurationTarget::selected(
            DocumentSelection::File(Path::new("portable.yaml")),
            cwd,
            None,
            None,
        )
        .unwrap();
        assert_eq!(portable.path(), Path::new("/work/portable.yaml"));
        assert_eq!(portable.profile_name(), None);
        assert!(!portable.allow_missing());
        assert!(ConfigurationTarget::selected(DocumentSelection::None, cwd, None, None).is_err());
        assert!(ConfigurationTarget::profile_in(Path::new("/settings"), "../escape").is_err());
        assert!(ConfigurationTarget::profile_in(Path::new("relative"), "named").is_err());
    }

    #[test]
    fn supervised_profiles_preserve_protection_staleness_and_effective_settings() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "zg-service-profiles-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let default = ConfigurationTarget::profile_in(&root, "default").unwrap();
        let settings = client.settings(default.clone());
        assert!(settings.create_profile().wait().is_err());
        let first = settings.read().wait().unwrap();
        let bytes = format!(
            "{}model:\n  - id: main\n    target: qwen3.5-0.8b\n    source: ./weights.gguf\nrun:\n  entrypoint: {{model: main}}\n  backend: cpu\n  task:\n    max_tokens: 17\nui:\n  theme: dark\n",
            configuration::INITIAL
        )
        .into_bytes();
        let saved = settings
            .update(first, SettingChange::Replace(bytes))
            .wait()
            .unwrap();
        assert!(
            settings
                .remove_profile(saved.clone(), default.clone())
                .wait()
                .is_err()
        );

        let created_target = ConfigurationTarget::profile_in(&root, "created").unwrap();
        let created_settings = client.settings(created_target.clone());
        let created = created_settings.create_profile().wait().unwrap();
        assert_eq!(created.bytes(), configuration::INITIAL.as_bytes());
        assert!(created_settings.create_profile().wait().is_err());
        assert!(
            created_settings
                .remove_profile(created.clone(), created_target)
                .wait()
                .is_err()
        );
        created_settings
            .remove_profile(created, default.clone())
            .wait()
            .unwrap();

        let copied_target = ConfigurationTarget::profile_in(&root, "copied").unwrap();
        let copied_settings = client.settings(copied_target.clone());
        let copied = copied_settings.copy_profile(saved.clone()).wait().unwrap();
        assert_eq!(std::fs::read(copied.path()).unwrap(), copied.bytes());
        let copied_doc = copied.document().unwrap();
        assert_eq!(
            Path::new(copied_doc.model[0].source.as_deref().unwrap()),
            root.join("./weights.gguf")
        );
        assert_eq!(
            copied.effective().unwrap()["run.task.max_tokens"]
                .value
                .as_u64(),
            Some(17)
        );
        assert_eq!(
            copied_settings
                .activate(copied.clone())
                .wait()
                .unwrap()
                .bytes(),
            copied.bytes()
        );
        let updated = copied_settings
            .update(
                copied.clone(),
                SettingChange::Set {
                    path: "run.task.max_tokens".into(),
                    yaml: "23".into(),
                },
            )
            .wait()
            .unwrap();
        assert_eq!(
            updated.effective().unwrap()["run.task.max_tokens"]
                .value
                .as_u64(),
            Some(23)
        );
        assert!(copied_settings.activate(copied.clone()).wait().is_err());
        assert!(
            copied_settings
                .remove_profile(copied, default.clone())
                .wait()
                .is_err()
        );
        assert!(copied_target.path().exists());

        let portable_target =
            ConfigurationTarget::new(copied_target.path().to_owned(), false).unwrap();
        let portable_settings = client.settings(portable_target);
        let portable = portable_settings.read().wait().unwrap();
        assert!(
            portable_settings
                .remove_profile(portable, default.clone())
                .wait()
                .is_err()
        );
        copied_settings
            .remove_profile(updated, default)
            .wait()
            .unwrap();

        std::fs::write(saved.path(), configuration::INITIAL).unwrap();
        let stale_target = ConfigurationTarget::profile_in(&root, "stale").unwrap();
        assert!(
            client
                .settings(stale_target.clone())
                .copy_profile(saved)
                .wait()
                .is_err()
        );
        assert!(!stale_target.path().exists());
        service.shutdown_blocking().unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }
}
