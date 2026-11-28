//! Explicit native configuration operations over the original optimistic file owner.
use super::Client;
use crate::{
    Error,
    configuration::{self, ConfigDocument, ConfigFile, Setting},
    service::{Operation, OperationKind, RetainedValue},
};
use std::{
    collections::BTreeMap,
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
}
impl ConfigurationTarget {
    pub fn path(&self) -> &Path {
        &self.path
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
    pub(super) fn read(target: ConfigurationTarget) -> crate::Result<Self> {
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
    Set { path: String, yaml: String },
    Unset { path: String },
    Replace(Vec<u8>),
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
                };
                let file = snapshot.file.replace_observed(&bytes)?;
                Ok(ConfigurationSnapshot::from_file(target, file))
            },
            |value| RetainedValue::Settings(Arc::new(value.clone())),
        )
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
}
