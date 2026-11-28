//! Atomic, optimistic document replacement. A short parent-directory lock
//! serializes our writers; an editor never holds the lock while open.
use super::*;
use crate::atomic_file::{PublicationError, Temporary, lock_parent, publish, sync_parent};
use std::{fs, io::ErrorKind};

pub struct ConfigFile {
    path: PathBuf,
    original: Option<Vec<u8>>,
}
impl ConfigFile {
    pub fn open(path: PathBuf) -> Result<Self> {
        if !path.is_absolute() || path.file_name().is_none() {
            return Err(bad("configuration file requires an absolute path"));
        }
        let original = read_optional(&path)?;
        Ok(Self { path, original })
    }
    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn exists(&self) -> bool {
        self.original.is_some()
    }
    pub fn bytes(&self) -> &[u8] {
        self.original.as_deref().unwrap_or(INITIAL.as_bytes())
    }

    pub fn require_existing(&self) -> Result<()> {
        if self.exists() {
            Ok(())
        } else {
            Err(Error::Unsupported(
                "selected configuration file does not exist".into(),
            ))
        }
    }
    pub fn change(&self, edit: Change<'_>) -> Result<()> {
        self.replace(&changed(&self.path, self.bytes(), edit)?)
    }
    pub fn create(&self, bytes: &[u8]) -> Result<()> {
        if self.exists() {
            return Err(Error::State("configuration already exists".into()));
        }
        self.replace(bytes)
    }
    /// Validate before creating directories or staging. Compare the exact
    /// original bytes under the cooperative lock to refuse stale clients.
    pub fn replace(&self, bytes: &[u8]) -> Result<()> {
        validate(&self.path, bytes)?;
        let parent = self.path.parent().expect("absolute file parent");
        fs::create_dir_all(parent)?;
        let lock = lock_parent(parent)?;
        self.require_current()?;
        if self.original.as_deref() == Some(bytes) {
            return Ok(());
        }
        publish(&self.path, self.exists(), bytes, &lock).map_err(PublicationError::into_core)
    }

    /// Return the exact published observation without a racy filesystem reread.
    /// Later external changes are refused by this observation's next edit.
    pub(crate) fn replace_observed(&self, bytes: &[u8]) -> Result<Self> {
        self.replace(bytes)?;
        Ok(Self {
            path: self.path.clone(),
            original: Some(bytes.to_vec()),
        })
    }

    pub fn remove(&self) -> Result<()> {
        self.require_existing()?;
        let lock = lock_parent(self.path.parent().expect("absolute file parent"))?;
        self.require_current()?;
        fs::remove_file(&self.path)?;
        sync_parent(&lock).map_err(|error| PublicationError::Unknown(error).into_core())
    }

    /// Caller owns editor invocation; all frontends use the same final
    /// replacement. Invalid, canceled and stale drafts leave old bytes intact.
    pub fn edit(&self, editor: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
        let staged = Temporary::yaml(&std::env::temp_dir(), self.bytes())?;
        editor(&staged.path)?;
        let candidate = read_optional(&staged.path)?
            .ok_or_else(|| bad("editor removed configuration draft"))?;
        self.replace(&candidate)
    }

    fn require_current(&self) -> Result<()> {
        if read_optional(&self.path)? != self.original {
            return Err(Error::State(
                "configuration changed since it was read; reload before saving".into(),
            ));
        }
        Ok(())
    }
}

fn read_optional(path: &Path) -> Result<Option<Vec<u8>>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => pipelines::read_document_bytes(path).map(Some),
        Ok(_) => Err(bad(
            "configuration management requires a regular file, not a symlink",
        )),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}
