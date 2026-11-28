//! Cooperative parent locking and atomic, synced publication into an existing directory.
use crate::{Error, Result};
use std::{
    fs::{self, File, OpenOptions},
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub(crate) fn lock_parent(parent: &Path) -> Result<File> {
    // Unix flock can lock an open directory; no extra persistent file.
    #[cfg(unix)]
    let file = File::open(parent)?;
    #[cfg(not(unix))]
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(parent.join(".config-lock"))?;
    file.lock()?;
    Ok(file)
}

pub(crate) fn sync_parent(lock: &File) -> Result<()> {
    #[cfg(unix)]
    lock.sync_all()?;
    #[cfg(not(unix))]
    let _ = lock;
    Ok(())
}

#[derive(Debug)]
pub(crate) enum PublicationError {
    Before(Error),
    Unknown(Error),
}
impl From<Error> for PublicationError {
    fn from(error: Error) -> Self {
        Self::Before(error)
    }
}
impl PublicationError {
    pub(crate) fn into_core(self) -> Error {
        match self {
            Self::Before(error) => error,
            Self::Unknown(error) => Error::State(format!(
                "publication_unknown: publication occurred but durability is unknown: {error}"
            )),
        }
    }
}

/// Caller validates content and optimistic preconditions while holding the parent
/// lock. The parent must already exist; failure after publication is explicit.
pub(crate) fn publish(
    path: &Path,
    existed: bool,
    bytes: &[u8],
    lock: &File,
) -> std::result::Result<(), PublicationError> {
    let parent = path
        .parent()
        .ok_or_else(|| Error::Malformed("atomic publication requires a file parent".into()))?;
    let staged = Temporary::create(parent, bytes, false)?;
    if existed {
        fs::rename(&staged.path, path).map_err(Error::from)?;
    } else {
        // Atomic no-clobber create even if another writer ignores our lock.
        fs::hard_link(&staged.path, path).map_err(Error::from)?;
        fs::remove_file(&staged.path).map_err(|error| PublicationError::Unknown(error.into()))?;
    }
    sync_parent(lock).map_err(PublicationError::Unknown)
}

static NEXT: AtomicU64 = AtomicU64::new(0);
pub(crate) struct Temporary {
    pub(crate) path: PathBuf,
}
impl Temporary {
    /// Keep a YAML extension for the existing editor dispatch.
    pub(crate) fn yaml(parent: &Path, bytes: &[u8]) -> Result<Self> {
        Self::create(parent, bytes, true)
    }
    fn create(parent: &Path, bytes: &[u8], yaml: bool) -> Result<Self> {
        for _ in 0..64 {
            let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
            let name = if yaml {
                format!(".zg-config-{}-{sequence}.yaml", std::process::id())
            } else {
                format!(".zg-atomic-{}-{sequence}.tmp", std::process::id())
            };
            let path = parent.join(name);
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            match options.open(&path) {
                Ok(mut file) => {
                    let staged = Self { path };
                    file.write_all(bytes)?;
                    file.sync_all()?;
                    return Ok(staged);
                }
                Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error.into()),
            }
        }
        Err(Error::State("atomic file staging name exhausted".into()))
    }
}
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}
