//! Cooperative parent locking and atomic, synced publication into an existing directory.
use crate::{Error, Result};
#[cfg(not(windows))]
use std::fs;
use std::{
    fs::File,
    io::{self, ErrorKind, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
#[cfg(windows)]
use zerogravity_core::windows_filesystem as native;
#[cfg(windows)]
mod windows_draft;

#[cfg(not(unix))]
pub(crate) const LOCK_NAME: &str = ".config-lock";

pub(crate) struct ParentLock {
    parent: File,
    #[cfg(windows)]
    _lock: File,
}

#[cfg(windows)]
impl ParentLock {
    pub(crate) fn directory(&self) -> &File {
        &self.parent
    }
}

pub(crate) fn lock_parent(parent: &Path) -> Result<ParentLock> {
    #[cfg(windows)]
    {
        let parent = native::open_pinned_directory(parent)?;
        // Refuse filesystems without directory flush support before changing a document.
        parent.sync_all()?;
        let lock = native::open_lock_file(&parent, LOCK_NAME.as_ref())?;
        lock.lock()?;
        Ok(ParentLock {
            parent,
            _lock: lock,
        })
    }
    #[cfg(not(windows))]
    {
        #[cfg(unix)]
        let file = File::open(parent)?;
        #[cfg(not(unix))]
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(parent.join(LOCK_NAME))?;
        file.lock()?;
        Ok(ParentLock { parent: file })
    }
}

pub(crate) fn sync_parent(lock: &ParentLock) -> Result<()> {
    #[cfg(any(unix, windows))]
    lock.parent.sync_all()?;
    #[cfg(not(any(unix, windows)))]
    let _ = &lock.parent;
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

/// Caller validates content and optimistic preconditions under the cooperative lock.
pub(crate) fn publish(
    path: &Path,
    existed: bool,
    bytes: &[u8],
    lock: &ParentLock,
) -> std::result::Result<(), PublicationError> {
    let parent = path
        .parent()
        .ok_or_else(|| Error::Malformed("atomic publication requires a file parent".into()))?;
    #[cfg(windows)]
    let open = |p: &Path| {
        native::create_private_file(&lock.parent, p.file_name().expect("generated staging name"))
    };
    #[cfg(not(windows))]
    let open = create_private;
    let mut staged = Temporary::create(parent, false, bytes, open)?;
    #[cfg(windows)]
    {
        // SAFETY: exclusive synchronous staging handle with DELETE access, same held parent.
        unsafe {
            native::rename_file(
                staged.file(),
                &lock.parent,
                path.file_name().ok_or_else(|| {
                    Error::Malformed("atomic publication requires a file name".into())
                })?,
                existed,
            )
        }
        .map_err(Error::from)?;
    }
    #[cfg(not(windows))]
    if existed {
        fs::rename(&staged.path, path).map_err(Error::from)?;
    } else {
        fs::hard_link(&staged.path, path).map_err(Error::from)?;
        fs::remove_file(&staged.path).map_err(|error| PublicationError::Unknown(error.into()))?;
    }
    // No longer our name; never unlink a subsequent occupant on drop.
    staged.path.clear();
    drop(staged);
    sync_parent(lock).map_err(PublicationError::Unknown)
}

#[cfg(not(windows))]
fn create_private(path: &Path) -> io::Result<File> {
    let mut options = fs::OpenOptions::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.write(true).create_new(true).open(path)
}

static NEXT: AtomicU64 = AtomicU64::new(0);
pub(crate) struct Temporary {
    pub(crate) path: PathBuf,
    file: Option<File>,
    // While an editor owns the draft name, keep its parent instead of the old inode.
    #[cfg(windows)]
    draft_directory: Option<windows_draft::Directory>,
}
impl Temporary {
    /// Editors can reopen or atomically replace this YAML draft.
    pub(crate) fn yaml(parent: &Path, bytes: &[u8]) -> Result<Self> {
        #[cfg(windows)]
        let directory = windows_draft::Directory::create(parent)?;
        #[cfg(windows)]
        let parent = &directory.path;
        #[cfg(windows)]
        let open = |p: &Path| {
            native::create_private_file(
                directory.handle(),
                p.file_name().expect("generated draft name"),
            )
        };
        #[cfg(not(windows))]
        let open = create_private;
        let mut draft = Self::create(parent, true, bytes, open)?;
        draft.file.take();
        #[cfg(windows)]
        {
            draft.draft_directory = Some(directory);
        }
        Ok(draft)
    }

    #[cfg(windows)]
    fn bind_returned_name(&mut self) -> io::Result<()> {
        if self.file.is_none()
            && let Some(directory) = &self.draft_directory
        {
            self.file =
                Some(directory.returned(self.path.file_name().expect("generated draft name"))?);
        }
        Ok(())
    }

    #[cfg(windows)]
    pub(crate) fn returned_draft(&mut self) -> Result<&File> {
        self.bind_returned_name()?;
        let file = self.file();
        self.draft_directory
            .as_ref()
            .expect("editor draft")
            .check_file(file)?;
        Ok(file)
    }

    fn file(&self) -> &File {
        self.file.as_ref().expect("held until staging is complete")
    }
    fn create(
        parent: &Path,
        yaml: bool,
        bytes: &[u8],
        open: impl Fn(&Path) -> io::Result<File>,
    ) -> Result<Self> {
        for _ in 0..64 {
            let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let name = if yaml {
                format!(".zg-config-{pid}-{sequence}.yaml")
            } else {
                format!(".zg-atomic-{pid}-{sequence}.tmp")
            };
            let path = parent.join(name);
            match open(&path) {
                Ok(file) => {
                    let staged = Self {
                        path,
                        file: Some(file),
                        #[cfg(windows)]
                        draft_directory: None,
                    };
                    let mut file = staged.file();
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
        if self.path.as_os_str().is_empty() {
            return;
        }
        #[cfg(windows)]
        {
            // Editor errors still need cleanup, but never unlink by unchecked path.
            let _ = self.bind_returned_name();
            if let Some(file) = self.file.take() {
                // SAFETY: exact synchronous DELETE handle (also used for any read).
                let _ = unsafe { native::remove_name(file) };
            }
        }
        #[cfg(not(windows))]
        let _ = fs::remove_file(&self.path);
    }
}
