//! Per-editor private namespace inside the caller's (possibly shared) TEMP.
use super::{Error, ErrorKind, File, NEXT, Ordering, Path, PathBuf, Result, native};
use std::{ffi::OsStr, io};

pub(super) struct Directory {
    pub(super) path: PathBuf,
    handle: Option<File>,
    owner: native::PrivateOwner,
    _temp: File,
}

impl Directory {
    pub(super) fn create(temp: &Path) -> Result<Self> {
        let base = native::open_pinned_directory(temp)?;
        let owner = native::PrivateOwner::current()?;
        for _ in 0..64 {
            let name = format!(
                ".zg-editor-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            );
            match native::open_pinned(
                &base,
                name.as_ref(),
                native::OpenKind::Directory,
                native::Access::ReadWriteDelete,
                Some(&owner),
                false,
            ) {
                Ok(handle) => {
                    let dir = Self {
                        path: temp.join(name),
                        handle: Some(handle),
                        owner,
                        _temp: base,
                    };
                    dir.owner.require_private(dir.handle())?;
                    return Ok(dir);
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Err(Error::State("editor directory name exhausted".into()))
    }

    pub(super) fn handle(&self) -> &File {
        self.handle.as_ref().expect("live editor directory")
    }

    pub(super) fn returned(&self, name: &OsStr) -> io::Result<File> {
        let parent = self.handle();
        self.owner.require_private(parent)?;
        // ReadDelete pins this no-follow regular file exclusively. NT opens are
        // case-insensitive: also bind the exact directory spelling and file ID.
        let file = native::open_pinned(
            parent,
            name,
            native::OpenKind::File,
            native::Access::ReadDelete,
            None,
            false,
        )?;
        let id = native::metadata(&file)?.identity.1;
        for entry in native::Entries::read(parent)? {
            let entry = entry?;
            if entry.name == name && entry.inode == id {
                return Ok(file);
            }
        }
        Err(io::Error::new(
            ErrorKind::InvalidData,
            "editor draft name or identity changed",
        ))
    }

    pub(super) fn check_file(&self, file: &File) -> io::Result<()> {
        self.owner.require_private(file)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        // Only the directory we created, by handle. Never recurse into editor leftovers.
        if let Some(handle) = self.handle.take() {
            // SAFETY: synchronous, pinned DELETE handle from exclusive creation.
            let _ = unsafe { native::remove_name(handle) };
        }
    }
}
