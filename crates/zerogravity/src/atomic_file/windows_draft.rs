//! Per-editor private namespace inside the caller's (possibly shared) TEMP.
use super::{Error, ErrorKind, File, NEXT, Ordering, Path, PathBuf, Result, native};
use std::{ffi::OsStr, io};

pub(super) struct Directory {
    pub(super) path: PathBuf,
    handle: Option<File>,
    owner: native::PrivateOwner,
    temp: File,
}

impl Directory {
    pub(super) fn create(temp: &Path) -> Result<Self> {
        let base = native::pin_subdirectory_parent(temp)?;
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
                // Deny rename of the directory, but don't request write or DELETE:
                // a pathname-based editor rename also opens its target parent.
                native::Access::Read,
                Some(&owner),
                false,
            ) {
                Ok(handle) => {
                    let dir = Self {
                        path: temp.join(name),
                        handle: Some(handle),
                        owner,
                        temp: base,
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
        native::open_exact_file_for_removal(parent, name)
    }

    pub(super) fn check_file(&self, file: &File) -> io::Result<()> {
        self.owner.require_private(file)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        if let Some(pin) = self.handle.take() {
            let name = self.path.file_name().expect("generated editor directory");
            let _ = native::remove_pinned_directory(&self.temp, name, pin);
        }
    }
}
