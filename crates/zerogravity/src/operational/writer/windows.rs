//! Pin every mutation by handle. Segments permit live readers; readers that
//! disallow delete sharing block rotation, never a fifth segment. Retention
//! skips busy closed sessions and retries at the next session open.
use super::*;
use std::{ffi::OsStr, path::Component};
use zerogravity_core::windows_filesystem::{self as disk, Access, OpenKind, PrivateOwner};

pub(super) struct Directory {
    pub path: PathBuf,
    handle: File,
    owner: PrivateOwner,
}
pub(super) struct Removal(File);

impl Directory {
    fn walk(path: &Path, make: bool) -> io::Result<Self> {
        let owner = PrivateOwner::current()?;
        let (mut handle, components) = disk::drive_root(path)?;
        for component in components {
            let Component::Normal(name) = component else {
                return Err(invalid("invalid log path"));
            };
            handle = disk::open_pinned(
                &handle,
                name,
                OpenKind::Directory,
                Access::Read,
                make.then_some(&owner),
                make,
            )?;
        }
        Ok(Self {
            path: path.into(),
            handle,
            owner,
        })
    }
    pub fn root(path: &Path) -> io::Result<Self> {
        let directory = Self::walk(path, true)?;
        directory.owner.require_private(&directory.handle)?;
        Ok(directory)
    }
    fn child(
        &self,
        name: &OsStr,
        kind: OpenKind,
        access: Access,
        create: bool,
        existing: bool,
    ) -> io::Result<File> {
        let file = disk::open_pinned(
            &self.handle,
            name,
            kind,
            access,
            create.then_some(&self.owner),
            existing,
        )?;
        self.owner.require_private(&file)?;
        Ok(file)
    }
    pub fn create(&self, name: &str) -> io::Result<Self> {
        Ok(Self {
            path: self.path.join(name),
            handle: self.child(
                name.as_ref(),
                OpenKind::Directory,
                Access::Read,
                true,
                false,
            )?,
            owner: self.owner.clone(),
        })
    }
    pub fn writable(&self, name: &str, new: bool) -> io::Result<File> {
        self.child(
            name.as_ref(),
            OpenKind::File,
            Access::ReadAppend,
            true,
            !new,
        )
    }
    pub fn names(&self) -> io::Result<impl Iterator<Item = io::Result<OsString>>> {
        // SAFETY: synchronous directory; this private cursor is scanned once at a time.
        Ok(
            unsafe { disk::Entries::from_directory(self.handle.try_clone()?) }.filter_map(
                |entry| match entry {
                    Ok(e) if e.name == "." || e.name == ".." => None,
                    other => Some(other.map(|e| e.name)),
                },
            ),
        )
    }
    pub fn closed(&self, name: &str) -> io::Result<(Self, File)> {
        let handle = self.child(
            name.as_ref(),
            OpenKind::Directory,
            Access::ReadDelete,
            false,
            false,
        )?;
        let directory = Self {
            path: self.path.join(name),
            handle,
            owner: self.owner.clone(),
        };
        let lock = directory.child(
            ".active".as_ref(),
            OpenKind::File,
            Access::ReadDelete,
            false,
            false,
        )?;
        lock.try_lock().map_err(io::Error::other)?;
        Ok((directory, lock))
    }
    pub fn segment(&self, name: &str) -> io::Result<Removal> {
        self.child(name.as_ref(), OpenKind::File, Access::Delete, false, false)
            .map(Removal)
    }
    pub fn expire(&self, name: &str) -> io::Result<()> {
        let file = match self.segment(name) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        };
        // SAFETY: synchronous DELETE handle for this exact segment.
        if !unsafe { disk::remove_name(file.0)? } {
            for entry in self.names()? {
                if entry? == name {
                    return Err(io::Error::new(
                        io::ErrorKind::ResourceBusy,
                        "log rotation waiting for segment reader",
                    ));
                }
            }
        }
        Ok(())
    }
    pub fn remove(self, lock: File) -> io::Result<()> {
        // Retirement never marks a name delete-on-close. A held or unsupported
        // marker remains discoverable, without preventing another session.
        if Removal(lock).retire()? {
            Removal(self.handle).retire()?;
        }
        Ok(())
    }
}
impl Removal {
    pub fn retire(self) -> io::Result<bool> {
        // SAFETY: synchronous DELETE handle; POSIX disposition removes the
        // exact name on our close even if a share-delete reader outlives us.
        match unsafe { disk::unlink(self.0) } {
            Ok(()) => Ok(true),
            // Sharing, lock, mapped/read-only, nonempty, unsupported disposition.
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::PermissionDenied | io::ErrorKind::Unsupported
                ) || matches!(
                    e.raw_os_error(),
                    Some(1 | 32 | 33 | 50 | 87 | 120 | 145 | 1224)
                ) =>
            {
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }
}
pub(super) fn explicit(path: &Path) -> io::Result<File> {
    let directory = Directory::walk(
        path.parent()
            .ok_or_else(|| invalid("expected log parent"))?,
        false,
    )?;
    let file = directory.child(
        path.file_name()
            .ok_or_else(|| invalid("expected log file"))?,
        OpenKind::File,
        Access::ReadAppend,
        true,
        true,
    )?;
    // SAFETY: synchronous read+append handle. Lock a high byte, not the live records.
    if !unsafe { disk::try_lock(&file, true)? } {
        return Err(io::Error::new(
            io::ErrorKind::WouldBlock,
            "explicit log already has a writer",
        ));
    }
    Ok(file)
}
