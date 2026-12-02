//! NTFS implementation of the cache's directory capability operations.
//! Publication and quota policy remain in the shared cache owners.
use super::{CacheNode, FileStamp, PayloadAccess};
use crate::{Error, Result};
use std::{
    ffi::OsStr,
    fs::File,
    io::ErrorKind,
    path::{Components, Path},
};
use zerogravity_core::windows_filesystem::{self as fs, Access, OpenKind, PrivateOwner};

pub(crate) fn stamp(file: &File) -> Result<FileStamp> {
    let m = fs::metadata(file)?;
    Ok(FileStamp {
        identity: m.identity,
        bytes: m.bytes,
        modified: (m.modified, 0),
        changed: (m.changed, 0),
    })
}

pub(super) fn volume_root(path: &Path) -> Result<(File, Components<'_>)> {
    Ok(fs::volume_root(path)?)
}

pub(super) fn duplicate_dir(file: &File) -> Result<File> {
    Ok(file.try_clone()?)
}

pub(super) fn sync_directory(file: &File) -> Result<()> {
    Ok(fs::sync_directory(file)?)
}

pub(super) fn allocation_profile(file: &File) -> Result<(u64, u64)> {
    // SAFETY: all cache directories are opened synchronously by this adapter.
    let unit = unsafe { fs::allocation_unit(file)? };
    Ok((unit, unit))
}

fn private(file: &File, directory: bool) -> Result<()> {
    if fs::metadata(file)?.directory != directory {
        return Err(Error::State("cache entry kind mismatch".into()));
    }
    Ok(PrivateOwner::current()?.require_private(file)?)
}

pub(super) fn private_dir(file: &File) -> Result<()> {
    private(file, true)
}
pub(super) fn private_file(file: &File) -> Result<()> {
    private(file, false)
}

fn open(
    parent: &File,
    name: &OsStr,
    kind: OpenKind,
    access: Access,
    create: Option<&PrivateOwner>,
    open_or_create: bool,
) -> Result<File> {
    let file = fs::open_child(parent, name, kind, access, create, open_or_create)?;
    if fs::metadata(parent)?.identity.0 != fs::metadata(&file)?.identity.0 {
        return Err(Error::State("cache volume boundary crossed".into()));
    }
    Ok(file)
}

pub(super) fn child_dir(parent: &File, name: &OsStr, create: bool) -> Result<File> {
    match open(parent, name, OpenKind::Directory, Access::Read, None, false) {
        Ok(file) => Ok(file),
        Err(Error::Io(error)) if create && error.kind() == ErrorKind::NotFound => {
            let owner = PrivateOwner::current()?;
            match open(
                parent,
                name,
                OpenKind::Directory,
                Access::Read,
                Some(&owner),
                false,
            ) {
                Ok(file) => {
                    private_dir(&file)?;
                    sync_directory(parent)?;
                    Ok(file)
                }
                Err(Error::Io(error)) if error.kind() == ErrorKind::AlreadyExists => {
                    open(parent, name, OpenKind::Directory, Access::Read, None, false)
                }
                Err(error) => Err(error),
            }
        }
        Err(error) => Err(error),
    }
}

pub(super) fn open_payload(parent: &File, name: &str, access: PayloadAccess) -> Result<File> {
    let owner;
    let (access, create) = match access {
        PayloadAccess::Read => (Access::Read, None),
        PayloadAccess::CreateWrite | PayloadAccess::CreateReadWrite => {
            owner = PrivateOwner::current()?;
            let access = if matches!(access, PayloadAccess::CreateWrite) {
                Access::Write
            } else {
                Access::ReadWrite
            };
            (access, Some(&owner))
        }
    };
    open(
        parent,
        OsStr::new(name),
        OpenKind::File,
        access,
        create,
        false,
    )
}

pub(super) fn open_lock(parent: &File, name: &str, create: bool) -> Result<File> {
    let owner = if create {
        Some(PrivateOwner::current()?)
    } else {
        None
    };
    open(
        parent,
        OsStr::new(name),
        OpenKind::File,
        if create {
            Access::ReadWrite
        } else {
            Access::Read
        },
        owner.as_ref(),
        create,
    )
}

pub(super) fn try_lock(file: &File, exclusive: bool) -> Result<bool> {
    // SAFETY: payload and lock handles originate in synchronous open_child.
    Ok(unsafe { fs::try_lock(file, exclusive)? })
}

pub(super) fn file_bound(parent: &File, name: &str, file: &File) -> Result<()> {
    private_dir(parent)?;
    private_file(file)?;
    let named = open(
        parent,
        OsStr::new(name),
        OpenKind::File,
        Access::Metadata,
        None,
        false,
    )?;
    if stamp(&named)?.identity != stamp(file)?.identity {
        return Err(Error::State("cache file inode binding changed".into()));
    }
    Ok(())
}

pub(super) fn lock_bound(parent: &File, name: &str, file: &File) -> Result<()> {
    file_bound(parent, name, file)?;
    if fs::metadata(file)?.links != 1 {
        return Err(Error::State("cache lock inode binding changed".into()));
    }
    Ok(())
}

pub(super) fn entries(directory: &File) -> Result<impl Iterator<Item = Result<(String, u64)>>> {
    Ok(fs::Entries::read(directory)?.map(|entry| {
        let entry = entry?;
        let name = entry
            .name
            .into_string()
            .map_err(|_| Error::Malformed("non-Unicode cache entry".into()))?;
        Ok((name, entry.inode))
    }))
}

pub(super) fn inspect_entry(directory: &File, name: &str, inode: u64) -> Result<(File, bool)> {
    let file = open(
        directory,
        OsStr::new(name),
        OpenKind::Either,
        Access::Read,
        None,
        false,
    )?;
    let m = fs::metadata(&file)?;
    if m.identity.1 != inode {
        return Err(Error::State("cache entry changed during inventory".into()));
    }
    Ok((file, m.directory))
}

pub(super) fn node(path: String, file: &File) -> Result<CacheNode> {
    let m = fs::metadata(file)?;
    Ok(CacheNode {
        path,
        bytes: m.bytes,
        dev: m.identity.0,
        ino: m.identity.1,
        allocated_bytes: m.allocated_bytes,
        is_directory: m.directory,
    })
}

pub(super) fn unlink(parent: &File, name: &str, directory: bool) -> Result<()> {
    let file = open(
        parent,
        OsStr::new(name),
        if directory {
            OpenKind::Directory
        } else {
            OpenKind::File
        },
        Access::Delete,
        None,
        false,
    )?;
    private(&file, directory)?;
    // SAFETY: exact synchronous mutation handle opened and checked above.
    unsafe { fs::unlink(file) }.map_err(Error::from)
}

pub(super) fn publish(
    source: &File,
    a: &str,
    target: &File,
    b: &str,
    rename: bool,
    replace: bool,
) -> Result<()> {
    let file = open(
        source,
        OsStr::new(a),
        if rename {
            OpenKind::Either
        } else {
            OpenKind::File
        },
        Access::Delete,
        None,
        false,
    )?;
    let m = fs::metadata(&file)?;
    private(&file, m.directory)?;
    if m.identity.0 != fs::metadata(target)?.identity.0 {
        return Err(Error::State(
            "cache publication volume boundary crossed".into(),
        ));
    }
    if replace {
        // A differently spelled existing NTFS name is not our replacement
        // target. Never treat an alias, reparse, or permission error as absence.
        match open(
            target,
            OsStr::new(b),
            OpenKind::File,
            Access::Metadata,
            None,
            false,
        ) {
            Ok(old) => private_file(&old)?,
            Err(Error::Io(error)) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    // SAFETY: exact synchronous mutation handle opened and checked above.
    unsafe { fs::link_or_rename(&file, target, OsStr::new(b), rename, replace) }
        .map_err(Error::from)
}
