//! APFS lookup equivalence is not canonical artifact identity.
//! Keep the kernel's native no-replace/exchange operations. Validate existing
//! directory entries by their actual spelling, never by a guessed case fold
//! or vnode name (hardlinked objects have more than one name).
use rustix::{
    fd::{AsFd, BorrowedFd, OwnedFd},
    io::{Errno, Result},
    path::Arg,
};
use std::ffi::{CStr, CString};

use rustix::fs as native;
pub(super) use rustix::fs::*;

/// Called only after a successful lookup of a flat name. An aliased name
/// is an invalid binding, not an absent entry that may be created.
fn require_exact(parent: BorrowedFd<'_>, name: &CStr) -> Result<()> {
    let bytes = name.to_bytes();
    if matches!(bytes, b"." | b"..") {
        return Ok(());
    }
    if bytes.is_empty() || bytes.contains(&b'/') {
        return Err(Errno::INVAL);
    }
    // Independent directory stream; does not move a caller's inventory cursor.
    // A cold metadata check, not part of payload copying or inference.
    for (index, entry) in native::Dir::read_from(parent)?.enumerate() {
        if index >= super::store::MAX_NODES {
            return Err(Errno::OVERFLOW);
        }
        if entry?.file_name() == name {
            return Ok(());
        }
    }
    Err(Errno::INVAL)
}

pub(super) fn statat<P: Arg, F: AsFd>(parent: F, name: P, flags: AtFlags) -> Result<Stat> {
    name.into_with_c_str(|name| {
        let parent = parent.as_fd();
        let stat = native::statat(parent, name, flags)?;
        require_exact(parent, name)?;
        Ok(stat)
    })
}

pub(super) fn openat<P: Arg, F: AsFd>(
    parent: F,
    name: P,
    flags: OFlags,
    mode: Mode,
) -> Result<OwnedFd> {
    name.into_with_c_str(|name| {
        let parent = parent.as_fd();
        // Never truncate through an unverified spelling. Cache writes use
        // exclusive creation; lock creation may open an existing inode.
        if flags.contains(OFlags::TRUNC) && !flags.contains(OFlags::CREATE | OFlags::EXCL) {
            return Err(Errno::INVAL);
        }
        let fd = native::openat(parent, name, flags, mode)?;
        let named = statat(parent, name, AtFlags::SYMLINK_NOFOLLOW)?;
        let opened = native::fstat(&fd)?;
        if named.st_dev != opened.st_dev || named.st_ino != opened.st_ino {
            return Err(Errno::INVAL);
        }
        Ok(fd)
    })
}

pub(super) fn unlinkat<P: Arg, F: AsFd>(parent: F, name: P, flags: AtFlags) -> Result<()> {
    name.into_with_c_str(|name| {
        let parent = parent.as_fd();
        statat(parent, name, AtFlags::SYMLINK_NOFOLLOW)?;
        native::unlinkat(parent, name, flags)
    })
}

pub(super) fn linkat<P: Arg, Q: Arg, F: AsFd, G: AsFd>(
    source: F,
    old: P,
    target: G,
    new: Q,
    flags: AtFlags,
) -> Result<()> {
    old.into_with_c_str(|old| {
        let source = source.as_fd();
        statat(source, old, AtFlags::SYMLINK_NOFOLLOW)?;
        // The destination is exclusive, including a case/Unicode collision.
        native::linkat(source, old, target, new, flags)
    })
}

pub(super) fn renameat_with<P: Arg, Q: Arg, F: AsFd, G: AsFd>(
    source: F,
    old: P,
    target: G,
    new: Q,
    flags: RenameFlags,
) -> Result<()> {
    old.into_with_c_str(|old| {
        new.into_with_c_str(|new| {
            let source = source.as_fd();
            let target = target.as_fd();
            statat(source, old, AtFlags::SYMLINK_NOFOLLOW)?;
            // No-replace needs no destination preflight. Replace/exchange must
            // not overwrite an entry reached only through an equivalent spelling.
            if !flags.contains(RenameFlags::NOREPLACE) {
                match statat(target, new, AtFlags::SYMLINK_NOFOLLOW) {
                    Ok(_) | Err(Errno::NOENT) => {}
                    Err(error) => return Err(error),
                }
            }
            native::renameat_with(source, old, target, new, flags)
        })
    })
}

pub(super) fn readlinkat<P: Arg, F: AsFd, B: Into<Vec<u8>>>(
    parent: F,
    name: P,
    reuse: B,
) -> Result<CString> {
    name.into_with_c_str(|name| {
        let parent = parent.as_fd();
        statat(parent, name, AtFlags::SYMLINK_NOFOLLOW)?;
        native::readlinkat(parent, name, reuse)
    })
}
