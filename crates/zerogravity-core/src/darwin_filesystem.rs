//! Descriptor-based Darwin filesystem checks shared by cache and native control.
use rustix::{
    fd::BorrowedFd,
    io::{Errno, Result},
};
use std::{
    ffi::{CStr, c_void},
    fs::File,
    mem::zeroed,
    os::fd::AsRawFd,
};

/// Called only after a successful lookup of a flat name. An aliased name
/// is an invalid binding, not an absent entry that may be created.
pub fn require_exact_name(parent: BorrowedFd<'_>, name: &CStr, max_entries: usize) -> Result<()> {
    let bytes = name.to_bytes();
    if matches!(bytes, b"." | b"..") {
        return Ok(());
    }
    if bytes.is_empty() || bytes.contains(&b'/') {
        return Err(Errno::INVAL);
    }
    // Independent directory stream; does not move a caller's inventory cursor.
    // A cold metadata check, not part of payload copying or inference.
    for (index, entry) in rustix::fs::Dir::read_from(parent)?.enumerate() {
        if index >= max_entries {
            return Err(Errno::OVERFLOW);
        }
        if entry?.file_name() == name {
            return Ok(());
        }
    }
    Err(Errno::INVAL)
}

// Public Darwin filesec APIs, absent from libc's bindings.
const FILESEC_ACL: libc::c_int = 5;
// fstatx_np uses the inode64 ABI on Intel macOS.
unsafe extern "C" {
    fn filesec_init() -> *mut c_void;
    fn filesec_free(security: *mut c_void);
    #[cfg_attr(target_arch = "x86_64", link_name = "fstatx_np$INODE64")]
    fn fstatx_np(fd: libc::c_int, stat: *mut libc::stat, security: *mut c_void) -> libc::c_int;
    fn filesec_query_property(
        security: *mut c_void,
        property: libc::c_int,
        present: *mut libc::c_int,
    ) -> libc::c_int;
}

/// Verify that POSIX mode bits are not extended by a Darwin ACL.
pub fn has_no_acl(file: &File) -> std::io::Result<bool> {
    // POSIX mode bits alone do not exclude Darwin extended access grants.
    // Require an explicit successful ACL-property query, not an errno guess.
    // SAFETY: opaque owned filesec object and valid C output pointers.
    Ok(unsafe {
        let security = filesec_init();
        if security.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let mut stat: libc::stat = zeroed();
        let mut present = -1;
        let status = fstatx_np(file.as_raw_fd(), &mut stat, security);
        let valid = status == 0
            && stat.st_nlink != 0
            && filesec_query_property(security, FILESEC_ACL, &mut present) == 0
            && present == 0;
        filesec_free(security);
        valid
    })
}

/// Only local APFS with enforced ownership can provide the endpoint namespace.
pub fn is_owned_apfs(file: &File) -> std::io::Result<bool> {
    let volume = rustix::fs::fstatfs(file)?;
    Ok(volume.f_flags & libc::MNT_LOCAL as u32 != 0
        && volume.f_flags & libc::MNT_IGNORE_OWNERSHIP as u32 == 0
        && volume.f_fstypename[..5] == [b'a' as _, b'p' as _, b'f' as _, b's' as _, 0])
}
