//! Darwin capability metadata; never resolve a descriptor back to a pathname.
use super::*;
use std::{
    mem::{size_of, zeroed},
    os::fd::AsRawFd,
};

// Darwin statfs supplies a two-word filesystem identifier, including for
// separate volumes with the same filesystem kind.
fn fsid(value: libc::fsid_t) -> u64 {
    // SAFETY: Darwin fsid_t is exactly two i32 words (repr C), no padding.
    // Preserve all bits; the value is an opaque comparison key.
    unsafe { std::mem::transmute(value) }
}

fn local_volume(file: BorrowedFd<'_>) -> Result<fs::StatFs> {
    let stat = os(fs::fstatfs(file))?;
    if stat.f_flags & libc::MNT_LOCAL as u32 == 0
        || stat.f_flags & libc::MNT_IGNORE_OWNERSHIP as u32 != 0
    {
        return Err(Error::Unsupported(
            "cache requires a local volume with ownership enforced".into(),
        ));
    }
    Ok(stat)
}

pub(super) fn allocation_profile(file: &File) -> Result<(u64, u64)> {
    // Darwin statvfs.f_bsize is statfs.f_iosize (preferred I/O), not allocation.
    // statfs.f_bsize is the fundamental block size, also exposed as statvfs.f_frsize.
    let unit = u64::from(local_volume(file.as_fd())?.f_bsize);
    Ok((unit, unit))
}

pub(crate) fn mount_id(file: BorrowedFd<'_>) -> Result<u64> {
    let id = fsid(local_volume(file)?.f_fsid);
    if id == 0 {
        return Err(Error::Unsupported(
            "cache requires readable filesystem identity".into(),
        ));
    }
    Ok(id)
}

pub(crate) fn require_mount_at(parent: &File, name: &CStr, expected: u64) -> Result<()> {
    #[repr(C)]
    struct Attributes {
        length: u32,
        filesystem: libc::fsid_t,
    }
    // SAFETY: integer-only C structures; request one fixed-size attribute.
    let mut request: libc::attrlist = unsafe { zeroed() };
    request.bitmapcount = libc::ATTR_BIT_MAP_COUNT;
    request.commonattr = libc::ATTR_CMN_FSID;
    let mut result: Attributes = unsafe { zeroed() };
    // SAFETY: borrowed directory descriptor, NUL-terminated leaf, bounded
    // writable request/output. NOFOLLOW observes a symlink's own filesystem.
    let status = unsafe {
        libc::getattrlistat(
            parent.as_raw_fd(),
            name.as_ptr(),
            (&mut request as *mut libc::attrlist).cast(),
            (&mut result as *mut Attributes).cast(),
            size_of::<Attributes>(),
            libc::FSOPT_NOFOLLOW.into(),
        )
    };
    if status != 0 || result.length as usize != size_of::<Attributes>() {
        return Err(Error::Unsupported(
            "cache requires readable named filesystem identity".into(),
        ));
    }
    if fsid(result.filesystem) != expected {
        return Err(Error::Unsupported(
            "cache operation refused to cross a mount boundary".into(),
        ));
    }
    Ok(())
}

pub(super) fn require_private(file: &File) -> Result<()> {
    let volume = local_volume(file.as_fd())?;
    if fsid(volume.f_fsid) == 0
        || volume.f_fstypename[..5] != [b'a' as _, b'p' as _, b'f' as _, b's' as _, 0]
    {
        return Err(Error::Unsupported(
            "macOS writable cache requires local APFS".into(),
        ));
    }
    let private = zerogravity_core::darwin_filesystem::has_no_acl(file)?;
    if !private {
        return Err(Error::Unsupported(
            "macOS cache requires verified owner-private permissions without extended ACLs".into(),
        ));
    }
    Ok(())
}
