//! Darwin capability metadata; never resolve a descriptor back to a pathname.
use super::*;
use std::{
    ffi::c_void,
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

pub(super) fn require_private(file: &File) -> Result<()> {
    let volume = local_volume(file.as_fd())?;
    if fsid(volume.f_fsid) == 0
        || volume.f_fstypename[..5] != [b'a' as _, b'p' as _, b'f' as _, b's' as _, 0]
    {
        return Err(Error::Unsupported(
            "macOS writable cache requires local APFS".into(),
        ));
    }
    // POSIX mode bits alone do not exclude Darwin extended access grants.
    // Require an explicit successful ACL-property query, not an errno guess.
    // SAFETY: opaque owned filesec object and valid C output pointers.
    let private = unsafe {
        let security = filesec_init();
        if security.is_null() {
            return Err(std::io::Error::last_os_error().into());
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
    };
    if !private {
        return Err(Error::Unsupported(
            "macOS cache requires verified owner-private permissions without extended ACLs".into(),
        ));
    }
    Ok(())
}
