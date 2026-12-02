//! Owner-only protected DACLs for newly created native objects. Existing
//! objects are inspected through their handle and never repaired implicitly.
use super::bool_result;
use std::{
    ffi::c_void,
    fs::File,
    io,
    mem::{offset_of, size_of},
    os::windows::io::{AsHandle, AsRawHandle, BorrowedHandle, FromRawHandle, OwnedHandle},
    ptr::null_mut,
};
use windows_sys::Win32::{
    Foundation::*,
    Security::{
        Authorization::{GetSecurityInfo, SE_FILE_OBJECT, SE_KERNEL_OBJECT, SE_OBJECT_TYPE},
        *,
    },
    Storage::FileSystem::FILE_ALL_ACCESS,
    System::{
        SystemServices::{ACCESS_ALLOWED_ACE_TYPE, SECURITY_DESCRIPTOR_REVISION},
        Threading::{GetCurrentProcess, GetCurrentThread, OpenProcessToken, OpenThreadToken},
    },
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrivateOwner {
    sid: [u32; 17],
}
struct LocalSecurity(PSECURITY_DESCRIPTOR);
impl Drop for LocalSecurity {
    fn drop(&mut self) {
        // SAFETY: GetSecurityInfo allocated this descriptor using LocalAlloc.
        if !self.0.is_null() {
            unsafe {
                LocalFree(self.0);
            }
        }
    }
}
impl PrivateOwner {
    /// Effective token identity, not a user name or untrusted environment.
    pub fn current() -> io::Result<Self> {
        let mut token = null_mut();
        // SAFETY: pseudohandles remain valid; successful calls own a token.
        unsafe {
            if OpenThreadToken(GetCurrentThread(), TOKEN_QUERY, 1, &mut token) == 0 {
                let error = io::Error::last_os_error();
                if error.raw_os_error() != Some(ERROR_NO_TOKEN as i32) {
                    return Err(error);
                }
                bool_result(OpenProcessToken(
                    GetCurrentProcess(),
                    TOKEN_QUERY,
                    &mut token,
                ))?;
            }
            let token = OwnedHandle::from_raw_handle(token);
            let mut buffer = [0usize; 32];
            let mut length = 0;
            bool_result(GetTokenInformation(
                token.as_raw_handle(),
                TokenUser,
                buffer.as_mut_ptr().cast(),
                size_of_val(&buffer) as u32,
                &mut length,
            ))?;
            if length as usize > size_of_val(&buffer) || (length as usize) < size_of::<TOKEN_USER>()
            {
                return Err(io::Error::other("invalid Windows token user"));
            }
            let user = &*buffer.as_ptr().cast::<TOKEN_USER>();
            let mut owner = Self { sid: [0; 17] };
            bool_result(CopySid(
                SECURITY_MAX_SID_SIZE,
                owner.sid.as_mut_ptr().cast(),
                user.User.Sid,
            ))?;
            Ok(owner)
        }
    }
    fn sid(&self) -> PSID {
        self.sid.as_ptr().cast_mut().cast()
    }
    /// Binary SID for naming an object in this user's scope. A name alone
    /// never authenticates the object; verify the handle after opening it.
    pub fn sid_bytes(&self) -> &[u8] {
        // SAFETY: CopySid initialized a valid SID in this aligned, owned buffer.
        unsafe { std::slice::from_raw_parts(self.sid().cast(), GetLengthSid(self.sid()) as usize) }
    }
    pub fn with_descriptor<T>(
        &self,
        call: impl FnOnce(*const SECURITY_DESCRIPTOR) -> io::Result<T>,
    ) -> io::Result<T> {
        let mut acl_storage = [0u32; 32];
        let acl = acl_storage.as_mut_ptr().cast::<ACL>();
        let mut descriptor = SECURITY_DESCRIPTOR::default();
        // SAFETY: stack buffers are aligned, sufficient for one maximum-size
        // SID/ACE, and live throughout the synchronous caller's use.
        unsafe {
            bool_result(InitializeAcl(
                acl,
                size_of_val(&acl_storage) as u32,
                ACL_REVISION,
            ))?;
            bool_result(AddAccessAllowedAce(
                acl,
                ACL_REVISION,
                FILE_ALL_ACCESS,
                self.sid(),
            ))?;
            bool_result(InitializeSecurityDescriptor(
                (&mut descriptor as *mut SECURITY_DESCRIPTOR).cast(),
                SECURITY_DESCRIPTOR_REVISION,
            ))?;
            bool_result(SetSecurityDescriptorOwner(
                (&mut descriptor as *mut SECURITY_DESCRIPTOR).cast(),
                self.sid(),
                0,
            ))?;
            bool_result(SetSecurityDescriptorDacl(
                (&mut descriptor as *mut SECURITY_DESCRIPTOR).cast(),
                1,
                acl,
                0,
            ))?;
            bool_result(SetSecurityDescriptorControl(
                (&mut descriptor as *mut SECURITY_DESCRIPTOR).cast(),
                SE_DACL_PROTECTED,
                SE_DACL_PROTECTED,
            ))?;
        }
        call(&descriptor)
    }

    /// Refuse null/unprotected DACLs, other owners and any grant to another
    /// principal. This checks the actual object, never its path or mode bits.
    pub fn require_private(&self, file: &File) -> io::Result<()> {
        self.require_private_object(file.as_handle(), SE_FILE_OBJECT)
    }

    /// Check the owner and DACL on the held end of a named pipe.
    pub fn require_private_pipe(&self, pipe: BorrowedHandle<'_>) -> io::Result<()> {
        self.require_private_object(pipe, SE_KERNEL_OBJECT)
    }

    fn require_private_object(
        &self,
        handle: BorrowedHandle<'_>,
        object_type: SE_OBJECT_TYPE,
    ) -> io::Result<()> {
        let mut owner = null_mut();
        let mut acl = null_mut();
        let mut descriptor = LocalSecurity(null_mut());
        let denied = || {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                "Windows object is not owner-private",
            )
        };
        // SAFETY: GetSecurityInfo supplies pointers into its owned, valid
        // descriptor allocation. All inspection completes before LocalFree.
        unsafe {
            let result = GetSecurityInfo(
                handle.as_raw_handle(),
                object_type,
                OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                &mut owner,
                null_mut(),
                &mut acl,
                null_mut(),
                &mut descriptor.0,
            );
            if result != ERROR_SUCCESS {
                return Err(io::Error::from_raw_os_error(result as i32));
            }
            if owner.is_null() || EqualSid(owner, self.sid()) == 0 || acl.is_null() {
                return Err(denied());
            }
            let mut control = 0;
            let mut revision = 0;
            bool_result(GetSecurityDescriptorControl(
                descriptor.0,
                &mut control,
                &mut revision,
            ))?;
            if control & SE_DACL_PROTECTED == 0 {
                return Err(denied());
            }
            let mut info = ACL_SIZE_INFORMATION::default();
            bool_result(GetAclInformation(
                acl,
                (&mut info as *mut ACL_SIZE_INFORMATION).cast(),
                size_of::<ACL_SIZE_INFORMATION>() as u32,
                AclSizeInformation,
            ))?;
            if info.AceCount == 0 {
                return Err(denied());
            }
            for index in 0..info.AceCount {
                let mut ace: *mut c_void = null_mut();
                bool_result(GetAce(acl, index, &mut ace))?;
                if ace.is_null() {
                    return Err(denied());
                }
                let header = &*ace.cast::<ACE_HEADER>();
                const SID_START: usize = offset_of!(ACCESS_ALLOWED_ACE, SidStart);
                const SID_HEADER: usize = 8;
                let ace_bytes = header.AceSize as usize;
                if u32::from(header.AceType) != ACCESS_ALLOWED_ACE_TYPE
                    || ace_bytes < SID_START + SID_HEADER
                {
                    return Err(denied());
                }
                let sid = ace.cast::<u8>().add(SID_START);
                let subauthorities = *sid.add(1) as usize;
                if subauthorities > 15 || SID_START + SID_HEADER + 4 * subauthorities > ace_bytes {
                    return Err(denied());
                }
                if IsValidSid(sid.cast()) == 0 || EqualSid(sid.cast(), self.sid()) == 0 {
                    return Err(denied());
                }
            }
        }
        Ok(())
    }
}
