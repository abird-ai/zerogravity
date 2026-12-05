//! Windows handle-relative filesystem capabilities. No pathname recovery,
//! implicit ACL repair, reparse traversal, or copy/delete rename emulation.

mod security;
pub use security::PrivateOwner;

use std::{
    ffi::{OsStr, OsString, c_void},
    fs::{File, OpenOptions},
    io,
    mem::{offset_of, size_of},
    os::windows::{
        ffi::{OsStrExt, OsStringExt},
        fs::OpenOptionsExt,
        io::{AsRawHandle, FromRawHandle},
    },
    path::{Component, Components, Path, Prefix},
    ptr::{null, null_mut},
};
use windows_sys::Wdk::{
    Foundation::OBJECT_ATTRIBUTES,
    Storage::FileSystem::*,
    System::SystemServices::{
        FILE_FS_DEVICE_INFORMATION, FILE_FS_SIZE_INFORMATION, FILE_REMOTE_DEVICE,
    },
};
use windows_sys::Win32::{
    Foundation::*,
    Storage::FileSystem::*,
    System::{
        IO::{IO_STATUS_BLOCK, OVERLAPPED, OVERLAPPED_0, OVERLAPPED_0_0},
        SystemServices::{FILE_PERSISTENT_ACLS, FILE_SUPPORTS_HARD_LINKS},
    },
};

const SHARE: u32 = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
const FLAGS: u32 = FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT;
const READ: u32 = FILE_GENERIC_READ | FILE_TRAVERSE;
const META: u32 = READ_CONTROL | FILE_READ_ATTRIBUTES | SYNCHRONIZE;

fn unsupported(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, message)
}
fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
// Keep conditional OS errors (e.g. lookup miss and collision) untouched. On a
// denied cache operation retain the original OS error as the diagnostic source.
fn denied_at(operation: &'static str) -> impl FnOnce(io::Error) -> io::Error {
    #[derive(Debug)]
    struct Denied(&'static str, io::Error);
    impl std::fmt::Display for Denied {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "{}: {}", self.0, self.1)
        }
    }
    impl std::error::Error for Denied {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            Some(&self.1)
        }
    }
    move |error| {
        if error.raw_os_error() == Some(ERROR_ACCESS_DENIED as i32) {
            io::Error::new(error.kind(), Denied(operation, error))
        } else {
            error
        }
    }
}
fn status(value: NTSTATUS) -> io::Result<()> {
    if value == STATUS_SUCCESS {
        Ok(())
    } else {
        // SAFETY: pure conversion of an NT status code.
        Err(io::Error::from_raw_os_error(
            unsafe { RtlNtStatusToDosError(value) } as i32,
        ))
    }
}
fn bool_result(value: windows_sys::core::BOOL) -> io::Result<()> {
    if value != 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

// Restrict the Win32 spelling surface without altering logical manifest bytes.
// Native relative NT opens also bypass DOS device/path resolution.
fn leaf(name: &OsStr) -> io::Result<Vec<u16>> {
    let name = name
        .to_str()
        .ok_or_else(|| invalid("non-Unicode Windows entry name"))?;
    if name.is_empty()
        || matches!(name, "." | "..")
        || name.ends_with(['.', ' '])
        || name.chars().any(|c| {
            c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
        })
    {
        return Err(invalid("invalid Windows filesystem leaf"));
    }
    let stem = name
        .split('.')
        .next()
        .unwrap_or("")
        .trim_end_matches(' ')
        .to_ascii_uppercase();
    if matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || ["COM", "LPT"].iter().any(|prefix| {
        stem.strip_prefix(prefix).is_some_and(|n| {
            matches!(
                n,
                "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            )
        })
    }) {
        return Err(invalid("reserved Windows filesystem leaf"));
    }
    let wide: Vec<_> = OsStr::new(name).encode_wide().collect();
    if wide.len() > 255 {
        return Err(invalid("Windows filesystem leaf exceeds bound"));
    }
    Ok(wide)
}
fn unicode(name: &mut [u16]) -> UNICODE_STRING {
    let len = (name.len() * 2) as u16;
    UNICODE_STRING {
        Length: len,
        MaximumLength: len,
        Buffer: name.as_mut_ptr(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileInfo {
    pub identity: (u64, u64),
    pub bytes: u64,
    pub allocated_bytes: u64,
    pub links: u32,
    pub directory: bool,
    pub modified: i64,
    pub changed: i64,
}

fn query<T: Default>(file: &File, class: FILE_INFO_BY_HANDLE_CLASS) -> io::Result<T> {
    let mut value = T::default();
    // SAFETY: the caller supplies the matching fixed-size native record.
    bool_result(unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            class,
            (&mut value as *mut T).cast(),
            size_of::<T>() as u32,
        )
    })?;
    Ok(value)
}

fn disk_info(file: &File) -> io::Result<FILE_STANDARD_INFO> {
    // SAFETY: a live handle; no path lookup.
    if unsafe { GetFileType(file.as_raw_handle()) } != FILE_TYPE_DISK {
        return Err(unsupported("Windows filesystem requires a disk file"));
    }
    let tag: FILE_ATTRIBUTE_TAG_INFO = query(file, FileAttributeTagInfo)?;
    if tag.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(invalid("Windows reparse point refused"));
    }
    let standard: FILE_STANDARD_INFO = query(file, FileStandardInfo)?;
    if standard.DeletePending
        || standard.NumberOfLinks == 0
        || standard.EndOfFile < 0
        || standard.AllocationSize < 0
    {
        return Err(invalid("Windows file is not a live bound object"));
    }
    Ok(standard)
}

pub fn metadata(file: &File) -> io::Result<FileInfo> {
    let standard = disk_info(file)?;
    let id: FILE_ID_INFO = query(file, FileIdInfo)?;
    // NTFS IDs are 64 bits. Do not fold an unrelated 128-bit filesystem ID.
    let bytes = id.FileId.Identifier;
    let inode = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    if id.VolumeSerialNumber == 0 || inode == 0 || bytes[8..] != [0; 8] {
        return Err(unsupported(
            "Windows filesystem requires a readable NTFS file identity",
        ));
    }
    let basic: FILE_BASIC_INFO = query(file, FileBasicInfo)?;
    Ok(FileInfo {
        identity: (id.VolumeSerialNumber, inode),
        bytes: standard.EndOfFile as u64,
        allocated_bytes: standard.AllocationSize as u64,
        links: standard.NumberOfLinks,
        directory: standard.Directory,
        modified: basic.LastWriteTime,
        changed: basic.ChangeTime,
    })
}

fn volume_query<T: Default>(file: &File, class: FS_INFORMATION_CLASS) -> io::Result<T> {
    let mut value = T::default();
    let mut ios = IO_STATUS_BLOCK::default();
    // SAFETY: synchronous disk handle, exact native record and output status.
    status(unsafe {
        NtQueryVolumeInformationFile(
            file.as_raw_handle(),
            &mut ios,
            (&mut value as *mut T).cast(),
            size_of::<T>() as u32,
            class,
        )
    })?;
    if ios.Information < size_of::<T>() {
        return Err(invalid("short Windows volume information"));
    }
    Ok(value)
}

/// Local NTFS with persistent ACLs and hardlinks. Returns its allocation unit.
///
/// # Safety
/// The handle must have synchronous I/O mode (as returned by volume_root
/// or open_child). Native queries must not pend past the stack status record.
pub unsafe fn allocation_unit(file: &File) -> io::Result<u64> {
    let device: FILE_FS_DEVICE_INFORMATION = volume_query(file, FileFsDeviceInformation)?;
    if device.DeviceType != FILE_DEVICE_DISK || device.Characteristics & FILE_REMOTE_DEVICE != 0 {
        return Err(unsupported("Windows filesystem requires a local disk"));
    }
    let mut name = [0u16; 32];
    let mut flags = 0;
    // SAFETY: live handle and bounded output storage; unused outputs are null.
    bool_result(unsafe {
        GetVolumeInformationByHandleW(
            file.as_raw_handle(),
            null_mut(),
            0,
            null_mut(),
            null_mut(),
            &mut flags,
            name.as_mut_ptr(),
            name.len() as u32,
        )
    })?;
    if name[..5] != [78, 84, 70, 83, 0]
        || flags & (FILE_PERSISTENT_ACLS | FILE_SUPPORTS_HARD_LINKS)
            != (FILE_PERSISTENT_ACLS | FILE_SUPPORTS_HARD_LINKS)
    {
        return Err(unsupported(
            "Windows filesystem requires local NTFS with ACLs and hardlinks",
        ));
    }
    let size: FILE_FS_SIZE_INFORMATION = volume_query(file, FileFsSizeInformation)?;
    let unit = u64::from(size.SectorsPerAllocationUnit) * u64::from(size.BytesPerSector);
    if unit == 0 || !unit.is_power_of_two() {
        return Err(unsupported(
            "Windows filesystem has unknown allocation geometry",
        ));
    }
    Ok(unit)
}

/// Open only the drive root by name. Every remaining path component must be
/// opened relative to its held parent. UNC/device paths are not local NTFS.
pub fn volume_root(path: &Path) -> io::Result<(File, Components<'_>)> {
    let (file, components) = open_drive(path).map_err(denied_at("open NTFS drive root"))?;
    // SAFETY: open_drive opens a synchronous directory handle.
    unsafe { allocation_unit(&file) }.map_err(denied_at("query NTFS volume"))?;
    if !metadata(&file)
        .map_err(denied_at("inspect NTFS drive root"))?
        .directory
    {
        return Err(invalid("Windows drive root is not a directory"));
    }
    Ok((file, components))
}

/// Drive root for handle-relative traversal without cache allocation policy.
pub fn drive_root(path: &Path) -> io::Result<(File, Components<'_>)> {
    let (file, components) = open_drive(path)?;
    if !disk_info(&file)?.Directory {
        return Err(invalid("Windows drive root is not a directory"));
    }
    Ok((file, components))
}

fn open_drive(path: &Path) -> io::Result<(File, Components<'_>)> {
    let mut components = path.components();
    let Some(Component::Prefix(prefix)) = components.next() else {
        return Err(invalid(
            "Windows filesystem requires an absolute drive path",
        ));
    };
    let drive = match prefix.kind() {
        Prefix::Disk(drive) | Prefix::VerbatimDisk(drive) => drive,
        _ => {
            return Err(unsupported(
                "Windows filesystem requires a local drive path",
            ));
        }
    };
    if components.next() != Some(Component::RootDir) {
        return Err(invalid(
            "Windows filesystem requires an absolute drive path",
        ));
    }
    let root = format!("{}:\\", char::from(drive));
    let file = OpenOptions::new()
        .read(true)
        .access_mode(READ)
        .share_mode(SHARE)
        .custom_flags(FLAGS)
        .open(root)?;
    Ok((file, components))
}

fn reopen(file: &File, access: u32) -> io::Result<File> {
    // SAFETY: ReOpenFile uses the exact existing file object, not a pathname.
    let handle = unsafe { ReOpenFile(file.as_raw_handle(), access, SHARE, FLAGS) };
    if handle == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: successful call returned one newly owned handle.
    Ok(unsafe { File::from_raw_handle(handle) })
}

// An empty NT name reopens the object relative to its own handle. Select a
// directory explicitly (including the drive root), never a volume/device open.
fn reopen_directory(directory: &File, access: u32) -> io::Result<File> {
    let name = UNICODE_STRING::default();
    let attributes = OBJECT_ATTRIBUTES {
        Length: size_of::<OBJECT_ATTRIBUTES>() as u32,
        RootDirectory: directory.as_raw_handle(),
        ObjectName: &name,
        Attributes: OBJ_DONT_REPARSE,
        ..Default::default()
    };
    let mut handle = null_mut();
    let mut ios = IO_STATUS_BLOCK::default();
    // SAFETY: live directory and name; synchronous open returns one owned handle.
    status(unsafe {
        NtOpenFile(
            &mut handle,
            access | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
            &attributes,
            &mut ios,
            SHARE,
            FILE_DIRECTORY_FILE | FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT,
        )
    })?;
    let reopened = unsafe { File::from_raw_handle(handle) };
    if metadata(&reopened)?.identity != metadata(directory)?.identity {
        return Err(invalid("Windows directory capability changed"));
    }
    Ok(reopened)
}

/// Independent synchronous cursor on the same held inode. Used for positioned
/// readers; File::try_clone would share the Windows file pointer.
pub fn reopen_reader(file: &File) -> io::Result<File> {
    let reader = reopen(file, FILE_GENERIC_READ)?;
    // Some filesystem implementations can resolve a replaced name on reopen.
    // Compare full IDs; standalone readers do not require NTFS cache admission.
    let original: FILE_ID_INFO = query(file, FileIdInfo)?;
    let current: FILE_ID_INFO = query(&reader, FileIdInfo)?;
    if original.VolumeSerialNumber == 0
        || original.FileId.Identifier == [0; 16]
        || original.VolumeSerialNumber != current.VolumeSerialNumber
        || original.FileId.Identifier != current.FileId.Identifier
    {
        return Err(invalid(
            "Windows reopened file identity changed or unavailable",
        ));
    }
    Ok(reader)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenKind {
    Directory,
    File,
    Either,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
    ReadWrite,
    ReadWriteDelete,
    ReadAppend,
    ReadDelete,
    Metadata,
    Delete,
}

impl Access {
    fn mask(self) -> u32 {
        match self {
            Self::Read => READ,
            Self::Write => FILE_GENERIC_WRITE | META,
            Self::ReadAppend => FILE_GENERIC_READ | (FILE_GENERIC_WRITE & !FILE_WRITE_DATA),
            Self::ReadDelete => READ | DELETE,
            Self::ReadWrite => READ | FILE_GENERIC_WRITE,
            Self::ReadWriteDelete => READ | FILE_GENERIC_WRITE | DELETE,
            Self::Metadata => META,
            Self::Delete => META | DELETE | FILE_WRITE_ATTRIBUTES,
        }
    }
}

/// Existing-object open is no-follow and exact-name checked. Creation is
/// exclusive, unless the caller explicitly opens a stable lock inode.
pub fn open_child(
    parent: &File,
    name: &OsStr,
    kind: OpenKind,
    access: Access,
    create: Option<&PrivateOwner>,
    open_or_create: bool,
) -> io::Result<File> {
    let mut wide = leaf(name)?;
    let file = relative_open(
        parent,
        &mut wide,
        kind,
        access,
        create,
        open_or_create,
        SHARE,
    )
    .map_err(denied_at("NtCreateFile (cache child)"))?;
    let info = metadata(&file).map_err(denied_at("inspect NTFS cache child"))?;
    require_kind(kind, info.directory)?;
    require_entry(parent, name, wide, info.identity.1)?;
    Ok(file)
}

// Long-name directory record, not a short DOS name or folded lookup.
fn require_entry(parent: &File, name: &OsStr, wide: Vec<u16>, inode: u64) -> io::Result<()> {
    for entry in Entries::new(parent, Some(wide))? {
        let entry = entry?;
        if entry.name == name && entry.inode == inode {
            return Ok(());
        }
    }
    Err(invalid(
        "Windows filesystem entry spelling or identity changed",
    ))
}

/// Open a synchronous, no-follow disk entry without sharing rename/delete.
/// The handle pins the opened object; unlike the cache this needs no NTFS ID.
pub fn open_pinned(
    parent: &File,
    name: &OsStr,
    kind: OpenKind,
    access: Access,
    create: Option<&PrivateOwner>,
    open_or_create: bool,
) -> io::Result<File> {
    let file = relative_open(
        parent,
        &mut leaf(name)?,
        kind,
        access,
        create,
        open_or_create,
        // Retiring directories/markers must not outlive their final close.
        if access == Access::ReadDelete {
            0
        } else {
            FILE_SHARE_READ | FILE_SHARE_WRITE
        },
    )?;
    require_kind(kind, disk_info(&file)?.Directory)?;
    Ok(file)
}

fn relative_open(
    parent: &File,
    wide: &mut [u16],
    kind: OpenKind,
    access: Access,
    create: Option<&PrivateOwner>,
    open_or_create: bool,
    share: u32,
) -> io::Result<File> {
    let name = unicode(wide);
    let disposition = if create.is_some() {
        if open_or_create {
            FILE_OPEN_IF
        } else {
            FILE_CREATE
        }
    } else {
        FILE_OPEN
    };
    let write_through =
        if access == Access::Delete || (create.is_some() && kind == OpenKind::Directory) {
            FILE_WRITE_THROUGH
        } else {
            0
        };
    let options = write_through
        | FILE_SYNCHRONOUS_IO_NONALERT
        | FILE_OPEN_REPARSE_POINT
        | if create.is_some() {
            match kind {
                OpenKind::Directory => FILE_DIRECTORY_FILE,
                OpenKind::File => FILE_NON_DIRECTORY_FILE,
                OpenKind::Either => return Err(invalid("creation requires a file kind")),
            }
        } else {
            0
        };
    let open =
        |descriptor: *const windows_sys::Win32::Security::SECURITY_DESCRIPTOR| -> io::Result<File> {
            let attributes = OBJECT_ATTRIBUTES {
                Length: size_of::<OBJECT_ATTRIBUTES>() as u32,
                RootDirectory: parent.as_raw_handle(),
                ObjectName: &name,
                Attributes: OBJ_CASE_INSENSITIVE | OBJ_DONT_REPARSE,
                SecurityDescriptor: descriptor,
                SecurityQualityOfService: null(),
            };
            let mut ios = IO_STATUS_BLOCK::default();
            let mut handle = null_mut();
            // SAFETY: synchronous relative open of a single checked leaf. All
            // referenced storage remains live through the call.
            status(unsafe {
                NtCreateFile(
                    &mut handle,
                    access.mask(),
                    &attributes,
                    &mut ios,
                    null(),
                    FILE_ATTRIBUTE_NORMAL,
                    share,
                    disposition,
                    options,
                    null(),
                    0,
                )
            })?;
            // SAFETY: NtCreateFile transferred one owned handle.
            Ok(unsafe { File::from_raw_handle(handle) })
        };
    match create {
        Some(owner) => owner.with_descriptor(open),
        None => open(null()),
    }
}

fn require_kind(kind: OpenKind, directory: bool) -> io::Result<()> {
    if (kind == OpenKind::Directory && !directory) || (kind == OpenKind::File && directory) {
        return Err(invalid("Windows filesystem entry kind mismatch"));
    }
    Ok(())
}

#[derive(Debug)]
pub struct Entry {
    pub name: OsString,
    pub inode: u64,
}
/// Bounded native directory stream, with an independent enumeration cursor.
pub struct Entries {
    directory: File,
    filter: Option<Vec<u16>>,
    buffer: Box<[u64]>,
    used: usize,
    offset: usize,
    first: bool,
    done: bool,
}
impl Entries {
    pub fn read(directory: &File) -> io::Result<Self> {
        Self::new(directory, None)
    }

    fn new(directory: &File, filter: Option<Vec<u16>>) -> io::Result<Self> {
        let cursor = reopen_directory(directory, FILE_LIST_DIRECTORY)
            .map_err(denied_at("reopen NTFS directory for enumeration"))?;
        Ok(Self::from_handle(cursor, filter))
    }

    /// Owned synchronous directory cursor. The caller must not enumerate a
    /// duplicate handle concurrently (duplicates share their cursor).
    /// # Safety
    /// `directory` must be synchronous; native queries borrow stack storage.
    pub unsafe fn from_directory(directory: File) -> Self {
        Self::from_handle(directory, None)
    }

    fn from_handle(directory: File, filter: Option<Vec<u16>>) -> Self {
        let words = if filter.is_some() { 128 } else { 8192 };
        Self {
            directory,
            filter,
            buffer: vec![0; words].into_boxed_slice(),
            used: 0,
            offset: 0,
            first: true,
            done: false,
        }
    }
    fn refill(&mut self) -> io::Result<bool> {
        let mut ios = IO_STATUS_BLOCK::default();
        let mut name = self.filter.as_deref_mut().map(unicode);
        // SAFETY: synchronous directory handle, aligned bounded buffer and
        // optional live filter. The cursor is private to this reopened handle.
        let result = unsafe {
            NtQueryDirectoryFile(
                self.directory.as_raw_handle(),
                null_mut(),
                None,
                null(),
                &mut ios,
                self.buffer.as_mut_ptr().cast(),
                size_of_val(self.buffer.as_ref()) as u32,
                FileIdBothDirectoryInformation,
                false,
                name.as_mut().map_or(null(), |n| n),
                self.first,
            )
        };
        self.first = false;
        if matches!(result, STATUS_NO_MORE_FILES | STATUS_NO_SUCH_FILE) {
            return Ok(false);
        }
        status(result).map_err(denied_at("NtQueryDirectoryFile"))?;
        self.used = ios.Information;
        self.offset = 0;
        if self.used == 0 || self.used > size_of_val(self.buffer.as_ref()) {
            return Err(invalid("invalid Windows directory batch length"));
        }
        Ok(true)
    }
    fn next_entry(&mut self) -> io::Result<Option<Entry>> {
        if self.offset == self.used && !self.refill()? {
            return Ok(None);
        }
        const HEADER: usize = offset_of!(FILE_ID_BOTH_DIR_INFORMATION, FileName);
        let remaining = self.used - self.offset;
        if remaining < HEADER
            || !self.offset.is_multiple_of(8)
            || self.offset + size_of::<FILE_ID_BOTH_DIR_INFORMATION>()
                > size_of_val(self.buffer.as_ref())
        {
            return Err(invalid("invalid Windows directory entry header"));
        }
        // SAFETY: aligned record header within initialized buffer; the
        // variable name is read only after checking its byte extent.
        let record = unsafe {
            &*self
                .buffer
                .as_ptr()
                .cast::<u8>()
                .add(self.offset)
                .cast::<FILE_ID_BOTH_DIR_INFORMATION>()
        };
        let bytes = record.FileNameLength as usize;
        let next = record.NextEntryOffset as usize;
        let extent = if next == 0 { remaining } else { next };
        if bytes == 0
            || !bytes.is_multiple_of(2)
            || bytes > 510
            || extent > remaining
            || HEADER + bytes > extent
        {
            return Err(invalid("invalid Windows directory name extent"));
        }
        let pointer = unsafe {
            self.buffer
                .as_ptr()
                .cast::<u8>()
                .add(self.offset + HEADER)
                .cast::<u16>()
        };
        let name = OsString::from_wide(unsafe { std::slice::from_raw_parts(pointer, bytes / 2) });
        let inode = record.FileId as u64;
        self.offset += extent;
        Ok(Some(Entry { name, inode }))
    }
}
impl Iterator for Entries {
    type Item = io::Result<Entry>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        match self.next_entry() {
            Ok(Some(entry)) => Some(Ok(entry)),
            Ok(None) => {
                self.done = true;
                None
            }
            Err(error) => {
                self.done = true;
                Some(Err(error))
            }
        }
    }
}

/// A cooperative byte-range pin outside the representable cache extent.
/// No unlock is issued on wrapper drop; kernel handle lifetime owns the pin.
/// # Safety
/// The file must be opened for synchronous I/O; an overlapped operation
/// could retain the stack OVERLAPPED after this call returns.
pub unsafe fn try_lock(file: &File, exclusive: bool) -> io::Result<bool> {
    let mut offset = OVERLAPPED {
        Anonymous: OVERLAPPED_0 {
            Anonymous: OVERLAPPED_0_0 {
                Offset: u32::MAX - 1,
                OffsetHigh: i32::MAX as u32,
            },
        },
        ..Default::default()
    };
    // SAFETY: synchronous file and live OVERLAPPED specifying one byte.
    if unsafe {
        LockFileEx(
            file.as_raw_handle(),
            LOCKFILE_FAIL_IMMEDIATELY
                | if exclusive {
                    LOCKFILE_EXCLUSIVE_LOCK
                } else {
                    0
                },
            0,
            1,
            0,
            &mut offset,
        )
    } != 0
    {
        return Ok(true);
    }
    let error = io::Error::last_os_error();
    if error.raw_os_error() == Some(ERROR_LOCK_VIOLATION as i32) {
        Ok(false)
    } else {
        Err(error)
    }
}

pub fn sync_directory(directory: &File) -> io::Result<()> {
    // Normal metadata+storage flush. Do not pretend unsupported directory
    // durability succeeded, and do not require a privileged volume flush.
    reopen_directory(directory, FILE_ADD_FILE)
        .map_err(denied_at("reopen NTFS directory for flush"))?
        .sync_all()
        .map_err(denied_at("flush NTFS directory"))
}

/// Handle-relative no-replace hardlink or native atomic rename. The caller
/// has already opened and checked the exact source name and parent.
///
/// # Safety
/// The source must be a synchronous handle to the exact checked name,
/// opened with mutation access. No overlapped NT request may escape.
pub unsafe fn link_or_rename(
    source: &File,
    parent: &File,
    name: &OsStr,
    rename: bool,
    replace: bool,
) -> io::Result<()> {
    let wide = leaf(name)?;
    if replace && !rename {
        return Err(invalid("hardlink replacement is unsupported"));
    }
    let (class, flags) = match (rename, replace) {
        (true, true) => (
            FileRenameInformationEx,
            FILE_RENAME_REPLACE_IF_EXISTS | FILE_RENAME_POSIX_SEMANTICS,
        ),
        (true, false) => (FileRenameInformation, 0),
        (false, _) => (FileLinkInformation, 0),
    };
    // SAFETY: synchronous mutation handle and bounded leaf checked above.
    unsafe { set_name(source, parent, &wide, class, flags) }
}

/// Same-directory rename with ordinary Windows sharing semantics; no copy fallback.
///
/// # Safety
/// Source must be a synchronous mutation handle to the exact staged file.
pub unsafe fn rename_file(
    source: &File,
    parent: &File,
    name: &OsStr,
    replace: bool,
) -> io::Result<()> {
    let wide = leaf(name)?;
    // SAFETY: ordinary class uses the low byte as ReplaceIfExists.
    unsafe {
        set_name(
            source,
            parent,
            &wide,
            FileRenameInformation,
            u32::from(replace),
        )
    }
}

unsafe fn set_name(
    source: &File,
    parent: &File,
    wide: &[u16],
    class: FILE_INFORMATION_CLASS,
    flags: u32,
) -> io::Result<()> {
    // Both native records have the same header layout and variable UTF-16 leaf.
    const HEADER: usize = offset_of!(FILE_RENAME_INFORMATION, FileName);
    const _: () = assert!(HEADER == offset_of!(FILE_LINK_INFORMATION, FileName));
    let mut storage = [0u64; 72];
    let info = storage.as_mut_ptr().cast::<FILE_RENAME_INFORMATION>();
    // SAFETY: aligned storage for the header and <=255 UTF-16 units from leaf().
    unsafe {
        (*info).Anonymous.Flags = flags;
        (*info).RootDirectory = parent.as_raw_handle();
        (*info).FileNameLength = (wide.len() * 2) as u32;
        std::ptr::copy_nonoverlapping(
            wide.as_ptr(),
            storage.as_mut_ptr().cast::<u8>().add(HEADER).cast::<u16>(),
            wide.len(),
        );
        let mut ios = IO_STATUS_BLOCK::default();
        status(NtSetInformationFile(
            source.as_raw_handle(),
            &mut ios,
            info.cast::<c_void>(),
            (HEADER + wide.len() * 2).max(size_of::<FILE_RENAME_INFORMATION>()) as u32,
            class,
        ))
    }
}

/// Remove this exact opened name using NTFS POSIX-style disposition. Other
/// hardlinks are retained; close the supplied handle before reporting removal.
///
/// # Safety
/// The file must be a synchronous handle to the exact checked name,
/// opened with mutation access.
pub unsafe fn unlink(file: File) -> io::Result<()> {
    // SAFETY: synchronous DELETE handle required by caller.
    unsafe { posix_disposition(&file) }
}

unsafe fn posix_disposition(file: &File) -> io::Result<()> {
    let info = FILE_DISPOSITION_INFORMATION_EX {
        Flags: FILE_DISPOSITION_DELETE | FILE_DISPOSITION_POSIX_SEMANTICS,
    };
    let mut ios = IO_STATUS_BLOCK::default();
    // SAFETY: owned synchronous handle with DELETE access and exact record.
    status(unsafe {
        NtSetInformationFile(
            file.as_raw_handle(),
            &mut ios,
            (&info as *const FILE_DISPOSITION_INFORMATION_EX).cast(),
            size_of::<FILE_DISPOSITION_INFORMATION_EX>() as u32,
            FileDispositionInformationEx,
        )
    })
}

/// Remove the exact name. When POSIX disposition is unavailable, removal
/// may be pending until all other handles close (`false`).
/// # Safety
/// `file` must be a synchronous handle opened with DELETE access.
pub unsafe fn remove_name(file: File) -> io::Result<bool> {
    // SAFETY: same synchronous handle for both native calls.
    match unsafe { posix_disposition(&file) } {
        Ok(()) => return Ok(true),
        Err(error)
            if matches!(
                error.raw_os_error().map(|code| code as u32),
                Some(
                    ERROR_INVALID_FUNCTION
                        | ERROR_INVALID_PARAMETER
                        | ERROR_NOT_SUPPORTED
                        | ERROR_CALL_NOT_IMPLEMENTED
                )
            ) => {}
        Err(error) => return Err(error),
    }
    let info = FILE_DISPOSITION_INFORMATION { DeleteFile: true };
    let mut ios = IO_STATUS_BLOCK::default();
    status(unsafe {
        NtSetInformationFile(
            file.as_raw_handle(),
            &mut ios,
            (&info as *const FILE_DISPOSITION_INFORMATION).cast(),
            size_of_val(&info) as u32,
            FileDispositionInformation,
        )
    })?;
    Ok(false)
}

fn pin_exact_for_removal(
    parent: &File,
    name: &OsStr,
    kind: OpenKind,
) -> io::Result<(File, FileInfo)> {
    let file = open_pinned(parent, name, kind, Access::ReadDelete, None, false)?;
    let info = metadata(&file)?;
    require_entry(parent, name, leaf(name)?, info.identity.1)?;
    Ok((file, info))
}

/// Exclusive synchronous read/DELETE handle to the exact long name and inode.
pub fn open_exact_file_for_removal(parent: &File, name: &OsStr) -> io::Result<File> {
    Ok(pin_exact_for_removal(parent, name, OpenKind::File)?.0)
}

/// Retire only the empty directory still bound to this exact parent and name.
/// Consumes the original no-delete-share pin; other pins can prevent removal.
/// As with `remove_name`, `false` means legacy disposition was used.
pub fn remove_pinned_directory(parent: &File, name: &OsStr, pin: File) -> io::Result<bool> {
    // The pin itself forbids a DELETE reopen. Bridge its close with a live ID
    // witness: shares DELETE and requests no share-tracked data/delete access.
    let witness = reopen_directory(&pin, FILE_READ_ATTRIBUTES)?;
    drop(pin);
    let (file, info) = pin_exact_for_removal(parent, name, OpenKind::Directory)?;
    if info.identity != metadata(&witness)?.identity {
        return Err(invalid("Windows directory was replaced"));
    }
    drop(witness);
    // SAFETY: exclusive synchronous DELETE handle pins the checked name and ID.
    unsafe { remove_name(file) }
}

/// Pin an explicitly selected directory against rename/removal, with write
/// access for its eventual flush. No cache volume/allocation/name admission.
/// Missing write access fails before mutation; existing ACLs are not repaired.
pub fn open_pinned_directory(path: &Path) -> io::Result<File> {
    pin_directory(path, FILE_ADD_FILE)
}

/// Pin a parent for exclusive subdirectory creation and exact-name cleanup.
/// Require listing up front, before leaving anything in the namespace.
pub fn pin_subdirectory_parent(path: &Path) -> io::Result<File> {
    pin_directory(path, FILE_ADD_SUBDIRECTORY | FILE_LIST_DIRECTORY)
}

fn pin_directory(path: &Path, access: u32) -> io::Result<File> {
    let directory = OpenOptions::new()
        .access_mode(FILE_TRAVERSE | FILE_READ_ATTRIBUTES | SYNCHRONIZE | access)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)?;
    if !disk_info(&directory)?.Directory {
        return Err(invalid("parent is not a directory"));
    }
    Ok(directory)
}

/// Cooperative lock inode: no reparse traversal, rename/delete sharing or
/// hardlink redirection. Existing objects are inspected, never ACL-repaired.
pub fn open_lock_file(directory: &File, name: &OsStr) -> io::Result<File> {
    let owner = PrivateOwner::current()?;
    let file = open_pinned(
        directory,
        name,
        OpenKind::File,
        Access::ReadWrite,
        Some(&owner),
        true,
    )?;
    if disk_info(&file)?.NumberOfLinks != 1 {
        return Err(invalid("cooperative lock must have one link"));
    }
    Ok(file)
}

/// Exclusive creation with an owner-only DACL, checked on the actual handle.
/// Returns a synchronous, rename-capable file; the name must be a valid leaf.
pub fn create_private_file(directory: &File, name: &OsStr) -> io::Result<File> {
    let owner = PrivateOwner::current()?;
    let file = relative_open(
        directory,
        &mut leaf(name)?,
        OpenKind::File,
        Access::ReadWriteDelete,
        Some(&owner),
        false,
        SHARE,
    )?;
    if let Err(error) = owner.require_private(&file) {
        // SAFETY: newly created synchronous DELETE handle; cleanup the exact
        // object even when the filesystem did not honor its private descriptor.
        let _ = unsafe { remove_name(file) };
        return Err(error);
    }
    Ok(file)
}
