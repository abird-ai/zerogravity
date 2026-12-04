//! Native directory capabilities and cooperative stable-inode advisory locks.
//! No pathname reopening, source issuer, cache quota or publication authority.
#[cfg(unix)]
use crate::cache::fs::{self, AtFlags, FileType, FlockOperation, Mode, OFlags};
use crate::{Error, Result};
#[cfg(target_os = "linux")]
use rustix::fs::StatxFlags;
#[cfg(windows)]
use std::ffi::OsStr;
#[cfg(unix)]
use std::ffi::{CStr, OsStr};
use std::fs::File;
#[cfg(unix)]
use std::os::fd::{AsFd, BorrowedFd};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
#[cfg(windows)]
mod windows;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
#[cfg(windows)]
pub(crate) use windows::stamp;
#[cfg(windows)]
use windows::*;

const MAX_INVENTORY_PATH_BYTES: usize = 8 * 1024 * 1024;

/// Reserved top-level names for the human-only naming layer: durable human
/// claims, migration/recovery markers, and the disposable symlink projection.
/// Canonical cache authority never traverses, charges, selects, or trusts them.
/// The strict bootstrap walk still observes them before a protected policy is
/// established, so an untrusted policy-less cache cannot smuggle them in.
pub(crate) fn is_by_name_auxiliary(name: &str) -> bool {
    matches!(
        name,
        "by-name"
            | ".by-name.next"
            | ".by-name-state"
            | ".by-name-state.next"
            | ".by-name-initialized"
            | "by-name.json"
            | ".by-name.json.next"
    )
}

/// Native stat device/inode identity in the same representation as MetadataExt.
#[allow(clippy::unnecessary_cast)]
#[cfg(unix)]
pub(crate) fn stat_identity(stat: &fs::Stat) -> (u64, u64) {
    (stat.st_dev as u64, stat.st_ino as u64)
}

#[cfg(unix)]
fn os<T>(result: rustix::io::Result<T>) -> Result<T> {
    result.map_err(|error| std::io::Error::from(error).into())
}

/// Mount identity for an already-open capability. Device numbers alone
/// do not distinguish bind mounts, so destructive recursive helpers use this
/// before descending across directory boundaries.
#[cfg(target_os = "linux")]
pub(crate) fn mount_id(file: BorrowedFd<'_>) -> Result<u64> {
    let stat = fs::statx(file, "", AtFlags::EMPTY_PATH, StatxFlags::MNT_ID).map_err(|_| {
        Error::Unsupported("cache operation requires readable mount identity".into())
    })?;
    if stat.stx_mask & StatxFlags::MNT_ID.bits() == 0 {
        return Err(Error::Unsupported(
            "cache operation requires mount identity support".into(),
        ));
    }
    Ok(stat.stx_mnt_id)
}

#[cfg(unix)]
pub(crate) fn require_mount(file: &File, expected: u64) -> Result<()> {
    if mount_id(file.as_fd())? != expected {
        return Err(Error::Unsupported(
            "cache operation refused to cross a mount boundary".into(),
        ));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
pub(crate) fn require_mount_at(parent: &File, name: &CStr, expected: u64) -> Result<()> {
    let stat =
        fs::statx(parent, name, AtFlags::SYMLINK_NOFOLLOW, StatxFlags::MNT_ID).map_err(|_| {
            Error::Unsupported("cache operation requires readable mount identity".into())
        })?;
    if stat.stx_mask & StatxFlags::MNT_ID.bits() == 0 {
        return Err(Error::Unsupported(
            "cache operation requires mount identity support".into(),
        ));
    }
    if stat.stx_mnt_id != expected {
        return Err(Error::Unsupported(
            "cache operation refused to cross a mount boundary".into(),
        ));
    }
    Ok(())
}

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use macos::allocation_profile;
#[cfg(target_os = "macos")]
pub(crate) use macos::{mount_id, require_mount_at};

pub use crate::validate_relative_path;

pub fn validate_digest(digest: &str) -> Result<()> {
    if !zerogravity_core::run_policy::SourceSelector::is_snapshot_digest(digest) {
        return Err(Error::Malformed("expected lowercase SHA256 digest".into()));
    }
    Ok(())
}

/// The process cache root, shared by publication and read-only discovery.
pub fn process_root(explicit: Option<&Path>) -> Result<PathBuf> {
    let home = std::env::var_os("HOME");
    #[cfg(windows)]
    let home = home.or_else(|| std::env::var_os("USERPROFILE"));
    resolve_root(
        explicit,
        std::env::var_os("XDG_CACHE_HOME").as_deref(),
        home.as_deref(),
    )
}

/// Pure XDG resolution; callers supply environment values without changing the
/// process environment. Relative/empty XDG is ignored; explicit roots must be absolute.
pub fn resolve_root(
    explicit: Option<&Path>,
    xdg: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Result<PathBuf> {
    if let Some(root) = explicit {
        if !root.is_absolute() {
            return Err(Error::Malformed(
                "explicit cache root must be absolute".into(),
            ));
        }
        return Ok(root.to_owned());
    }
    if let Some(path) = xdg.map(Path::new).filter(|p| p.is_absolute()) {
        return Ok(path.join("abird/zerogravity/models"));
    }
    let home = home
        .map(Path::new)
        .filter(|p| p.is_absolute())
        .ok_or_else(|| {
            Error::State("absolute HOME needed when XDG_CACHE_HOME is absent/relative".into())
        })?;
    Ok(home.join(".cache/abird/zerogravity/models"))
}

#[cfg(unix)]
fn dir_flags() -> OFlags {
    OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC
}
#[cfg(unix)]
fn private_dir(file: &File) -> Result<()> {
    let metadata = file.metadata()?;
    if !metadata.is_dir()
        || metadata.uid() != rustix::process::geteuid().as_raw()
        || metadata.mode() & 0o7777 != 0o700
        || metadata.nlink() == 0
    {
        return Err(Error::State(
            "cache directory must be live, owner-private 0700".into(),
        ));
    }
    #[cfg(target_os = "macos")]
    macos::require_private(file)?;
    Ok(())
}
#[cfg(unix)]
fn private_file(file: &File) -> Result<()> {
    let metadata = file.metadata()?;
    if !metadata.is_file()
        || metadata.uid() != rustix::process::geteuid().as_raw()
        || !matches!(metadata.mode() & 0o7777, 0o400 | 0o600)
        || metadata.nlink() == 0
    {
        return Err(Error::State(
            "cache file must be live, owner-private and regular".into(),
        ));
    }
    #[cfg(target_os = "macos")]
    macos::require_private(file)?;
    Ok(())
}
#[cfg(unix)]
fn child_dir(parent: &File, name: &OsStr, create: bool) -> Result<File> {
    match fs::openat(parent, name, dir_flags(), Mode::empty()) {
        Ok(fd) => Ok(File::from(fd)),
        Err(rustix::io::Errno::NOENT) if create => {
            match fs::mkdirat(parent, name, Mode::RWXU) {
                // Persist every newly created pathname edge, including absolute
                // root ancestors. A later snapshot/ref sync cannot replace it.
                Ok(()) => parent.sync_all()?,
                Err(rustix::io::Errno::EXIST) => {}
                Err(error) => return Err(std::io::Error::from(error).into()),
            }
            Ok(File::from(os(fs::openat(
                parent,
                name,
                dir_flags(),
                Mode::empty(),
            ))?))
        }
        Err(error) => Err(std::io::Error::from(error).into()),
    }
}

#[derive(Clone, Copy)]
pub(crate) enum PayloadAccess {
    Read,
    CreateWrite,
    CreateReadWrite,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct FileStamp {
    pub identity: (u64, u64),
    pub bytes: u64,
    pub modified: (i64, i64),
    pub changed: (i64, i64),
}

#[cfg(unix)]
pub(crate) fn stamp(file: &File) -> Result<FileStamp> {
    let m = file.metadata()?;
    Ok(FileStamp {
        identity: (m.dev(), m.ino()),
        bytes: m.len(),
        modified: (m.mtime(), m.mtime_nsec()),
        changed: (m.ctime(), m.ctime_nsec()),
    })
}

#[cfg(unix)]
fn volume_root(path: &Path) -> Result<(File, std::path::Components<'_>)> {
    let mut components = path.components();
    if components.next() != Some(Component::RootDir) {
        return Err(Error::Malformed("cache directory must be absolute".into()));
    }
    Ok((
        File::from(os(fs::open("/", dir_flags(), Mode::empty()))?),
        components,
    ))
}

#[cfg(unix)]
fn duplicate_dir(file: &File) -> Result<File> {
    Ok(File::from(os(fs::openat(
        file,
        ".",
        dir_flags(),
        Mode::empty(),
    ))?))
}

#[cfg(unix)]
fn sync_directory(file: &File) -> Result<()> {
    Ok(file.sync_all()?)
}

#[cfg(unix)]
fn try_lock(file: &File, exclusive: bool) -> Result<bool> {
    match fs::flock(
        file,
        if exclusive {
            FlockOperation::NonBlockingLockExclusive
        } else {
            FlockOperation::NonBlockingLockShared
        },
    ) {
        Ok(()) => Ok(true),
        Err(rustix::io::Errno::WOULDBLOCK | rustix::io::Errno::INTR) => Ok(false),
        Err(error) => Err(std::io::Error::from(error).into()),
    }
}

#[cfg(unix)]
fn open_lock(parent: &File, name: &str, create: bool) -> Result<File> {
    let access = if create {
        OFlags::RDWR | OFlags::CREATE
    } else {
        OFlags::RDONLY
    };
    Ok(File::from(os(fs::openat(
        parent,
        name,
        access | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK,
        Mode::RUSR | Mode::WUSR,
    ))?))
}

#[cfg(unix)]
fn lock_bound(parent: &File, name: &str, file: &File) -> Result<()> {
    file_bound(parent, name, file)?;
    let metadata = file.metadata()?;
    if metadata.mode() & 0o777 != 0o600 || metadata.nlink() != 1 {
        return Err(Error::State("cache lock inode binding changed".into()));
    }
    Ok(())
}

#[cfg(unix)]
fn entries(directory: &File) -> Result<impl Iterator<Item = Result<(String, u64)>>> {
    Ok(os(fs::Dir::read_from(directory))?.map(|entry| {
        let entry = os(entry)?;
        let name = entry
            .file_name()
            .to_str()
            .map_err(|_| Error::Malformed("non-UTF8 cache entry".into()))?
            .to_owned();
        Ok((name, 0))
    }))
}

#[cfg(unix)]
fn inspect_entry(directory: &File, name: &str, _: u64) -> Result<(File, bool)> {
    let before = os(rustix::fs::statat(
        directory,
        name,
        AtFlags::SYMLINK_NOFOLLOW,
    ))?;
    let kind = FileType::from_raw_mode(before.st_mode);
    let flags = match kind {
        FileType::Directory => dir_flags(),
        FileType::RegularFile => {
            OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK
        }
        _ => {
            return Err(Error::State(
                "symlink/special cache inventory entry refused".into(),
            ));
        }
    };
    // Inventory enumerated the exact name; use one raw open, not a second scan.
    let file = File::from(os(rustix::fs::openat(
        directory,
        name,
        flags,
        Mode::empty(),
    ))?);
    if stamp(&file)?.identity != stat_identity(&before) {
        return Err(Error::State("cache entry changed during inventory".into()));
    }
    Ok((file, kind == FileType::Directory))
}

/// An opened root inode is the authority. Concurrent renaming/rebinding of its
/// old pathname never redirects this capability through replacement ancestors.
/// Same-UID uncooperative writers can still mutate opened inodes; this is not
/// OS immutability, and eventual executable loading must verify its actual copy.
pub(crate) struct RootDir {
    file: File,
    identity: (u64, u64),
}
pub(crate) struct CacheNode {
    pub(crate) path: String,
    pub(crate) bytes: u64,
    pub(crate) dev: u64,
    pub(crate) ino: u64,
    pub(crate) allocated_bytes: u64,
    pub(crate) is_directory: bool,
}
impl RootDir {
    pub(crate) fn open(path: &Path, create: bool) -> Result<Self> {
        if !path.is_absolute() {
            return Err(Error::Malformed("cache directory must be absolute".into()));
        }
        let (mut file, components) = volume_root(path)?;
        for component in components {
            match component {
                Component::Normal(name) => file = child_dir(&file, name, create)?,
                _ => {
                    return Err(Error::Malformed(
                        "cache root contains non-normal components".into(),
                    ));
                }
            }
        }
        private_dir(&file)?;
        Ok(Self {
            identity: stamp(&file)?.identity,
            file,
        })
    }
    #[cfg(unix)]
    pub(crate) fn as_fd(&self) -> BorrowedFd<'_> {
        self.file.as_fd()
    }
    pub(crate) fn allocation_profile(&self) -> Result<(u64, u64)> {
        allocation_profile(&self.file)
    }
    pub(crate) fn sync_dir(&self, path: &str) -> Result<()> {
        if path.is_empty() {
            sync_directory(&self.file)
        } else {
            sync_directory(&self.open_dir(path, false)?)
        }
    }
    pub(crate) fn identity(&self) -> (u64, u64) {
        self.identity
    }
    pub(crate) fn open_dir(&self, path: &str, create: bool) -> Result<File> {
        private_dir(&self.file)?;
        let mut directory = duplicate_dir(&self.file)?;
        if stamp(&directory)?.identity != self.identity() {
            return Err(Error::State(
                "cache root capability identity changed".into(),
            ));
        }
        if path.is_empty() || path == "." {
            return Ok(directory);
        }
        validate_relative_path(path)?;
        for name in path.split('/') {
            directory = child_dir(&directory, OsStr::new(name), create)?;
            private_dir(&directory)?;
        }
        Ok(directory)
    }
    /// Return only a validated flat leaf and its pinned parent. Store mutations
    /// must use these descriptors, never rootfd + an unchecked nested pathname.
    pub(crate) fn parent_dir(&self, path: &str, create: bool) -> Result<(File, String)> {
        validate_relative_path(path)?;
        let (parent, leaf) = path.rsplit_once('/').unwrap_or(("", path));
        Ok((self.open_dir(parent, create)?, leaf.to_owned()))
    }
    pub(crate) fn payload(&self, path: &str, access: PayloadAccess) -> Result<File> {
        #[cfg(unix)]
        {
            let flags = match access {
                PayloadAccess::Read => OFlags::RDONLY,
                PayloadAccess::CreateWrite => OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL,
                PayloadAccess::CreateReadWrite => OFlags::RDWR | OFlags::CREATE | OFlags::EXCL,
            };
            self.open_file(path, flags, Mode::RUSR | Mode::WUSR)
        }
        #[cfg(windows)]
        {
            let (parent, name) = self.parent_dir(path, !matches!(access, PayloadAccess::Read))?;
            let file = open_payload(&parent, &name, access)?;
            pin_payload(&parent, &name, file)
        }
    }

    pub(crate) fn unlink(&self, path: &str, directory: bool) -> Result<()> {
        let (parent, leaf) = self.parent_dir(path, false)?;
        unlink(&parent, &leaf, directory)
    }

    pub(crate) fn publish(&self, from: &str, to: &str, rename: bool, replace: bool) -> Result<()> {
        let (source, a) = self.parent_dir(from, false)?;
        let (target, b) = self.parent_dir(to, true)?;
        publish(&source, &a, &target, &b, rename, replace)
    }

    #[cfg(unix)]
    pub(crate) fn open_file(&self, path: &str, flags: OFlags, mode: Mode) -> Result<File> {
        if flags.intersects(
            OFlags::WRONLY | OFlags::RDWR | OFlags::TRUNC | OFlags::APPEND | OFlags::CREATE,
        ) && !flags.contains(OFlags::CREATE | OFlags::EXCL)
        {
            return Err(Error::State(
                "cache writes require exclusive new-file creation".into(),
            ));
        }
        let (parent, name) = self.parent_dir(path, flags.contains(OFlags::CREATE))?;
        // NONBLOCK avoids hanging if an uncooperative writer substitutes a FIFO
        // between lookup and open. The opened descriptor is checked as regular.
        let file = File::from(os(fs::openat(
            &parent,
            name.as_str(),
            flags | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK,
            mode,
        ))?);
        pin_payload(&parent, &name, file)
    }

    /// Probe using a separate open description, never upgrading or unlocking a
    /// reader's shared description. Drop closes this description; an escaped
    /// dup/try_clone of a reader continues to prevent this exclusive lock.
    #[cfg(unix)]
    pub(crate) fn try_exclusive_file(
        &self,
        path: &str,
        cancel: &AtomicBool,
    ) -> Result<Option<File>> {
        check_cancel(cancel)?;
        let (parent, name) = self.parent_dir(path, false)?;
        let file = File::from(os(fs::openat(
            &parent,
            name.as_str(),
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK,
            Mode::empty(),
        ))?);
        private_file(&file)?;
        match fs::flock(&file, FlockOperation::NonBlockingLockExclusive) {
            Ok(()) => {}
            Err(rustix::io::Errno::WOULDBLOCK) => return Ok(None),
            Err(error) => return Err(std::io::Error::from(error).into()),
        }
        check_cancel(cancel)?;
        file_bound(&parent, &name, &file)?;
        Ok(Some(file))
    }
    /// Do not silently select a canonical bare name over unsupported human state.
    #[cfg(windows)]
    pub(crate) fn has_human_state(&self) -> Result<bool> {
        for (index, entry) in entries(&self.file)?.enumerate() {
            if index >= super::store::MAX_NODES {
                return Err(Error::Limit("cache root entry limit".into()));
            }
            let (name, _) = entry?;
            if is_by_name_auxiliary(&name.to_ascii_lowercase()) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Strict bounded no-follow inventory includes the root and all empty
    /// directories. Symlinks are rejected everywhere. This is used while
    /// establishing cache trust, before any derived human projection may be
    /// ignored.
    pub(crate) fn walk_tree(&self, maximum: usize) -> Result<Vec<CacheNode>> {
        self.walk_tree_inner(maximum, false)
    }

    /// Canonical cache inventory. Reserved top-level human naming state and
    /// projection paths are deliberately excluded from canonical accounting,
    /// selection, reclamation and provenance walks. No descendant is followed
    /// or trusted here; the naming layer validates its own capabilities when
    /// explicitly used.
    pub(crate) fn walk_canonical_tree(&self, maximum: usize) -> Result<Vec<CacheNode>> {
        self.walk_tree_inner(maximum, true)
    }

    fn walk_tree_inner(&self, maximum: usize, skip_by_name: bool) -> Result<Vec<CacheNode>> {
        if maximum == 0 {
            return Err(Error::Limit("cache inventory limit is zero".into()));
        }
        let root = self.open_dir("", false)?;
        let mut nodes = vec![node(".".into(), &root)?];
        let mut pending = vec![(String::new(), root)];
        let mut path_bytes = 1usize;
        while let Some((prefix, directory)) = pending.pop() {
            for entry in entries(&directory)? {
                let (name, enumerated_id) = entry?;
                let name = name.as_str();
                if name == "." || name == ".." {
                    continue;
                }
                if skip_by_name && prefix.is_empty() && is_by_name_auxiliary(name) {
                    // Human projection state is intentionally outside canonical
                    // cache authority. Never follow or inspect its descendants.
                    continue;
                }
                if nodes.len() == maximum {
                    return Err(Error::Limit("cache inventory entry limit".into()));
                }
                let length = prefix
                    .len()
                    .checked_add(usize::from(!prefix.is_empty()))
                    .and_then(|n| n.checked_add(name.len()))
                    .ok_or_else(|| Error::Limit("cache inventory path arithmetic".into()))?;
                reserve_path_bytes(&mut path_bytes, length)?;
                let path = if prefix.is_empty() {
                    name.to_owned()
                } else {
                    format!("{prefix}/{name}")
                };
                validate_relative_path(&path)?;
                let (file, is_directory) = inspect_entry(&directory, name, enumerated_id)?;
                if is_directory {
                    private_dir(&file)?;
                    nodes.push(node(path.clone(), &file)?);
                    pending.push((path, file));
                } else {
                    private_file(&file)?;
                    nodes.push(node(path, &file)?);
                }
            }
        }
        nodes.sort_unstable_by(|a, b| a.path.cmp(&b.path));
        Ok(nodes)
    }
    /// Stable names are internal ASCII keys, not provider/repository paths.
    /// Cache APIs must never unlink or replace a lock inode.
    pub(crate) fn lock(
        &self,
        name: &str,
        timeout: Duration,
        cancel: &AtomicBool,
    ) -> Result<CacheLock> {
        self.lock_mode(name, timeout, cancel, true, true)
    }

    /// Never bootstrap directories or lock inodes.
    pub(crate) fn lock_existing(
        &self,
        name: &str,
        timeout: Duration,
        cancel: &AtomicBool,
    ) -> Result<CacheLock> {
        self.lock_mode(name, timeout, cancel, true, false)
    }

    /// Validate a stable inode without acquiring activity under publication.
    pub(crate) fn require_lock(&self, name: &str) -> Result<()> {
        self.open_lock(name, false)?.ensure_bound()
    }

    pub(crate) fn lock_shared(
        &self,
        name: &str,
        timeout: Duration,
        cancel: &AtomicBool,
    ) -> Result<CacheLock> {
        self.lock_mode(name, timeout, cancel, false, false)
    }

    fn open_lock(&self, name: &str, create: bool) -> Result<CacheLock> {
        if name.is_empty()
            || name.len() > 128
            || !name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
            || matches!(name, "." | "..")
        {
            return Err(Error::Malformed("invalid cache lock key".into()));
        }
        let parent = self.open_dir("locks", create)?;
        let file = open_lock(&parent, name, create)?;
        Ok(CacheLock {
            parent,
            file,
            name: name.into(),
        })
    }

    fn lock_mode(
        &self,
        name: &str,
        timeout: Duration,
        cancel: &AtomicBool,
        exclusive: bool,
        create: bool,
    ) -> Result<CacheLock> {
        if cancel.load(Ordering::Acquire) {
            return Err(Error::State("cache lock wait canceled".into()));
        }
        let lock = self.open_lock(name, create)?;
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| Error::Limit("cache lock deadline overflow".into()))?;
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err(Error::State("cache lock wait canceled".into()));
            }
            lock.ensure_bound()?;
            if try_lock(&lock.file, exclusive)? {
                lock.ensure_bound()?;
                return Ok(lock);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(Error::Limit("cache lock wait deadline exceeded".into()));
            }
            std::thread::sleep(remaining.min(Duration::from_millis(5)));
        }
    }
}

#[cfg(unix)]
fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Acquire) {
        return Err(Error::State("cache descriptor operation canceled".into()));
    }
    Ok(())
}

fn pin_payload(parent: &File, name: &str, file: File) -> Result<File> {
    private_file(&file)?;
    if !try_lock(&file, false)? {
        return Err(Error::State("cache file is being retired".into()));
    }
    file_bound(parent, name, &file)?;
    Ok(file)
}

#[cfg(target_os = "linux")]
fn allocation_profile(file: &File) -> Result<(u64, u64)> {
    let stat = os(rustix::fs::fstatvfs(file))?;
    Ok((stat.f_bsize, stat.f_frsize))
}

#[cfg(unix)]
fn unlink(parent: &File, leaf: &str, directory: bool) -> Result<()> {
    os(fs::unlinkat(
        parent,
        leaf,
        if directory {
            AtFlags::REMOVEDIR
        } else {
            AtFlags::empty()
        },
    ))
}

#[cfg(unix)]
fn publish(
    source: &File,
    a: &str,
    target: &File,
    b: &str,
    rename: bool,
    replace: bool,
) -> Result<()> {
    if rename {
        os(fs::renameat_with(
            source,
            a,
            target,
            b,
            if replace {
                fs::RenameFlags::empty()
            } else {
                fs::RenameFlags::NOREPLACE
            },
        ))
    } else {
        os(fs::linkat(source, a, target, b, AtFlags::empty()))
    }
}

#[cfg(unix)]
fn file_bound(parent: &File, name: &str, file: &File) -> Result<()> {
    private_dir(parent)?;
    private_file(file)?;
    let metadata = file.metadata()?;
    let named = os(fs::statat(parent, name, AtFlags::SYMLINK_NOFOLLOW))?;
    if stat_identity(&named) != (metadata.dev(), metadata.ino())
        || FileType::from_raw_mode(named.st_mode) != FileType::RegularFile
    {
        return Err(Error::State("cache file inode binding changed".into()));
    }
    Ok(())
}
fn reserve_path_bytes(total: &mut usize, length: usize) -> Result<()> {
    // Conservatively retain two copies even for files and already popped
    // directories; bounds all node strings plus pending-directory clones.
    *total = length
        .checked_mul(2)
        .and_then(|bytes| total.checked_add(bytes))
        .filter(|bytes| *bytes <= MAX_INVENTORY_PATH_BYTES)
        .ok_or_else(|| Error::Limit("cache inventory aggregate path bytes".into()))?;
    Ok(())
}
#[cfg(unix)]
fn node(path: String, file: &File) -> Result<CacheNode> {
    let metadata = file.metadata()?;
    Ok(CacheNode {
        path,
        bytes: metadata.len(),
        dev: metadata.dev(),
        ino: metadata.ino(),
        allocated_bytes: metadata
            .blocks()
            .checked_mul(512)
            .ok_or_else(|| Error::Limit("cache allocated byte count".into()))?,
        is_directory: metadata.is_dir(),
    })
}

/// Closing the final file description releases the OS advisory lock. Never
/// issue explicit LOCK_UN: dup/inherited descriptions may still own the pin.
pub(crate) struct CacheLock {
    parent: File,
    file: File,
    name: String,
}
impl CacheLock {
    pub(crate) fn ensure_bound(&self) -> Result<()> {
        lock_bound(&self.parent, &self.name, &self.file)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::sync::atomic::AtomicU64;

    #[test]
    fn mount_identity_is_checked_for_named_entries_before_destructive_traversal() {
        let root = File::open("/").unwrap();
        let expected = mount_id(root.as_fd()).unwrap();
        let dot = std::ffi::CString::new(".").unwrap();
        require_mount_at(&root, dot.as_c_str(), expected).unwrap();
        assert!(matches!(
            require_mount_at(&root, dot.as_c_str(), expected.wrapping_add(1)),
            Err(Error::Unsupported(_))
        ));
    }

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().canonicalize().unwrap().join(format!(
                "zerogravity-cache-path-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&path).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
            Self(path)
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn apfs_allocation_profile_uses_fundamental_block_size() {
        let fixture = Fixture::new();
        let root = RootDir::open(&fixture.0, false).unwrap();
        let vfs = fs::fstatvfs(root.as_fd()).unwrap();
        assert_eq!(
            root.allocation_profile().unwrap(),
            (vfs.f_frsize, vfs.f_frsize),
            "Darwin statvfs preferred I/O size: {}",
            vfs.f_bsize
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn exact_apfs_names_preserve_hardlinks_and_refuse_alias_mutation() {
        let fixture = Fixture::new();
        let root = RootDir::open(&fixture.0, false).unwrap();
        let dir = root.open_dir("", false).unwrap();
        let name = "Café";
        let mut file = root
            .open_file(
                name,
                OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL,
                Mode::RUSR | Mode::WUSR,
            )
            .unwrap();
        file.write_all(b"original").unwrap();
        drop(file);
        fs::linkat(&dir, name, &dir, "other", AtFlags::empty()).unwrap();
        let first = root.open_file(name, OFlags::RDONLY, Mode::empty()).unwrap();
        let second = root
            .open_file("other", OFlags::RDONLY, Mode::empty())
            .unwrap();
        assert_eq!(
            first.metadata().unwrap().ino(),
            second.metadata().unwrap().ino()
        );
        for alias in ["café", "Cafe\u{301}"] {
            // On case-sensitive APFS, the case alias may be absent. Both
            // absence and kernel lookup equivalence must refuse the operation.
            assert!(
                root.open_file(alias, OFlags::RDONLY, Mode::empty())
                    .is_err()
            );
            assert!(fs::unlinkat(&dir, alias, AtFlags::empty()).is_err());
            if rustix::fs::statat(&dir, alias, AtFlags::SYMLINK_NOFOLLOW).is_ok() {
                assert!(
                    fs::renameat_with(&dir, "other", &dir, alias, fs::RenameFlags::empty())
                        .is_err()
                );
            }
            assert_eq!(std::fs::read(fixture.0.join(name)).unwrap(), b"original");
            assert_eq!(std::fs::read(fixture.0.join("other")).unwrap(), b"original");
        }
    }

    #[test]
    fn payload_pin_survives_file_clone_and_dup_until_last_description_closes() {
        let fixture = Fixture::new();
        let root = RootDir::open(&fixture.0, false).unwrap();
        let file = root
            .open_file(
                "payload",
                OFlags::RDWR | OFlags::CREATE | OFlags::EXCL,
                Mode::RUSR | Mode::WUSR,
            )
            .unwrap();
        let clone = file.try_clone().unwrap();
        let duplicate = File::from(file.as_fd().try_clone_to_owned().unwrap());
        drop(file);
        let cancel = AtomicBool::new(false);
        assert!(
            root.try_exclusive_file("payload", &cancel)
                .unwrap()
                .is_none()
        );
        drop(clone);
        assert!(
            root.try_exclusive_file("payload", &cancel)
                .unwrap()
                .is_none()
        );
        drop(duplicate);
        let exclusive = root
            .try_exclusive_file("payload", &cancel)
            .unwrap()
            .unwrap();
        assert!(matches!(
            root.open_file("payload", OFlags::RDONLY, Mode::empty()),
            Err(Error::State(_))
        ));
        drop(exclusive);
        let reader = root
            .open_file("payload", OFlags::RDONLY, Mode::empty())
            .unwrap();
        assert!(
            root.try_exclusive_file("payload", &cancel)
                .unwrap()
                .is_none()
        );
        cancel.store(true, Ordering::Release);
        assert!(matches!(
            root.try_exclusive_file("payload", &cancel),
            Err(Error::State(_))
        ));
        drop(reader);
    }

    #[test]
    fn shared_activity_blocks_exclusive_until_every_guard_closes() {
        let fixture = Fixture::new();
        let root = RootDir::open(&fixture.0, false).unwrap();
        let cancel = AtomicBool::new(false);
        drop(root.lock("activity", Duration::ZERO, &cancel).unwrap());
        let first = root
            .lock_shared("activity", Duration::ZERO, &cancel)
            .unwrap();
        let second = root
            .lock_shared("activity", Duration::ZERO, &cancel)
            .unwrap();
        assert!(matches!(
            root.lock("activity", Duration::ZERO, &cancel),
            Err(Error::Limit(_))
        ));
        drop(first);
        assert!(matches!(
            root.lock("activity", Duration::ZERO, &cancel),
            Err(Error::Limit(_))
        ));
        drop(second);
        let exclusive = root.lock("activity", Duration::ZERO, &cancel).unwrap();
        assert!(matches!(
            root.lock_shared("activity", Duration::ZERO, &cancel),
            Err(Error::Limit(_))
        ));
        cancel.store(true, Ordering::Release);
        assert!(matches!(
            root.lock_shared("activity", Duration::ZERO, &cancel),
            Err(Error::State(_))
        ));
        drop(exclusive);
    }

    #[test]
    fn post_pin_binding_rejects_replaced_leaf_and_symlink_alias() {
        let fixture = Fixture::new();
        let root = RootDir::open(&fixture.0, false).unwrap();
        let file = root
            .open_file(
                "payload",
                OFlags::RDWR | OFlags::CREATE | OFlags::EXCL,
                Mode::RUSR | Mode::WUSR,
            )
            .unwrap();
        let (parent, name) = root.parent_dir("payload", false).unwrap();
        std::fs::rename(fixture.0.join("payload"), fixture.0.join("old-payload")).unwrap();
        let replacement = root
            .open_file(
                "payload",
                OFlags::RDWR | OFlags::CREATE | OFlags::EXCL,
                Mode::RUSR | Mode::WUSR,
            )
            .unwrap();
        assert!(matches!(
            file_bound(&parent, &name, &file),
            Err(Error::State(_))
        ));
        drop(replacement);
        std::fs::remove_file(fixture.0.join("payload")).unwrap();
        symlink("old-payload", fixture.0.join("payload")).unwrap();
        assert!(matches!(
            file_bound(&parent, &name, &file),
            Err(Error::State(_))
        ));
        assert!(
            root.try_exclusive_file("payload", &AtomicBool::new(false))
                .is_err()
        );
        drop(file);
    }

    #[test]
    fn xdg_resolution_uses_explicit_values_without_environment_mutation() {
        let home = OsStr::new("/home/cache-fixture");
        for xdg in [None, Some(OsStr::new("")), Some(OsStr::new("relative"))] {
            assert_eq!(
                resolve_root(None, xdg, Some(home)).unwrap(),
                Path::new("/home/cache-fixture/.cache/abird/zerogravity/models")
            );
        }
        assert_eq!(
            resolve_root(None, Some(OsStr::new("/cache")), None).unwrap(),
            Path::new("/cache/abird/zerogravity/models")
        );
        assert_eq!(
            resolve_root(
                Some(Path::new("/explicit")),
                Some(OsStr::new("/cache")),
                Some(home)
            )
            .unwrap(),
            Path::new("/explicit")
        );
        assert!(resolve_root(Some(Path::new("relative")), None, Some(home)).is_err());
        assert!(resolve_root(None, None, Some(OsStr::new("relative"))).is_err());
    }
    #[test]
    fn logical_paths_and_digest_have_no_implicit_normalization() {
        for bad in [
            "", "/abs", "a//b", "a/", ".", "..", "a/../b", "a\\b", "a\0b", "a\nb",
        ] {
            assert!(validate_relative_path(bad).is_err(), "{bad:?}");
        }
        assert!(validate_relative_path(&"x".repeat(256)).is_err());
        assert!(validate_relative_path(&vec!["x"; 65].join("/")).is_err());
        for good in ["model.gguf", "A/config.json", "a..b"] {
            validate_relative_path(good).unwrap();
        }
        validate_relative_path("β/模型").unwrap();
        assert!(validate_digest(&"a".repeat(64)).is_ok());
        assert!(validate_digest(&"A".repeat(64)).is_err());
        assert!(validate_digest(&"a".repeat(63)).is_err());
    }
    #[test]
    fn pinned_capability_survives_name_replacement_without_following_it() {
        let fixture = Fixture::new();
        let path = fixture.0.join("cache");
        let root = RootDir::open(&path, true).unwrap();
        let identity = root.identity();
        let retired = fixture.0.join("retired");
        std::fs::rename(&path, &retired).unwrap();
        std::fs::create_dir(fixture.0.join("outside")).unwrap();
        symlink(fixture.0.join("outside"), &path).unwrap();
        assert!(RootDir::open(&path, false).is_err());
        root.open_file(
            "object",
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL,
            Mode::RUSR | Mode::WUSR,
        )
        .unwrap()
        .write_all(b"capability")
        .unwrap();
        assert_eq!(root.identity(), identity);
        assert_eq!(
            std::fs::read(retired.join("object")).unwrap(),
            b"capability"
        );
        assert!(!fixture.0.join("outside/object").exists());
    }
    #[test]
    fn inventory_counts_empty_directories_and_refuses_symlinks() {
        let fixture = Fixture::new();
        let root = RootDir::open(&fixture.0, false).unwrap();
        root.open_dir("empty/nested", true).unwrap();
        let nodes = root.walk_tree(3).unwrap();
        assert_eq!(nodes.len(), 3);
        assert!(nodes.iter().all(|n| n.is_directory));
        assert!(nodes.iter().any(|n| n.path == "."));
        assert!(root.walk_tree(2).is_err());
        symlink("empty", fixture.0.join("redirect")).unwrap();
        assert!(root.open_dir("redirect/nested", false).is_err());
        assert!(root.walk_tree(10).is_err());
    }
    #[test]
    fn lock_wait_deadline_cancel_and_inode_binding_are_real() {
        let fixture = Fixture::new();
        let root = RootDir::open(&fixture.0, false).unwrap();
        let cancel = AtomicBool::new(false);
        let first = root
            .lock("policy", Duration::from_secs(1), &cancel)
            .unwrap();
        let metadata = first.file.metadata().unwrap();
        assert!(matches!(
            root.lock("policy", Duration::from_millis(1), &cancel),
            Err(Error::Limit(_))
        ));
        assert!(
            root.lock("other", Duration::from_secs(1), &AtomicBool::new(true))
                .is_err()
        );
        drop(first);
        let again = root
            .lock("policy", Duration::from_secs(1), &cancel)
            .unwrap();
        assert_eq!(again.file.metadata().unwrap().ino(), metadata.ino());
        std::fs::rename(
            fixture.0.join("locks/policy"),
            fixture.0.join("locks/retired-policy"),
        )
        .unwrap();
        assert!(again.ensure_bound().is_err());
    }
    #[test]
    fn preexisting_hardlink_is_never_opened_for_truncation() {
        let fixture = Fixture::new();
        let root = RootDir::open(&fixture.0, false).unwrap();
        let original = fixture.0.join("original");
        std::fs::write(&original, b"preserved").unwrap();
        std::fs::set_permissions(&original, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::hard_link(&original, fixture.0.join("substituted")).unwrap();
        assert!(
            root.open_file("substituted", OFlags::WRONLY | OFlags::TRUNC, Mode::empty())
                .is_err()
        );
        assert!(
            root.open_file(
                "substituted",
                OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL,
                Mode::RUSR | Mode::WUSR
            )
            .is_err()
        );
        assert_eq!(std::fs::read(original).unwrap(), b"preserved");
    }
    #[test]
    fn mount_identity_refuses_cross_mount_when_distinct_mounts_are_available() {
        let tmp = File::open("/tmp").unwrap();
        let Ok(shm) = File::open("/dev/shm") else {
            return;
        };
        let tmp_mount = mount_id(tmp.as_fd()).unwrap();
        let shm_mount = mount_id(shm.as_fd()).unwrap();
        require_mount(&tmp, tmp_mount).unwrap();
        if tmp_mount != shm_mount {
            assert!(matches!(
                require_mount(&shm, tmp_mount),
                Err(Error::Unsupported(_))
            ));
        }
    }

    #[test]
    fn inventory_path_reservation_is_bounded_before_clone_and_atomic_on_error() {
        let mut total = MAX_INVENTORY_PATH_BYTES - 2;
        reserve_path_bytes(&mut total, 1).unwrap();
        assert_eq!(total, MAX_INVENTORY_PATH_BYTES);
        assert!(reserve_path_bytes(&mut total, 1).is_err());
        assert_eq!(total, MAX_INVENTORY_PATH_BYTES);
        assert!(reserve_path_bytes(&mut total, usize::MAX).is_err());
        assert_eq!(total, MAX_INVENTORY_PATH_BYTES);
    }
}
