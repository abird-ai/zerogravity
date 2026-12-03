//! Private Unix discovery, lifetime locking and OS peer authentication.
use super::{Error, io_error};
use rustix::fs::{self, AtFlags, FlockOperation, Mode, OFlags};
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
use std::{
    ffi::{OsStr, OsString},
    fs::File,
    os::unix::{ffi::OsStrExt, fs::MetadataExt},
    path::{Component, Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use tokio::net::{UnixListener, UnixStream};
#[cfg(target_os = "macos")]
mod macos;

pub(super) type ClientStream = UnixStream;
pub(super) type ServerStream = UnixStream;

pub(super) struct Listener(UnixListener);
impl Listener {
    pub(super) async fn accept(&mut self) -> std::io::Result<ServerStream> {
        self.0.accept().await.map(|(stream, _)| stream)
    }
}

/// One explicitly published local native host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Endpoint {
    path: PathBuf,
}
impl Endpoint {
    /// Use an absolute socket path in an existing owner-private 0700 directory.
    /// Symlink path components and noncanonical `.`/`..` components are refused.
    pub fn new(path: impl Into<PathBuf>) -> Result<Self, Error> {
        let path = path.into();
        canonical_path(&path)?;
        // Linux retains the absolute-name limit. Darwin binds relative to the
        // pinned directory, so only the leaf must fit sun_path (104 bytes).
        #[cfg(target_os = "linux")]
        let too_long = path.as_os_str().as_bytes().len() >= 108;
        #[cfg(target_os = "macos")]
        let too_long = path
            .file_name()
            .is_some_and(|name| name.as_bytes().len() >= 104);
        if too_long || path.file_name().is_none() {
            return Err(Error::Protocol("invalid_socket_path"));
        }
        let endpoint = Self { path };
        endpoint.directory()?;
        Ok(endpoint)
    }

    /// Resolve a named host beneath the private absolute XDG runtime directory.
    /// macOS uses the OS-private per-user directory when XDG_RUNTIME_DIR is unset.
    /// An explicitly unsafe override is never replaced with a fallback.
    pub fn for_instance(name: &str) -> Result<Self, Error> {
        Self::instance(name, true)
    }

    /// Look up the default host without creating even its runtime directory.
    pub(crate) fn existing_default() -> Result<Self, Error> {
        Self::instance("default", false)
    }

    fn instance(name: &str, create_directory: bool) -> Result<Self, Error> {
        if name.is_empty()
            || name.len() > 48
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        {
            return Err(Error::Protocol("invalid_instance_name"));
        }
        let runtime = match std::env::var_os("XDG_RUNTIME_DIR") {
            Some(path) => PathBuf::from(path),
            #[cfg(target_os = "macos")]
            None => macos::runtime_directory().map_err(io_error)?,
            #[cfg(target_os = "linux")]
            None => return Err(Error::Protocol("runtime_directory_unavailable")),
        };
        let mut directory = open_directory(&runtime)?;
        private_directory(&directory)?;
        for name in ["abird", "zerogravity"] {
            if create_directory {
                match fs::mkdirat(&directory, name, Mode::RWXU) {
                    Ok(()) | Err(rustix::io::Errno::EXIST) => {}
                    Err(error) => return Err(io_error(error.into())),
                }
            }
            directory = open_child_directory(&directory, OsStr::new(name))?;
            private_directory(&directory)?;
        }
        Self::new(
            runtime
                .join("abird/zerogravity")
                .join(format!("{name}.sock")),
        )
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn directory(&self) -> Result<File, Error> {
        let directory = open_directory(
            self.path
                .parent()
                .ok_or(Error::Protocol("invalid_socket_path"))?,
        )?;
        private_directory(&directory)?;
        Ok(directory)
    }

    fn name(&self) -> &OsStr {
        self.path.file_name().expect("validated socket filename")
    }

    fn verify_directory(&self, directory: &File) -> Result<(), Error> {
        let current = self.directory()?;
        if identity(&current.metadata().map_err(io_error)?)
            != identity(&directory.metadata().map_err(io_error)?)
        {
            return Err(Error::Protocol("endpoint_directory_replaced"));
        }
        Ok(())
    }

    /// Connect only after checking the private path; authenticate the actual peer.
    pub(super) async fn connect(&self) -> Result<ClientStream, Error> {
        let directory = self.directory()?;
        let before = socket_stat(&directory, self.name(), true)?;
        let socket = connect_socket(&directory, self.name())
            .await
            .map_err(io_error)?;
        authenticate(&socket)?;
        self.verify_directory(&directory)?;
        let after = socket_stat(&directory, self.name(), true)?;
        if before != after {
            return Err(Error::Protocol("endpoint_socket_replaced"));
        }
        Ok(socket)
    }

    /// Reserve the original listener and exclusive lifetime lock before Service construction.
    pub async fn bind(&self) -> Result<BoundEndpoint, Error> {
        let directory = self.directory()?;
        let mut lock_name = OsString::from(self.name());
        lock_name.push(".lock");
        let lock: File = os(fs::openat(
            &directory,
            &lock_name,
            OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK,
            Mode::RUSR | Mode::WUSR,
        ))?
        .into();
        private_lock(&lock)?;
        bound_file(&directory, &lock_name, &lock)?;
        match fs::flock(&lock, FlockOperation::NonBlockingLockExclusive) {
            Ok(()) => {}
            Err(rustix::io::Errno::WOULDBLOCK) => return Err(Error::Protocol("endpoint_busy")),
            Err(error) => return Err(io_error(error.into())),
        }
        let lock = EndpointLock {
            file: lock,
            owner: std::process::id(),
        };
        bound_file(&directory, &lock_name, &lock.file)?;
        self.verify_directory(&directory)?;
        match fs::statat(&directory, self.name(), AtFlags::SYMLINK_NOFOLLOW) {
            Ok(_) => {
                let original = socket_stat(&directory, self.name(), true)?;
                // A live or indeterminate owner is never displaced, even if it
                // does not participate in our lifetime-lock protocol.
                match tokio::time::timeout(
                    Duration::from_secs(1),
                    connect_socket(&directory, self.name()),
                )
                .await
                {
                    Ok(Ok(_)) => return Err(Error::Protocol("endpoint_busy")),
                    Ok(Err(error))
                        if matches!(
                            error.kind(),
                            std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::NotFound
                        ) => {}
                    Ok(Err(error)) => return Err(io_error(error)),
                    Err(_) => return Err(Error::Protocol("endpoint_unresponsive")),
                }
                bound_file(&directory, &lock_name, &lock.file)?;
                self.verify_directory(&directory)?;
                match socket_stat(&directory, self.name(), true) {
                    Ok(current) if current == original => {
                        os(fs::unlinkat(&directory, self.name(), AtFlags::empty()))?;
                    }
                    Ok(_) => return Err(Error::Protocol("endpoint_socket_replaced")),
                    Err(Error::Io {
                        kind: std::io::ErrorKind::NotFound,
                        ..
                    }) => {}
                    Err(error) => return Err(error),
                }
            }
            Err(rustix::io::Errno::NOENT) => {}
            Err(error) => return Err(io_error(error.into())),
        }
        // Bind off-name: discovery must never see bind(2)'s umask-derived mode.
        // Keep the leaf short and distinct even for arbitrary caller-supplied names.
        let nonce =
            getrandom::u64().map_err(|_| Error::Protocol("endpoint_entropy_unavailable"))?;
        let prefix = if self.name().as_bytes().contains(&b'~') {
            '.'
        } else {
            '~'
        };
        let staged = Self {
            path: self.path.with_file_name(format!("{prefix}{nonce:016x}")),
        };
        let listener = bind_socket(&directory, staged.name()).map_err(io_error)?;
        let original = socket_stat(&directory, staged.name(), false)?;
        let mut bound = BoundEndpoint {
            endpoint: staged,
            directory,
            lock: Arc::new(lock),
            lock_name,
            listener: None,
            socket: Some(original),
        };
        set_private_mode(&bound.directory, bound.endpoint.name(), original)?;
        listener.set_nonblocking(true).map_err(io_error)?;
        bound.listener = Some(UnixListener::from_std(listener).map_err(io_error)?);
        self.verify_directory(&bound.directory)?;
        bound_file(&bound.directory, &bound.lock_name, &bound.lock.file)?;
        bound.verify_socket()?;
        os(fs::renameat_with(
            &bound.directory,
            bound.endpoint.name(),
            &bound.directory,
            self.name(),
            fs::RenameFlags::NOREPLACE,
        ))?;
        // Drop now owns the published name, still only for the original inode.
        bound.endpoint = self.clone();
        bound.verify_socket()?;
        Ok(bound)
    }
}

/// Kept in the host task until all accepted IO and native dispatch have joined.
pub struct BoundEndpoint {
    endpoint: Endpoint,
    directory: File,
    lock: Arc<EndpointLock>,
    lock_name: OsString,
    listener: Option<UnixListener>,
    socket: Option<(u64, u64)>,
}
struct EndpointLock {
    file: File,
    owner: u32,
}
impl Drop for EndpointLock {
    fn drop(&mut self) {
        // A forked child can retain this open file description until exec.
        // Release at the original host's last owner, not the kernel's last close.
        if std::process::id() == self.owner {
            let _ = fs::flock(&self.file, FlockOperation::Unlock);
        }
    }
}

/// Retains exclusive endpoint ownership independently of listener/task lifetime.
/// Hold this through application cleanup after a failed host startup.
pub struct EndpointOwnership {
    _lock: Arc<EndpointLock>,
}
impl BoundEndpoint {
    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }
    pub fn ownership(&self) -> EndpointOwnership {
        EndpointOwnership {
            _lock: self.lock.clone(),
        }
    }
    fn verify_socket(&self) -> Result<(), Error> {
        if Some(socket_stat(&self.directory, self.endpoint.name(), true)?) != self.socket {
            return Err(Error::Protocol("endpoint_socket_replaced"));
        }
        Ok(())
    }
    pub(super) fn take_listener(&mut self) -> Result<Listener, Error> {
        self.endpoint.verify_directory(&self.directory)?;
        private_directory(&self.directory)?;
        private_lock(&self.lock.file)?;
        bound_file(&self.directory, &self.lock_name, &self.lock.file)?;
        self.verify_socket()?;
        self.listener
            .take()
            .map(Listener)
            .ok_or(Error::Protocol("endpoint_already_consumed"))
    }
    pub(super) fn cleanup(&mut self) -> Result<(), Error> {
        let Some(original) = self.socket.take() else {
            return Ok(());
        };
        match socket_stat(&self.directory, self.endpoint.name(), false) {
            Ok(current) if current == original => os(fs::unlinkat(
                &self.directory,
                self.endpoint.name(),
                AtFlags::empty(),
            )),
            // A replacement belongs to its new owner, including invalid types.
            Ok(_) | Err(Error::Protocol(_)) => Ok(()),
            Err(Error::Io {
                kind: std::io::ErrorKind::NotFound,
                ..
            }) => Ok(()),
            Err(error) => Err(error),
        }
    }
}
impl Drop for BoundEndpoint {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

pub(super) fn authenticate(socket: &ServerStream) -> Result<(), Error> {
    let peer = socket.peer_cred().map_err(io_error)?;
    if peer.uid() != rustix::process::geteuid().as_raw() {
        return Err(Error::Protocol("unauthorized_peer"));
    }
    Ok(())
}

fn canonical_path(path: &Path) -> Result<(), Error> {
    let bytes = path.as_os_str().as_bytes();
    if !path.is_absolute()
        || bytes.contains(&0)
        || bytes
            .split(|byte| *byte == b'/')
            .skip(1)
            .any(|part| part.is_empty() || part == b"." || part == b"..")
    {
        return Err(Error::Protocol("invalid_socket_path"));
    }
    Ok(())
}
fn directory_flags() -> OFlags {
    OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC
}
fn open_directory(path: &Path) -> Result<File, Error> {
    canonical_path(path)?;
    let mut directory: File = os(fs::open("/", directory_flags(), Mode::empty()))?.into();
    for part in path.components() {
        if let Component::Normal(part) = part {
            directory = open_child_directory(&directory, part)?;
        }
    }
    Ok(directory)
}
fn open_child_directory(parent: &File, name: &OsStr) -> Result<File, Error> {
    let child: File = os(fs::openat(parent, name, directory_flags(), Mode::empty()))?.into();
    #[cfg(target_os = "macos")]
    verify_named(parent, name, &child)?;
    Ok(child)
}

#[cfg(target_os = "macos")]
fn exact_name(parent: &File, name: &OsStr) -> Result<(), Error> {
    use std::{ffi::CString, os::fd::AsFd};
    let name = CString::new(name.as_bytes()).map_err(|_| Error::Protocol("invalid_socket_path"))?;
    zerogravity_core::darwin_filesystem::require_exact_name(parent.as_fd(), &name, 100_000)
        .map_err(|_| Error::Protocol("endpoint_name_not_exact"))
}

#[cfg(target_os = "macos")]
fn verify_named(parent: &File, name: &OsStr, file: &File) -> Result<(), Error> {
    exact_name(parent, name)?;
    let named = os(fs::statat(parent, name, AtFlags::SYMLINK_NOFOLLOW))?;
    if (named.st_dev as u64, named.st_ino as u64) != identity(&file.metadata().map_err(io_error)?) {
        return Err(Error::Protocol("endpoint_entry_replaced"));
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn private_darwin(file: &File) -> Result<(), Error> {
    if !zerogravity_core::darwin_filesystem::is_owned_apfs(file).map_err(io_error)?
        || !zerogravity_core::darwin_filesystem::has_no_acl(file).map_err(io_error)?
    {
        return Err(Error::Protocol("unsafe_endpoint_permissions"));
    }
    Ok(())
}

fn private_directory(directory: &File) -> Result<(), Error> {
    let metadata = directory.metadata().map_err(io_error)?;
    if !metadata.is_dir()
        || metadata.uid() != rustix::process::geteuid().as_raw()
        || metadata.mode() & 0o7777 != 0o700
        || metadata.nlink() == 0
    {
        return Err(Error::Protocol("unsafe_endpoint_directory"));
    }
    #[cfg(target_os = "macos")]
    private_darwin(directory)?;
    Ok(())
}
fn private_lock(lock: &File) -> Result<(), Error> {
    let metadata = lock.metadata().map_err(io_error)?;
    if !metadata.is_file()
        || metadata.uid() != rustix::process::geteuid().as_raw()
        || metadata.mode() & 0o7777 != 0o600
        || metadata.nlink() != 1
    {
        return Err(Error::Protocol("unsafe_endpoint_lock"));
    }
    #[cfg(target_os = "macos")]
    private_darwin(lock)?;
    Ok(())
}
fn bound_file(directory: &File, name: &OsStr, file: &File) -> Result<(), Error> {
    #[cfg(target_os = "macos")]
    exact_name(directory, name)?;
    let named = os(fs::statat(directory, name, AtFlags::SYMLINK_NOFOLLOW))?;
    let held = file.metadata().map_err(io_error)?;
    if (named.st_dev as u64, named.st_ino as u64) != identity(&held) {
        return Err(Error::Protocol("endpoint_lock_replaced"));
    }
    Ok(())
}
fn socket_stat(directory: &File, name: &OsStr, private: bool) -> Result<(u64, u64), Error> {
    let stat = os(fs::statat(directory, name, AtFlags::SYMLINK_NOFOLLOW))?;
    #[cfg(target_os = "macos")]
    exact_name(directory, name)?;
    if fs::FileType::from_raw_mode(stat.st_mode) != fs::FileType::Socket
        || stat.st_uid != rustix::process::geteuid().as_raw()
        || (private && stat.st_mode & 0o7777 != 0o600)
    {
        return Err(Error::Protocol("unsafe_endpoint_socket"));
    }
    Ok((stat.st_dev as u64, stat.st_ino as u64))
}
fn identity(metadata: &std::fs::Metadata) -> (u64, u64) {
    (metadata.dev(), metadata.ino())
}
#[cfg(target_os = "linux")]
fn fd_path(file: &File) -> PathBuf {
    PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd()))
}
#[cfg(target_os = "linux")]
fn pin_entry(directory: &File, name: &OsStr) -> std::io::Result<File> {
    Ok(fs::openat(
        directory,
        name,
        OFlags::PATH | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )?
    .into())
}
fn set_private_mode(directory: &File, name: &OsStr, original: (u64, u64)) -> Result<(), Error> {
    let mode = Mode::RUSR | Mode::WUSR;
    #[cfg(target_os = "linux")]
    {
        // Linux fchmodat lacks NOFOLLOW; chmod the verified, pinned inode.
        let entry = pin_entry(directory, name).map_err(io_error)?;
        if identity(&entry.metadata().map_err(io_error)?) != original {
            return Err(Error::Protocol("endpoint_socket_replaced"));
        }
        os(fs::chmod(fd_path(&entry), mode))
    }
    #[cfg(target_os = "macos")]
    {
        if socket_stat(directory, name, false)? != original {
            return Err(Error::Protocol("endpoint_socket_replaced"));
        }
        os(fs::chmodat(
            directory,
            name,
            mode,
            AtFlags::SYMLINK_NOFOLLOW,
        ))
    }
}
async fn connect_socket(directory: &File, name: &OsStr) -> std::io::Result<UnixStream> {
    #[cfg(target_os = "linux")]
    {
        // A proc-fd prefix plus a long valid leaf need not fit sun_path.
        let entry = pin_entry(directory, name)?;
        UnixStream::connect(fd_path(&entry)).await
    }
    #[cfg(target_os = "macos")]
    {
        macos::connect(directory, name).await
    }
}

fn bind_socket(
    directory: &File,
    name: &OsStr,
) -> std::io::Result<std::os::unix::net::UnixListener> {
    #[cfg(target_os = "linux")]
    {
        std::os::unix::net::UnixListener::bind(fd_path(directory).join(name))
    }
    #[cfg(target_os = "macos")]
    {
        macos::bind(directory, name)
    }
}

fn os<T>(result: rustix::io::Result<T>) -> Result<T, Error> {
    result.map_err(|error| io_error(error.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::DirBuilderExt;

    #[tokio::test]
    async fn inherited_descriptor_does_not_extend_joined_endpoint_ownership() {
        let root = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("zg-lock-{:x}", getrandom::u64().unwrap()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .unwrap();
        let endpoint = Endpoint::new(root.join("host")).unwrap();
        let bound = endpoint.bind().await.unwrap();
        // dup and fork retain the same kernel open file description.
        let inherited = bound.lock.file.try_clone().unwrap();
        let ownership = bound.ownership();
        drop(bound);
        assert!(matches!(
            endpoint.bind().await,
            Err(Error::Protocol("endpoint_busy"))
        ));
        drop(ownership);
        drop(endpoint.bind().await.unwrap());
        drop(inherited);
        std::fs::remove_dir_all(root).unwrap();
    }
}
