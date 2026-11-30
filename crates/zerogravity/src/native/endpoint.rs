//! Private Unix discovery, lifetime locking and OS peer authentication.
use super::{Error, io_error};
use rustix::fs::{self, AtFlags, FlockOperation, Mode, OFlags};
use std::{
    ffi::{OsStr, OsString},
    fs::File,
    os::{
        fd::AsRawFd,
        unix::{ffi::OsStrExt, fs::MetadataExt},
    },
    path::{Component, Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use tokio::net::{UnixListener, UnixStream};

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
        // Linux sockaddr_un includes a trailing NUL in its 108-byte pathname.
        if path.as_os_str().as_bytes().len() >= 108 || path.file_name().is_none() {
            return Err(Error::Protocol("invalid_socket_path"));
        }
        let endpoint = Self { path };
        endpoint.directory()?;
        Ok(endpoint)
    }

    /// Resolve a named host beneath the private absolute XDG runtime directory.
    /// Missing or unsafe XDG_RUNTIME_DIR is an error; no temporary fallback exists.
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
        let runtime = std::env::var_os("XDG_RUNTIME_DIR")
            .ok_or(Error::Protocol("runtime_directory_unavailable"))?;
        let runtime = PathBuf::from(runtime);
        let mut directory = open_directory(&runtime)?;
        private_directory(&directory)?;
        for name in ["abird", "zerogravity"] {
            if create_directory {
                match fs::mkdirat(&directory, name, Mode::RWXU) {
                    Ok(()) | Err(rustix::io::Errno::EXIST) => {}
                    Err(error) => return Err(io_error(error.into())),
                }
            }
            directory = os(fs::openat(
                &directory,
                name,
                directory_flags(),
                Mode::empty(),
            ))?
            .into();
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
    pub(super) async fn connect(&self) -> Result<UnixStream, Error> {
        let directory = self.directory()?;
        let before = socket_stat(&directory, self.name(), true)?;
        let socket = UnixStream::connect(anchored(&directory, self.name()))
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
        bound_file(&directory, &lock_name, &lock)?;
        self.verify_directory(&directory)?;
        match fs::statat(&directory, self.name(), AtFlags::SYMLINK_NOFOLLOW) {
            Ok(_) => {
                let original = socket_stat(&directory, self.name(), true)?;
                // A live or indeterminate owner is never displaced, even if it
                // does not participate in our lifetime-lock protocol.
                match tokio::time::timeout(
                    Duration::from_secs(1),
                    UnixStream::connect(anchored(&directory, self.name())),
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
                bound_file(&directory, &lock_name, &lock)?;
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
        let listener = std::os::unix::net::UnixListener::bind(anchored(&directory, self.name()))
            .map_err(io_error)?;
        let mut bound = BoundEndpoint {
            endpoint: self.clone(),
            directory,
            lock: Arc::new(lock),
            lock_name,
            listener: None,
            socket: None,
        };
        // Record the newly bound inode before any fallible setup, for cleanup.
        bound.socket = Some(socket_stat(&bound.directory, self.name(), false)?);
        os(fs::chmodat(
            &bound.directory,
            self.name(),
            Mode::RUSR | Mode::WUSR,
            AtFlags::empty(),
        ))?;
        socket_stat(&bound.directory, self.name(), true)?;
        self.verify_directory(&bound.directory)?;
        listener.set_nonblocking(true).map_err(io_error)?;
        bound.listener = Some(UnixListener::from_std(listener).map_err(io_error)?);
        Ok(bound)
    }
}

/// Kept in the host task until all accepted IO and native dispatch have joined.
pub struct BoundEndpoint {
    endpoint: Endpoint,
    directory: File,
    lock: Arc<File>,
    lock_name: OsString,
    listener: Option<UnixListener>,
    socket: Option<(u64, u64)>,
}
/// Retains exclusive endpoint ownership independently of listener/task lifetime.
/// Hold this through application cleanup after a failed host startup.
pub struct EndpointOwnership {
    _lock: Arc<File>,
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
    pub(super) fn take_listener(&mut self) -> Result<UnixListener, Error> {
        self.endpoint.verify_directory(&self.directory)?;
        private_directory(&self.directory)?;
        private_lock(&self.lock)?;
        bound_file(&self.directory, &self.lock_name, &self.lock)?;
        if Some(socket_stat(&self.directory, self.endpoint.name(), true)?) != self.socket {
            return Err(Error::Protocol("endpoint_socket_replaced"));
        }
        self.listener
            .take()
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

pub(super) fn authenticate(socket: &UnixStream) -> Result<(), Error> {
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
            directory = os(fs::openat(
                &directory,
                part,
                directory_flags(),
                Mode::empty(),
            ))?
            .into();
        }
    }
    Ok(directory)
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
    Ok(())
}
fn bound_file(directory: &File, name: &OsStr, file: &File) -> Result<(), Error> {
    let named = os(fs::statat(directory, name, AtFlags::SYMLINK_NOFOLLOW))?;
    let held = file.metadata().map_err(io_error)?;
    if (named.st_dev as u64, named.st_ino as u64) != identity(&held) {
        return Err(Error::Protocol("endpoint_lock_replaced"));
    }
    Ok(())
}
fn socket_stat(directory: &File, name: &OsStr, private: bool) -> Result<(u64, u64), Error> {
    let stat = os(fs::statat(directory, name, AtFlags::SYMLINK_NOFOLLOW))?;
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
fn anchored(directory: &File, name: &OsStr) -> PathBuf {
    PathBuf::from(format!("/proc/self/fd/{}", directory.as_raw_fd())).join(name)
}
fn os<T>(result: rustix::io::Result<T>) -> Result<T, Error> {
    result.map_err(|error| io_error(error.into()))
}
