//! Same-user local pipes. NPFS checks the protected DACL at open; the client
//! checks the actual pipe handle before sending protocol bytes.
use super::{Error, io_error};
use std::{
    fmt::Write as _,
    io, mem,
    os::windows::io::AsHandle,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use tokio::net::windows::named_pipe::{
    ClientOptions, NamedPipeClient, NamedPipeServer, ServerOptions,
};
use windows_sys::Win32::{
    Foundation::{ERROR_ACCESS_DENIED, ERROR_NO_DATA, ERROR_PIPE_BUSY},
    Security::SECURITY_ATTRIBUTES,
    Storage::FileSystem::SECURITY_IDENTIFICATION,
};
use zerogravity_core::windows_filesystem::PrivateOwner;

pub(super) type ClientStream = NamedPipeClient;
pub(super) type ServerStream = NamedPipeServer;

/// Canonically spelled, local pipe in the effective user's namespace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Endpoint {
    path: PathBuf,
}

impl Endpoint {
    pub fn new(path: impl Into<PathBuf>) -> Result<Self, Error> {
        let path = path.into();
        let raw = path.to_str().ok_or(Error::Protocol("invalid_pipe_path"))?;
        let (prefix, name) = raw
            .rsplit_once('.')
            .ok_or(Error::Protocol("invalid_pipe_path"))?;
        if prefix != namespace(&PrivateOwner::current()?) {
            return Err(Error::Protocol("invalid_pipe_path"));
        }
        validate_instance(name)?;
        Ok(Self { path })
    }
    pub fn for_instance(name: &str) -> Result<Self, Error> {
        validate_instance(name)?;
        let prefix = namespace(&PrivateOwner::current()?);
        Ok(Self {
            path: format!("{prefix}.{name}").into(),
        })
    }
    pub(crate) fn existing_default() -> Result<Self, Error> {
        Self::for_instance("default")
    }
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub(super) async fn connect(&self) -> Result<ClientStream, Error> {
        let owner = PrivateOwner::current()?;
        // Only retry busy instances, before the first request byte. A live
        // but saturated host is never reported as absent.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
        loop {
            match ClientOptions::new()
                .security_qos_flags(SECURITY_IDENTIFICATION)
                .open(&self.path)
            {
                Ok(pipe) => {
                    owner.require_private_pipe(pipe.as_handle())?;
                    return Ok(pipe);
                }
                Err(e)
                    if e.raw_os_error() == Some(ERROR_PIPE_BUSY as i32)
                        && tokio::time::Instant::now() < deadline =>
                {
                    tokio::time::sleep(Duration::from_millis(5)).await
                }
                Err(e) => return Err(io_error(e)),
            }
        }
    }

    pub async fn bind(&self) -> Result<BoundEndpoint, Error> {
        let owner = PrivateOwner::current()?;
        // A separate never-served first instance outlives the public listener
        // while the Service retires. Its suffix cannot be an instance name.
        let mut lock = self.path.as_os_str().to_owned();
        lock.push(".lock!");
        let lease = Arc::new(create(&owner, Path::new(&lock), true, 1).map_err(bind_error)?);
        let next = create(&owner, self.path(), true, INSTANCES).map_err(bind_error)?;
        Ok(BoundEndpoint {
            endpoint: self.clone(),
            lease,
            listener: Some(Listener {
                owner,
                path: self.path.clone(),
                next,
            }),
        })
    }
}

fn namespace(owner: &PrivateOwner) -> String {
    let mut path = String::from(r"\\.\pipe\abird.zerogravity.");
    for byte in owner.sid_bytes() {
        write!(path, "{byte:02x}").unwrap();
    }
    path
}
fn validate_instance(name: &str) -> Result<(), Error> {
    if name.is_empty()
        || name.len() > 48
        || !name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_'))
    {
        return Err(Error::Protocol("invalid_instance_name"));
    }
    Ok(())
}
const INSTANCES: usize = super::MAX_CONNECTIONS + 1;
fn create(
    owner: &PrivateOwner,
    path: &Path,
    first: bool,
    instances: usize,
) -> io::Result<NamedPipeServer> {
    let pipe = owner.with_descriptor(|descriptor| {
        let mut attributes = SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: descriptor.cast_mut().cast(),
            bInheritHandle: 0,
        };
        // SAFETY: descriptor/ACL/SID and attributes live through synchronous creation.
        unsafe {
            ServerOptions::new()
                .reject_remote_clients(true)
                .first_pipe_instance(first)
                .max_instances(instances)
                .create_with_security_attributes_raw(path, (&raw mut attributes).cast())
        }
    })?;
    owner.require_private_pipe(pipe.as_handle())?;
    Ok(pipe)
}
fn bind_error(e: io::Error) -> Error {
    if matches!(e.raw_os_error(), Some(code) if code == ERROR_ACCESS_DENIED as i32 || code == ERROR_PIPE_BUSY as i32)
    {
        Error::Protocol("endpoint_busy")
    } else {
        io_error(e)
    }
}

pub struct BoundEndpoint {
    endpoint: Endpoint,
    lease: Arc<NamedPipeServer>,
    listener: Option<Listener>,
}
pub struct EndpointOwnership {
    _lease: Arc<NamedPipeServer>,
}
impl BoundEndpoint {
    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }
    pub fn ownership(&self) -> EndpointOwnership {
        EndpointOwnership {
            _lease: self.lease.clone(),
        }
    }
    pub(super) fn take_listener(&mut self) -> Result<Listener, Error> {
        self.listener
            .take()
            .ok_or(Error::Protocol("endpoint_already_consumed"))
    }
    pub(super) fn cleanup(&mut self) -> Result<(), Error> {
        self.listener.take();
        Ok(())
    }
}
pub(super) struct Listener {
    owner: PrivateOwner,
    path: PathBuf,
    next: NamedPipeServer,
}
impl Listener {
    pub(super) async fn accept(&mut self) -> io::Result<ServerStream> {
        loop {
            let accepted = self.next.connect().await;
            // Keep the original name continuously held across instance rotation.
            let next = create(&self.owner, &self.path, false, INSTANCES)?;
            let connected = mem::replace(&mut self.next, next);
            match accepted {
                Ok(()) => return Ok(connected),
                Err(e) if e.raw_os_error() == Some(ERROR_NO_DATA as i32) => continue,
                Err(e) => return Err(e),
            }
        }
    }
}
pub(super) fn authenticate(pipe: &ServerStream) -> Result<(), Error> {
    PrivateOwner::current()?.require_private_pipe(pipe.as_handle())?;
    Ok(())
}
