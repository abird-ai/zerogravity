//! Darwin relative Unix socket operations and private runtime discovery.
use std::{
    ffi::{CStr, OsStr},
    fs::File,
    io,
    os::{
        fd::AsRawFd,
        unix::{ffi::OsStrExt, net},
    },
    path::PathBuf,
};
use tokio::net::UnixStream;

unsafe extern "C" {
    // Exported by libpthread since macOS 10.12 (minimum target 11).
    fn pthread_fchdir_np(fd: libc::c_int) -> libc::c_int;
}

// Darwin has no bindat/connectat. Use a joined, short-lived thread with
// a private cwd, never process chdir or a path recovered from the fd.
fn relative<T: Send>(
    directory: &File,
    call: impl FnOnce() -> io::Result<T> + Send,
) -> io::Result<T> {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .spawn_scoped(scope, move || {
                // SAFETY: the borrowed directory stays open through join;
                // only this fresh thread's cwd changes.
                if unsafe { pthread_fchdir_np(directory.as_raw_fd()) } != 0 {
                    return Err(io::Error::last_os_error());
                }
                call()
            })?
            .join()
            .map_err(|_| io::Error::other("native socket thread panicked"))?
    })
}

pub(super) fn bind(directory: &File, name: &OsStr) -> io::Result<net::UnixListener> {
    relative(directory, || net::UnixListener::bind(name))
}

pub(super) async fn connect(directory: &File, name: &OsStr) -> io::Result<UnixStream> {
    // Mio creates a nonblocking, close-on-exec socket. Only the initial
    // syscall needs the relative directory; completion uses the reactor.
    let socket = relative(directory, || mio::net::UnixStream::connect(name))?;
    let socket = UnixStream::from_std(socket.into())?;
    socket.writable().await?;
    if let Some(error) = socket.take_error()? {
        return Err(error);
    }
    Ok(socket)
}

/// OS-selected owner-private per-user cache directory, not the shared /tmp
/// or the periodically scavenged user temporary-items directory.
pub(super) fn runtime_directory() -> io::Result<PathBuf> {
    let mut bytes = [0u8; libc::PATH_MAX as usize];
    // SAFETY: bounded writable buffer, documented confstr selector.
    let size = unsafe {
        libc::confstr(
            libc::_CS_DARWIN_USER_CACHE_DIR,
            bytes.as_mut_ptr().cast(),
            bytes.len(),
        )
    };
    if size == 0 {
        return Err(io::Error::last_os_error());
    }
    if size > bytes.len() {
        return Err(io::Error::other("Darwin runtime path too long"));
    }
    let path = CStr::from_bytes_with_nul(&bytes[..size])
        .map_err(|_| io::Error::other("invalid Darwin runtime path"))?;
    // The system may spell /private/var as /var. Canonicalize only this
    // OS-selected base; Endpoint still walks and verifies its capabilities.
    std::fs::canonicalize(OsStr::from_bytes(path.to_bytes()))
}
