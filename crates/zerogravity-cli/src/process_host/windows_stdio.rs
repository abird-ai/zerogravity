//! Inherited synchronous pipes cannot be registered as overlapped Tokio IO.
//! Duplicate the handles, never change their mode, and confine each to one
//! cancellable thread. No worker can block on the async consumer of its reply.
use std::{
    fs::File,
    io::{self, Read, Write},
    os::windows::io::{AsRawHandle, BorrowedHandle},
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{SyncSender, sync_channel},
    },
    task::{Context, Poll, ready},
    thread::{self, JoinHandle},
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    sync::oneshot,
};
use windows_sys::{
    Wdk::Storage::FileSystem::{
        FILE_ACCESS_INFORMATION, FILE_MODE_INFORMATION, FILE_PIPE_BYTE_STREAM_TYPE,
        FILE_PIPE_INFORMATION, FILE_PIPE_LOCAL_INFORMATION, FILE_PIPE_QUEUE_OPERATION,
        FILE_SYNCHRONOUS_IO_ALERT, FILE_SYNCHRONOUS_IO_NONALERT, FileAccessInformation,
        FileModeInformation, FilePipeInformation, FilePipeLocalInformation, NtQueryInformationFile,
    },
    Win32::{
        Foundation::{CompareObjectHandles, RtlNtStatusToDosError},
        Storage::FileSystem::{FILE_READ_DATA, FILE_TYPE_PIPE, FILE_WRITE_DATA, GetFileType},
        System::{
            Console::{GetStdHandle, STD_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE},
            IO::{CancelSynchronousIo, IO_STATUS_BLOCK},
        },
    },
};

const CHUNK: usize = 8192;
const FINAL_WRITE_TIMEOUT: Duration = Duration::from_secs(5);

fn pipe(id: STD_HANDLE, name: &str, required_access: u32) -> io::Result<File> {
    let unsupported = |reason: &str| {
        io::Error::new(
            io::ErrorKind::Unsupported,
            format!("Windows MCP {name} requires a synchronous, blocking byte pipe: {reason}"),
        )
    };
    let raw = unsafe { GetStdHandle(id) };
    // Also rejects missing handles, consoles, NUL and regular files.
    if unsafe { GetFileType(raw) } != FILE_TYPE_PIPE {
        return Err(unsupported("not a pipe"));
    }
    // Borrow only to duplicate. The process owns the inherited standard handle.
    let handle = unsafe { BorrowedHandle::borrow_raw(raw) }.try_clone_to_owned()?;
    let raw = handle.as_raw_handle();
    macro_rules! info {
        ($class:ident, $ty:ident) => {{
            let mut value = $ty::default();
            // Each class is paired below with its documented output structure.
            let status = unsafe {
                NtQueryInformationFile(
                    raw,
                    &mut IO_STATUS_BLOCK::default(),
                    (&raw mut value).cast(),
                    size_of::<$ty>() as u32,
                    $class,
                )
            };
            if status != 0 {
                let code = unsafe { RtlNtStatusToDosError(status) };
                return Err(unsupported(&format!(
                    "{}: {}",
                    stringify!($class),
                    io::Error::from_raw_os_error(code as i32)
                )));
            }
            value
        }};
    }
    // SAFETY (including unknown/overlapped mode): the WDK's
    // IRP_MJ_QUERY_INFORMATION documentation specifies that the I/O manager
    // supplies FileModeInformation directly, without dispatching an IRP to
    // the filesystem. This first query cannot leave a pending driver IO. All
    // subsequent queries require the verified synchronous open mode.
    // https://learn.microsoft.com/windows-hardware/drivers/ifs/irp-mj-query-information
    let mode = info!(FileModeInformation, FILE_MODE_INFORMATION).Mode;
    if mode & (FILE_SYNCHRONOUS_IO_ALERT | FILE_SYNCHRONOUS_IO_NONALERT) == 0 {
        return Err(unsupported("overlapped handle"));
    }
    let local = info!(FilePipeLocalInformation, FILE_PIPE_LOCAL_INFORMATION);
    if local.NamedPipeType != FILE_PIPE_BYTE_STREAM_TYPE
        || info!(FilePipeInformation, FILE_PIPE_INFORMATION).CompletionMode
            != FILE_PIPE_QUEUE_OPERATION
    {
        return Err(unsupported("message or nonblocking pipe"));
    }
    if info!(FileAccessInformation, FILE_ACCESS_INFORMATION).AccessFlags & required_access == 0 {
        return Err(unsupported("wrong pipe direction"));
    }
    Ok(File::from(handle))
}

// One outstanding IO per stream. A second slot admits the FIFO drain/stop
// sentinel even when the last accepted IO hasn't been picked up yet.
type Orders<T> = SyncSender<Option<T>>;
struct Worker<T> {
    orders: Orders<T>,
    stop: Arc<AtomicBool>,
    exited: oneshot::Receiver<()>,
    thread: Option<JoinHandle<io::Result<()>>>,
}
impl<T> Worker<T> {
    fn spawn(
        name: &str,
        mut perform: impl FnMut(T) -> io::Result<()> + Send + 'static,
    ) -> io::Result<Self>
    where
        T: Send + 'static,
    {
        let (orders, requests) = sync_channel(2);
        let (done, exited) = oneshot::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = stop.clone();
        let thread = thread::Builder::new().name(name.into()).spawn(move || {
            let result = (|| {
                while let Ok(Some(request)) = requests.recv() {
                    if stopping.load(Ordering::Acquire) {
                        break;
                    }
                    perform(request)?;
                }
                Ok(())
            })();
            let _ = done.send(());
            result
        })?;
        Ok(Self {
            orders,
            stop,
            exited,
            thread: Some(thread),
        })
    }

    fn join(&mut self) -> io::Result<()> {
        match self.thread.take() {
            Some(thread) => thread
                .join()
                .map_err(|_| io::Error::other("stdio worker panicked"))?,
            None => Ok(()),
        }
    }

    fn cancel(&mut self) {
        let Some(thread) = &self.thread else { return };
        self.stop.store(true, Ordering::Release);
        let _ = self.orders.try_send(None); // wake an idle recv
        while !thread.is_finished() {
            // A single cancellation can miss between the stop check and entry
            // into ReadFile/WriteFile. Retry on the same live thread handle
            // until it exits; never close a pending IO's handle or detach it.
            unsafe { CancelSynchronousIo(thread.as_raw_handle()) };
            thread::sleep(Duration::from_millis(1));
        }
        let _ = self.join();
    }
}
impl<T> Drop for Worker<T> {
    fn drop(&mut self) {
        self.cancel();
    }
}

type Reply<T> = oneshot::Sender<io::Result<T>>;
type WriteChunk = (Vec<u8>, Reply<()>);

pub(super) struct Guard {
    input: Worker<Reply<Vec<u8>>>,
    output: Worker<WriteChunk>,
}
impl Guard {
    pub(super) fn cancel(&mut self) {
        self.input.cancel();
        self.output.cancel();
    }

    /// After normal protocol completion, finish the last accepted chunk even
    /// if the writer was dropped without flushing. A full pipe may need space;
    /// do not wait for consumption after the kernel has accepted the bytes.
    pub(super) async fn finish(&mut self) -> io::Result<()> {
        self.input.cancel();
        let _ = self.output.orders.try_send(None);
        if tokio::time::timeout(FINAL_WRITE_TIMEOUT, &mut self.output.exited)
            .await
            .is_err()
        {
            self.output.cancel();
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "final MCP stdout write stalled",
            ));
        }
        self.output.join()
    }
}

pub(super) struct Input {
    orders: Orders<Reply<Vec<u8>>>,
    pending: Option<oneshot::Receiver<io::Result<Vec<u8>>>>,
    bytes: Vec<u8>,
    offset: usize,
    eof: bool,
}
pub(super) struct Output {
    orders: Orders<WriteChunk>,
    pending: Option<oneshot::Receiver<io::Result<()>>>,
    failed: bool,
}

pub(super) fn open() -> io::Result<(Input, Output, Guard)> {
    let mut stdin = pipe(STD_INPUT_HANDLE, "stdin", FILE_READ_DATA)?;
    let mut stdout = pipe(STD_OUTPUT_HANDLE, "stdout", FILE_WRITE_DATA)?;
    // CreatePipe can report a duplex pipe configuration even for one-way
    // handles. Only sharing the same synchronous file object serializes IO
    // under one object lock. Compare the two live, owned handle duplicates.
    if unsafe { CompareObjectHandles(stdin.as_raw_handle(), stdout.as_raw_handle()) } != 0 {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Windows MCP stdin and stdout require distinct pipe file objects",
        ));
    }
    let input = Worker::spawn("MCP stdin", move |reply: Reply<Vec<u8>>| {
        let mut bytes = vec![0; CHUNK];
        let result = match stdin.read(&mut bytes) {
            Ok(n) => {
                bytes.truncate(n);
                Ok(bytes)
            }
            Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(Vec::new()),
            Err(e) => Err(e),
        };
        let _ = reply.send(result);
        Ok(())
    })?;
    let output = Worker::spawn("MCP stdout", move |(bytes, reply): WriteChunk| {
        // Do not retry a cancelled write, even if reported as Interrupted.
        let mut remaining = bytes.as_slice();
        let result = (|| {
            while !remaining.is_empty() {
                match stdout.write(remaining)? {
                    0 => return Err(io::ErrorKind::WriteZero.into()),
                    n => remaining = &remaining[n..],
                }
            }
            Ok(())
        })();
        let _ = reply.send(
            result
                .as_ref()
                .map(|_| ())
                .map_err(|e: &io::Error| io::Error::new(e.kind(), e.to_string())),
        );
        result
    })?;
    Ok((
        Input {
            orders: input.orders.clone(),
            pending: None,
            bytes: Vec::new(),
            offset: 0,
            eof: false,
        },
        Output {
            orders: output.orders.clone(),
            pending: None,
            failed: false,
        },
        Guard { input, output },
    ))
}

fn stopped() -> io::Error {
    io::Error::new(io::ErrorKind::BrokenPipe, "MCP stdio worker stopped")
}

impl AsyncRead for Input {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if self.eof || buf.remaining() == 0 {
            return Poll::Ready(Ok(()));
        }
        if self.offset == self.bytes.len() {
            if self.pending.is_none() {
                let (reply, pending) = oneshot::channel();
                self.orders.try_send(Some(reply)).map_err(|_| stopped())?;
                self.pending = Some(pending);
            }
            let pending = self.pending.as_mut().expect("requested input");
            let result = ready!(Pin::new(pending).poll(cx));
            self.pending = None;
            self.bytes = result.map_err(|_| stopped())??;
            self.offset = 0;
            self.eof = self.bytes.is_empty();
        }
        let remaining = &self.bytes[self.offset..];
        let len = remaining.len().min(buf.remaining());
        buf.put_slice(&remaining[..len]);
        self.offset += len;
        Poll::Ready(Ok(()))
    }
}

impl AsyncWrite for Output {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        ready!(self.as_mut().poll_flush(cx))?;
        let len = bytes.len().min(CHUNK);
        if len != 0 {
            let (reply, pending) = oneshot::channel();
            self.orders
                .try_send(Some((bytes[..len].to_vec(), reply)))
                .map_err(|_| stopped())?;
            self.pending = Some(pending);
        }
        // Bytes are accepted exactly once. A Pending poll never submits bytes.
        Poll::Ready(Ok(len))
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if self.failed {
            return Poll::Ready(Err(stopped()));
        }
        let Some(pending) = self.pending.as_mut() else {
            return Poll::Ready(Ok(()));
        };
        let result = ready!(Pin::new(pending).poll(cx));
        self.pending = None;
        // Wait only for WriteFile completion, not FlushFileBuffers (which can
        // block until the peer consumes everything already in the kernel).
        let result = result.unwrap_or_else(|_| Err(stopped()));
        self.failed = result.is_err();
        Poll::Ready(result)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.poll_flush(cx)
    }
}
