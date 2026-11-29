//! IO write progress bound shared by native control and MCP transports.
use std::{
    io,
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

pub(crate) trait IoFailure: Unpin {
    fn io_error(&self, _error: &io::Error) {}
    fn timeout_message(&self) -> &'static str {
        "transport output stalled"
    }
}
impl IoFailure for () {}

pub(crate) struct BoundedIo<W, O: IoFailure> {
    write: W,
    deadline: Option<Pin<Box<tokio::time::Sleep>>>,
    timeout: Duration,
    observer: O,
}
impl<W, O: IoFailure> BoundedIo<W, O> {
    pub fn new(write: W, timeout: Duration, observer: O) -> Self {
        Self {
            write,
            deadline: None,
            timeout,
            observer,
        }
    }
    fn poll_result<T>(
        &mut self,
        cx: &mut Context<'_>,
        result: Poll<io::Result<T>>,
    ) -> Poll<io::Result<T>> {
        match result {
            Poll::Ready(result) => {
                self.deadline = None;
                if let Err(error) = &result {
                    self.observer.io_error(error);
                }
                Poll::Ready(result)
            }
            Poll::Pending => {
                let deadline = self
                    .deadline
                    .get_or_insert_with(|| Box::pin(tokio::time::sleep(self.timeout)));
                if deadline.as_mut().poll(cx).is_pending() {
                    return Poll::Pending;
                }
                let error =
                    io::Error::new(io::ErrorKind::TimedOut, self.observer.timeout_message());
                self.observer.io_error(&error);
                Poll::Ready(Err(error))
            }
        }
    }
}
impl<W: AsyncRead + Unpin, O: IoFailure> AsyncRead for BoundedIo<W, O> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        target: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.write).poll_read(cx, target)
    }
}
impl<W: AsyncWrite + Unpin, O: IoFailure> AsyncWrite for BoundedIo<W, O> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        let result = Pin::new(&mut self.write).poll_write(cx, bytes);
        self.poll_result(cx, result)
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let result = Pin::new(&mut self.write).poll_flush(cx);
        self.poll_result(cx, result)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let result = Pin::new(&mut self.write).poll_shutdown(cx);
        self.poll_result(cx, result)
    }
}
