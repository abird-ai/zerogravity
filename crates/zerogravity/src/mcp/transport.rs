//! Bounds around rmcp's standard newline-delimited transport.
use super::{Error, MAX_FRAME_BYTES, MAX_IN_FLIGHT_REQUESTS, MAX_OUTPUT_FRAME_BYTES};
use rmcp::{
    RoleServer,
    model::{ClientJsonRpcMessage, JsonRpcMessage, RequestId, ServerJsonRpcMessage},
    transport::{Transport, async_rw::AsyncRwTransport},
};
use serde::Serialize;
use std::{
    collections::HashMap,
    io,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    task::{Context, Poll},
    time::Duration,
};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::sync::{Notify, RwLock};

const WRITE_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Default)]
pub(super) struct State {
    pub closed: AtomicBool,
    pub listeners: RwLock<()>,
    closed_notify: Notify,
    fault: Mutex<Option<Error>>,
    pending: Mutex<(u64, HashMap<RequestId, u64>)>,
}
impl State {
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.closed_notify.notify_waiters();
    }
    pub async fn wait_closed(&self) {
        let notified = self.closed_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if !self.closed.load(Ordering::Acquire) {
            notified.await;
        }
    }
    pub fn fail(&self, error: Error) {
        self.close();
        let mut fault = self.fault.lock().unwrap_or_else(|error| error.into_inner());
        if fault.is_none() {
            *fault = Some(error);
        }
    }
    pub fn take_error(&self) -> Option<Error> {
        self.fault
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take()
    }
    fn io_error(&self, error: &io::Error) {
        self.fail(Error::Io {
            kind: error.kind(),
            message: error.to_string(),
        });
    }
}

struct BoundedRead<R> {
    read: R,
    line_bytes: usize,
    state: Arc<State>,
}
impl<R: AsyncRead + Unpin> AsyncRead for BoundedRead<R> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        target: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if target.remaining() == 0 {
            return Poll::Ready(Ok(()));
        }
        let mut bytes = [0_u8; 8192];
        let available = target.remaining().min(bytes.len());
        let mut buffer = ReadBuf::new(&mut bytes[..available]);
        match Pin::new(&mut self.read).poll_read(cx, &mut buffer) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Err(error)) => {
                self.state.io_error(&error);
                Poll::Ready(Err(error))
            }
            Poll::Ready(Ok(())) => {
                let bytes = buffer.filled();
                if bytes.is_empty() && self.line_bytes != 0 {
                    self.state.fail(Error::Protocol("incomplete_frame"));
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "incomplete MCP frame",
                    )));
                }
                for byte in bytes {
                    if *byte == b'\n' {
                        self.line_bytes = 0;
                    } else {
                        self.line_bytes += 1;
                        if self.line_bytes > MAX_FRAME_BYTES {
                            self.state.fail(Error::Protocol("input_frame_too_large"));
                            return Poll::Ready(Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "MCP input frame exceeds limit",
                            )));
                        }
                    }
                }
                target.put_slice(bytes);
                Poll::Ready(Ok(()))
            }
        }
    }
}

// rmcp can write protocol errors from receive(), bypassing Transport::send.
// Keep stalled IO bounded at the writer without imposing an idle-read deadline.
pub(super) struct BoundedWrite<W> {
    write: W,
    deadline: Option<Pin<Box<tokio::time::Sleep>>>,
    state: Arc<State>,
}
impl<W> BoundedWrite<W> {
    pub fn new(write: W, state: Arc<State>) -> Self {
        Self {
            write,
            deadline: None,
            state,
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
                    self.state.io_error(error);
                }
                Poll::Ready(result)
            }
            Poll::Pending => {
                let deadline = self
                    .deadline
                    .get_or_insert_with(|| Box::pin(tokio::time::sleep(WRITE_TIMEOUT)));
                if deadline.as_mut().poll(cx).is_pending() {
                    return Poll::Pending;
                }
                let error = io::Error::new(io::ErrorKind::TimedOut, "MCP output stalled");
                self.state.io_error(&error);
                Poll::Ready(Err(error))
            }
        }
    }
}
impl<W: AsyncRead + Unpin> AsyncRead for BoundedWrite<W> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        target: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.write).poll_read(cx, target)
    }
}
impl<W: AsyncWrite + Unpin> AsyncWrite for BoundedWrite<W> {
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

/// Measure serialization without allocating an unbounded output buffer.
pub(super) fn fits<T: Serialize>(value: &T, limit: usize) -> bool {
    struct Budget(usize);
    impl io::Write for Budget {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0 = self
                .0
                .checked_sub(bytes.len())
                .ok_or_else(|| io::Error::other("MCP output exceeds limit"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    serde_json::to_writer(Budget(limit), value).is_ok()
}

pub(super) struct BoundedTransport<R: AsyncRead + Unpin, W: AsyncWrite + Unpin> {
    inner: AsyncRwTransport<RoleServer, BoundedRead<R>, BoundedWrite<W>>,
    state: Arc<State>,
}
impl<R, W> BoundedTransport<R, W>
where
    R: AsyncRead + Unpin + Send,
    W: AsyncWrite + Unpin + Send + 'static,
{
    pub fn new(read: R, write: W, state: Arc<State>) -> Self {
        Self {
            inner: AsyncRwTransport::new_server(
                BoundedRead {
                    read,
                    line_bytes: 0,
                    state: state.clone(),
                },
                BoundedWrite::new(write, state.clone()),
            ),
            state,
        }
    }
}
impl<R, W> Transport<RoleServer> for BoundedTransport<R, W>
where
    R: AsyncRead + Unpin + Send,
    W: AsyncWrite + Unpin + Send + 'static,
{
    type Error = io::Error;
    fn send(
        &mut self,
        message: ServerJsonRpcMessage,
    ) -> impl Future<Output = io::Result<()>> + Send + 'static {
        let state = self.state.clone();
        let response_id = match &message {
            JsonRpcMessage::Response(response) => Some(response.id.clone()),
            JsonRpcMessage::Error(error) => error.id.clone(),
            _ => None,
        };
        let generation = response_id.as_ref().and_then(|id| {
            state
                .pending
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .1
                .get(id)
                .copied()
        });
        let bounded = fits(&message, MAX_OUTPUT_FRAME_BYTES);
        let send = self.inner.send(message);
        async move {
            if !bounded {
                state.fail(Error::Protocol("output_frame_too_large"));
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "MCP output frame exceeds limit",
                ));
            }
            let result = match tokio::time::timeout(WRITE_TIMEOUT, send).await {
                Ok(result) => result,
                Err(_) => Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "MCP output stalled",
                )),
            };
            if let Err(error) = &result {
                state.io_error(error);
            }
            if let Some(id) = response_id {
                let mut pending = state
                    .pending
                    .lock()
                    .unwrap_or_else(|error| error.into_inner());
                if pending.1.get(&id).copied() == generation {
                    pending.1.remove(&id);
                }
            }
            result
        }
    }
    async fn receive(&mut self) -> Option<ClientJsonRpcMessage> {
        if self.state.closed.load(Ordering::Acquire) {
            return None;
        }
        let message = self.inner.receive().await;
        let Some(message) = message else {
            self.state.close();
            return None;
        };
        if let JsonRpcMessage::Request(request) = &message {
            let mut pending = self
                .state
                .pending
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            if pending.1.contains_key(&request.id) {
                self.state.fail(Error::Protocol("duplicate_request_id"));
                return None;
            }
            if pending.1.len() >= MAX_IN_FLIGHT_REQUESTS {
                self.state
                    .fail(Error::Protocol("too_many_in_flight_requests"));
                return None;
            }
            pending.0 = pending.0.wrapping_add(1);
            let generation = pending.0;
            pending.1.insert(request.id.clone(), generation);
        }
        Some(message)
    }
    async fn close(&mut self) -> io::Result<()> {
        self.state.close();
        let result = match tokio::time::timeout(WRITE_TIMEOUT, self.inner.close()).await {
            Ok(result) => result,
            Err(_) => Err(io::Error::new(io::ErrorKind::TimedOut, "MCP close stalled")),
        };
        if let Err(error) = &result {
            self.state.io_error(error);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncWriteExt;

    #[derive(Clone, Copy)]
    enum Stall {
        Write,
        Flush,
        Shutdown,
    }
    struct StalledWriter(Stall);
    impl AsyncWrite for StalledWriter {
        fn poll_write(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            bytes: &[u8],
        ) -> Poll<io::Result<usize>> {
            if matches!(self.0, Stall::Write) {
                Poll::Pending
            } else {
                Poll::Ready(Ok(bytes.len()))
            }
        }
        fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            if matches!(self.0, Stall::Flush) {
                Poll::Pending
            } else {
                Poll::Ready(Ok(()))
            }
        }
        fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            if matches!(self.0, Stall::Shutdown) {
                Poll::Pending
            } else {
                Poll::Ready(Ok(()))
            }
        }
    }

    async fn internal_error_stall(stall: Stall) {
        let state = Arc::new(State::default());
        // Valid JSON with an invalid MCP shape causes rmcp to reply in receive().
        let mut transport =
            BoundedTransport::new(&b"{}\n"[..], StalledWriter(stall), state.clone());
        assert!(
            tokio::time::timeout(WRITE_TIMEOUT + Duration::from_secs(1), transport.receive())
                .await
                .expect("internal protocol-error write deadline")
                .is_none()
        );
        assert!(matches!(
            state.take_error(),
            Some(Error::Io {
                kind: io::ErrorKind::TimedOut,
                ..
            })
        ));
    }

    #[tokio::test]
    async fn sdk_internal_error_writes_are_bounded_without_timing_out_idle_reads() {
        let idle = async {
            let (_peer, wire) = tokio::io::duplex(64);
            let (read, write) = tokio::io::split(wire);
            let state = Arc::new(State::default());
            let mut transport = BoundedTransport::new(read, write, state.clone());
            assert!(
                tokio::time::timeout(
                    WRITE_TIMEOUT + Duration::from_millis(100),
                    transport.receive()
                )
                .await
                .is_err()
            );
            assert!(state.take_error().is_none());
            assert!(!state.closed.load(Ordering::Acquire));
        };
        let shutdown = async {
            let state = Arc::new(State::default());
            let mut writer = BoundedWrite {
                write: StalledWriter(Stall::Shutdown),
                deadline: None,
                state: state.clone(),
            };
            let error =
                tokio::time::timeout(WRITE_TIMEOUT + Duration::from_secs(1), writer.shutdown())
                    .await
                    .expect("writer shutdown deadline")
                    .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::TimedOut);
            assert!(state.closed.load(Ordering::Acquire));
        };
        tokio::join!(
            internal_error_stall(Stall::Write),
            internal_error_stall(Stall::Flush),
            idle,
            shutdown,
        );
    }
}
