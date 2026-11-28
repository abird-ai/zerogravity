//! Source-committed presentation is not transport delivery, ACK or playback.
pub use crate::router::ResponseEvent;
use crate::router::{RequestEvents, ServiceError, event_channel::mpsc, pending::ServingCharge};
use std::task::{Context, Poll};
use std::time::Duration;
pub use zerogravity_core::state::CommittedOutput;
pub use zerogravity_core::task::OutputMilestone;

/// Text events come from the original successful session publication. No
/// synthetic `CommittedOutput`/root is minted to adapt the old skeleton API.
pub trait OutputStream: Send {
    fn next(&mut self) -> crate::Result<Option<ResponseEvent>>;
    /// Requests cancellation; completion still comes from the execution owner.
    fn cancel(&mut self) -> crate::Result<()>;

    fn request_id(&self) -> Option<u64> {
        None
    }

    /// Wakeable view of the same owning receipt, without a runtime or relay queue.
    fn poll_next_async(&mut self, _cx: &mut Context<'_>) -> Poll<Result<OutputPoll, ServiceError>> {
        Poll::Ready(Err(ServiceError::new(
            400,
            "unsupported",
            "async polling unavailable on this stream",
        )))
    }

    /// Receive at most one event; timeout bounds receiver waiting, not
    /// synchronous validation/admission at a pipeline stage boundary.
    /// Callers can interleave cancellation with polling. No new event queue.
    fn poll_next(&mut self, _timeout: Duration) -> Result<OutputPoll, ServiceError> {
        Err(ServiceError::new(
            400,
            "unsupported",
            "bounded polling unavailable on this stream",
        ))
    }
}
pub enum OutputPoll {
    Pending,
    Event(ResponseEvent),
    Finished,
}
pub(crate) struct TextOutputStream {
    events: RequestEvents,
    finished: bool,
    _charge: ServingCharge,
}
impl TextOutputStream {
    pub(crate) fn new(events: RequestEvents, charge: ServingCharge) -> Self {
        Self {
            events,
            finished: false,
            _charge: charge,
        }
    }
}
impl OutputStream for TextOutputStream {
    fn next(&mut self) -> crate::Result<Option<ResponseEvent>> {
        next_blocking(self)
    }
    fn poll_next(&mut self, timeout: Duration) -> Result<OutputPoll, ServiceError> {
        if self.finished {
            return Ok(OutputPoll::Finished);
        }
        let result = poll_event(&self.events, timeout);
        self.finished = match &result {
            Ok(OutputPoll::Event(event)) => {
                matches!(event, ResponseEvent::Done { .. } | ResponseEvent::Error(_))
            }
            Ok(OutputPoll::Pending) => false,
            _ => true,
        };
        result
    }
    fn request_id(&self) -> Option<u64> {
        Some(self.events.id)
    }
    fn poll_next_async(&mut self, cx: &mut Context<'_>) -> Poll<Result<OutputPoll, ServiceError>> {
        if self.finished {
            return Poll::Ready(Ok(OutputPoll::Finished));
        }
        let result = std::task::ready!(poll_event_async(&self.events, cx));
        self.finished = !matches!(
            &result,
            Ok(OutputPoll::Pending)
                | Ok(OutputPoll::Event(
                    ResponseEvent::Text(_) | ResponseEvent::TokenText { .. }
                ))
        );
        Poll::Ready(result)
    }
    fn cancel(&mut self) -> crate::Result<()> {
        if !self.finished {
            self.events.cancel();
        }
        Ok(())
    }
}

/// Shared original event receiver. Zero timeout is nonblocking. Clamp
/// individual waits to avoid unbounded waits/Instant overflow in callers.
pub(crate) fn poll_event(
    events: &RequestEvents,
    timeout: Duration,
) -> Result<OutputPoll, ServiceError> {
    match events
        .events
        .recv_timeout(timeout.min(Duration::from_secs(30)))
    {
        Ok(event) => Ok(OutputPoll::Event(event)),
        Err(mpsc::RecvTimeoutError::Timeout) => Ok(OutputPoll::Pending),
        Err(mpsc::RecvTimeoutError::Disconnected) => Err(ServiceError::new(
            500,
            "worker_disconnected",
            "text worker disconnected before terminal output",
        )),
    }
}

pub(crate) fn poll_event_async(
    events: &RequestEvents,
    cx: &mut Context<'_>,
) -> Poll<Result<OutputPoll, ServiceError>> {
    match std::task::ready!(events.events.poll_recv(cx)) {
        Ok(event) => Poll::Ready(Ok(OutputPoll::Event(event))),
        Err(_) => Poll::Ready(Err(ServiceError::new(
            500,
            "worker_disconnected",
            "text worker disconnected before terminal output; physical completion may be unknown",
        ))),
    }
}

pub(crate) fn next_blocking(stream: &mut dyn OutputStream) -> crate::Result<Option<ResponseEvent>> {
    loop {
        match stream
            .poll_next(Duration::from_secs(30))
            .map_err(crate::runtime::task_error)?
        {
            OutputPoll::Event(event) => return Ok(Some(event)),
            OutputPoll::Finished => return Ok(None),
            OutputPoll::Pending => continue,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router::pending::{CancelToken, ServingHost};
    use std::sync::atomic::Ordering;
    use std::task::Waker;
    use zerogravity_core::resource_arbiter::AllocationClass;

    #[test]
    fn cancellation_requests_execution_but_keeps_the_original_receipt_drainable() {
        let host = ServingHost::isolated(4096).unwrap();
        let charge = host
            .charge("test", "stream", AllocationClass::Output, 1)
            .unwrap();
        let (sender, receiver) = mpsc::sync_channel(1);
        let cancel = CancelToken::standalone();
        let flag = cancel.flag().clone();
        let events = RequestEvents::new(17, "test".into(), receiver, cancel, None, None);
        let mut stream = TextOutputStream::new(events, charge);
        assert_eq!(stream.request_id(), Some(17));
        stream.cancel().unwrap();
        assert!(flag.load(Ordering::Acquire));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(stream.poll_next_async(&mut cx).is_pending());
        sender.fail_terminal(ResponseEvent::Error(ServiceError::new(
            499,
            "cancelled",
            "execution cancelled",
        )));
        assert!(
            matches!(stream.poll_next_async(&mut cx), Poll::Ready(Ok(OutputPoll::Event(ResponseEvent::Error(error)))) if error.code == "cancelled")
        );
        assert!(matches!(
            stream.poll_next_async(&mut cx),
            Poll::Ready(Ok(OutputPoll::Finished))
        ));
    }

    #[test]
    fn missing_worker_terminal_is_an_error_instead_of_successful_eof() {
        let host = ServingHost::isolated(4096).unwrap();
        let charge = host
            .charge("test", "stream", AllocationClass::Output, 1)
            .unwrap();
        let (sender, receiver) = mpsc::sync_channel(1);
        let events = RequestEvents::new(
            18,
            "test".into(),
            receiver,
            CancelToken::standalone(),
            None,
            None,
        );
        let mut stream = TextOutputStream::new(events, charge);
        drop(sender);
        let mut cx = Context::from_waker(Waker::noop());
        assert!(
            matches!(stream.poll_next_async(&mut cx), Poll::Ready(Err(error)) if error.code == "worker_disconnected")
        );
    }
}
