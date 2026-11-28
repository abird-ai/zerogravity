//! Charged, bounded event transport.
//!
//! This keeps the original `std::mpsc::sync_channel` API shape used by the
//! serving code, but the fixed-layout slots are allocated explicitly so the
//! router can admit their real storage before publishing a request.

use super::dispatch::ServiceError;
use super::pending::{ServingCharge, ServingHost, allocate_slots, checked_sum, slot_bytes};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};
use zerogravity_core::resource_arbiter::AllocationClass;

pub mod mpsc {
    use super::*;
    pub use std::sync::mpsc::RecvError;

    pub struct SyncSender<T> {
        inner: Arc<Inner<T>>,
    }
    pub struct Receiver<T> {
        inner: Arc<Inner<T>>,
    }
    pub(super) struct Inner<T> {
        state: Mutex<State<T>>,
        ready: Condvar,
        // The exact slot/control envelope stays charged for the whole channel
        // lifetime, including clones retained by fallback error readers.
        _charge: Option<ServingCharge>,
    }
    struct State<T> {
        slots: Box<[Option<T>]>,
        head: usize,
        len: usize,
        senders: usize,
        receiver_closed: bool,
        async_reader: Option<Waker>,
        // One original outcome, independent of the bounded delta inventory.
        terminal: Option<T>,
        terminal_published: bool,
        terminal_sealed: bool,
        disconnected: Option<T>,
        cancelled_disconnect: Option<(Arc<std::sync::atomic::AtomicBool>, T)>,
        async_terminal: Option<Waker>,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub enum TrySendError<T> {
        Full(T),
        Disconnected(T),
    }
    #[derive(Debug, PartialEq, Eq)]
    pub enum TryRecvError {
        Empty,
        Disconnected,
    }
    #[derive(Debug, PartialEq, Eq)]
    pub enum RecvTimeoutError {
        Timeout,
        Disconnected,
    }

    pub fn channel_bytes<T>(capacity: usize) -> Result<u64, ServiceError> {
        let slots = slot_bytes::<T>(capacity)?;
        let control = u64::try_from(
            std::mem::size_of::<Inner<T>>()
                .checked_add(2 * std::mem::size_of::<usize>())
                .and_then(|n| n.checked_add(std::mem::align_of::<Inner<T>>()))
                .ok_or_else(|| ServiceError::new(400, "size_overflow", "event size overflow"))?,
        )
        .map_err(|_| ServiceError::new(400, "size_overflow", "event size overflow"))?;
        checked_sum(&[slots, control])
    }

    #[cfg(test)]
    pub(crate) fn sync_channel<T>(capacity: usize) -> (SyncSender<T>, Receiver<T>) {
        build_channel(capacity, None).expect("event transport allocation")
    }
    /// Charged production transport. `owner`/`session` identify the request
    /// whose payload slots are admitted; the charge stays on `Inner`.
    pub fn try_sync_channel<T>(
        host: &ServingHost,
        owner: &str,
        session: &str,
        capacity: usize,
    ) -> Result<(SyncSender<T>, Receiver<T>), ServiceError> {
        let charge = host.charge(
            owner,
            session,
            AllocationClass::Scratch,
            channel_bytes::<T>(capacity)?,
        )?;
        build_channel(capacity, Some(charge))
    }
    fn build_channel<T>(
        capacity: usize,
        charge: Option<ServingCharge>,
    ) -> Result<(SyncSender<T>, Receiver<T>), ServiceError> {
        if capacity == 0 {
            return Err(ServiceError::new(
                400,
                "invalid_config",
                "event transport capacity must be positive",
            ));
        }
        let slots = allocate_slots::<T>(capacity)?;
        let inner = Arc::new(Inner {
            state: Mutex::new(State {
                slots,
                head: 0,
                len: 0,
                senders: 1,
                receiver_closed: false,
                async_reader: None,
                terminal: None,
                terminal_published: false,
                terminal_sealed: false,
                disconnected: None,
                cancelled_disconnect: None,
                async_terminal: None,
            }),
            ready: Condvar::new(),
            _charge: charge,
        });
        Ok((
            SyncSender {
                inner: Arc::clone(&inner),
            },
            Receiver { inner },
        ))
    }
    impl<T> Clone for SyncSender<T> {
        fn clone(&self) -> Self {
            let mut state = self.inner.state.lock().expect("event channel");
            state.senders += 1;
            Self {
                inner: Arc::clone(&self.inner),
            }
        }
    }
    impl<T> SyncSender<T> {
        /// Fallback supplied by the request owner; producer loss is never EOF success.
        pub fn on_disconnect(&self, event: T) {
            let previous = self
                .inner
                .state
                .lock()
                .expect("event channel")
                .disconnected
                .replace(event);
            drop(previous);
        }
        /// Queued cancellation is finalized when its last execution owner drops,
        /// outside the pending-queue locks. Unwinding still reports producer loss.
        pub fn on_cancelled_disconnect(&self, flag: Arc<std::sync::atomic::AtomicBool>, event: T) {
            let previous = self
                .inner
                .state
                .lock()
                .expect("event channel")
                .cancelled_disconnect
                .replace((flag, event));
            drop(previous);
        }
        /// Retain the original native outcome even while delta delivery is blocked.
        /// First publication wins; this never establishes physical retirement.
        pub fn publish_terminal(&self, event: T) {
            let mut state = self.inner.state.lock().expect("event channel");
            if state.terminal_published {
                return;
            }
            state.terminal_published = true;
            state.terminal = Some(event);
            let wake = state.async_terminal.take();
            self.inner.ready.notify_all();
            drop(state);
            if let Some(wake) = wake {
                wake.wake();
            }
        }
        /// Presentation failed before the result was sealed. An independently
        /// consumed native result stays consumed; otherwise report the failure
        /// instead of silently dropping the remaining committed deltas.
        pub fn fail_terminal(&self, event: T) {
            let mut state = self.inner.state.lock().expect("event channel");
            if state.terminal_sealed || (state.terminal_published && state.terminal.is_none()) {
                return;
            }
            state.terminal_published = true;
            state.terminal_sealed = true;
            let previous = state.terminal.replace(event);
            let wake = state.async_reader.take();
            let terminal_wake = state.async_terminal.take();
            self.inner.ready.notify_all();
            drop(state);
            drop(previous);
            if let Some(wake) = wake {
                wake.wake();
            }
            if let Some(wake) = terminal_wake {
                wake.wake();
            }
        }
        /// Publish the terminal event to delta consumers only after all preceding
        /// deltas have entered their original queue.
        pub fn seal_terminal(&self) {
            let mut state = self.inner.state.lock().expect("event channel");
            state.terminal_sealed = true;
            let wake = state.async_reader.take();
            self.inner.ready.notify_all();
            drop(state);
            if let Some(wake) = wake {
                wake.wake();
            }
        }
        pub fn try_send(&self, item: T) -> Result<(), TrySendError<T>> {
            let mut state = self.inner.state.lock().expect("event channel");
            if state.receiver_closed {
                return Err(TrySendError::Disconnected(item));
            }
            let capacity = state.slots.len();
            if state.len == capacity {
                return Err(TrySendError::Full(item));
            }
            let index = (state.head + state.len) % capacity;
            state.slots[index] = Some(item);
            state.len += 1;
            self.inner.ready.notify_one();
            let wake = state.async_reader.take();
            drop(state);
            if let Some(wake) = wake {
                wake.wake();
            }
            Ok(())
        }
    }
    impl<T> Drop for SyncSender<T> {
        fn drop(&mut self) {
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.senders = state.senders.saturating_sub(1);
            if state.senders == 0 {
                // An unsealed outcome still has undelivered deltas. Producer
                // loss reports interruption rather than silently dropping them.
                let result_consumed = state.terminal_published && state.terminal.is_none();
                let mut unused_fallback = None;
                let abandoned = if !state.terminal_sealed && !result_consumed {
                    let fallback = match state.cancelled_disconnect.take() {
                        Some((flag, event))
                            if !std::thread::panicking()
                                && flag.load(std::sync::atomic::Ordering::Acquire) =>
                        {
                            unused_fallback = state.disconnected.take();
                            Some(event)
                        }
                        Some((_, event)) => {
                            unused_fallback = Some(event);
                            state.disconnected.take()
                        }
                        None => state.disconnected.take(),
                    };
                    if fallback.is_some() {
                        state.terminal_published = true;
                        std::mem::replace(&mut state.terminal, fallback)
                    } else {
                        None
                    }
                } else {
                    None
                };
                state.terminal_sealed = true;
                self.inner.ready.notify_all();
                let wake = state.async_reader.take();
                let terminal_wake = state.async_terminal.take();
                drop(state);
                drop(abandoned);
                drop(unused_fallback);
                if let Some(wake) = wake {
                    wake.wake();
                }
                if let Some(wake) = terminal_wake {
                    wake.wake();
                }
            }
        }
    }
    impl<T> Receiver<T> {
        fn pop(state: &mut State<T>) -> Option<T> {
            if state.len == 0 {
                return if state.terminal_sealed {
                    state.terminal.take()
                } else {
                    None
                };
            }
            let capacity = state.slots.len();
            let index = state.head;
            let value = state.slots[index].take();
            state.head = (state.head + 1) % capacity;
            state.len -= 1;
            value
        }
        /// Alternative sole result consumption. Unlike `poll_recv`, this can
        /// return the native outcome before queued deltas are drained. Do not
        /// combine both consuming views when a terminal event is required.
        pub fn poll_terminal(&self, cx: &mut Context<'_>) -> Poll<Result<T, RecvError>> {
            let mut state = self.inner.state.lock().expect("event channel");
            if let Some(event) = state.terminal.take() {
                return Poll::Ready(Ok(event));
            }
            if state.senders == 0 || state.terminal_published {
                return Poll::Ready(Err(RecvError));
            }
            if state
                .async_terminal
                .as_ref()
                .is_none_or(|w| !w.will_wake(cx.waker()))
            {
                state.async_terminal = Some(cx.waker().clone());
            }
            Poll::Pending
        }
        pub fn try_recv(&self) -> Result<T, TryRecvError> {
            let mut state = self.inner.state.lock().expect("event channel");
            if let Some(value) = Self::pop(&mut state) {
                self.inner.ready.notify_one();
                return Ok(value);
            }
            if state.senders == 0 {
                Err(TryRecvError::Disconnected)
            } else {
                Err(TryRecvError::Empty)
            }
        }
        /// Transport-neutral readiness for the single owning receiver.
        /// Registration and the empty check share the queue lock: no lost
        /// wake between publication and parking, and no second event queue.
        pub fn poll_recv(&self, cx: &mut Context<'_>) -> Poll<Result<T, RecvError>> {
            let mut state = self.inner.state.lock().expect("event channel");
            if let Some(value) = Self::pop(&mut state) {
                self.inner.ready.notify_one();
                return Poll::Ready(Ok(value));
            }
            if state.senders == 0 {
                return Poll::Ready(Err(RecvError));
            }
            if state
                .async_reader
                .as_ref()
                .is_none_or(|w| !w.will_wake(cx.waker()))
            {
                state.async_reader = Some(cx.waker().clone());
            }
            Poll::Pending
        }
        pub fn recv_timeout(&self, timeout: Duration) -> Result<T, RecvTimeoutError> {
            let deadline = Instant::now() + timeout;
            let mut state = self.inner.state.lock().expect("event channel");
            loop {
                if let Some(value) = Self::pop(&mut state) {
                    self.inner.ready.notify_one();
                    return Ok(value);
                }
                if state.senders == 0 {
                    return Err(RecvTimeoutError::Disconnected);
                }
                let now = Instant::now();
                if now >= deadline {
                    return Err(RecvTimeoutError::Timeout);
                }
                let (next, _) = self
                    .inner
                    .ready
                    .wait_timeout(state, deadline - now)
                    .expect("event wait");
                state = next;
            }
        }
        pub fn recv(&self) -> Result<T, RecvError> {
            let mut state = self.inner.state.lock().expect("event channel");
            loop {
                if let Some(value) = Self::pop(&mut state) {
                    self.inner.ready.notify_one();
                    return Ok(value);
                }
                if state.senders == 0 {
                    return Err(RecvError);
                }
                state = self.inner.ready.wait(state).expect("event wait");
            }
        }
    }
    impl<T> Drop for Receiver<T> {
        fn drop(&mut self) {
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.receiver_closed = true;
            // Remove a retained task waker before dropping the receiver.
            let wake = state.async_reader.take();
            let terminal_wake = state.async_terminal.take();
            self.inner.ready.notify_all();
            // Retire the private, possibly unsealed result outside the lock too.
            state.terminal_sealed = true;
            let fallback = state.disconnected.take();
            let cancelled_fallback = state.cancelled_disconnect.take();
            drop(state);
            drop(wake);
            drop(terminal_wake);
            drop(fallback);
            drop(cancelled_fallback);
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // Retire each payload outside the channel lock: a payload may own
            // another sender or a host charge whose Drop re-enters this
            // channel or the serving ledger. `receiver_closed` already refuses
            // new sends, so the pop/reset cycle cannot lose a live item.
            loop {
                let value = Self::pop(&mut state);
                drop(state);
                match value {
                    Some(value) => drop(value),
                    None => return,
                }
                state = self
                    .inner
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
    }
}

/// Control storage for the cancel handle and its condition variable. These
/// are actual fixed-size synchronization objects, not a request heuristic.
pub fn cancel_bytes() -> Result<u64, ServiceError> {
    let bytes = std::mem::size_of::<super::pending::CancelToken>()
        .checked_add(std::mem::size_of::<std::sync::atomic::AtomicBool>())
        .and_then(|n| n.checked_add(4 * std::mem::size_of::<usize>()))
        .and_then(|n| n.checked_add(std::mem::size_of::<Condvar>()))
        .ok_or_else(|| ServiceError::new(400, "size_overflow", "cancel size overflow"))?;
    u64::try_from(bytes)
        .map_err(|_| ServiceError::new(400, "size_overflow", "cancel size overflow"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn async_receiver_wakes_on_publication_and_last_sender_drop() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::task::Wake;

        struct Count(AtomicUsize);
        impl Wake for Count {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let (sender, receiver) = mpsc::sync_channel::<u8>(1);
        let count = Arc::new(Count(AtomicUsize::new(0)));
        let waker = Waker::from(count.clone());
        let mut cx = Context::from_waker(&waker);
        assert!(receiver.poll_recv(&mut cx).is_pending());
        assert!(sender.try_send(7).is_ok());
        assert_eq!(count.0.load(Ordering::Relaxed), 1);
        assert!(matches!(receiver.poll_recv(&mut cx), Poll::Ready(Ok(7))));
        assert!(receiver.poll_recv(&mut cx).is_pending());
        drop(sender);
        assert_eq!(count.0.load(Ordering::Relaxed), 2);
        assert!(matches!(receiver.poll_recv(&mut cx), Poll::Ready(Err(_))));

        // A receiver that is dropped while parked cannot retain a task via
        // its surviving sender's channel.
        let (sender, receiver) = mpsc::sync_channel::<u8>(1);
        let refs = Arc::strong_count(&count);
        assert!(receiver.poll_recv(&mut cx).is_pending());
        assert_eq!(Arc::strong_count(&count), refs + 1);
        drop(receiver);
        assert_eq!(Arc::strong_count(&count), refs);
        assert!(sender.try_send(9).is_err());
    }

    #[test]
    fn terminal_error_survives_full_delta_queue_and_producer_loss() {
        let (sender, receiver) = mpsc::sync_channel(1);
        sender.on_disconnect(99);
        assert!(sender.try_send(7).is_ok());
        sender.fail_terminal(42);
        drop(sender);
        assert_eq!(receiver.recv().unwrap(), 7);
        assert_eq!(receiver.recv().unwrap(), 42);
        assert!(receiver.recv().is_err());
    }

    #[test]
    fn producer_loss_wakes_terminal_waiter_without_delta_credit() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::task::Wake;
        struct Count(AtomicUsize);
        impl Wake for Count {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let (sender, receiver) = mpsc::sync_channel(1);
        sender.on_disconnect(99);
        assert!(sender.try_send(7).is_ok());
        let count = Arc::new(Count(AtomicUsize::new(0)));
        let waker = Waker::from(count.clone());
        let mut cx = Context::from_waker(&waker);
        assert!(receiver.poll_terminal(&mut cx).is_pending());
        let other = sender.clone();
        drop(sender);
        assert_eq!(count.0.load(Ordering::Relaxed), 0);
        drop(other);
        assert_eq!(count.0.load(Ordering::Relaxed), 1);
        assert!(matches!(
            receiver.poll_terminal(&mut cx),
            Poll::Ready(Ok(99))
        ));
        assert_eq!(receiver.recv().unwrap(), 7);
    }

    #[test]
    fn unsealed_success_cannot_hide_abandoned_delta_delivery() {
        let (sender, receiver) = mpsc::sync_channel(1);
        sender.on_disconnect(99);
        assert!(sender.try_send(7).is_ok());
        sender.publish_terminal(42);
        drop(sender);
        assert_eq!(receiver.recv().unwrap(), 7);
        assert_eq!(receiver.recv().unwrap(), 99);
    }

    #[test]
    fn consuming_native_terminal_cannot_publish_a_second_fallback_result() {
        let (sender, receiver) = mpsc::sync_channel(1);
        sender.on_disconnect(99);
        sender.publish_terminal(42);
        let mut cx = Context::from_waker(Waker::noop());
        assert!(matches!(
            receiver.poll_terminal(&mut cx),
            Poll::Ready(Ok(42))
        ));
        drop(sender);
        assert!(matches!(
            receiver.poll_terminal(&mut cx),
            Poll::Ready(Err(_))
        ));
    }

    #[test]
    fn cancelled_execution_owner_drop_reports_cancellation_but_unwinding_reports_loss() {
        use std::sync::atomic::AtomicBool;
        for panic in [false, true] {
            let (sender, receiver) = mpsc::sync_channel(1);
            sender.on_disconnect(99);
            sender.on_cancelled_disconnect(Arc::new(AtomicBool::new(true)), 42);
            assert!(sender.try_send(7).is_ok());
            let worker = std::thread::spawn(move || {
                let _owner = sender;
                assert!(!panic, "injected worker loss after cancellation request");
            });
            assert_eq!(worker.join().is_err(), panic);
            assert_eq!(receiver.recv().unwrap(), 7);
            assert_eq!(receiver.recv().unwrap(), if panic { 99 } else { 42 });
        }
    }

    #[test]
    fn receiver_retains_channel_charge_after_sender_drop() {
        let host = ServingHost::isolated(512).unwrap();
        let (sender, receiver) = mpsc::try_sync_channel::<u8>(&host, "test", "event", 2).unwrap();
        let charged = host.serving_bytes();
        drop(sender);
        assert_eq!(host.serving_bytes(), charged);
        assert_eq!(
            receiver.recv_timeout(Duration::from_millis(1)),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
        drop(receiver);
        assert_eq!(host.serving_bytes(), 0);
    }

    #[test]
    fn sender_retains_channel_charge_until_last_owner_drops() {
        let host = ServingHost::isolated(512).unwrap();
        let (sender, receiver) = mpsc::try_sync_channel::<u8>(&host, "test", "event", 2).unwrap();
        let charged = host.serving_bytes();
        assert!(charged > 0);
        drop(receiver);
        assert_eq!(host.serving_bytes(), charged);
        assert!(sender.try_send(1).is_err());
        drop(sender);
        assert_eq!(host.serving_bytes(), 0);
    }

    #[test]
    fn receiver_retires_payloads_outside_the_channel_lock() {
        use std::sync::atomic::{AtomicBool, Ordering};
        struct Probe {
            sender: Option<mpsc::SyncSender<Probe>>,
            reentered: Arc<AtomicBool>,
        }
        impl Drop for Probe {
            fn drop(&mut self) {
                let Some(sender) = self.sender.take() else {
                    return;
                };
                let placeholder = Probe {
                    sender: None,
                    reentered: Arc::clone(&self.reentered),
                };
                match sender.try_send(placeholder) {
                    Err(mpsc::TrySendError::Disconnected(placeholder)) => {
                        drop(placeholder);
                        self.reentered.store(true, Ordering::Release);
                    }
                    _ => panic!("receiver must close before retiring payloads"),
                }
            }
        }
        let host = ServingHost::isolated(512).unwrap();
        let (sender, receiver) =
            mpsc::try_sync_channel::<Probe>(&host, "test", "reentrant", 2).unwrap();
        let reentered = Arc::new(AtomicBool::new(false));
        assert!(
            sender
                .try_send(Probe {
                    sender: Some(sender.clone()),
                    reentered: Arc::clone(&reentered),
                })
                .is_ok()
        );
        // Under the old drop the receiver held the state lock while dropping
        // this payload, so the re-entrant send would deadlock.
        drop(receiver);
        assert!(reentered.load(Ordering::Acquire));
        assert!(host.serving_bytes() > 0);
        drop(sender);
        assert_eq!(host.serving_bytes(), 0);
    }
}
