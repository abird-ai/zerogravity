//! Process command boundary over the native Service owner.
use zerogravity::{Client, Result, RuntimeBuilder, Service, control::ControlError};

pub(crate) fn with_default_service<T>(work: impl FnOnce(&Client) -> Result<T>) -> Result<T> {
    with_service(zerogravity::Runtime::builder(), work)
}

pub(crate) fn with_service<T>(
    runtime: RuntimeBuilder,
    work: impl FnOnce(&Client) -> Result<T>,
) -> Result<T> {
    crate::output::operational::start(crate::output::operational::Mode::Command);
    let service = Service::builder()
        .runtime_builder(runtime)
        .operational(crate::output::operational::service_log())
        .build_blocking()
        .map_err(ControlError::into_core)?;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&service.client())));
    let cleanup = service.shutdown_blocking().map_err(ControlError::into_core);
    match result {
        Ok(Ok(value)) => cleanup.map(|()| value),
        Ok(Err(primary)) => {
            if let Err(cleanup) = cleanup {
                crate::output::emit!(Warning, "Service cleanup failed: {cleanup}");
            }
            Err(primary)
        }
        Err(panic) => {
            if let Err(cleanup) = cleanup {
                crate::output::emit!(Warning, "Service cleanup failed: {cleanup}");
            }
            std::panic::resume_unwind(panic)
        }
    }
}

/// Observe process cancellation while draining the exact native terminal result.
#[cfg(all(
    feature = "model-qwen35",
    any(
        all(feature = "cpu", feature = "text"),
        any(
            all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ),
            all(
                target_os = "linux",
                all(feature = "text", any(feature = "cuda", feature = "hip"))
            )
        )
    )
))]
pub(crate) fn wait_operation<T>(
    mut operation: zerogravity::service::Operation<T>,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<T> {
    use std::{
        future::Future,
        pin::Pin,
        sync::{Arc, atomic::Ordering},
        task::{Context, Poll, Wake, Waker},
        thread,
        time::Duration,
    };
    struct WakeThread(thread::Thread);
    impl Wake for WakeThread {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(WakeThread(thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        if cancel.load(Ordering::Acquire) {
            operation.cancel();
        }
        if let Poll::Ready(result) = Pin::new(&mut operation).poll(&mut cx) {
            return result.map_err(ControlError::into_core);
        }
        thread::park_timeout(Duration::from_millis(20));
    }
}
