//! Foreground process cancellation; callbacks only request retirement.
use std::{
    io,
    sync::{Arc, atomic::AtomicBool},
};

pub(super) struct CancellationSignals {
    #[cfg(unix)]
    ids: [Option<signal_hook::SigId>; 3],
}

impl CancellationSignals {
    #[cfg(any(
        windows,
        feature = "serve",
        all(
            feature = "acquisition",
            any(target_os = "linux", target_os = "macos", windows)
        ),
        all(
            any(target_os = "linux", target_os = "macos", windows),
            feature = "native"
        )
    ))]
    pub(super) fn register(cancel: Arc<AtomicBool>) -> io::Result<Self> {
        Self::register_inner(cancel, false)
    }

    #[cfg(any(feature = "tui", feature = "web"))]
    pub(super) fn register_terminal(cancel: Arc<AtomicBool>) -> io::Result<Self> {
        Self::register_inner(cancel, true)
    }

    fn register_inner(cancel: Arc<AtomicBool>, hangup: bool) -> io::Result<Self> {
        #[cfg(unix)]
        {
            use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
            let mut registered = Self { ids: [None; 3] };
            for (slot, signal) in registered.ids.iter_mut().zip(
                [SIGINT, SIGTERM, SIGHUP]
                    .into_iter()
                    .take(if hangup { 3 } else { 2 }),
            ) {
                *slot = Some(signal_hook::flag::register(signal, cancel.clone())?);
            }
            Ok(registered)
        }
        #[cfg(windows)]
        {
            let _ = hangup;
            windows::register(cancel)?;
            Ok(Self {})
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (cancel, hangup);
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "process cancellation unavailable on this OS",
            ))
        }
    }
}

impl Drop for CancellationSignals {
    fn drop(&mut self) {
        #[cfg(unix)]
        for id in self.ids.iter_mut().filter_map(Option::take) {
            signal_hook::low_level::unregister(id);
        }
        #[cfg(windows)]
        windows::unregister();
    }
}

#[cfg(windows)]
mod windows {
    use super::*;
    use std::sync::{Mutex, atomic::Ordering};
    use windows_sys::Win32::System::Console::{
        CTRL_BREAK_EVENT, CTRL_C_EVENT, SetConsoleCtrlHandler,
    };

    // One foreground CLI command owns console cancellation at a time.
    static CANCEL: Mutex<Option<Arc<AtomicBool>>> = Mutex::new(None);

    unsafe extern "system" fn handler(event: u32) -> i32 {
        // Console callbacks run on an OS thread, not a POSIX signal frame.
        // Forced close/logoff/shutdown are not joined-retirement promises.
        if !matches!(event, CTRL_C_EVENT | CTRL_BREAK_EVENT) {
            return 0;
        }
        let Ok(cancel) = CANCEL.lock() else { return 0 };
        if let Some(cancel) = &*cancel {
            cancel.store(true, Ordering::Release);
            1
        } else {
            0
        }
    }

    pub(super) fn register(cancel: Arc<AtomicBool>) -> io::Result<()> {
        let mut slot = CANCEL
            .lock()
            .map_err(|_| io::Error::other("console cancellation lock poisoned"))?;
        if slot.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "console cancellation already owned",
            ));
        }
        // SAFETY: static handler with the system ABI. It only stores a flag.
        if unsafe { SetConsoleCtrlHandler(Some(handler), 1) } == 0 {
            return Err(io::Error::last_os_error());
        }
        *slot = Some(cancel);
        Ok(())
    }

    pub(super) fn unregister() {
        // Do not hold the flag lock across OS unregister.
        // SAFETY: same static handler registered above.
        unsafe { SetConsoleCtrlHandler(Some(handler), 0) };
        if let Ok(mut slot) = CANCEL.lock() {
            *slot = None;
        }
    }
}
