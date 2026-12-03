//! Cancel pending synchronous IO without detaching its live worker.
use std::{
    os::windows::io::AsRawHandle,
    thread::{self, JoinHandle},
    time::Duration,
};
use windows_sys::Win32::System::IO::CancelSynchronousIo;

/// Caller first requests stop and wakes any idle application-level wait.
/// Retry covers the race between the worker's stop check and OS IO entry.
pub(crate) fn cancel_pending<T>(thread: &JoinHandle<T>) {
    while !thread.is_finished() {
        // The original thread and IO handles remain owned until completion.
        unsafe { CancelSynchronousIo(thread.as_raw_handle()) };
        thread::sleep(Duration::from_millis(1));
    }
}
