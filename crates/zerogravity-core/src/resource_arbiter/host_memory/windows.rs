//! Physical and commit budgets; unobserved job ancestry is not free memory.
use super::HostMemoryObservation;
use std::{mem::size_of, ptr::null_mut};
use windows_sys::Win32::System::{
    JobObjects::IsProcessInJob,
    SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX},
    Threading::GetCurrentProcess,
};

pub(super) fn observe() -> HostMemoryObservation {
    let mut in_job = 0;
    // SAFETY: pseudo-handle for this process, valid writable BOOL.
    if unsafe { IsProcessInJob(GetCurrentProcess(), null_mut(), &mut in_job) } == 0 || in_job != 0 {
        // A containing job may constrain commit; nested limits are not all
        // discoverable through the current job handle.
        return HostMemoryObservation::unknown("effective Windows job memory limits unknown");
    }
    let mut status = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: initialized structure of the specified size, owned output.
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return HostMemoryObservation::unknown("Windows GlobalMemoryStatusEx unavailable");
    }
    let ceiling = status.ullTotalPhys.min(status.ullTotalPageFile);
    if ceiling == 0 {
        return HostMemoryObservation::unknown("Windows physical/commit budget unavailable");
    }
    HostMemoryObservation {
        ceiling: Some(ceiling),
        available: Some(
            status
                .ullAvailPhys
                .min(status.ullAvailPageFile)
                .min(ceiling),
        ),
        provenance: "Windows GlobalMemoryStatusEx physical and process commit budget".into(),
    }
}
