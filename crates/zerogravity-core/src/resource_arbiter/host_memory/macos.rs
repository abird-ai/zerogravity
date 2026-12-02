//! Mach VM observations; exclude active pages and swap from the cold budget.
use super::HostMemoryObservation;
use std::{
    mem::{size_of, zeroed},
    ptr::null_mut,
};

// libc exposes the other Mach calls and types, but not this send-right release.
unsafe extern "C" {
    fn mach_port_deallocate(
        task: libc::mach_port_t,
        name: libc::mach_port_t,
    ) -> libc::kern_return_t;
}

pub(super) fn observe() -> HostMemoryObservation {
    // A finite process address/data limit is not a host-wide memory counter.
    for resource in [libc::RLIMIT_AS, libc::RLIMIT_DATA] {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: valid resource and writable rlimit.
        if unsafe { libc::getrlimit(resource, &mut limit) } != 0
            || limit.rlim_cur != libc::RLIM_INFINITY
        {
            return HostMemoryObservation::unknown("effective macOS process memory limits unknown");
        }
    }
    let mut total = 0u64;
    let mut len = size_of::<u64>();
    // SAFETY: bounded writable u64, read-only sysctl; sysconf has no pointers.
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut total as *mut u64).cast(),
            &mut len,
            null_mut(),
            0,
        )
    } != 0
        || len != size_of::<u64>()
        || total == 0
        || page_size <= 0
    {
        return HostMemoryObservation::unknown("macOS physical memory observation unavailable");
    }
    // SAFETY: Mach returns a send right; release it on every result path.
    // Zero is a valid bit pattern for the integer counters. Older kernels may
    // fill a shorter structure; only use the leading free/inactive counters.
    #[allow(deprecated)]
    let (result, stats, count) = unsafe {
        let host = libc::mach_host_self();
        let mut stats: libc::vm_statistics64 = zeroed();
        let mut count = libc::HOST_VM_INFO64_COUNT;
        let result = libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            (&mut stats as *mut libc::vm_statistics64).cast(),
            &mut count,
        );
        mach_port_deallocate(libc::mach_task_self(), host);
        (result, stats, count)
    };
    if result != libc::KERN_SUCCESS || count < 3 {
        return HostMemoryObservation::unknown("macOS Mach VM statistics unavailable");
    }
    // free_count includes speculative pages. Do not count them again.
    let available = (u64::from(stats.free_count) + u64::from(stats.inactive_count))
        .saturating_mul(page_size as u64)
        .min(total);
    HostMemoryObservation {
        ceiling: Some(total),
        available: Some(available),
        provenance: "macOS hw.memsize and Mach free/inactive pages".into(),
    }
}
