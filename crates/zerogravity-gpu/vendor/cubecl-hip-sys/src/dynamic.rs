use libloading::{Library, Symbol};
#[cfg(not(target_os = "linux"))]
use std::env;
use std::{path::PathBuf, sync::OnceLock};

struct Libraries {
    hip: Library,
    hiprtc: Library,
    #[cfg(target_os = "linux")]
    rtc_identity: Option<RtcLibraryIdentity>,
}

static LIBRARIES: OnceLock<Result<Libraries, String>> = OnceLock::new();

#[cfg(target_os = "linux")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtcLibraryIdentity {
    pub path: PathBuf,
    pub stamp: String,
}

#[cfg(target_os = "linux")]
static COMPILER_ONLY: OnceLock<Library> = OnceLock::new();

#[cfg(target_os = "linux")]
fn rtc_file_identity(path: &std::path::Path) -> Option<RtcLibraryIdentity> {
    use std::os::unix::fs::MetadataExt;
    if !path.is_absolute() {
        return None;
    }
    let path = path.canonicalize().ok()?;
    let m = path.metadata().ok()?;
    if !m.is_file() {
        return None;
    }
    let stamp = format!(
        "{}:{}:{}:{}:{}:{}:{}",
        m.dev(),
        m.ino(),
        m.len(),
        m.mtime(),
        m.mtime_nsec(),
        m.ctime(),
        m.ctime_nsec()
    );
    Some(RtcLibraryIdentity { path, stamp })
}

#[cfg(target_os = "linux")]
fn rtc_identity(library: &Library) -> Option<RtcLibraryIdentity> {
    use std::os::unix::{ffi::OsStrExt, fs::MetadataExt};
    // SAFETY: identify the actual loaded symbol, not the requested soname.
    let symbol = unsafe { library.get::<*const libc::c_void>(b"hiprtcVersion") }.ok()?;
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    if unsafe { libc::dladdr(*symbol, &mut info) } == 0 || info.dli_fname.is_null() {
        return None;
    }
    let name = unsafe { std::ffi::CStr::from_ptr(info.dli_fname) };
    let path = std::path::Path::new(std::ffi::OsStr::from_bytes(name.to_bytes()));
    let identity = rtc_file_identity(path)?;
    let m = identity.path.metadata().ok()?;
    // A pathname can have been replaced since dlopen. Require the mapping's
    // actual inode and pathname, not merely the current file at that pathname.
    let address = *symbol as usize;
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    let matched = maps.lines().any(|line| {
        // maps reports the superblock device, stat the mount/subvolume
        // device (e.g. Btrfs); do not compare those different namespaces.
        // Require the mapped inode AND its canonical pathname instead.
        let mut fields = line.splitn(6, ' ');
        let Some((start, end)) = fields.next().and_then(|x| x.split_once('-')) else {
            return false;
        };
        let (Ok(start), Ok(end)) = (
            usize::from_str_radix(start, 16),
            usize::from_str_radix(end, 16),
        ) else {
            return false;
        };
        if !(start..end).contains(&address) {
            return false;
        }
        let inode = fields.nth(3).and_then(|x| x.parse::<u64>().ok());
        let mapped = fields.next().map(str::trim_start).map(std::path::Path::new);
        inode == Some(m.ino()) && mapped == Some(identity.path.as_path())
    });
    (matched && rtc_file_identity(&identity.path).as_ref() == Some(&identity)).then_some(identity)
}

/// Exact loaded library identity, when observable. No new device or RTC program.
#[cfg(target_os = "linux")]
pub fn rtc_library_identity() -> Option<&'static RtcLibraryIdentity> {
    libraries().as_ref().ok()?.rtc_identity.as_ref()
}

/// Only for a fresh compiler-only exec child, before any regular HIP lookup.
#[cfg(target_os = "linux")]
pub fn initialize_rtc_worker(identity: &RtcLibraryIdentity) -> Result<(), String> {
    if LIBRARIES.get().is_some() || COMPILER_ONLY.get().is_some() || !identity.path.is_absolute() {
        return Err("HIPRTC worker requires a fresh process and absolute library".into());
    }
    if rtc_file_identity(&identity.path).as_ref() != Some(identity) {
        return Err("HIPRTC worker file identity differs".into());
    }
    // SAFETY: caller supplies the original host-selected library identity.
    let library = unsafe { Library::new(&identity.path) }.map_err(|e| e.to_string())?;
    if rtc_identity(&library).as_ref() != Some(identity) {
        return Err("HIPRTC worker library identity differs".into());
    }
    COMPILER_ONLY
        .set(library)
        .map_err(|_| "HIPRTC worker already initialized".into())
}

/// Returns whether both HIP runtime libraries can be loaded.
pub fn is_available() -> bool {
    #[cfg(target_os = "linux")]
    if COMPILER_ONLY.get().is_some() {
        return false;
    }
    libraries().is_ok()
}

/// Captured runtime lookup error, including transitive loader failures.
pub fn loader_error() -> Option<&'static str> {
    libraries().as_ref().err().map(String::as_str)
}

/// Resolve a HIP symbol without making the HIP libraries link-time dependencies.
///
/// This function is called by the generated bindings. A missing runtime is a
/// runtime error because the public binding functions cannot return one common
/// error type for all of their C signatures.
pub(crate) unsafe fn load<T: Copy>(name: &[u8]) -> T {
    #[cfg(target_os = "linux")]
    if let Some(library) = COMPILER_ONLY.get() {
        assert!(name.starts_with(b"hiprtc"), "compiler-only HIPRTC process");
        return *unsafe { library.get::<T>(name) }.expect("original HIPRTC worker symbol");
    }
    let libraries = libraries()
        .as_ref()
        .unwrap_or_else(|error| panic!("{error}"));
    let library = if name.starts_with(b"hiprtc") {
        &libraries.hiprtc
    } else {
        &libraries.hip
    };

    let symbol: Symbol<'_, T> = unsafe { library.get(name) }.unwrap_or_else(|error| {
        let symbol_name = name.strip_suffix(&[0]).unwrap_or(name);
        let symbol = String::from_utf8_lossy(symbol_name);
        panic!("HIP symbol `{symbol}` is unavailable: {error}");
    });
    *symbol
}

fn libraries() -> &'static Result<Libraries, String> {
    LIBRARIES.get_or_init(|| unsafe { load_libraries() })
}

unsafe fn load_libraries() -> Result<Libraries, String> {
    let hip = load_library("amdhip64")?;
    let hiprtc = load_library("hiprtc")?;
    for (library, names) in [
        (
            &hip,
            &[
                b"hipGetDeviceCount" as &[u8],
                b"hipRuntimeGetVersion",
                b"hipGetDevicePropertiesR0600",
                b"hipModuleLoadData",
                b"hipModuleLaunchKernel",
            ][..],
        ),
        (
            &hiprtc,
            &[
                b"hiprtcVersion" as &[u8],
                b"hiprtcCreateProgram",
                b"hiprtcCompileProgram",
                b"hiprtcDestroyProgram",
                b"hiprtcGetCodeSize",
                b"hiprtcGetCode",
            ][..],
        ),
    ] {
        for name in names {
            // SAFETY: lookup only; generated wrappers retain typed dispatch.
            unsafe { library.get::<*const core::ffi::c_void>(name) }.map_err(|error| {
                format!(
                    "Missing HIP entrypoint {}: {error}",
                    String::from_utf8_lossy(name)
                )
            })?;
        }
    }
    #[cfg(target_os = "linux")]
    let rtc_identity = rtc_identity(&hiprtc);
    Ok(Libraries {
        hip,
        hiprtc,
        #[cfg(target_os = "linux")]
        rtc_identity,
    })
}

fn candidates(name: &str) -> Vec<PathBuf> {
    let names = library_names(name);
    #[cfg(target_os = "linux")]
    {
        let names: Vec<_> = names.iter().map(String::as_str).collect();
        zerogravity_platform::library_candidates(zerogravity_platform::LibraryFamily::Hip, &names)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let mut paths = Vec::new();
        for root in ["ROCM_PATH", "HIP_PATH"]
            .into_iter()
            .filter_map(env::var_os)
            .map(PathBuf::from)
        {
            for dir in [root.join("lib"), root] {
                paths.extend(names.iter().map(|name| dir.join(name)));
            }
        }
        paths.extend(names.into_iter().map(PathBuf::from));
        paths
    }
}

unsafe fn load_library(name: &str) -> Result<Library, String> {
    let mut errors = Vec::new();
    for candidate in candidates(name) {
        match unsafe { Library::new(&candidate) } {
            Ok(library) => return Ok(library),
            Err(error) => errors.push(format!("{}: {error}", candidate.display())),
        }
    }
    Err(format!(
        "Could not load HIP library `{name}`. Install ROCm or configure the runtime SDK.\n{}",
        errors.join("\n")
    ))
}

fn library_names(name: &str) -> Vec<String> {
    if cfg!(target_os = "windows") {
        vec![format!("{name}.dll")]
    } else if cfg!(target_os = "macos") {
        vec![format!("lib{name}.dylib")]
    } else {
        vec![
            format!("lib{name}.so.7"),
            format!("lib{name}.so.6"),
            format!("lib{name}.so"),
            format!("lib{name}.so.1"),
            format!("lib{name}.so.0"),
        ]
    }
}
