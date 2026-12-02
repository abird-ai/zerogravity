use libloading::{Library, Symbol};
use std::{path::PathBuf, sync::OnceLock};
#[cfg(not(target_os = "linux"))]
use std::env;

struct Libraries {
    hip: Library,
    hiprtc: Library,
}

static LIBRARIES: OnceLock<Result<Libraries, String>> = OnceLock::new();

/// Returns whether both HIP runtime libraries can be loaded.
pub fn is_available() -> bool {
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
        (&hip, &[b"hipGetDeviceCount" as &[u8], b"hipRuntimeGetVersion", b"hipGetDevicePropertiesR0600", b"hipModuleLoadData", b"hipModuleLaunchKernel"][..]),
        (&hiprtc, &[b"hiprtcVersion" as &[u8], b"hiprtcCreateProgram", b"hiprtcCompileProgram", b"hiprtcDestroyProgram", b"hiprtcGetCodeSize", b"hiprtcGetCode"][..]),
    ] {
        for name in names {
            // SAFETY: lookup only; generated wrappers retain typed dispatch.
            unsafe { library.get::<*const core::ffi::c_void>(name) }
                .map_err(|error| format!("Missing HIP entrypoint {}: {error}", String::from_utf8_lossy(name)))?;
        }
    }
    Ok(Libraries { hip, hiprtc })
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
        for root in ["ROCM_PATH", "HIP_PATH"].into_iter().filter_map(env::var_os).map(PathBuf::from) {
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
    Err(format!("Could not load HIP library `{name}`. Install ROCm or configure the runtime SDK.\n{}", errors.join("\n")))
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
