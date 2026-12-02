//! Cold Linux runtime discovery and immutable process-wide SDK selection.
//! Paths are not ABI or execution permits. No environment mutation or GPU initialization.
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    ffi::{OsStr, OsString},
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::OnceLock,
};

/// A packaged runtime may provide the exact split SDK closure. The same
/// manifest can be read by an SDK host preparing a child process.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeManifest {
    pub cuda_root: Option<PathBuf>,
    pub cuda_cccl_include: Option<PathBuf>,
    pub hip_root: Option<PathBuf>,
    pub hip_device_lib_path: Option<PathBuf>,
    #[serde(default)]
    pub driver_libraries: Vec<PathBuf>,
    #[serde(default)]
    pub cuda_libraries: Vec<PathBuf>,
    #[serde(default)]
    pub hip_libraries: Vec<PathBuf>,
    #[serde(default)]
    pub vulkan_libraries: Vec<PathBuf>,
}

/// Resolved SDK roots and library directories. The optional child-process
/// overlay is independent of in-process native library resolution.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RuntimeEnvironment {
    pub cuda_root: Option<PathBuf>,
    pub cuda_cccl_include: Option<PathBuf>,
    pub hip_root: Option<PathBuf>,
    pub hip_device_lib_path: Option<PathBuf>,
    pub library_paths: Vec<PathBuf>,
    pub driver_libraries: Vec<PathBuf>,
    pub cuda_libraries: Vec<PathBuf>,
    pub hip_libraries: Vec<PathBuf>,
    pub vulkan_libraries: Vec<PathBuf>,
    #[serde(skip)]
    inherited_paths: Vec<PathBuf>,
    #[serde(skip)]
    explicit: bool,
    pub provenance: Vec<String>,
    pub issues: Vec<String>,
    #[serde(skip)]
    changes: BTreeMap<&'static str, OsString>,
}

/// Native libraries use process-wide handles and symbol caches. One selection
/// is published on first GPU library lookup, or explicitly before that lookup.
/// Runtime builders remain cold; no library is opened by configuration.
static SELECTED: OnceLock<RuntimeEnvironment> = OnceLock::new();

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeSelectionError(String);
impl std::fmt::Display for RuntimeSelectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for RuntimeSelectionError {}

/// Explicit host configuration, not per-Runtime mutation. A process with
/// initialized vendor bindings must not switch their SDK underneath them.
pub fn configure_runtime(
    manifest: RuntimeManifest,
) -> Result<&'static RuntimeEnvironment, RuntimeSelectionError> {
    manifest.validate()?;
    let environment = RuntimeEnvironment::resolve(Some(manifest));
    SELECTED.set(environment).map_err(|_| {
        RuntimeSelectionError("GPU runtime selection is already established in this process".into())
    })?;
    Ok(SELECTED.get().expect("published runtime selection"))
}

/// Lazy default, shared by device probes, compiler resources and native loaders.
pub fn selected_runtime() -> &'static RuntimeEnvironment {
    SELECTED.get_or_init(RuntimeEnvironment::discover)
}

impl RuntimeManifest {
    /// Explicit manifests may select a subset of backends. All supplied paths
    /// must be absolute and present; no implicit correction of explicit input.
    pub fn validate(&self) -> Result<(), RuntimeSelectionError> {
        for (name, path, valid) in [
            (
                "CUDA root",
                self.cuda_root.as_deref(),
                valid_cuda as fn(&Path) -> bool,
            ),
            (
                "CUDA CCCL include",
                self.cuda_cccl_include.as_deref(),
                valid_cccl,
            ),
            ("HIP root", self.hip_root.as_deref(), valid_hip),
            (
                "HIP device libraries",
                self.hip_device_lib_path.as_deref(),
                existing_dir,
            ),
        ] {
            if let Some(path) = path
                && !valid(path)
            {
                return Err(RuntimeSelectionError(format!(
                    "{name} is invalid: {}",
                    path.display()
                )));
            }
        }
        for dir in self
            .driver_libraries
            .iter()
            .chain(&self.cuda_libraries)
            .chain(&self.hip_libraries)
            .chain(&self.vulkan_libraries)
        {
            if !existing_dir(dir) || is_stub(dir) {
                return Err(RuntimeSelectionError(format!(
                    "Invalid native library directory: {}",
                    dir.display()
                )));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LibraryFamily {
    Driver,
    Cuda,
    Hip,
    Vulkan,
}

fn is_stub(path: &Path) -> bool {
    path.components().any(|part| part.as_os_str() == "stubs")
        || path
            .canonicalize()
            .ok()
            .is_some_and(|path| path.components().any(|part| part.as_os_str() == "stubs"))
}

/// Resolve the exact candidates consumed by the vendor loader. Never search
/// the current directory or a toolkit's driver stubs. If a selected directory
/// contains a candidate, don't silently switch to another installation on
/// load failure. With no matching selected file, leave soname resolution to
/// the operating system (including its configured linker cache).
pub fn library_candidates(family: LibraryFamily, names: &[&str]) -> Vec<PathBuf> {
    selected_runtime().candidates(family, names)
}

#[derive(Clone, Copy)]
struct Backends {
    cuda: bool,
    hip: bool,
    vulkan: bool,
}
impl Backends {
    fn compiled() -> Self {
        Self {
            cuda: cfg!(feature = "cuda"),
            hip: cfg!(feature = "hip"),
            vulkan: cfg!(feature = "vulkan"),
        }
    }
}

fn absolute(path: &Path) -> bool {
    path.is_absolute() && !path.as_os_str().is_empty()
}
fn existing_dir(path: &Path) -> bool {
    absolute(path) && path.is_dir()
}
fn existing_file(path: &Path) -> bool {
    absolute(path) && path.is_file()
}
fn push_unique(paths: &mut Vec<PathBuf>, path: PathBuf) {
    if existing_dir(&path)
        && let Ok(path) = path.canonicalize()
        && !paths
            .iter()
            .any(|p| p == &path || p.canonicalize().ok().as_ref() == Some(&path))
    {
        paths.push(path);
    }
}
fn valid_cuda(root: &Path) -> bool {
    absolute(root)
        && root.join("include/cuda_runtime.h").is_file()
        && root.join("include/cuda_fp16.h").is_file()
}
fn valid_hip(root: &Path) -> bool {
    absolute(root) && root.join("include/hip/hip_runtime.h").is_file()
}
fn valid_cccl(path: &Path) -> bool {
    existing_dir(path) && path.join("cuda/std").is_dir()
}
fn has_lib(dir: &Path, names: &[&str]) -> bool {
    existing_dir(dir) && names.iter().any(|name| dir.join(name).is_file())
}
fn toolkit_libraries(root: &Path, names: &[&str]) -> Vec<PathBuf> {
    let mut result = Vec::new();
    // The system dynamic loader already searches its default multiarch
    // locations. Do not prepend /usr/lib or a toolkit's driver stubs.
    if root == Path::new("/usr") {
        return result;
    }
    for path in [
        root.join("lib"),
        root.join("lib64"),
        root.join("targets")
            .join(format!("{}-linux", env::consts::ARCH))
            .join("lib"),
    ] {
        if has_lib(&path, names) {
            push_unique(&mut result, path);
        }
    }
    result
}
const CUDA_LIBS: &[&str] = &[
    "libnvrtc.so",
    "libnvrtc.so.13",
    "libnvrtc.so.12",
    "libcudart.so",
    "libcublas.so",
    "libcublasLt.so",
];
const HIP_LIBS: &[&str] = &[
    "libamdhip64.so",
    "libamdhip64.so.7",
    "libhiprtc.so",
    "libhiprtc.so.7",
    "librocblas.so.5",
    "libhsa-runtime64.so.1",
];
const VULKAN_LIBS: &[&str] = &["libvulkan.so.1"];
const DRIVER_LIBS: &[&str] = &["libcuda.so.1", "libnvidia-ml.so.1", "libvulkan.so.1"];

fn env_path(name: &str) -> Option<PathBuf> {
    env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}
fn command_on_path(name: &str) -> Option<PathBuf> {
    env::var_os("PATH")
        .into_iter()
        .flat_map(|path| env::split_paths(&path).collect::<Vec<_>>())
        .filter(|path| absolute(path))
        .map(|path| path.join(name))
        .find(|path| existing_file(path))
}
fn command_root(name: &str) -> Option<PathBuf> {
    let path = command_on_path(name)?;
    let root = path.parent()?.parent()?;
    // On Nix, the symlinked executable points at a split package output.
    // Prefer the profile itself when it has headers.
    if root.join("include").is_dir() {
        return Some(root.to_owned());
    }
    let canonical = path.canonicalize().ok()?;
    Some(canonical.parent()?.parent()?.to_owned())
}
fn standard_root(
    paths: impl IntoIterator<Item = PathBuf>,
    validate: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    paths.into_iter().find(|path| validate(path))
}
fn versioned_roots(
    parent: &Path,
    prefix: &str,
    validate: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    let mut candidates = BTreeSet::new();
    for entry in fs::read_dir(parent).ok()?.take(4096).flatten() {
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with(prefix))
            && validate(&entry.path())
            && let Ok(path) = entry.path().canonicalize()
        {
            candidates.insert(path);
        }
    }
    // Multiple parallel SDKs require an explicit root or package manifest.
    (candidates.len() == 1).then(|| candidates.into_iter().next().unwrap())
}
fn manifest() -> Option<RuntimeManifest> {
    let path = env_path("ZEROGRAVITY_RUNTIME_MANIFEST")
        .or_else(|| option_env!("ZEROGRAVITY_RUNTIME_MANIFEST").map(PathBuf::from))?;
    if !existing_file(&path) || fs::metadata(&path).ok()?.len() > 64 * 1024 {
        return None;
    }
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}
fn nix_profiles() -> Vec<PathBuf> {
    let mut profiles = Vec::new();
    for path in ["/run/current-system/sw", "/nix/var/nix/profiles/default"] {
        push_unique(&mut profiles, path.into());
    }
    if let Some(user) = env::var_os("USER").filter(|user| Path::new(user).components().count() == 1)
    {
        push_unique(
            &mut profiles,
            Path::new("/etc/profiles/per-user").join(user),
        );
    }
    if let Some(home) = env_path("HOME") {
        push_unique(&mut profiles, home.join(".nix-profile"));
        let state = env_path("XDG_STATE_HOME")
            .filter(|path| absolute(path))
            .unwrap_or_else(|| home.join(".local/state"));
        push_unique(&mut profiles, state.join("nix/profile"));
    }
    if let Some(value) = env::var_os("NIX_PROFILES") {
        for path in value.to_string_lossy().split_whitespace() {
            push_unique(&mut profiles, PathBuf::from(path));
        }
    }
    profiles
}
fn nix_closure(profiles: &[PathBuf]) -> Vec<PathBuf> {
    // Query activated roots, never enumerate the entire store. No realization,
    // installation, substitution or network operation.
    let Some(nix_store) = command_on_path("nix-store").or_else(|| {
        let path = PathBuf::from("/run/current-system/sw/bin/nix-store");
        existing_file(&path).then_some(path)
    }) else {
        return Vec::new();
    };
    let roots: BTreeSet<_> = profiles
        .iter()
        .filter_map(|profile| profile.canonicalize().ok())
        .filter(|root| root.starts_with("/nix/store"))
        .collect();
    if roots.is_empty() {
        return Vec::new();
    }
    let mut command = Command::new(nix_store);
    command.args(["--query", "--requisites"]).args(roots);
    let Some(output) = bounded_query(&mut command) else {
        return Vec::new();
    };
    let Ok(text) = std::str::from_utf8(&output) else {
        return Vec::new();
    };
    text.lines()
        .take(100_000)
        .map(PathBuf::from)
        .filter(|path| path.starts_with("/nix/store") && existing_dir(path))
        .collect()
}
// A broken Nix daemon must not block ordinary startup. Read the pipe
// concurrently with a bounded wait; no shell, network or writes.
fn bounded_query(command: &mut Command) -> Option<Vec<u8>> {
    use std::{
        io::Read,
        time::{Duration, Instant},
    };
    const LIMIT: u64 = 16 * 1024 * 1024;
    let mut child = command
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .ok()?;
    let stdout = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut output = Vec::new();
        stdout.take(LIMIT + 1).read_to_end(&mut output).ok()?;
        (output.len() as u64 <= LIMIT).then_some(output)
    });
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let output = reader.join().ok().flatten();
                return if status.success() { output } else { None };
            }
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                return None;
            }
        }
    }
}

fn nix_name(path: &Path) -> Option<&str> {
    // Nix store basename: <hash>-<package-name>.
    path.file_name()?
        .to_str()?
        .split_once('-')
        .map(|(_, name)| name)
}
fn unique(paths: impl IntoIterator<Item = PathBuf>) -> Option<PathBuf> {
    let paths: BTreeSet<_> = paths.into_iter().collect();
    (paths.len() == 1).then(|| paths.into_iter().next().unwrap())
}
fn nix_cuda(roots: &[PathBuf], preferred: Option<&Path>) -> Option<RuntimeManifest> {
    // Split Nix outputs use cuda<major.minor>-<component>. Match one complete
    // toolkit family; do not mix independently installed toolkit generations.
    let mut families: BTreeMap<&str, Vec<&PathBuf>> = BTreeMap::new();
    for path in roots {
        if let Some((family, _)) = nix_name(path).and_then(|name| name.split_once('-'))
            && family
                .strip_prefix("cuda")
                .is_some_and(|v| !v.is_empty() && v.chars().all(|c| c.is_ascii_digit() || c == '.'))
        {
            families.entry(family).or_default().push(path);
        }
    }
    let mut matches = Vec::new();
    for group in families.into_values() {
        let Some(root) = unique(
            group
                .iter()
                .filter(|path| valid_cuda(path))
                .map(|path| (*path).clone()),
        ) else {
            continue;
        };
        if preferred.is_some_and(|path| path.canonicalize().ok() != root.canonicalize().ok()) {
            continue;
        }
        let Some(cccl) = unique(
            group
                .iter()
                .map(|p| p.join("include/cccl"))
                .filter(|p| valid_cccl(p)),
        ) else {
            continue;
        };
        let mut libs = Vec::new();
        for names in [
            &["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"][..],
            &["libcublas.so", "libcublas.so.13", "libcublas.so.12"][..],
            &["libcudart.so", "libcudart.so.13", "libcudart.so.12"][..],
        ] {
            if let Some(dir) = unique(
                group
                    .iter()
                    .map(|p| p.join("lib"))
                    .filter(|p| has_lib(p, names)),
            ) {
                push_unique(&mut libs, dir);
            } else {
                libs.clear();
                break;
            }
        }
        if !libs.is_empty() {
            matches.push(RuntimeManifest {
                cuda_root: Some(root),
                cuda_cccl_include: Some(cccl),
                cuda_libraries: libs,
                ..Default::default()
            });
        }
    }
    (matches.len() == 1).then(|| matches.pop().unwrap())
}
fn nix_hip(roots: &[PathBuf], preferred: Option<&Path>) -> Option<RuntimeManifest> {
    let mut matches = Vec::new();
    for root in roots {
        let Some(version) = nix_name(root).and_then(|name| name.strip_prefix("clr-")) else {
            continue;
        };
        if preferred.is_some_and(|path| path.canonicalize().ok() != root.canonicalize().ok()) {
            continue;
        }
        if !valid_hip(root)
            || !has_lib(&root.join("lib"), &["libamdhip64.so"])
            || !has_lib(&root.join("lib"), &["libhiprtc.so"])
        {
            continue;
        }
        let Some(blas) = unique(
            roots
                .iter()
                .filter(|path| nix_name(path) == Some(format!("rocblas-{version}").as_str()))
                .map(|p| p.join("lib"))
                .filter(|p| has_lib(p, &["librocblas.so.5"])),
        ) else {
            continue;
        };
        let mut libs = vec![root.join("lib"), blas];
        if let Some(hsa) = unique(
            roots
                .iter()
                .filter(|path| nix_name(path) == Some(format!("rocm-runtime-{version}").as_str()))
                .map(|p| p.join("lib"))
                .filter(|p| has_lib(p, &["libhsa-runtime64.so.1"])),
        ) {
            push_unique(&mut libs, hsa);
        }
        let bitcode = unique(
            roots
                .iter()
                .filter(|path| nix_name(path).is_some_and(|n| n.starts_with("rocm-device-libs-")))
                .map(|p| p.join("amdgcn/bitcode"))
                .filter(|p| existing_dir(p)),
        );
        matches.push(RuntimeManifest {
            hip_root: Some(root.clone()),
            hip_device_lib_path: bitcode,
            hip_libraries: libs,
            ..Default::default()
        });
    }
    (matches.len() == 1).then(|| matches.pop().unwrap())
}

fn nix_vulkan(roots: &[PathBuf]) -> Option<PathBuf> {
    // Unlike the CUDA/HIP SDK families, the Vulkan loader has a stable
    // libvulkan.so.1 ABI. Prefer the highest version in the active closure,
    // never a store-wide or arbitrary package selection.
    roots
        .iter()
        .filter_map(|root| {
            let version = nix_name(root)?.strip_prefix("vulkan-loader-")?;
            let version = version
                .split('.')
                .map(str::parse::<u32>)
                .collect::<Result<Vec<_>, _>>()
                .ok()?;
            let lib = root.join("lib");
            has_lib(&lib, VULKAN_LIBS).then_some((version, lib))
        })
        .max()
        .map(|(_, lib)| lib)
}

impl RuntimeEnvironment {
    /// Inspect the current Linux launch environment and locally installed SDKs.
    /// No GPU feature means no discovery work or process environment changes.
    pub fn discover() -> Self {
        Self::resolve(None)
    }

    fn resolve(explicit: Option<RuntimeManifest>) -> Self {
        let backends = Backends::compiled();
        if !backends.cuda && !backends.hip && !backends.vulkan {
            return Self::default();
        }
        let mut result = Self::default();
        let inherited = env::var_os("LD_LIBRARY_PATH");
        if let Some(value) = &inherited
            && !value.is_empty()
        {
            result.library_paths.extend(env::split_paths(value));
        }
        let initial = result.library_paths.clone();
        result.inherited_paths = initial
            .iter()
            .filter(|p| existing_dir(p) && !is_stub(p))
            .cloned()
            .collect();
        result.explicit = explicit.is_some();
        let profiles = nix_profiles();
        let packaged = explicit.unwrap_or_else(|| manifest().unwrap_or_default());
        let cuda_override = if result.explicit {
            packaged.cuda_root.clone()
        } else {
            None
        }
        .or_else(|| env_path("CUDA_PATH").or_else(|| env_path("CUDA_HOME")));
        let hip_override = if result.explicit {
            packaged.hip_root.clone()
        } else {
            None
        }
        .or_else(|| {
            env_path("ROCM_PATH")
                .or_else(|| env_path("HIP_PATH"))
                .or_else(|| env_path("ROCM_HOME"))
        });
        if backends.cuda {
            result.cuda_root = cuda_override
                .clone()
                .or_else(|| packaged.cuda_root.clone().filter(|p| valid_cuda(p)))
                .or_else(|| {
                    standard_root(
                        [PathBuf::from("/usr/local/cuda"), PathBuf::from("/opt/cuda")]
                            .into_iter()
                            .chain(command_root("nvcc"))
                            .chain([PathBuf::from("/usr")])
                            .chain(profiles.iter().cloned()),
                        valid_cuda,
                    )
                })
                .or_else(|| versioned_roots(Path::new("/usr/local"), "cuda-", valid_cuda))
                .or_else(|| versioned_roots(Path::new("/opt"), "cuda-", valid_cuda));
        }
        if backends.hip {
            result.hip_root = hip_override
                .clone()
                .or_else(|| packaged.hip_root.clone().filter(|p| valid_hip(p)))
                .or_else(|| {
                    standard_root(
                        [PathBuf::from("/opt/rocm"), PathBuf::from("/usr/local/rocm")]
                            .into_iter()
                            .chain(command_root("hipconfig"))
                            .chain([PathBuf::from("/usr")])
                            .chain(profiles.iter().cloned()),
                        valid_hip,
                    )
                })
                .or_else(|| versioned_roots(Path::new("/opt"), "rocm-", valid_hip));
        }
        let is_split = |root: Option<&Path>| {
            root.is_none_or(|p| p.canonicalize().is_ok_and(|p| p.starts_with("/nix/store")))
        };
        let need_cuda = backends.cuda
            && packaged.cuda_libraries.is_empty()
            && is_split(result.cuda_root.as_deref());
        let need_hip = backends.hip
            && packaged.hip_libraries.is_empty()
            && is_split(result.hip_root.as_deref());
        let need_vulkan = backends.vulkan
            && packaged.vulkan_libraries.is_empty()
            && !result.library_paths.iter().any(|p| has_lib(p, VULKAN_LIBS));
        let nix = if !profiles.is_empty() && (need_cuda || need_hip || need_vulkan) {
            nix_closure(&profiles)
        } else {
            Vec::new()
        };
        let cuda = if need_cuda {
            nix_cuda(&nix, result.cuda_root.as_deref()).unwrap_or_default()
        } else {
            RuntimeManifest::default()
        };
        let hip = if need_hip {
            nix_hip(&nix, result.hip_root.as_deref()).unwrap_or_default()
        } else {
            RuntimeManifest::default()
        };
        if result.cuda_root.is_none() {
            result.cuda_root = cuda.cuda_root.clone();
        }
        if result.hip_root.is_none() {
            result.hip_root = hip.hip_root.clone();
        }

        if backends.cuda {
            if let Some(root) = result.cuda_root.clone().filter(|p| valid_cuda(p)) {
                let same_package = packaged.cuda_root.as_ref() == Some(&root);
                result.cuda_cccl_include = if result.explicit {
                    packaged.cuda_cccl_include.clone()
                } else {
                    None
                }
                .or_else(|| env_path("ZEROGRAVITY_CUDA_CCCL_INCLUDE"))
                .or_else(|| {
                    same_package
                        .then(|| packaged.cuda_cccl_include.clone())
                        .flatten()
                })
                .or(cuda.cuda_cccl_include)
                .or_else(|| {
                    valid_cccl(&root.join("include/cccl")).then(|| root.join("include/cccl"))
                });
                for dir in toolkit_libraries(&root, CUDA_LIBS)
                    .into_iter()
                    .chain(
                        same_package
                            .then_some(packaged.cuda_libraries.clone())
                            .into_iter()
                            .flatten(),
                    )
                    .chain(cuda.cuda_libraries)
                {
                    if has_lib(&dir, CUDA_LIBS) && !is_stub(&dir) {
                        push_unique(&mut result.cuda_libraries, dir.clone());
                        push_unique(&mut result.library_paths, dir);
                    }
                }
                result.set_default("CUDA_PATH", &root);
                if let Some(cccl) = result.cuda_cccl_include.clone().filter(|p| valid_cccl(p)) {
                    result.set_default("ZEROGRAVITY_CUDA_CCCL_INCLUDE", &cccl);
                }
                result
                    .provenance
                    .push(format!("CUDA SDK: {}", root.display()));
            } else {
                result.issues.push("CUDA SDK headers not resolved (cuda_runtime.h and cuda_fp16.h); install a matching CUDA toolkit or select CUDA_PATH.".into());
            }
        }
        if backends.hip {
            if let Some(root) = result.hip_root.clone().filter(|p| valid_hip(p)) {
                let same_package = packaged.hip_root.as_ref() == Some(&root);
                result.hip_device_lib_path = if result.explicit {
                    packaged.hip_device_lib_path.clone()
                } else {
                    None
                }
                .or_else(|| env_path("HIP_DEVICE_LIB_PATH"))
                .or_else(|| {
                    same_package
                        .then(|| packaged.hip_device_lib_path.clone())
                        .flatten()
                })
                .or(hip.hip_device_lib_path)
                .or_else(|| {
                    existing_dir(&root.join("amdgcn/bitcode")).then(|| root.join("amdgcn/bitcode"))
                });
                for dir in toolkit_libraries(&root, HIP_LIBS)
                    .into_iter()
                    .chain(
                        same_package
                            .then_some(packaged.hip_libraries.clone())
                            .into_iter()
                            .flatten(),
                    )
                    .chain(hip.hip_libraries)
                {
                    if has_lib(&dir, HIP_LIBS) && !is_stub(&dir) {
                        push_unique(&mut result.hip_libraries, dir.clone());
                        push_unique(&mut result.library_paths, dir);
                    }
                }
                for name in ["ROCM_PATH", "ROCM_HOME", "HIP_PATH"] {
                    result.set_default(name, &root);
                }
                if let Some(bitcode) = result
                    .hip_device_lib_path
                    .clone()
                    .filter(|p| existing_dir(p))
                {
                    result.set_default("HIP_DEVICE_LIB_PATH", &bitcode);
                }
                let bin = root.join("bin");
                if existing_file(&bin.join("hipconfig")) {
                    let mut paths: Vec<_> = env::var_os("PATH")
                        .into_iter()
                        .flat_map(|v| env::split_paths(&v).collect::<Vec<_>>())
                        .collect();
                    if !paths.contains(&bin) {
                        paths.insert(0, bin);
                        if let Ok(value) = env::join_paths(paths) {
                            result.changes.insert("PATH", value);
                        }
                    }
                }
                result
                    .provenance
                    .push(format!("ROCm SDK: {}", root.display()));
            } else {
                result.issues.push("HIP SDK headers not resolved (hip/hip_runtime.h); install ROCm or select HIP_PATH/ROCM_PATH.".into());
            }
        }
        if result.explicit {
            for (supplied, selected) in [
                (&packaged.cuda_libraries, &mut result.cuda_libraries),
                (&packaged.hip_libraries, &mut result.hip_libraries),
            ] {
                if !supplied.is_empty() {
                    *selected = supplied.clone();
                    for dir in supplied {
                        push_unique(&mut result.library_paths, dir.clone());
                    }
                }
            }
        }
        if backends.vulkan {
            for dir in packaged
                .vulkan_libraries
                .into_iter()
                .chain(profiles.iter().map(|p| p.join("lib")))
            {
                if has_lib(&dir, VULKAN_LIBS) {
                    push_unique(&mut result.vulkan_libraries, dir.clone());
                    push_unique(&mut result.library_paths, dir);
                }
            }
            // The loader has a stable SONAME; prefer the newest active
            // version only when the explicit package/profile has no loader.
            if !result.library_paths.iter().any(|p| has_lib(p, VULKAN_LIBS))
                && let Some(dir) = nix_vulkan(&nix)
            {
                push_unique(&mut result.vulkan_libraries, dir.clone());
                push_unique(&mut result.library_paths, dir);
            }
        }
        // Native driver directory belongs to the running system, not CUDA SDK
        // stubs. Add only the architecture-matching host graphics directory.
        if result.explicit {
            for dir in &packaged.driver_libraries {
                push_unique(&mut result.driver_libraries, dir.clone());
                push_unique(&mut result.library_paths, dir.clone());
            }
        }
        let driver = PathBuf::from("/run/opengl-driver/lib");
        if has_lib(&driver, DRIVER_LIBS) {
            push_unique(&mut result.driver_libraries, driver.clone());
            push_unique(&mut result.library_paths, driver);
        }
        if result.library_paths != initial
            && let Ok(value) = env::join_paths(&result.library_paths)
        {
            result.changes.insert("LD_LIBRARY_PATH", value);
        }
        if !nix.is_empty() {
            result.provenance.push("Active Nix profile closure".into());
        }
        for path in [
            &mut result.cuda_root,
            &mut result.cuda_cccl_include,
            &mut result.hip_root,
            &mut result.hip_device_lib_path,
        ] {
            if let Some(value) = path.as_mut()
                && let Ok(canonical) = value.canonicalize()
            {
                *value = canonical;
            }
        }
        result
    }

    fn candidates(&self, family: LibraryFamily, names: &[&str]) -> Vec<PathBuf> {
        // Only the known sonames supplied by backend adapters are accepted.
        let names: Vec<_> = names
            .iter()
            .copied()
            .filter(|name| {
                let path = Path::new(name);
                path.components().count() == 1
                    && path.file_name() == Some(OsStr::new(name))
                    && !name.is_empty()
            })
            .collect();
        let selected = match family {
            LibraryFamily::Driver => &self.driver_libraries,
            LibraryFamily::Cuda => &self.cuda_libraries,
            LibraryFamily::Hip => &self.hip_libraries,
            LibraryFamily::Vulkan => &self.vulkan_libraries,
        };
        // An explicit manifest outranks inherited loader paths. Otherwise
        // preserve the operator's LD_LIBRARY_PATH override, then discovered SDK.
        let dirs: Vec<_> = if self.explicit {
            selected.iter().chain(&self.inherited_paths).collect()
        } else {
            self.inherited_paths.iter().chain(selected).collect()
        };
        for dir in dirs {
            if !existing_dir(dir) || is_stub(dir) {
                continue;
            }
            let candidates: Vec<_> = names
                .iter()
                .map(|name| dir.join(name))
                .filter(|path| existing_file(path) && !is_stub(path))
                .collect();
            if !candidates.is_empty() {
                return candidates;
            }
        }
        names.into_iter().map(PathBuf::from).collect()
    }

    fn set_default(&mut self, name: &'static str, path: &Path) {
        if env_path(name).is_none() && absolute(path) {
            self.changes.insert(name, path.as_os_str().to_owned());
        }
    }
    pub fn needs_bootstrap(&self) -> bool {
        !self.changes.is_empty()
    }
    /// Apply the immutable overlay to a child before its dynamic loader runs.
    pub fn apply_to(&self, command: &mut Command) {
        command.envs(self.changes.iter().map(|(k, v)| (OsStr::new(k), v)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Fixture(PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    impl Fixture {
        fn new() -> Self {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let root = env::temp_dir().join(format!(
                "zg-sdk-discovery-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            fs::create_dir(&root).unwrap();
            Self(root)
        }
        fn package(&self, name: &str, files: &[&str]) -> PathBuf {
            let root = self.0.join(format!("fixture-{name}"));
            for file in files {
                let path = root.join(file);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, b"fixture").unwrap();
            }
            root
        }
    }
    #[test]
    fn split_cuda_outputs_are_selected_as_one_family_never_mixed() {
        let f = Fixture::new();
        let mut paths = vec![
            f.package(
                "cuda13.5-cuda_cudart-13.5",
                &[
                    "include/cuda_runtime.h",
                    "include/cuda_fp16.h",
                    "lib/libcudart.so",
                ],
            ),
            f.package("cuda13.5-cccl-13.5", &["include/cccl/cuda/std/type_traits"]),
            f.package("cuda13.5-cuda_nvrtc-13.5-lib", &["lib/libnvrtc.so.13"]),
            f.package("cuda12.9-libcublas-12.9-lib", &["lib/libcublas.so.12"]),
        ];
        assert!(nix_cuda(&paths, None).is_none());
        paths.push(f.package("cuda13.5-libcublas-13.5-lib", &["lib/libcublas.so.13"]));
        let manifest = nix_cuda(&paths, None).unwrap();
        assert_eq!(manifest.cuda_root, Some(paths[0].clone()));
        assert_eq!(
            manifest.cuda_cccl_include,
            Some(paths[1].join("include/cccl"))
        );
        assert_eq!(manifest.cuda_libraries.len(), 3);
        assert!(!manifest.cuda_libraries.contains(&paths[3].join("lib")));
    }
    #[test]
    fn rocm_clr_and_blas_must_belong_to_same_version() {
        let f = Fixture::new();
        let mut paths = vec![
            f.package(
                "clr-7.2.4",
                &[
                    "include/hip/hip_runtime.h",
                    "lib/libamdhip64.so",
                    "lib/libhiprtc.so",
                ],
            ),
            f.package("rocblas-7.2.3", &["lib/librocblas.so.5"]),
        ];
        assert!(nix_hip(&paths, None).is_none());
        paths.push(f.package("rocblas-7.2.4", &["lib/librocblas.so.5"]));
        let manifest = nix_hip(&paths, None).unwrap();
        assert_eq!(manifest.hip_root, Some(paths[0].clone()));
        assert_eq!(
            manifest.hip_libraries,
            vec![paths[0].join("lib"), paths[2].join("lib")]
        );
    }
    #[test]
    fn selected_library_directory_wins_without_cross_backend_fallback() {
        let f = Fixture::new();
        let selected = f.package("selected", &["lib/libnvrtc.so.13"]);
        let other = f.package("other", &["lib/libnvrtc.so.13"]);
        let stub = f.package("stub", &["stubs/libcuda.so.1"]);
        let env = RuntimeEnvironment {
            explicit: true,
            cuda_libraries: vec![selected.join("lib")],
            hip_libraries: vec![other.join("lib")],
            inherited_paths: vec![stub.join("stubs"), other.join("lib")],
            ..Default::default()
        };
        assert_eq!(
            env.candidates(LibraryFamily::Cuda, &["libnvrtc.so.13"]),
            vec![selected.join("lib/libnvrtc.so.13")]
        );
        assert_eq!(
            env.candidates(LibraryFamily::Vulkan, &["libvulkan.so.1"]),
            vec![PathBuf::from("libvulkan.so.1")]
        );
        assert!(
            env.candidates(LibraryFamily::Driver, &["libcuda.so.1"])
                .iter()
                .all(|p| !is_stub(p))
        );
        assert!(
            env.candidates(LibraryFamily::Cuda, &["../unsafe.so"])
                .is_empty()
        );
        assert!(
            RuntimeManifest {
                driver_libraries: vec![stub.join("stubs")],
                ..Default::default()
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn overlay_changes_child_environment_only() {
        let mut overlay = RuntimeEnvironment::default();
        overlay.changes.insert("CUDA_PATH", "/fixture/cuda".into());
        let original = env::var_os("CUDA_PATH");
        let mut command = Command::new("fixture");
        overlay.apply_to(&mut command);
        assert_eq!(
            command
                .get_envs()
                .find(|(key, _)| *key == "CUDA_PATH")
                .unwrap()
                .1,
            Some(OsStr::new("/fixture/cuda"))
        );
        assert_eq!(env::var_os("CUDA_PATH"), original);
        assert!(overlay.needs_bootstrap());
    }
}
