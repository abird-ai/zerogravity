//! Cold Linux runtime discovery. Paths are observations, not ABI or execution
//! permits. No global environment mutation, library loads or GPU initialization.
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    ffi::{OsStr, OsString},
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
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
    pub cuda_libraries: Vec<PathBuf>,
    #[serde(default)]
    pub hip_libraries: Vec<PathBuf>,
    #[serde(default)]
    pub vulkan_libraries: Vec<PathBuf>,
}

/// Launch overlay, not a process-global loader hook. Applying it to Command
/// preserves the caller's environment; an ELF loader reads its path at exec.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RuntimeEnvironment {
    pub cuda_root: Option<PathBuf>,
    pub cuda_cccl_include: Option<PathBuf>,
    pub hip_root: Option<PathBuf>,
    pub hip_device_lib_path: Option<PathBuf>,
    pub library_paths: Vec<PathBuf>,
    pub provenance: Vec<String>,
    pub issues: Vec<String>,
    #[serde(skip)]
    changes: BTreeMap<&'static str, OsString>,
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
    if existing_dir(&path) && !paths.contains(&path) {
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
fn nix_cuda(roots: &[PathBuf]) -> Option<RuntimeManifest> {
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
fn nix_hip(roots: &[PathBuf]) -> Option<RuntimeManifest> {
    let mut matches = Vec::new();
    for root in roots {
        let Some(version) = nix_name(root).and_then(|name| name.strip_prefix("clr-")) else {
            continue;
        };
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
        let profiles = nix_profiles();
        let packaged = manifest().unwrap_or_default();
        let cuda_override = env_path("CUDA_PATH").or_else(|| env_path("CUDA_HOME"));
        let hip_override = env_path("ROCM_PATH")
            .or_else(|| env_path("HIP_PATH"))
            .or_else(|| env_path("ROCM_HOME"));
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
        let mut nix = Vec::new();
        // Nix package wrappers already provide all these resources. Only
        // consult the active closure for missing automatic selections.
        if !profiles.is_empty()
            && ((backends.cuda && result.cuda_root.is_none())
                || (backends.hip && result.hip_root.is_none())
                || (backends.vulkan
                    && packaged.vulkan_libraries.is_empty()
                    && !result.library_paths.iter().any(|p| has_lib(p, VULKAN_LIBS))))
        {
            nix = nix_closure(&profiles);
        }
        let cuda = if backends.cuda && result.cuda_root.is_none() {
            nix_cuda(&nix).unwrap_or_default()
        } else {
            RuntimeManifest::default()
        };
        let hip = if backends.hip && result.hip_root.is_none() {
            nix_hip(&nix).unwrap_or_default()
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
                result.cuda_cccl_include = env_path("ZEROGRAVITY_CUDA_CCCL_INCLUDE")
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
                            .then_some(packaged.cuda_libraries)
                            .into_iter()
                            .flatten(),
                    )
                    .chain(cuda.cuda_libraries)
                {
                    if has_lib(&dir, CUDA_LIBS) {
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
                result.hip_device_lib_path = env_path("HIP_DEVICE_LIB_PATH")
                    .or_else(|| {
                        same_package
                            .then(|| packaged.hip_device_lib_path.clone())
                            .flatten()
                    })
                    .or(hip.hip_device_lib_path)
                    .or_else(|| {
                        existing_dir(&root.join("amdgcn/bitcode"))
                            .then(|| root.join("amdgcn/bitcode"))
                    });
                for dir in toolkit_libraries(&root, HIP_LIBS)
                    .into_iter()
                    .chain(
                        same_package
                            .then_some(packaged.hip_libraries)
                            .into_iter()
                            .flatten(),
                    )
                    .chain(hip.hip_libraries)
                {
                    if has_lib(&dir, HIP_LIBS) {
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
        if backends.vulkan {
            for dir in packaged
                .vulkan_libraries
                .into_iter()
                .chain(profiles.iter().map(|p| p.join("lib")))
            {
                if has_lib(&dir, VULKAN_LIBS) {
                    push_unique(&mut result.library_paths, dir);
                }
            }
            // The loader has a stable SONAME; prefer the newest active
            // version only when the explicit package/profile has no loader.
            if !result.library_paths.iter().any(|p| has_lib(p, VULKAN_LIBS))
                && let Some(dir) = nix_vulkan(&nix)
            {
                push_unique(&mut result.library_paths, dir);
            }
        }
        // Native driver directory belongs to the running system, not CUDA SDK
        // stubs. Add only the architecture-matching host graphics directory.
        let driver = PathBuf::from("/run/opengl-driver/lib");
        if has_lib(&driver, DRIVER_LIBS) {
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
        result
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
        assert!(nix_cuda(&paths).is_none());
        paths.push(f.package("cuda13.5-libcublas-13.5-lib", &["lib/libcublas.so.13"]));
        let manifest = nix_cuda(&paths).unwrap();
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
        assert!(nix_hip(&paths).is_none());
        paths.push(f.package("rocblas-7.2.4", &["lib/librocblas.so.5"]));
        let manifest = nix_hip(&paths).unwrap();
        assert_eq!(manifest.hip_root, Some(paths[0].clone()));
        assert_eq!(
            manifest.hip_libraries,
            vec![paths[0].join("lib"), paths[2].join("lib")]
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
