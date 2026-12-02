//! Direct loader integration only: synthetic DSOs, no GPU device or context.
//! A separate integration test process owns the immutable runtime selection.
#![cfg(all(
    target_os = "linux",
    feature = "cuda",
    feature = "hip",
    feature = "vulkan"
))]
use std::{fs, path::PathBuf, process::Command};
use zerogravity::devices::{GpuBackend, RuntimeManifest, configure_runtime, selected_runtime};

struct Fixture(PathBuf);
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!("zg-direct-load-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn directory(&self, name: &str) -> PathBuf {
        let dir = self.0.join(name);
        fs::create_dir_all(&dir).unwrap();
        dir
    }
    fn dso(&self, dir: &std::path::Path, name: &str) {
        let source = self.0.join("fixture.c");
        let result = Command::new("cc")
            .args(["-shared", "-fPIC"])
            .arg(format!("-Wl,-soname,{name}"))
            .arg(&source)
            .arg("-o")
            .arg(dir.join(name))
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "fixture compiler: {}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

#[test]
fn embedded_runtime_loads_configured_libraries_without_environment_or_reexec() {
    // These symbols are lookup-only, not GPU implementations. ash invokes
    // vkGetInstanceProcAddr during entry-table construction; return NULL for
    // every unsupported entrypoint. No inference calls are permitted.
    let fixture = Fixture::new();
    fs::write(
        fixture.0.join("fixture.c"),
        r#"
#define SYMBOL(name) void name(void) {}
SYMBOL(cuInit)
SYMBOL(cuDriverGetVersion)
SYMBOL(cuDeviceGetCount)
SYMBOL(cuDeviceGet)
SYMBOL(cuDevicePrimaryCtxRetain)
SYMBOL(cuCtxSetCurrent)
SYMBOL(cuModuleLoadData)
SYMBOL(cuLaunchKernel)
SYMBOL(nvrtcVersion)
SYMBOL(nvrtcCreateProgram)
SYMBOL(nvrtcCompileProgram)
SYMBOL(nvrtcDestroyProgram)
SYMBOL(nvrtcGetPTX)
SYMBOL(nvrtcGetPTXSize)
SYMBOL(nvrtcGetProgramLog)
SYMBOL(nvrtcGetProgramLogSize)
SYMBOL(hipGetDeviceCount)
SYMBOL(hipRuntimeGetVersion)
SYMBOL(hipGetDevicePropertiesR0600)
SYMBOL(hipModuleLoadData)
SYMBOL(hipModuleLaunchKernel)
SYMBOL(hiprtcVersion)
SYMBOL(hiprtcCreateProgram)
SYMBOL(hiprtcCompileProgram)
SYMBOL(hiprtcDestroyProgram)
SYMBOL(hiprtcGetCodeSize)
SYMBOL(hiprtcGetCode)
SYMBOL(rocblas_create_handle)
SYMBOL(rocblas_destroy_handle)
SYMBOL(rocblas_set_stream)
SYMBOL(rocblas_set_workspace)
SYMBOL(rocblas_gemm_ex)
SYMBOL(rocblas_sgemm_strided_batched)
SYMBOL(rocblas_strsm_strided_batched)
SYMBOL(rocblas_set_pointer_mode)
void *vkGetInstanceProcAddr(void *instance, const char *name) {
    (void)instance; (void)name; return 0;
}
"#,
    )
    .unwrap();
    let driver = fixture.directory("driver");
    let cuda = fixture.directory("cuda");
    let hip = fixture.directory("hip");
    let vulkan = fixture.directory("vulkan");
    for (dir, names) in [
        (&driver, &["libcuda.so.1"][..]),
        (&cuda, &["libnvrtc.so"][..]),
        (
            &hip,
            &["libamdhip64.so.7", "libhiprtc.so.7", "librocblas.so.5"][..],
        ),
        (&vulkan, &["libvulkan.so.1"][..]),
    ] {
        for name in names {
            fixture.dso(dir, name);
        }
    }
    let keys = [
        "LD_LIBRARY_PATH",
        "CUDA_PATH",
        "HIP_PATH",
        "ROCM_PATH",
        "PATH",
    ];
    let before = keys.map(std::env::var_os);
    // Cold builders must not establish a GPU selection.
    let runtime = zerogravity::Runtime::builder().build().unwrap();
    let manifest = RuntimeManifest {
        driver_libraries: vec![driver],
        cuda_libraries: vec![cuda],
        hip_libraries: vec![hip],
        vulkan_libraries: vec![vulkan],
        ..Default::default()
    };
    let selected = configure_runtime(manifest.clone()).unwrap();
    assert!(std::ptr::eq(selected, selected_runtime()));
    for backend in [GpuBackend::Cuda, GpuBackend::Hip, GpuBackend::VulkanAmd] {
        assert_eq!(
            backend.runtime_libraries(),
            Some(true),
            "{backend:?}: {:?}",
            backend.runtime_components()
        );
    }
    assert!(configure_runtime(manifest).is_err());
    assert_eq!(before, keys.map(std::env::var_os));
    let maps = fs::read_to_string("/proc/self/maps").unwrap();
    // CUDA and HIP binding caches own successful probes for process lifetime.
    for name in [
        "libcuda.so.1",
        "libnvrtc.so",
        "libamdhip64.so.7",
        "libhiprtc.so.7",
    ] {
        assert!(
            maps.lines()
                .any(|line| line.contains(fixture.0.to_str().unwrap()) && line.ends_with(name)),
            "missing retained fixture {name}"
        );
    }
    drop(runtime);
}

#[test]
fn original_loader_failure_is_reported_without_opening_a_device() {
    const CHILD: &str = "ZG_LOADER_FAILURE_FIXTURE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "original_loader_failure_is_reported_without_opening_a_device",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        return;
    }
    let fixture = Fixture::new();
    let driver = fixture.directory("driver");
    let cuda = fixture.directory("cuda");
    let hip = fixture.directory("hip");
    let vulkan = fixture.directory("vulkan");
    for (dir, names) in [
        (&driver, &["libcuda.so.1"][..]),
        (&cuda, &["libnvrtc.so"][..]),
        (&hip, &["libamdhip64.so.7", "librocblas.so.5"][..]),
        (&vulkan, &["libvulkan.so.1"][..]),
    ] {
        for name in names {
            fs::write(dir.join(name), b"not an ELF library").unwrap();
        }
    }
    configure_runtime(RuntimeManifest {
        driver_libraries: vec![driver],
        cuda_libraries: vec![cuda],
        hip_libraries: vec![hip],
        vulkan_libraries: vec![vulkan],
        ..Default::default()
    })
    .unwrap();
    for backend in [GpuBackend::Cuda, GpuBackend::Hip, GpuBackend::VulkanAmd] {
        let components = backend.runtime_component_diagnostics();
        assert!(!components.is_empty());
        for component in components {
            assert!(!component.available, "{component:?}");
            let diagnostic = component.diagnostic.unwrap();
            assert!(
                diagnostic.contains("file too short") || diagnostic.contains("invalid ELF header"),
                "{diagnostic}"
            );
        }
    }
}
