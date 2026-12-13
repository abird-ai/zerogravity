//! Owned finite original-HIP-cache probe; no trained-model/numerical permission.
use crate::physical_service::NativeContextBudget;
use crate::resident_leases::{ForeignProviderCharge, NativeCacheBudget, ResidentService};
use cubecl::hip::{HipNativeAdmission, HipNativeInventory, NativeRetention, PreparedHipNative};
use cubecl::server::ServerError;
use cubecl::{Device, client::Client, prelude::*};
use cubecl_server::kernel::CubeKernel;
use sha2::{Digest, Sha256};
use std::sync::{Arc, Mutex};
use zerogravity_core::accelerator::SourceIdentity;
use zerogravity_core::device_events::{BufferRole, DeviceAccess};
use zerogravity_core::resource_arbiter::{
    AllocationClass, AllocationRequest, GlobalResourceLease, PhysicalDeviceKey, ResourceArbiter,
    ResourceOwner,
};
use zerogravity_core::{Error, Result};

const GIB: u64 = 1024 * 1024 * 1024;
const POLICY: &str = "x2-gfx1151-native-four-v1-qualification-only";
const DEVICE_CAP: u64 = 16 * GIB;
const PROVIDER_CAP: usize = (8 * GIB) as usize;
const CONTEXT_DEVICE: u64 = 2 * GIB;
const CONTEXT_HOST: u64 = GIB;
const HOST_CAP: u64 = 16 * GIB;
const COMPILER_HOST: u64 = 4 * GIB;
const MODULE_OPAQUE: usize = GIB as usize;
const MAX_KNOWN: usize = 256 * 1024 * 1024;
const WORDS: usize = 1024;
const KERNELS: usize = 4;
const CYCLES: usize = 4;

fn server(error: Error) -> ServerError {
    ServerError::graph_state(error.to_string())
}
fn host(bytes: u64, role: &str) -> Result<GlobalResourceLease> {
    ResourceArbiter::process_shared().admit(
        &PhysicalDeviceKey::new("host", "system-ram")?,
        ResourceOwner::new(
            if role == "persistent-context-host" {
                "backend/hip"
            } else {
                "native-owner-fixture"
            },
            role,
        )?,
        &[AllocationRequest {
            kind: AllocationClass::Scratch,
            bytes,
        }],
    )
}
struct Fixture {
    identity: SourceIdentity,
    _host: GlobalResourceLease,
}
struct PersistentHost(Arc<GlobalResourceLease>);
impl Drop for PersistentHost {
    fn drop(&mut self) {
        std::mem::forget(self.0.clone());
    }
}
struct ContextOwner {
    device: Arc<NativeContextBudget>,
    _host: Arc<PersistentHost>,
}
impl Drop for ContextOwner {
    fn drop(&mut self) {
        // The initial policy has no established HIP/RTC cache destruction
        // boundary. Failed attachment must preserve host baseline as well.
        std::mem::forget(self._host.clone());
    }
}
struct HostOwner {
    _host: GlobalResourceLease,
    _source: Arc<Fixture>,
}
struct ModuleOwner {
    _device: Arc<ForeignProviderCharge>,
    _host: GlobalResourceLease,
    _source: Arc<Fixture>,
}
#[derive(Default)]
struct Totals {
    modules: usize,
    code: usize,
    host: usize,
}
struct Admission {
    budget: Arc<NativeCacheBudget>,
    context: Arc<ContextOwner>,
    fixture: Arc<Fixture>,
    physical: PhysicalDeviceKey,
    service: cubecl_common::device::ServiceId,
    totals: Mutex<Totals>,
    kernel_count: usize,
}
impl HipNativeAdmission for Admission {
    fn context_owner(&self) -> std::result::Result<NativeRetention, ServerError> {
        self.context
            .device
            .require(&self.physical, self.service, POLICY)
            .map_err(server)?;
        Ok(self.context.clone())
    }
    fn require_usable(&self) -> std::result::Result<(), ServerError> {
        self.context
            .device
            .require(&self.physical, self.service, POLICY)
            .map_err(server)?;
        self.budget.require_usable().map_err(server)
    }
    fn fence_unknown(&self) {
        self.context.device.fence_unknown();
        self.budget.fence_unknown();
    }
    fn reserve_preparation(
        &self,
        kernels: usize,
    ) -> std::result::Result<NativeRetention, ServerError> {
        self.require_usable()?;
        if kernels != self.kernel_count {
            return Err(ServerError::graph_state("finite native four-kernel policy"));
        }
        Ok(Arc::new(HostOwner {
            _host: host(COMPILER_HOST, "compiler").map_err(server)?,
            _source: self.fixture.clone(),
        }))
    }
    fn reserve_rocblas_metadata(
        &self,
        bytes: usize,
    ) -> std::result::Result<NativeRetention, ServerError> {
        self.require_usable()?;
        Ok(Arc::new(
            host(bytes as u64, "rocblas factored geometry table").map_err(server)?,
        ))
    }
    fn reserve_module(
        &self,
        artifact: HipNativeInventory,
        code: &[i8],
    ) -> std::result::Result<NativeRetention, ServerError> {
        self.require_usable()?;
        let mut total = self
            .totals
            .lock()
            .map_err(|_| ServerError::graph_state("native policy totals poisoned"))?;
        let modules = total
            .modules
            .checked_add(artifact.modules)
            .filter(|n| *n <= self.kernel_count)
            .ok_or_else(|| ServerError::graph_state("native policy module bound"))?;
        let load_bytes = total
            .code
            .checked_add(artifact.code_object_load_bytes)
            .filter(|n| *n <= MAX_KNOWN)
            .ok_or_else(|| ServerError::graph_state("native policy known-code bound"))?;
        let host_bytes = total
            .host
            .checked_add(artifact.retained_host_bytes)
            .filter(|n| *n <= 2 * MAX_KNOWN)
            .ok_or_else(|| ServerError::graph_state("native policy retained-host bound"))?;
        let device_bytes = artifact
            .code_object_load_bytes
            .checked_add(if total.modules == 0 { MODULE_OPAQUE } else { 0 })
            .ok_or_else(|| ServerError::graph_state("native policy module allowance overflow"))?;
        let device = self.budget.reserve(device_bytes).map_err(server)?;
        let retained =
            host(artifact.retained_host_bytes as u64, "actual-module-binary").map_err(server)?;
        *total = Totals {
            modules,
            code: load_bytes,
            host: host_bytes,
        };
        let mut hash = Sha256::new();
        let mut scratch = [0u8; 65536];
        for chunk in code.chunks(scratch.len()) {
            for (output, input) in scratch.iter_mut().zip(chunk) {
                *output = *input as u8;
            }
            hash.update(&scratch[..chunk.len()]);
        }
        eprintln!(
            "NATIVE_ACTUAL_CODE module={modules} bytes={} sha256={:x} load_segment_bytes={} retained_host_bytes={}",
            code.len(),
            hash.finalize(),
            artifact.code_object_load_bytes,
            artifact.retained_host_bytes
        );

        Ok(Arc::new(ModuleOwner {
            _device: device,
            _host: retained,
            _source: self.fixture.clone(),
        }))
    }
}

#[cube(launch_unchecked)]
fn probe(output: &mut [u32], #[comptime] salt: u32) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        output[i] = u32::cast_from(i) * 17u32 + salt;
    }
}
fn kernels(client: &Client) -> Vec<Box<dyn CubeKernel>> {
    (0..KERNELS as u32)
        .map(|salt| {
            let kernel = probe::Probe::new(
                KernelSettings::new(
                    CubeDim::new_1d(32).into(),
                    ExecutionMode::Unchecked,
                    AddressType::U32,
                ),
                client.properties_shared(),
                client.target_properties_shared(),
                BufferCompilationArg { inplace: None },
                salt,
            );
            eprintln!("NATIVE_KERNEL salt={salt} id={:?}", kernel.id());
            Box::new(kernel) as Box<dyn CubeKernel>
        })
        .collect()
}
fn observe(stage: &str, service: &Arc<ResidentService>) -> Result<()> {
    let physical = ResourceArbiter::process_shared().snapshot(&service.physical_key())?;
    let host = ResourceArbiter::process_shared()
        .snapshot(&PhysicalDeviceKey::new("host", "system-ram")?)?;
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let rss = status
        .lines()
        .find(|line| line.starts_with("VmRSS:"))
        .unwrap_or("VmRSS: unavailable");
    let hwm = status
        .lines()
        .find(|line| line.starts_with("VmHWM:"))
        .unwrap_or("VmHWM: unavailable");
    eprintln!(
        "NATIVE_OBSERVATION stage={stage} physical={} host={} managed_plus_module={} context={} {rss} {hwm}",
        physical.reserved,
        host.reserved,
        service.resident_bytes()?,
        CONTEXT_DEVICE
    );
    Ok(())
}

/// One producer and two in-place consumers on the same actor and flight.
async fn factored_pair(
    service: &Arc<ResidentService>,
    native: &Arc<PreparedHipNative>,
    scratch: &crate::resident_leases::ResidentLease,
) -> Result<()> {
    let (m, n, heads) = (64, 128, 16);
    let native_error = |e: ServerError| Error::State(format!("factored pair: {e}"));
    let client = service.client();
    let op = cubecl::hip::RocBlasUnitLowerSolve::new(m, n, heads).map_err(native_error)?;
    if !native
        .rocblas_factored_solve_available(client, op)
        .map_err(native_error)?
    {
        eprintln!("ROCBLAS_FACTORED_PAIR unavailable");
        return Ok(());
    }
    // L is unit bidiagonal with subdiagonal -1, so X is a row-prefix sum.
    // Each RHS repeats its own head/column pattern. All sums are exact in FP32.
    fn bytes(words: impl Iterator<Item = f32>) -> Vec<u8> {
        words.flat_map(f32::to_le_bytes).collect()
    }
    let b =
        |lane: usize, i: usize| ((i / (m * n) + (i % n) * (1 + 4 * lane) + lane) % 31) as f32 + 1.;
    let mut init = service.begin_initialization(0)?;
    init.retain_completion_owner(native.clone())?;
    let lower = init.upload_bytes(
        &bytes((0..heads * m * m).map(|i| if i / m % m == i % m + 1 { -1. } else { 0. })),
        BufferRole::ImmutableWeights,
    )?;
    let mut rhs = |lane| {
        let data = bytes((0..heads * m * n).map(|i| b(lane, i)));
        init.upload_bytes(&data, BufferRole::Activation)
    };
    let pair = [rhs(0)?, rhs(1)?];
    drop(init.complete_sync().await?);
    let factor = service.allocate_uninitialized(heads * 128 * m * 4, BufferRole::Scratch)?;
    let mut flight = service.submit(
        0,
        &[
            (lower.clone(), DeviceAccess::Read),
            (factor.clone(), DeviceAccess::Write),
            (pair[0].clone(), DeviceAccess::Write),
            (pair[1].clone(), DeviceAccess::Write),
            (scratch.clone(), DeviceAccess::Write),
        ],
    )?;
    flight.retain_completion_owner(native.clone())?;
    // SAFETY: all full backing leases are pinned on the original flight. The
    // same-stream producer precedes both reads; neither L nor factor changes.
    unsafe {
        let handles = [lower.handle(), factor.handle(), scratch.handle()];
        native
            .enqueue_rocblas_factor(client, op, handles)
            .map_err(native_error)?;
        let apply = |rhs| {
            let handles = [lower.handle(), factor.handle(), rhs, scratch.handle()];
            native.enqueue_rocblas_factored_solve(client, op, handles)
        };
        for b in &pair {
            apply(b.handle()).map_err(native_error)?;
        }
        // Only the logical view is short. The actor must reject before claiming
        // a new writer; the two valid results must still be readable below.
        let err = apply(pair[1].view(0, pair[1].bytes() - 4)?).expect_err("accepted a short RHS");
        assert!(
            err.to_string()
                .contains("rocBLAS original binding extent/service"),
            "{err}"
        );
    }
    let reads = [
        pair[0].readback(0, pair[0].bytes())?,
        pair[1].readback(0, pair[1].bytes())?,
    ];
    drop(
        flight
            .complete_with_readback(&pair, &reads, |raw| {
                for (lane, data) in raw.iter().enumerate() {
                    for (i, word) in data.chunks_exact(4).enumerate() {
                        let want = (1 + i / n % m) as f32 * b(lane, i);
                        if f32::from_le_bytes(word.try_into().unwrap()) != want {
                            return Err(Error::State(format!("factored pair RHS {lane} word {i}")));
                        }
                    }
                }
                Ok(())
            })
            .await?,
    );
    eprintln!(
        "ROCBLAS_FACTORED_PAIR order={m} rhs={n} batches={heads} exact=true short_rhs_refused=true"
    );
    Ok(())
}

async fn run(unknown: bool, sealed_miss: bool, rocblas: bool, direct_pages: bool) -> Result<()> {
    use cubecl_runtime::config::{CubeClRuntimeConfig, RuntimeConfig};
    let mut config = CubeClRuntimeConfig::default();
    config.streaming.max_streams = 1;
    config.streaming.policy = cubecl_runtime::config::streaming::StreamPolicy::Single;
    // Default compilation cache=false; exact set recompiles in each cycle.
    // Programmatic cold config prevents external env/file policy substitution.
    if !CubeClRuntimeConfig::try_set(config.clone()) {
        return Err(Error::State(
            "native qualifier needs untouched runtime configuration".into(),
        ));
    }
    eprintln!("NATIVE_RUNTIME_CONFIG {config:?}");
    let arbiter = ResourceArbiter::process_shared();
    let host_key = PhysicalDeviceKey::new("host", "system-ram")?;
    arbiter.register_matching(host_key.clone(), HOST_CAP)?;
    let fixture = Arc::new(Fixture {
        identity: SourceIdentity::for_new_allocation()?,
        _host: host(1024 * 1024, "source")?,
    });
    let context_host = Arc::new(PersistentHost(Arc::new(host(
        CONTEXT_HOST,
        "persistent-context-host",
    )?)));
    let (service, context_device) = ResidentService::new_with_native_context(
        Device::Hip(cubecl::device::AmdDevice::new(0)),
        fixture.identity,
        ResourceOwner::new("native-owner-fixture", "original-service")?,
        PROVIDER_CAP,
        DEVICE_CAP,
        Arc::from(POLICY),
        CONTEXT_DEVICE,
    )?;
    if service.physical_key() != PhysicalDeviceKey::new("pci", "0000:c6:00.0")? {
        return Err(Error::State("native qualification exact x2 PCI".into()));
    }
    let environment = PreparedHipNative::environment(service.client())
        .map_err(|e| Error::State(format!("native environment: {e}")))?;
    if !environment.fingerprint.starts_with("hip-kernel_gfx1151") {
        return Err(Error::State("native qualification gfx1151 only".into()));
    }
    eprintln!("NATIVE_ENVIRONMENT {environment:?}");
    let context = Arc::new(ContextOwner {
        device: context_device,
        _host: context_host,
    });
    assert_eq!(service.capacity(), PROVIDER_CAP - CONTEXT_DEVICE as usize);
    let budget = service.native_cache_budget()?;
    observe("charged-bootstrap", &service)?;
    for cycle in 0..if unknown || sealed_miss || direct_pages {
        1
    } else {
        CYCLES
    } {
        let catalogue = if direct_pages {
            #[cfg(not(feature = "qwen-source-qualification"))]
            return Err(Error::Unsupported(
                "direct KV qualification disabled".into(),
            ));
            #[cfg(feature = "qwen-source-qualification")]
            crate::resident_inference::direct_kv_catalogue(service.client())?
        } else {
            kernels(service.client())
        };
        let kernel_count = catalogue.len();
        let admission = Arc::new(Admission {
            budget: budget.clone(),
            context: context.clone(),
            fixture: fixture.clone(),
            physical: service.physical_key(),
            service: service.client().service_id(),
            totals: Mutex::new(Totals::default()),
            kernel_count,
        });
        let ticket = service.queue().submit(
            service.budget(),
            service.owner().clone(),
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: (WORDS * 4) as u64,
            }],
            None,
        )?;
        let mut slot = ticket.wait().await?;
        slot.begin_submission()?;
        // SAFETY: complete exact four generated specializations, actual original
        // host/native owners, one actor/default stream and owned fair slot.
        let native =
            unsafe { PreparedHipNative::prepare(service.client(), catalogue, admission.clone()) }
                .map_err(|e| Error::State(format!("actual native prepare: {e}")))?;
        assert_eq!(native.inventory().modules, kernel_count);
        #[cfg(feature = "qwen-source-qualification")]
        if direct_pages {
            crate::resident_inference::direct_kv_witness(&service, &native, unknown).await?;
            if unknown {
                drop(slot);
                assert!(service.ensure_usable().is_err());
                assert!(native.require_live(service.client()).is_err());
                assert!(native.retire().is_err());
                assert_eq!(
                    arbiter.snapshot(&service.physical_key())?.reserved,
                    PROVIDER_CAP as u64
                );
                observe("direct-page-unknown-retained", &service)?;
                return Ok(());
            }
            native
                .retire()
                .map_err(|e| Error::State(format!("direct KV native unload: {e}")))?;
            drop((native, admission));
            assert_eq!(service.resident_bytes()?, 0);
            slot.finish()?;
            continue;
        }
        eprintln!("NATIVE_INVENTORY cycle={cycle} {:?}", native.inventory());
        let retained_bytes = service.resident_bytes()?;
        // SAFETY: same authenticated admission/catalogue/actor. Policy must refuse
        // this second live set before preparation changes the first set.
        let second = unsafe {
            PreparedHipNative::prepare(
                service.client(),
                kernels(service.client()),
                admission.clone(),
            )
        };
        if second.is_ok() {
            budget.fence_unknown();
            return Err(Error::State(
                "second active HIP native set unexpectedly accepted".into(),
            ));
        }
        native
            .require_live(service.client())
            .map_err(|e| Error::State(format!("first native set after second refusal: {e}")))?;
        if retained_bytes != service.resident_bytes()? {
            budget.fence_unknown();
            return Err(Error::State(
                "second active native refusal changed original model charge".into(),
            ));
        }
        eprintln!(
            "NATIVE_SECOND_ACTIVE_REFUSED cycle={cycle} first_live=true retained_bytes={retained_bytes}"
        );
        let maps = std::fs::read_to_string("/proc/self/maps")
            .map_err(|e| Error::State(format!("native runtime maps: {e}")))?;
        let paths = maps
            .lines()
            .filter_map(|line| line.split_whitespace().last())
            .filter(|path| {
                path.starts_with("/nix/store/")
                    && [
                        "libamdhip",
                        "libhiprtc",
                        "libamd_comgr",
                        "libhsa-runtime",
                        "libLLVM",
                        "libc.so",
                        "libstdc++",
                    ]
                    .iter()
                    .any(|name| path.contains(name))
            })
            .collect::<std::collections::BTreeSet<_>>();
        for path in paths {
            eprintln!("NATIVE_RUNTIME_MAPPING cycle={cycle} path={path}");
        }

        observe("compiled-loaded", &service)?;
        let mut initialization = service.begin_initialization(0)?;
        initialization.retain_completion_owner(native.clone())?;
        let output = initialization.upload_bytes(&vec![0; WORDS * 4], BufferRole::Output)?;
        drop(initialization.complete_sync().await?);
        for launch in 0..if sealed_miss {
            KERNELS + 1
        } else {
            2 * KERNELS
        } {
            let salt = if sealed_miss {
                launch as u32
            } else {
                (launch % KERNELS) as u32
            };
            native
                .require_live(service.client())
                .map_err(|e| Error::State(format!("native set: {e}")))?;
            let mut flight = service.submit(0, &[(output.clone(), DeviceAccess::Write)])?;
            flight.retain_completion_owner(native.clone())?;
            // SAFETY: original paired lease has WORDS u32, same actor and exact
            // prepared variant. The final deliberate miss exercises refusal.
            unsafe {
                probe::launch_unchecked(
                    service.client(),
                    CubeCount::Static((WORDS / 32) as u32, 1, 1),
                    CubeDim::new_1d(32),
                    BufferArg::from_raw_parts(output.handle(), WORDS),
                    salt,
                );
            }
            if unknown {
                drop(flight);
                drop(slot);
                assert!(service.ensure_usable().is_err());
                assert!(native.require_live(service.client()).is_err());
                assert!(native.retire().is_err());
                assert_eq!(
                    arbiter.snapshot(&service.physical_key())?.reserved,
                    PROVIDER_CAP as u64
                );
                observe("actual-launch-unknown-retained", &service)?;
                return Ok(());
            }
            let result = flight
                .complete_with_readback(
                    std::slice::from_ref(&output),
                    &[output.readback(0, WORDS * 4)?],
                    |raw| {
                        if raw.len() != 1 || raw[0].len() != WORDS * 4 {
                            return Err(Error::State("native actual read extent".into()));
                        }
                        for (i, bytes) in raw[0].chunks_exact(4).enumerate() {
                            if u32::from_le_bytes(bytes.try_into().unwrap()) != i as u32 * 17 + salt
                            {
                                return Err(Error::State(format!("native actual output word{i}")));
                            }
                        }
                        Ok(())
                    },
                )
                .await;
            if sealed_miss && salt == KERNELS as u32 {
                assert!(result.is_err());
                assert!(service.ensure_usable().is_err());
                assert_eq!(native.inventory().modules, KERNELS);
                eprintln!("NATIVE_INVENTORY cycle={cycle} {:?}", native.inventory());
                let maps = std::fs::read_to_string("/proc/self/maps")
                    .map_err(|e| Error::State(format!("native runtime maps: {e}")))?;
                let paths = maps
                    .lines()
                    .filter_map(|line| line.split_whitespace().last())
                    .filter(|path| {
                        path.starts_with("/nix/store/")
                            && [
                                "libamdhip",
                                "libhiprtc",
                                "libamd_comgr",
                                "libhsa-runtime",
                                "libLLVM",
                                "libc.so",
                                "libstdc++",
                            ]
                            .iter()
                            .any(|name| path.contains(name))
                    })
                    .collect::<std::collections::BTreeSet<_>>();
                for path in paths {
                    eprintln!("NATIVE_RUNTIME_MAPPING cycle={cycle} path={path}");
                }

                drop(slot);
                observe("sealed-miss-refused-original-flight-retained", &service)?;
                return Ok(());
            }
            drop(result?);
            observe(
                if launch == 0 {
                    "first-launch"
                } else {
                    "warmed-launch"
                },
                &service,
            )?;
        }
        drop(output);
        if rocblas {
            // Context caches are covered by the original persistent envelope;
            // the GEMM workspace is a regular, exclusive resident lease.
            unsafe {
                native.prepare_rocblas(service.client(), cubecl::hip::ROCBLAS_WORKSPACE_BYTES, 1)
            }
            .map_err(|e| Error::State(format!("rocBLAS prepare: {e}")))?;
            let (rows, columns, requests) = (6144, 1024, 128);
            let op = cubecl::hip::RocBlasGemm::new(rows, columns, requests)
                .map_err(|e| Error::State(e.to_string()))?;
            let [wb, xb, yb, sb] = op.extents().map_err(|e| Error::State(e.to_string()))?;
            let _host = host((2 * (wb + xb + yb)) as u64, "gemm-fixture")?;
            let bf16 = |row: usize| [0xbf80u16, 0, 0x3f80][row % 3].to_le_bytes();
            let matrix = |n: usize| {
                (0..n)
                    .flat_map(|r| (0..columns).flat_map(move |_| bf16(r)))
                    .collect::<Vec<u8>>()
            };
            let mut init = service.begin_initialization(0)?;
            init.retain_completion_owner(native.clone())?;
            let w = init.upload_bytes(&matrix(rows), BufferRole::ImmutableWeights)?;
            let x = init.upload_bytes(&matrix(requests), BufferRole::Activation)?;
            drop(init.complete_sync().await?);
            let y = service.allocate_uninitialized(yb, BufferRole::Output)?;
            let scratch = service.allocate_uninitialized(sb, BufferRole::Scratch)?;
            let mut flight = service.submit(
                0,
                &[
                    (w.clone(), DeviceAccess::Read),
                    (x.clone(), DeviceAccess::Read),
                    (y.clone(), DeviceAccess::Write),
                    (scratch.clone(), DeviceAccess::Write),
                ],
            )?;
            flight.retain_completion_owner(native.clone())?;
            let handles = || [w.handle(), x.handle(), y.handle(), scratch.handle()];
            // SAFETY: leases and persistent context proof retained by the
            // original flight and sealed native set, on its original stream.
            unsafe { native.enqueue_rocblas(service.client(), op, handles()) }
                .map_err(|e| Error::State(format!("rocBLAS launch: {e}")))?;
            let window = service
                .client()
                .profile_start()
                .map_err(|e| Error::State(e.to_string()))?;
            for _ in 0..16 {
                unsafe { native.enqueue_rocblas(service.client(), op, handles()) }
                    .map_err(|e| Error::State(format!("rocBLAS launch: {e}")))?;
            }
            let timing = service
                .client()
                .profile_end(window)
                .map_err(|e| Error::State(e.to_string()))?;
            assert_eq!(
                timing.timing_method(),
                cubecl_common::profile::TimingMethod::Device
            );
            let time = timing
                .resolve()
                .await
                .ok_or_else(|| Error::State("rocBLAS device timing unavailable".into()))?
                .duration()
                .as_secs_f64()
                * 1000.0
                / 16.0;
            let result = flight
                .complete_with_readback(
                    &[y.clone(), scratch.clone()],
                    &[y.readback(0, yb)?],
                    |raw| {
                        for (i, bytes) in raw[0].chunks_exact(2).enumerate() {
                            let expected = ((i / rows % 3) as f32 - 1.)
                                * ((i % rows % 3) as f32 - 1.)
                                * columns as f32;
                            let actual = f32::from_bits(
                                (u16::from_le_bytes(bytes.try_into().unwrap()) as u32) << 16,
                            );
                            if actual != expected {
                                return Err(Error::State(format!(
                                    "rocBLAS result {i}: {actual} != {expected}"
                                )));
                            }
                        }
                        Ok(())
                    },
                )
                .await?;
            eprintln!(
                "ROCBLAS_OWNED cycle={cycle} rows={rows} columns={columns} requests={requests} time_ms={time:.6}"
            );
            drop((result, w, x, y));
            if cycle == 0 {
                // One nonsquare batched fixture covers the three GDN product layouts.
                let (m, n, k, batches) = (7, 11, 13, 3);
                let a = (0..m * k * batches)
                    .map(|i| ((i * 7 + 3) % 19) as f32 - 9.)
                    .collect::<Vec<_>>();
                let b = (0..k * n * batches)
                    .map(|i| ((i * 11 + 5) % 23) as f32 - 11.)
                    .collect::<Vec<_>>();
                let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
                let mut init = service.begin_initialization(0)?;
                init.retain_completion_owner(native.clone())?;
                let left = init.upload_bytes(&bytes(&a), BufferRole::Activation)?;
                let right = init.upload_bytes(&bytes(&b), BufferRole::ImmutableWeights)?;
                drop(init.complete_sync().await?);
                for (tl, tr) in [(false, false), (false, true), (true, false)] {
                    let op = cubecl::hip::RocBlasGemm::f32_batched(m, n, k, batches, tl, tr)
                        .map_err(|e| Error::State(e.to_string()))?;
                    let [_, _, yb, _] = op.extents().map_err(|e| Error::State(e.to_string()))?;
                    let y = service.allocate_uninitialized(yb, BufferRole::Output)?;
                    let mut flight = service.submit(
                        0,
                        &[
                            (left.clone(), DeviceAccess::Read),
                            (right.clone(), DeviceAccess::Read),
                            (y.clone(), DeviceAccess::Write),
                            (scratch.clone(), DeviceAccess::Write),
                        ],
                    )?;
                    flight.retain_completion_owner(native.clone())?;
                    // SAFETY: same original flight and explicitly leased workspace.
                    unsafe {
                        native.enqueue_rocblas(
                            service.client(),
                            op,
                            [right.handle(), left.handle(), y.handle(), scratch.handle()],
                        )
                    }
                    .map_err(|e| Error::State(format!("batched rocBLAS: {e}")))?;
                    drop(
                        flight
                            .complete_with_readback(
                                &[y.clone(), scratch.clone()],
                                &[y.readback(0, yb)?],
                                |raw| {
                                    for (i, word) in raw[0].chunks_exact(4).enumerate() {
                                        let (batch, row, col) = (i / (m * n), i / n % m, i % n);
                                        let want = (0..k)
                                            .map(|j| {
                                                a[batch * m * k
                                                    + if tl { j * m + row } else { row * k + j }]
                                                    * b[batch * k * n
                                                        + if tr {
                                                            col * k + j
                                                        } else {
                                                            j * n + col
                                                        }]
                                            })
                                            .sum::<f32>();
                                        let got = f32::from_le_bytes(word.try_into().unwrap());
                                        if got != want {
                                            return Err(Error::State(format!(
                                                "batched rocBLAS {tl}/{tr} {i}: {got} != {want}"
                                            )));
                                        }
                                    }
                                    Ok(())
                                },
                            )
                            .await?,
                    );
                }
                eprintln!("ROCBLAS_F32_BATCHED layouts=NN,NT,TN batches={batches} exact=true");
                drop((left, right));
                // L has unrelated upper and diagonal values; only its strict
                // lower triangle is part of the unit-lower solve.
                let lower = (0..batches * m * m)
                    .map(|i| {
                        let row = i / m % m;
                        let col = i % m;
                        if col < row {
                            ((i * 7 + 3) % 3) as f32 - 1.
                        } else {
                            999.
                        }
                    })
                    .collect::<Vec<_>>();
                let solution = (0..batches * m * n)
                    .map(|i| ((i * 13 + 7) % 17) as f32 - 8.)
                    .collect::<Vec<_>>();
                let rhs = solution
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| {
                        let (batch, row, col) = (i / (m * n), i / n % m, i % n);
                        x + (0..row)
                            .map(|j| {
                                lower[batch * m * m + row * m + j]
                                    * solution[batch * m * n + j * n + col]
                            })
                            .sum::<f32>()
                    })
                    .collect::<Vec<_>>();
                let mut init = service.begin_initialization(0)?;
                init.retain_completion_owner(native.clone())?;
                let l = init.upload_bytes(&bytes(&lower), BufferRole::ImmutableWeights)?;
                let b = init.upload_bytes(&bytes(&rhs), BufferRole::Activation)?;
                drop(init.complete_sync().await?);
                let op = cubecl::hip::RocBlasUnitLowerSolve::new(m, n, batches)
                    .map_err(|e| Error::State(e.to_string()))?;
                let mut flight = service.submit(
                    0,
                    &[
                        (l.clone(), DeviceAccess::Read),
                        (b.clone(), DeviceAccess::Write),
                        (scratch.clone(), DeviceAccess::Write),
                    ],
                )?;
                flight.retain_completion_owner(native.clone())?;
                unsafe {
                    native.enqueue_rocblas_solve(
                        service.client(),
                        op,
                        [l.handle(), b.handle(), scratch.handle()],
                    )
                }
                .map_err(|e| Error::State(format!("batched unit-lower solve: {e}")))?;
                drop(
                    flight
                        .complete_with_readback(
                            &[b.clone(), scratch.clone()],
                            &[b.readback(0, b.bytes())?],
                            |raw| {
                                for (i, word) in raw[0].chunks_exact(4).enumerate() {
                                    let got = f32::from_le_bytes(word.try_into().unwrap());
                                    if got != solution[i] {
                                        return Err(Error::State(format!(
                                            "batched unit-lower solve {i}: {got} != {}",
                                            solution[i]
                                        )));
                                    }
                                }
                                Ok(())
                            },
                        )
                        .await?,
                );
                eprintln!("ROCBLAS_F32_SOLVE order={m} rhs={n} batches={batches} exact=true");
                factored_pair(&service, &native, &scratch).await?;
            }
            drop(scratch);
        }
        native
            .retire()
            .map_err(|e| Error::State(format!("actual native unload: {e}")))?;
        assert!(native.require_live(service.client()).is_err());
        drop((native, admission));
        assert_eq!(service.resident_bytes()?, 0);
        slot.finish()?;
        eprintln!("NATIVE_CYCLE known_retired={cycle}");
        observe("modules-unloaded-context-retained", &service)?;
    }
    let physical = service.physical_key();
    drop((budget, service, fixture, context));
    let physical = arbiter.snapshot(&physical)?;
    let host = arbiter.snapshot(&host_key)?;
    assert_eq!(physical.reserved, CONTEXT_DEVICE);
    assert_eq!(host.reserved, CONTEXT_HOST);
    assert_eq!(
        physical.active_models,
        std::collections::BTreeSet::from(["backend/hip".into()])
    );
    eprintln!(
        "NATIVE_FINAL model_bytes=0 context_device={} context_host={} process_retirement_required=true",
        physical.reserved, host.reserved
    );
    Ok(())
}

#[test]
#[ignore = "owned remote gfx1151 process; original cache and fixed policy only"]
fn actual_native_prepared_lifecycle() {
    futures_lite::future::block_on(run(false, false, false, false)).unwrap();
}
#[test]
#[ignore = "owned remote gfx1151 process; actual launch unknown retains/fences"]
fn actual_native_prepared_unknown() {
    futures_lite::future::block_on(run(true, false, false, false)).unwrap();
}
#[test]
#[ignore = "owned remote gfx1151 process; sealed missing variant must not compile"]
fn actual_native_prepared_sealed_miss() {
    futures_lite::future::block_on(run(false, true, false, false)).unwrap();
}

#[test]
#[ignore = "owned remote gfx1151 process; native rocBLAS provider and leased workspace"]
fn actual_native_rocblas_lifecycle() {
    futures_lite::future::block_on(run(false, false, true, false)).unwrap();
}

#[cfg(feature = "qwen-source-qualification")]
#[test]
#[ignore = "owned X2 gfx1151 direct compact page append/attention differential"]
fn actual_direct_compact_paged_attention() {
    futures_lite::future::block_on(run(false, false, false, true)).unwrap();
}

#[cfg(feature = "qwen-source-qualification")]
#[test]
#[ignore = "owned X2 gfx1151 direct compact page indirect-read unknown completion"]
fn actual_direct_compact_paged_unknown() {
    futures_lite::future::block_on(run(true, false, false, true)).unwrap();
}
