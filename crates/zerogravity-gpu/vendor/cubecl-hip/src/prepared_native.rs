//! Finite native preparation on the original HIP actor. No source/math permit.
use crate::compute::{HipServer, context::HipCompiledKernel};
use cubecl_common::{device::ServiceId, device_handle::DeviceHandle};
use cubecl_core::{client::Client, prelude::KernelId, server::ServerError};
use cubecl_server::kernel::CubeKernel;
use std::{
    collections::HashMap,
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

const MAX_KERNELS: usize = 4096;
mod artifact;
mod observation;
mod scoped;
pub use artifact::{HipNativeInventory, NativeRetention};
pub(crate) use artifact::{LoadedNativeOwner, PersistentNativeOwner, code_inventory};
pub use observation::{HipScopedObservation, HipScopedSetObservation};
pub use scoped::scoped_metadata_bytes;
pub(crate) use scoped::{NativeMode, NativeSets};

static NEXT_SET: AtomicU64 = AtomicU64::new(1);
fn next_key() -> Result<u64, ServerError> {
    NEXT_SET
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1))
        .map_err(|_| failure("HIP native set/logical identity exhausted"))
}

pub(crate) fn failure(message: impl Into<String>) -> ServerError {
    ServerError::graph_state(message.into())
}

/// Original authority for a scoped source page. Every page upload/record,
/// mark query/wait/destroy checks the actual live service/source generation
/// and physical fence through this owner; the page itself never mints it.
pub trait SourcePageAuthority: Send + Sync + 'static {
    fn generation(&self) -> u64;
    fn require_usable(&self) -> Result<(), ServerError>;
    /// Unknown transfer/event state: fence the original physical service without
    /// releasing or reusing any owner. Called from the original actor path and
    /// from a refused event destroy; it never mints recovery authority.
    fn fence_unknown(&self);
}

/// Trusted engine adapter. Returned owners must retain the actual source/service,
/// host admission and original physical envelope. No caller byte totals enter
/// preparation; each module request is derived by this backend from actual code.
/// Compiler/RTC opaque memory is a separate explicitly admitted preparation cost.
pub trait HipNativeAdmission: Send + Sync + 'static {
    /// SAME pre-admitted primary-context/RTC proof on every set for this actor.
    /// It must not retain the model, Client or an actor-owned cache.
    fn context_owner(&self) -> Result<NativeRetention, ServerError>;
    /// Checks the original physical/service fence without creating new work.
    fn require_usable(&self) -> Result<(), ServerError>;
    /// Unknown compiler/load/completion/unload retains and fences original proof.
    fn fence_unknown(&self);
    fn reserve_preparation(&self, kernels: usize) -> Result<NativeRetention, ServerError>;
    /// Optional temporary source/code-object storage within one catalogue.
    /// No opaque compiler or loaded-module authority. Refusal keeps serial compilation.
    fn reserve_catalogue_reuse(
        &self,
        _bytes: usize,
    ) -> Result<Option<NativeRetention>, ServerError> {
        Ok(None)
    }
    /// Part of the existing exclusive compiler allowance usable by fresh
    /// compiler-only processes. Zero keeps the original serial actor.
    fn parallel_compiler_bytes(&self) -> Result<usize, ServerError> {
        Ok(0)
    }
    /// Host lease for the exact cold factored-geometry table.
    fn reserve_rocblas_metadata(&self, _bytes: usize) -> Result<NativeRetention, ServerError> {
        Err(failure("HIP admission does not support rocBLAS metadata"))
    }
    /// Source-owned host lease before the scoped key tables are allocated.
    fn reserve_scoped_metadata(&self, _bytes: usize) -> Result<NativeRetention, ServerError> {
        Err(failure(
            "HIP admission does not support scoped source metadata",
        ))
    }
    fn reserve_module(
        &self,
        artifact: HipNativeInventory,
        code: &[i8],
    ) -> Result<NativeRetention, ServerError>;
}

/// Exact runtime observation for a finite policy; no admission/fit authority.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HipNativeEnvironment {
    pub fingerprint: String,
    pub compiler_options: String,
    pub runtime_version: i32,
    pub driver_version: i32,
    pub rtc_major: i32,
    pub rtc_minor: i32,
}

/// Process-local HIP runtime, driver and RTC major/minor versions.
/// No client, kernel compilation or admission authority.
pub fn observe_native_versions() -> Result<(i32, i32, i32, i32), ServerError> {
    if !crate::is_runtime_available() {
        return Err(failure("HIP runtime version observation unavailable"));
    }
    let (mut runtime_version, mut driver_version, mut rtc_major, mut rtc_minor) = (0, 0, 0, 0);
    // SAFETY: each version API writes only the supplied live stack integer(s).
    unsafe {
        crate::compute::status::checked(
            "hipRuntimeGetVersion",
            cubecl_hip_sys::hipRuntimeGetVersion(&mut runtime_version),
        )?;
        crate::compute::status::checked(
            "hipDriverGetVersion",
            cubecl_hip_sys::hipDriverGetVersion(&mut driver_version),
        )?;
        crate::compute::status::checked(
            "hiprtcVersion",
            cubecl_hip_sys::hiprtcVersion(&mut rtc_major, &mut rtc_minor),
        )?;
    }
    Ok((runtime_version, driver_version, rtc_major, rtc_minor))
}

/// Immutable pinned view reserved before source-service allocation/enqueue.
/// The trusted engine attaches its source/admission before preparing the catalogue.
pub struct RegisteredHipNative {
    actor: DeviceHandle<HipServer>,
    client: Arc<Client>,
    key: u64,
    registered: bool,
}
impl RegisteredHipNative {
    /// Fix Scoped mode before exposing the cold physical owner to any source.
    /// # Safety
    /// Same original pre-admitted cold context and one-stream obligations as
    /// `register`; no legacy allocation/compile/source work may precede this.
    pub unsafe fn select_scoped(client: &Client) -> Result<(), ServerError> {
        let service = client.service_id();
        if service != ServiceId::of::<HipServer>(service.device) {
            return Err(failure("HIP scoped mode requires original HIP service"));
        }
        DeviceHandle::<HipServer>::new(service.device)
            .submit_blocking(|server| server.select_scoped_native())
            .map_err(|e| failure(format!("HIP scoped mode actor: {e:?}")))?
    }
    /// # Safety
    /// Use only for the original cold, pre-admitted HIP actor with one physical
    /// stream. Install this exact Client in one source service before allocations;
    /// preserve that source's real admission and complete catalogue through owners.
    pub unsafe fn register(client: &Client) -> Result<Self, ServerError> {
        let service = client.service_id();
        if service != ServiceId::of::<HipServer>(service.device) {
            return Err(failure("HIP scoped view requires original HIP service"));
        }
        let key = next_key()?;
        // Checked nonzero identities are never reused, even after retirement.
        // Scoped mode requires Single policy: the neutral/default ID remains0.
        let logical = cubecl_environment::stream::StreamId { value: key };
        let actor = DeviceHandle::<HipServer>::new(service.device);
        actor
            .submit_blocking(move |server| server.register_native(key, logical))
            .map_err(|e| failure(format!("HIP native registration actor: {e:?}")))??;
        let mut pinned = client.clone();
        // SAFETY: exact actor registration precedes this immutable source view.
        unsafe { pinned.set_stream(logical) };
        Ok(Self {
            actor,
            client: Arc::new(pinned),
            key,
            registered: true,
        })
    }
    pub fn client(&self) -> &Client {
        &self.client
    }
    /// SAME immutable client pointee; source services clone only this Arc.
    pub fn source_client(&self) -> Arc<Client> {
        self.client.clone()
    }
    /// # Safety
    /// Same genuine complete catalogue/admission obligations as
    /// `PreparedHipNative::prepare`; source service must use this pinned view.
    pub unsafe fn prepare(
        mut self,
        kernels: Vec<Box<dyn CubeKernel>>,
        admission: Arc<dyn HipNativeAdmission>,
    ) -> Result<Arc<PreparedHipNative>, ServerError> {
        if kernels.is_empty() || kernels.len() > MAX_KERNELS {
            return Err(failure("HIP bounded scoped catalogue extent"));
        }
        let key = self.key;
        let inventory = self
            .actor
            .submit_blocking(move |server| {
                server.prepare_registered_native(key, kernels, admission)
            })
            .map_err(|e| failure(format!("HIP scoped preparation actor: {e:?}")))??;
        self.registered = false;
        Ok(Arc::new(PreparedHipNative {
            actor: self.actor.clone(),
            key,
            inventory,
            view: Some(Arc::downgrade(&self.client)),
            retired: AtomicBool::new(false),
        }))
    }
}
impl Drop for RegisteredHipNative {
    fn drop(&mut self) {
        if self.registered {
            let key = self.key;
            // Only an empty reservation may retire here. Failed loaded sets
            // stay on the original actor, globally fenced with their admissions.
            let _ = self
                .actor
                .submit_blocking(move |server| server.cancel_native_registration(key));
        }
    }
}

/// Owns the original actor. Dropping this token never releases a cache's charge.
/// Explicit retirement drains all original HIP streams before module unloading.
pub struct PreparedHipNative {
    actor: DeviceHandle<HipServer>,
    key: u64,
    inventory: HipNativeInventory,
    view: Option<Weak<Client>>,
    retired: AtomicBool,
}
impl PreparedHipNative {
    /// Prepare an exact finite set without executing a kernel or allocating an
    /// activation. An already used/unowned context refuses retroactive charging.
    ///
    /// # Safety
    /// `admission` must reserve the original service's host/native budgets before
    /// compiler/module allocation and retain their actual charged owner. Its
    /// distinct context proof must cover the original context constructor and
    /// outlive every module set; this API cannot retroactively admit it. The
    /// caller seals the COMPLETE concrete specialization list and retains this
    /// token on every original initialization/flight. This is not numerical,
    /// source-profile, Ready or publication authority.
    pub unsafe fn prepare(
        client: &Client,
        kernels: Vec<Box<dyn CubeKernel>>,
        admission: Arc<dyn HipNativeAdmission>,
    ) -> Result<Arc<Self>, ServerError> {
        let service = client.service_id();
        if service != ServiceId::of::<HipServer>(service.device)
            || kernels.is_empty()
            || kernels.len() > MAX_KERNELS
        {
            return Err(failure("HIP prepared native service/kernel count"));
        }
        let key = next_key()?;
        let actor = DeviceHandle::<HipServer>::new(service.device);
        let inventory = actor
            .submit_blocking(move |server| server.prepare_native(key, kernels, admission))
            .map_err(|e| failure(format!("HIP native preparation actor: {e:?}")))??;
        Ok(Arc::new(Self {
            actor,
            key,
            inventory,
            view: None,
            retired: AtomicBool::new(false),
        }))
    }
    /// Query on the SAME original actor; runtime/driver versions are HIP's
    /// reported versions, not a claim to identify every loaded shared library.
    pub fn environment(client: &Client) -> Result<HipNativeEnvironment, ServerError> {
        let service = client.service_id();
        if service != ServiceId::of::<HipServer>(service.device) {
            return Err(failure(
                "HIP native environment requires original HIP service",
            ));
        }
        DeviceHandle::<HipServer>::new(service.device)
            .submit_blocking(|server| server.native_environment())
            .map_err(|e| failure(format!("HIP native environment actor: {e:?}")))?
    }
    pub fn set_key(&self) -> u64 {
        self.key
    }
    pub fn scoped_logical_stream(&self) -> Option<u64> {
        // Registration assigns this exact never-reused key to the pinned stream.
        self.view.as_ref().map(|_| self.key)
    }
    /// Original actor view for the shared source page. Returns `None` for an
    /// unscoped native set, which has no authenticated logical stream. The
    /// caller supplies the actual live source/service authority; the SET key is
    /// never used as the page-allocation identity.
    pub fn source_page_actor(
        &self,
        authority: Arc<dyn SourcePageAuthority>,
    ) -> Option<crate::HipSourcePageActor> {
        let key = self.scoped_logical_stream()?;
        Some(crate::HipSourcePageActor::new(
            self.actor.clone(),
            self.actor.service_id(),
            cubecl_environment::stream::StreamId { value: key },
            key,
            authority,
        ))
    }
    pub fn service_id(&self) -> ServiceId {
        self.actor.service_id()
    }
    pub fn inventory(&self) -> HipNativeInventory {
        self.inventory
    }
    /// Enqueue an all-bits-zero overwrite on the registered source stream.
    ///
    /// # Safety
    /// The original initialization must own exclusive Write access to this
    /// complete private allocation and retain it and the set until physical
    /// completion (or quarantine). This is not completion or publication.
    #[cfg(target_os = "linux")]
    pub unsafe fn zero_private_root_plane(
        &self,
        client: &Client,
        handle: cubecl_core::server::Handle,
        bytes: usize,
    ) -> Result<(), ServerError> {
        // Same serialized, pinned-client checked actor handoff as native BLAS;
        // the fill has no provider handle, workspace, or compilation key.
        self.submit_native(client, move |server, key, stream| {
            server.zero_private_root_plane(key, stream, handle, bytes)
        })
    }
    /// Clear independent whole planes in one original actor submission.
    ///
    /// # Safety
    /// Every plane has the same exclusive initializing Write and retention
    /// contract as `zero_private_root_plane`. On any error the original
    /// initialization must retain/fence the entire submitted set.
    #[cfg(target_os = "linux")]
    pub unsafe fn zero_private_root_planes(
        &self,
        client: &Client,
        planes: Vec<(cubecl_core::server::Handle, usize)>,
    ) -> Result<(), ServerError> {
        self.submit_native(client, move |server, key, stream| {
            for (handle, bytes) in planes {
                server.zero_private_root_plane(key, stream, handle, bytes)?;
            }
            Ok(())
        })
    }

    /// Attach rocBLAS to the original prepared set. The caller's persistent
    /// context admission must already cover library caches/opaque memory.
    ///
    /// # Safety
    /// Only the trusted context owner may authorize this additional native
    /// provider. It must retain the complete context envelope until process
    /// retirement, including any rocBLAS caches surviving handle destruction.
    #[cfg(target_os = "linux")]
    pub unsafe fn prepare_rocblas(
        &self,
        client: &Client,
        workspace_bytes: usize,
        factored_capacity: usize,
    ) -> Result<(), ServerError> {
        unsafe {
            self.prepare_rocblas_with_stock_bbs(client, None, workspace_bytes, factored_capacity)
        }
    }

    /// Attach the same GEMM provider inspected by cold placement, if selected.
    /// # Safety
    /// Same context admission and retention requirements as [`Self::prepare_rocblas`].
    #[cfg(target_os = "linux")]
    pub unsafe fn prepare_rocblas_with_stock_bbs(
        &self,
        client: &Client,
        stock: Option<crate::StockBbsProvider>,
        workspace_bytes: usize,
        factored_capacity: usize,
    ) -> Result<(), ServerError> {
        self.require_live(client)?;
        let key = self.key;
        self.actor
            .submit_blocking(move |server| {
                server.prepare_rocblas(key, stock, workspace_bytes, factored_capacity)
            })
            .map_err(|e| failure(format!("HIP rocBLAS preparation actor: {e:?}")))?
    }

    /// Enqueue a dense product on the original prepared logical stream.
    ///
    /// # Safety
    /// The original flight owns all four buffers through actual completion;
    /// workspace is an explicitly admitted exclusive scratch allocation.
    #[cfg(target_os = "linux")]
    pub unsafe fn enqueue_rocblas(
        &self,
        client: &Client,
        op: crate::RocBlasGemm,
        handles: [cubecl_core::server::Handle; 4],
    ) -> Result<(), ServerError> {
        self.submit_native(client, move |server, key, stream| {
            server.enqueue_rocblas(key, stream, op, handles)
        })
    }

    /// Populate an admitted, private device address table from the actual
    /// current actor bindings, in their supplied logical order.
    ///
    /// # Safety
    /// The caller owns every page Read (or a preceding same-stream Write),
    /// and the table Write on the original flight. Attach the returned guards
    /// to that flight before any indirect consumer; keep the pages and table
    /// alive and unchanged through actual completion or quarantine.
    #[cfg(target_os = "linux")]
    pub unsafe fn bind_read_addresses(
        &self,
        client: &Client,
        pages: Vec<cubecl_core::server::Handle>,
        page_bytes: usize,
        table: cubecl_core::server::Handle,
    ) -> Result<Vec<cubecl_server::memory_management::PageGuard>, ServerError> {
        self.submit_native(client, move |server, key, stream| {
            server.bind_read_addresses(key, stream, pages, page_bytes, table)
        })
    }

    /// Guard `[X, W0, W1, Y]` on their actual owner pages; Y backs both output
    /// planes. Retain these guards on the original flight from before the table
    /// producer until physical completion, including on failure/quarantine.
    #[cfg(target_os = "linux")]
    pub fn pin_rocblas_pair(
        &self,
        client: &Client,
        handles: [cubecl_core::server::Handle; 4],
    ) -> Result<Vec<cubecl_server::memory_management::PageGuard>, ServerError> {
        self.submit_native(client, move |server, key, stream| {
            server.pin_rocblas_pair(key, stream, handles)
        })
    }

    /// One pointer-array BF16 GEMM for two independent weights and shared input.
    ///
    /// # Safety
    /// Caller qualified the device and attached a stock provider explicitly
    /// prepared for pairs. The original flight owns authorized reads of both
    /// full-pitch weights and packed X, and exclusive scratch for the outputs,
    /// tables and workspace. It retains all seven bindings [X, W0, W1, Y0,
    /// Y1, tables, workspace] until completion. Its embedded-address allocations (X, W0,
    /// W1 and both Ys) were guarded on the original actor BEFORE pack
    /// and remain guarded through completion or quarantine; live Handles
    /// alone do not prevent relocation. The trusted producer on this stream has
    /// just initialized `tables` from these same live views to [W0,W1,X,X,Y0,Y1].
    /// Tables must remain unchanged up to this consume. Never supply raw or
    /// externally populated tables. Y planes and workspace are exclusive.
    #[cfg(target_os = "linux")]
    pub unsafe fn enqueue_rocblas_pair(
        &self,
        client: &Client,
        op: crate::RocBlasGemm,
        handles: [cubecl_core::server::Handle; 7],
    ) -> Result<(), ServerError> {
        self.submit_native(client, move |server, key, stream| {
            server.enqueue_rocblas_pair(key, stream, op, handles)
        })
    }

    /// In-place FP32 triangular solve on the original prepared logical stream.
    ///
    /// # Safety
    /// The original flight owns coefficient Read, RHS Read/Write and exclusive
    /// workspace Write until actual completion.
    #[cfg(target_os = "linux")]
    pub unsafe fn enqueue_rocblas_solve(
        &self,
        client: &Client,
        op: crate::RocBlasUnitLowerSolve,
        handles: [cubecl_core::server::Handle; 3],
    ) -> Result<(), ServerError> {
        self.submit_native(client, move |server, key, stream| {
            server.enqueue_rocblas_solve(key, stream, op, handles)
        })
    }

    /// Actual optimal scratch from the original inspected provider, without
    /// preparing a factor or authorizing an unadmitted execution.
    #[cfg(target_os = "linux")]
    pub fn rocblas_solve_workspace(
        &self,
        client: &Client,
        op: crate::RocBlasUnitLowerSolve,
    ) -> Result<Option<crate::RocBlasSolveWorkspace>, ServerError> {
        self.submit_native(client, move |server, key, stream| {
            server.rocblas_solve_workspace(key, stream, op)
        })
    }

    /// Cold preflight for a single packed diagonal block. Queries both calls on
    /// the attached provider; `false` retains ordinary TRSM before submission.
    /// This tests physical capacity, not numerical identity or performance.
    #[cfg(target_os = "linux")]
    pub fn rocblas_factored_solve_available(
        &self,
        client: &Client,
        op: crate::RocBlasUnitLowerSolve,
    ) -> Result<bool, ServerError> {
        self.submit_native(client, move |server, key, stream| {
            server.prepare_rocblas_factored_solve(key, stream, op)
        })
    }

    /// Produce the packed inverse in caller-owned scratch; no RHS mutation.
    ///
    /// # Safety
    /// The original flight owns coefficient Read, factor Write and workspace
    /// Write through completion. Do not overwrite the factor or coefficient
    /// until the last ordered consume; never share factors across flights.
    #[cfg(target_os = "linux")]
    pub unsafe fn enqueue_rocblas_factor(
        &self,
        client: &Client,
        op: crate::RocBlasUnitLowerSolve,
        handles: [cubecl_core::server::Handle; 3],
    ) -> Result<(), ServerError> {
        self.submit_native(client, move |server, key, stream| {
            server.enqueue_rocblas_factor(key, stream, op, handles)
        })
    }

    /// In-place solve with the packed factor of the same unchanged coefficient.
    ///
    /// # Safety
    /// The original flight owns coefficient/factor Read, RHS Read/Write and
    /// exclusive workspace Write until completion. Use the factor produced by
    /// `enqueue_rocblas_factor` for this coefficient, geometry and stream.
    #[cfg(target_os = "linux")]
    pub unsafe fn enqueue_rocblas_factored_solve(
        &self,
        client: &Client,
        op: crate::RocBlasUnitLowerSolve,
        handles: [cubecl_core::server::Handle; 4],
    ) -> Result<(), ServerError> {
        self.submit_native(client, move |server, key, stream| {
            server.enqueue_rocblas_factored_solve(key, stream, op, handles)
        })
    }

    #[cfg(target_os = "linux")]
    fn submit_native<R: Send>(
        &self,
        client: &Client,
        submit: impl FnOnce(
            &mut HipServer,
            u64,
            cubecl_environment::stream::StreamId,
        ) -> Result<R, ServerError>
        + Send
        + 'static,
    ) -> Result<R, ServerError> {
        if self.retired.load(Ordering::Acquire)
            || client.service_id() != self.service_id()
            || self
                .view
                .as_ref()
                .is_some_and(|view| !std::ptr::eq(view.as_ptr(), client))
        {
            return Err(failure("HIP native retired/foreign service"));
        }
        let key = self.key;
        let stream = cubecl_environment::stream::StreamId {
            value: self.scoped_logical_stream().unwrap_or(0),
        };
        self.actor
            .submit_blocking(move |server| submit(server, key, stream))
            .map_err(|e| failure(format!("HIP native enqueue actor: {e:?}")))?
    }

    pub fn require_live(&self, client: &Client) -> Result<(), ServerError> {
        if self.retired.load(Ordering::Acquire)
            || client.service_id() != self.service_id()
            || self.view.as_ref().is_some_and(|view| {
                view.strong_count() == 0 || !std::ptr::eq(view.as_ptr(), client)
            })
        {
            return Err(failure("HIP native set retired/foreign service"));
        }
        self.actor
            .submit_blocking(|server| server.require_native(self.key))
            .map_err(|e| failure(format!("HIP native set actor: {e:?}")))?
    }
    /// Original all-stream completion then actual unload. Failure retains the
    /// failed/remaining modules and their charges. No context recovery is minted.
    pub fn retire(&self) -> Result<(), ServerError> {
        if self.retired.load(Ordering::Acquire) {
            return Err(failure("HIP native set already retired"));
        }
        self.actor
            .submit_blocking(|server| server.retire_native(self.key))
            .map_err(|e| failure(format!("HIP native retirement actor: {e:?}")))??;
        self.retired.store(true, Ordering::Release);
        Ok(())
    }
}

pub(crate) struct PreparedModules {
    pub key: u64,
    pub kernels: HashMap<KernelId, HipCompiledKernel>,
    pub admission: Arc<dyn HipNativeAdmission>,
    pub inventory: HipNativeInventory,
    pub sealed: bool,
    pub failed: bool,
    pub retired: bool,
    pub _preparation: NativeRetention,
    pub _scoped_metadata: Option<NativeRetention>,
    #[cfg(target_os = "linux")]
    pub(crate) rocblas: Option<crate::rocblas::Provider>,
}
impl std::fmt::Debug for PreparedModules {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedModules")
            .field("key", &self.key)
            .field("inventory", &self.inventory)
            .field("sealed", &self.sealed)
            .field("failed", &self.failed)
            .finish()
    }
}

impl Drop for PreparedModules {
    fn drop(&mut self) {
        if !self.retired {
            self.admission.fence_unknown();
            // Set preparation/source metadata remains with unresolved modules.
            std::mem::forget(self._preparation.clone());
            if let Some(metadata) = &self._scoped_metadata {
                std::mem::forget(metadata.clone());
            }
            std::mem::forget(self.admission.clone());
        }
    }
}
