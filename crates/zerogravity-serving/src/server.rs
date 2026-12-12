//! Explicit listener ownership. No environment, signals or runtime shutdown.
use crate::{
    Error, Result, TextService, auth, http,
    ingress::IngressLimits,
    metrics::{Counters, ServerMetrics},
};
use std::{
    net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener},
    sync::Arc,
    thread::JoinHandle,
    time::Duration,
};
use zerogravity_engine::{
    Runtime,
    router::{
        ListenerPrefixScope,
        pending::{self, ServingCharge},
    },
    state_cache::PrefixSharingScope,
};

#[cfg(test)]
mod runtime_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod websocket_tests;

pub struct ServerBuilder {
    service: Arc<dyn TextService>,
    address: SocketAddr,
    limits: IngressLimits,
    response_timeout: Duration,
    api_key: Option<String>,
    enable_per_request_metrics: bool,
    errors: http::ErrorReporting,
    prefix_cache: bool,
    // Private test override; ordinary sessions use capability-gated admission.
    realtime: Option<http::RealtimeAdmission>,
}
pub struct Server {
    builder: ServerBuilder,
}
/// Dropping the handle stops ingress, interrupts sockets and joins every handler.
/// The caller's runtime and unrelated SDK tasks remain open.
pub struct ServerHandle {
    address: SocketAddr,
    worker: Option<JoinHandle<std::io::Result<()>>>,
    shutdown: Arc<http::Shutdown>,
    metrics: Arc<Counters>,
    // Retained through the accept-thread join, including panic/error paths.
    _charge: ServingCharge,
}
struct AcceptCaptures {
    listener: TcpListener,
    service: Arc<dyn TextService>,
    shutdown: Arc<http::Shutdown>,
    config: http::ServeConfig,
    prefix_scope: Option<ListenerPrefixScope>,
    metrics: Arc<Counters>,
}
impl AcceptCaptures {
    fn run(self) -> std::io::Result<()> {
        let scope = self.prefix_scope;
        // Unwind also drops the protocol runtime and every connection/task.
        // Perform the same producer barrier on normal failure and panic.
        let served = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            http::serve(
                self.listener,
                self.service,
                self.shutdown,
                self.config,
                self.metrics,
            )
        }));
        let retired = scope.map_or(Ok(()), |scope| {
            scope
                .retire()
                .map(|_| ())
                .map_err(|e| std::io::Error::other(e.to_string()))
        });
        match served {
            Ok(result) => result.and(retired),
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }
}
impl ServerBuilder {
    pub fn new(runtime: impl Into<Runtime>) -> Self {
        Self::from_service(Arc::new(runtime.into()))
    }
    /// Also used by adapters during migration; no second scheduler is created.
    pub fn from_service(service: Arc<dyn TextService>) -> Self {
        Self {
            service,
            address: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080),
            limits: IngressLimits::default(),
            response_timeout: zerogravity_core::run_policy::DEFAULT_RESPONSE_TIMEOUT,
            api_key: None,
            enable_per_request_metrics: false,
            errors: http::ErrorReporting::default(),
            prefix_cache: false,
            realtime: None,
        }
    }
    pub fn bind(mut self, address: SocketAddr) -> Self {
        self.address = address;
        self
    }
    pub fn limits(mut self, limits: IngressLimits) -> Self {
        self.limits = limits;
        self
    }
    /// Finite server-owned response lifetime, including queued generation.
    /// Does not change model eligibility, socket progress or speech limits.
    pub fn response_timeout(mut self, timeout: Duration) -> Self {
        self.response_timeout = timeout;
        self
    }
    /// Explicit optional bearer credential. Never read from the environment.
    pub fn api_key(mut self, key: Option<String>) -> Self {
        self.api_key = key;
        self
    }
    pub fn enable_per_request_metrics(mut self, enabled: bool) -> Self {
        self.enable_per_request_metrics = enabled;
        self
    }
    /// Trusted diagnostic responses are opt-in and require bearer authentication.
    pub fn enable_error_details(mut self, enabled: bool) -> Self {
        self.errors.details = enabled;
        self
    }
    /// Safe error metadata only. The observer must be fast and nonblocking.
    pub fn observe_errors(
        mut self,
        observer: impl Fn(zerogravity_engine::router::FailureDetails) + Send + Sync + 'static,
    ) -> Self {
        self.errors.observer = Some(Arc::new(observer));
        self
    }
    /// Authenticated, listener-generation-local resident prefix sharing.
    pub fn prefix_cache(mut self, enabled: bool) -> Self {
        self.prefix_cache = enabled;
        self
    }
    /// Compatibility spelling: a supplied key opts in, but does not permit
    /// sharing across listener generations or with direct SDK requests.
    /// Each successful start issues its own fresh scope.
    pub fn prefix_sharing_scope(self, scope: Option<PrefixSharingScope>) -> Self {
        self.prefix_cache(scope.is_some())
    }
    /// Cold validation only: no listener, model load or thread creation.
    pub fn build(self) -> Result<Server> {
        self.service.require_open()?;
        self.limits.validate()?;
        zerogravity_core::run_policy::validate_response_timeout(self.response_timeout)?;
        auth::validate_listener(self.address, self.api_key.as_deref(), self.errors.details)?;
        if self.prefix_cache && self.api_key.is_none() {
            return Err(Error::InvalidInput(
                "prefix caching requires authenticated listener".into(),
            ));
        }
        Ok(Server { builder: self })
    }
}
impl Server {
    pub fn builder(runtime: impl Into<Runtime>) -> ServerBuilder {
        ServerBuilder::new(runtime)
    }
    /// Configured address only; port zero is resolved by `start`.
    pub fn address(&self) -> SocketAddr {
        self.builder.address
    }
    /// Optional exposure advisory for SDK-owned presentation.
    pub fn exposure_warning(&self) -> Option<&'static str> {
        auth::exposure_warning(self.builder.address, self.builder.api_key.is_some())
    }
    pub fn metrics(&self) -> ServerMetrics {
        ServerMetrics::default()
    }
    pub fn start(self) -> Result<ServerHandle> {
        let builder = self.builder;
        builder.service.require_open()?;
        // Price captured owners before creating shared controls or a thread.
        // Native stacks/TLS/OS mappings remain external unquantified headroom.
        let control = zerogravity_core::resource_arbiter::rust_thread_control_bytes(
            std::alloc::Layout::new::<AcceptCaptures>(),
            Some(("zg-accept".len(), "zg-accept".len())),
        )?;
        let service_layout = std::alloc::Layout::new::<[usize; 2]>()
            .extend(std::alloc::Layout::for_value(builder.service.as_ref()))
            .map_err(|_| Error::Limit("server service allocation layout overflow".into()))?
            .0
            .pad_to_align();
        let owners = pending::checked_sum(&[
            control,
            // The shared std-thread envelope prices a unit return packet.
            // Add the full result row for this accept worker's non-unit return.
            std::mem::size_of::<Option<std::thread::Result<std::io::Result<()>>>>() as u64,
            std::mem::size_of::<ServerHandle>() as u64,
            std::mem::size_of::<(usize, usize, http::Shutdown)>() as u64,
            http::SERVER_HEADROOM,
            if builder.prefix_cache {
                ListenerPrefixScope::allocation_bytes()
            } else {
                0
            },
            std::mem::size_of::<(usize, usize, Counters)>() as u64,
            service_layout.size() as u64,
            builder
                .api_key
                .as_ref()
                .map_or(0, |key| key.capacity() as u64),
        ])
        .map_err(service_error)?;
        let charge = builder
            .service
            .charge_ingress("http-server", owners)
            .map_err(service_error)?;
        let shutdown = Arc::new(http::Shutdown::default());
        let metrics = Arc::new(Counters::default());
        let listener = TcpListener::bind(builder.address).map_err(io_error)?;
        listener.set_nonblocking(true).map_err(io_error)?;
        let address = listener.local_addr().map_err(io_error)?;
        let prefix_scope = builder
            .prefix_cache
            .then(ListenerPrefixScope::fresh)
            .transpose()?;
        let realtime = builder.realtime.or_else(|| {
            Some(http::realtime_admission(
                builder.service.clone(),
                prefix_scope.as_ref().map(ListenerPrefixScope::request),
                builder.limits.body_bytes,
                builder.errors.clone(),
                builder.response_timeout,
            ))
        });
        let captures = AcceptCaptures {
            listener,
            service: builder.service,
            shutdown: Arc::clone(&shutdown),
            config: http::ServeConfig {
                api_key: builder.api_key,
                enable_per_request_metrics: builder.enable_per_request_metrics,
                errors: builder.errors,
                prefix_sharing_scope: prefix_scope.as_ref().map(ListenerPrefixScope::request),
                limits: builder.limits,
                response_timeout: builder.response_timeout,
                realtime,
            },
            prefix_scope,
            metrics: Arc::clone(&metrics),
        };
        let worker = std::thread::Builder::new()
            .name("zg-accept".into())
            .spawn(move || captures.run())
            .map_err(io_error)?;
        Ok(ServerHandle {
            address,
            worker: Some(worker),
            shutdown,
            metrics,
            _charge: charge,
        })
    }
}
impl ServerHandle {
    /// Actual bound address, including the kernel-selected ephemeral port.
    pub fn local_addr(&self) -> SocketAddr {
        self.address
    }
    pub fn metrics(&self) -> ServerMetrics {
        self.metrics.snapshot()
    }
    pub fn stop(&self) {
        self.shutdown.stop();
    }
    pub fn is_finished(&self) -> bool {
        self.worker.as_ref().is_none_or(JoinHandle::is_finished)
    }
    /// Wait for stop or listener failure. No runtime lock is held across joins.
    pub fn join(mut self) -> Result<()> {
        self.join_inner()
    }
    pub fn shutdown(mut self) -> Result<()> {
        self.stop();
        self.join_inner()
    }
    fn join_inner(&mut self) -> Result<()> {
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| Error::State("HTTP accept thread panicked".into()))?
                .map_err(io_error)?;
        }
        Ok(())
    }
}
impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.stop();
        let _ = self.join_inner();
    }
}
fn io_error(error: std::io::Error) -> Error {
    Error::State(error.to_string())
}
fn service_error(error: zerogravity_engine::router::ServiceError) -> Error {
    error.into_core()
}
