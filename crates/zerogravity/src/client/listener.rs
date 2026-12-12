//! Service-owned listener views; the original ServerHandle retains physical ownership.
use super::{Client, ModelHandle, ModelReference};
use crate::{
    control::{ControlError, ServeBinding},
    runtime::text::ServiceError,
    service::{Operation, OperationKind, Result, RetainedValue},
    serving::{
        ServerBuilder, TextService,
        ingress::IngressLimits,
        service::{Request, RequestEvents, SemanticRequest, ServingCharge},
    },
};
use std::{net::SocketAddr, sync::Arc};

pub struct ServeBuilder {
    client: Client,
    model: ModelReference,
    same_service: bool,
    address: SocketAddr,
    limits: IngressLimits,
    response_timeout: std::time::Duration,
    api_key: Option<String>,
    details: bool,
}
impl ServeBuilder {
    pub(super) fn new(client: Client, model: &ModelHandle) -> Self {
        let same_service = Arc::ptr_eq(&client.shared, &model.client.shared);
        Self {
            client,
            model: model.reference(),
            same_service,
            address: "127.0.0.1:0".parse().expect("loopback"),
            limits: Default::default(),
            response_timeout: crate::run_policy::DEFAULT_RESPONSE_TIMEOUT,
            api_key: None,
            details: false,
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
    pub fn response_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.response_timeout = timeout;
        self
    }
    pub fn api_key(mut self, key: Option<String>) -> Self {
        self.api_key = key;
        self
    }
    pub fn enable_error_details(mut self, enabled: bool) -> Self {
        self.details = enabled;
        self
    }
    pub fn start(self) -> Operation<ListenerHandle> {
        let client = self.client.clone();
        self.client.shared.submit_recorded(
            OperationKind::Serve,
            move |runtime, _| {
                if !self.same_service {
                    return Err(ControlError::Service(ServiceError::new(
                        409,
                        "wrong_service",
                        "model belongs to another service",
                    )));
                }
                let scope = ExactModel {
                    runtime: runtime.clone(),
                    model: self.model.clone(),
                };
                scope.check(&self.model.alias)?;
                let binding = runtime.control().start_serving_with(
                    ServerBuilder::from_service(Arc::new(scope)),
                    crate::control::ServeOptions {
                        address: self.address,
                        limits: self.limits,
                        response_timeout: self.response_timeout,
                        api_key: self.api_key,
                        enable_per_request_metrics: false,
                        enable_error_details: self.details,
                        prefix_sharing_scope: None,
                    },
                )?;
                Ok(ListenerHandle {
                    client,
                    binding,
                    model: self.model,
                })
            },
            |listener| RetainedValue::Listener {
                binding: listener.binding,
                model: listener.model.clone(),
            },
        )
    }
    pub async fn run(self) -> Result<ListenerHandle> {
        self.start().await
    }
    pub fn wait(self) -> Result<ListenerHandle> {
        self.start().wait()
    }
}
impl std::future::IntoFuture for ServeBuilder {
    type Output = Result<ListenerHandle>;
    type IntoFuture = Operation<ListenerHandle>;
    fn into_future(self) -> Self::IntoFuture {
        self.start()
    }
}
/// Dropping this view does not stop its service-owned listener.
#[derive(Clone)]
pub struct ListenerHandle {
    client: Client,
    pub binding: ServeBinding,
    pub model: ModelReference,
}
impl ListenerHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.binding.address
    }
    pub fn stop(&self) -> Operation<()> {
        self.client.stop_serving(self.binding.generation)
    }
}
struct ExactModel {
    runtime: crate::Runtime,
    model: ModelReference,
}
impl ExactModel {
    fn check(&self, alias: &str) -> std::result::Result<(), ServiceError> {
        if alias != self.model.alias {
            return Err(ServiceError::new(
                404,
                "model_not_found",
                "model is not exposed by this listener",
            ));
        }
        self.snapshot().map(|_| ())
    }
    fn snapshot(&self) -> std::result::Result<crate::models::ModelSnapshot, ServiceError> {
        self.runtime
            .models()
            .snapshot()
            .map_err(ServiceError::inference)?
            .into_iter()
            .find(|snapshot| {
                snapshot.registration_id == self.model.registration_id
                    && snapshot.aliases.contains(&self.model.alias)
                    && snapshot.capabilities.is_some()
            })
            .ok_or_else(|| {
                ServiceError::new(
                    409,
                    "stale_registration",
                    "exposed model registration is no longer ready",
                )
            })
    }
    fn request(
        &self,
        request: SemanticRequest,
        ingress: Vec<ServingCharge>,
        sharing: Option<zerogravity_engine::router::PrefixRequestScope>,
    ) -> std::result::Result<RequestEvents, ServiceError> {
        if request.model != self.model.alias {
            return Err(ServiceError::new(
                404,
                "model_not_found",
                "model is not exposed by this listener",
            ));
        }
        self.runtime.engine.request_registered_semantic_ingress(
            request,
            self.model.registration_id,
            ingress,
            sharing,
        )
    }
}
impl TextService for ExactModel {
    fn request_admitted(
        &self,
        request: Request,
        ingress: Vec<ServingCharge>,
    ) -> std::result::Result<RequestEvents, ServiceError> {
        self.request(request.into(), ingress, None)
    }
    fn request_semantic_admitted(
        &self,
        request: SemanticRequest,
        ingress: Vec<ServingCharge>,
    ) -> std::result::Result<RequestEvents, ServiceError> {
        self.request(request, ingress, None)
    }
    fn request_admitted_scoped(
        &self,
        request: Request,
        ingress: Vec<ServingCharge>,
        sharing: zerogravity_engine::router::PrefixRequestScope,
    ) -> std::result::Result<RequestEvents, ServiceError> {
        self.request(request.into(), ingress, Some(sharing))
    }
    fn request_semantic_admitted_scoped(
        &self,
        request: SemanticRequest,
        ingress: Vec<ServingCharge>,
        sharing: zerogravity_engine::router::PrefixRequestScope,
    ) -> std::result::Result<RequestEvents, ServiceError> {
        self.request(request, ingress, Some(sharing))
    }
    fn count_input_tokens(
        &self,
        alias: &str,
        input: &crate::runtime::text::TextInput,
    ) -> std::result::Result<usize, ServiceError> {
        self.check(alias)?;
        self.runtime.count_input_tokens(alias, input)
    }
    fn charge_ingress(
        &self,
        session: &str,
        bytes: u64,
    ) -> std::result::Result<ServingCharge, ServiceError> {
        self.runtime.engine.charge_ingress(session, bytes)
    }
    fn model_ids(&self) -> std::result::Result<Vec<String>, ServiceError> {
        self.check(&self.model.alias)?;
        Ok(vec![self.model.alias.clone()])
    }
    fn model_directory(
        &self,
    ) -> std::result::Result<Vec<crate::serving::service::ServingModel>, ServiceError> {
        self.runtime.engine.with_text_router(|router| {
            let entries =
                router.serving_models(Some((&self.model.alias, self.model.registration_id)));
            if entries.is_empty() {
                return Err(ServiceError::new(
                    409,
                    "stale_registration",
                    "exposed model registration is no longer ready",
                ));
            }
            Ok(entries)
        })
    }
    fn max_output(&self) -> std::result::Result<usize, ServiceError> {
        self.runtime.engine.max_output()
    }
    fn admission(&self) -> std::result::Result<serde_json::Value, ServiceError> {
        let mut model = self.snapshot()?;
        model.aliases.retain(|alias| alias == &self.model.alias);
        // Global scheduler/admission diagnostics may name other registrations.
        // This listener exposes only the selected original owner observation.
        Ok(serde_json::json!({ "scope": "registration", "catalog": [model] }))
    }
    fn validate_chat(&self, alias: &str) -> std::result::Result<(), ServiceError> {
        self.check(alias)?;
        self.runtime.engine.validate_chat(alias)
    }
    fn require_open(&self) -> crate::Result<()> {
        self.runtime.engine.require_open()
    }
}
