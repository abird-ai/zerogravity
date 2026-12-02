//! Owned asynchronous control over a direct adapter or one authenticated attachment.
//! Direct calls retain native types; transport selection never enters execution.
use super::{
    ObservationCursor, ObservationPage, OperationId,
    adapter::{
        AdapterClient, Cancellation, Capabilities, Command, CommandResult, ErrorInfo, Grants,
        Query, QueryResult, TaskOperation,
    },
};
use std::fmt;
mod collected;
mod model;
mod runs;
pub use super::adapter::{ControlRunEvent, RunRef};
pub use collected::ControlRunHandle;
pub use model::{ControlModelHandle, ControlRunBuilder};
pub use runs::ControlRunStream;

/// Native failures and transport uncertainty remain distinct. Never retry a
/// mutation merely because its reply was lost; inspect its original outcome.
#[derive(Clone, Debug)]
pub enum ControlError {
    Native(ErrorInfo),
    #[cfg(all(
        feature = "native",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    Transport(std::sync::Arc<crate::native::Error>),
}
impl fmt::Display for ControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native(error) => error.fmt(f),
            #[cfg(all(
                feature = "native",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Self::Transport(error) => error.fmt(f),
        }
    }
}
impl std::error::Error for ControlError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Native(error) => Some(error),
            #[cfg(all(
                feature = "native",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Self::Transport(error) => Some(error.as_ref()),
        }
    }
}
impl From<ErrorInfo> for ControlError {
    fn from(error: ErrorInfo) -> Self {
        Self::Native(error)
    }
}
#[cfg(all(
    feature = "native",
    any(target_os = "linux", target_os = "macos", windows)
))]
impl From<crate::native::Error> for ControlError {
    fn from(error: crate::native::Error) -> Self {
        match error {
            crate::native::Error::Remote(error) => Self::Native(error),
            error => Self::Transport(std::sync::Arc::new(error)),
        }
    }
}
impl ControlError {
    #[cfg(feature = "mcp")]
    pub(crate) fn into_info(self) -> ErrorInfo {
        match self {
            Self::Native(error) => error,
            #[cfg(all(
                feature = "native",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Self::Transport(error) => {
                let protocol = matches!(error.as_ref(), crate::native::Error::Protocol(_));
                ErrorInfo {
                    status: if protocol { 502 } else { 503 },
                    code: if protocol {
                        "native_protocol"
                    } else {
                        "native_transport"
                    }
                    .into(),
                    message: "Native exchange interrupted; command acceptance may be unknown"
                        .into(),
                    operation: None,
                    requested_bytes: None,
                    available_bytes: None,
                    private_detail: None,
                }
            }
        }
    }
}

type Result<T> = std::result::Result<T, ControlError>;

/// A cloneable owned control view, independent of Service shutdown ownership.
/// Borrowed Runtime/ModelHandle APIs remain on the direct [`super::Client`].
#[derive(Clone)]
pub struct ControlClient {
    backend: Backend,
}
#[derive(Clone)]
enum Backend {
    Direct(std::sync::Arc<AdapterClient>),
    #[cfg(all(
        feature = "native",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    Attached {
        connection: crate::native::Connection,
        capabilities: std::sync::Arc<Capabilities>,
    },
}
impl fmt::Debug for ControlClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ControlClient")
            .field("service_id", &self.service_id())
            .field("grants", &self.grants())
            .field("attached", &self.remote_capabilities().is_some())
            .finish_non_exhaustive()
    }
}
impl From<AdapterClient> for ControlClient {
    fn from(adapter: AdapterClient) -> Self {
        Self {
            backend: Backend::Direct(std::sync::Arc::new(adapter)),
        }
    }
}
impl ControlClient {
    /// Authenticate one endpoint, pin its original Service and immutable grants.
    /// Failure never constructs a Service or changes the selected endpoint.
    #[cfg(all(
        feature = "native",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub async fn connect(
        endpoint: &crate::native::Endpoint,
    ) -> std::result::Result<Self, crate::native::Error> {
        let connection = crate::native::Connection::connect(endpoint).await?;
        if !connection.info().grant_context {
            return Err(crate::native::Error::Protocol(
                "native_grant_context_unavailable",
            ));
        }
        let capabilities: Capabilities =
            crate::wire::decode_response(connection.info().capabilities.clone())
                .map_err(|_| crate::native::Error::Protocol("unsupported_native_capabilities"))?;
        if capabilities.service_id.to_string() != connection.info().service_id {
            return Err(crate::native::Error::Protocol(
                "inconsistent_service_identity",
            ));
        }
        Ok(Self {
            backend: Backend::Attached {
                connection,
                capabilities: std::sync::Arc::new(capabilities),
            },
        })
    }
    pub fn service_id(&self) -> u64 {
        match &self.backend {
            Backend::Direct(adapter) => adapter.service_id(),
            #[cfg(all(
                feature = "native",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Backend::Attached { capabilities, .. } => capabilities.service_id,
        }
    }
    pub fn grants(&self) -> Grants {
        match &self.backend {
            Backend::Direct(adapter) => adapter.grants(),
            #[cfg(all(
                feature = "native",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Backend::Attached { capabilities, .. } => capabilities.grants,
        }
    }
    /// Connection-time support snapshot for discovery; fresh capabilities remain
    /// a native query. This metadata cannot grant unsupported execution authority.
    pub fn remote_capabilities(&self) -> Option<&Capabilities> {
        match &self.backend {
            Backend::Direct(_) => None,
            #[cfg(all(
                feature = "native",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Backend::Attached { capabilities, .. } => Some(capabilities),
        }
    }
    pub async fn query(&self, query: Query) -> Result<QueryResult> {
        match &self.backend {
            Backend::Direct(adapter) => adapter.query(query).map_err(Into::into),
            #[cfg(all(
                feature = "native",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Backend::Attached { connection, .. } => {
                connection.query_typed(query).await.map_err(Into::into)
            }
        }
    }
    pub async fn command(&self, command: Command) -> Result<CommandResult> {
        match &self.backend {
            Backend::Direct(adapter) => adapter.command(command).map_err(Into::into),
            #[cfg(all(
                feature = "native",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Backend::Attached {
                connection,
                capabilities,
            } => {
                check_quant_support(capabilities, &command)?;
                connection.command_typed(command).await.map_err(Into::into)
            }
        }
    }
    pub async fn capabilities(&self) -> Result<Capabilities> {
        match self.query(Query::Capabilities).await? {
            QueryResult::Capabilities(value) => Ok(value),
            _ => Err(unexpected()),
        }
    }
    pub async fn operation(&self, id: OperationId) -> Result<TaskOperation> {
        match self.query(Query::Operation { id }).await? {
            QueryResult::Operation(value) if value.id == id => Ok(value),
            _ => Err(unexpected()),
        }
    }
    pub async fn cancel(&self, id: OperationId) -> Result<Cancellation> {
        match self.command(Command::CancelOperation { id }).await? {
            CommandResult::Cancellation(value) => Ok(value),
            _ => Err(unexpected()),
        }
    }
    pub async fn observation_start(&self) -> Result<ObservationCursor> {
        match self.query(Query::ObservationStart).await? {
            QueryResult::ObservationStart(value) if value.service_id == self.service_id() => {
                Ok(value)
            }
            _ => Err(unexpected()),
        }
    }
    pub async fn observations(
        &self,
        cursor: ObservationCursor,
        limit: usize,
    ) -> Result<ObservationPage> {
        match self.query(Query::Observations { cursor, limit }).await? {
            QueryResult::Observations(value) if value.next.service_id == self.service_id() => {
                Ok(value)
            }
            _ => Err(unexpected()),
        }
    }
}
/// Only the new selection needs an affirmative peer capability. In particular,
/// legacy Files/Catalog commands still reach their original host unchanged.
#[cfg(all(
    feature = "native",
    any(target_os = "linux", target_os = "macos", windows)
))]
fn check_quant_support(caps: &Capabilities, command: &Command) -> Result<()> {
    use super::adapter::{
        AcquisitionRequest::Quant,
        ManagementCommand::{PreviewPull, Pull},
    };
    use crate::runtime::text::ServiceError;
    let Command::Management { command } = command else {
        return Ok(());
    };
    if caps.acquisition_quant
        || !matches!(
            command,
            PreviewPull {
                request: Quant { .. },
                ..
            } | Pull {
                request: Quant { .. },
                ..
            }
        )
    {
        return Ok(());
    }
    let error = if !command.is_allowed(caps.grants) {
        ServiceError::new(
            403,
            "permission_denied",
            "the restricted Client does not grant this action",
        )
    } else if matches!(command, Pull { consent: false, .. }) {
        ServiceError::new(
            400,
            "invalid_management_request",
            "acquisition requires explicit consent",
        )
    } else {
        ServiceError::new(
            400,
            "acquisition_quant_unsupported",
            "Attached host did not advertise acquisition_quant",
        )
    };
    Err(caps.grants.error(error.into(), None).into())
}
fn unexpected() -> ControlError {
    ControlError::Native(ErrorInfo {
        status: 502,
        code: "control_result_mismatch".into(),
        message: "Native result does not match the control request".into(),
        operation: None,
        requested_bytes: None,
        available_bytes: None,
        private_detail: None,
    })
}
