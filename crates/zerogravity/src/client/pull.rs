use super::*;
use crate::loading::pull::{AcquiredSource, PullRequest};

pub enum PullInput {
    Request(Box<PullRequest>),
    Catalog(String),
}
impl From<PullRequest> for PullInput {
    fn from(request: PullRequest) -> Self {
        Self::Request(Box::new(request))
    }
}
impl From<String> for PullInput {
    fn from(target: String) -> Self {
        Self::Catalog(target)
    }
}
impl From<&str> for PullInput {
    fn from(target: &str) -> Self {
        Self::Catalog(target.into())
    }
}
#[must_use = "pull builders are cold until awaited or started"]
pub struct PullBuilder {
    pub(super) client: Client,
    pub(super) input: Option<PullInput>,
    pub(super) pending: Option<Operation<AcquiredSource>>,
}
impl PullBuilder {
    pub fn start(mut self) -> Operation<AcquiredSource> {
        let input = self.input.take().expect("pull builder consumed once");
        self.client.shared.submit_recorded(
            OperationKind::Pull,
            move |runtime, cancel| {
                let request = match input {
                    PullInput::Request(request) => *request,
                    PullInput::Catalog(target) => PullRequest::catalog(target)?,
                };
                Ok(request.execute(runtime, cancel)?)
            },
            |source| RetainedValue::Pulled(Arc::new(source.clone())),
        )
    }
    pub fn wait(self) -> Result<AcquiredSource> {
        self.start().wait()
    }
}
impl Future for PullBuilder {
    type Output = Result<AcquiredSource>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if self.pending.is_none() {
            let builder = PullBuilder {
                client: self.client.clone(),
                input: self.input.take(),
                pending: None,
            };
            self.pending = Some(builder.start());
        }
        Pin::new(self.pending.as_mut().expect("pull operation")).poll(cx)
    }
}
