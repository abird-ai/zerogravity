use super::*;
use crate::loading::pull::{AcquiredSource, PullPreview, PullRequest};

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

impl Client {
    pub fn preview_pull(&self, request: PullRequest) -> Operation<Arc<PullPreview>> {
        self.shared.submit_recorded(
            OperationKind::PullPreview,
            move |runtime, cancel| Ok(Arc::new(request.preview(runtime, cancel)?)),
            |preview| RetainedValue::PullPreview(Arc::clone(preview)),
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn offline_preview_retains_owned_metadata_after_result_observation_and_shutdown() {
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let mut request = PullRequest::from(crate::acquisition::PullRequest {
            provider: crate::acquisition::Provider::HuggingFace,
            repository: "org/model".into(),
            revision: "a".repeat(40),
            selection: crate::acquisition::Selection::Files {
                paths: vec!["model.gguf".into()],
                subfolder: None,
            },
        });
        request.offline = true;
        let operation = client.preview_pull(request);
        let id = operation.id().unwrap();
        assert!(matches!(
            operation.wait().unwrap().as_ref(),
            PullPreview::UnresolvedOffline
        ));
        service.shutdown_blocking().unwrap();
        let snapshot = client.operations().get(id).unwrap();
        let crate::service::OperationState::Completed(result) = snapshot.state else {
            panic!("preview not completed")
        };
        assert!(
            matches!(result.as_ref(), Ok(RetainedValue::PullPreview(preview)) if matches!(preview.as_ref(), PullPreview::UnresolvedOffline))
        );
        assert!(client.runtime().control().download().is_none());
    }
}
