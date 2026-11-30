//! Exact model views and cold foreground runs over the original control client.
use super::{ControlClient, ControlRunHandle, ControlRunStream, Result, unexpected};
use crate::client::{
    ModelReference,
    adapter::{
        MAX_RUN_RESULT_BYTES, ModelView, Query, QueryResult, RunOutput, RunRequest, RunTarget,
    },
};
use std::{
    future::{Future, IntoFuture},
    pin::Pin,
};

/// An owned view of one exact registration, not a model admission or shutdown owner.
#[derive(Clone, Debug)]
pub struct ControlModelHandle {
    client: ControlClient,
    reference: ModelReference,
}

impl ControlClient {
    /// Validate the original exact reference with the Service's observe authority.
    /// No alias resolution, cached view or substitute registration is used.
    pub async fn model(&self, reference: ModelReference) -> Result<ControlModelHandle> {
        let model = ControlModelHandle {
            client: self.clone(),
            reference,
        };
        model.inspect().await?;
        Ok(model)
    }
}

impl ControlModelHandle {
    pub fn reference(&self) -> ModelReference {
        self.reference.clone()
    }

    /// Read a fresh view of this registration; the handle does not keep it alive.
    pub async fn inspect(&self) -> Result<ModelView> {
        match self
            .client
            .query(Query::Model {
                reference: self.reference(),
            })
            .await?
        {
            QueryResult::Model(view)
                if self.reference.service_id() == self.client.service_id()
                    && view.references.iter().all(|reference| {
                        reference.service_id() == self.client.service_id()
                            && reference.registration_id == self.reference.registration_id
                    })
                    && view.references.contains(&self.reference) =>
            {
                Ok(view)
            }
            _ => Err(unexpected()),
        }
    }

    /// Cold foreground inference. Execution still revalidates this exact reference.
    pub fn run(&self, input: impl Into<String>) -> ControlRunBuilder {
        ControlRunBuilder {
            client: self.client.clone(),
            request: RunRequest {
                target: RunTarget::Model {
                    reference: self.reference(),
                },
                input: input.into(),
                max_tokens: 256,
                chat: true,
                // The direct default is larger than the adapter's result ceiling.
                max_result_bytes: MAX_RUN_RESULT_BYTES,
            },
        }
    }
}

/// A cold, caller-owned foreground request; no operation or collector is created.
#[must_use = "run builders are cold until awaited, started or streamed"]
pub struct ControlRunBuilder {
    client: ControlClient,
    request: RunRequest,
}

impl ControlRunBuilder {
    pub fn chat(mut self, chat: bool) -> Self {
        self.request.chat = chat;
        self
    }

    pub fn max_tokens(mut self, max_tokens: usize) -> Self {
        self.request.max_tokens = max_tokens;
        self
    }

    /// Complete result budget; exceeding it returns an error without truncation.
    pub fn max_result_bytes(mut self, bytes: usize) -> Self {
        self.request.max_result_bytes = bytes;
        self
    }

    /// Start the original bounded collector without incremental text delivery.
    /// The returned foreground owner cancels on drop, rather than becoming a
    /// background operation, and collection proceeds without result polling.
    pub async fn start(self) -> Result<ControlRunHandle> {
        self.client.start_run(self.request).await
    }

    /// Submit once through the existing foreground path, without an observe query.
    pub async fn stream(self) -> Result<ControlRunStream> {
        self.client.run(self.request).await
    }
}

impl IntoFuture for ControlRunBuilder {
    type Output = Result<RunOutput>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(async move {
            let mut stream = self.stream().await?;
            stream.result().await
        })
    }
}
