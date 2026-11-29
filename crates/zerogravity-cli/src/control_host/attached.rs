//! Presentation over an existing authenticated Service; no local execution owner.
use super::{
    Selection,
    progress::{self, Observer, Stage},
    work::{
        self, ActionResult, Cancellation, Completed, Observation, Owner, Prompt, Request, Response,
    },
};
use std::{
    sync::{Mutex, atomic::Ordering},
    time::Duration,
};
use zerogravity::{
    Error,
    client::{
        ControlClient, ControlError, ModelReference, OperationId,
        adapter::{
            Command, CommandResult, ControlRunEvent, ManagementCommand, ManagementOutcome, Query,
            QueryResult, RunRequest, RunTarget, SettingsChange, TaskOperationState,
        },
    },
    runtime::text::ServiceError,
};

#[derive(Clone)]
pub(crate) struct Attached {
    pub client: ControlClient,
    pub handle: tokio::runtime::Handle,
}
fn failure(error: ControlError) -> ServiceError {
    match error {
        ControlError::Native(error) => {
            ServiceError::new(error.status, "native_control", String::from(error.message))
        }
        ControlError::Transport(_) => ServiceError::new(
            503,
            "native_transport",
            "Native exchange interrupted; command acceptance may be unknown. Refresh the original host before retrying.",
        ),
    }
}
impl Attached {
    pub fn block_on<T>(&self, future: impl std::future::Future<Output = T>) -> T {
        self.handle.block_on(future)
    }
    pub async fn management(&self, command: ManagementCommand) -> ActionResult<OperationId> {
        match self
            .client
            .command(Command::Management { command })
            .await
            .map_err(failure)?
        {
            CommandResult::Accepted(id) => Ok(id),
            _ => Err(Error::State("Unexpected management acceptance".into()).into()),
        }
    }
    pub async fn outcome(
        &self,
        id: OperationId,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        stop: Option<&std::sync::atomic::AtomicBool>,
    ) -> ActionResult<Option<ManagementOutcome>> {
        let mut cancelling = false;
        loop {
            if stop.is_some_and(|stop| stop.load(Ordering::Acquire)) {
                return Ok(None);
            }
            if !cancelling && cancel.is_some_and(|cancel| cancel.load(Ordering::Acquire)) {
                self.client.cancel(id).await.map_err(failure)?;
                cancelling = true;
            }
            match self.client.operation(id).await.map_err(failure)?.state {
                TaskOperationState::Queued | TaskOperationState::Running => {
                    tokio::time::sleep(Duration::from_millis(100)).await
                }
                TaskOperationState::ManagementSucceeded(value) => return Ok(Some(value)),
                TaskOperationState::Failed(error) => return Err(failure(error.into())),
                TaskOperationState::Expired { .. } => {
                    return Err(Error::State(
                        "Original host result expired; refresh before retrying".into(),
                    )
                    .into());
                }
                _ => return Err(Error::State("Unexpected management outcome".into()).into()),
            }
        }
    }
    async fn model(&self, owner: &Owner) -> ActionResult<ModelReference> {
        let mut after = None;
        loop {
            let QueryResult::Models(page) = self
                .client
                .query(Query::Models { after, limit: 64 })
                .await
                .map_err(failure)?
            else {
                return Err(Error::State("Unexpected model inventory".into()).into());
            };
            if let Some(reference) = page
                .models
                .into_iter()
                .flat_map(|model| model.references)
                .find(|reference| {
                    reference.alias == owner.alias
                        && reference.registration_id == owner.registration
                })
            {
                return Ok(reference);
            }
            match page.next {
                Some(next) if after.is_none_or(|old| next > old) => after = Some(next),
                _ => {
                    return Err(
                        Error::State("Selected registration is no longer ready".into()).into(),
                    );
                }
            }
        }
    }
    pub fn configured_load_available(&self) -> bool {
        self.client.grants().manage_models
            && self
                .client
                .remote_capabilities()
                .is_some_and(|capabilities| {
                    capabilities.configuration_available
                        && capabilities
                            .management_commands
                            .iter()
                            .any(|command| command == "load_configured")
                })
    }
    async fn invoke(
        &self,
        reference: ModelReference,
        prompt: Prompt,
        cancellation: &Cancellation,
        response: &Mutex<Response>,
        progress: &Observer,
    ) -> ActionResult<Completed> {
        progress::stage(progress, Stage::Generating);
        if reference.service_id() != self.client.service_id() {
            return Err(Error::State("Run reference belongs to another Service".into()).into());
        }
        let owner = Owner {
            alias: reference.alias.clone(),
            registration: reference.registration_id,
        };
        let capabilities = self.client.capabilities().await.map_err(failure)?;
        let QueryResult::ControlSnapshot(snapshot) = self
            .client
            .query(Query::ControlSnapshot {})
            .await
            .map_err(failure)?
        else {
            return Err(Error::State("Original control snapshot unavailable".into()).into());
        };
        let output_tokens = snapshot
            .runtime
            .scheduler
            .as_ref()
            .ok_or_else(|| Error::State("No ready text scheduler".into()))?
            .output_tokens;
        if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
            return Ok(Completed::Message(
                "Run skipped after cancellation request".into(),
            ));
        }
        let mut stream = self
            .client
            .run(RunRequest {
                target: RunTarget::Model { reference },
                input: prompt.text,
                chat: prompt.chat,
                max_tokens: capabilities.run_max_tokens.min(output_tokens),
                max_result_bytes: capabilities.run_max_result_bytes.min(1024 * 1024),
            })
            .await
            .map_err(failure)?;
        {
            let mut output = response
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            output.owner = Some(owner);
            output.revision = output.revision.wrapping_add(1);
        }
        loop {
            if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
                stream.close();
                return Ok(Completed::Message(
                    "Cancellation requested; original terminal outcome was not observed".into(),
                ));
            }
            tokio::select! {
                next = stream.next() => match next.map_err(failure)? {
                    Some(ControlRunEvent::Text(text)) => response.lock().unwrap_or_else(std::sync::PoisonError::into_inner).append(&text),
                    Some(ControlRunEvent::Done(result)) => {
                        let mut output = response.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        output.done(&result.text);
                        output.usage = Some(work::Usage { prompt_tokens: result.usage.prompt_tokens, completion_tokens: result.usage.completion_tokens, finish_reason: result.finish_reason });
                        return Ok(Completed::Message("Request completed".into()));
                    }
                    None => return Err(Error::State("Original run ended without an observed terminal outcome".into()).into()),
                },
                _ = async {
                    loop {
                        if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) { break; }
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                } => {
                    stream.close();
                    return Ok(Completed::Message("Cancellation requested; original terminal outcome was not observed".into()));
                },
            }
        }
    }
    pub(super) fn perform(
        &self,
        selection: &Selection,
        request: Request,
        cancellation: &Cancellation,
        Observation { response, progress }: Observation<'_>,
    ) -> ActionResult<Completed> {
        self.block_on(async {
            if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
                return Ok(Completed::Message("Stopped before request admission".into()));
            }
            match request {
                Request::Load {source,prompt,execution} => {
                    let grants = self.client.grants();
                    if execution != super::execution::Execution::default()
                        || !self.configured_load_available()
                        || (prompt.is_some() && !(grants.run && grants.private_details))
                    {
                        return Err(Error::Unsupported("Host-policy loading is unavailable to this request".into()).into());
                    }
                    progress::stage(progress, Stage::Loading);
                    let id = self.management(ManagementCommand::LoadConfigured {
                        source:(!source.trim().is_empty()).then_some(source),
                        require_single:prompt.is_some(),
                    }).await?;
                    let Some(outcome) = self.outcome(id, Some(cancellation.flag().as_ref()), Some(cancellation.observer_stop())).await? else {
                        return Ok(Completed::Message("Detached; accepted loading remains with the original Service".into()));
                    };
                    let ManagementOutcome::Models(mut models) = outcome else {
                        return Err(Error::State("Unexpected configured load outcome".into()).into());
                    };
                    let Some(prompt) = prompt else {
                        return Ok(Completed::Message("Model route set loaded with host policy".into()));
                    };
                    if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
                        return Ok(Completed::Message("Model route set loaded; run skipped after cancellation request".into()));
                    }
                    if models.len() != 1 {
                        return Err(Error::State("Original load did not identify exactly one run target".into()).into());
                    }
                    self.invoke(models.pop().expect("one exact load reference"),prompt,cancellation,response,progress).await
                }
                Request::Invoke { owner, prompt } => {
                    let reference = self.model(&owner).await?;
                    self.invoke(reference,prompt,cancellation,response,progress).await
                }
                Request::Unload(owner) => {
                    progress::stage(progress, Stage::Retiring);
                    let reference = self.model(&owner).await?;
                    if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
                        return Ok(Completed::Message("Stopped before request admission".into()));
                    }
                    let id = self.management(ManagementCommand::UnloadModel { reference }).await?;
                    match self.outcome(id, Some(cancellation.flag().as_ref()), Some(cancellation.observer_stop())).await? {
                        Some(ManagementOutcome::Done) => Ok(Completed::Message(format!("Registration {} retired", owner.registration))),
                        None => Ok(Completed::Message("Detached; accepted work remains with the original Service".into())),
                        _ => Err(Error::State("Unexpected unload outcome".into()).into()),
                    }
                }
                Request::AttachedSettings { observed, key, value } => {
                    let change = match value {
                        Some(yaml) => SettingsChange::Set { path: key, yaml },
                        None => SettingsChange::Unset { path: key },
                    };
                    let id = self.management(ManagementCommand::UpdateSettings { observed, change }).await?;
                    let outcome = self.outcome(id, Some(cancellation.flag().as_ref()), Some(cancellation.observer_stop())).await;
                    selection.configuration_changed();
                    match outcome? {
                        Some(ManagementOutcome::Settings { .. }) => Ok(Completed::Message("Updated host configuration for future actions".into())),
                        None => Ok(Completed::Message("Detached; accepted configuration work remains with the original Service".into())),
                        _ => Err(Error::State("Unexpected settings outcome".into()).into()),
                    }
                }
                _ => Err(Error::Unsupported("This action is unavailable through the attached Web view".into()).into()),
            }
        })
    }
}
