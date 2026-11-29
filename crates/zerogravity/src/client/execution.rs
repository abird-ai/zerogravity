//! Partial diagnostic preparation over original source, plan and CPU owners.
use super::Client;
use crate::{
    authoring::{MappingDefinition, MappingRecipe, ModelRecipe, RevisionRef},
    runtime::text::ServiceError,
    service::{
        Operation, OperationKind, PreparationFailure, PreparationRef, PreparationSnapshot,
        PreparationState, PreparationStatus, Result, RetainedValue,
    },
};
use serde::{Deserialize, Serialize};
use std::{
    ops::{Range, RangeInclusive},
    sync::{Arc, atomic::Ordering},
};
use zerogravity_artifacts::source_weights::VerifiedTensorSource;
use zerogravity_core::{
    model::ModelRegion,
    provider::{ExecutionDescription, SelectedMode},
    semantic::BoundTextCall,
};
use zerogravity_cpu::region::{CpuRmsOutput, CpuRmsProvider, PreparedCpuRms};
use zerogravity_engine::executable::ExecutableBundle;

/// Exact live preparation. A reference alone grants no source or execution access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RegionReference {
    pub service_id: u64,
    pub preparation_id: u64,
    pub revision: RevisionRef,
}

/// Partial preparation facts; no tensor values, source paths or complete route.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RegionSnapshot {
    pub reference: RegionReference,
    pub model: RevisionRef,
    pub nodes: Range<usize>,
    pub selected: SelectedMode,
    pub width: usize,
    pub supported_rows: RangeInclusive<usize>,
    /// Conservative per-execution host admission bounds, not resident allocations.
    pub max_host_output_bytes: usize,
    pub max_host_scratch_bytes: usize,
}

pub(crate) struct PreparedMapping {
    pub(crate) snapshot: RegionSnapshot,
    pub(crate) executable: ExecutableBundle<PreparedCpuRms>,
}

/// Retains the exact prepared partial region. Cannot activate an inference route.
#[derive(Clone)]
pub struct RegionHandle {
    client: Client,
    data: Arc<PreparedMapping>,
}
impl RegionHandle {
    pub fn reference(&self) -> RegionReference {
        self.data.snapshot.reference
    }
    pub fn snapshot(&self) -> Result<RegionSnapshot> {
        self.client.shared.require_open()?;
        Ok(self.data.snapshot.clone())
    }
    /// Actual original physical port and numerical contracts.
    pub fn inspect(&self) -> Result<ExecutionDescription> {
        self.client.shared.require_open()?;
        Ok(self.data.executable.prepared().contract().description())
    }
    /// Original per-execution host admission bounds for an active row count.
    pub fn host_buffer_bytes(&self, rows: usize) -> Result<(usize, usize)> {
        self.client.shared.require_open()?;
        Ok(self.data.executable.prepared().host_buffer_bytes(rows)?)
    }
    /// Native diagnostic execution with an original bound invocation and dense
    /// input. Output retains its original physical charge until its last owner.
    pub fn execute(&self, call: BoundTextCall<'_>, input: &[f32]) -> Result<CpuRmsOutput> {
        self.client.shared.require_open()?;
        Ok(self.data.executable.prepared().execute(call, input)?)
    }
}

impl Client {
    /// Prepare an exact frozen mapping on the existing management worker.
    /// Cancellation never races submitted preparation or its retirement.
    pub fn prepare_mapping(&self, revision: RevisionRef) -> Operation<RegionHandle> {
        let client = self.clone();
        self.shared.submit_recorded(
            OperationKind::PrepareMapping,
            move |_runtime, cancel| {
                if cancel.load(Ordering::Acquire) {
                    return Err(ServiceError::new(
                        499,
                        "cancelled",
                        "region preparation was cancelled",
                    )
                    .into());
                }
                let (definition, region) = client.shared.authoring.mapping_region(revision)?;
                prepare_mapping_owned(client, revision, definition, region, cancel)
            },
            |handle| RetainedValue::Region(handle.data.snapshot.clone()),
        )
    }

    /// Durable acceptance precedes original CPU preparation. One key names one
    /// attempt; replay never recreates a preparation or releases physical credit.
    pub fn prepare_mapping_keyed(
        &self,
        key: &str,
        revision: RevisionRef,
    ) -> Result<PreparationSnapshot> {
        self.prepare_mapping_keyed_in("service", key, revision)
    }
    pub fn prepare_mapping_keyed_in(
        &self,
        scope: &str,
        key: &str,
        revision: RevisionRef,
    ) -> Result<PreparationSnapshot> {
        let store = self.preparation_store()?;
        let (record, pending) = store.accept_preparation(scope, key, revision, || {
            let (definition, program) = self.shared.authoring.snapshot_mapping(revision)?;
            require_cpu_mapping(&definition)?;
            let recipe = MappingRecipe {
                model: ModelRecipe::from_program(&program)?,
                nodes: definition.nodes.clone(),
                selected: definition.selected,
            };
            let region = program.closed_region(definition.nodes.clone())?;
            let reservation = self
                .shared
                .reserve_recorded(OperationKind::PrepareMapping)?;
            Ok((reservation.id(), recipe, (reservation, definition, region)))
        })?;
        if let Some((reservation, definition, region)) = pending {
            let client = self.clone();
            let reference = record.reference;
            let operation = record.operation;
            let dispatched = reservation.submit(move |_runtime, cancel| {
                let store = client.shared.recipes.as_ref().expect("accepted durable store");
                if !store.start_preparation(reference, operation)? {
                    return Err(ServiceError::new(409, "preparation_interrupted", "preparation was interrupted before dispatch").into());
                }
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    prepare_mapping_owned(client.clone(), revision, definition, region, cancel)
                }));
                let (result, failure) = match result {
                    Ok(result) => {
                        let cancelled = result.as_ref().err().is_some_and(|error| matches!(error.original(), crate::control::ControlError::Service(error) if error.status == 499));
                        let failure = if cancelled { PreparationFailure::Cancelled } else { PreparationFailure::PreparationFailed };
                        (result, failure)
                    }
                    Err(_) => (Err(ServiceError::new(500, "preparation_panicked", "native preparation panicked").into()), PreparationFailure::Panicked),
                };
                let terminal = match &result {
                    Ok(handle) => PreparationState::Succeeded(handle.data.snapshot.clone()),
                    Err(_) => PreparationState::Failed(failure),
                };
                // A failed terminal publication leaves Started uncertain. Never
                // rewrite successful native work as a durable failure.
                if let Err(publication) = store.finish_preparation(reference, operation, terminal) {
                    if result.is_ok() {
                        return Err(publication);
                    }
                    log_preparation_publication_failure(&client, operation, &publication);
                }
                result
            }, |handle| RetainedValue::Region(handle.data.snapshot.clone()));
            match dispatched {
                Ok(observer) => drop(observer),
                Err(error) => {
                    if let Err(publication) = store.finish_preparation(
                        reference,
                        operation,
                        PreparationState::Failed(PreparationFailure::ManagementUnavailable),
                    ) {
                        log_preparation_publication_failure(self, operation, &publication);
                    }
                    return Err(error);
                }
            }
        }
        self.preparation(record.reference)
    }
    /// Bounded durable attempt inventory in acceptance order, including historical
    /// outcomes and uncertain work. Listing never recreates live owners.
    pub fn preparations(&self) -> Result<Vec<PreparationSnapshot>> {
        Ok(self
            .preparation_store()?
            .preparations()?
            .into_iter()
            .map(|record| self.preparation_snapshot(record))
            .collect())
    }
    pub fn preparation(&self, reference: PreparationRef) -> Result<PreparationSnapshot> {
        let record = self.preparation_store()?.preparation_get(reference)?;
        Ok(self.preparation_snapshot(record))
    }
    pub fn preparation_command(&self, key: &str) -> Result<PreparationSnapshot> {
        self.preparation_command_in("service", key)
    }
    pub fn preparation_command_in(&self, scope: &str, key: &str) -> Result<PreparationSnapshot> {
        let record = self.preparation_store()?.preparation_lookup(scope, key)?;
        Ok(self.preparation_snapshot(record))
    }
    /// Atomically interrupt only an unstarted attempt. Started work stays
    /// uncertain until its original owner records the actual outcome.
    pub fn reconcile_preparation(&self, reference: PreparationRef) -> Result<PreparationSnapshot> {
        let record = self.preparation_store()?.interrupt_preparation(reference)?;
        Ok(self.preparation_snapshot(record))
    }
    fn preparation_store(&self) -> Result<&crate::authoring::RecipeStore> {
        self.shared.require_open()?;
        self.shared.recipes.as_ref().ok_or_else(|| {
            ServiceError::new(
                503,
                "recipe_store_unconfigured",
                "no durable recipe store is configured",
            )
            .into()
        })
    }
    fn preparation_snapshot(
        &self,
        record: crate::service::preparations::PreparationRecord,
    ) -> PreparationSnapshot {
        let current = record.operation.service_id() == self.shared.id;
        let live = current
            .then(|| self.shared.operations.get(record.operation).ok())
            .flatten();
        let active = live.as_ref().is_some_and(|operation| {
            matches!(
                operation.state,
                crate::service::OperationState::Queued | crate::service::OperationState::Running
            )
        });
        let current_operation = live.map(|_| record.operation);
        let current_region = match &record.state {
            PreparationState::Succeeded(region) if current => self
                .shared
                .authoring
                .prepared_mapping(region.reference)
                .ok()
                .map(|_| region.reference),
            _ => None,
        };
        let state = match record.state {
            PreparationState::Accepted if active => PreparationStatus::Accepted,
            PreparationState::Started if active => PreparationStatus::Started,
            PreparationState::Accepted | PreparationState::Started => {
                PreparationStatus::CompletionUnknown
            }
            PreparationState::Succeeded(region) => PreparationStatus::Succeeded(region),
            PreparationState::Failed(failure) => PreparationStatus::Failed(failure),
            PreparationState::Interrupted => PreparationStatus::Interrupted,
        };
        PreparationSnapshot {
            reference: record.reference,
            state,
            current_operation,
            current_region,
        }
    }

    /// Bounded retained preparations, including after their operation results expire.
    pub fn regions(&self) -> Result<Vec<RegionSnapshot>> {
        self.shared.require_open()?;
        self.shared.authoring.prepared_mappings()
    }

    /// Recover the retained original preparation without reloading or remapping.
    pub fn region(&self, reference: RegionReference) -> Result<RegionHandle> {
        self.shared.require_open()?;
        let data = self.shared.authoring.prepared_mapping(reference)?;
        Ok(RegionHandle {
            client: self.clone(),
            data,
        })
    }

    /// Release Service retention. Existing native handles keep their exact owner.
    pub fn forget_region(&self, reference: RegionReference) -> Result<()> {
        self.shared.require_open()?;
        self.shared.authoring.remove_prepared_mapping(reference)
    }
}

fn require_cpu_mapping(definition: &MappingDefinition) -> Result<()> {
    if definition.selected
        != zerogravity_core::provider::RegionExecutionProvider::selected(&CpuRmsProvider)
    {
        return Err(ServiceError::new(
            422,
            "unsupported_mapping",
            "mapping has no supported CPU region provider",
        )
        .into());
    }
    Ok(())
}
fn prepare_mapping_owned(
    client: Client,
    revision: RevisionRef,
    definition: MappingDefinition,
    region: ModelRegion<VerifiedTensorSource>,
    cancel: &Arc<std::sync::atomic::AtomicBool>,
) -> Result<RegionHandle> {
    let cancelled = || ServiceError::new(499, "cancelled", "region preparation was cancelled");
    if cancel.load(Ordering::Acquire) {
        return Err(cancelled().into());
    }
    require_cpu_mapping(&definition)?;
    let executable = futures_lite::future::block_on(zerogravity_engine::prepare::prepare_region(
        region,
        &CpuRmsProvider,
    ))?;
    if cancel.load(Ordering::Acquire) {
        return Err(cancelled().into());
    }
    let data = client
        .shared
        .authoring
        .insert_prepared_mapping(revision, definition, executable)?;
    Ok(RegionHandle { client, data })
}

fn log_preparation_publication_failure(
    client: &Client,
    operation: crate::service::OperationId,
    error: &crate::control::ControlError,
) {
    use crate::operational::{Component, Entry, Level};
    let details = match error.original() {
        crate::control::ControlError::Core(error) => {
            crate::runtime::text::FailureDetails::core(error)
        }
        crate::control::ControlError::Service(error) => error.details(),
        crate::control::ControlError::Shared(_) => unreachable!(),
    };
    let mut entry = Entry::new(
        Level::Error,
        Component::Control,
        format!(
            "service {} operation {}",
            operation.service_id(),
            operation.sequence()
        ),
        "durable preparation outcome publication failed",
    );
    entry.details = Some(details);
    client.shared.operational.append(entry);
}
