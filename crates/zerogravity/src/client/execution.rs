//! Partial diagnostic preparation over original source, plan and CPU owners.
use super::Client;
use crate::{
    authoring::RevisionRef,
    runtime::text::ServiceError,
    service::{Operation, OperationKind, Result, RetainedValue},
};
use serde::{Deserialize, Serialize};
use std::{
    ops::{Range, RangeInclusive},
    sync::{Arc, atomic::Ordering},
};
use zerogravity_core::{
    provider::{ExecutionDescription, SelectedMode},
    semantic::BoundTextCall,
};
use zerogravity_cpu::region::{CpuRmsOutput, CpuRmsProvider, PreparedCpuRms};
use zerogravity_engine::executable::ExecutableBundle;

/// Exact live preparation. A reference alone grants no source or execution access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegionReference {
    pub service_id: u64,
    pub preparation_id: u64,
    pub revision: RevisionRef,
}

/// Partial preparation facts; no tensor values, source paths or complete route.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
                let cancelled =
                    || ServiceError::new(499, "cancelled", "region preparation was cancelled");
                if cancel.load(Ordering::Acquire) {
                    return Err(cancelled().into());
                }
                let (definition, region) = client.shared.authoring.mapping_region(revision)?;
                let provider = CpuRmsProvider;
                if definition.selected
                    != zerogravity_core::provider::RegionExecutionProvider::selected(&provider)
                {
                    return Err(ServiceError::new(
                        422,
                        "unsupported_mapping",
                        "mapping has no supported region provider",
                    )
                    .into());
                }
                let executable = futures_lite::future::block_on(
                    zerogravity_engine::prepare::prepare_region(region, &provider),
                )?;
                if cancel.load(Ordering::Acquire) {
                    return Err(cancelled().into());
                }
                let data = client
                    .shared
                    .authoring
                    .insert_prepared_mapping(revision, definition, executable)?;
                Ok(RegionHandle { client, data })
            },
            |handle| RetainedValue::Region(handle.data.snapshot.clone()),
        )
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
