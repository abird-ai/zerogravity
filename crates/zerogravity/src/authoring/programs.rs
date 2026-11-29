//! Native source-bound model imports and mapping recipes over original plans.
//! Imports retain authenticated owners; serialized references cannot import them.
use super::{
    Arc, DraftRef, Entry, MAX_EDITS, RECORD_BYTES, Records, Registry, Result, RevisionRef, Value,
    capacity, encoded_bytes, missing, refusal, require_records_open, wrong_kind,
};
use serde::{Deserialize, Serialize};
use std::{mem::size_of, ops::Range};
use zerogravity_artifacts::source_weights::VerifiedTensorSource;
use zerogravity_core::{
    model::ModelProgram,
    provider::{ProgramDescription, SelectedMode},
};

#[cfg(feature = "cpu")]
use zerogravity_core::model::ModelRegion;

pub(super) type ImportedModel = ModelProgram<VerifiedTensorSource>;
/// A cold choice scoped to an immutable original model recording.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MappingDefinition {
    pub model: RevisionRef,
    pub nodes: Range<usize>,
    pub selected: SelectedMode,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum MappingEdit {
    Replace(MappingDefinition),
}
/// Original program metadata and derived logical boundary counts, not executable handles.
#[derive(Clone, Debug, Serialize)]
pub struct MappingDescription {
    pub definition: MappingDefinition,
    pub program: ProgramDescription,
    pub input_count: usize,
    pub output_count: usize,
    pub state_input_count: usize,
    pub state_output_count: usize,
    pub observation_count: usize,
}
pub(super) struct MappingRecord {
    definition: MappingDefinition,
    program: Arc<ImportedModel>,
}
// Only native owner/control metadata is charged here. The original ForwardPlan
// is shared without cloning; its opaque allocations are not measured here.
// Source backing retains original admission. This is not a weight/RSS budget.
const MODEL_BYTES: usize = RECORD_BYTES + size_of::<ImportedModel>() + 2 * size_of::<usize>();
const MAPPING_BYTES: usize = MODEL_BYTES + size_of::<MappingRecord>() + 2 * size_of::<usize>();

impl Registry {
    pub(crate) fn import_model(&self, program: ImportedModel) -> Result<DraftRef> {
        validate_import(&program)?;
        let program = Arc::new(program);
        let mut records = self.lock();
        let id = self.insert(
            &mut records,
            Value::ModelDraft {
                version: 1,
                program: Arc::clone(&program),
            },
            MODEL_BYTES,
        )?;
        Ok(self.draft_ref(id, 1))
    }
    pub(crate) fn model_draft(&self, reference: DraftRef) -> Result<ProgramDescription> {
        self.scope(reference.service_id)?;
        let records = self.lock();
        let (_, program) = model_draft(&records, reference)?;
        Ok(ProgramDescription::recorded(program.program()))
    }
    pub(crate) fn model_revision(&self, reference: RevisionRef) -> Result<ProgramDescription> {
        self.scope(reference.service_id)?;
        let records = self.lock();
        Ok(ProgramDescription::recorded(
            model_revision(&records, reference)?.program(),
        ))
    }
    /// Retain the exact recording briefly; inspection runs outside the registry lock.
    pub(crate) fn snapshot_model(&self, reference: RevisionRef) -> Result<Arc<ImportedModel>> {
        self.scope(reference.service_id)?;
        let records = self.lock();
        Ok(Arc::clone(model_revision(&records, reference)?))
    }
    pub(crate) fn snapshot_mapping(
        &self,
        reference: RevisionRef,
    ) -> Result<(MappingDefinition, Arc<ImportedModel>)> {
        self.scope(reference.service_id)?;
        let records = self.lock();
        let mapping = mapping_revision(&records, reference)?;
        Ok((mapping.definition.clone(), Arc::clone(&mapping.program)))
    }
    pub(crate) fn replace_model(
        &self,
        reference: DraftRef,
        program: ImportedModel,
    ) -> Result<DraftRef> {
        self.scope(reference.service_id)?;
        validate_import(&program)?;
        let program = Arc::new(program);
        let mut records = self.lock();
        let (index, _) = model_draft(&records, reference)?;
        let version = next_version(reference)?;
        let old = self.replace_record(
            &mut records,
            index,
            Value::ModelDraft {
                version,
                program: Arc::clone(&program),
            },
            MODEL_BYTES,
        )?;
        drop(records);
        drop(old);
        Ok(self.draft_ref(reference.id, version))
    }
    pub(crate) fn freeze_model(&self, reference: DraftRef) -> Result<RevisionRef> {
        self.scope(reference.service_id)?;
        let mut records = self.lock();
        let (_, program) = model_draft(&records, reference)?;
        validate_import(program)?;
        let program = Arc::clone(program);
        let id = self.insert(&mut records, Value::ModelRevision(program), MODEL_BYTES)?;
        Ok(self.revision_ref(id))
    }
    pub(crate) fn derive_model(&self, reference: RevisionRef) -> Result<DraftRef> {
        self.scope(reference.service_id)?;
        let mut records = self.lock();
        let program = Arc::clone(model_revision(&records, reference)?);
        let id = self.insert(
            &mut records,
            Value::ModelDraft {
                version: 1,
                program,
            },
            MODEL_BYTES,
        )?;
        Ok(self.draft_ref(id, 1))
    }
    pub(crate) fn remove_model_draft(&self, reference: DraftRef) -> Result<()> {
        self.scope(reference.service_id)?;
        let mut records = self.lock();
        let (index, _) = model_draft(&records, reference)?;
        let removed = remove(&mut records, index);
        drop(records);
        drop(removed);
        Ok(())
    }
    pub(crate) fn remove_model_revision(&self, reference: RevisionRef) -> Result<()> {
        self.scope(reference.service_id)?;
        let mut records = self.lock();
        model_revision(&records, reference)?;
        let index = index(&records, reference.id)?;
        let removed = remove(&mut records, index);
        drop(records);
        drop(removed);
        Ok(())
    }
    pub(crate) fn model_revisions(&self) -> Result<Vec<RevisionRef>> {
        let records = self.lock();
        require_records_open(&records)?;
        let mut references: Vec<_> = records
            .entries
            .iter()
            .filter(|entry| matches!(&entry.value, Value::ModelRevision(_)))
            .map(|entry| self.revision_ref(entry.id))
            .collect();
        references.sort_unstable_by_key(|reference| reference.id);
        Ok(references)
    }
    pub(crate) fn create_mapping(&self, definition: MappingDefinition) -> Result<DraftRef> {
        self.scope(definition.model.service_id)?;
        let mut records = self.lock();
        let program = Arc::clone(model_revision(&records, definition.model)?);
        let mapping = self.check_mapping(definition, program)?;
        let id = self.insert(
            &mut records,
            Value::MappingDraft {
                version: 1,
                mapping: Arc::new(mapping),
            },
            MAPPING_BYTES,
        )?;
        Ok(self.draft_ref(id, 1))
    }
    pub(crate) fn mapping_draft(&self, reference: DraftRef) -> Result<MappingDescription> {
        self.scope(reference.service_id)?;
        let records = self.lock();
        describe(mapping_draft(&records, reference)?.1)
    }
    pub(crate) fn mapping_revision(&self, reference: RevisionRef) -> Result<MappingDescription> {
        self.scope(reference.service_id)?;
        let records = self.lock();
        describe(mapping_revision(&records, reference)?)
    }
    pub(crate) fn edit_mapping(
        &self,
        reference: DraftRef,
        edits: Vec<MappingEdit>,
    ) -> Result<DraftRef> {
        self.scope(reference.service_id)?;
        if edits.is_empty() || edits.len() > MAX_EDITS {
            return Err(refusal(
                400,
                "invalid_mapping_edit_batch",
                "mapping edits require 1..=64 typed replacements",
            ));
        }
        encoded_bytes(&edits, self.limits.max_bytes)?;
        let mut records = self.lock();
        let (index, original) = mapping_draft(&records, reference)?;
        let mut definition = original.definition.clone();
        for MappingEdit::Replace(next) in edits {
            self.scope(next.model.service_id)?;
            definition = next;
        }
        self.scope(definition.model.service_id)?;
        let program = if definition.model == original.definition.model {
            Arc::clone(&original.program)
        } else {
            Arc::clone(model_revision(&records, definition.model)?)
        };
        let mapping = self.check_mapping(definition, program)?;
        let version = next_version(reference)?;
        let old = self.replace_record(
            &mut records,
            index,
            Value::MappingDraft {
                version,
                mapping: Arc::new(mapping),
            },
            MAPPING_BYTES,
        )?;
        drop(records);
        drop(old);
        Ok(self.draft_ref(reference.id, version))
    }
    pub(crate) fn freeze_mapping(&self, reference: DraftRef) -> Result<RevisionRef> {
        self.scope(reference.service_id)?;
        let mut records = self.lock();
        let (_, mapping) = mapping_draft(&records, reference)?;
        describe(mapping)?;
        let mapping = Arc::clone(mapping);
        let id = self.insert(&mut records, Value::MappingRevision(mapping), MAPPING_BYTES)?;
        Ok(self.revision_ref(id))
    }
    pub(crate) fn derive_mapping(&self, reference: RevisionRef) -> Result<DraftRef> {
        self.scope(reference.service_id)?;
        let mut records = self.lock();
        let mapping = Arc::clone(mapping_revision(&records, reference)?);
        let id = self.insert(
            &mut records,
            Value::MappingDraft {
                version: 1,
                mapping,
            },
            MAPPING_BYTES,
        )?;
        Ok(self.draft_ref(id, 1))
    }
    pub(crate) fn remove_mapping_draft(&self, reference: DraftRef) -> Result<()> {
        self.scope(reference.service_id)?;
        let mut records = self.lock();
        let (index, _) = mapping_draft(&records, reference)?;
        let removed = remove(&mut records, index);
        drop(records);
        drop(removed);
        Ok(())
    }
    pub(crate) fn remove_mapping_revision(&self, reference: RevisionRef) -> Result<()> {
        self.scope(reference.service_id)?;
        let mut records = self.lock();
        mapping_revision(&records, reference)?;
        let index = index(&records, reference.id)?;
        let removed = remove(&mut records, index);
        drop(records);
        drop(removed);
        Ok(())
    }
    pub(crate) fn mapping_revisions(&self) -> Result<Vec<RevisionRef>> {
        let records = self.lock();
        require_records_open(&records)?;
        let mut references: Vec<_> = records
            .entries
            .iter()
            .filter(|entry| matches!(&entry.value, Value::MappingRevision(_)))
            .map(|entry| self.revision_ref(entry.id))
            .collect();
        references.sort_unstable_by_key(|reference| reference.id);
        Ok(references)
    }
    #[cfg(feature = "cpu")]
    pub(crate) fn mapping_region(
        &self,
        reference: RevisionRef,
    ) -> Result<(MappingDefinition, ModelRegion<VerifiedTensorSource>)> {
        self.scope(reference.service_id)?;
        let records = self.lock();
        let mapping = mapping_revision(&records, reference)?;
        Ok((
            mapping.definition.clone(),
            mapping
                .program
                .closed_region(mapping.definition.nodes.clone())?,
        ))
    }
    fn check_mapping(
        &self,
        definition: MappingDefinition,
        program: Arc<ImportedModel>,
    ) -> Result<MappingRecord> {
        self.scope(definition.model.service_id)?;
        program.closed_region(definition.nodes.clone())?;
        Ok(MappingRecord {
            definition,
            program,
        })
    }
    fn replace_record(
        &self,
        records: &mut Records,
        index: usize,
        value: Value,
        bytes: usize,
    ) -> Result<Value> {
        let total = (records.bytes - records.entries[index].bytes)
            .checked_add(bytes)
            .filter(|total| *total <= self.limits.max_bytes)
            .ok_or_else(capacity)?;
        let old = std::mem::replace(&mut records.entries[index].value, value);
        records.entries[index].bytes = bytes;
        records.bytes = total;
        Ok(old)
    }
    fn draft_ref(&self, id: u64, version: u64) -> DraftRef {
        DraftRef {
            service_id: self.service_id,
            id,
            version,
        }
    }
    fn revision_ref(&self, id: u64) -> RevisionRef {
        RevisionRef {
            service_id: self.service_id,
            id,
        }
    }
}
fn validate_import(program: &ImportedModel) -> Result<()> {
    if !program.source().source_identity().is_bound()
        || program.program().source() != program.source().source_identity()
        || program.program().prefix_capacity() == 0
        || program.program().is_operator_slice()
    {
        return Err(refusal(
            400,
            "invalid_model_import",
            "model import requires its original whole source-bound program",
        ));
    }
    Ok(())
}
fn describe(mapping: &MappingRecord) -> Result<MappingDescription> {
    let region = mapping
        .program
        .closed_region(mapping.definition.nodes.clone())?;
    let boundary = region.region();
    Ok(MappingDescription {
        definition: mapping.definition.clone(),
        program: ProgramDescription::recorded(mapping.program.program()),
        input_count: boundary.inputs().len(),
        output_count: boundary.outputs().len(),
        state_input_count: boundary.state_inputs().len(),
        state_output_count: boundary.state_outputs().len(),
        observation_count: boundary.observation_ports().len(),
    })
}
fn index(records: &Records, id: u64) -> Result<usize> {
    require_records_open(records)?;
    records
        .entries
        .iter()
        .position(|entry| entry.id == id)
        .ok_or_else(|| missing(records, id))
}
fn next_version(reference: DraftRef) -> Result<u64> {
    reference
        .version
        .checked_add(1)
        .ok_or_else(|| refusal(409, "draft_version_exhausted", "draft version exhausted"))
}
fn stale() -> crate::control::ControlError {
    refusal(
        409,
        "stale_draft_version",
        "draft version differs from the exact supplied reference",
    )
}
fn model_draft(records: &Records, reference: DraftRef) -> Result<(usize, &Arc<ImportedModel>)> {
    let index = index(records, reference.id)?;
    match &records.entries[index].value {
        Value::ModelDraft { version, program } if *version == reference.version => {
            Ok((index, program))
        }
        Value::ModelDraft { .. } => Err(stale()),
        _ => Err(wrong_kind()),
    }
}
fn model_revision(records: &Records, reference: RevisionRef) -> Result<&Arc<ImportedModel>> {
    match &records.entries[index(records, reference.id)?].value {
        Value::ModelRevision(program) => Ok(program),
        _ => Err(wrong_kind()),
    }
}
fn mapping_draft(records: &Records, reference: DraftRef) -> Result<(usize, &Arc<MappingRecord>)> {
    let index = index(records, reference.id)?;
    match &records.entries[index].value {
        Value::MappingDraft { version, mapping } if *version == reference.version => {
            Ok((index, mapping))
        }
        Value::MappingDraft { .. } => Err(stale()),
        _ => Err(wrong_kind()),
    }
}
fn mapping_revision(records: &Records, reference: RevisionRef) -> Result<&Arc<MappingRecord>> {
    match &records.entries[index(records, reference.id)?].value {
        Value::MappingRevision(mapping) => Ok(mapping),
        _ => Err(wrong_kind()),
    }
}
fn remove(records: &mut Records, index: usize) -> Entry {
    let removed = records.entries.swap_remove(index);
    records.bytes -= removed.bytes;
    removed
}

#[cfg(feature = "cpu")]
impl Registry {
    pub(crate) fn insert_prepared_mapping(
        &self,
        revision: RevisionRef,
        definition: MappingDefinition,
        executable: zerogravity_engine::executable::ExecutableBundle<
            zerogravity_cpu::region::PreparedCpuRms,
        >,
    ) -> Result<Arc<crate::client::execution::PreparedMapping>> {
        use crate::client::execution::{PreparedMapping, RegionReference, RegionSnapshot};
        self.scope(revision.service_id)?;
        self.scope(definition.model.service_id)?;
        let contract = executable.prepared().contract();
        if contract.model().region().range() != definition.nodes
            || contract.selected() != definition.selected
        {
            return Err(refusal(
                409,
                "mapping_preparation_mismatch",
                "prepared region differs from its exact mapping",
            ));
        }
        let width = contract
            .model()
            .region()
            .inputs()
            .first()
            .ok_or_else(|| {
                refusal(
                    409,
                    "mapping_preparation_mismatch",
                    "prepared region has no input",
                )
            })?
            .width;
        let supported_rows = contract.supported_rows();
        let (max_host_output_bytes, max_host_scratch_bytes) =
            executable.prepared().max_host_buffer_bytes()?;
        let mut records = self.lock();
        let id = records.issued.checked_add(1).ok_or_else(|| {
            refusal(
                500,
                "authoring_id_exhausted",
                "authoring sequence exhausted",
            )
        })?;
        let snapshot = RegionSnapshot {
            reference: RegionReference {
                service_id: self.service_id,
                preparation_id: id,
                revision,
            },
            model: definition.model,
            nodes: definition.nodes,
            selected: definition.selected,
            width,
            supported_rows,
            max_host_output_bytes,
            max_host_scratch_bytes,
        };
        let value = Arc::new(PreparedMapping {
            snapshot,
            executable,
        });
        // Opaque executable/source storage remains charged by its original owner.
        let bytes = RECORD_BYTES + size_of::<PreparedMapping>() + 2 * size_of::<usize>();
        let inserted = self.insert(
            &mut records,
            Value::PreparedMapping(Arc::clone(&value)),
            bytes,
        );
        drop(records);
        inserted?;
        Ok(value)
    }
    pub(crate) fn prepared_mappings(
        &self,
    ) -> Result<Vec<crate::client::execution::RegionSnapshot>> {
        let records = self.lock();
        require_records_open(&records)?;
        let mut snapshots: Vec<_> = records
            .entries
            .iter()
            .filter_map(|entry| match &entry.value {
                Value::PreparedMapping(value) => Some(value.snapshot.clone()),
                _ => None,
            })
            .collect();
        snapshots.sort_unstable_by_key(|snapshot| snapshot.reference.preparation_id);
        Ok(snapshots)
    }
    pub(crate) fn prepared_mapping(
        &self,
        reference: crate::client::execution::RegionReference,
    ) -> Result<Arc<crate::client::execution::PreparedMapping>> {
        self.scope(reference.service_id)?;
        let records = self.lock();
        match &records.entries[index(&records, reference.preparation_id)?].value {
            Value::PreparedMapping(value) if value.snapshot.reference == reference => {
                Ok(Arc::clone(value))
            }
            _ => Err(wrong_kind()),
        }
    }
    pub(crate) fn remove_prepared_mapping(
        &self,
        reference: crate::client::execution::RegionReference,
    ) -> Result<()> {
        self.scope(reference.service_id)?;
        let mut records = self.lock();
        let index = index(&records, reference.preparation_id)?;
        if !matches!(&records.entries[index].value, Value::PreparedMapping(value) if value.snapshot.reference == reference)
        {
            return Err(wrong_kind());
        }
        let removed = remove(&mut records, index);
        drop(records);
        drop(removed);
        Ok(())
    }
}
