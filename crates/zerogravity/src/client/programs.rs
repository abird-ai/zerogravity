//! Native model imports and typed mapping recipes over the shared authoring registry.
use super::{
    Client,
    inspection::{self, ProgramPage, ProgramQuery, ProgramRegionInspection},
};
use crate::{
    authoring::{DraftRef, MappingDefinition, MappingDescription, MappingEdit, RevisionRef},
    service::Result,
};
use std::ops::Range;
use zerogravity_artifacts::source_weights::VerifiedTensorSource;
use zerogravity_core::{model::ModelProgram, provider::ProgramDescription};

/// Trusted native import is required; serialized IDs never mint source access.
pub struct ModelDrafts<'a> {
    client: &'a Client,
}
pub struct MappingDrafts<'a> {
    client: &'a Client,
}
impl Client {
    pub fn model_drafts(&self) -> ModelDrafts<'_> {
        ModelDrafts { client: self }
    }
    pub fn mapping_drafts(&self) -> MappingDrafts<'_> {
        MappingDrafts { client: self }
    }
}
impl ModelDrafts<'_> {
    /// Import an authenticated family-produced original recording. No source I/O
    /// or mathematical reconstruction occurs in this authoring operation.
    pub fn import(&self, program: ModelProgram<VerifiedTensorSource>) -> Result<DraftRef> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.import_model(program)
    }
    pub fn create(&self, program: ModelProgram<VerifiedTensorSource>) -> Result<DraftRef> {
        self.import(program)
    }
    pub fn get(&self, reference: DraftRef) -> Result<ProgramDescription> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.model_draft(reference)
    }
    pub fn validate(&self, reference: DraftRef) -> Result<ProgramDescription> {
        self.get(reference)
    }
    pub fn revision(&self, reference: RevisionRef) -> Result<ProgramDescription> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.model_revision(reference)
    }
    /// Read a bounded page of original semantic nodes from this exact revision.
    pub fn inspect(&self, reference: RevisionRef, query: ProgramQuery) -> Result<ProgramPage> {
        self.client.shared.require_open()?;
        query.validate()?;
        let program = self.client.shared.authoring.snapshot_model(reference)?;
        inspection::inspect_program(reference, program.program(), query)
    }
    /// Derive the original closed boundary, then return a bounded port page.
    /// Validation scans the original plan; this performs no parameter I/O or preparation.
    pub fn inspect_region(
        &self,
        reference: RevisionRef,
        nodes: Range<usize>,
        query: ProgramQuery,
    ) -> Result<ProgramRegionInspection> {
        self.client.shared.require_open()?;
        query.validate()?;
        let program = self.client.shared.authoring.snapshot_model(reference)?;
        let region = program.closed_region(nodes)?;
        inspection::inspect_region(reference, reference, region.region(), query)
    }
    pub fn replace(
        &self,
        reference: DraftRef,
        program: ModelProgram<VerifiedTensorSource>,
    ) -> Result<DraftRef> {
        self.client.shared.require_open()?;
        self.client
            .shared
            .authoring
            .replace_model(reference, program)
    }
    pub fn freeze(&self, reference: DraftRef) -> Result<RevisionRef> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.freeze_model(reference)
    }
    pub fn derive(&self, reference: RevisionRef) -> Result<DraftRef> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.derive_model(reference)
    }
    pub fn remove(&self, reference: DraftRef) -> Result<()> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.remove_model_draft(reference)
    }
    pub fn remove_revision(&self, reference: RevisionRef) -> Result<()> {
        self.client.shared.require_open()?;
        self.client
            .shared
            .authoring
            .remove_model_revision(reference)
    }
    pub fn list(&self) -> Result<Vec<RevisionRef>> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.model_revisions()
    }
}
impl MappingDrafts<'_> {
    pub fn create(&self, definition: MappingDefinition) -> Result<DraftRef> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.create_mapping(definition)
    }
    pub fn get(&self, reference: DraftRef) -> Result<MappingDescription> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.mapping_draft(reference)
    }
    pub fn validate(&self, reference: DraftRef) -> Result<MappingDescription> {
        self.get(reference)
    }
    pub fn revision(&self, reference: RevisionRef) -> Result<MappingDescription> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.mapping_revision(reference)
    }
    /// Inspect the exact retained boundary, including after its model record is removed.
    pub fn inspect(
        &self,
        reference: RevisionRef,
        query: ProgramQuery,
    ) -> Result<ProgramRegionInspection> {
        self.client.shared.require_open()?;
        query.validate()?;
        let (definition, program) = self.client.shared.authoring.snapshot_mapping(reference)?;
        let region = program.closed_region(definition.nodes)?;
        inspection::inspect_region(reference, definition.model, region.region(), query)
    }
    pub fn edit(&self, reference: DraftRef, edits: Vec<MappingEdit>) -> Result<DraftRef> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.edit_mapping(reference, edits)
    }
    pub fn freeze(&self, reference: DraftRef) -> Result<RevisionRef> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.freeze_mapping(reference)
    }
    pub fn derive(&self, reference: RevisionRef) -> Result<DraftRef> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.derive_mapping(reference)
    }
    pub fn remove(&self, reference: DraftRef) -> Result<()> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.remove_mapping_draft(reference)
    }
    pub fn remove_revision(&self, reference: RevisionRef) -> Result<()> {
        self.client.shared.require_open()?;
        self.client
            .shared
            .authoring
            .remove_mapping_revision(reference)
    }
    pub fn list(&self) -> Result<Vec<RevisionRef>> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.mapping_revisions()
    }
}
