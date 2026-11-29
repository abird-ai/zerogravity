//! Inert identities for fresh native program binding; no serialized source authority.
use super::{RevisionRef, refusal};
use crate::{
    client::inspection::{ProgramQuery, inspect_program},
    service::Result,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{io, ops::Range};
use zerogravity_artifacts::source_weights::VerifiedTensorSource;
use zerogravity_core::{
    accelerator::program::StandaloneExpProfile,
    model::ModelProgram,
    numerics::{ActivationPrecision, NumericalProfile},
    provider::SelectedMode,
    semantic::{ForwardPlan, PlanOperation, StateSlot, StateVersion, ValueId, ValueShape},
};

/// Content and original recording compatibility, never a source-access grant.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelRecipe {
    pub version: u32,
    pub index_sha256: String,
    pub bundle_sha256: String,
    pub source_bytes: u64,
    pub semantic_revision: [u8; 32],
    pub program_sha256: [u8; 32],
}
impl ModelRecipe {
    /// Capture metadata from the supplied original authenticated source owner.
    pub fn from_program(program: &ModelProgram<VerifiedTensorSource>) -> Result<Self> {
        let source = program.source();
        let plan = program.program();
        if !source.source_identity().is_bound() || plan.source() != source.source_identity() {
            return Err(refusal(
                400,
                "invalid_model_recipe_source",
                "model recipe requires the original source-bound program",
            ));
        }
        let semantic_revision = plan.checkpoint_revision().ok_or_else(unsupported)?.0;
        let recipe = Self {
            version: 1,
            index_sha256: source.verified_shard_index_sha256().into(),
            bundle_sha256: source.verified_bundle_sha256().into(),
            source_bytes: source.source_bytes(),
            semantic_revision,
            program_sha256: program_fingerprint(plan)?,
        };
        recipe.validate()?;
        Ok(recipe)
    }
    /// Validate inert metadata; no I/O, source binding or execution admission.
    pub fn validate(&self) -> Result<()> {
        if self.version != 1
            || !digest_text(&self.index_sha256)
            || !digest_text(&self.bundle_sha256)
            || self.source_bytes == 0
            || self.semantic_revision == [0; 32]
            || self.program_sha256 == [0; 32]
        {
            return Err(refusal(
                400,
                "invalid_model_recipe",
                "model recipe requires supported version and complete content identities",
            ));
        }
        Ok(())
    }
    /// Check a fresh native binding without changing its source or recording owners.
    pub fn require_program(&self, program: &ModelProgram<VerifiedTensorSource>) -> Result<()> {
        self.validate()?;
        if self != &Self::from_program(program)? {
            return Err(refusal(
                409,
                "model_recipe_mismatch",
                "fresh program differs from the saved source or semantic recording",
            ));
        }
        Ok(())
    }
}

/// Original node selection and cold mode; binding supplies a fresh model revision.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MappingRecipe {
    pub model: ModelRecipe,
    pub nodes: Range<usize>,
    pub selected: SelectedMode,
}
impl MappingRecipe {
    /// Native closed-region/provider validation remains with ordinary preparation.
    pub fn validate(&self) -> Result<()> {
        self.model.validate()?;
        if self.nodes.start >= self.nodes.end {
            return Err(refusal(
                400,
                "invalid_mapping_recipe",
                "mapping recipe requires a nonempty original node range",
            ));
        }
        Ok(())
    }
}

fn digest_text(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}
fn unsupported() -> crate::control::ControlError {
    refusal(
        501,
        "unsupported_model_recipe",
        "model recipes require an original source template with complete stable semantics",
    )
}

#[derive(Serialize)]
struct RecordingGlobals<'a> {
    semantic_revision: [u8; 32],
    context_capacity: usize,
    vocabulary: usize,
    max_rows: usize,
    numerical_profile: NumericalProfile,
    standalone_exp_profile: Option<StandaloneExpProfile>,
    values: &'a [ValueShape],
    precisions: &'a [ActivationPrecision],
    required_domains: &'a [StateSlot],
    proposed_domains: &'a [StateVersion],
    logits: Option<ValueId>,
    frontier_delta: usize,
    state_node_count: usize,
    node_count: usize,
}

fn program_fingerprint(plan: &ForwardPlan) -> Result<[u8; 32]> {
    let geometry = plan.source_plan_geometry().ok_or_else(unsupported)?;
    let revision = plan.checkpoint_revision().ok_or_else(unsupported)?;
    if !plan.source().is_bound()
        || geometry.source() != plan.source()
        || geometry.context_capacity() != plan.prefix_capacity()
        || plan.prefix_capacity() == 0
        || plan.is_operator_slice()
        || plan.text_invocation().is_some()
        || !plan.constants().is_empty()
        || plan.bf16_text_contract().is_some()
        || plan.nodes().is_empty()
        || plan.values().len() != plan.precisions().len()
    {
        return Err(unsupported());
    }
    // Reject incomplete projections and foreign source operands before hashing.
    for node in plan.nodes() {
        let PlanOperation::SourceOperatorTemplate { descriptor, .. } = &node.operation else {
            return Err(unsupported());
        };
        if descriptor.source() != plan.source()
            || descriptor
                .matrices()
                .iter()
                .any(|tensor| tensor.source != plan.source())
            || descriptor
                .parameters()
                .iter()
                .any(|parameter| parameter.source != plan.source())
        {
            return Err(refusal(
                400,
                "invalid_model_recipe_source",
                "recorded operands differ from the original program source",
            ));
        }
    }
    // Invocation provenance is live authority, absent from an original template.
    for index in 0..plan.values().len() {
        let id = u32::try_from(index).map_err(|_| unsupported())?;
        if plan.source_value_provenance(ValueId(id))?.is_some() {
            return Err(unsupported());
        }
    }
    let mut hash = Sha256::new();
    hash.update(b"zerogravity.original-program-recipe.v1\0");
    hash_serialized(
        &mut hash,
        &RecordingGlobals {
            semantic_revision: revision.0,
            context_capacity: plan.prefix_capacity(),
            vocabulary: geometry.vocabulary(),
            max_rows: geometry.max_rows(),
            numerical_profile: plan.numerical_profile(),
            standalone_exp_profile: plan.standalone_exp_profile(),
            values: plan.values(),
            precisions: plan.precisions(),
            required_domains: plan.required_domains(),
            proposed_domains: plan.proposed_domains(),
            logits: plan.logits(),
            frontier_delta: plan.frontier_delta(),
            state_node_count: plan.state_nodes().len(),
            node_count: plan.nodes().len(),
        },
    )?;
    let mut after = None;
    loop {
        let page = inspect_program(
            RevisionRef {
                service_id: 0,
                id: 0,
            },
            plan,
            ProgramQuery {
                after,
                ..Default::default()
            },
        )?;
        // V1 persistence encoding includes these semantic DTO fields. Preserve it
        // or add explicit recipe-version compatibility when inspection schemas change.
        // Page boundaries/references are observations, never part of the hash.
        for node in &page.nodes {
            hash_serialized(&mut hash, node)?;
        }
        after = page.next_after;
        if after.is_none() {
            break;
        }
    }
    Ok(hash.finalize().into())
}

fn hash_serialized(hash: &mut Sha256, value: &impl Serialize) -> Result<()> {
    serde_json::to_writer(DigestWriter(&mut *hash), value).map_err(|error| {
        crate::control::ControlError::from(crate::Error::State(format!(
            "model recipe fingerprint encoding: {error}"
        )))
    })?;
    hash.update([0]);
    Ok(())
}
struct DigestWriter<'a>(&'a mut Sha256);
impl io::Write for DigestWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zerogravity_core::{
        accelerator::{
            SourceIdentity,
            program::{
                InvocationPhase, KvDomain, MatrixAxes, PlanBuilder, SourceOperatorKind,
                SourceOperatorTemplate, SourcePlanGeometry, SourceRowSelection, SourceTensor,
                TextCallGeometry,
            },
        },
        encoding::{ScalarDType, StoredTensorEncoding},
        identity::ArtifactDigest,
        numerics::NumericalContract,
        provider::{ExecutionMode, ProviderKind},
        semantic::InvocationInput,
    };

    fn recording(
        context: usize,
        numerical: NumericalContract,
        domain: usize,
        tensor_name: &str,
        revision: Option<u8>,
    ) -> ForwardPlan {
        let source = SourceIdentity::for_new_allocation().unwrap();
        let geometry = SourcePlanGeometry::new(source, 17, context, 64).unwrap();
        let slot = StateSlot::Kv(KvDomain(domain));
        let matrix = SourceTensor {
            source,
            name: tensor_name.into(),
            kind: StoredTensorEncoding::Scalar(ScalarDType::Bf16),
            axes: MatrixAxes::OutputInput,
            columns: 16,
            rows: 17,
        };
        let mut builder =
            PlanBuilder::new_source_template_with_contract(geometry, vec![slot], numerical)
                .unwrap();
        let template = |rows, kind, matrices| {
            SourceOperatorTemplate::new(geometry, rows, kind, numerical, matrices, vec![]).unwrap()
        };
        let raw = builder
            .record_source_template(
                "embedding",
                &template(
                    SourceRowSelection::AllActive,
                    SourceOperatorKind::EmbeddingRows,
                    vec![matrix.clone()],
                ),
                &[],
            )
            .unwrap()[0];
        builder
            .record_source_template(
                "state",
                &template(
                    SourceRowSelection::AllActive,
                    SourceOperatorKind::StateCarry { slot },
                    vec![],
                ),
                &[],
            )
            .unwrap();
        let logits = builder
            .record_source_template(
                "head",
                &template(
                    SourceRowSelection::LastActive,
                    SourceOperatorKind::Projection { selected_row: None },
                    vec![matrix],
                ),
                &[raw],
            )
            .unwrap()[0];
        let mut plan = builder.finish_source_template(logits).unwrap();
        if let Some(revision) = revision {
            plan.declare_checkpoint_revision(ArtifactDigest([revision; 32]))
                .unwrap();
        }
        plan
    }

    #[test]
    fn recording_identity_ignores_live_source_but_preserves_original_semantics() {
        let numerical = NumericalContract::TorchCpuAvx2Bf16MixedV1;
        let first = recording(512, numerical, 0, "original.embedding", Some(1));
        let fresh = recording(512, numerical, 0, "original.embedding", Some(1));
        assert_ne!(first.source(), fresh.source());
        let identity = program_fingerprint(&first).unwrap();
        assert_eq!(identity, program_fingerprint(&fresh).unwrap());
        for changed in [
            recording(1024, numerical, 0, "original.embedding", Some(1)),
            recording(
                512,
                NumericalContract::CudaSm86Bf16ReferenceV1,
                0,
                "original.embedding",
                Some(1),
            ),
            recording(512, numerical, 1, "original.embedding", Some(1)),
            recording(512, numerical, 0, "different.embedding", Some(1)),
            recording(512, numerical, 0, "original.embedding", Some(2)),
        ] {
            assert_ne!(identity, program_fingerprint(&changed).unwrap());
        }
        assert!(
            program_fingerprint(&recording(512, numerical, 0, "original.embedding", None)).is_err()
        );
    }

    #[test]
    fn invocation_materialization_cannot_be_saved_as_an_original_recipe() {
        let plan = std::sync::Arc::new(recording(
            512,
            NumericalContract::TorchCpuAvx2Bf16MixedV1,
            0,
            "original.embedding",
            Some(1),
        ));
        let input = InvocationInput::new(
            TextCallGeometry::new(plan.source(), 17, 512).unwrap(),
            0,
            std::sync::Arc::from([1u32]),
            true,
        )
        .unwrap();
        let materialized = plan
            .bind_invocation(input)
            .unwrap()
            .materialize(InvocationPhase::Prefill)
            .unwrap();
        assert!(program_fingerprint(&materialized).is_err());
    }

    #[test]
    fn malformed_recipe_metadata_is_refused_before_binding() {
        let recipe = ModelRecipe {
            version: 1,
            index_sha256: "a".repeat(64),
            bundle_sha256: "b".repeat(64),
            source_bytes: 42,
            semantic_revision: [1; 32],
            program_sha256: [2; 32],
        };
        recipe.validate().unwrap();
        for changed in [
            ModelRecipe {
                version: 2,
                ..recipe.clone()
            },
            ModelRecipe {
                index_sha256: "A".repeat(64),
                ..recipe.clone()
            },
            ModelRecipe {
                bundle_sha256: "b".repeat(63),
                ..recipe.clone()
            },
            ModelRecipe {
                source_bytes: 0,
                ..recipe.clone()
            },
            ModelRecipe {
                semantic_revision: [0; 32],
                ..recipe.clone()
            },
            ModelRecipe {
                program_sha256: [0; 32],
                ..recipe.clone()
            },
        ] {
            assert!(changed.validate().is_err());
        }
        let selected = SelectedMode {
            provider: ProviderKind::Cpu,
            mode: ExecutionMode::Portable,
        };
        MappingRecipe {
            model: recipe.clone(),
            nodes: 0..1,
            selected,
        }
        .validate()
        .unwrap();
        for nodes in [0..0, Range { start: 2, end: 1 }] {
            assert!(
                MappingRecipe {
                    model: recipe.clone(),
                    nodes,
                    selected
                }
                .validate()
                .is_err()
            );
        }
        let mut encoded = serde_json::to_value(recipe).unwrap();
        encoded
            .as_object_mut()
            .unwrap()
            .insert("source_authority".into(), 7.into());
        assert!(serde_json::from_value::<ModelRecipe>(encoded).is_err());
    }
}
