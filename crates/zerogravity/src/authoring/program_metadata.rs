//! Inert original program identities and mapping selections; no source authority.
use super::{RevisionRef, refusal};
use crate::service::Result;
use serde::{Deserialize, Serialize};
use std::ops::Range;
use zerogravity_core::provider::SelectedMode;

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

/// A cold choice scoped to an immutable original model recording.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MappingDefinition {
    pub model: RevisionRef,
    pub nodes: Range<usize>,
    pub selected: SelectedMode,
}

fn digest_text(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::*;
    use zerogravity_core::provider::{ExecutionMode, ProviderKind};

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
