//! Exact catalog acquisition recipes are derived from the original compiled
//! source inventories, not a second model registry or heuristic quant choice.
use super::qwen_source_inventory;
use crate::{
    Error, Result,
    acquisition::{
        CandidateRequest, Provider, PullRequest, ResolvedPullPlan, Selection,
        filters::FilterRequest,
    },
    cache::{Manifest, ManifestEntry},
};

struct Member {
    path: String,
    bytes: u64,
    sha256: String,
}

pub struct QwenPullRecipe {
    target: &'static str,
    snapshot: &'static str,
    repository: &'static str,
    revision: &'static str,
    members: Vec<Member>,
    bytes: u64,
}
impl QwenPullRecipe {
    pub fn for_target(target: &str) -> Result<Self> {
        let spec = qwen_source_inventory::for_target(target)
            .ok_or_else(|| Error::Unsupported("no approved exact acquisition recipe for this model; use model pull with explicit source selection".into()))?;
        let raw: serde_json::Value = serde_json::from_str(spec.inventory)
            .map_err(|_| Error::State("invalid compiled Qwen source inventory".into()))?;
        let rows = raw["files"]
            .as_array()
            .filter(|rows| rows.len() == spec.member_count)
            .ok_or_else(|| Error::State("compiled Qwen source inventory extent".into()))?;
        let mut members = Vec::with_capacity(rows.len());
        let mut bytes = 0u64;
        for row in rows {
            let text = |key| {
                row[key]
                    .as_str()
                    .ok_or_else(|| Error::State("compiled Qwen source member".into()))
            };
            let path = text(if spec.named_members { "name" } else { "path" })?;
            crate::cache::paths::validate_relative_path(path)?;
            let sha256 = text(if spec.named_members {
                "sha256"
            } else {
                "digest"
            })?;
            crate::cache::paths::validate_digest(sha256)?;
            let length = row["bytes"]
                .as_u64()
                .filter(|n| *n != 0)
                .ok_or_else(|| Error::State("compiled Qwen source member length".into()))?;
            bytes = bytes
                .checked_add(length)
                .filter(|bytes| *bytes <= spec.max_source)
                .ok_or_else(|| Error::Limit("compiled Qwen source size".into()))?;
            members.push(Member {
                path: path.into(),
                bytes: length,
                sha256: sha256.into(),
            });
        }
        members.sort_unstable_by(|a, b| a.path.cmp(&b.path));
        if members.windows(2).any(|w| w[0].path == w[1].path) {
            return Err(Error::State("duplicate compiled Qwen source member".into()));
        }
        Ok(Self {
            target: spec.target,
            snapshot: spec.snapshot_sha,
            repository: spec.repository,
            revision: spec.revision,
            members,
            bytes,
        })
    }
    pub fn target(&self) -> &'static str {
        self.target
    }
    pub fn snapshot(&self) -> &'static str {
        self.snapshot
    }
    pub fn repository(&self) -> &'static str {
        self.repository
    }
    pub fn revision(&self) -> &'static str {
        self.revision
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn request(&self) -> PullRequest {
        PullRequest {
            provider: Provider::HuggingFace,
            repository: self.repository.into(),
            revision: self.revision.into(),
            selection: Selection::Files {
                paths: self
                    .members
                    .iter()
                    .map(|member| member.path.clone())
                    .collect(),
                subfolder: None,
            },
        }
    }
    /// Normal model closure, never an opaque bundle. The 0.8B repository's
    /// optional README is not one of the approved 11 members; veto it explicitly
    /// rather than dropping metadata or weakening final-manifest validation.
    pub fn filter_request(&self) -> Result<Option<FilterRequest>> {
        if self.target != "qwen3.5-0.8b" {
            return Ok(None);
        }
        FilterRequest::new(
            CandidateRequest::new(Provider::HuggingFace, self.repository, self.revision, None)?,
            self.members
                .iter()
                .map(|member| member.path.clone())
                .collect(),
            vec!["README.md".into()],
        )
        .map(Some)
    }
    /// Compare the resolved immutable plan before any cache/payload effect.
    /// The actual final manifest must ALSO match the original exact digest.
    pub fn validate_plan(&self, plan: &ResolvedPullPlan) -> Result<()> {
        let source = plan.source();
        if source.provider() != "huggingface"
            || source.repository() != self.repository
            || source.revision() != self.revision
            || plan.total_bytes() != Some(self.bytes)
            || plan.files().len() != self.members.len()
            || plan
                .files()
                .iter()
                .zip(&self.members)
                .any(|(file, member)| {
                    file.path() != member.path
                        || file.bytes() != Some(member.bytes)
                        || file.sha256().is_some_and(|hash| hash != member.sha256)
                })
        {
            return Err(Error::Malformed(
                "resolved acquisition plan differs from approved catalog source".into(),
            ));
        }
        // The expected identity already binds native roles and provenance.
        // Preserve the resolver's actual facts, including missing/new LFS
        // attestations; never manufacture or strip them to fit a digest.
        let entries = plan
            .files()
            .iter()
            .zip(&self.members)
            .map(|(file, member)| {
                Ok(
                    ManifestEntry::new(&member.path, &member.sha256, member.bytes, file.role())?
                        .with_digest_provenance(file.digest_provenance()),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let prospective = Manifest::new(plan.source().clone(), entries, &plan.limits().cache)?;
        if prospective.digest()? != self.snapshot {
            return Err(Error::Malformed(
                "resolved native roles/provenance differ from approved catalog snapshot".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acquisition::{PullLimits, ResolvedFile};
    use crate::cache::{CacheLimits, DigestProvenance, FileRole, ManifestSource};

    fn expected_manifest(target: &str) -> Manifest {
        let bytes: &[u8] = match target {
            "qwen3.5-0.8b" => include_bytes!("../../tests/fixtures/qwen08_modern_manifest.json"),
            "qwen3.5-2b" => include_bytes!("../qwen35_cuda/source2b.json"),
            "qwen3.8-27b" => include_bytes!("../../tests/support/qwen_source_large_manifest.json"),
            _ => unreachable!(),
        };
        Manifest::from_json(bytes, &CacheLimits::default()).unwrap()
    }

    #[test]
    fn exact_catalog_recipes_use_original_member_inventory() {
        assert!(QwenPullRecipe::for_target("unregistered").is_err());
        for target in ["qwen3.5-0.8b", "qwen3.5-2b", "qwen3.8-27b"] {
            let recipe = QwenPullRecipe::for_target(target).unwrap();
            assert_eq!(
                Some(recipe.snapshot()),
                crate::models::qwen_source_snapshot(target)
            );
            let manifest = expected_manifest(target);
            assert_eq!(manifest.digest().unwrap(), recipe.snapshot());
            let build = |first_hash: Option<String>| {
                ResolvedPullPlan::new(
                    manifest.source().clone(),
                    manifest
                        .entries()
                        .iter()
                        .enumerate()
                        .map(|(i, m)| {
                            ResolvedFile::new(
                                m.path(),
                                "https://fixture.invalid/object",
                                m.role(),
                                m.bytes(),
                                if i == 0 {
                                    first_hash.clone()
                                } else {
                                    (m.digest_provenance() == DigestProvenance::TrustedSha256)
                                        .then(|| m.digest().to_owned())
                                },
                                m.path(),
                            )
                            .unwrap()
                        })
                        .collect(),
                    &PullLimits::default(),
                )
                .unwrap()
            };
            recipe.validate_plan(&build(None)).unwrap();
            assert!(recipe.validate_plan(&build(Some("0".repeat(64)))).is_err());
            // Accurate bytes do not turn a first-seen license into a provider attestation.
            let license = manifest.entries()[0].digest().to_owned();
            assert!(recipe.validate_plan(&build(Some(license))).is_err());
        }
    }

    #[test]
    fn qwen08_native_manifest_and_provider_facts_are_exact() {
        let recipe = QwenPullRecipe::for_target("qwen3.5-0.8b").unwrap();
        let manifest = Manifest::from_json(
            include_bytes!("../../tests/fixtures/qwen08_modern_manifest.json"),
            &CacheLimits::default(),
        )
        .unwrap();
        assert_eq!(manifest.digest().unwrap(), recipe.snapshot());
        assert_eq!(manifest.total_bytes(), 1_769_917_190);
        let request = recipe.filter_request().unwrap().unwrap();
        assert!(!request.is_bundle());
        assert_eq!(request.includes().len(), 11);
        assert_eq!(request.excludes(), &["README.md"]);
        let build = |change: &str| {
            let mut files = manifest
                .entries()
                .iter()
                .enumerate()
                .filter_map(|(i, e)| {
                    if change == "missing" && i == 0 {
                        return None;
                    }
                    let mut role = e.role();
                    let mut sha = (e.digest_provenance() == DigestProvenance::TrustedSha256)
                        .then(|| e.digest().to_owned());
                    if change == "role" && i == 0 {
                        role = FileRole::Auxiliary;
                    }
                    if change == "invent_attestation" && i == 0 {
                        sha = Some(e.digest().into());
                    }
                    if change == "remove_attestation" && e.path() == "tokenizer.json" {
                        sha = None;
                    }
                    if change == "digest" && e.path() == "tokenizer.json" {
                        sha = Some("0".repeat(64));
                    }
                    Some(
                        ResolvedFile::new(
                            if change == "path" && i == 0 {
                                "OTHER_LICENSE"
                            } else {
                                e.path()
                            },
                            "https://fixture.invalid/object",
                            role,
                            e.bytes() + u64::from(change == "size" && i == 0),
                            sha,
                            e.path(),
                        )
                        .unwrap(),
                    )
                })
                .collect::<Vec<_>>();
            if change == "extra" {
                files.push(
                    ResolvedFile::new(
                        "README.md",
                        "https://fixture.invalid/readme",
                        FileRole::Auxiliary,
                        61_705,
                        None,
                        "README.md",
                    )
                    .unwrap(),
                );
            }
            ResolvedPullPlan::new(
                ManifestSource::new(
                    "huggingface",
                    recipe.repository(),
                    if change == "pin" {
                        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                    } else {
                        recipe.revision()
                    },
                )
                .unwrap(),
                files,
                &PullLimits::default(),
            )
            .unwrap()
        };
        recipe.validate_plan(&build("correct")).unwrap();
        for change in [
            "role",
            "invent_attestation",
            "remove_attestation",
            "digest",
            "path",
            "size",
            "missing",
            "extra",
            "pin",
        ] {
            assert!(recipe.validate_plan(&build(change)).is_err(), "{change}");
        }
    }
}
