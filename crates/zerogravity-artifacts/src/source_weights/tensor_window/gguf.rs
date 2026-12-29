//! One role-bound GGUF or split family from a single immutable snapshot manifest.
use super::*;
use crate::artifact::ArtifactInfo;
use crate::cache::{FileRole, SnapshotDescriptorLease};
use zerogravity_core::encoding::ScalarDType;

impl SnapshotDescriptorLease {
    /// Pin the complete set of GGUF weights, not a subset chosen by filename.
    /// Only opening this plan authenticates payloads and issues a source.
    pub fn prepare_split_gguf_windows(
        &self,
        limits: WindowOpenLimits,
        admission: &TransferAdmission,
    ) -> Result<VerifiedWindowPlan> {
        if self.manifest().source_layout().weights < 2 {
            return Err(Error::Unsupported(
                "expected a split GGUF weight family".into(),
            ));
        }
        self.prepare_gguf_windows(limits, admission)
    }

    /// One unsplit weight or a complete numbered family, never an auxiliary
    /// file or a subset. All descriptors remain bound to the same manifest.
    pub fn prepare_gguf_windows(
        &self,
        limits: WindowOpenLimits,
        admission: &TransferAdmission,
    ) -> Result<VerifiedWindowPlan> {
        let manifest = self.manifest();
        let layout = manifest.source_layout();
        let count = layout.weights;
        if !(1..=64).contains(&count) || layout.gguf != count {
            return Err(Error::Unsupported("expected one GGUF weight family".into()));
        }

        // Manifest paths are sorted; five-digit ordinals sort numerically.
        let entries: Vec<_> = manifest
            .entries()
            .iter()
            .filter(|e| e.role() == FileRole::Weights)
            .collect();
        if count > 1 {
            let prefix = entries[0]
                .path()
                .strip_suffix(&format!("-00001-of-{count:05}.gguf"))
                .filter(|s| !s.is_empty() && !s.ends_with('/'))
                .ok_or_else(|| {
                    Error::Malformed("missing first GGUF part or mismatched count".into())
                })?;
            for (i, entry) in entries.iter().enumerate() {
                if entry.path() != format!("{prefix}-{:05}-of-{count:05}.gguf", i + 1) {
                    return Err(Error::Malformed("incomplete or mixed GGUF family".into()));
                }
            }
        }

        let carried = entries
            .iter()
            .map(|entry| {
                (entry.path().len() + entry.digest().len() + size_of::<WindowInput>()) as u64
            })
            .sum();
        let (source_bytes, metadata_baseline, metadata) = limits.admit(
            entries.iter().map(|entry| entry.bytes()),
            carried,
            0,
            admission,
        )?;
        // This digest already commits to revision, ordered paths, roles,
        // byte counts and whole-file hashes. Never synthesize a HF index.
        let index_sha256 = self.manifest_sha256.clone();
        let mut bundle = Sha256::new();
        if count > 1 {
            bundle.update(b"zerogravity.gguf.split.v1\0");
        } else {
            bundle.update(b"zerogravity.gguf.single.v1\0");
        }
        bundle.update(index_sha256.as_bytes());
        let mut shards = Vec::with_capacity(count);
        for entry in entries {
            shards.push(WindowInput {
                basename: entry.path().rsplit('/').next().unwrap().to_owned(),
                file: self.file(entry.path())?.try_clone()?,
                bytes: entry.bytes(),
                sha256: entry.digest().to_owned(),
            });
        }
        Ok(VerifiedWindowPlan {
            directory: Directory::Gguf(Family::default()),
            index_sha256,
            bundle_sha256: format!("{:x}", bundle.finalize()),
            shards,
            limits,
            metadata_baseline,
            source_bytes,
            admission: admission.clone(),
            reuse_windows: cfg!(unix),
            metadata,
        })
    }
}

#[derive(Default)]
pub(super) struct Family {
    architecture: Option<String>,
    total: usize,
}

impl Family {
    pub(super) fn accept(
        &mut self,
        info: &ArtifactInfo,
        ordinal: usize,
        count: usize,
        max_tensors: usize,
    ) -> Result<()> {
        let total = match info.gguf_split {
            None if count == 1 => info.tensors.len(),
            Some(part)
                if count > 1
                    && part.ordinal as usize == ordinal
                    && part.count as usize == count =>
            {
                part.total_tensors
            }
            _ => {
                return Err(Error::Malformed(
                    "GGUF split header differs from family".into(),
                ));
            }
        };
        if total > max_tensors {
            return Err(Error::Limit("GGUF tensor count".into()));
        }
        if ordinal == 0 {
            let architecture = info
                .architecture
                .as_deref()
                .filter(|a| !a.is_empty() && a.len() <= 256)
                .ok_or_else(|| {
                    Error::Malformed("missing or invalid GGUF split architecture".into())
                })?;
            self.architecture = Some(architecture.to_owned());
            self.total = total;
        } else if total != self.total
            || (info.architecture.is_some() && info.architecture != self.architecture)
        {
            return Err(Error::Malformed("inconsistent GGUF split directory".into()));
        }
        if info.tensors.iter().any(|t| t.byte_len == 0) {
            return Err(Error::Malformed("empty split GGUF tensor".into()));
        }
        Ok(())
    }

    pub(super) fn finish(self, tensors: usize) -> Result<String> {
        self.architecture
            .filter(|_| tensors == self.total)
            .ok_or_else(|| Error::Malformed("incomplete GGUF split tensor set".into()))
    }
}

impl VerifiedWindowPlan {
    /// A model may declare one rank-two GGUF lookup with an optional scalar.
    /// Ordinary opens still refuse every external scale. No projection,
    /// expert or input-scale binding follows from this declaration.
    pub fn open_with_gguf_lookup(
        self,
        weight: &str,
        cancelled: &AtomicBool,
    ) -> Result<VerifiedTensorSource> {
        self.open_gguf(
            Consumers {
                lookup: Some(weight),
                projections: Projections::None,
            },
            cancelled,
        )
    }

    /// Verify dense pairs in the closed directory. Neither plane becomes a
    /// bare operand. Models must bind each actual projection by name and
    /// account for its companion when closing their role inventory.
    pub fn open_with_gguf_projections(
        self,
        lookup: Option<&str>,
        cancelled: &AtomicBool,
    ) -> Result<VerifiedTensorSource> {
        self.open_gguf(
            Consumers {
                lookup,
                projections: Projections::Dense,
            },
            cancelled,
        )
    }

    /// Also permit rank-three routed weights. Only a selected plane
    /// of a bound expert tensor may consume its scale.
    pub fn open_with_gguf_experts(
        self,
        lookup: Option<&str>,
        cancelled: &AtomicBool,
    ) -> Result<VerifiedTensorSource> {
        self.open_gguf(
            Consumers {
                lookup,
                projections: Projections::DenseAndRouted,
            },
            cancelled,
        )
    }

    fn open_gguf(
        self,
        consumers: Consumers<'_>,
        cancelled: &AtomicBool,
    ) -> Result<VerifiedTensorSource> {
        if !matches!(self.directory, Directory::Gguf(_)) {
            return Err(Error::Unsupported("expected split GGUF".into()));
        }
        self.open_inner(Some(cancelled), consumers)
    }
}

#[derive(Default)]
pub(super) struct Consumers<'a> {
    lookup: Option<&'a str>,
    projections: Projections,
}

#[derive(Default, PartialEq)]
enum Projections {
    #[default]
    None,
    Dense,
    DenseAndRouted,
}

#[derive(Default)]
pub(super) struct Scales {
    pub(super) lookup: Option<LookupScale>,
    // Same issuer's weight name -> companion in its actual shard. Bounded
    // by the GGUF directory charge, never a copy of the scale table.
    pub(super) projections: BTreeMap<String, projection::Scale>,
}

pub(super) struct LookupScale {
    pub(super) weight: Arc<TensorLocation>,
    pub(super) value: f32,
}

impl Scales {
    pub(super) fn is_lookup(&self, name: &str) -> bool {
        self.lookup
            .as_ref()
            .is_some_and(|s| s.weight.info.name == name)
    }
}

impl Consumers<'_> {
    pub(super) fn bind(
        self,
        tensors: &BTreeMap<String, Arc<TensorLocation>>,
        shards: &[WindowShard],
        admission: &TransferAdmission,
        chunk_bytes: usize,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Scales> {
        if let Some(name) = self.lookup
            && (!name.ends_with(".weight")
                || name == ".weight"
                || tensors.get(name).is_none_or(|w| w.info.shape.len() != 2))
        {
            return Err(Error::Malformed(
                "missing or invalid GGUF lookup table".into(),
            ));
        }
        let mut scales = Scales::default();
        for t in tensors.values().filter(|t| t.info.uses_gguf_scaling()) {
            source_not_cancelled(cancelled)?;
            let info = &t.info;
            if info.name.ends_with(".input_scale") {
                return Err(Error::Unsupported("GGUF input scaling".into()));
            }
            let Some(stem) = info.name.strip_suffix(".scale") else {
                continue;
            };
            let name = format!("{stem}.weight");
            let weight = tensors
                .get(&name)
                .ok_or_else(|| Error::Malformed(format!("orphan GGUF scale '{}'", info.name)))?;
            let source = &shards[t.shard].source;
            if self.lookup == Some(name.as_str()) {
                if info.shape != [1]
                    || info.kind != StoredTensorEncoding::Scalar(ScalarDType::F32)
                    || (weight.info.kind.requires_ggml_scale()
                        && weight.info.kind != StoredTensorEncoding::F8E4M3)
                {
                    return Err(Error::Malformed("invalid GGUF lookup pair".into()));
                }
                let window = source.read_window(info.byte_offset, 4, admission)?;
                let value = f32::from_le_bytes(window.as_slice().try_into().expect("one F32"));
                if !value.is_finite() {
                    return Err(Error::Malformed("nonfinite GGUF lookup scale".into()));
                }
                scales.lookup = Some(LookupScale {
                    weight: weight.clone(),
                    value,
                });
            } else if self.projections != Projections::None {
                let axis = super::super::gguf_scale_axis(
                    &weight.info,
                    info,
                    self.projections == Projections::DenseAndRouted,
                )?;
                // Reject nonfinite factors even in rows not reached by the
                // first request. Reauthenticate the exact slice at use.
                let tile = projection::tile_bytes(chunk_bytes);
                let mut offset = 0;
                while offset < info.byte_len {
                    source_not_cancelled(cancelled)?;
                    let bytes = (info.byte_len - offset).min(tile as u64) as usize;
                    let window = source.read_window(info.byte_offset + offset, bytes, admission)?;
                    super::super::validate_gguf_factors(window.as_slice())?;
                    offset += bytes as u64;
                }
                scales.projections.insert(
                    name,
                    projection::Scale {
                        companion: t.clone(),
                        axis,
                    },
                );
            } else {
                return Err(Error::Unsupported("undeclared split GGUF scale".into()));
            }
        }
        for w in tensors
            .values()
            .filter(|w| w.info.kind.requires_ggml_scale())
        {
            if !scales.is_lookup(&w.info.name) && !scales.projections.contains_key(&w.info.name) {
                return Err(Error::Malformed(format!(
                    "missing GGUF scale for '{}'",
                    w.info.name
                )));
            }
        }
        Ok(scales)
    }
}
