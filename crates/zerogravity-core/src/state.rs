//! Minimal real single-writer logical state publication primitive.
//!
//! This is CPU reference state, not an async GPU/peer completion protocol.
//! All prepared domains are private until the coordinator publishes one root
//! through the same SessionAuthority used by ordinary host/resident sessions.

use crate::accelerator::SourceIdentity;
use crate::resource_arbiter::HostAdmission;
use crate::session_root::{RootAttempt, RootBinding, RootTransition, SessionAuthority};
use crate::{Error, Result};
use bytes::Bytes;
use std::collections::{BTreeMap, btree_map::Entry};

mod append;
mod host;
mod sequence;
pub use append::HostPrefix;
pub use host::TaskDraft;
pub use sequence::HostTaskSequence;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainVersion {
    pub schema: u64,
    /// Immutable bytes allow a prior committed root to survive a failed draft.
    pub bytes: Bytes,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateRoot {
    pub id: u64,
    pub frontier: u64,
    pub domains: BTreeMap<String, DomainVersion>,
}

#[derive(Debug)]
pub struct PreparedDomain {
    pub name: String,
    pub schema: u64,
    /// Complete replacement, or only the suffix for a declared TaskDraft append.
    pub bytes: Vec<u8>,
    pub frontier: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub struct CommittedOutput {
    pub root_id: u64,
    pub epoch: u64,
    pub sequence: u64,
    pub payload: Bytes,
}

struct StagedRoot<'a> {
    transition: RootTransition<'a>,
    current: &'a mut StateRoot,
    next: StateRoot,
    output_sequence: &'a mut u64,
}

impl StagedRoot<'_> {
    fn commit(self) -> RootBinding {
        // Retire the old domains only after the authority matches the payload.
        let _previous = std::mem::replace(self.current, self.next);
        self.transition.commit()
    }
}

/// Exclusive, fully validated proposal. Stage every root and check cancellation
/// before committing any of them, with no intervening fallible work.
#[must_use = "dropping a staged output does not publish state"]
pub struct StagedOutput<'a> {
    root: StagedRoot<'a>,
    sequence: u64,
    payload: Bytes,
}

impl StagedOutput<'_> {
    pub fn commit(self) -> CommittedOutput {
        *self.root.output_sequence = self.sequence;
        let committed = self.root.commit();
        CommittedOutput {
            root_id: committed.root(),
            epoch: committed.session_epoch(),
            sequence: self.sequence,
            payload: self.payload,
        }
    }
}

fn check_cancelled(cancelled: Option<&AtomicBool>) -> Result<()> {
    if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(Error::State("task publication cancelled".into()));
    }
    Ok(())
}

/// A committed in-process root, not a portable checkpoint. Only its issuer
/// can restore it; the binding and immutable domain payloads travel together.
pub struct TaskSnapshot {
    binding: RootBinding,
    domains: BTreeMap<String, DomainVersion>,
}

pub struct TaskCoordinator {
    authority: SessionAuthority,
    host: Option<HostAdmission>,
    /// Complete payload plus copies of committed root/frontier metadata.
    root: StateRoot,
    append: append::Cursors,
    output_sequence: u64,
}

impl TaskCoordinator {
    pub fn new(
        epoch: u64,
        required_domains: impl IntoIterator<Item = (String, u64)>,
    ) -> Result<Self> {
        Self::with_source(epoch, SourceIdentity::unbound(), required_domains)
    }

    fn with_source(
        epoch: u64,
        source: SourceIdentity,
        required_domains: impl IntoIterator<Item = (String, u64)>,
    ) -> Result<Self> {
        let mut domains = BTreeMap::new();
        for (name, schema) in required_domains {
            if name.is_empty()
                || domains
                    .insert(
                        name,
                        DomainVersion {
                            schema,
                            bytes: Bytes::new(),
                        },
                    )
                    .is_some()
            {
                return Err(Error::State("duplicate or empty state domain".into()));
            }
        }
        if domains.is_empty() {
            return Err(Error::State("no required domains".into()));
        }
        let authority = SessionAuthority::new_reference(source, epoch)?;
        let binding = authority.binding();
        Ok(Self {
            authority,
            host: None,
            root: StateRoot {
                id: binding.root(),
                frontier: binding.frontier(),
                domains,
            },
            append: append::Cursors::new(),
            output_sequence: 0,
        })
    }

    /// A model-specific execution path must use this *same* TaskCoordinator,
    /// with one owned immutable source identity. It is not a new scheduler
    /// or session authority. The source-bound publication route rejects
    /// all unbound/foreign sources before considering payloads.
    pub fn new_source_bound(
        epoch: u64,
        source: SourceIdentity,
        required_domains: impl IntoIterator<Item = (String, u64)>,
    ) -> Result<Self> {
        if !source.is_bound() {
            return Err(Error::State("task coordinator source is unbound".into()));
        }
        Self::with_source(epoch, source, required_domains)
    }

    pub const fn binding(&self) -> RootBinding {
        self.authority.binding()
    }

    pub const fn epoch(&self) -> u64 {
        self.binding().session_epoch()
    }

    /// Same process-local SessionId namespace as ordinary host/resident owners.
    pub const fn coordinator_id(&self) -> u64 {
        self.binding().session().get()
    }

    pub fn source_identity(&self) -> Option<SourceIdentity> {
        let source = self.binding().source();
        source.is_bound().then_some(source)
    }

    /// Reserve before computing a private candidate; no state is published.
    /// One multi-unit transaction advances the root once, not once per unit.
    pub fn begin_advance(&self, units: u64) -> Result<RootAttempt> {
        self.authority.begin_advance(units)
    }

    pub fn root(&self) -> &StateRoot {
        &self.root
    }

    /// Share the committed domain backing, never private draft bytes.
    pub fn snapshot(&self) -> TaskSnapshot {
        TaskSnapshot {
            binding: self.binding(),
            domains: self.root.domains.clone(),
        }
    }

    /// Replace all domains on a new timeline. No output is emitted or retracted;
    /// the next published payload continues the monotonic output sequence.
    pub fn restore(&mut self, snapshot: &TaskSnapshot) -> Result<()> {
        let attempt = self.authority.begin_restore(snapshot.binding)?;
        self.install(attempt, snapshot.domains.clone())?;
        Ok(())
    }

    /// Source-bound publication for actual verified CPU proposals. The source
    /// comes from the actual producer; the attempt must belong to this owner.
    /// The trusted producer still validates domain bytes and, for device work,
    /// actual physical completion. A RootAttempt is never a Ready witness.
    pub fn publish_source_bound(
        &mut self,
        source: SourceIdentity,
        attempt: RootAttempt,
        prepared: Vec<PreparedDomain>,
        payload: Vec<u8>,
    ) -> Result<CommittedOutput> {
        self.publish_source_bound_cancellable(source, attempt, prepared, payload, None)
    }

    /// Final cooperative cancellation point after staging, before the root swap.
    pub fn publish_source_bound_cancellable(
        &mut self,
        source: SourceIdentity,
        attempt: impl Into<TaskDraft>,
        prepared: Vec<PreparedDomain>,
        payload: Vec<u8>,
        cancelled: Option<&AtomicBool>,
    ) -> Result<CommittedOutput> {
        let staged = self.stage_source_bound_output(source, attempt.into(), prepared, payload)?;
        check_cancelled(cancelled)?;
        Ok(staged.commit())
    }

    /// Validate and retain a private output until commit or abandonment.
    pub fn stage_source_bound_output(
        &mut self,
        source: SourceIdentity,
        attempt: TaskDraft,
        prepared: Vec<PreparedDomain>,
        payload: Vec<u8>,
    ) -> Result<StagedOutput<'_>> {
        self.require_source(source)?;
        self.stage_output(attempt, prepared, payload)
    }

    /// Advance a source-bound root without a delivered output or sequence.
    pub fn commit_source_bound_state(
        &mut self,
        source: SourceIdentity,
        attempt: impl Into<TaskDraft>,
        prepared: Vec<PreparedDomain>,
        cancelled: Option<&AtomicBool>,
    ) -> Result<()> {
        self.require_source(source)?;
        let (root, _) = self.stage_prepared(attempt.into(), prepared, None)?;
        check_cancelled(cancelled)?;
        root.commit();
        Ok(())
    }

    fn require_source(&self, source: SourceIdentity) -> Result<()> {
        if !source.is_bound() || self.source_identity() != Some(source) {
            return Err(Error::State("task publication changed model source".into()));
        }
        Ok(())
    }

    /// Source-less reference publication only, including the numeric-root
    /// device-event bridge. This cannot authorize source-bound Ready work.
    /// No partial mutation occurs on any invalid candidate.
    pub fn publish(
        &mut self,
        expected_root: u64,
        candidate_frontier: u64,
        prepared: Vec<PreparedDomain>,
        payload: Vec<u8>,
    ) -> Result<CommittedOutput> {
        if self.source_identity().is_some() {
            return Err(Error::State(
                "source-bound coordinator requires source-bound publication".into(),
            ));
        }
        let binding = self.binding();
        if expected_root != binding.root() {
            return Err(Error::State(
                "stale root: session concurrently advanced".into(),
            ));
        }
        let units = candidate_frontier
            .checked_sub(binding.frontier())
            .filter(|units| *units > 0)
            .ok_or_else(|| Error::State("frontier did not advance".into()))?;
        let attempt = self.begin_advance(units)?;
        Ok(self
            .stage_output(attempt.into(), prepared, payload)?
            .commit())
    }

    fn prepare_contents(
        &self,
        attempt: &RootAttempt,
        mut memory: Option<host::DraftMemory>,
        cursors: &mut append::Cursors,
        prepared: Vec<PreparedDomain>,
        payload: Option<Vec<u8>>,
    ) -> Result<(BTreeMap<String, DomainVersion>, Option<Bytes>)> {
        if self.host.is_some() != memory.is_some() {
            return Err(Error::State(
                "task publication requires matching host admission".into(),
            ));
        }
        let binding = self.binding();
        if attempt.base() != binding {
            return Err(Error::State("stale or foreign session root attempt".into()));
        }
        let candidate_frontier = attempt.frontier();
        if candidate_frontier <= binding.frontier() {
            return Err(Error::State("frontier did not advance".into()));
        }
        if prepared.len() != self.root.domains.len() {
            return Err(Error::State("incomplete domain preparation".into()));
        }
        let mut new_domains = BTreeMap::new();
        for candidate in prepared {
            let Some(old) = self.root.domains.get(&candidate.name) else {
                return Err(Error::State("unregistered state domain".into()));
            };
            if old.schema != candidate.schema || candidate.frontier != candidate_frontier {
                return Err(Error::State("schema or causal frontier mismatch".into()));
            }
            let Entry::Vacant(entry) = new_domains.entry(candidate.name) else {
                return Err(Error::State("duplicate prepared state domain".into()));
            };
            let bytes = match &mut memory {
                Some(memory) => memory.domain(entry.key(), old, candidate.bytes, cursors)?,
                None => candidate.bytes.into(),
            };
            entry.insert(DomainVersion {
                schema: candidate.schema,
                bytes,
            });
        }
        let payload = match memory {
            Some(memory) => memory.finish(payload)?,
            None => payload.map(Bytes::from),
        };
        Ok((new_domains, payload))
    }

    fn stage_output(
        &mut self,
        attempt: TaskDraft,
        prepared: Vec<PreparedDomain>,
        payload: Vec<u8>,
    ) -> Result<StagedOutput<'_>> {
        let (root, payload) = self.stage_prepared(attempt, prepared, Some(payload))?;
        let sequence = root
            .output_sequence
            .checked_add(1)
            .ok_or_else(|| Error::State("output sequence exhausted".into()))?;
        Ok(StagedOutput {
            root,
            sequence,
            payload: payload.expect("publication with readout"),
        })
    }

    fn stage_prepared(
        &mut self,
        TaskDraft { attempt, memory }: TaskDraft,
        prepared: Vec<PreparedDomain>,
        payload: Option<Vec<u8>>,
    ) -> Result<(StagedRoot<'_>, Option<Bytes>)> {
        let mut cursors = std::mem::take(&mut self.append);
        let contents = self.prepare_contents(&attempt, memory, &mut cursors, prepared, payload);
        self.append = cursors;
        let (domains, payload) = contents?;
        Ok((self.stage_root(attempt, domains)?, payload))
    }

    fn stage_root(
        &mut self,
        attempt: RootAttempt,
        domains: BTreeMap<String, DomainVersion>,
    ) -> Result<StagedRoot<'_>> {
        let transition = self.authority.prepare_publish(attempt)?;
        let next = StateRoot {
            id: transition.next_root(),
            frontier: transition.frontier(),
            domains,
        };
        Ok(StagedRoot {
            transition,
            current: &mut self.root,
            next,
            output_sequence: &mut self.output_sequence,
        })
    }

    fn install(
        &mut self,
        attempt: RootAttempt,
        domains: BTreeMap<String, DomainVersion>,
    ) -> Result<RootBinding> {
        Ok(self.stage_root(attempt, domains)?.commit())
    }
}

#[cfg(test)]
mod tests;
