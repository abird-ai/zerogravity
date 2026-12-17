//! Ordered host evaluation with one publication, not a physical completion witness.
use super::*;

/// A private chain rooted in one committed binding. Only the latest candidate
/// domains and already evaluated readouts are retained. Drop aborts the chain.
#[must_use = "a host sequence is private until published"]
pub struct HostTaskSequence {
    base: RootBinding,
    latest: Option<(RootAttempt, StateRoot)>,
    outputs: Vec<CommittedOutput>,
}

impl HostTaskSequence {
    /// Borrow the latest candidate payload for the next ordered evaluation.
    /// Its `id` is the base root, not a newly published identity.
    pub fn prior(&self) -> Option<&StateRoot> {
        self.latest.as_ref().map(|(_, root)| root)
    }

    fn require_base(&self, task: &TaskCoordinator) -> Result<()> {
        if self.base != task.binding() {
            return Err(Error::State("stale or foreign host sequence".into()));
        }
        Ok(())
    }

    fn next_units(&self) -> Result<u64> {
        (self.outputs.len() as u64)
            .checked_add(1)
            .ok_or_else(|| Error::Limit("host sequence length exhausted".into()))
    }
}

impl TaskCoordinator {
    pub fn begin_host_sequence(&self) -> Result<HostTaskSequence> {
        if self.host.is_none() {
            return Err(Error::State("host sequence requires host admission".into()));
        }
        Ok(HostTaskSequence {
            base: self.binding(),
            latest: None,
            outputs: Vec::new(),
        })
    }

    pub fn next_sequence_attempt(&self, sequence: &HostTaskSequence) -> Result<RootAttempt> {
        sequence.require_base(self)?;
        self.begin_advance(sequence.next_units()?)
    }

    /// Finalize one admitted evaluated step without changing the public root.
    /// The trusted producer evaluates from `prior()` or the committed base.
    pub fn stage_host_readout(
        &self,
        sequence: &mut HostTaskSequence,
        source: SourceIdentity,
        TaskDraft { attempt, memory }: TaskDraft,
        prepared: Vec<PreparedDomain>,
        payload: Vec<u8>,
    ) -> Result<()> {
        self.require_source(source)?;
        let next = self.next_sequence_attempt(sequence)?;
        let frontier = next.frontier();
        attempt.require_advance(sequence.base, source, sequence.base.frontier(), frontier)?;
        let output_sequence = self
            .output_sequence
            .checked_add(sequence.next_units()?)
            .ok_or_else(|| Error::State("output sequence exhausted".into()))?;
        let (domains, payload) =
            self.prepare_contents(&attempt, memory, prepared, Some(payload))?;
        sequence.latest = Some((
            attempt,
            StateRoot {
                id: sequence.base.root(),
                frontier,
                domains,
            },
        ));
        sequence.outputs.push(CommittedOutput {
            root_id: sequence.base.root(),
            epoch: sequence.base.session_epoch(),
            sequence: output_sequence,
            payload: payload.expect("staged readout"),
        });
        Ok(())
    }

    /// One root installation for the whole sequence. Every delivered readout
    /// refers to the same final root and has a distinct monotonic sequence.
    pub fn publish_host_sequence(
        &mut self,
        mut sequence: HostTaskSequence,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Vec<CommittedOutput>> {
        sequence.require_base(self)?;
        let (attempt, root) = sequence
            .latest
            .take()
            .ok_or_else(|| Error::State("cannot publish an empty host sequence".into()))?;
        if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(Error::State("task publication cancelled".into()));
        }
        let committed = self.install(attempt, root.domains)?;
        for output in &mut sequence.outputs {
            output.root_id = committed.root();
            output.epoch = committed.session_epoch();
            self.output_sequence = output.sequence;
        }
        Ok(sequence.outputs)
    }
}
