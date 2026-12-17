//! Private ordered greedy target verification. No public run/serve selector.
use super::*;
use zerogravity_core::numerics::greedy_finite;
use zerogravity_core::state::HostTaskSequence;

#[must_use = "dropping verification leaves the committed root unchanged"]
pub struct PreparedGreedy<'m, 'b, 's> {
    _math: &'m LayerMath<'b, 's>, // Keep the verified source alive through publication.
    cancelled: Option<&'m AtomicBool>,
    sequence: HostTaskSequence,
    tokens: Vec<u32>,
    matched: usize,
    stopped: bool,
}

pub struct GreedyReadout {
    /// The last emitted token is pending: it has not been consumed into state.
    pub tokens: Vec<u32>,
    pub matched: usize,
    pub stopped: bool,
    pub readouts: Vec<CommittedOutput>,
}

impl PreparedGreedy<'_, '_, '_> {
    pub fn publish(self, coordinator: &mut TaskCoordinator) -> Result<GreedyReadout> {
        let readouts = coordinator.publish_host_sequence(self.sequence, self.cancelled)?;
        Ok(GreedyReadout {
            tokens: self.tokens,
            matched: self.matched,
            stopped: self.stopped,
            readouts,
        })
    }
}

impl<T> PreparedLayer<'_, '_, '_, T> {
    fn stage_readout(
        self,
        coordinator: &TaskCoordinator,
        sequence: &mut HostTaskSequence,
        payload: Vec<u8>,
    ) -> Result<()> {
        drop(self.output);
        coordinator.stage_host_readout(
            sequence,
            self.math.source_identity(),
            self.draft,
            self.domains,
            payload,
        )
    }
}

impl<'m, 'b, 's> StateBridge<'m, 'b, 's> {
    /// Verify along the ordinary BF16 AVX2 target path, stopping at the first
    /// mismatch, a stop token, or the decision limit. At a mismatch emit the
    /// target's correction; after a full match emit a bonus if room remains.
    /// The limit already includes the caller's context/output/worker budgets.
    pub fn prepare_diagnostic_greedy_bf16(
        &self,
        coordinator: &TaskCoordinator,
        pending_input: u32,
        proposals: &[u32],
        decision_limit: usize,
        stop_ids: &[u32],
    ) -> Result<PreparedGreedy<'m, 'b, 's>> {
        self.verify_greedy(
            coordinator,
            pending_input,
            proposals,
            decision_limit,
            stop_ids,
            None,
        )
    }

    /// Same ordered verification with an explicit greedy-only observation.
    /// Each committed readout is an 8-byte ID/score packet, not full logits.
    pub fn prepare_diagnostic_compact_greedy_bf16(
        &self,
        coordinator: &TaskCoordinator,
        pending_input: u32,
        proposals: &[u32],
        decision_limit: usize,
        stop_ids: &[u32],
        head: &Bf16GreedyHead<'_>,
    ) -> Result<PreparedGreedy<'m, 'b, 's>> {
        self.verify_greedy(
            coordinator,
            pending_input,
            proposals,
            decision_limit,
            stop_ids,
            Some(head),
        )
    }

    fn verify_greedy(
        &self,
        coordinator: &TaskCoordinator,
        mut pending_input: u32,
        proposals: &[u32],
        decision_limit: usize,
        stop_ids: &[u32],
        head: Option<&Bf16GreedyHead<'_>>,
    ) -> Result<PreparedGreedy<'m, 'b, 's>> {
        if self.math.dtype() != Precision::Bf16CpuAvx2Diagnostic
            || self.math.index_sha256().is_none()
        {
            return Err(Error::Unsupported(
                "ordered verification requires indexed BF16 AVX2 diagnostic math".into(),
            ));
        }
        self.check_cancelled()?;
        self.validate_model_owner(coordinator)?;
        if let Some(head) = head {
            self.math.validate_greedy_head(head)?;
        }
        let budget =
            decision_limit.min((MAX_DIAGNOSTIC_TOKENS - coordinator.root().frontier) as usize);
        if budget == 0 {
            return Err(Error::Limit("no Qwen greedy decisions admitted".into()));
        }
        let steps = budget.min(proposals.len().saturating_add(1));
        let mut sequence = coordinator.begin_host_sequence()?;
        let mut tokens = Vec::with_capacity(steps);
        let mut matched = 0;
        let mut stopped = false;
        for position in 0..steps {
            let prior = sequence.prior().unwrap_or_else(|| coordinator.root());
            let attempt = coordinator.next_sequence_attempt(&sequence)?;
            let next = if let Some(head) = head {
                let step =
                    self.prepare_greedy_from(coordinator, prior, attempt, pending_input, head)?;
                let next = step.output.token;
                let payload = encode_greedy(step.output);
                step.stage_readout(coordinator, &mut sequence, payload)?;
                next
            } else {
                let step = self
                    .prepare_token_from(
                        coordinator,
                        prior,
                        attempt,
                        pending_input,
                        TokenReadout::Logits,
                    )?
                    .step;
                let (next, _) = greedy_finite(step.output())?;
                let payload = encode(step.output())?;
                step.stage_readout(coordinator, &mut sequence, payload)?;
                next
            };
            tokens.push(next);
            let accepted = proposals.get(position) == Some(&next);
            matched += usize::from(accepted);
            stopped = stop_ids.contains(&next);
            if stopped || !accepted {
                break;
            }
            pending_input = next;
        }
        self.check_cancelled()?;
        Ok(PreparedGreedy {
            _math: self.math,
            cancelled: self.cancelled,
            sequence,
            tokens,
            matched,
            stopped,
        })
    }
}
