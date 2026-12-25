//! Private K=1 MTP on the target's existing source-bound coordinator.
use super::*;
use zerogravity_core::numerics::greedy_finite;
use zerogravity_core::resource_arbiter::{AllocationClass, AllocationRequest};

pub(super) const MTP_DOMAIN: (&str, u64) = ("qwen.original.mtp", 0x5157_3824);

impl<'m, 'b, 's> StateBridge<'m, 'b, 's> {
    pub(super) fn require_mtp(&self) -> Result<()> {
        if self.math.mtp_enabled() && self.math.dtype() == Precision::Bf16CpuAvx2Diagnostic {
            Ok(())
        } else {
            Err(Error::Unsupported(
                "Qwen MTP requires bound indexed BF16 AVX2 math".into(),
            ))
        }
    }

    pub(super) fn mtp_bytes(&self, frontier: u64) -> Result<u64> {
        let kv = self
            .math
            .config()
            .state_bytes_for_layers(frontier.saturating_sub(1), 0, 1)?
            .kv;
        let bytes = kv
            .checked_add(self.math.geometry().hidden_size * 4)
            .filter(|size| *size <= MAX_DOMAIN_BYTES as u64)
            .ok_or_else(|| Error::Limit("Qwen MTP domain extent".into()))?;
        Ok(bytes)
    }

    fn mtp_state<'r>(&self, root: &'r StateRoot) -> Result<(&'r [u8], &'r [u8])> {
        let entry = root
            .domains
            .get(MTP_DOMAIN.0)
            .filter(|entry| entry.schema == MTP_DOMAIN.1)
            .ok_or_else(|| Error::State("missing Qwen MTP state".into()))?;
        let bytes = entry.bytes.as_ref();
        if root.frontier == 0 && bytes.is_empty() {
            return Ok((&[], &[]));
        }
        if root.frontier == 0 || bytes.len() as u64 != self.mtp_bytes(root.frontier)? {
            return Err(Error::State("invalid Qwen MTP causal frontier".into()));
        }
        Ok(bytes.split_at(self.math.hidden_width()? * 4))
    }

    pub(super) fn advance_mtp<const ROWS: usize>(
        &self,
        root: &StateRoot,
        next_frontier: u64,
        tokens: [u32; ROWS],
        target: &[Vec<f32>; ROWS],
    ) -> Result<PreparedDomain> {
        // Target frontier t retains normalized h[t-1] and MTP KV for 0..t-1.
        // The row at i combines target h[i] with actual input x[i+1]. There is
        // no MTP row for an unknown input, and nothing to append at target x[0].
        let (tap, history) = self.mtp_state(root)?;
        let mut prior_tap = view_state(tap, tap.len() / 4)?;
        let mut bytes = Vec::with_capacity(self.mtp_bytes(next_frontier)? as usize);
        append_encoded(&mut bytes, &self.math.final_normalized(&target[ROWS - 1])?)?;
        bytes.extend_from_slice(history);
        for (row, token) in tokens.into_iter().enumerate() {
            self.check_cancelled()?;
            if let Some(position) = (root.frontier as usize + row).checked_sub(1) {
                let (k, v) = self.math.mtp_kv_row(&prior_tap, token, position)?;
                append_encoded(&mut bytes, &k)?;
                append_encoded(&mut bytes, &v)?;
            }
            if row + 1 < ROWS {
                prior_tap = Cow::Owned(self.math.final_normalized(&target[row])?);
            }
        }
        Ok(PreparedDomain {
            name: MTP_DOMAIN.0.into(),
            schema: MTP_DOMAIN.1,
            frontier: next_frontier,
            bytes,
        })
    }

    /// The proposed ID is not an output; it must be checked by the target.
    pub fn diagnostic_mtp_prediction_bf16(
        &self,
        coordinator: &TaskCoordinator,
        pending_input: u32,
    ) -> Result<u32> {
        self.require_mtp()?;
        self.check_cancelled()?;
        self.validate_model_owner(coordinator)?;
        let root = coordinator.root();
        let position = root
            .frontier
            .checked_sub(1)
            .ok_or_else(|| Error::State("Qwen MTP has no consumed target tap".into()))?;
        let (tap, history) = self.mtp_state(root)?;
        let g = self.math.geometry();
        // Source activations, score/weight planes, optional history decode and head buffers.
        let scratch = u128::from(self.mtp_bytes(root.frontier)?)
            + 4 * (64 * u128::from(g.hidden_size)
                + 12 * u128::from(self.math.config().intermediate_size())
                + 12 * u128::from(g.num_attention_heads) * u128::from(root.frontier)
                + 4 * u128::from(g.vocab_size));
        let _workspace = self.math.host().admit(&[AllocationRequest {
            kind: AllocationClass::Scratch,
            bytes: u64::try_from(scratch).map_err(|_| Error::Limit("Qwen MTP scratch".into()))?,
        }])?;
        let tap = view_state(tap, tap.len() / 4)?;
        let history = view_state(history, history.len() / 4)?;
        let logits = self
            .math
            .mtp_readout(&tap, pending_input, position as usize, &history)?;
        self.check_cancelled()?;
        greedy_finite(&logits).map(|(id, _)| id)
    }

    /// Private K=1 MTP. Return only verified target packets on publication.
    pub fn prepare_diagnostic_mtp_greedy_bf16(
        &self,
        coordinator: &TaskCoordinator,
        pending_input: u32,
        decision_limit: usize,
        stop_ids: &[u32],
    ) -> Result<PreparedGreedy<'m, 'b, 's>> {
        self.require_mtp()?;
        self.check_cancelled()?;
        self.validate_model_owner(coordinator)?;
        if decision_limit < 2
            || coordinator.root().frontier == 0
            || self.math.dtype().diagnostic_context() - coordinator.root().frontier < 2
        {
            return self.prepare_diagnostic_greedy_bf16(
                coordinator,
                pending_input,
                &[],
                decision_limit,
                stop_ids,
            );
        }
        match self.diagnostic_mtp_prediction_bf16(coordinator, pending_input) {
            Ok(prediction) => self.prepare_diagnostic_paired_greedy_bf16(
                coordinator,
                pending_input,
                &[prediction],
                decision_limit,
                stop_ids,
            ),
            Err(Error::Resource(_)) => self.prepare_diagnostic_greedy_bf16(
                coordinator,
                pending_input,
                &[],
                decision_limit,
                stop_ids,
            ),
            Err(error) => Err(error),
        }
    }
}
