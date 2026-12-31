//! Independent one-position roots. Only stateless projections share rows.
use super::*;
use zerogravity_core::identity::SourceIdentity;
use zerogravity_core::numerics::greedy_finite;

/// Unpublished work. The caller retains the source owner through commit or discard.
#[must_use = "dropping a prepared pair leaves both roots unchanged"]
pub struct PreparedCpuPair {
    source: SourceIdentity,
    shared_projections: u64,
    selected: [u32; 2],
    logits: Vec<f32>,
    domains: [Vec<PreparedDomain>; 2],
    // Retain both numerical and serialized readout charges alongside state.
    drafts: [TaskDraft; 2],
}

impl PreparedCpuPair {
    /// Completed two-row matrix projections, not physical dispatches.
    pub fn shared_projections(&self) -> u64 {
        self.shared_projections
    }

    /// Full vocabulary in the same row order as the input sessions.
    pub fn logits(&self) -> [&[f32]; 2] {
        let (first, second) = self.logits.split_at(self.logits.len() / 2);
        [first, second]
    }

    pub(in crate::reference) fn publish(
        self,
        [first, second]: [&mut TaskCoordinator; 2],
        cancelled: [&AtomicBool; 2],
    ) -> Result<Option<[u32; 2]>> {
        let cancelled = || cancelled.iter().any(|flag| flag.load(Ordering::Acquire));
        if cancelled() {
            return Ok(None);
        }
        let [a, b] = self.logits();
        let payloads = [encode(a)?, encode(b)?];
        // Staging either row releases its numerical readout charge.
        drop(self.logits);
        let [draft_a, draft_b] = self.drafts;
        let [domains_a, domains_b] = self.domains;
        let [payload_a, payload_b] = payloads;
        let a = first.stage_source_bound_output(self.source, draft_a, domains_a, payload_a)?;
        let b = second.stage_source_bound_output(self.source, draft_b, domains_b, payload_b)?;
        if cancelled() {
            return Ok(None);
        }
        let _outputs = [a.commit(), b.commit()];
        Ok(Some(self.selected))
    }
}

impl StateBridge<'_, '_, '_> {
    pub(in crate::reference) fn prepare_decode_pair(
        &self,
        owners: [&TaskCoordinator; 2],
        tokens: [u32; 2],
        cancelled: [&AtomicBool; 2],
    ) -> Result<Option<PreparedCpuPair>> {
        let cancelled = || cancelled.iter().any(|flag| flag.load(Ordering::Acquire));
        if cancelled() {
            return Ok(None);
        }
        if owners[0].coordinator_id() == owners[1].coordinator_id() {
            return Err(Error::State("Qwen decode pair needs distinct roots".into()));
        }
        let plan = |owner: &TaskCoordinator| -> Result<_> {
            self.validate_model_owner(owner)?;
            let attempt = owner.begin_advance(1)?;
            let sizes = self.state_sizes(attempt.frontier(), None)?;
            Ok((attempt, sizes))
        };
        let (first, sizes_a) = plan(owners[0])?;
        let (second, sizes_b) = plan(owners[1])?;
        let frontiers = [first.frontier(), second.frontier()];
        let vocab = self.math.geometry().vocab_size;
        let append = owners.map(|owner| self.indexed_append(owner));
        // Both ordinary workspaces stay live through the shared FFN and head.
        let admit = |[a, b]: [bool; 2]| -> Result<_> {
            Ok([
                self.admit_rows::<1>(owners[0], first.clone(), sizes_a, vocab, a)?,
                self.admit_rows::<1>(owners[1], second.clone(), sizes_b, vocab, b)?,
            ])
        };
        // The first slab alone can crowd out the second owner. Release both
        // optional plans before trying the exact pair, never after evaluation.
        let joint = match admit(append) {
            Err(Error::Resource(_)) if append.contains(&true) => admit([false; 2]),
            result => result,
        };
        let [a, b] = match joint {
            Ok(admitted) => admitted,
            Err(Error::Resource(_)) => return Ok(None),
            Err(err) => return Err(err),
        };
        let append_kv = [a.append_kv, b.append_kv];
        let roots = owners.map(TaskCoordinator::root);
        let mut domains = roots.map(|root| Vec::with_capacity(root.domains.len()));
        let embedded = self.embed_rows(tokens)?;
        let layers = &self.math.geometry().layers;
        let mut shared_projections = 0;
        let last = crate::run_layer_sequence(layers, Some(embedded), |layer, _, residual| {
            let Some(mut residual) = residual.filter(|_| !cancelled()) else {
                return Ok(None);
            };
            for (row, hidden) in residual.iter_mut().enumerate() {
                let ([attention], mut proposed) = self.prepare_layer_rows::<1>(
                    layer,
                    roots[row],
                    [hidden.as_slice()],
                    frontiers[row],
                    LayerRequest {
                        keep_output: true,
                        append_kv: append_kv[row],
                        earlier: &mut [],
                    },
                    None,
                )?;
                domains[row].append(&mut proposed);
                *hidden = self.math.residual_add(hidden, &attention)?;
            }
            let output = self.math.propose_ffn_rows::<2>(
                layer,
                residual.each_ref().map(Vec::as_slice),
                None,
            )?;
            shared_projections += 3; // gate, up and down
            Ok(Some(output))
        })?;
        let Some(last) = last.filter(|_| !cancelled()) else {
            return Ok(None);
        };
        Self::validate_proposal(roots[0], &domains[0], a.proposal_bytes)?;
        Self::validate_proposal(roots[1], &domains[1], b.proposal_bytes)?;
        let logits = self
            .math
            .final_logits_rows::<2>(last.each_ref().map(Vec::as_slice))?;
        let (first, second) = logits.split_at(logits.len() / 2);
        let selected = [greedy_finite(first)?.0, greedy_finite(second)?.0];
        // Return completed work even if cancellation arrived during the head.
        // Publication fences both requests again before installing either root.
        Ok(Some(PreparedCpuPair {
            source: self.math.source_identity(),
            shared_projections: shared_projections + 1,
            selected,
            logits,
            domains,
            drafts: [a.draft, b.draft],
        }))
    }
}
