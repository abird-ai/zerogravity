//! Scheduler observations; never source, completion or publication authority.
use crate::model_instance::execution::Completion;
use std::sync::{
    OnceLock,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};
#[derive(Default)]
pub struct WorkStats {
    pub(crate) retirement_error: OnceLock<String>,
    pub(crate) attempted: AtomicU64,
    pub(crate) completed: AtomicU64,
    pub(crate) gpu_forwards: AtomicU64,
    pub(crate) failed: AtomicU64,
    pub(crate) cancelled: AtomicU64,
    pub(crate) active: AtomicUsize,
    pub(crate) peak: AtomicUsize,
    pub(crate) groups: AtomicU64,
    pub(crate) co_scheduled: AtomicU64,
    pub(crate) cold_prefix_waits: AtomicU64,
    pub(crate) cold_prefix_hits: AtomicU64,
    pub(crate) cohort_publications: AtomicU64,
    pub(crate) cohort_rows: AtomicU64,
    pub(crate) kernel_dispatches: AtomicU64,
    pub(crate) model_tokens: AtomicU64,
    pub(crate) committed_roots: AtomicU64,
    pub(crate) fused_batches: AtomicU64,
    pub(crate) fused_state_only_batches: AtomicU64,
    pub(crate) fused_state_only_rows: AtomicU64,
    pub(crate) fused_greedy_batches: AtomicU64,
    pub(crate) cohorts_by_width: [AtomicU64; 6],
    partial_decode_batches: [AtomicU64; 4],
    pub(crate) cohort_admission_refusals: AtomicU64,
    pub(crate) fused_rows: AtomicU64,
    pub(crate) fused_projections: AtomicU64,
    pub(crate) fused_sampler: AtomicU64,
    pub(crate) discarded_cohorts: AtomicU64,
    pub(crate) output_tokens: AtomicU64,
    pub(crate) transcription_requests: AtomicU64,
    pub(crate) translation_requests: AtomicU64,
    pub(crate) transcription_input_tokens: AtomicU64,
    pub(crate) translation_input_tokens: AtomicU64,
    pub(crate) transcription_output_tokens: AtomicU64,
    pub(crate) translation_output_tokens: AtomicU64,
    pub(crate) embedding_requests: AtomicU64,
    pub(crate) embedding_input_tokens: AtomicU64,
    pub(crate) parked: AtomicUsize,
}

/// Original worker observations, reset when the scheduler is replaced.
/// attempted/completed count native work steps, not complete requests. Dispatch
/// and model-token counters retain provider-reported coverage, not hardware telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Counters {
    pub attempted: u64,
    pub completed: u64,
    pub gpu_forwards: u64,
    pub failed: u64,
    pub cancelled: u64,
    pub active: usize,
    pub peak: usize,
    pub groups: u64,
    pub co_scheduled: u64,
    /// Original cold rows deferred once for an exact scoped producer.
    #[serde(default)]
    pub cold_prefix_waits: u64,
    /// Released followers that restored an admitted checkpoint.
    #[serde(default)]
    pub cold_prefix_hits: u64,
    pub cohort_publications: u64,
    pub cohort_rows: u64,
    pub kernel_dispatches: u64,
    pub model_tokens: u64,
    pub committed_roots: u64,
    pub fused_batches: u64,
    pub fused_state_only_batches: u64,
    pub fused_state_only_rows: u64,
    pub fused_greedy_batches: u64,
    pub cohorts_by_width: [u64; 6],
    /// Widths 3, 5, 6, 7. Preserve the existing power-of-two wire counters.
    #[serde(default)]
    pub partial_decode_batches: [u64; 4],
    pub cohort_admission_refusals: u64,
    pub fused_rows: u64,
    pub fused_projections: u64,
    pub fused_sampler: u64,
    pub discarded_cohorts: u64,
    pub output_tokens: u64,
    pub transcription_requests: u64,
    pub translation_requests: u64,
    pub transcription_input_tokens: u64,
    pub translation_input_tokens: u64,
    pub transcription_output_tokens: u64,
    pub translation_output_tokens: u64,
    pub embedding_requests: u64,
    pub embedding_input_tokens: u64,
    pub parked: usize,
}
impl WorkStats {
    pub fn snapshot(&self) -> Counters {
        Counters {
            attempted: self.attempted.load(Ordering::Acquire),
            completed: self.completed.load(Ordering::Acquire),
            gpu_forwards: self.gpu_forwards.load(Ordering::Acquire),
            failed: self.failed.load(Ordering::Acquire),
            cancelled: self.cancelled.load(Ordering::Acquire),
            active: self.active.load(Ordering::Acquire),
            peak: self.peak.load(Ordering::Acquire),
            groups: self.groups.load(Ordering::Acquire),
            co_scheduled: self.co_scheduled.load(Ordering::Acquire),
            cold_prefix_waits: self.cold_prefix_waits.load(Ordering::Acquire),
            cold_prefix_hits: self.cold_prefix_hits.load(Ordering::Acquire),
            cohort_publications: self.cohort_publications.load(Ordering::Acquire),
            cohort_rows: self.cohort_rows.load(Ordering::Acquire),
            kernel_dispatches: self.kernel_dispatches.load(Ordering::Acquire),
            model_tokens: self.model_tokens.load(Ordering::Acquire),
            committed_roots: self.committed_roots.load(Ordering::Acquire),
            fused_batches: self.fused_batches.load(Ordering::Acquire),
            fused_state_only_batches: self.fused_state_only_batches.load(Ordering::Acquire),
            fused_state_only_rows: self.fused_state_only_rows.load(Ordering::Acquire),
            fused_greedy_batches: self.fused_greedy_batches.load(Ordering::Acquire),
            cohorts_by_width: std::array::from_fn(|i| {
                self.cohorts_by_width[i].load(Ordering::Relaxed)
            }),
            partial_decode_batches: std::array::from_fn(|i| {
                self.partial_decode_batches[i].load(Ordering::Relaxed)
            }),
            cohort_admission_refusals: self.cohort_admission_refusals.load(Ordering::Acquire),
            fused_rows: self.fused_rows.load(Ordering::Acquire),
            fused_projections: self.fused_projections.load(Ordering::Acquire),
            fused_sampler: self.fused_sampler.load(Ordering::Acquire),
            discarded_cohorts: self.discarded_cohorts.load(Ordering::Acquire),
            output_tokens: self.output_tokens.load(Ordering::Acquire),
            transcription_requests: self.transcription_requests.load(Ordering::Acquire),
            translation_requests: self.translation_requests.load(Ordering::Acquire),
            transcription_input_tokens: self.transcription_input_tokens.load(Ordering::Acquire),
            translation_input_tokens: self.translation_input_tokens.load(Ordering::Acquire),
            transcription_output_tokens: self.transcription_output_tokens.load(Ordering::Acquire),
            translation_output_tokens: self.translation_output_tokens.load(Ordering::Acquire),
            embedding_requests: self.embedding_requests.load(Ordering::Acquire),
            embedding_input_tokens: self.embedding_input_tokens.load(Ordering::Acquire),
            parked: self.parked.load(Ordering::Acquire),
        }
    }
    pub(crate) fn record(&self, c: Completion) {
        self.gpu_forwards.fetch_add(c.forwards, Ordering::Relaxed);
        self.kernel_dispatches
            .fetch_add(c.dispatches, Ordering::Relaxed);
        self.model_tokens
            .fetch_add(c.model_tokens, Ordering::Relaxed);
        self.committed_roots
            .fetch_add(c.committed_roots, Ordering::Relaxed);
        if c.cohort_width != 0 {
            self.fused_batches.fetch_add(1, Ordering::Relaxed);
            self.fused_rows
                .fetch_add(c.cohort_width as u64, Ordering::Relaxed);
            self.fused_projections
                .fetch_add(c.fused_projections, Ordering::Relaxed);
            self.fused_sampler
                .fetch_add(c.fused_sampler, Ordering::Relaxed);
            if c.state_only {
                self.fused_state_only_batches
                    .fetch_add(1, Ordering::Relaxed);
                self.fused_state_only_rows
                    .fetch_add(c.cohort_width as u64, Ordering::Relaxed);
            } else {
                self.fused_greedy_batches.fetch_add(1, Ordering::Relaxed);
            }
            if zerogravity_core::provider::is_cohort_width(c.cohort_width) {
                self.cohorts_by_width[c.cohort_width.ilog2() as usize - 1]
                    .fetch_add(1, Ordering::Relaxed);
            } else if let Some(i) = [3, 5, 6, 7]
                .iter()
                .position(|&width| width == c.cohort_width)
            {
                self.partial_decode_batches[i].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}
