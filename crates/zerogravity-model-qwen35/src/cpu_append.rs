//! Exclusive CPU serving. No snapshots, escaping proposals or rewinds: an
//! AppendDraft moves the KV row lists and rolls back only their new suffix.
use super::{Error, KvSlabs, LayerState, LoadedQwenModel, QwenDenseCpu, Result, StateSpec};
use std::sync::{Arc, atomic::AtomicBool};
use zerogravity_core::resource_arbiter::{GlobalResourceLease, TransferAdmission};

pub struct CpuAppendSession(QwenDenseCpu);

impl LoadedQwenModel {
    /// Yield between projection tiles when sharing a worker with other sessions.
    pub fn cpu_prefill_quantum(&self) -> usize {
        let (span, projection) = self.prompt_tiles(super::GgufArithmetic::Ggml);
        span.min(projection)
    }

    /// An exclusive resident turn can keep several full tiles in the layer
    /// workspace. GGML reductions still split at logical batch boundaries.
    pub fn cpu_prefill_rows(&self) -> usize {
        #[cfg(all(feature = "cache", target_os = "linux"))]
        if self.gguf_windows().is_some() {
            return self.cpu_prefill_quantum();
        }
        let (span, projection) = self.prompt_tiles(super::GgufArithmetic::Ggml);
        span - span % projection.min(span)
    }

    /// One KV history, two recurrent banks and the peak untraced workspace.
    /// The source owns its zero template independently of all live sessions.
    pub fn cpu_append_bytes(&self, context: usize) -> Result<u64> {
        let root = self.cpu_root_bytes(context)?;
        let recurrent = StateSpec::initial_bytes(&self.state_specs);
        let n = context as u128;
        let mut bytes = root as u128 + u128::from(recurrent);
        for spec in &self.state_specs {
            if let StateSpec::Full { kv_width } = *spec {
                // The logical root already includes payload bytes, not owners.
                let overhead = KvSlabs::row_bytes(kv_width as u64) - 4 * kv_width as u128;
                bytes += 2 * n * overhead;
            }
        }
        // Prompt tiles fit the fixed scratch allowance. Also cover one full
        // attention row's four planes and simultaneous old/new logits.
        let attention = 4 * n.next_multiple_of(32) * u128::from(self.geometry.num_attention_heads);
        let logits = 2 * u128::from(self.geometry.vocab_size);
        bytes +=
            QwenDenseCpu::SCRATCH_BYTES as u128 + (attention + logits) * size_of::<f32>() as u128;
        u64::try_from(bytes).map_err(|_| Error::Limit("CPU append envelope overflow".into()))
    }

    /// Caller retains this session's exclusive lease until the last readout
    /// and session state retire. Check the physical domain before allocation.
    pub fn new_admitted_append(
        self: &Arc<Self>,
        context: usize,
        admission: &TransferAdmission,
        charge: &GlobalResourceLease,
    ) -> Result<CpuAppendSession> {
        let available = charge.bytes_in_domain(&admission.arbiter, &admission.resource)?;
        let required = self.cpu_append_bytes(context)?;
        if available < required {
            return Err(Error::resource(
                "host",
                "CPU append session",
                required,
                available,
            ));
        }
        let mut session = self.new_session()?;
        session.max_state_bytes = self.cpu_root_bytes(context)?;
        for layer in &mut session.state.layers {
            if let LayerState::Full { keys, values } = layer {
                *keys = KvSlabs::try_with_capacity(context)?;
                *values = KvSlabs::try_with_capacity(context)?;
            }
        }
        Ok(CpuAppendSession(session))
    }
}

impl From<QwenDenseCpu> for CpuAppendSession {
    fn from(session: QwenDenseCpu) -> Self {
        Self(session)
    }
}

impl CpuAppendSession {
    pub fn prefill_chunk_without_logits(&mut self, tokens: &[u32]) -> Result<()> {
        self.0.prefill_chunk_without_logits(tokens)
    }

    pub fn prefill_prompt_chunk(
        &mut self,
        tokens: &[u32],
        offset: usize,
        total: usize,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Vec<f32>> {
        self.0
            .prefill_prompt_chunk_cancellable(tokens, offset, total, cancelled)
    }

    pub fn forward(&mut self, token: u32, cancelled: Option<&AtomicBool>) -> Result<Vec<f32>> {
        self.0.forward_cancellable(token, cancelled)
    }
}
