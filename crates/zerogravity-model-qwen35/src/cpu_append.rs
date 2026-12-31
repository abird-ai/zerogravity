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

    /// An exclusive turn can keep several tiles in the layer workspace.
    /// Streamed weights benefit from one scan per logical GGML batch.
    pub fn cpu_prefill_rows(&self) -> usize {
        #[cfg(all(feature = "cache", target_os = "linux"))]
        if self.gguf_windows().is_some() {
            return zerogravity_cpu::ops::GgmlBatch::MICROBATCH_ROWS;
        }
        let (span, projection) = self.prompt_tiles(super::GgufArithmetic::Ggml);
        span - span % projection.min(span)
    }

    // Full layer span plus one activation pack and one striped copy. Fixed
    // session scratch stays available for attention and readout.
    #[cfg(all(feature = "cache", target_os = "linux"))]
    fn window_row_bytes(&self) -> usize {
        let (width, words) = self.prompt_geometry();
        (words + 2 * width) * size_of::<f32>()
    }

    /// Share whole authenticated CPU projections across requests. Leave the
    /// full prompt expansion available in addition to the caller's session,
    /// worker and queue headroom. Never retain lookup-only embeddings.
    #[cfg(all(feature = "cache", target_os = "linux"))]
    pub fn retain_cpu_projections(&self, spare: usize, cancelled: &AtomicBool) -> Result<usize> {
        let prompt = self
            .window_row_bytes()
            .saturating_mul(self.cpu_prefill_rows());
        let output = if self.weights.contains("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        self.weights
            .retain_gguf_projections(spare.saturating_sub(prompt), cancelled, |info| {
                info.name == output
                    || crate::source::binding::QwenMatrixRole::gguf_layer_projection(
                        &self.geometry.layers,
                        &info.name,
                    )
                    .is_some()
            })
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
        // Base tiles fit fixed scratch; larger spans acquire a separate lease.
        // Cover one attention row's four planes and simultaneous old/new logits.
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

impl QwenDenseCpu {
    pub(super) fn prefill_tiles(
        &self,
        tokens: usize,
        trace: bool,
    ) -> Result<(usize, usize, Option<GlobalResourceLease>)> {
        if self.kernel.is_some() || trace || tokens == 1 {
            return Ok((1, 1, None));
        }
        let (span, projection) = self.prompt_tiles(self.arithmetic);
        #[cfg(all(feature = "cache", target_os = "linux"))]
        if self.native_ggml()
            && tokens > span
            && let Some(source) = self.gguf_windows()
        {
            use zerogravity_core::resource_arbiter::{AllocationClass, AllocationRequest};
            let host = source.host_admission()?;
            let (width, _) = self.prompt_geometry();
            let row_bytes = self.window_row_bytes();
            let embedding = self.geometry.hidden_size as usize * size_of::<f32>();
            let window = source.projection_tile_bytes().max(width * size_of::<f32>());
            let mut rows = tokens.min(zerogravity_cpu::ops::GgmlBatch::MICROBATCH_ROWS);
            while rows > span {
                let bytes = rows
                    .checked_mul(row_bytes)
                    .ok_or_else(|| Error::Limit("CPU prompt workspace overflow".into()))?;
                let request = AllocationRequest {
                    kind: AllocationClass::Scratch,
                    bytes: bytes as u64,
                };
                // Probe a cold read plus the embedding gather's output, decode
                // row and permutation. Each real operation admits its own bytes.
                match host.admit(&[request]).and_then(|lease| {
                    let _gather = source
                        .reserve_operator_buffers(embedding, embedding + size_of::<[usize; 2]>())?;
                    source.reserve_window_staging([window])?;
                    Ok(lease)
                }) {
                    Ok(lease) => return Ok((rows, projection, Some(lease))),
                    Err(Error::Resource(_)) => rows /= 2,
                    Err(e) => return Err(e),
                }
            }
        }
        Ok((span, projection, None))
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
