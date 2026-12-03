//! Single-request FlashInfer decode command on the original CUDA actor.

use super::OwnedCudaQueue;
use crate::FlashInferLibrary;
use cubecl_core::server::{Handle, ServerError};

pub const FLASHINFER_DECODE_SCRATCH_BYTES: usize = 32 * 1024 * 1024;
const MIN_CHUNK: usize = 256;
const WIDTH: usize = 256;

fn failure(message: impl Into<String>) -> ServerError {
    ServerError::graph_state(message)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlashInferDecodeKind {
    SimtV2,
    Sm86MmaV3,
}

/// Cold capacity-wide physical plan. Only the visible KV length varies per call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bf16FlashInferDecode {
    kind: FlashInferDecodeKind,
    pub(crate) capacity: usize,
    pub(crate) query_heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) scale: f32,
    scratch_bytes: usize,
}

impl Bf16FlashInferDecode {
    pub fn new(
        kind: FlashInferDecodeKind,
        capacity: usize,
        query_heads: usize,
        kv_heads: usize,
        scale: f32,
    ) -> Result<Self, ServerError> {
        if capacity == 0
            || capacity > i32::MAX as usize
            || query_heads == 0
            || kv_heads == 0
            || !query_heads.is_multiple_of(kv_heads)
            || !(scale * std::f32::consts::LOG2_E).is_finite()
            || scale <= 0.0
        {
            return Err(failure("FlashInfer BF16/head-256 decode geometry"));
        }
        let group = query_heads / kv_heads;
        let max_rows = u32::MAX as usize / WIDTH / kv_heads;
        let scratch_bytes = match kind {
            FlashInferDecodeKind::Sm86MmaV3 => {
                // Padded MMA tile addresses also have to fit FlashInfer's u32 NHD offsets.
                if kv_heads > u16::MAX as usize || group != 4 || capacity + 64 > max_rows {
                    return Err(failure("FlashInfer SM86 MMA GQA4/padded index extent"));
                }
                0
            }
            FlashInferDecodeKind::SimtV2 => {
                if query_heads > u16::MAX as usize
                    || !matches!(group, 1 | 2 | 3 | 4 | 6 | 8 | 16)
                    || capacity > max_rows
                {
                    return Err(failure("FlashInfer SIMT GQA/index extent"));
                }
                // Non-null tmp even when unpartitioned; otherwise BF16 heads + F32 LSE per chunk.
                if capacity <= MIN_CHUNK {
                    16
                } else {
                    capacity
                        .div_ceil(MIN_CHUNK)
                        .checked_mul(query_heads)
                        .and_then(|n| n.checked_mul(WIDTH * 2 + 4))
                        .and_then(|n| n.checked_next_multiple_of(16))
                        .filter(|&n| n <= FLASHINFER_DECODE_SCRATCH_BYTES)
                        .ok_or_else(|| failure("FlashInfer partition workspace exceeds capacity"))?
                }
            }
        };
        Ok(Self {
            kind,
            capacity,
            query_heads,
            kv_heads,
            scale,
            scratch_bytes,
        })
    }

    pub fn kind(self) -> FlashInferDecodeKind {
        self.kind
    }

    pub fn scratch_bytes(self) -> usize {
        self.scratch_bytes
    }

    pub(crate) fn chunk_bound(self) -> u32 {
        self.capacity.div_ceil(MIN_CHUNK) as u32
    }

    fn launch_count(self, kv_len: usize) -> Result<usize, ServerError> {
        if !(1..=self.capacity).contains(&kv_len) {
            return Err(failure("FlashInfer KV length outside prepared capacity"));
        }
        Ok(1 + usize::from(self.kind == FlashInferDecodeKind::SimtV2 && kv_len > MIN_CHUNK))
    }

    pub(crate) fn sizes(self) -> [u64; 6] {
        let q = self.query_heads as u64 * WIDTH as u64 * 2;
        let kv = self.capacity as u64 * self.kv_heads as u64 * WIDTH as u64 * 2;
        [
            q,
            kv,
            kv,
            q,
            size_of::<u32>() as u64,
            self.scratch_bytes as u64,
        ]
    }
}

#[derive(Clone, Debug)]
pub struct Bf16FlashInferDecodeBindings {
    pub query: Handle,
    pub keys: Handle,
    pub values: Handle,
    pub output: Handle,
    /// Initialized status word. The provider ORs in faults from visible raw scores.
    pub status: Handle,
    /// Required for SIMT v2, absent for MMA v3.
    pub scratch: Option<Handle>,
}

impl Bf16FlashInferDecodeBindings {
    pub(crate) fn required(&self) -> [&Handle; 5] {
        [
            &self.query,
            &self.keys,
            &self.values,
            &self.output,
            &self.status,
        ]
    }
}

impl OwnedCudaQueue {
    /// Enqueue on the prepared queue; returns the number of provider launches.
    ///
    /// # Safety
    /// Retain the prepared library, original allocations and their submission owner until
    /// actual CUDA completion, or quarantine them together. Query/K/V are initialized reads;
    /// output and any scratch are exclusive writes, status an initialized read-modify-write word.
    pub unsafe fn enqueue_bf16_flashinfer_decode(
        &self,
        library: &FlashInferLibrary,
        kv_len: usize,
        bindings: Bf16FlashInferDecodeBindings,
    ) -> Result<usize, ServerError> {
        library.require_queue(self)?;
        let plan = library.plan();
        let count = plan.launch_count(kv_len)?;
        if bindings.scratch.is_some() != (plan.scratch_bytes() != 0) {
            return Err(failure("FlashInfer scratch differs from prepared ABI"));
        }
        let handles = bindings.required().into_iter().chain(&bindings.scratch);
        for (index, (handle, bytes)) in handles.zip(plan.sizes()).enumerate() {
            // The actor orders same-service producer streams on the prepared launch queue.
            if handle.service != self.service_id() || handle.size_in_used() != bytes {
                return Err(failure(format!(
                    "FlashInfer binding {index} service/extent differs"
                )));
            }
        }
        let stream = self.stream;
        self.actor
            .submit_blocking(move |server| {
                server.enqueue_owned_flashinfer_decode(library, stream, kv_len as i32, bindings)
            })
            .map_err(|error| failure(format!("FlashInfer original actor: {error:?}")))??;
        Ok(count)
    }
}
