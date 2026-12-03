//! Single-request FlashInfer decode command on the original CUDA actor.
//! Raw pointers and the physical CUDA stream never cross this module boundary.

use super::OwnedCudaQueue;
use crate::FlashInferLibrary;
use cubecl_core::server::{Handle, ServerError};

pub const FLASHINFER_DECODE_SCRATCH_BYTES: usize = 32 * 1024 * 1024;

fn failure(message: impl Into<String>) -> ServerError {
    ServerError::graph_state(message)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bf16FlashInferDecode {
    kv_len: usize,
    capacity: usize,
    query_heads: usize,
    kv_heads: usize,
    scale: f32,
    scratch_bytes: usize,
}

impl Bf16FlashInferDecode {
    pub fn new(
        kv_len: usize,
        capacity: usize,
        query_heads: usize,
        kv_heads: usize,
        scale: f32,
    ) -> Result<Self, ServerError> {
        if kv_len == 0
            || capacity == 0
            || kv_len > capacity
            || query_heads == 0
            || kv_heads == 0
            || capacity > i32::MAX as usize
            || query_heads > u16::MAX as usize
            || !query_heads.is_multiple_of(kv_heads)
            || !matches!(query_heads / kv_heads, 1 | 2 | 3 | 4 | 6 | 8 | 16)
            // The pinned kernel indexes NHD elements with u32 offsets.
            || capacity > (u32::MAX as usize / 256 / kv_heads)
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Err(failure("FlashInfer BF16/head-256 decode geometry"));
        }
        // The v1 ABI requires a non-null tmp. The unpartitioned kernel does not use it.
        // Partitioned decode writes BF16 output + F32 LSE per chunk and query head.
        let scratch_bytes = if capacity <= 256 {
            16
        } else {
            capacity
                .div_ceil(256)
                .checked_mul(query_heads)
                .and_then(|n| n.checked_mul(256 * 2 + 4))
                .and_then(|n| n.checked_next_multiple_of(16))
                .filter(|&n| n <= FLASHINFER_DECODE_SCRATCH_BYTES)
                .ok_or_else(|| failure("FlashInfer partition workspace exceeds capacity"))?
        };
        Ok(Self {
            kv_len,
            capacity,
            query_heads,
            kv_heads,
            scale,
            scratch_bytes,
        })
    }

    /// Capacity-wide reservation, reused by every decode on this plan.
    pub fn scratch_bytes(self) -> usize {
        self.scratch_bytes
    }

    pub(crate) fn capacity(self) -> usize {
        self.capacity
    }
    pub(crate) fn kv_len(self) -> usize {
        self.kv_len
    }
    pub(crate) fn query_heads(self) -> usize {
        self.query_heads
    }
    pub(crate) fn kv_heads(self) -> usize {
        self.kv_heads
    }
    pub(crate) fn scale(self) -> f32 {
        self.scale
    }

    pub(crate) fn sizes(self) -> Result<[usize; 5], ServerError> {
        const WIDTH: usize = 256;
        let q = self
            .query_heads
            .checked_mul(WIDTH)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| failure("FlashInfer query byte extent"))?;
        let kv = self
            .capacity
            .checked_mul(self.kv_heads)
            .and_then(|n| n.checked_mul(WIDTH))
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| failure("FlashInfer KV byte extent"))?;
        Ok([q, kv, kv, q, self.scratch_bytes])
    }
}

#[derive(Clone, Debug)]
pub struct Bf16FlashInferDecodeBindings {
    pub query: Handle,
    pub keys: Handle,
    pub values: Handle,
    pub output: Handle,
    pub scratch: Handle,
}

impl Bf16FlashInferDecodeBindings {
    pub(crate) fn handles(&self) -> [&Handle; 5] {
        [
            &self.query,
            &self.keys,
            &self.values,
            &self.output,
            &self.scratch,
        ]
    }
}

impl OwnedCudaQueue {
    /// Enqueue one BF16/head-256 NHD FlashInfer decode on this queue.
    ///
    /// # Safety
    ///
    /// The caller must check `library` for compatibility on this queue before use and retain it,
    /// the original allocations and their submission owner until actual CUDA completion.
    /// If completion is unknown, quarantine them together. Query/K/V are initialized reads;
    /// output/scratch are exclusive writable views for this submission.
    pub unsafe fn enqueue_bf16_flashinfer_decode(
        &self,
        library: &FlashInferLibrary,
        operation: Bf16FlashInferDecode,
        bindings: Bf16FlashInferDecodeBindings,
    ) -> Result<(), ServerError> {
        let sizes = operation.sizes()?;
        for (index, (handle, bytes)) in bindings.handles().into_iter().zip(sizes).enumerate() {
            if handle.service != self.service_id() || handle.size_in_used() != bytes as u64 {
                return Err(failure(format!(
                    "FlashInfer binding {index} service/extent differs"
                )));
            }
        }
        let stream = self.stream;
        self.actor
            .submit_blocking(move |server| {
                server.enqueue_owned_flashinfer_decode(library, stream, operation, bindings)
            })
            .map_err(|error| failure(format!("FlashInfer original actor: {error:?}")))?
    }
}
