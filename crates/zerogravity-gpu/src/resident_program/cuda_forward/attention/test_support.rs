//! Shared physical fixture: the original charged owner, stream and completion path.
use super::{CudaForwardAttention, SingleAttentionBinding, WIDTH};
use crate::{
    cuda::{test_support::CudaDiagnostic, text_forward::Geometry},
    program_kernels::VIEW_OUT_OF_BOUNDS,
    resident_leases::ResidentLease,
    resident_program::cuda_forward::attention_plan::CheckedAttentionLibraries,
};
use cubecl::bytes::Bytes;
use futures_lite::future::block_on;
use std::sync::Arc;
use zerogravity_core::{
    Result,
    accelerator::program::InvocationPhase,
    device_events::{
        BufferRole,
        DeviceAccess::{Read, Write},
    },
    resource_arbiter::{AllocationClass, AllocationRequest},
};
pub(super) const QH: usize = 8;
pub(super) const KH: usize = 2;
pub(super) struct ProviderCase {
    diagnostic: CudaDiagnostic,
    status: ResidentLease,
    pub(super) attention: Arc<CudaForwardAttention>,
}
impl ProviderCase {
    pub(super) fn prepare(
        diagnostic: CudaDiagnostic,
        capacity: usize,
        libraries: CheckedAttentionLibraries,
    ) -> Result<Arc<Self>> {
        let service = diagnostic.service.clone();
        let mut init = service.begin_initialization(0)?;
        let attention = CudaForwardAttention::prepare(
            service.clone(),
            &mut init,
            capacity,
            Geometry::qwen35_08(),
            libraries,
        )?;
        let status = init.allocate_empty(size_of::<u32>(), BufferRole::Scratch)?;
        let owner = Arc::new(Self {
            diagnostic,
            status,
            attention,
        });
        init.retain_completion_owner(owner.clone())?;
        drop(block_on(init.complete_sync())?);
        Ok(owner)
    }
    pub(super) fn launch(
        self: &Arc<Self>,
        phase: InvocationPhase,
        rows: usize,
        base: usize,
        q: &[u16],
        k: &[u16],
        v: &[u16],
    ) -> Result<(u32, Bytes)> {
        let service = &self.diagnostic.service;
        let elements = rows * QH * WIDTH;
        assert_eq!(
            (q.len(), k.len(), v.len()),
            (
                elements,
                self.attention.capacity * KH * WIDTH,
                self.attention.capacity * KH * WIDTH
            )
        );
        let encode = |w: &[u16]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
        let data = [encode(q), encode(k), encode(v), vec![0xa5; elements * 2]];
        let ticket = service.queue().submit(
            service.budget(),
            service.owner().clone(),
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: (self.attention.scratch().map(|l| l.bytes()).sum::<usize>()
                    + self.status.bytes()
                    + data.iter().map(Vec::len).sum::<usize>()) as u64,
            }],
            None,
        )?;
        let mut slot = block_on(ticket.wait())?;
        slot.begin_submission()?;
        let mut init = service.begin_initialization(0)?;
        init.retain_completion_owner(self.clone())?;
        let mut leases = data
            .iter()
            .map(|bytes| init.upload_bytes(bytes, BufferRole::Scratch))
            .collect::<Result<Vec<_>>>()?;
        drop(block_on(init.complete_sync())?);
        leases.push(self.status.clone());

        let accesses = leases
            .iter()
            .cloned()
            .zip([Read, Read, Read, Write, Write])
            .chain(
                self.attention
                    .scratch()
                    .cloned()
                    .map(|lease| (lease, Write)),
            )
            .collect::<Vec<_>>();
        let mut flight = service.submit(0, &accesses)?;
        flight.retain_completion_owner(self.clone())?;
        service.client().write(
            &self.status.handle(),
            Bytes::from_bytes_vec(VIEW_OUT_OF_BOUNDS.to_le_bytes().to_vec()),
        );
        let provider = self.attention.provider(phase);
        assert_ne!(provider, crate::AttentionProvider::Builtin);
        let launches = self.attention.enqueue_bound(
            provider,
            SingleAttentionBinding {
                rows,
                base,
                query_elements: elements,
                keys: leases[1].handle(),
                values: leases[2].handle(),
            },
            service.client(),
            &leases[0].handle(),
            &leases[3].handle(),
            &leases[4],
        )?;
        let expected = match provider {
            #[cfg(feature = "cuda-flashinfer")]
            crate::AttentionProvider::FlashInferDecode(
                cubecl::cuda::FlashInferDecodeKind::SimtV2,
            ) if base >= 256 => 3,
            _ => 2,
        };
        assert_eq!(launches, expected);
        let reads = [
            leases[3].readback(0, elements * 2)?,
            leases[4].readback(0, 4)?,
        ];
        let (ready, actual) =
            block_on(flight.complete_with_readback(&leases[3..], &reads, |_| Ok(())))?;
        drop(ready);
        slot.finish()?;
        let [output, status]: [Bytes; 2] = actual.try_into().unwrap();
        Ok((u32::from_le_bytes(status[..].try_into().unwrap()), output))
    }
}
pub(super) fn word(bytes: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(bytes[2 * i..2 * i + 2].try_into().unwrap())
}

/// Two sparse V lanes straddle BF16 midpoints at the measured row-96 SM86 reciprocal.
pub(super) fn sm86_midpoint(query: &mut [u16], keys: &mut [u16], values: &mut [u16]) {
    query.fill(0);
    keys.fill(0);
    for head in query.chunks_exact_mut(WIDTH) {
        head[0] = 0x3f80;
    }
    for (i, head) in keys.chunks_exact_mut(WIDTH).enumerate() {
        let k = i / KH;
        head[0] = if k == 2 {
            0
        } else if k == 0 || (k >= 64 && k % 8 < 2) {
            0xbc80
        } else {
            0xc500
        }; // -1/64 or -2048
    }
    values.fill(0);
    for head in 0..KH {
        let a = head * WIDTH;
        let b = (2 * KH + head) * WIDTH;
        values[a..a + 2].copy_from_slice(&[0x4193, 0x41af]);
        values[b..b + 2].copy_from_slice(&[0x3d2d, 0xbcbf]);
    }
}

pub(super) fn assert_sm86_midpoint(output: &[u8], local_row: usize) {
    for head in 0..QH {
        let i = (local_row * QH + head) * WIDTH;
        assert_eq!(
            [word(output, i), word(output, i + 1)],
            [0x3fd7, 0x3fff],
            "row 96, head {head}"
        );
    }
}
