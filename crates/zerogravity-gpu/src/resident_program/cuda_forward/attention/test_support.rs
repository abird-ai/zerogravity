//! Shared physical fixture: the original charged owner, stream and completion path.
use super::{CudaForwardAttention, SingleAttentionBinding, WIDTH};
use crate::{
    cuda::{test_support::CudaDiagnostic, text_forward::Geometry},
    program_kernels::VIEW_OUT_OF_BOUNDS,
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
    attention: Arc<CudaForwardAttention>,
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
        let owner = Arc::new(Self {
            diagnostic,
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
        let data = [
            encode(q),
            encode(k),
            encode(v),
            vec![0xa5; elements * 2],
            VIEW_OUT_OF_BOUNDS.to_le_bytes().to_vec(),
        ];
        let ticket = service.queue().submit(
            service.budget(),
            service.owner().clone(),
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: (self.attention.scratch().map(|l| l.bytes()).sum::<usize>()
                    + data.iter().map(Vec::len).sum::<usize>()) as u64,
            }],
            None,
        )?;
        let mut slot = block_on(ticket.wait())?;
        slot.begin_submission()?;
        let mut init = service.begin_initialization(0)?;
        init.retain_completion_owner(self.clone())?;
        let leases = data
            .iter()
            .map(|bytes| init.upload_bytes(bytes, BufferRole::Scratch))
            .collect::<Result<Vec<_>>>()?;
        drop(block_on(init.complete_sync())?);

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
        let enqueue = match self.attention.provider(phase) {
            #[cfg(feature = "cuda-flash-attn")]
            crate::AttentionProvider::FlashAttentionFa2 => CudaForwardAttention::enqueue_fa2,
            #[cfg(feature = "cuda-flashinfer")]
            crate::AttentionProvider::FlashInferDecode => CudaForwardAttention::enqueue_flashinfer,
            crate::AttentionProvider::Builtin => panic!("expected explicit diagnostic provider"),
        };
        enqueue(
            &self.attention,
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
