//! FlashInfer pointer resolution and launch stay inside the original CUDA actor.

use super::{attention_library::ProviderLibrary, *};
use crate::owned_command::{Bf16FlashInferDecode, Bf16FlashInferDecodeBindings, OwnedCudaQueue};
use std::path::Path;

type Launch = unsafe extern "C" fn(
    q: *mut c_void,
    k: *mut c_void,
    v: *mut c_void,
    out: *mut c_void,
    tmp: *mut c_void,
    status: *mut u32,
    kv_len: i32,
    query_heads: i32,
    kv_heads: i32,
    scale: f32,
    max_chunks: u32,
    stream: CUstream,
) -> i32;

type Compatible = unsafe extern "C" fn(i32, i32, i32, *mut u32) -> i32;

/// Queue-bound FlashInfer decode plan. Retain through GPU completion or quarantine.
#[derive(Debug)]
pub struct FlashInferLibrary {
    provider: ProviderLibrary<Launch, Compatible>,
    queue: Arc<OwnedCudaQueue>,
    capacity: usize,
    query_heads: usize,
    kv_heads: usize,
    max_chunks: u32,
}

impl FlashInferLibrary {
    /// Load the v2 provider and prepare once on the original actor's context.
    ///
    /// # Safety
    /// Trust the library, its dependencies, initializers, finalizers and both v2 C ABIs.
    /// The probe must finish synchronously without launching work, retaining its output
    /// pointer or replacing the current context. Launch must respect the prepared chunk bound.
    pub unsafe fn prepare(
        path: &Path,
        queue: &Arc<OwnedCudaQueue>,
        operation: Bf16FlashInferDecode,
    ) -> Result<Self, ServerError> {
        let provider: ProviderLibrary<Launch, Compatible> = unsafe {
            ProviderLibrary::load(
                path,
                c"zg_flashinfer_bf16_hdim256_decode_v2",
                c"zg_flashinfer_bf16_hdim256_decode_compatible_v2",
            )
        }?;
        let capacity = operation.capacity();
        let query_heads = operation.query_heads();
        let kv_heads = operation.kv_heads();
        let mut max_chunks = 0;
        provider.check_compatible(queue, "FlashInfer decode", |probe| unsafe {
            probe(
                capacity as i32,
                query_heads as i32,
                kv_heads as i32,
                &mut max_chunks,
            )
        })?;
        if !(1..=operation.chunk_bound()).contains(&max_chunks) {
            return Err(failure(
                "FlashInfer provider returned an invalid chunk bound",
            ));
        }
        Ok(Self {
            provider,
            queue: Arc::clone(queue),
            capacity,
            query_heads,
            kv_heads,
            max_chunks,
        })
    }

    pub(crate) fn require_plan(
        &self,
        queue: &OwnedCudaQueue,
        operation: Bf16FlashInferDecode,
    ) -> Result<(), ServerError> {
        if !std::ptr::eq(self.queue.as_ref(), queue)
            || self.capacity != operation.capacity()
            || self.query_heads != operation.query_heads()
            || self.kv_heads != operation.kv_heads()
        {
            return Err(failure(
                "FlashInfer queue or geometry differs from prepared plan",
            ));
        }
        Ok(())
    }
}

fn failure(message: impl Into<String>) -> ServerError {
    ServerError::graph_state(message)
}

impl CudaServer {
    pub(crate) fn enqueue_owned_flashinfer_decode(
        &mut self,
        library: &FlashInferLibrary,
        stream: StreamId,
        operation: Bf16FlashInferDecode,
        bindings: Bf16FlashInferDecodeBindings,
    ) -> Result<(), ServerError> {
        let sizes = operation.sizes()?;
        let native = bindings.handles().map(|handle| handle.clone().binding());
        let mut written = self.write_set();
        written.extend(native[3..].iter().cloned()); // output, scratch, status
        // Check the carried status before the write scope replaces its producer claim.
        let reads = [&native[0], &native[1], &native[2], &native[5]];
        if let Err(error) = self.streams.ensure_written(reads.into_iter()) {
            failed_writing(self, stream, written, error.clone());
            return Err(error);
        }

        ExecuteScope::over(self, stream, written)
            .execute(move |server| {
                let mut command = server.command(stream, native.iter())?;
                if command.stream().capturing.is_recording() {
                    return Err(failure("FlashInfer decode graph capture is not qualified"));
                }

                let mut resources = [(0_u64, 0_u64); 6];
                for (index, (binding, bytes)) in native.into_iter().zip(sizes).enumerate() {
                    let resource = command.resource(binding)?;
                    let alignment = if index == 5 { 4 } else { 16 };
                    if resource.size != bytes as u64
                        || resource.ptr == 0
                        || !resource.ptr.is_multiple_of(alignment)
                    {
                        return Err(failure(format!(
                            "FlashInfer binding {index} native extent/alignment differs"
                        )));
                    }
                    resources[index] = (
                        resource.ptr,
                        resource
                            .ptr
                            .checked_add(resource.size)
                            .ok_or_else(|| failure("FlashInfer binding address overflow"))?,
                    );
                }

                for left in 0..resources.len() {
                    for right in left + 1..resources.len() {
                        if resources[left].0 < resources[right].1
                            && resources[right].0 < resources[left].1
                        {
                            return Err(failure("FlashInfer bindings alias"));
                        }
                    }
                }

                let status = unsafe {
                    (library.provider.launch)(
                        resources[0].0 as *mut c_void,
                        resources[1].0 as *mut c_void,
                        resources[2].0 as *mut c_void,
                        resources[3].0 as *mut c_void,
                        resources[4].0 as *mut c_void,
                        resources[5].0 as *mut u32,
                        i32::try_from(operation.kv_len())
                            .map_err(|_| failure("FlashInfer KV length exceeds i32"))?,
                        i32::try_from(operation.query_heads())
                            .map_err(|_| failure("FlashInfer query heads exceed i32"))?,
                        i32::try_from(operation.kv_heads())
                            .map_err(|_| failure("FlashInfer KV heads exceed i32"))?,
                        operation.scale(),
                        library.max_chunks,
                        command.stream().sys,
                    )
                };
                if status != 0 {
                    return Err(failure(format!(
                        "FlashInfer decode launch returned CUDA status {status}"
                    )));
                }
                Ok(())
            })
            .into_result()
    }
}
