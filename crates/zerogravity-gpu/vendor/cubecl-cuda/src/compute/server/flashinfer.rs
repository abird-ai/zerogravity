//! FlashInfer pointer resolution and launch stay inside the original CUDA actor.

use super::{attention_library::ProviderLibrary, *};
use crate::owned_command::{
    Bf16FlashInferDecode, Bf16FlashInferDecodeBindings, FlashInferDecodeKind, OwnedCudaQueue,
};
use std::path::Path;

type SimtLaunch = unsafe extern "C" fn(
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

type MmaLaunch = unsafe extern "C" fn(
    q: *mut c_void,
    k: *mut c_void,
    v: *mut c_void,
    out: *mut c_void,
    status: *mut u32,
    kv_len: i32,
    query_heads: i32,
    kv_heads: i32,
    scale: f32,
    stream: CUstream,
) -> i32;

type SimtCompatible = unsafe extern "C" fn(i32, i32, i32, *mut u32) -> i32;
type MmaCompatible = unsafe extern "C" fn(i32, i32, i32) -> i32;

#[derive(Debug)]
enum PreparedAbi {
    SimtV2 {
        library: ProviderLibrary<SimtLaunch, SimtCompatible>,
        max_chunks: u32,
    },
    Sm86MmaV3(ProviderLibrary<MmaLaunch, MmaCompatible>),
}

/// Queue-bound FlashInfer decode plan. Retain through GPU completion or quarantine.
#[derive(Debug)]
pub struct FlashInferLibrary {
    provider: PreparedAbi,
    queue: Arc<OwnedCudaQueue>,
    plan: Bf16FlashInferDecode,
}

impl FlashInferLibrary {
    /// Resolve only the requested ABI; prepare once on the original actor's context.
    ///
    /// # Safety
    /// Trust the library, its dependencies, initializers, finalizers and versioned C ABIs.
    /// The probe must finish synchronously without launching work, retaining any output
    /// pointer or replacing the current context. V3 must check SM86 MMA compatibility;
    /// v2 launch must respect the prepared chunk bound. Both report visible score faults.
    pub unsafe fn prepare(
        path: &Path,
        queue: &Arc<OwnedCudaQueue>,
        plan: Bf16FlashInferDecode,
    ) -> Result<Self, ServerError> {
        let (cap, q, kv) = (
            plan.capacity as i32,
            plan.query_heads as i32,
            plan.kv_heads as i32,
        );
        let provider = match plan.kind() {
            FlashInferDecodeKind::Sm86MmaV3 => {
                let library: ProviderLibrary<MmaLaunch, MmaCompatible> = unsafe {
                    ProviderLibrary::load(
                        path,
                        c"zg_flashinfer_bf16_hdim256_mma_decode_v3",
                        c"zg_flashinfer_bf16_hdim256_mma_decode_compatible_v3",
                    )
                }?;
                library.check_compatible(
                    queue,
                    "FlashInfer SM86 MMA decode v3",
                    |probe| unsafe { probe(cap, q, kv) },
                )?;
                PreparedAbi::Sm86MmaV3(library)
            }
            FlashInferDecodeKind::SimtV2 => {
                let library: ProviderLibrary<SimtLaunch, SimtCompatible> = unsafe {
                    ProviderLibrary::load(
                        path,
                        c"zg_flashinfer_bf16_hdim256_decode_v2",
                        c"zg_flashinfer_bf16_hdim256_decode_compatible_v2",
                    )
                }?;
                let mut max_chunks = 0;
                library.check_compatible(queue, "FlashInfer SIMT decode v2", |probe| unsafe {
                    probe(cap, q, kv, &mut max_chunks)
                })?;
                if !(1..=plan.chunk_bound()).contains(&max_chunks) {
                    return Err(failure(
                        "FlashInfer provider returned an invalid chunk bound",
                    ));
                }
                PreparedAbi::SimtV2 {
                    library,
                    max_chunks,
                }
            }
        };
        Ok(Self {
            provider,
            queue: Arc::clone(queue),
            plan,
        })
    }

    pub fn plan(&self) -> Bf16FlashInferDecode {
        self.plan
    }

    pub fn require_queue(&self, queue: &OwnedCudaQueue) -> Result<(), ServerError> {
        if !std::ptr::eq(self.queue.as_ref(), queue) {
            return Err(failure("FlashInfer queue differs from prepared plan"));
        }
        Ok(())
    }

    unsafe fn launch(&self, addresses: [u64; 6], kv_len: i32, stream: CUstream) -> i32 {
        let [q, k, v, out, status, tmp] = addresses.map(|ptr| ptr as *mut c_void);
        let (qh, kh, scale) = (
            self.plan.query_heads as i32,
            self.plan.kv_heads as i32,
            self.plan.scale,
        );
        unsafe {
            match &self.provider {
                PreparedAbi::Sm86MmaV3(library) => {
                    (library.launch)(q, k, v, out, status.cast(), kv_len, qh, kh, scale, stream)
                }
                PreparedAbi::SimtV2 {
                    library,
                    max_chunks,
                } => (library.launch)(
                    q,
                    k,
                    v,
                    out,
                    tmp,
                    status.cast(),
                    kv_len,
                    qh,
                    kh,
                    scale,
                    *max_chunks,
                    stream,
                ),
            }
        }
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
        kv_len: i32,
        bindings: Bf16FlashInferDecodeBindings,
    ) -> Result<(), ServerError> {
        let native = bindings.required().map(|handle| handle.clone().binding());
        let scratch = bindings.scratch.map(Handle::binding);
        let mut written = self.write_set();
        written.extend(native[3..].iter().chain(&scratch).cloned()); // output, status, optional tmp
        // Check the carried status before the write scope replaces its producer claim.
        let reads = [&native[0], &native[1], &native[2], &native[4]];
        if let Err(error) = self.streams.ensure_written(reads.into_iter()) {
            failed_writing(self, stream, written, error.clone());
            return Err(error);
        }

        ExecuteScope::over(self, stream, written)
            .execute(move |server| {
                let mut command = server.command(stream, native.iter().chain(&scratch))?;
                if command.stream().capturing.is_recording() {
                    return Err(failure("FlashInfer decode graph capture is not qualified"));
                }

                let mut ranges = [(0_u64, 0_u64); 6];
                let bindings = native.into_iter().chain(scratch).zip(library.plan.sizes());
                for (index, (binding, bytes)) in bindings.enumerate() {
                    let resource = command.resource(binding)?;
                    let alignment = if index == 4 { 4 } else { 16 };
                    if resource.size != bytes
                        || resource.ptr == 0
                        || !resource.ptr.is_multiple_of(alignment)
                    {
                        return Err(failure(format!(
                            "FlashInfer binding {index} native extent/alignment differs"
                        )));
                    }
                    let start = resource.ptr;
                    let end = start
                        .checked_add(bytes)
                        .ok_or_else(|| failure("FlashInfer binding address overflow"))?;
                    if ranges[..index].iter().any(|&(a, b)| start < b && a < end) {
                        return Err(failure("FlashInfer bindings alias"));
                    }
                    ranges[index] = (start, end);
                }
                let status = unsafe {
                    library.launch(ranges.map(|(start, _)| start), kv_len, command.stream().sys)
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
