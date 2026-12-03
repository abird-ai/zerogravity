#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <flashinfer/attention/decode.cuh>
#include <flashinfer/attention/variants.cuh>

using namespace flashinfer;

struct ZgFlashInferDecodeParams {
  using DTypeQ = nv_bfloat16;
  using DTypeKV = nv_bfloat16;
  using DTypeO = nv_bfloat16;
  using IdType = int32_t;

  DTypeQ* q;
  DTypeKV* k;
  DTypeKV* v;
  DTypeO* o;
  float* lse;
  uint32_t* status;
  float* maybe_alibi_slopes;
  double logits_soft_cap;
  double sm_scale;
  double rope_rcp_scale;
  double rope_rcp_theta;

  uint32_t kv_len;
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  uint32_t q_stride_n;
  uint32_t q_stride_h;
  uint32_t kv_stride_n;
  uint32_t kv_stride_h;
  int32_t window_left;
  uint32_t kv_chunk_size;

  __host__ __device__ __forceinline__ uint32_t get_qo_len(uint32_t) const { return 1; }
  __host__ __device__ __forceinline__ uint32_t get_kv_len(uint32_t) const { return kv_len; }
};

#ifdef _WIN32
#define ZG_EXPORT extern "C" __declspec(dllexport)
#else
#define ZG_EXPORT extern "C" __attribute__((visibility("default")))
#endif

using Default = DefaultAttention<false, false, false, false>;

struct CheckedAttention : Default {
  using Default::Default;
  REGISTER_LOGITS_TRANSFORM(params, logits, batch_idx, qo_idx, kv_idx, qo_head_idx, kv_head_idx, {
    // compute_qk supplies the warp-reduced, unscaled score and absolute key index.
    // A padded slot in this CTA can still be a real key in the next partition.
    if (threadIdx.x == 0 && !isfinite(logits) && kv_idx < params.kv_len &&
        kv_idx - blockIdx.x * params.kv_chunk_size < params.kv_chunk_size) {
      atomicOr(params.status, 0x2u);
    }
    return Default::LogitsTransform(params, logits, batch_idx, qo_idx, kv_idx, qo_head_idx,
                                    kv_head_idx);
  })
};

constexpr unsigned dim = 256, vec = 8, x = dim / vec, min_chunk = 256;
static_assert(x == 32);  // One warp per reduced score.

static bool valid_geometry(int capacity, int q_heads, int kv_heads) {
  // NHD u32 element offsets; query heads also index the merge grid's y dimension.
  return capacity > 0 && kv_heads > 0 && q_heads > 0 && q_heads <= UINT16_MAX &&
         q_heads % kv_heads == 0 && uint64_t(capacity) * kv_heads <= UINT32_MAX / dim;
}

static bool workspace_fits(unsigned chunks, unsigned q_heads) {
  return uint64_t(chunks) * q_heads * (dim * sizeof(nv_bfloat16) + sizeof(float)) <= 32U * 1024 * 1024;
}

struct Kernel {
  const void* entry;
  dim3 block;
  unsigned smem;

  cudaError_t prepare(const cudaDeviceProp& device) const {
    cudaFuncAttributes attrs{};
    auto status = cudaFuncGetAttributes(&attrs, entry);
    if (status != cudaSuccess) return status;
    if (block.x * block.y * block.z > unsigned(attrs.maxThreadsPerBlock) ||
        smem + attrs.sharedSizeBytes > device.sharedMemPerBlockOptin) return cudaErrorNotSupported;
    return cudaFuncSetAttribute(entry, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  }

  cudaError_t launch(dim3 grid, void** args, cudaStream_t stream) const {
    return cudaLaunchKernel(entry, grid, block, args, smem, stream);
  }
};

// SingleDecodeWithKVCacheDispatched (BF16, dim 256, SM80+), separating cold setup from launch.
template<unsigned Group, class F>
static cudaError_t with_decode_kernel(F f) {
  constexpr unsigned threads = std::max(get_heuristic_num_threads(Group, sizeof(nv_bfloat16)), x * Group);
  constexpr unsigned z = threads / (x * Group), tile = Group == 1 ? 8 : 1, stages = 2;
  constexpr unsigned smem = std::max(2 * stages * tile * dim * sizeof(nv_bfloat16), dim * sizeof(float))
                            * Group * z + 2 * Group * z * sizeof(float);
  auto kernel = SingleDecodeWithKVCacheKernel<PosEncodingMode::kNone, stages, tile, vec,
                                              x, Group, z, CheckedAttention, ZgFlashInferDecodeParams>;
  return f(Kernel{(const void*)kernel, dim3(x, Group, z), smem}, threads);
}

template<class F>
static cudaError_t dispatch_decode(unsigned group, F f) {
  try {
    DISPATCH_GQA_GROUP_SIZE(group, GROUP, { return with_decode_kernel<GROUP>(f); });
  } catch (...) {
    return cudaErrorNotSupported;
  }
}

static Kernel merge_kernel() {
  // MergeStates: one query row, so num_index_sets >= seq_len even with just one chunk.
  constexpr unsigned threads = 128, y = threads / x, stages = 4;
  auto kernel = MergeStatesLargeNumIndexSetsKernel<vec, x, y, stages, nv_bfloat16, nv_bfloat16>;
  return {(const void*)kernel, dim3(x, y), stages * y * dim * sizeof(nv_bfloat16) + threads * sizeof(float)};
}

ZG_EXPORT int zg_flashinfer_bf16_hdim256_decode_compatible_v2(
    int capacity, int q_heads, int kv_heads, uint32_t* max_chunks) {
  if (!max_chunks || (uintptr_t(max_chunks) & 3) || !valid_geometry(capacity, q_heads, kv_heads))
    return (int)cudaErrorInvalidValue;
  CUdevice current;
  auto context_status = cuCtxGetDevice(&current);  // Never select or create a context.
  if (context_status != CUDA_SUCCESS) return (int)context_status;
  cudaDeviceProp device{};
  auto status = cudaGetDeviceProperties(&device, current);
  if (status != cudaSuccess) return (int)status;
  if (device.major < 8) return (int)cudaErrorNotSupported;
  if (kv_heads > device.maxGridSize[1] || (capacity > min_chunk && q_heads > device.maxGridSize[1]))
    return (int)cudaErrorInvalidConfiguration;

  return dispatch_decode(q_heads / kv_heads, [&](Kernel decode, unsigned threads) {
    auto status = decode.prepare(device);
    if (status != cudaSuccess) return status;
    unsigned chunks = 1;
    if (capacity > min_chunk) {
      int blocks_per_sm = 0;
      // Stock occupancy argument is the heuristic thread count (128 for GQA=3, block size 96).
      status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, decode.entry, threads, decode.smem);
      if (status != cudaSuccess) return status;
      uint64_t grid = uint64_t(blocks_per_sm) * device.multiProcessorCount;
      if (grid < unsigned(kv_heads) || grid > UINT32_MAX) return cudaErrorNotSupported;
      chunks = std::min(uint32_t(grid) / kv_heads, ceil_div(unsigned(capacity), min_chunk));
      if (!workspace_fits(chunks, q_heads)) return cudaErrorInvalidValue;
      status = merge_kernel().prepare(device);
      if (status != cudaSuccess) return status;
    }
    *max_chunks = chunks;
    return cudaSuccess;
  });
}

ZG_EXPORT int zg_flashinfer_bf16_hdim256_decode_v2(
    void* q, void* k, void* v, void* out, void* tmp, uint32_t* status,
    int kv_len, int q_heads, int kv_heads, float sm_scale, uint32_t max_chunks, cudaStream_t stream) {
  if (!q || !k || !v || !out || !tmp || !status || !stream ||
      ((uintptr_t(q) | uintptr_t(k) | uintptr_t(v) | uintptr_t(out) | uintptr_t(tmp)) & 15) ||
      (uintptr_t(status) & 3) || !valid_geometry(kv_len, q_heads, kv_heads) ||
      !(sm_scale > 0.0f) || !std::isfinite(sm_scale * math::log2e) || !max_chunks ||
      (kv_len > min_chunk && !workspace_fits(max_chunks, q_heads))) return (int)cudaErrorInvalidValue;

  ZgFlashInferDecodeParams p{};
  p.q = static_cast<nv_bfloat16*>(q);
  p.k = static_cast<nv_bfloat16*>(k);
  p.v = static_cast<nv_bfloat16*>(v);
  p.o = static_cast<nv_bfloat16*>(out);
  p.status = status;
  p.sm_scale = sm_scale;
  p.kv_len = kv_len;
  p.num_qo_heads = q_heads;
  p.num_kv_heads = kv_heads;
  p.q_stride_n = p.num_qo_heads * dim;
  p.q_stride_h = dim;
  p.kv_stride_n = p.num_kv_heads * dim;
  p.kv_stride_h = dim;
  p.window_left = -1;
  p.kv_chunk_size = p.kv_len;

  auto final_out = p.o;
  float* final_lse = nullptr;
  bool partition = p.kv_len > min_chunk;
  uint32_t chunks = 1;
  if (partition) {
    // Clipping the occupancy limit at ceil(capacity / 256) cannot increase this chunk size:
    // when clipped, ceil(kv_len / max_chunks) <= 256 for every admitted kv_len.
    p.kv_chunk_size = std::max(ceil_div(p.kv_len, max_chunks), min_chunk);
    chunks = ceil_div(p.kv_len, p.kv_chunk_size);
    p.o = static_cast<nv_bfloat16*>(tmp);
    p.lse = reinterpret_cast<float*>(p.o + chunks * p.num_qo_heads * dim);
  }
  void* args[] = {&p};
  auto result = dispatch_decode(q_heads / kv_heads, [&](Kernel decode, unsigned) {
    return decode.launch(dim3(chunks, kv_heads), args, stream);
  });
  if (result != cudaSuccess || !partition) return result;
  void* merge_args[] = {&p.o, &p.lse, &final_out, &final_lse, &chunks, &p.num_qo_heads};
  return merge_kernel().launch(dim3(1, q_heads), merge_args, stream);
}
