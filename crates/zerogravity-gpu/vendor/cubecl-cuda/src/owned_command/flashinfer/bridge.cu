#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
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

using Variant = DefaultAttention<false, false, false, false>;

template<class Kernel>
static cudaError_t check_kernel(const cudaDeviceProp& device, Kernel kernel,
                                int threads, size_t dynamic_smem) {
  cudaFuncAttributes attrs{};
  auto status = cudaFuncGetAttributes(&attrs, kernel);
  if (status != cudaSuccess) return status;
  return threads <= attrs.maxThreadsPerBlock &&
         dynamic_smem + attrs.sharedSizeBytes <= device.sharedMemPerBlockOptin
             ? cudaSuccess : cudaErrorNotSupported;
}

static bool valid_geometry(int capacity, int q_heads, int kv_heads) {
  // uint32_t NHD strides and row * kv_stride_n in SingleDecodeWithKVCacheKernel.
  return capacity > 0 && kv_heads > 0 && q_heads > 0 && q_heads % kv_heads == 0 &&
         unsigned(q_heads) <= UINT32_MAX / 256 &&
         uint64_t(capacity - 1) * kv_heads <= UINT32_MAX / 256;
}

// Mirror the pinned SingleDecodeWithKVCacheDispatched (BF16, dim 256, SM80+).
template<unsigned Group>
static cudaError_t check_decode(const cudaDeviceProp& device, int capacity, int q_heads, int kv_heads) {
  constexpr unsigned dim = 256, vec = 8, x = dim / vec, stages = 2;
  constexpr unsigned threads = std::max(get_heuristic_num_threads(Group, sizeof(nv_bfloat16)), x * Group);
  constexpr unsigned z = threads / (x * Group), tile = Group == 1 ? 8 : 1;
  constexpr size_t smem = std::max(2 * stages * tile * dim * sizeof(nv_bfloat16), dim * sizeof(float))
                          * Group * z + 2 * Group * z * sizeof(float);
  auto kernel = SingleDecodeWithKVCacheKernel<PosEncodingMode::kNone, stages, tile, vec,
                                              x, Group, z, Variant, ZgFlashInferDecodeParams>;
  auto status = check_kernel(device, kernel, x * Group * z, smem);
  if (status != cudaSuccess || capacity <= 256) return status;

  // Same opt-in and occupancy query as partitioned launch. For GQA=3 the
  // launcher's occupancy argument is 128 even though the block has 96 threads.
  status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (status != cudaSuccess) return status;
  int blocks_per_sm = 0;
  status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, threads, smem);
  if (status != cudaSuccess) return status;
  uint64_t grid = uint64_t(blocks_per_sm) * device.multiProcessorCount;
  if (grid < unsigned(kv_heads) || grid > UINT32_MAX) return cudaErrorNotSupported;

  // Bound partial BF16 output + FP32 LSE for every kv_len <= capacity.
  uint64_t chunks = std::min<uint64_t>(grid / kv_heads, ceil_div(unsigned(capacity), 256U));
  if (chunks * q_heads * (dim * sizeof(nv_bfloat16) + sizeof(float)) > 32U * 1024 * 1024)
    return cudaErrorInvalidValue;

  // MergeStates always sees one query row and at least one chunk.
  auto merge = MergeStatesLargeNumIndexSetsKernel<8, 32, 4, 4, nv_bfloat16, nv_bfloat16>;
  return check_kernel(device, merge, 128, 4 * 4 * dim * sizeof(nv_bfloat16) + 128 * sizeof(float));
}

ZG_EXPORT int zg_flashinfer_bf16_hdim256_decode_compatible_v1(int capacity, int q_heads, int kv_heads) {
  if (!valid_geometry(capacity, q_heads, kv_heads)) return (int)cudaErrorInvalidValue;
  CUdevice current;
  auto context_status = cuCtxGetDevice(&current);  // Never select or create a context.
  if (context_status != CUDA_SUCCESS) return (int)context_status;
  cudaDeviceProp device{};
  auto status = cudaGetDeviceProperties(&device, current);
  if (status != cudaSuccess) return (int)status;
  if (device.major < 8) return (int)cudaErrorNotSupported;
  if (kv_heads > device.maxGridSize[1] || (capacity > 256 && q_heads > device.maxGridSize[1]))
    return (int)cudaErrorInvalidConfiguration;
  try {
    DISPATCH_GQA_GROUP_SIZE(q_heads / kv_heads, GROUP, {
      return check_decode<GROUP>(device, capacity, q_heads, kv_heads);
    });
  } catch (...) {
    return (int)cudaErrorNotSupported;
  }
  return (int)cudaErrorNotSupported;
}

ZG_EXPORT int zg_flashinfer_bf16_hdim256_decode_v1(
    void* q, void* k, void* v, void* out, void* tmp,
    int kv_len, int num_qo_heads, int num_kv_heads,
    float sm_scale, cudaStream_t stream) {
  if (!q || !k || !v || !out || !tmp || !stream ||
      !valid_geometry(kv_len, num_qo_heads, num_kv_heads) || !(sm_scale > 0.0f)) {
    return (int)cudaErrorInvalidValue;
  }

  ZgFlashInferDecodeParams p{};
  p.q = static_cast<nv_bfloat16*>(q);
  p.k = static_cast<nv_bfloat16*>(k);
  p.v = static_cast<nv_bfloat16*>(v);
  p.o = static_cast<nv_bfloat16*>(out);
  p.lse = nullptr;
  p.maybe_alibi_slopes = nullptr;
  p.logits_soft_cap = 0.0;
  p.sm_scale = sm_scale;
  p.rope_rcp_scale = 1.0;
  p.rope_rcp_theta = 1.0 / 10000.0;
  p.kv_len = static_cast<uint32_t>(kv_len);
  p.num_qo_heads = static_cast<uint32_t>(num_qo_heads);
  p.num_kv_heads = static_cast<uint32_t>(num_kv_heads);
  p.q_stride_n = static_cast<uint32_t>(num_qo_heads) * 256;
  p.q_stride_h = 256;
  p.kv_stride_n = static_cast<uint32_t>(num_kv_heads) * 256;
  p.kv_stride_h = 256;
  p.window_left = -1;
  p.kv_chunk_size = 0;

  try {
    auto status = SingleDecodeWithKVCacheDispatched<
        256, PosEncodingMode::kNone, Variant>(
        p, static_cast<nv_bfloat16*>(tmp), stream);
    return (int)status;
  } catch (...) {
    return (int)cudaErrorUnknown;
  }
}
