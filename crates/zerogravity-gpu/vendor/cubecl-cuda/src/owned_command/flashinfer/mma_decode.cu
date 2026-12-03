#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <flashinfer/attention/default_prefill_params.cuh>
#include "prefill.cuh"  // private patched copy of the pinned FlashInfer header

namespace zg_mma {
using namespace flashinfer;
using Bf16 = nv_bfloat16;
constexpr unsigned dim = 256, group = 4, tile = 64;

struct Params : SinglePrefillParams<Bf16, Bf16, Bf16> {
  uint32_t* status;
  float scale_log2;
};

struct CheckedAttention : DefaultAttention<false, false, false, false> {
  __device__ CheckedAttention(const Params& p, uint32_t batch, uint8_t* smem)
      : DefaultAttention(p, batch, smem) { sm_scale_log2 = p.scale_log2; }

  REGISTER_LOGITS_TRANSFORM(p, score, batch, q, k, qh, kh, {
    // Raw QK only; inactive fragment lanes precede FlashInfer's mask.
    if (q == 0 && k < p.kv_len && !isfinite(score)) atomicOr(p.status, 2u);
    return score;
  })
  REGISTER_M_D_UPDATE(p, tile_idx, head, m, d, scale, {
    d = __fadd_rn(d, math::shfl_xor_sync(d, 2));
    d = __fadd_rn(d, math::shfl_xor_sync(d, 1));
    scale = d == 0.f ? 1.f : math::ptx_rcp(d);
  })
  REGISTER_OUTPUT_TRANSFORM(p, o, b, q, h, m, d, scale, { return __fmul_rn(o, scale); })
};

using Traits = KernelTraits<MaskMode::kNone, tile, 1, 4, dim / 16, dim / 16, 4, 1,
                            PosEncodingMode::kNone, Bf16, Bf16, Bf16, float, int32_t, CheckedAttention>;
static_assert(!Traits::IsInvalid() && Traits::NUM_THREADS == 128 && Traits::CTA_TILE_KV == tile);
static_assert(!Traits::USE_KV_SHARED_SMEM && !Traits::USE_KV_REPACK && !Traits::USE_SINGLE_PREFILL_SOFTMAX_VO_SPLIT);
constexpr unsigned smem = sizeof(Traits::SharedStorage);
static_assert(smem == 96 * 1024);

static bool valid_geometry(int len, int q_heads, int kv_heads) {
  // Grid.z is KV heads. Predicated K/V and packed Q/O lanes still form u32 offsets.
  return len > 0 && kv_heads > 0 && kv_heads <= UINT16_MAX && q_heads == int(group) * kv_heads &&
         (uint64_t(len) + tile) * kv_heads <= UINT32_MAX / dim &&
         uint64_t(Traits::CTA_TILE_Q / group) * q_heads <= UINT32_MAX / dim;
}
}  // namespace zg_mma

namespace flashinfer {
template <>
inline constexpr bool zg_reference_decode<zg_mma::Traits> = true;
}  // namespace flashinfer

extern "C" __attribute__((visibility("default"))) int zg_flashinfer_bf16_hdim256_mma_decode_compatible_v3(
    int capacity, int q_heads, int kv_heads) {
  using namespace zg_mma;
  if (!valid_geometry(capacity, q_heads, kv_heads)) return cudaErrorInvalidValue;
  CUdevice current;
  auto context_status = cuCtxGetDevice(&current);  // Never select or create a context.
  if (context_status != CUDA_SUCCESS) return int(context_status);
  cudaDeviceProp device{};
  auto rc = cudaGetDeviceProperties(&device, current);
  if (rc != cudaSuccess) return rc;
  if (device.major != 8 || device.minor != 6) return cudaErrorNotSupported;
  if (kv_heads > device.maxGridSize[2]) return cudaErrorInvalidConfiguration;

  auto kernel = SinglePrefillWithKVCacheKernel<Traits, Params>;
  cudaFuncAttributes attr{};
  rc = cudaFuncGetAttributes(&attr, kernel);
  if (rc != cudaSuccess) return rc;
  if (attr.binaryVersion != 86 || attr.maxThreadsPerBlock < int(Traits::NUM_THREADS) ||
      attr.sharedSizeBytes + smem > device.sharedMemPerBlockOptin) return cudaErrorNotSupported;
  rc = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (rc != cudaSuccess) return rc;
  int blocks = 0;
  rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, Traits::NUM_THREADS, smem);
  if (rc != cudaSuccess) return rc;
  return blocks > 0 ? cudaSuccess : cudaErrorNotSupported;
}

extern "C" __attribute__((visibility("default"))) int zg_flashinfer_bf16_hdim256_mma_decode_v3(
    void* q, void* k, void* v, void* out, uint32_t* status,
    int kv_len, int q_heads, int kv_heads, float scale, cudaStream_t stream) {
  using namespace zg_mma;
  // Same host f32 multiply as builtin (std::f32::consts::LOG2_E), before enqueue.
  const float scale_log2 = scale * math::log2e;
  if (!q || !k || !v || !out || !status || !stream ||
      ((uintptr_t(q) | uintptr_t(k) | uintptr_t(v) | uintptr_t(out)) & 15) || (uintptr_t(status) & 3) ||
      !valid_geometry(kv_len, q_heads, kv_heads) || !(scale > 0.f) ||
      !std::isfinite(scale_log2) || scale_log2 == 0.f) return cudaErrorInvalidValue;

  Params p{};
  p.q = static_cast<Bf16*>(q);
  p.k = static_cast<Bf16*>(k);
  p.v = static_cast<Bf16*>(v);
  p.o = static_cast<Bf16*>(out);
  p.status = status;
  p.scale_log2 = scale_log2;
  p.group_size = uint_fastdiv(group);
  p.qo_len = 1;
  p.kv_len = kv_len;
  p.num_qo_heads = q_heads;
  p.num_kv_heads = kv_heads;
  p.q_stride_n = q_heads * dim;
  p.k_stride_n = p.v_stride_n = kv_heads * dim;
  p.q_stride_h = p.k_stride_h = p.v_stride_h = p.head_dim = dim;
  p.window_left = -1;
  void* args[] = {&p};
  return cudaLaunchKernel((const void*)SinglePrefillWithKVCacheKernel<Traits, Params>,
                          dim3(1, 1, kv_heads), dim3(32, Traits::NUM_WARPS_Q, 1), args, smem, stream);
}
