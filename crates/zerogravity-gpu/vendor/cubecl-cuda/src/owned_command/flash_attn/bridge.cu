#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
// Keep the probe and the pinned launcher's actual kernel images in one CUDA TU.
#include "flash_fwd_hdim256_bf16_causal_sm80.cu"

#ifdef _WIN32
#define ZG_EXPORT extern "C" __declspec(dllexport)
#else
#define ZG_EXPORT extern "C" __attribute__((visibility("default")))
#endif

template<class Traits>
static cudaError_t check_fa2_kernel(const cudaDeviceProp& device) {
  // BF16, causal, even K, no dropout/local/ALiBi/softcap/returned softmax.
  auto kernel = flash::flash_fwd_kernel<Traits, false, true, false, false, false, true, false, false>;
  cudaFuncAttributes attrs{};
  auto status = cudaFuncGetAttributes(&attrs, kernel);
  if (status != cudaSuccess) return status;
  return Traits::kNThreads <= attrs.maxThreadsPerBlock &&
         Traits::kSmemSize + attrs.sharedSizeBytes <= device.sharedMemPerBlockOptin
             ? cudaSuccess : cudaErrorNotSupported;
}

ZG_EXPORT int zg_fa2_bf16_hdim256_causal_compatible_v3(void) {
  CUdevice current;
  auto context_status = cuCtxGetDevice(&current);  // Never select or create a context.
  if (context_status != CUDA_SUCCESS) return (int)context_status;
  cudaDeviceProp device{};
  auto status = cudaGetDeviceProperties(&device, current);
  if (status != cudaSuccess) return (int)status;
  if (device.major < 8) return (int)cudaErrorNotSupported;

  // Same hdim256 selection as the pinned run_mha_fwd_hdim256.
  using Large = Flash_fwd_kernel_traits<256, 128, 64, 8, false, false, cutlass::bfloat16_t>;
  using Small = Flash_fwd_kernel_traits<256, 64, 64, 4, false, false, cutlass::bfloat16_t>;
  return device.sharedMemPerBlockOptin >= Large::kSmemSize &&
         device.sharedMemPerMultiprocessor < 2 * Small::kSmemSize
             ? check_fa2_kernel<Large>(device) : check_fa2_kernel<Small>(device);
}

ZG_EXPORT int zg_fa2_bf16_hdim256_causal_v3(
    void* q, void* k, void* v, void* out, void* lse, uint32_t* status,
    int rows, int base, int capacity, int q_heads, int kv_heads,
    float scale, cudaStream_t stream) {
  const float scale_log2 = scale * 1.4426950408889634f;
  // A null stream selects CUDA's default stream, not the original actor's queue.
  if (!q || !k || !v || !out || !lse || !status || !stream ||
      ((uintptr_t(q) | uintptr_t(k) | uintptr_t(v) | uintptr_t(out)) & 15) ||
      ((uintptr_t(lse) | uintptr_t(status)) & 3) ||
      rows <= 0 || base < 0 || base > capacity || rows > capacity - base ||
      base + rows > INT_MAX - 127 || q_heads <= 0 || q_heads > 65535 || kv_heads <= 0 ||
      q_heads % kv_heads != 0 || !(scale > 0.0f) || !std::isfinite(scale_log2)) {
    return (int)cudaErrorInvalidValue;
  }

  flash::Flash_fwd_params p{};
  constexpr int d = 256;
  const int seqlen_k = base + rows;
  const auto round128 = [](int x) { return (x + 127) / 128 * 128; };

  p.is_bf16 = true;
  p.q_ptr = q;
  p.k_ptr = k;
  p.v_ptr = v;
  p.o_ptr = out;

  p.q_row_stride = (int64_t)q_heads * d;
  p.k_row_stride = (int64_t)kv_heads * d;
  p.v_row_stride = (int64_t)kv_heads * d;
  p.o_row_stride = (int64_t)q_heads * d;
  p.q_head_stride = d;
  p.k_head_stride = d;
  p.v_head_stride = d;
  p.o_head_stride = d;

  p.q_batch_stride = (int64_t)rows * q_heads * d;
  p.k_batch_stride = (int64_t)capacity * kv_heads * d;
  p.v_batch_stride = (int64_t)capacity * kv_heads * d;
  p.o_batch_stride = (int64_t)rows * q_heads * d;

  p.softmax_lse_ptr = lse;
  p.b = 1;
  p.h = q_heads;
  p.h_k = kv_heads;
  p.h_h_k_ratio = q_heads / kv_heads;
  p.seqlen_q = rows;
  p.seqlen_k = seqlen_k;
  p.seqlen_q_rounded = round128(rows);
  p.seqlen_k_rounded = round128(seqlen_k);
  // Pinned int LSE stride and bottom-right mask/ceil_div intermediates.
  if (int64_t(rows) * q_heads > INT_MAX ||
      int64_t(p.seqlen_q_rounded) + base + std::max(rows, 64) > INT_MAX)
    return (int)cudaErrorInvalidValue;
  p.zg_score_status = status;
  p.d = d;
  p.d_rounded = d;
  p.total_q = rows;

  p.softcap = 0.0f;
  p.scale_softmax = scale;
  p.scale_softmax_log2 = scale_log2;
  p.p_dropout = 1.0f;
  p.p_dropout_in_uint8_t = 255;
  p.rp_dropout = 1.0f;
  p.scale_softmax_rp_dropout = scale;

  p.is_causal = true;
  p.window_size_left = -1;
  p.window_size_right = 0;
  p.is_seqlens_k_cumulative = true;
  p.unpadded_lse = false;
  p.seqlenq_ngroups_swapped = false;
  p.num_splits = 0;

  try {
    flash::run_mha_fwd_<cutlass::bfloat16_t, 256, true>(p, stream);
    return (int)cudaPeekAtLastError();
  } catch (...) {
    return (int)cudaErrorUnknown;
  }
}
