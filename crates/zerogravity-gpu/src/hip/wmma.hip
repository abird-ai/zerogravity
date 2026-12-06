// RDNA3: A/B fragments replicated in both 16-lane halves of a wave.
// C is distributed by column (lane % 16) and alternating rows (lane / 16).
#include <hip/hip_runtime.h>
typedef short bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

template<bool CheckOperands>
__device__ __forceinline__ f32x8 full_k(
    const short* weights, const short* input, unsigned m, unsigned n,
    unsigned k, unsigned pitch, unsigned i, unsigned j, unsigned& invalid) {
    f32x8 acc = {};
    for (unsigned inner = 0; inner < k; inner += 16) {
        bf16x16 a = {}, b = {};
        if (i < m) a = *reinterpret_cast<const bf16x16*>(input + i * k + inner);
        if (j < n) b = *reinterpret_cast<const bf16x16*>(weights + j * pitch + inner);
        if (CheckOperands) {
            // Inspect packed source exponent bits, not native FTZ arithmetic.
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                invalid |= ((a[t] & 0x7f80) == 0x7f80) | ((b[t] & 0x7f80) == 0x7f80);
            }
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
    }
    return acc;
}

__device__ __forceinline__ unsigned rounded(float value, unsigned& invalid) {
    unsigned bits = __float_as_uint(value);
    invalid |= (bits & 0x7f800000u) == 0x7f800000u;
    bits = (bits + (0x7fffu + ((bits >> 16) & 1u))) & 0xffff0000u;
    invalid |= (bits & 0x7f800000u) == 0x7f800000u;
    return bits;
}

extern "C" __global__ __launch_bounds__(32)
void zg_bf16_wmma(const short* weights, const short* input,
                 float* output, unsigned* status, const unsigned long long* info) {
    const unsigned m = info[0], n = info[1], k = info[2], stride = info[3];
    const unsigned lane = threadIdx.x;
    const unsigned i = blockIdx.y * 16 + (lane & 15);
    const unsigned j = blockIdx.x * 16 + (lane & 15);
    unsigned invalid = 0;
    f32x8 acc = full_k<true>(weights, input, m, n, k, k, i, j, invalid);
    #pragma unroll
    for (unsigned t = 0; t < 8; ++t) {
        const unsigned row = blockIdx.y * 16 + 2 * t + lane / 16;
        if (row < m && j < n)
            output[row * stride + j] = __uint_as_float(rounded(acc[t], invalid));
    }
    if (invalid) atomicOr(status, 2u);
}

// Four independent wave tiles, each accumulating the complete K in order.
// Inputs already carry the enclosing native flight's finite-value contract.
template<bool Packed>
__device__ __forceinline__ void tiled_projection(
    const short* weights, const short* input, void* output,
    unsigned* status, const unsigned long long* info) {
    const unsigned m = info[0], n = info[1], k = info[2], pitch = info[3];
    const unsigned lane = threadIdx.x & 31;
    const unsigned wave = threadIdx.x / 32;
    const unsigned i = blockIdx.y * 16 + (lane & 15);
    const unsigned j = (blockIdx.x * 4 + wave) * 16 + (lane & 15);
    unsigned invalid = 0;
    f32x8 acc = full_k<false>(weights, input, m, n, k, pitch, i, j, invalid);
    #pragma unroll
    for (unsigned t = 0; t < 8; ++t) {
        const unsigned row = blockIdx.y * 16 + 2 * t + lane / 16;
        if (row < m && j < n) {
            unsigned bits = rounded(acc[t], invalid);
            if (Packed)
                static_cast<unsigned short*>(output)[row * n + j] = static_cast<unsigned short>(bits >> 16);
            else
                static_cast<float*>(output)[row * static_cast<unsigned>(info[4]) + static_cast<unsigned>(info[5]) + j] = __uint_as_float(bits);
        }
    }
    if (invalid) atomicOr(status, 2u);
}

extern "C" __global__ __launch_bounds__(128)
void zg_bf16_wmma_packed(const short* weights, const short* input,
                        unsigned short* output, unsigned* status,
                        const unsigned long long* info) {
    tiled_projection<true>(weights, input, output, status, info);
}

extern "C" __global__ __launch_bounds__(128)
void zg_bf16_wmma_widened(const short* weights, const short* input,
                         float* output, unsigned* status,
                         const unsigned long long* info) {
    tiled_projection<false>(weights, input, output, status, info);
}
