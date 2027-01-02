// Exact ordered source FP32 operations. The qualified gfx1151 code-object FP mode
// preserves denormals and round-to-nearest-even. Explicit instructions prevent
// contraction, reassociation, or fast-math substitution.
#include <hip/hip_runtime.h>

__device__ __forceinline__ float ordered_mul(float a, float b) {
    float r;
    asm("v_mul_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
__device__ __forceinline__ float ordered_add(float a, float b) {
    float r;
    asm("v_add_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
__device__ __forceinline__ float ordered_fma(float a,float b,float c) {
    float r;
    asm("v_fma_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}
// A packed wave owns an independent token tile/stripe. Make the
// wave-uniform coordinate explicit to the scalar address lowering.
__device__ __forceinline__ unsigned ordered_wave_id() {
    return __builtin_amdgcn_readfirstlane(threadIdx.x/32);
}

// XOR within a 16-lane DPP row; one exchange plus add, same FP32 tree.
template<unsigned Mask>
__device__ __forceinline__ float ordered_xor_add(float x) {
    static_assert(Mask == 1 || Mask == 2 || Mask == 4 || Mask == 8);
#if defined(__gfx1151__)
    float r;
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:%2 row_mask:0xf bank_mask:0xf"
        : "=v"(r) : "v"(x), "n"(Mask));
    return r;
#else
    return ordered_add(x, __shfl_xor(x, Mask, 32));
#endif
}
__device__ __forceinline__ float ordered_sum_lanes8(float x) {
    return ordered_xor_add<1>(ordered_xor_add<2>(ordered_xor_add<4>(x)));
}
__device__ __forceinline__ bool finite_word(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}
__device__ __forceinline__ float bf16_round(float x) {
    unsigned b = __float_as_uint(x);
    return __uint_as_float((b + (0x7fffu + ((b >> 16) & 1u))) & 0xffff0000u);
}
