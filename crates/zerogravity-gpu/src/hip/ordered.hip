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
__device__ __forceinline__ bool finite_word(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}
__device__ __forceinline__ float bf16_round(float x) {
    unsigned b = __float_as_uint(x);
    return __uint_as_float((b + (0x7fffu + ((b >> 16) & 1u))) & 0xffff0000u);
}
