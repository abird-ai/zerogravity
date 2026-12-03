// BF16 W[columns,inner] * X[rows,inner]^T -> Y[rows,columns].
// Explicit reduction arithmetic; no global scratch or hidden allocations.
struct __align__(8) GemmShape {
    unsigned long long columns, rows, inner, reduction_terms, lane_shift, output_stride;
};
struct __align__(8) GemmPairShape {
    GemmShape primary, secondary;
};

__device__ __forceinline__ unsigned short round_bf16(float x) {
    unsigned short out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}
__device__ __forceinline__ unsigned numeric_sortable_key(unsigned bits) {
    unsigned key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    if ((bits & 0x7fffffffu) == 0u) key = 0x80000000u;
    return key;
}
__device__ __forceinline__ void store_bf16(
    unsigned short* output, unsigned long long index, float value, unsigned* status) {
    const unsigned short rounded = round_bf16(value);
    if (status != nullptr && (rounded & 0x7f80u) == 0x7f80u) atomicOr(status, 2u);
    output[index] = rounded;
}
__device__ __forceinline__ float widen_bf16(unsigned short value) {
    float result;
    unsigned bits = static_cast<unsigned>(value) << 16;
    asm("mov.b32 %0, %1;" : "=f"(result) : "r"(bits));
    return result;
}
