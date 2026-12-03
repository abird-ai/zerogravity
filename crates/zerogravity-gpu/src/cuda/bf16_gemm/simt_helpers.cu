__device__ __forceinline__ float add_product(float sum, float a, float b) {
    asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(sum) : "f"(a), "f"(b));
    return sum;
}
__device__ __forceinline__ float lane_value(float value, unsigned lane, unsigned control) {
    float result;
    asm("shfl.sync.idx.b32 %0, %1, %2, %3, 0xffffffff;"
        : "=f"(result) : "f"(value), "r"(lane), "r"(control));
    return result;
}
__device__ __forceinline__ float lane_down(float value, unsigned delta, unsigned control) {
    float result;
    asm("shfl.sync.down.b32 %0, %1, %2, %3, 0xffffffff;"
        : "=f"(result) : "f"(value), "r"(delta), "r"(control));
    return result;
}
