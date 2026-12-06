// Coalesce eight consecutive K16 operand loads per lane. Preserve their
// original WMMA order; no split-K, extra weight layout, or shared storage.
typedef short bf16x128 __attribute__((ext_vector_type(128), aligned(32)));
union Bf16Block128 {
    bf16x128 block;
    bf16x16 tiles[8];
};

template<bool Packed>
__device__ __forceinline__ void vectorized_projection(
    const short* weights, const short* input, void* output,
    unsigned* status, const unsigned long long* info) {
    const unsigned m = info[0], n = info[1], k = info[2], pitch = info[3];
    const unsigned lane = threadIdx.x & 31;
    const unsigned wave = threadIdx.x / 32;
    const unsigned i = blockIdx.y * 16 + (lane & 15);
    const unsigned j = (blockIdx.x * 4 + wave) * 16 + (lane & 15);
    f32x8 acc = {};
    for (unsigned base = 0; base < k; base += 128) {
        Bf16Block128 w, x;
        w.block = {}; x.block = {};
        if (j < n) w.block = *reinterpret_cast<const bf16x128*>(weights + j*pitch + base);
        if (i < m) x.block = *reinterpret_cast<const bf16x128*>(input + i*k + base);
        #pragma unroll
        for (unsigned t = 0; t < 8; ++t)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x.tiles[t], w.tiles[t], acc);
    }
    unsigned invalid = 0;
    #pragma unroll
    for (unsigned t = 0; t < 8; ++t) {
        const unsigned row = blockIdx.y * 16 + 2*t + lane/16;
        if (row < m && j < n) {
            unsigned bits = rounded(acc[t], invalid);
            if (Packed)
                static_cast<unsigned short*>(output)[row*n + j] = static_cast<unsigned short>(bits >> 16);
            else
                static_cast<float*>(output)[row * static_cast<unsigned>(info[4]) + static_cast<unsigned>(info[5]) + j] = __uint_as_float(bits);
        }
    }
    if (invalid) atomicOr(status, 2u);
}

extern "C" __global__ __launch_bounds__(128)
void zg_bf16_wmma_vector_packed(const short* weights, const short* input,
                              unsigned short* output, unsigned* status,
                              const unsigned long long* info) {
    vectorized_projection<true>(weights, input, output, status, info);
}

extern "C" __global__ __launch_bounds__(128)
void zg_bf16_wmma_vector_widened(const short* weights, const short* input,
                               float* output, unsigned* status,
                               const unsigned long long* info) {
    vectorized_projection<false>(weights, input, output, status, info);
}
