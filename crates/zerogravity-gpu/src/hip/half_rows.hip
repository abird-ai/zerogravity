// One lane owns the complete source sum. Transpose contiguous weight reads
// through padded shared rows and reuse each tile across independent inputs.
extern "C" __global__ __launch_bounds__(128)
void zg_half_rows(const unsigned short* __restrict__ weights,
                  const float* __restrict__ activations, float* __restrict__ output,
                  const unsigned long long* info) {
    constexpr unsigned batch = ZG_BATCH;
    const unsigned columns = info[0], rows = info[1], inputs = info[3];
    const unsigned tid = threadIdx.x, lane = tid % 32;
    const unsigned base = blockIdx.x * 128, row = base + tid;
    const unsigned input = blockIdx.y * batch;
    const unsigned start = ZG_INDEXED ? unsigned(info[4 + input]) : 0u;
    __shared__ float tile[128][33];
    __shared__ float x[batch][32];
    float sums[batch];
    #pragma unroll
    for (unsigned b = 0; b < batch; ++b) sums[b] = __uint_as_float(unsigned(info[2]));
    for (unsigned col = 0; col < columns; col += 32) {
        const unsigned index = col + lane;
        #pragma unroll 4
        for (unsigned i = tid / 32; i < 128; i += 4) {
            unsigned short bits = 0;
            if (base + i < rows && index < columns)
                bits = weights[(start + base + i) * columns + index];
            tile[i][lane] = ZG_BF16 ? __uint_as_float(unsigned(bits) << 16)
                                    : float(__builtin_bit_cast(_Float16, bits));
        }
        for (unsigned b = tid / 32; b < batch; b += 4)
            x[b][lane] = input + b < inputs && index < columns
                ? activations[(input + b) * columns + index] : 0.0f;
        __syncthreads();
        // Never add padding, even zero: it could change a negative zero sum.
        const unsigned count = columns - col < 32 ? columns - col : 32;
        #pragma unroll 4
        for (unsigned k = 0; k < count; ++k) {
            const float w = tile[tid][k];
            #pragma unroll
            for (unsigned b = 0; b < batch; ++b)
                sums[b] = ordered_add(sums[b], ordered_mul(w, x[b][k]));
        }
        __syncthreads();
    }
    if (row < rows) {
        #pragma unroll
        for (unsigned b = 0; b < batch; ++b)
            if (input + b < inputs) output[(input + b) * rows + row] = sums[b];
    }
}
