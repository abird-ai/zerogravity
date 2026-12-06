
// Independent full-K gate/up accumulators share the input fragment, then
// consume exactly the BF16-rounded projections and original SiLU table.
extern "C" __global__ __launch_bounds__(128)
void zg_bf16_wmma_gate_up(const short* gate, const short* up,
                         const short* input, unsigned short* output,
                         unsigned* status, const float* table,
                         const unsigned long long* info) {
    const unsigned m = info[0], n = info[1], k = info[2], pitch = info[3];
    const unsigned lane = threadIdx.x & 31;
    const unsigned wave = threadIdx.x / 32;
    const unsigned i = blockIdx.y * 16 + (lane & 15);
    const unsigned j = (blockIdx.x * 4 + wave) * 16 + (lane & 15);
    f32x8 ga = {}, ua = {};
    for (unsigned inner = 0; inner < k; inner += 16) {
        bf16x16 a = {}, g = {}, u = {};
        if (i < m) a = *reinterpret_cast<const bf16x16*>(input + i*k + inner);
        if (j < n) {
            g = *reinterpret_cast<const bf16x16*>(gate + j*pitch + inner);
            u = *reinterpret_cast<const bf16x16*>(up + j*pitch + inner);
        }
        ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, g, ga);
        ua = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, u, ua);
    }
    unsigned invalid = 0, flags = 0;
    #pragma unroll
    for (unsigned t = 0; t < 8; ++t) {
        const unsigned row = blockIdx.y * 16 + 2 * t + lane / 16;
        if (row < m && j < n) {
            unsigned g = rounded(ga[t], invalid);
            unsigned u = rounded(ua[t], invalid);
            float silu = (g & 0x7f800000u) != 0x7f800000u
                ? table[g >> 16] : __uint_as_float(g == 0x7f800000u ? g : 0x7fc00000u);
            // The existing source epilogue rounds SiLU to BF16, multiplies
            // in FP32 RNE (native mode preserves denormals), then rounds BF16.
            unsigned x = __float_as_uint(silu);
            x = (x + (0x7fffu + ((x >> 16) & 1u))) & 0xffff0000u;
            unsigned z = __float_as_uint(__uint_as_float(x) * __uint_as_float(u));
            z = (z + (0x7fffu + ((z >> 16) & 1u))) & 0xffff0000u;
            if ((z & 0x7f800000u) == 0x7f800000u) flags |= 3u;
            output[row*n + j] = static_cast<unsigned short>(z >> 16);
        }
    }
    if (invalid) flags |= 2u;
    if (flags) atomicOr(status, flags);
}
