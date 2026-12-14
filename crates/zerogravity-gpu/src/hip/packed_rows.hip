// Adapted from llama.cpp v1.1.1 ggml/src/ggml-cuda/{common.cuh,vecdotq.cuh}:
// ggml_cuda_dp4a, Q5_0/Q5_1 high bits and Q8_0 / Q4_K / Q5_K / Q6_K vector dots.
// TQ1_0 / TQ2_0 unpacking from ggml-vulkan/vulkan-shaders/{types,dequant_funcs}.glsl,
// correction lanes from ggml-cpu/arch/x86/quants.c (ggml_vec_dot_tq*_0_q8_K).
// Keep the ReferenceV1 activation partner, correction lanes and reduction order.
/*
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

// Includes ordered.hip. GGUF strides need only two-byte alignment.
__device__ __forceinline__ unsigned read4(const unsigned char* p) {
    unsigned v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ int dot4(unsigned w, unsigned x, int acc = 0) {
    return __builtin_amdgcn_sudot4(true, w, true, x, acc, false);
}

__device__ __forceinline__ float mad(float a, int b, float c) {
    return __builtin_fmaf(a, float(b), c);
}

__device__ __forceinline__ int factor(const unsigned char* s, unsigned g, bool minimum) {
    const unsigned i = g % 4;
    const unsigned base = s[i + (minimum ? 4 : 0)];
    if (g < 4) return base & 63;
    return ((s[8+i] >> (minimum ? 4 : 0)) & 15) | ((base >> 2) & 48);
}

// GGML TQ1_0: five digits per byte in 32- then 16-byte stripes;
// the final four bytes hold four digits each. Decode two byte pairs
// independently, truncating to u8 *before* multiplying by three.
__device__ __forceinline__ unsigned trits4(const unsigned char* w, unsigned e) {
    const unsigned byte = e < 160 ? e % 32 : e < 240 ? 32 + e % 16 : 48;
    const unsigned digit = e < 160 ? e / 32 : e < 240 ? (e - 160) / 16 : (e - 240) / 4;
    constexpr unsigned pow3 = (1u << 28) | (3u << 21) | (9u << 14) | (27u << 7) | 81u;
    const unsigned mul = (pow3 >> (7 * (4 - digit))) & 127;
    const unsigned x = read4(w + byte);
    constexpr unsigned mask = 0x00ff00ffu;
    const unsigned even = (((x & mask) * mul) & mask) * 3;
    const unsigned odd = ((((x >> 8) & mask) * mul) & mask) * 3;
    return ((even >> 8) & mask) | (odd & (mask << 8));
}

enum Format { Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, TQ1_0, TQ2_0 };

// GGML vec_dot_q5_{0,1}_q8_1_impl: consecutive high bits, split
// low nibbles. One lane per four consecutive codes, not per pair of dots.
template<Format F>
__device__ __forceinline__ unsigned small4(const unsigned char* w, unsigned lane) {
    if constexpr (F == Q8_0) return read4(w + 2 + lane * 4);
    const unsigned char* qh = w + (F == Q5_0 ? 2 : 4);
    const unsigned hi = read4(qh) >> (lane * 4);
    const unsigned lo = read4(qh + 4 + (lane % 4) * 4) >> ((lane / 4) * 4);
    const unsigned v = (lo & 0x0f0f0f0fu) | ((hi << 4) & 0x00000010u)
                     | ((hi << 11) & 0x00001000u) | ((hi << 18) & 0x00100000u)
                     | ((hi << 25) & 0x10000000u);
    // Center each Q5_0 byte before dot4, without cross-byte borrows.
    if constexpr (F == Q5_0) return (v + 0x70707070u) ^ 0x80808080u;
    return v;
}

// Four independent output channels per wave. Each lane owns the same four
// products as its CPU counterpart, but corrections are grouped by 32 inputs.
template<Format F, unsigned stride>
__device__ __forceinline__ void project(
    const unsigned char* weights, const float* scales, const float* minima,
    const float* parameters, const int* codes, float* output, unsigned* status,
    const unsigned long long* info) {
    const unsigned rows = info[0], blocks = info[1];
    const unsigned row = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    const unsigned lane = threadIdx.x % 8;
    if (row >= rows) return;
    // GGML mmq.cuh tiles independent result columns over the same
    // packed K fragment. Keep our source lane and block order per column.
    constexpr unsigned N = ZG_COLUMNS;
    constexpr bool small = F == Q8_0 || F == Q5_0 || F == Q5_1;
    constexpr unsigned record = small ? 8 : 80;
    float sums[N] = {}, corrections[N] = {};
    unsigned flags[N] = {};
    for (unsigned i = 0; i < blocks; ++i) {
        const unsigned id = row * blocks + i;
        const unsigned char* w = weights + id * stride;
        const unsigned input = blockIdx.y * N * blocks + i;
        const int* q = codes + input * record;
        const signed char* sub = reinterpret_cast<const signed char*>(w + (F == Q6_K ? 192 : 0));
        int products[N] = {};
        if constexpr (small) {
            const unsigned v = small4<F>(w, lane);
            #pragma unroll
            for (unsigned t = 0; t < N; ++t)
                products[t] = dot4(v, q[t*blocks*record + lane]);
        } else {
            const unsigned high5 = F == Q5_K ? read4(w + 16 + lane * 4) : 0;
            #pragma unroll
            for (unsigned g = 0; g < 8; ++g) {
                unsigned v;
                int s = 1;
                if constexpr (F == TQ1_0) {
                    v = trits4(w, g*32 + lane*4);
                } else if constexpr (F == TQ2_0) {
                    const unsigned packed = read4(w + (g/4)*32 + lane*4);
                    v = (packed >> ((g % 4) * 2)) & 0x03030303u;
                } else if constexpr (F == Q6_K) {
                    const unsigned j = (g / 4) * 64 + lane * 4;
                    const unsigned lo = read4(w + j + (g & 1) * 32);
                    const unsigned hi = read4(w + 128 + (g / 4) * 32 + lane * 4);
                    v = ((lo >> ((g & 2) * 2)) & 0x0f0f0f0fu)
                      | (((hi >> ((g & 3) * 2)) << 4) & 0x30303030u);
                    s = sub[2*g + lane/4];
                } else {
                    const unsigned lo = read4(w + (F == Q5_K ? 48 : 16) + (g/2)*32 + lane*4);
                    v = (lo >> ((g & 1) * 4)) & 0x0f0f0f0fu;
                    if constexpr (F == Q5_K) v |= ((high5 >> g) << 4) & 0x10101010u;
                    s = factor(w + 4, g, false);
                }
                #pragma unroll
                for (unsigned t = 0; t < N; ++t)
                    products[t] += s * dot4(v, q[t*blocks*record + 8*g + lane]);
            }
        }
        #pragma unroll
        for (unsigned t = 0; t < N; ++t) {
            const float d = parameters[(input + t*blocks)*4 + 2];
            const float scale = ordered_mul(scales[id], d);
            if (!finite_word(scale)) flags[t] |= 8;
            if constexpr (F == Q5_1) {
                // Q8_1 stores half(sum(q) * unrounded_d). Accumulate the
                // offset separately in block order, not in the dot FMA.
                const float sum = parameters[(input + t*blocks)*4 + 3];
                const float offset = ordered_mul(minima[id], sum);
                if (!finite_word(offset)) flags[t] |= 8;
                corrections[t] = ordered_add(corrections[t], offset);
            } else if constexpr (!small) {
                const int* sums16 = q + t*blocks*record + 64 + 2*lane;
                if constexpr (F == Q6_K) {
                    const int offset = sums16[0]*sub[2*lane] + sums16[1]*sub[2*lane+1];
                    products[t] -= 32 * offset;
                } else if constexpr (F == TQ1_0 || F == TQ2_0) {
                    // Adjacent Q8_K sums, not the interleaved product lanes.
                    products[t] -= sums16[0] + sums16[1];
                } else {
                    int offset = (sums16[0] + sums16[1]) * factor(w + 4, lane, true);
                    const float bias = ordered_mul(minima[id], -d);
                    if (!finite_word(bias)) flags[t] |= 8;
                    offset += __shfl_xor(offset, 1, 8);
                    if constexpr (F == Q5_K) {
                        offset += __shfl_xor(offset, 2, 8);
                        offset += __shfl_xor(offset, 4, 8);
                    }
                    corrections[t] = mad(bias, offset, corrections[t]);
                }
            }
            if constexpr (F == Q8_0 || F == Q6_K)
                sums[t] = float(double(scale) * double(products[t]) + double(sums[t]));
            else
                sums[t] = mad(scale, products[t], sums[t]);
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < N; ++t) {
        float acc = sums[t], correction = corrections[t];
        #pragma unroll
        for (int mask = 4; mask; mask >>= 1)
            acc = ordered_add(acc, __shfl_xor(acc, mask, 8));
        if constexpr (F == Q4_K) {
            correction = ordered_add(correction, __shfl_xor(correction, 4, 8));
            correction = ordered_add(correction, __shfl_xor(correction, 2, 8));
        }
        if constexpr (F == Q5_K) correction = ordered_add(correction, 0.0f);
        if constexpr (F == Q4_K || F == Q5_K || F == Q5_1) acc = ordered_add(acc, correction);
        if (!lane) {
            const unsigned at = (blockIdx.y*N + t)*rows + row;
            output[at] = acc;
            status[at] = flags[t];
        }
    }
}

#define PACKED_ROWS(name, format, stride) \
extern "C" __global__ void name(const unsigned char* w, const float* scales, const float* minima, \
    const float* parameters, const int* codes, float* out, unsigned* status, const unsigned long long* info) { \
    project<format, stride>(w, scales, minima, parameters, codes, out, status, info); \
}
PACKED_ROWS(zg_q5_0_rows, Q5_0, 22)
PACKED_ROWS(zg_q5_1_rows, Q5_1, 24)
PACKED_ROWS(zg_q8_0_rows, Q8_0, 34)
PACKED_ROWS(zg_q4_k_rows, Q4_K, 144)
PACKED_ROWS(zg_q5_k_rows, Q5_K, 176)
PACKED_ROWS(zg_q6_k_rows, Q6_K, 210)
PACKED_ROWS(zg_tq1_0_rows, TQ1_0, 54)
PACKED_ROWS(zg_tq2_0_rows, TQ2_0, 66)
