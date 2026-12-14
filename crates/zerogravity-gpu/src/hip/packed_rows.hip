// Adapted from llama.cpp v1.1.1 ggml/src/ggml-cuda/{common.cuh,vecdotq.cuh}:
// ggml_cuda_dp4a and Q8_0 / Q4_K / Q5_K / Q6_K vector dots. Keep the
// ReferenceV1 activation partner, integer correction lanes and reduction order.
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

// Four independent output channels per wave. Each lane owns the same four
// products as its CPU counterpart, but corrections are grouped by 32 inputs.
template<unsigned Bits>
__device__ __forceinline__ void project(
    const unsigned char* weights, const float* scales, const float* minima,
    const float* parameters, const int* codes, float* output, unsigned* status,
    const unsigned long long* info) {
    constexpr unsigned stride = Bits == 8 ? 34 : Bits == 6 ? 210 : Bits == 5 ? 176 : 144;
    const unsigned rows = info[0], blocks = info[1];
    const unsigned row = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    const unsigned lane = threadIdx.x % 8;
    if (row >= rows) return;
    // GGML mmq.cuh tiles independent result columns over the same
    // packed K fragment. Keep our source lane and block order per column.
    constexpr unsigned N = ZG_COLUMNS;
    constexpr unsigned record = Bits == 8 ? 8 : 80;
    float sums[N] = {}, corrections[N] = {};
    unsigned flags[N] = {};
    for (unsigned i = 0; i < blocks; ++i) {
        const unsigned id = row * blocks + i;
        const unsigned char* w = weights + id * stride;
        const unsigned input = blockIdx.y * N * blocks + i;
        const int* q = codes + input * record;
        const signed char* sub = reinterpret_cast<const signed char*>(w + (Bits == 6 ? 192 : 0));
        int products[N] = {};
        if constexpr (Bits == 8) {
            const unsigned v = read4(w + 2 + lane * 4);
            #pragma unroll
            for (unsigned t = 0; t < N; ++t)
                products[t] = dot4(v, q[t*blocks*record + lane]);
        } else {
            const unsigned high5 = Bits == 5 ? read4(w + 16 + lane * 4) : 0;
            #pragma unroll
            for (unsigned g = 0; g < 8; ++g) {
                unsigned v;
                int s;
                if constexpr (Bits == 6) {
                    const unsigned j = (g / 4) * 64 + lane * 4;
                    const unsigned lo = read4(w + j + (g & 1) * 32);
                    const unsigned hi = read4(w + 128 + (g / 4) * 32 + lane * 4);
                    v = ((lo >> ((g & 2) * 2)) & 0x0f0f0f0fu)
                      | (((hi >> ((g & 3) * 2)) << 4) & 0x30303030u);
                    s = sub[2*g + lane/4];
                } else {
                    const unsigned lo = read4(w + (Bits == 5 ? 48 : 16) + (g/2)*32 + lane*4);
                    v = (lo >> ((g & 1) * 4)) & 0x0f0f0f0fu;
                    if constexpr (Bits == 5) v |= ((high5 >> g) << 4) & 0x10101010u;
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
            if constexpr (Bits != 8) {
                const int* sums16 = q + t*blocks*record + 64 + 2*lane;
                if constexpr (Bits == 6) {
                    const int offset = sums16[0]*sub[2*lane] + sums16[1]*sub[2*lane+1];
                    products[t] -= 32 * offset;
                } else {
                    int offset = (sums16[0] + sums16[1]) * factor(w + 4, lane, true);
                    const float bias = ordered_mul(minima[id], -d);
                    if (!finite_word(bias)) flags[t] |= 8;
                    offset += __shfl_xor(offset, 1, 8);
                    if constexpr (Bits == 5) {
                        offset += __shfl_xor(offset, 2, 8);
                        offset += __shfl_xor(offset, 4, 8);
                    }
                    corrections[t] = mad(bias, offset, corrections[t]);
                }
            }
            if constexpr (Bits == 8 || Bits == 6)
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
        if constexpr (Bits == 4) {
            correction = ordered_add(correction, __shfl_xor(correction, 4, 8));
            correction = ordered_add(correction, __shfl_xor(correction, 2, 8));
        }
        if constexpr (Bits == 5) correction = ordered_add(correction, 0.0f);
        if constexpr (Bits == 4 || Bits == 5) acc = ordered_add(acc, correction);
        if (!lane) {
            const unsigned at = (blockIdx.y*N + t)*rows + row;
            output[at] = acc;
            status[at] = flags[t];
        }
    }
}

#define PACKED_ROWS(name, bits) \
extern "C" __global__ void name(const unsigned char* w, const float* scales, const float* minima, \
    const float* parameters, const int* codes, float* out, unsigned* status, const unsigned long long* info) { \
    project<bits>(w, scales, minima, parameters, codes, out, status, info); \
}
PACKED_ROWS(zg_q8_0_rows, 8)
PACKED_ROWS(zg_q4_k_rows, 4)
PACKED_ROWS(zg_q5_k_rows, 5)
PACKED_ROWS(zg_q6_k_rows, 6)
