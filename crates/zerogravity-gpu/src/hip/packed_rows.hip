// Adapted from llama.cpp v1.1.1 ggml/src/ggml-cuda/{common.cuh,vecdotq.cuh}:
// ggml_cuda_dp4a, Q4/Q5 split nibbles, Q8_0 and K-block vector dots.
// IQ1/2/3 vec_dot_iq*_q8_1 lookups and MXFP4 get_int_from_table_16
// (HIP permutation path); accumulation from ggml-cpu/arch/x86/quants.c.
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

// Includes ordered.hip. MXFP4 has an odd byte stride.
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

// Q4_K/Q5_K: unpack the second four factors together. Each byte of
// the first four carries two high bits for its partner in the second four.
__device__ __forceinline__ int factor(unsigned base, unsigned extra, unsigned g) {
    const unsigned upper = (extra & 0x0f0f0f0fu) | ((base >> 2) & 0x30303030u);
    return ((g < 4 ? base : upper) >> (8*(g%4))) & 63;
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

enum Format {
    Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
    TQ1_0, TQ2_0, MXFP4, IQ4_NL, IQ4_XS,
    IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S
};

// Instantiated with this format's original Rust codec table.
extern __device__ __constant__ unsigned zg_table[];

__device__ __forceinline__ unsigned read2(const unsigned char* p) {
    return unsigned(p[0]) | (unsigned(p[1]) << 8);
}

__device__ __forceinline__ unsigned even_signs(unsigned signs) {
    signs &= 127;
    return signs | ((__builtin_popcount(signs) & 1) << 7);
}

// Four consecutive values in a 32-weight group. IQ1 grids are already
// signed and centered; keep the signed eighths out of the integer dot.
template<Format F>
__device__ __forceinline__ unsigned grid4(const unsigned char* w, unsigned g,
                                         unsigned lane, int& scale, int& shift) {
    const unsigned j = lane / 2, half4 = lane % 2, i = 4*g + j;
    unsigned index, signs;
    if constexpr (F == IQ1_S) {
        const unsigned meta = read2(w + 34 + 2*g);
        index = w[2+i] | (((meta >> (3*j)) & 7) << 8);
        scale = 1 + 2*((meta >> 12) & 7);
        return zg_table[2*index + half4];
    } else if constexpr (F == IQ1_M) {
        const unsigned meta = w[32 + i/2] >> (4*(j%2));
        index = w[i] | ((meta & 7) << 8);
        const unsigned factors = read2(w + 48 + 2*(g/2));
        scale = 1 + 2*((factors >> (6*(g%2) + 3*(lane/4))) & 7);
        shift = (meta & 8) ? -1 : 1;
        return zg_table[2*index + half4];
    } else if constexpr (F == IQ2_XXS || F == IQ3_XXS) {
        const unsigned meta = read4(w + (F == IQ2_XXS ? 6 + 8*g : 66 + 4*g));
        index = F == IQ2_XXS ? 2*w[2 + 8*g + j] + half4 : w[2 + 8*g + lane];
        signs = even_signs(meta >> (7*j));
        scale = 1 + 2*(meta >> 28);
    } else if constexpr (F == IQ2_XS) {
        const unsigned word = read2(w + 2 + 2*i);
        index = 2*(word & 511) + half4;
        signs = even_signs(word >> 9);
        scale = 1 + 2*((w[66+g] >> (4*(lane/4))) & 15);
    } else if constexpr (F == IQ2_S) {
        const unsigned hi = (w[66+g] >> (2*j)) & 3;
        index = 2*(w[2+i] | (hi << 8)) + half4;
        signs = w[34+i];
        scale = 1 + 2*((w[74+g] >> (4*(lane/4))) & 15);
    } else {
        const unsigned hi = (w[66+g] >> lane) & 1;
        index = w[2 + 8*g + lane] | (hi << 8);
        signs = w[74+i];
        scale = 1 + 2*((w[106 + g/2] >> (4*(g%2))) & 15);
    }
    // IQ2/3 magnitudes are strictly positive, so per-byte negation
    // cannot carry into the next code.
    const unsigned nibble = (signs >> (4*half4)) & 15;
    const unsigned bits = (nibble * 0x00204081u) & 0x01010101u;
    return (zg_table[index] ^ (255u * bits)) + bits;
}

__device__ __forceinline__ unsigned lookup4(const unsigned char* codes, unsigned lane) {
    const unsigned v = read4(codes + 4*(lane%4)) >> (4*(lane/4));
    const unsigned sel = v & 0x07070707u;
    const unsigned lo = __builtin_amdgcn_perm(zg_table[1], zg_table[0], sel);
    const unsigned hi = __builtin_amdgcn_perm(zg_table[3], zg_table[2], sel);
    return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((v & 0x08080808u) >> 1));
}

// GGML vec_dot_q5_{0,1}_q8_1_impl: consecutive high bits, split
// low nibbles. One lane per four consecutive codes, not per pair of dots.
template<Format F>
__device__ __forceinline__ unsigned small4(const unsigned char* w, unsigned lane) {
    if constexpr (F == MXFP4 || F == IQ4_NL) return lookup4(w + (F == MXFP4 ? 1 : 2), lane);
    if constexpr (F == Q4_0 || F == Q4_1) {
        // StaticSource strips the Q4_0 scale, not the Q4_1 scale and minimum.
        const unsigned lo = read4(w + (F == Q4_0 ? 0 : 4) + 4*(lane%4));
        const unsigned v = (lo >> (4*(lane/4))) & 0x0f0f0f0fu;
        if constexpr (F == Q4_0) return (v + 0x78787878u) ^ 0x80808080u;
        return v;
    }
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

// Four independent output channels per wave, or four input groups sharing
// one channel. Each eight-lane group retains the same ordered dot.
template<Format F, unsigned stride>
__device__ __forceinline__ void project(
    const unsigned char* weights, const float* scales, const float* minima,
    const float* parameters, const int* codes, float* output, unsigned* status,
    unsigned* certificate, const unsigned long long* info) {
    const unsigned rows = info[0], blocks = info[1];
    constexpr bool wave = ZG_COLUMNS == 16 || ZG_COLUMNS == 32;
    constexpr unsigned lanes = wave ? 32 : 8;
    constexpr unsigned N = wave ? ZG_COLUMNS / 4 : ZG_COLUMNS;
    const unsigned row_tile = ZG_INPUTS_FIRST ? blockIdx.y : blockIdx.x;
    const unsigned input_tile = ZG_INPUTS_FIRST ? blockIdx.x : blockIdx.y;
    const unsigned row = row_tile * (blockDim.x / lanes) + threadIdx.x / lanes;
    const unsigned group = (threadIdx.x % lanes) / 8, lane = threadIdx.x % 8;
    const unsigned first = input_tile * ZG_COLUMNS + group * N;
    if (row >= rows) return;
    static_assert(!ZG_INDEXED || ZG_COLUMNS == 1);
    const unsigned weight_row = row + (ZG_INDEXED ? unsigned(info[2 + first]) : 0u);
    constexpr bool lookup = F == MXFP4 || F == IQ4_NL;
    constexpr bool small = F == Q8_0 || F == Q4_0 || F == Q4_1 || F == Q5_0 || F == Q5_1 || lookup;
    constexpr unsigned groups = F == Q1_0 ? 4 : F == Q2_0 ? 2 : 1;
    constexpr bool grid = F == IQ1_S || F == IQ1_M || F == IQ2_XXS || F == IQ2_XS
                       || F == IQ2_S || F == IQ3_XXS || F == IQ3_S;
    constexpr unsigned record = (small || groups > 1) ? 8 : 80;
    float sums[N] = {}, corrections[N] = {};
    unsigned flags[N] = {};
    const unsigned paired = lookup ? blocks & ~1u : blocks / groups;
    if constexpr (wave) {
        static_assert(F == Q8_0);
        for (unsigned i = 0; i < blocks; i += 4) {
            // Consecutive 34-byte records. Each subgroup loads one weight
            // block, then all four consume each block in source order.
            const unsigned id = weight_row * blocks + i + group;
            const unsigned fragment = small4<F>(weights + id * stride, lane);
            const float weight = scales[id];
            #pragma unroll
            for (unsigned b = 0; b < 4; ++b) {
                const unsigned v = __shfl(fragment, b * 8 + lane, 32);
                const float d = __shfl(weight, b * 8, 32);
                #pragma unroll
                for (unsigned t = 0; t < N; ++t) {
                    const unsigned at = (first + t) * blocks + i + b;
                    const float scale = ordered_mul(d, parameters[4 * at + 2]);
                    if (!finite_word(scale)) flags[t] |= 8;
                    sums[t] = mad(scale, dot4(v, codes[8 * at + lane]), sums[t]);
                }
            }
        }
    } else for (unsigned i = 0; i < paired; ++i) {
        const unsigned id = weight_row * (blocks / groups) + i;
        const unsigned char* w = weights + id * stride;
        const unsigned input = first * blocks + i * groups;
        const int* q = codes + input * record;
        if constexpr (groups > 1) {
            // Q1_0 and Q2_0 span several independently scaled Q8_0 groups.
            float partial[N] = {};
            #pragma unroll
            for (unsigned g = 0; g < groups; ++g) {
                unsigned v;
                if constexpr (F == Q1_0) {
                    const unsigned bits = w[2 + 4*g + lane/2] >> (4*(lane%2));
                    v = ((~bits & 15) * 0x00204081u) & 0x01010101u;
                } else {
                    const unsigned b = w[2 + 8*g + lane];
                    const unsigned codes4 = (b & 3) | ((b & 12) << 6) | ((b & 48) << 12) | ((b & 192) << 18);
                    v = (codes4 + 0x7f7f7f7fu) ^ 0x80808080u;
                }
                #pragma unroll
                for (unsigned t = 0; t < N; ++t) {
                    const unsigned x = q[(t*blocks + g)*record + lane];
                    const float d = parameters[(input + t*blocks + g)*4 + 2];
                    if constexpr (F == Q1_0) {
                        // Negate selected bytes modulo 256, including -128. Isolate
                        // sign bits so no carry crosses a byte boundary.
                        const unsigned y = (((x & 0x7f7f7f7fu) ^ (127*v)) + v)
                                         ^ (x & 0x80808080u) ^ (v << 7);
                        partial[t] = mad(d, dot4(0x01010101u, y), partial[t]);
                    } else {
                        float& acc = (i & 1) ? corrections[t] : sums[t];
                        acc = mad(ordered_mul(scales[id], d), dot4(v, x), acc);
                    }
                }
            }
            if constexpr (F == Q1_0) {
                #pragma unroll
                for (unsigned t = 0; t < N; ++t)
                    sums[t] = __builtin_fmaf(scales[id], partial[t], sums[t]);
            }
            continue;
        }
        const signed char* sub = reinterpret_cast<const signed char*>(w + (F == Q6_K ? 192 : 0));
        int products[N] = {}, shifts[N] = {};
        int minimum = 0;
        if constexpr (small) {
            const unsigned v = small4<F>(w, lane);
            #pragma unroll
            for (unsigned t = 0; t < N; ++t)
                products[t] = dot4(v, q[t*blocks*record + lane]);
        } else {
            constexpr bool affine = F == Q4_K || F == Q5_K;
            const unsigned base = affine ? read4(w + 4) : 0;
            const unsigned extra = affine ? read4(w + 12) : 0;
            if constexpr (affine) minimum = factor(read4(w + 8), extra >> 4, lane);
            const unsigned high5 = F == Q5_K ? read4(w + 16 + lane * 4) : 0;
            #pragma unroll
            for (unsigned g = 0; g < 8; ++g) {
                unsigned v;
                int s = 1, shift = 0;
                if constexpr (grid) {
                    v = grid4<F>(w, g, lane, s, shift);
                } else if constexpr (F == TQ1_0) {
                    v = trits4(w, g*32 + lane*4);
                } else if constexpr (F == IQ4_XS) {
                    const unsigned lo = w[4 + g/2] >> (4*(g%2));
                    const unsigned hi = w[2 + g/4] >> (2*(g%4));
                    s = int((lo & 15) | ((hi & 3) << 4)) - 32;
                    v = lookup4(w + 8 + 16*g, lane);
                } else if constexpr (F == TQ2_0 || F == Q2_K || F == Q3_K) {
                    constexpr unsigned start = F == Q3_K ? 32 : F == Q2_K ? 16 : 0;
                    const unsigned packed = read4(w + start + (g/4)*32 + lane*4);
                    v = (packed >> ((g % 4) * 2)) & 0x03030303u;
                    const unsigned j = 2*g + lane/4;
                    if constexpr (F == Q2_K) s = w[j] & 15;
                    if constexpr (F == Q3_K) {
                        const unsigned lo = w[96 + j%8] >> (4*(j/8));
                        const unsigned hi = w[104 + j%4] >> (2*(j/4));
                        s = int((lo & 15) | ((hi & 3) << 4)) - 32;
                        v |= ((~read4(w + 4*lane) >> g) & 0x01010101u) * 252;
                    }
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
                    s = factor(base, extra, g);
                }
                // Amortize byte scaling over a full tile. Only fold factors
                // that fit signed bytes; keep the IQ1_M shift dot separate.
                constexpr bool fold = N == 8 && (F == Q2_K || F == IQ1_S || F == IQ1_M);
                unsigned shift4 = 0;
                if constexpr (fold) {
                    if constexpr (F == Q2_K) {
                        v *= unsigned(s); // 3 * 15: no carry between bytes
                    } else {
                        // Ternary 0, 1, -1 select bytes 0, 1, 3 of [0, s, 0, -s].
                        v = __builtin_amdgcn_perm(0, unsigned(s) * 0xff000100u, v & 0x03030303u);
                        if constexpr (F == IQ1_M)
                            shift4 = (unsigned(shift * s) & 255) * 0x01010101u;
                    }
                }
                #pragma unroll
                for (unsigned t = 0; t < N; ++t) {
                    const unsigned x = q[t*blocks*record + 8*g + lane];
                    if constexpr (fold) {
                        products[t] = dot4(v, x, products[t]);
                        if constexpr (F == IQ1_M) shifts[t] = dot4(shift4, x, shifts[t]);
                    } else {
                        products[t] += s * dot4(v, x);
                        if constexpr (F == IQ1_M)
                            shifts[t] += (shift * s) * dot4(0x01010101u, x);
                    }
                }
            }
        }
        #pragma unroll
        for (unsigned t = 0; t < N; ++t) {
            const float d = parameters[(input + t*blocks)*4 + 2];
            const float scale = ordered_mul(scales[id], d);
            if (!finite_word(scale)) flags[t] |= 8;
            if constexpr (F == Q4_0) {
                // Aligned Q4_0 is one integer sum and one FMA per block.
                #pragma unroll
                for (int mask = 4; mask; mask >>= 1)
                    products[t] += __shfl_xor(products[t], mask, 8);
            }
            if constexpr (F == Q4_1 || F == Q5_1) {
                // Q8_1 stores half(sum(q) * unrounded_d). Accumulate the
                // offset separately in block order, not in the dot FMA.
                const float sum = parameters[(input + t*blocks)*4 + 3];
                const float offset = ordered_mul(minima[id], sum);
                if (!finite_word(offset)) flags[t] |= 8;
                corrections[t] = ordered_add(corrections[t], offset);
            } else if constexpr (!small) {
                const int* sums16 = q + t*blocks*record + 64 + 2*lane;
                if constexpr (F == IQ1_S) {
                    // One integer correction per block, not one FMA per lane.
                    const unsigned meta = read2(w + 34 + 2*lane);
                    const int s = 1 + 2*((meta >> 12) & 7);
                    int offset = (sums16[0] + sums16[1]) * ((meta & 0x8000) ? -s : s);
                    #pragma unroll
                    for (int mask = 4; mask; mask >>= 1)
                        offset += __shfl_xor(offset, mask, 8);
                    corrections[t] = mad(scale, offset, corrections[t]);
                } else if constexpr (F == IQ1_M) {
                    corrections[t] = mad(scale, shifts[t], corrections[t]);
                } else if constexpr (F == Q6_K) {
                    const int offset = sums16[0]*sub[2*lane] + sums16[1]*sub[2*lane+1];
                    products[t] -= 32 * offset;
                } else if constexpr (F == TQ1_0 || F == TQ2_0) {
                    // Adjacent Q8_K sums, not the interleaved product lanes.
                    products[t] -= sums16[0] + sums16[1];
                } else if constexpr (F == Q2_K) {
                    const int offset = sums16[0]*(w[2*lane] >> 4) + sums16[1]*(w[2*lane+1] >> 4);
                    const float bias = ordered_mul(minima[id], -d);
                    if (!finite_word(bias)) flags[t] |= 8;
                    sums[t] = mad(bias, offset, sums[t]);
                } else if constexpr (F == Q4_K || F == Q5_K) {
                    int offset = (sums16[0] + sums16[1]) * minimum;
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
            if constexpr (lookup) {
                // Independent even/odd chains, joined before the lane sum.
                if (i & 1) corrections[t] = mad(scale, products[t], corrections[t]);
                else sums[t] = mad(scale, products[t], sums[t]);
            } else {
                // Round the corrected integer lane to FP32 (Q6_K can exceed
                // 24 bits), then fuse once. Widening can lose a midpoint bit.
                sums[t] = mad(scale, products[t], sums[t]);
            }
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < N; ++t) {
        float acc = sums[t], correction = corrections[t];
        if constexpr (lookup || F == Q2_0) acc = ordered_add(acc, correction);
        #pragma unroll
        for (int mask = 4; mask; mask >>= 1) {
            if constexpr (F != Q4_0) acc = ordered_add(acc, __shfl_xor(acc, mask, 8));
            if constexpr (F == IQ1_M)
                correction = ordered_add(correction, __shfl_xor(correction, mask, 8));
        }
        if constexpr (F == IQ1_S || F == IQ1_M)
            acc = ordered_add(acc, ordered_mul(0.125f, correction));
        if constexpr (F == IQ2_XXS || F == IQ2_XS || F == IQ2_S)
            acc = ordered_mul(acc, 0.125f);
        if constexpr (F == IQ3_XXS) acc = ordered_mul(acc, 0.25f);
        if constexpr (lookup) {
            if (paired != blocks) {
                const unsigned id = weight_row * blocks + paired;
                const unsigned input = (first + t)*blocks + paired;
                const float scale = ordered_mul(scales[id], parameters[4*input + 2]);
                if (!finite_word(scale)) flags[t] |= 8;
                int tail = dot4(small4<F>(weights + id*stride, lane), codes[8*input + lane]);
                #pragma unroll
                for (int mask = 4; mask; mask >>= 1)
                    tail += __shfl_xor(tail, mask, 8);
                acc = mad(scale, tail, acc);
            }
        }
        if constexpr (F == Q4_K) {
            correction = ordered_add(correction, __shfl_xor(correction, 4, 8));
            correction = ordered_add(correction, __shfl_xor(correction, 2, 8));
        }
        if constexpr (F == Q5_K) correction = ordered_add(correction, 0.0f);
        if constexpr (F == Q4_K || F == Q5_K || F == Q4_1 || F == Q5_1) acc = ordered_add(acc, correction);
        if (!lane) {
            const unsigned at = (first + t)*rows + row;
            output[at] = acc;
            status[at] = flags[t];
            if constexpr (ZG_CERTIFY) {
                const unsigned fault = flags[t] | (finite_word(acc) ? 0u : ZG_NONFINITE_VALUE);
                if (fault) atomicOr(certificate, fault);
            }
        }
    }
}

#if ZG_CERTIFY
#define ZG_CERT_ARG unsigned* certificate,
#define ZG_CERT_WORD certificate
#else
#define ZG_CERT_ARG
#define ZG_CERT_WORD nullptr
#endif
#define PACKED_ROWS(name, format, stride) \
extern "C" __global__ void name(const unsigned char* w, const float* scales, const float* minima, \
    const float* parameters, const int* codes, float* out, unsigned* status, ZG_CERT_ARG const unsigned long long* info) { \
    project<format, stride>(w, scales, minima, parameters, codes, out, status, ZG_CERT_WORD, info); \
}
