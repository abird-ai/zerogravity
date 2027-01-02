// Adapted from llama.cpp 1.1.1 ggml-cuda/{softmax,unary,ssm-conv,norm,rope}.cu
// and the AVX2/FMA vector exponential in ggml-cpu/vec.h.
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

// ReferenceV1 vector exponential: shared by padded attention and vector
// SiLU, distinct from scalar expf for scalar SiLU, sigmoid and GDN.
__device__ __forceinline__ float vector_exp(float x) {
    if (x < -128.0f) return 0.0f;
    const float z = __builtin_fmaf(x, 0x1.715476p0f, 0x1.8p23f);
    const float n = ordered_add(z, -0x1.8p23f);
    const float b = __builtin_fmaf(-n, 0x1.7f7d1cp-20f, __builtin_fmaf(-n, 0x1.62e4p-1f, x));
    const unsigned e = __float_as_uint(z) << 23;
    const float u = ordered_mul(b, b);
    const float hi = __builtin_fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f);
    const float lo = __builtin_fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f);
    const float j = __builtin_fmaf(__builtin_fmaf(hi, u, lo), u, ordered_mul(0x1.ffffecp-1f, b));
    if (fabsf(n) <= 126.0f) {
        const float k = __uint_as_float(e + 0x3f800000u);
        return __builtin_fmaf(j, k, k);
    }
    const unsigned g = n <= 0.0f ? 0x82000000u : 0;
    const float s1 = __uint_as_float(g + 0x7f000000u), s2 = __uint_as_float(e - g);
    return fabsf(n) > 192.0f ? ordered_mul(s1, s1) : ordered_mul(__builtin_fmaf(j, s2, s2), s1);
}

// Broadcast the maximum before reusing the same storage for subtotals.
__device__ __forceinline__ float block_max(float high, float* partial) {
    const unsigned tid = threadIdx.x;
    partial[tid] = high;
    __syncthreads();
    for (unsigned stride = 64; stride; stride >>= 1) {
        if (tid < stride) partial[tid] = fmaxf(partial[tid], partial[tid + stride]);
        __syncthreads();
    }
    high = partial[0];
    __syncthreads();
    return high;
}

// Same two roundings as attention_softmax::reciprocal. For m > 2^52,
// the first 52 quotient bits are zero: start at rem=2^52 and generate
// the remaining 53. The row exponent affects only the final encoding.
__device__ __forceinline__ float inverse_sum(double sum) {
    const unsigned long long bits = __double_as_longlong(sum);
    const unsigned long long unit = 1ull << 52;
    const unsigned long long m = (bits & (unit - 1)) | unit;
    unsigned long long inv = (2046 - (bits >> 52)) << 52;
    if (m != unit) {
        unsigned long long rem = unit, q = 0;
        for (int i = 0; i < 53; ++i) {
            rem <<= 1;
            q = (q << 1) + (rem >= m);
            if (rem >= m) rem -= m;
        }
        if (2*rem > m || (2*rem == m && (q & 1))) ++q;
        inv -= 2*unit - q;
    }
    return float(__longlong_as_double(inv));
}

// One workgroup per head. Mask before reading; future probabilities
// must be canonical zero even when the preceding row was longer.
extern "C" __global__ __launch_bounds__(128)
void zg_f32_softmax(const float* scores, float* probabilities, unsigned* status,
                    const unsigned long long* info) {
    #pragma clang fp reassociate(off)
    const unsigned cap = info[0], valid = info[1] + blockIdx.y, tid = threadIdx.x;
    const unsigned offset = (blockIdx.y * gridDim.x + blockIdx.x) * cap;
    scores += offset;
    probabilities += offset;
    // Wide rows stage exponentials in the private result, freeing the
    // entire local array for ordered subtotals. No context-sized LDS growth.
    constexpr unsigned cached = ZG_SOFTMAX_CACHE;
    static_assert(cached / 8 >= 128 && cached % 8 == 0 &&
                  (ZG_SOFTMAX_MAX + 7) / 8 <= cached, "softmax LDS geometry");
    __shared__ float local[cached], small[cached / 8];
    float* partial = valid <= cached ? small : local;
    float* values = valid <= cached ? local : probabilities;
    float high = __uint_as_float(0xff800000u);
    for (unsigned i = tid; i < valid; i += 128) {
        const float x = scores[i];
        if (!finite_word(x) && !(info[2] && __float_as_uint(x) == 0xff800000u))
            atomicOr(status, ZG_NONFINITE_VALUE);
        high = fmaxf(high, x);
        if (valid <= cached) local[i] = x;
    }
    high = block_max(high, partial);
    for (unsigned i = tid; i < ((valid + 7) & ~7u); i += 128) {
        float e = 0.0f;
        if (i < valid) {
            const float x = valid <= cached ? local[i] : scores[i];
            if (!info[2] || __float_as_uint(x) != 0xff800000u)
                e = vector_exp(ordered_add(x, -high));
            values[i] = e;
        }
        const float sum = ordered_sum_lanes8(e);
        if ((tid & 7) == 0) partial[i / 8] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        double sum = 0.0;
        for (unsigned i = 0; i < (valid + 7) / 8; ++i) sum += double(partial[i]);
        if (!finite_word(high) || !(sum >= 1.0 && sum <= double(valid))) {
            atomicOr(status, info[2] ? ZG_INVALID_REDUCTION : ZG_NONFINITE_VALUE);
            sum = 1.0;
        }
        partial[0] = inverse_sum(sum);
    }
    __syncthreads();
    for (unsigned i = tid; i < cap; i += 128) {
        const float y = i < valid ? ordered_mul(values[i], partial[0]) : 0.0f;
        probabilities[i] = y;
        if (!finite_word(y)) atomicOr(status, ZG_NONFINITE_VALUE);
    }
}

// Arm optimized-routines 97362b2eab91d35d30c4ac2c8c79dcd4dae4331b,
// math/{expf,logf}.c, via source_transcendentals.rs and its resident tables.
// Copyright (c) 2017-2025 Arm Limited. MIT, see ../../LICENSE-ARM-MATH.
__device__ __forceinline__ float scalar_exp(float x, const double* t) {
    if (x > __uint_as_float(0x42b17217u)) return __uint_as_float(0x7f800000u);
    if (!(x >= __uint_as_float(0xc2cff1b4u))) return 0.0f;
    const double kd = __builtin_fma(double(x), t[64], 0x1.8p52) - 0x1.8p52;
    const int k = int(kd);
    const double r = __builtin_fma(double(x), t[64], -kd);
    const double scale = t[k & 31] * __longlong_as_double((1023ll + (k >> 5)) << 52);
    const double p = __builtin_fma(t[65], r, t[66]);
    return float(__builtin_fma(p, r*r, __builtin_fma(t[67], r, 1.0)) * scale);
}

__device__ __forceinline__ float scalar_log(float x, const double* t) {
    if (x == 1.0f) return 0.0f;
    const unsigned ix = __float_as_uint(x), tmp = ix - 0x3f330000u;
    const unsigned i = 32 + 2*((tmp >> 19) & 15);
    const double z = double(__uint_as_float(ix - (tmp & 0xff800000u)));
    const double r = __builtin_fma(z, t[i], -1.0);
    const double y0 = __builtin_fma(double(tmp >> 23), t[68], t[i+1]);
    const double y = __builtin_fma(t[69], r*r, __builtin_fma(t[70], r, t[71]));
    return float(__builtin_fma(y, r*r, y0 + r));
}

// Binary64 division gives >2p bits for the quotient of two FP32 values.
__device__ __forceinline__ float rounded_quotient(float x, float den) {
    return float(double(x) / double(den));
}

__device__ __forceinline__ float sigmoid(float x, const double* tables) {
    return rounded_quotient(1.0f, ordered_add(1.0f, scalar_exp(-x, tables)));
}

template<bool Scalar>
__device__ __forceinline__ float silu_value(float x, const double* tables, unsigned* status) {
    if (!Scalar && (!finite_word(x) || fabsf(x) > 256.0f)) atomicOr(status, ZG_INTERVAL);
    const float e = Scalar ? scalar_exp(-x, tables) : vector_exp(-x);
    // Do not multiply x by a rounded sigmoid here.
    return rounded_quotient(x, ordered_add(1.0f, e));
}

// Independent strided halves or two projections. Check before sigmoid:
// a saturated gate must not hide a nonfinite logit.
extern "C" __global__ __launch_bounds__(128)
void zg_f32_split_silu(const float* low, const float* gate, const double* tables,
                       float* activated, float* scatter, unsigned* status,
                       const unsigned long long* info) {
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    const unsigned n = info[0], width = info[1], streams = info[2];
    const bool merged = info[1] >> 32, vector = info[2] >> 32;
    const float scale = __uint_as_float(unsigned(info[3]));
    if (i < n) {
        const float x = ordered_mul(low[merged ? i + (i / width) * streams : i], scale);
        const float y = vector ? silu_value<false>(x, tables, status)
                               : silu_value<true>(x, tables, status);
        activated[i] = y;
        if (!finite_word(x) || !finite_word(y)) atomicOr(status, ZG_NONFINITE_VALUE);
    } else {
        const unsigned j = i - n;
        if (j >= (n / width) * streams) return;
        const float x = ordered_mul(gate[merged ? j + (1 + j / streams) * width : j], scale);
        const float y = ordered_mul(__uint_as_float(unsigned(info[3] >> 32)), sigmoid(x, tables));
        scatter[j] = y;
        if (!finite_word(x) || !finite_word(y)) atomicOr(status, ZG_NONFINITE_VALUE);
    }
}

template<bool Scalar>
__device__ __forceinline__ void apply_silu(const float* input, const float* multiplier,
    const double* tables, float* output, unsigned* status, const unsigned long long* info) {
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    if (i >= info[0]) return;
    // Zero width keeps the ordinary flat bindings. Merged rows alternate gate and up.
    const unsigned width = info[2];
    const unsigned gate = width ? i + (i / width) * width : i;
    const float x = input[gate];
    float y = silu_value<Scalar>(x, tables, status);
    if (info[1]) y = ordered_mul(y, multiplier[gate + width]);
    output[i] = y;
    if (!finite_word(y)) atomicOr(status, ZG_NONFINITE_VALUE);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_silu(const float* input, const float* multiplier, float* output,
                 unsigned* status, const unsigned long long* info) {
    apply_silu<false>(input, multiplier, nullptr, output, status, info);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_scalar_silu(const float* input, const float* multiplier, const double* tables,
                        float* output, unsigned* status, const unsigned long long* info) {
    apply_silu<true>(input, multiplier, tables, output, status, info);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_vector_dot(const float* weights, const float* inputs, float* output,
                       unsigned* status, const unsigned long long* info) {
    const unsigned row = blockIdx.x*4 + threadIdx.x/32, width = info[1];
    if (row >= info[0]) return;
    const float y = source_wave_dot(weights, inputs + row*width, width);
    if (threadIdx.x % 32 == 0) {
        output[row] = y;
        if (!finite_word(y)) atomicOr(status, ZG_NONFINITE_VALUE);
    }
}

// Bitonic permutation of rounded scores, breaking ties by lower index.
// Each pair has a single writer; alternate adjacent runs until the last.
__device__ __forceinline__ void rank_probabilities(const float* p, unsigned short* order,
                                                   unsigned padded) {
    for (unsigned span = 2; span <= padded; span <<= 1) {
        for (unsigned stride = span / 2; stride; stride >>= 1) {
            for (unsigned pair = threadIdx.x; pair < padded / 2; pair += 128) {
                // Insert a zero bit at stride to enumerate the left endpoints.
                const unsigned left = 2 * pair - (pair & (stride - 1));
                const unsigned right = left + stride;
                const unsigned a = order[left], b = order[right];
                const bool b_first = p[b] > p[a] || (p[b] == p[a] && b < a);
                if (b_first == ((left & span) == 0)) {
                    order[left] = b;
                    order[right] = a;
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_pool_sum(const float* key, const float* prior, float* next, float* pooled,
                     unsigned* status, const unsigned long long* info) {
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    const unsigned width = info[0], rows = unsigned(info[1]), phase = info[1] >> 32;
    if (i >= width) return;
    // Independent groups, serial source order within each channel. Only the
    // first group may consume prior; only the last writes the new partial.
    const unsigned group = blockIdx.y, ratio = info[2];
    const unsigned start = group ? group*ratio - phase : 0;
    const unsigned used = group ? 0 : phase;
    const unsigned count = rows - start < ratio - used ? rows - start : ratio - used;
    // Copy each fresh first key (including -0), never add it to a zero seed.
    float sum = key[start*width + i];
    if (used) sum = ordered_add(prior[i], sum);
    for (unsigned r = 1; r < count; ++r)
        sum = ordered_add(sum, key[(start+r)*width + i]);
    const bool complete = used + count == ratio;
    const float mean = complete ? ordered_mul(sum, __uint_as_float(unsigned(info[3]))) : 0.0f;
    if (complete || !group) pooled[group*width + i] = mean;
    if (start + count == rows) next[i] = complete ? 0.0f : sum;
    if (!finite_word(sum) || !finite_word(mean)) atomicOr(status, ZG_NONFINITE_VALUE);
}

// One Wave32 per group. The same ordered head fold feeds both the grid
// producer and the single-workgroup fallback without score scratch.
__device__ __forceinline__ void pool_score(const float* query, const float* keys, float* scores,
    unsigned group, unsigned* status, const unsigned long long* info) {
    const unsigned width = info[0], heads = info[1], lane = threadIdx.x % 32;
    const float scale = __uint_as_float(unsigned(info[3]));
    float score = 0.0f;
    bool invalid = false;
    for (unsigned h = 0; h < heads; ++h) {
        const float dot = source_wave_dot(query + h*width, keys + group*width, width);
        // ReLU can hide a nonfinite dot.
        if (!lane) {
            invalid |= !finite_word(dot);
            score = __builtin_fmaf(fmaxf(dot, 0.0f), scale, score);
        }
    }
    if (!lane) {
        if (invalid || !finite_word(score)) {
            atomicOr(status, ZG_NONFINITE_VALUE);
            score = 0.0f;
        }
        scores[group] = score;
    }
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_pool_scores(const float* query, const float* keys, float* scores,
                        unsigned* status, const unsigned long long* info) {
    const unsigned group = blockIdx.x*4 + threadIdx.x/32;
    if (group < unsigned(info[2])) pool_score(query, keys, scores, group, status, info);
}

template<unsigned Groups>
__device__ __forceinline__ void pool_select(const float* query, const float* keys,
    const float* precomputed, float* output, unsigned* status, const unsigned long long* info) {
    static_assert(Groups <= 65536 && (Groups & (Groups - 1)) == 0, "pool rank geometry");
    const unsigned complete = unsigned(info[2]), k = info[2] >> 32;
    const unsigned tid = threadIdx.x, lane = tid % 32;
    __shared__ float scores[Groups];
    __shared__ unsigned short order[Groups];
    if (precomputed) {
        for (unsigned group = tid; group < complete; group += 128)
            scores[group] = precomputed[group];
    } else {
        for (unsigned group = tid / 32; group < complete; group += 4)
            pool_score(query, keys, scores, group, status, info);
    }
    unsigned padded = 1;
    while (padded < complete) padded <<= 1;
    for (unsigned i = tid; i < padded; i += 128) {
        order[i] = i;
        if (i >= complete) scores[i] = -1.0f;
    }
    __syncthreads();
    rank_probabilities(scores, order, padded);

    // Compact the winning prefix in group order, not rank order. The entire
    // first wave ballots each tile, including lanes beyond the final group.
    if (tid >= 32) return;
    const unsigned last = order[k - 1];
    const float cutoff = scores[last];
    unsigned count = 0;
    for (unsigned base = 0; base < complete; base += 32) {
        const unsigned id = base + lane;
        const float score = id < complete ? scores[id] : -1.0f;
        const bool keep = score > cutoff || (score == cutoff && id <= last);
        const unsigned mask = unsigned(__ballot(keep));
        const unsigned index = count + __builtin_popcount(mask & ((1u << lane) - 1));
        if (keep && index < k) output[index] = float(id);
        count += __builtin_popcount(mask);
    }
    if (!lane) {
        if (count != k) atomicOr(status, ZG_INVALID_REDUCTION);
        output[k] = scores[order[k]] == cutoff ? 1.0f : 0.0f;
    }
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_pool_select(const float* query, const float* keys, float* output,
                        unsigned* status, const unsigned long long* info) {
    pool_select<ZG_TOP_K_MAX>(query, keys, nullptr, output, status, info);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_pool_select_wide(const float* query, const float* keys, float* output,
                             unsigned* status, const unsigned long long* info) {
    pool_select<ZG_POOL_MAX>(query, keys, nullptr, output, status, info);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_pool_rank(const float* scores, float* output,
                      unsigned* status, const unsigned long long* info) {
    pool_select<ZG_TOP_K_MAX>(nullptr, nullptr, scores, output, status, info);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_pool_rank_wide(const float* scores, float* output,
                           unsigned* status, const unsigned long long* info) {
    pool_select<ZG_POOL_MAX>(nullptr, nullptr, scores, output, status, info);
}

// One unpadded softmax per block. Padding is only for the permutation:
// scalar tails contribute individually to the ordered binary64 total.
extern "C" __global__ __launch_bounds__(128)
void zg_f32_softmax_top_k(const float* logits, const double* tables, float* output,
                          unsigned* status, const unsigned long long* info) {
    #pragma clang fp reassociate(off)
    static_assert(ZG_TOP_K_MAX / 8 >= 128 && ZG_TOP_K_MAX <= 65536 &&
                  (ZG_TOP_K_MAX & (ZG_TOP_K_MAX - 1)) == 0, "top-k LDS geometry");
    const unsigned width = info[0], k = info[1], tid = threadIdx.x;
    const bool vector = info[2] != 0;
    logits += blockIdx.x * width;
    output += blockIdx.x * (2 * k);
    __shared__ float p[ZG_TOP_K_MAX], partial[ZG_TOP_K_MAX / 8];
    __shared__ unsigned short order[ZG_TOP_K_MAX];
    float high = __uint_as_float(0xff800000u);
    for (unsigned i = tid; i < width; i += 128) {
        float x = logits[i];
        if (!finite_word(x)) {
            atomicOr(status, ZG_NONFINITE_VALUE);
            x = 0.0f;
        }
        p[i] = x;
        high = fmaxf(high, x);
    }
    high = block_max(high, partial);
    const unsigned full = vector ? (width & ~7u) : 0;
    for (unsigned i = tid; i < full; i += 128) {
        const float e = vector_exp(ordered_add(p[i], -high));
        p[i] = e;
        const float sum = ordered_sum_lanes8(e);
        if ((tid & 7) == 0) partial[i / 8] = sum;
    }
    for (unsigned i = full + tid; i < width; i += 128)
        p[i] = scalar_exp(ordered_add(p[i], -high), tables);
    __syncthreads();
    if (!tid) {
        double sum = 0.0;
        if (vector) {
            for (unsigned i = 0; i < full / 8; ++i) sum += double(partial[i]);
            for (unsigned i = full; i < width; ++i) sum += double(p[i]);
        } else {
            float total = 0.0f;
            for (unsigned i = 0; i < width; ++i) total = ordered_add(total, p[i]);
            sum = double(total);
        }
        if (!(sum >= 1.0 && sum <= double(width))) {
            atomicOr(status, ZG_INVALID_REDUCTION);
            sum = 1.0;
        }
        partial[0] = vector ? inverse_sum(sum) : float(sum);
    }
    __syncthreads();
    const float scale = partial[0];
    unsigned padded = 1;
    while (padded < width) padded <<= 1;
    for (unsigned i = tid; i < padded; i += 128) {
        order[i] = i;
        if (i >= width) {
            p[i] = -1.0f;
            continue;
        }
        float y = vector ? ordered_mul(p[i], scale) : rounded_quotient(p[i], scale);
        if (!(y >= 0.0f && y <= 1.0f)) {
            atomicOr(status, finite_word(y) ? ZG_INTERVAL : ZG_NONFINITE_VALUE);
            y = 0.0f;
        }
        p[i] = y;
    }
    __syncthreads();
    rank_probabilities(p, order, padded);
    if (!tid) {
        float mass = 0.0f;
        if (vector) {
            double total = 0.0;
            for (unsigned r = 0; r < k; ++r) total += double(p[order[r]]);
            mass = float(total);
        } else {
            for (unsigned r = 0; r < k; ++r) mass = ordered_add(mass, p[order[r]]);
        }
        if (!finite_word(mass) || mass <= 0.0f) {
            atomicOr(status, ZG_INVALID_REDUCTION);
            mass = 1.0f;
        }
        partial[0] = vector ? fmaxf(mass, 0x1p-14f) : mass;
    }
    __syncthreads();
    for (unsigned r = tid; r < k; r += 128) {
        const unsigned id = order[r];
        const float weight = rounded_quotient(p[id], partial[0]);
        output[2*r] = float(id);
        output[2*r+1] = weight;
        if (!finite_word(weight)) atomicOr(status, ZG_NONFINITE_VALUE);
    }
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_ranked_sum(const float* rows, const float* weights, const float* shared,
                       const float* gate, const double* tables, float* output,
                       unsigned* status, const unsigned long long* info) {
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    if (i >= info[0]) return;
    const unsigned width = info[1], ranks = info[2], token = i / width;
    const unsigned first = token * ranks, channel = i % width;
    float sum = 0.0f;
    for (unsigned r = 0; r < ranks; ++r) {
        const unsigned row = first + r;
        // Optional validated inverse permutation: keep rank order even when
        // the producer writes expert-major rows directly into this plane.
        const unsigned src = info[3] ? unsigned(info[4 + row]) : row;
        sum = ordered_add(sum, ordered_mul(rows[src * width + channel], weights[row]));
    }
    const float g = gate[token];
    const float y = ordered_add(sum, ordered_mul(shared[i], sigmoid(g, tables)));
    output[i] = y;
    // A nonfinite gate can yield a finite sigmoid, unlike the linear inputs.
    if (!finite_word(g) || !finite_word(y)) atomicOr(status, ZG_NONFINITE_VALUE);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_mix(const float* input, const float* gate, const double* tables,
                float* output, unsigned* status, const unsigned long long* info) {
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    if (i >= info[0]) return;
    const unsigned width = info[1], streams = info[2];
    const unsigned base = (i / width) * streams * width + i % width;
    float sum = 0.0f;
    for (unsigned s = 0; s < streams; ++s) {
        const unsigned j = base + s * width;
        const float w = gate[j];
        if (!finite_word(w)) atomicOr(status, ZG_NONFINITE_VALUE);
        sum = ordered_add(sum, ordered_mul(input[j], sigmoid(w, tables)));
    }
    const float y = ordered_mul(sum, __uint_as_float(unsigned(info[3])));
    output[i] = y;
    if (!finite_word(y)) atomicOr(status, ZG_NONFINITE_VALUE);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_inject(const float* input, const float* scatter, const float* value,
                   float* output, unsigned* status, const unsigned long long* info) {
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    if (i >= info[0]) return;
    const unsigned width = info[1], streams = info[2], row = i / width;
    const unsigned j = (row / streams) * width + i % width;
    const float y = ordered_add(input[i], ordered_mul(scatter[row], value[j]));
    output[i] = y;
    if (!finite_word(y)) atomicOr(status, ZG_NONFINITE_VALUE);
}

// Controls: three multipliers, recent, older, EOS, then (offset, modulus) pairs.
extern "C" __global__ __launch_bounds__(128)
void zg_ngram_rows(const unsigned* tokens, const unsigned long long* controls,
                   unsigned* output, unsigned* status, const unsigned long long* info) {
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    if (i >= info[0]) return;
    const unsigned heads = info[1], t = i / heads, h = i % heads;
    const unsigned recent = t ? tokens[t-1] : unsigned(controls[3]);
    const unsigned older = t > 1 ? tokens[t-2] : unsigned(controls[4-t]);
    const unsigned eos = controls[5];
    const unsigned long long offset = controls[6+2*h], modulus = controls[7+2*h];
    if (!modulus || offset >= (1ull<<32) || modulus > (1ull<<32) - offset) {
        atomicOr(status, ZG_INTERVAL);
        output[i] = 0;
        return;
    }
    // The current token, including EOS, sees its predecessors.
    unsigned long long key = (tokens[t] * controls[0]) ^ (recent * controls[1]);
    if (h >= heads / 2) key ^= (recent == eos ? eos : older) * controls[2];
    output[i] = unsigned(offset + key % modulus);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_scale(const float* input, const double* tables, float* output,
                  unsigned* status, const unsigned long long* info) {
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    if (i >= info[0]) return;
    const float x = ordered_mul(input[i], __uint_as_float(unsigned(info[1])));
    const float y = info[2] ? ordered_mul(__uint_as_float(unsigned(info[3])), sigmoid(x, tables)) : x;
    output[i] = y;
    if (!finite_word(x) || !finite_word(y)) atomicOr(status, ZG_NONFINITE_VALUE);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_sigmoid(const float* gate, const float* value, const double* tables,
                    float* output, unsigned* status, const unsigned long long* info) {
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    if (i >= info[0]) return;
    const float y = ordered_mul(value[i], sigmoid(gate[i], tables));
    output[i] = y;
    if (!finite_word(gate[i]) || !finite_word(y)) atomicOr(status, ZG_NONFINITE_VALUE);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_coefficients(const float* alpha, const float* beta, const float* dt,
                         const float* a, const double* tables, float* packed,
                         float* softplus, float* raw, unsigned* status,
                         const unsigned long long* info) {
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    if (i >= info[0]) return;
    const bool use_log1p = info[2] != 0;
    const unsigned h = i % unsigned(info[3]);
    if (use_log1p) {
        if (!finite_word(alpha[i]) || !finite_word(beta[i]) ||
            !finite_word(dt[h]) || !finite_word(a[h])) atomicOr(status, ZG_NONFINITE_VALUE);
    } else if (!finite_word(alpha[i]) || !finite_word(beta[i]) ||
               fabsf(alpha[i]) > 128.0f || fabsf(beta[i]) > 128.0f) {
        atomicOr(status, ZG_INTERVAL);
    }
    const float x = ordered_add(alpha[i], dt[h]);
    float sp = x;
    if (x <= 20.0f) {
        const float e = scalar_exp(x, tables);
        if (use_log1p) {
            // Widen the rounded expf, not its approximation. Tiny e rounds back to itself.
            sp = e < 0x1p-24f ? e : float(log1p(double(e)));
        } else {
            sp = x < -20.0f ? e : scalar_log(ordered_add(1.0f, e), tables);
        }
    }
    const float log_gain = ordered_mul(sp, a[h]);
    const float gain = scalar_exp(log_gain, tables), b = sigmoid(beta[i], tables);
    const float scale = __uint_as_float(unsigned(info[1]));
    softplus[i] = sp;
    raw[i] = log_gain;
    packed[i*3] = gain;
    packed[i*3+1] = b;
    packed[i*3+2] = scale;
    if (!finite_word(sp) || !finite_word(log_gain) || !finite_word(gain) ||
        !finite_word(b) || !finite_word(scale)) atomicOr(status, ZG_NONFINITE_VALUE);
}

// Four separately rounded products. No contraction with the running sum.
__device__ __forceinline__ float conv4(float h0, float h1, float h2, float x, const float* w) {
    float y = ordered_mul(h0, w[0]);
    y = ordered_add(y, ordered_mul(h1, w[1]));
    y = ordered_add(y, ordered_mul(h2, w[2]));
    return ordered_add(y, ordered_mul(x, w[3]));
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_conv(const float* input, const float* weights, const float* history,
                 float* next, float* output, unsigned* status, const unsigned long long* info) {
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    if (i >= info[0]) return;
    const float x = input[i], h1 = history[3*i+1], h2 = history[3*i+2];
    const float y = conv4(history[3*i], h1, h2, x, weights + 4*i);
    next[3*i] = h1;
    next[3*i+1] = h2;
    next[3*i+2] = x;
    output[i] = y;
    if (!finite_word(h1) || !finite_word(h2) || !finite_word(x) || !finite_word(y))
        atomicOr(status, ZG_NONFINITE_VALUE);
}

// One thread owns a channel throughout the prompt tile. On continuation
// it reads its own previous final history before replacing either bank.
extern "C" __global__ __launch_bounds__(128)
void zg_f32_conv_rows(const float* input, const float* weights, const float* root,
                      float* alternate, float* next, float* output, unsigned* status,
                      const unsigned long long* info) {
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    const unsigned channels = info[0], rows = info[1];
    if (i >= channels) return;
    const float* history = info[2] ? next : root;
    const float taps[4] = {weights[4*i], weights[4*i+1], weights[4*i+2], weights[4*i+3]};
    float h0 = history[3*i], h1 = history[3*i+1], h2 = history[3*i+2];
    bool invalid = !finite_word(h0) || !finite_word(h1) || !finite_word(h2);
    float dropped = 0.0f;
    for (unsigned t = 0; t < rows; ++t) {
        const unsigned at = t * channels + i;
        const float x = input[at];
        const float y = conv4(h0, h1, h2, x, taps);
        output[at] = y;
        invalid |= !finite_word(x) || !finite_word(y);
        dropped = h0;
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    // The last shift discarded the oldest word of the penultimate bank.
    alternate[3*i] = dropped;
    alternate[3*i+1] = h0;
    alternate[3*i+2] = h1;
    next[3*i] = h0;
    next[3*i+1] = h1;
    next[3*i+2] = h2;
    if (invalid) atomicOr(status, ZG_NONFINITE_VALUE);
}

// One block owns a row. Tile the rounded products, never the sum:
// thread zero carries a single serial binary64 accumulator across tiles.
constexpr unsigned row_tile = 4096;
__device__ __forceinline__ double row_dot(const float* left, const float* right,
                                          unsigned width, float* products) {
    #pragma clang fp reassociate(off)
    double total = 0.0;
    for (unsigned start = 0; start < width; start += row_tile) {
        if (start) __syncthreads(); // Finish reading before reusing shared storage.
        const unsigned count = width - start < row_tile ? width - start : row_tile;
        for (unsigned i = threadIdx.x; i < count; i += 128)
            products[i] = ordered_mul(left[start+i], right[start+i]);
        __syncthreads();
        if (!threadIdx.x) {
            #pragma unroll 16
            for (unsigned i = 0; i < count; ++i) total += double(products[i]);
        }
    }
    return total;
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_rms(const float* input, const float* gamma, float* output,
                unsigned* status, const unsigned long long* info) {
    #pragma clang fp reassociate(off)
    const unsigned width = info[0], streams = info[2], tid = threadIdx.x;
    input += blockIdx.x * width;
    output += blockIdx.x * width;
    // Zero streams retains shared gamma and the original overflow policy.
    if (streams) gamma += (blockIdx.x % streams) * width;
    __shared__ double partial[4];
    __shared__ float factor;
    double total = 0.0;
    for (unsigned i = tid; i < width; i += 128)
        total += double(ordered_mul(input[i], input[i]));
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1) total += __shfl_xor(total, mask, 32);
    if (!(tid & 31)) partial[tid/32] = total;
    __syncthreads();
    if (!tid) {
        total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
        const double center = total / double(width);
        // Nonnegative FP32 squares are exact in binary64. At <= 2^14
        // terms, both summation orders and division together cost less
        // than 2^-36 relative error (unit roundoff 2^-53). Accept only
        // when the entire interval rounds to the same source FP32 mean.
        float mean = float(center * (1.0 - 0x1p-36));
        if (width > 16384 || mean != float(center * (1.0 + 0x1p-36))) {
            double serial = 0.0;
            #pragma unroll 8
            for (unsigned i = 0; i < width; ++i)
                serial += double(ordered_mul(input[i], input[i]));
            mean = float(serial / double(width));
        }
        factor = inverse(ordered_add(mean, __uint_as_float(unsigned(info[1]))));
        if (streams && factor == 0.0f) atomicOr(status, ZG_NONFINITE_VALUE);
    }
    __syncthreads();
    for (unsigned i = tid; i < width; i += 128) {
        const float y = ordered_mul(ordered_mul(input[i], factor), gamma[i]);
        output[i] = y;
        if (!finite_word(y)) atomicOr(status, ZG_NONFINITE_VALUE);
    }
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_gated_dot(const float* key, const float* query, const float* value,
                      const double* tables, float* output, unsigned* status,
                      const unsigned long long* info) {
    const unsigned width = info[0], streams = info[1], row = blockIdx.x;
    const unsigned base = row * width;
    __shared__ float products[row_tile];
    const double total = row_dot(key + base, query + base, width, products);
    if (!threadIdx.x) {
        const float scale = __uint_as_float(unsigned(info[2]));
        const float lower = __uint_as_float(unsigned(info[3]));
        const float score = ordered_mul(float(total), scale);
        // Sigmoid can hide overflow. Both signs of zero bypass the floor.
        if (!finite_word(score)) atomicOr(status, ZG_NONFINITE_VALUE);
        const float signed_root = score == 0.0f ? 0.0f
            : copysignf(float(sqrt(double(fmaxf(fabsf(score), lower)))), score);
        products[0] = sigmoid(signed_root, tables);
    }
    __syncthreads();
    value += (row / streams) * width;
    for (unsigned i = threadIdx.x; i < width; i += 128) {
        const float y = ordered_mul(products[0], value[i]);
        output[base+i] = y;
        if (!finite_word(y)) atomicOr(status, ZG_NONFINITE_VALUE);
    }
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_add(const float* left, const float* right, float* output,
                unsigned* status, const unsigned long long* info) {
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    if (i >= info[0]) return;
    const float y = ordered_add(left[i], right[i]);
    output[i] = y;
    if (!finite_word(y)) atomicOr(status, ZG_NONFINITE_VALUE);
}

// GGML rope_multi pair ownership. Use the source angle table and
// split halves, with a rounded second product inside the first FMA.
__device__ __forceinline__ void rotate_split_pair(const float* src, const float* trig, float* dst,
    unsigned j, unsigned width, unsigned pairs, unsigned* status) {
    const unsigned lane = j % width;
    if (lane >= 2*pairs) {
        dst[j] = src[j];
        if (!finite_word(src[j])) atomicOr(status, ZG_NONFINITE_VALUE);
    } else if (lane < pairs) {
        const float a = src[j], b = src[j+pairs], s = trig[2*lane], c = trig[2*lane+1];
        const float x = __builtin_fmaf(a, c, -ordered_mul(b, s));
        const float y = __builtin_fmaf(a, s, ordered_mul(b, c));
        dst[j] = x;
        dst[j+pairs] = y;
        if (!finite_word(x) || !finite_word(y)) atomicOr(status, ZG_NONFINITE_VALUE);
    }
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_rotary(const float* input, const float* trig, float* output,
                   unsigned* status, const unsigned long long* info) {
    const unsigned n = info[0], width = info[1], pairs = info[2];
    const unsigned row = blockIdx.y;
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    if (i >= n) return;
    rotate_split_pair(input + row*n, trig + row*2*pairs, output + row*n, i, width, pairs, status);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_rope(const float* q, const float* k, const float* v, const float* trig,
                 float* query, float* key, float* value, unsigned* status,
                 const unsigned long long* info) {
    const unsigned nq = info[0], nk = info[1], width = info[2], pairs = info[3];
    const unsigned row = blockIdx.y;
    q += row*nq;
    k += row*nk;
    v += row*nk;
    trig += row*2*pairs;
    query += row*nq;
    key += row*nk;
    value += row*nk;
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    if (i >= nq + nk + nk) return;
    if (i >= nq + nk) {
        const unsigned j = i - nq - nk;
        value[j] = v[j];
        if (!finite_word(v[j])) atomicOr(status, ZG_NONFINITE_VALUE);
        return;
    }
    const float* src = i < nq ? q : k;
    float* dst = i < nq ? query : key;
    rotate_split_pair(src, trig, dst, i < nq ? i : i - nq, width, pairs, status);
}
