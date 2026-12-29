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

// ReferenceV1 vector exponential: shared by padded attention and SiLU,
// NOT the scalar expf used by sigmoid and the GDN coefficients.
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

// RN-even binary64 1/sum before narrowing. Divide 2^105 by the
// significand as in attention_softmax::reciprocal; skip leading zeros.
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
    const unsigned cap = info[0], valid = info[1], tid = threadIdx.x;
    scores += blockIdx.x * cap;
    probabilities += blockIdx.x * cap;
    // Keep short rows on chip. For wider rows each lane stages its own
    // exponential in the private result, not another context-sized LDS array.
    constexpr unsigned cached = 4096;
    __shared__ float local[cached], partial[(ZG_SOFTMAX_MAX + 7) / 8];
    float* values = valid <= cached ? local : probabilities;
    float high = __uint_as_float(0xff800000u);
    for (unsigned i = tid; i < valid; i += 128) {
        const float x = scores[i];
        if (!finite_word(x)) atomicOr(status, ZG_NONFINITE_VALUE);
        high = fmaxf(high, x);
        if (valid <= cached) local[i] = x;
    }
    partial[tid] = high;
    __syncthreads();
    for (unsigned stride = 64; stride; stride >>= 1) {
        if (tid < stride) partial[tid] = fmaxf(partial[tid], partial[tid + stride]);
        __syncthreads();
    }
    high = partial[0];
    __syncthreads();
    for (unsigned i = tid; i < ((valid + 7) & ~7u); i += 128) {
        float e = 0.0f;
        if (i < valid) {
            const float x = valid <= cached ? local[i] : scores[i];
            e = vector_exp(ordered_add(x, -high));
            values[i] = e;
        }
        float sum = e;
        #pragma unroll
        for (int s = 4; s; s >>= 1) sum = ordered_add(sum, __shfl_down(sum, s, 8));
        if ((tid & 7) == 0) partial[i / 8] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        double sum = 0.0;
        for (unsigned i = 0; i < (valid + 7) / 8; ++i) sum += double(partial[i]);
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

__device__ __forceinline__ float sigmoid(float x, const double* tables) {
    return float(1.0 / double(ordered_add(1.0f, scalar_exp(-x, tables))));
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_silu(const float* input, const float* multiplier, float* output,
                 unsigned* status, const unsigned long long* info) {
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    if (i >= info[0]) return;
    const float x = input[i];
    if (!finite_word(x) || fabsf(x) > 256.0f) atomicOr(status, ZG_INTERVAL);
    // Binary64 division gives >2p bits for the quotient of two FP32
    // values. Do not multiply x by a rounded sigmoid here.
    const float den = ordered_add(1.0f, vector_exp(-x));
    float y = float(double(x) / double(den));
    if (info[1]) y = ordered_mul(y, multiplier[i]);
    output[i] = y;
    if (!finite_word(y)) atomicOr(status, ZG_NONFINITE_VALUE);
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
    if (!finite_word(alpha[i]) || !finite_word(beta[i]) ||
        fabsf(alpha[i]) > 128.0f || fabsf(beta[i]) > 128.0f) atomicOr(status, ZG_INTERVAL);
    const float x = ordered_add(alpha[i], dt[i]);
    float sp = x;
    if (x <= 20.0f) {
        const float e = scalar_exp(x, tables);
        sp = x < -20.0f ? e : scalar_log(ordered_add(1.0f, e), tables);
    }
    const float log_gain = ordered_mul(sp, a[i]);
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
extern "C" __global__ __launch_bounds__(128)
void zg_f32_conv(const float* input, const float* weights, const float* history,
                 float* next, float* output, unsigned* status, const unsigned long long* info) {
    const unsigned i = blockIdx.x*128 + threadIdx.x;
    if (i >= info[0]) return;
    const float x = input[i], h1 = history[3*i+1], h2 = history[3*i+2];
    float y = ordered_mul(history[3*i], weights[4*i]);
    y = ordered_add(y, ordered_mul(h1, weights[4*i+1]));
    y = ordered_add(y, ordered_mul(h2, weights[4*i+2]));
    y = ordered_add(y, ordered_mul(x, weights[4*i+3]));
    next[3*i] = h1;
    next[3*i+1] = h2;
    next[3*i+2] = x;
    output[i] = y;
    if (!finite_word(h1) || !finite_word(h2) || !finite_word(x) || !finite_word(y))
        atomicOr(status, ZG_NONFINITE_VALUE);
}

// As in GGML norm.cu, one block owns a row. ReferenceV1 requires
// the serial binary64 sum of individually rounded FP32 squares.
extern "C" __global__ __launch_bounds__(128)
void zg_f32_rms(const float* input, const float* gamma, float* output,
                unsigned* status, const unsigned long long* info) {
    const unsigned width = info[0], tid = threadIdx.x;
    input += blockIdx.x * width;
    output += blockIdx.x * width;
    __shared__ float squares[4096];
    for (unsigned i = tid; i < width; i += 128)
        squares[i] = ordered_mul(input[i], input[i]);
    __syncthreads();
    if (!tid) {
        double total = 0.0;
        // Pipeline shared loads without splitting or reassociating the sum.
        #pragma unroll 16
        for (unsigned i = 0; i < width; ++i) total += double(squares[i]);
        const float mean = float(total / double(width));
        squares[0] = inverse(ordered_add(mean, __uint_as_float(unsigned(info[1]))));
    }
    __syncthreads();
    for (unsigned i = tid; i < width; i += 128) {
        const float y = ordered_mul(ordered_mul(input[i], squares[0]), gamma[i]);
        output[i] = y;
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
extern "C" __global__ __launch_bounds__(128)
void zg_f32_rope(const float* q, const float* k, const float* v, const float* trig,
                 float* query, float* key, float* value, unsigned* status,
                 const unsigned long long* info) {
    const unsigned nq = info[0], nk = info[1], width = info[2], pairs = info[3];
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
    const unsigned j = i < nq ? i : i - nq, lane = j % width;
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
