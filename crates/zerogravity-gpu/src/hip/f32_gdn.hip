// Register columns adapted from llama.cpp 1.1.1 ggml-cuda/gated_delta_net.cu.
// ReferenceV1 decays each element before the key dot, not the reduced sum.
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

// One wave per value column. Carry each lane's four elements across the
// ordered time axis; no other lane reads or updates this column fragment.
template<bool Prompt>
__device__ __forceinline__ void f32_gdn(const float* prior, const float* query, const float* key,
    const float* value, const float* coeff, float* next, float* output, unsigned* status,
    float* alternate, unsigned rows) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned col = blockIdx.x * 4 + threadIdx.x / 32;
    const unsigned head = col / 128;
#if ZG_GROUP_SIZE > 0
    const unsigned key_head = head / ZG_GROUP_SIZE;
#else
    const unsigned key_head = head % ZG_KEY_HEADS;
#endif
    const unsigned at = col * 128 + lane;
    const unsigned columns = gridDim.x * 4;
    float state[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) state[i] = prior[at + i * 32];
    bool invalid = false;
    for (unsigned t = 0; t < rows; ++t) {
        const unsigned row = (t * ZG_KEY_HEADS + key_head) * 128 + lane;
        const unsigned index = t * columns + col;
        const float* c = coeff + 3 * (index / 128);
        float k[4];
        float memory = 0.0f;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            k[i] = key[row + i * 32];
            state[i] = ordered_mul(state[i], c[0]);
            memory = __builtin_fmaf(state[i], k[i], memory);
        }
        // The source AVX2 recurrence adds an empty +0 tail on both dots.
        const float prediction = ordered_add(source_sum32(memory), 0.0f);
        const float residual = ordered_add(value[index], -prediction);
        const float delta = ordered_mul(residual, c[1]);
        float result = 0.0f;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            state[i] = __builtin_fmaf(k[i], delta, state[i]);
            invalid |= !finite_word(state[i]);
            result = __builtin_fmaf(state[i], query[row + i * 32], result);
        }
        result = ordered_add(source_sum32(result), 0.0f);
        if (lane == 0) {
            const float y = ordered_mul(result, c[2]);
            output[index] = y;
            invalid |= !finite_word(y);
        }
        if (Prompt && t + 2 == rows) {
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) alternate[at + i * 32] = state[i];
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) next[at + i * 32] = state[i];
    if (invalid) atomicOr(status, ZG_NONFINITE_VALUE);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_gdn(const float* prior, const float* query, const float* key,
                const float* value, const float* coeff, float* next,
                float* output, unsigned* status) {
    f32_gdn<false>(prior, query, key, value, coeff, next, output, status, nullptr, 1);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_gdn_rows(const float* root, const float* query, const float* key,
                     const float* value, const float* coeff, float* next,
                     float* output, unsigned* status, float* alternate,
                     const unsigned long long* info) {
    f32_gdn<true>(info[1] ? next : root, query, key, value, coeff, next,
                  output, status, alternate, unsigned(info[0]));
}
