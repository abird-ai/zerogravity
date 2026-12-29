// Wave reduction adapted from llama.cpp 1.1.1 ggml-cuda/common.cuh.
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

// GGML AVX FP32 dot: combine the four eight-lane sums, then halves,
// then adjacent pairs. The last two strides are not interchangeable.
__device__ __forceinline__ float source_sum32(float dot) {
    #pragma unroll
    for(unsigned stride=16;stride>=4;stride>>=1)
        dot=ordered_add(dot,__shfl_xor(dot,stride,32));
    dot=ordered_add(dot,__shfl_xor(dot,1,32));
    return ordered_add(dot,__shfl_xor(dot,2,32));
}

// One wave per source dot. A ragged tail follows the complete reduction
// and uses separate multiply and add, not another FMA.
__device__ __forceinline__ float source_wave_dot(const float* a, const float* b, unsigned width) {
    const unsigned lane = threadIdx.x % 32, full = width & ~31u;
    float dot = 0.0f;
    for (unsigned i = lane; i < full; i += 32) {
        asm("v_fma_f32 %0, %1, %2, %3" : "=v"(dot) : "v"(a[i]), "v"(b[i]), "v"(dot));
    }
    dot = source_sum32(dot);
    if (!lane) {
        for (unsigned i = full; i < width; ++i)
            dot = ordered_add(dot, ordered_mul(a[i], b[i]));
    }
    return dot;
}
