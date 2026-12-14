// Source FP32 attention. Wave dot adapted from llama.cpp v1.1.1
// ggml/src/ggml-cuda/{mmvf.cu,common.cuh} (warp_reduce_sum_impl).
// The source AVX tree pairs adjacent terms in the final four lanes.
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

// One wave per query head and key. The private append already cleared
// future keys: their unscaled dots start at +0 and stay +0. Keep both
// materialized results for observations and the original certificates.
extern "C" __global__ __launch_bounds__(128)
void zg_f32_scores(const float* query, const float* keys, float* dots, float* scores,
                   const unsigned long long* info) {
    const unsigned capacity=info[0], valid=info[1], groups=info[2], kv=info[3];
    const unsigned head=blockIdx.y, lane=threadIdx.x%32, token=4*blockIdx.x+attention_wave();
    const unsigned at=head*capacity+token;
    float dot=0.0f;
    if(token<valid) {
        const unsigned key=(token*kv+head/groups)*256;
        #pragma unroll
        for(unsigned i=0;i<256;i+=32)
            dot=attention_fma(query[head*256+i+lane],keys[key+i+lane],dot);
        #pragma unroll
        for(unsigned stride=16;stride>=4;stride>>=1)
            dot=ordered_add(dot,__shfl_xor(dot,stride,32));
        dot=ordered_add(dot,__shfl_xor(dot,1,32));
        dot=ordered_add(dot,__shfl_xor(dot,2,32));
    }
    if(lane==0) {
        dots[at]=dot;
        scores[at]=token<valid ? ordered_mul(dot,__uint_as_float(unsigned(info[4])))
                               : __uint_as_float(0xff800000u);
    }
}

// Transpose the 32 source accumulators across four waves, eight registers
// each. Contiguous V channels per wave, one shared fold per output. P and V
// are canonical +0 past valid; execute exactly the padded count for -0.
extern "C" __global__ __launch_bounds__(128)
void zg_f32_values(const float* probabilities, const float* values, float* output,
                   const unsigned long long* info) {
    const unsigned capacity=info[0], padded=info[1], groups=info[2], kv=info[3];
    const unsigned head=blockIdx.y, lane=threadIdx.x%32, stripe=attention_wave();
    const unsigned dim=blockIdx.x*32+lane, offset=(head/groups)*256+dim;
    float carry[8]={};
    for(unsigned block=0;block<padded;block+=32) {
        #pragma unroll
        for(unsigned i=0;i<8;++i) {
            const unsigned token=block+4*i+stripe;
            carry[i]=attention_fma(values[token*kv*256+offset],
                                   probabilities[head*capacity+token],carry[i]);
        }
    }
    #pragma unroll
    for(unsigned stride=4;stride;stride>>=1)
        #pragma unroll
        for(unsigned i=0;i<stride;++i)
            carry[i]=ordered_add(carry[i],carry[i+stride]);
    __shared__ float partial[4][32];
    partial[stripe][lane]=carry[0];
    __syncthreads();
    if(stripe==0) {
        const float lo=ordered_add(partial[0][lane],partial[1][lane]);
        const float hi=ordered_add(partial[2][lane],partial[3][lane]);
        output[head*256+dim]=ordered_add(lo,hi);
    }
}
