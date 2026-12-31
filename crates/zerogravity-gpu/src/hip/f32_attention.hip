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

// One thread per KV word (whole 256-channel slabs). Initialize both banks
// from the immutable prefix once. The alternate bank trails by one slab on
// continuation; copy that slab from next before extending both prefixes.
extern "C" __global__ __launch_bounds__(128)
void zg_f32_append(const float* root_k, const float* root_v, const float* keys,
                   const float* values, float* alternate_k, float* alternate_v,
                   float* next_k, float* next_v, unsigned* status,
                   const unsigned long long* info) {
    const unsigned start=info[0], end=info[1], slab=info[2];
    const bool continuation=info[3]!=0;
    const unsigned i=(continuation ? start-slab : 0)+blockIdx.x*128+threadIdx.x;
    float k=0.0f, v=0.0f;
    if(i<start) {
        k=continuation ? next_k[i] : root_k[i];
        v=continuation ? next_v[i] : root_v[i];
    } else if(i<end) {
        k=keys[i-start];
        v=values[i-start];
    }
    if(!finite_word(k) || !finite_word(v)) atomicOr(status,ZG_NONFINITE_VALUE);
    if(!continuation || i>=start) {
        next_k[i]=k;
        next_v[i]=v;
    }
    alternate_k[i]=i<end-slab ? k : 0.0f;
    alternate_v[i]=i<end-slab ? v : 0.0f;
}

// The physical column selects the probability and reduction lane. Only
// the KV load uses the mapped row. Both callers guard it before indexing.
constexpr unsigned f32_omitted = ~0u, f32_padding = f32_omitted - 1;
__device__ __forceinline__ unsigned f32_window_row(const unsigned* mapping,
    unsigned column, unsigned visible, unsigned& flags) {
    const unsigned token=mapping[column];
    if(gridDim.z>1) {
        if(token!=(column<visible ? column : f32_padding)) flags|=ZG_VIEW_OUT_OF_BOUNDS;
    } else if(token>=visible && token<f32_padding) flags|=ZG_VIEW_OUT_OF_BOUNDS;
    return token;
}

// One wave per query head and physical column. A nonfinite operand or
// intermediate propagates through the ordered tree and finite positive scale.
template<bool Window>
__device__ __forceinline__ void f32_scores(const float* query, const float* keys,
    const unsigned* mapping, float* dots, float* scores, unsigned* status,
    const unsigned long long* info) {
    const unsigned row=blockIdx.z;
    const unsigned pitch=info[0], visible=info[1]+row, groups=info[2], kv=info[3];
    const unsigned head=blockIdx.y, lane=threadIdx.x%32, column=4*blockIdx.x+attention_wave();
    const unsigned query_head=row*gridDim.y+head;
    if constexpr(!Window) {
        // Finish the partial four-column group with the wave code below.
        // Remaining groups only initialize the dense observation suffix.
        const unsigned active=(visible+3)/4;
        if(blockIdx.x>=active) {
            const unsigned future=4*active+(blockIdx.x-active)*blockDim.x+threadIdx.x;
            if(future<pitch) {
                dots[query_head*pitch+future]=0.0f;
                scores[query_head*pitch+future]=__uint_as_float(0xff800000u);
            }
            return;
        }
    }
    unsigned flags=0;
    const unsigned token=Window ? f32_window_row(mapping+row*pitch,column,visible,flags) : column;
    float dot=0.0f;
    if(token<visible) {
        const unsigned key=(token*kv+head/groups)*256;
        dot=source_wave_dot(query+query_head*256,keys+key,256);
    }
    if(lane==0) {
        const unsigned at=query_head*pitch+column;
        const float score=token<visible ? ordered_mul(dot,__uint_as_float(unsigned(info[4])))
                                        : __uint_as_float(0xff800000u);
        if constexpr(!Window) {
            // Keep the original raw observations, including +0 for future keys.
            dots[at]=dot;
            if(!finite_word(dot)) flags|=ZG_NONFINITE_VALUE;
        }
        if(token<visible && !finite_word(score)) flags|=ZG_NONFINITE_VALUE;
        if(flags) atomicOr(status,flags);
        scores[at]=score;
    }
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_scores(const float* query, const float* keys, float* dots, float* scores,
                   unsigned* status, const unsigned long long* info) {
    f32_scores<false>(query,keys,nullptr,dots,scores,status,info);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_window_scores(const float* query, const float* keys, const unsigned* mapping,
                          float* scores, unsigned* status, const unsigned long long* info) {
    f32_scores<true>(query,keys,mapping,nullptr,scores,status,info);
}

// Transpose the 32 source accumulators across four waves, eight registers
// each. Contiguous V channels per wave, one shared fold per output.
template<bool Window, bool Prompt=false>
__device__ __forceinline__ void f32_values(const float* probabilities, const float* values,
    const unsigned* mapping, float* output, unsigned* status, const unsigned long long* info) {
    const unsigned row=Window || Prompt ? blockIdx.z : 0;
    const unsigned pitch=info[0], extent=info[1]+row, groups=info[2], kv=info[3];
    // Each dense row stops at its own source padding boundary.
    const unsigned padded=Window ? pitch : ((extent+255u)&~255u);
    const unsigned head=blockIdx.y, lane=threadIdx.x%32, stripe=attention_wave();
    const unsigned query_head=row*gridDim.y+head;
    const unsigned dim=blockIdx.x*32+lane, offset=(head/groups)*256+dim;
    unsigned flags=0;
    float carry[8]={};
    for(unsigned block=0;block<padded;block+=32) {
        #pragma unroll
        for(unsigned i=0;i<8;++i) {
            const unsigned column=block+4*i+stripe;
            unsigned token=column;
            if constexpr(Window) {
                token=f32_window_row(mapping+row*pitch,column,extent,flags);
                if(token>=extent) {
                    // Interior holes preserve -0. Only terminal padding adds +0.
                    if(token==f32_padding) carry[i]=attention_fma(0.0f,0.0f,carry[i]);
                    continue;
                }
            }
            const float p=probabilities[query_head*pitch+column];
            if constexpr(Window) {
                // Unsigned order excludes -0 as well as negative probabilities.
                if(__float_as_uint(p)>0x3f800000u)
                    flags|=finite_word(p) ? ZG_OUTSIDE_INTERVAL : ZG_NONFINITE_VALUE;
            }
            // The latest bank may already contain a later row. A zero P
            // alone cannot reproduce the sign of a padded +0 * +0 FMA.
            const float v=Prompt && token>=extent ? 0.0f : values[token*kv*256+offset];
            carry[i]=attention_fma(v,p,carry[i]);
        }
    }
    // Mapping and probability faults are uniform within each wave.
    if constexpr(Window) {
        if(lane==0 && flags) atomicOr(status,flags);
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
        const float y=ordered_add(lo,hi);
        if(!finite_word(y)) atomicOr(status,ZG_NONFINITE_VALUE);
        output[query_head*256+dim]=y;
    }
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_values(const float* probabilities, const float* values, float* output,
                   unsigned* status, const unsigned long long* info) {
    f32_values<false>(probabilities,values,nullptr,output,status,info);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_prompt_values(const float* probabilities, const float* values, float* output,
                          unsigned* status, const unsigned long long* info) {
    f32_values<false,true>(probabilities,values,nullptr,output,status,info);
}

extern "C" __global__ __launch_bounds__(128)
void zg_f32_window_values(const float* probabilities, const float* values, const unsigned* mapping,
                          float* output, unsigned* status, const unsigned long long* info) {
    f32_values<true>(probabilities,values,mapping,output,status,info);
}
