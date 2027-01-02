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
#ifdef ZG_BUILD_zg_f32_append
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
#endif

// The physical column selects the probability and reduction lane. Only
// the KV load uses the mapped row. Both callers guard it before indexing.
constexpr unsigned f32_omitted = ~0u, f32_padding = f32_omitted - 1;
__device__ __forceinline__ unsigned f32_window_row(const unsigned* mapping,
    unsigned column, unsigned visible, bool sparse, unsigned& flags) {
    const unsigned token=mapping[column];
    if(!sparse) {
        if(token!=(column<visible ? column : f32_padding)) flags|=ZG_VIEW_OUT_OF_BOUNDS;
    } else if(token>=visible && token<f32_padding) flags|=ZG_VIEW_OUT_OF_BOUNDS;
    return token;
}

// Each prompt wave reuses four keys across the query tile. The same
// 32-lane source tree applies to every result, including the causal edge.
template<bool Window, unsigned Rows=1>
__device__ __forceinline__ void f32_scores(const float* query, const float* keys,
    const unsigned* mapping, float* dots, float* scores, unsigned* status,
    const unsigned long long* info) {
    constexpr unsigned Columns = Rows == 1 ? 1 : 4;
    constexpr unsigned width = 4*Columns, stripe = 64/width;
    static_assert(!Window || Rows == 1);
    const unsigned row=Rows==1 ? blockIdx.z : (blockIdx.x/stripe)*Rows;
    const unsigned block=Rows==1 ? blockIdx.x : blockIdx.z*stripe+blockIdx.x%stripe;
    const unsigned pitch=info[0], visible=info[1]+row, groups=info[2], kv=info[3];
    const unsigned head=blockIdx.y, lane=threadIdx.x%32, column=width*block+Columns*ordered_wave_id();
    const unsigned query_head=row*gridDim.y+head;
    const float masked=__uint_as_float(0xff800000u);
    if constexpr(!Window) {
        const unsigned active=(visible+Rows-1+width-1)/width;
        if(block>=active) {
            const unsigned future=width*active+(block-active)*blockDim.x+threadIdx.x;
            if(future<pitch) {
                #pragma unroll
                for(unsigned r=0;r<Rows;++r) {
                    const unsigned at=(query_head+r*gridDim.y)*pitch+future;
                    dots[at]=0.0f;
                    scores[at]=masked;
                }
            }
            return;
        }
    }
    unsigned flags=0;
    const unsigned token=Window ? f32_window_row(mapping+row*pitch,column,visible,info[5]!=0,flags)
                                : column;
    float dot[Rows][Columns]={};
    if(token<visible+Rows-1) {
        const unsigned key=(token*kv+head/groups)*256;
        if constexpr(Rows==1) {
            dot[0][0]=source_wave_dot(query+query_head*256,keys+key,256);
        } else {
            #pragma unroll
            for(unsigned i=0;i<256;i+=32) {
                float k[Columns];
                #pragma unroll
                for(unsigned t=0;t<Columns;++t)
                    k[t]=token+t<visible+Rows-1 ? keys[key+t*kv*256+i+lane] : 0.0f;
                #pragma unroll
                for(unsigned r=0;r<Rows;++r) {
                    const float q=query[(query_head+r*gridDim.y)*256+i+lane];
                    #pragma unroll
                    for(unsigned t=0;t<Columns;++t) dot[r][t]=ordered_fma(q,k[t],dot[r][t]);
                }
            }
            #pragma unroll
            for(unsigned r=0;r<Rows;++r)
                #pragma unroll
                for(unsigned t=0;t<Columns;++t) dot[r][t]=source_sum32(dot[r][t]);
        }
    }
    if(lane==0) {
        #pragma unroll
        for(unsigned r=0;r<Rows;++r) {
            #pragma unroll
            for(unsigned t=0;t<Columns;++t) {
                const unsigned at=(query_head+r*gridDim.y)*pitch+column+t;
                const bool valid=token+t<visible+r;
                const float d=valid ? dot[r][t] : 0.0f;
                const float score=valid ? ordered_mul(d,__uint_as_float(unsigned(info[4]))) : masked;
                if constexpr(!Window) {
                    dots[at]=d;
                    if(!finite_word(d)) flags|=ZG_NONFINITE_VALUE;
                }
                if(valid && !finite_word(score)) flags|=ZG_NONFINITE_VALUE;
                scores[at]=score;
            }
        }
        if(flags) atomicOr(status,flags);
    }
}

#ifdef ZG_BUILD_zg_f32_scores
extern "C" __global__ __launch_bounds__(128)
void zg_f32_scores(const float* query, const float* keys, float* dots, float* scores,
                   unsigned* status, const unsigned long long* info) {
    f32_scores<false>(query,keys,nullptr,dots,scores,status,info);
}
#endif

#ifdef ZG_BUILD_zg_f32_tiled_scores
extern "C" __global__ __launch_bounds__(128)
void zg_f32_tiled_scores(const float* query, const float* keys, float* dots, float* scores,
                         unsigned* status, const unsigned long long* info) {
    f32_scores<false,ZG_QUERY_TILE>(query,keys,nullptr,dots,scores,status,info);
}
#endif

#ifdef ZG_BUILD_zg_f32_window_scores
extern "C" __global__ __launch_bounds__(128)
void zg_f32_window_scores(const float* query, const float* keys, const unsigned* mapping,
                          float* scores, unsigned* status, const unsigned long long* info) {
    f32_scores<true>(query,keys,mapping,nullptr,scores,status,info);
}
#endif

// Transpose the 32 source accumulators across four waves, eight registers
// each. Contiguous V channels per wave, one shared fold per output.
template<bool Window, bool Prompt=false, unsigned Rows=1>
__device__ __forceinline__ void f32_values(const float* probabilities, const float* values,
    const unsigned* mapping, float* output, unsigned* status, const unsigned long long* info) {
    const unsigned row=Rows==1 ? blockIdx.z : (blockIdx.x/8)*Rows;
    const unsigned pitch=info[0], extent=info[1]+row, groups=info[2], kv=info[3];
    const unsigned padded=Window ? pitch : ((extent+Rows-1+255u)&~255u);
    const unsigned head=blockIdx.y, lane=threadIdx.x%32, stripe=ordered_wave_id();
    const unsigned query_head=row*gridDim.y+head;
    const unsigned dim=(blockIdx.x%8)*32+lane, offset=(head/groups)*256+dim;
    unsigned flags=0;
    float carry[Rows][8]={};
    auto accumulate = [&](unsigned block, bool common) {
        #pragma unroll
        for(unsigned i=0;i<8;++i) {
            const unsigned column=block+4*i+stripe;
            unsigned token=column;
            if constexpr(Window) {
                token=f32_window_row(mapping+row*pitch,column,extent,info[5]!=0,flags);
                if(token>=extent) {
                    // Interior holes preserve -0. Only terminal padding adds +0.
                    if(token==f32_padding) carry[0][i]=ordered_fma(0.0f,0.0f,carry[0][i]);
                    continue;
                }
            }
            const float v=values[token*kv*256+offset];
            #pragma unroll
            for(unsigned r=0;r<Rows;++r) {
                // No extra FMA beyond this row's own 256-token boundary.
                if constexpr(Rows>1) if(!common && block>=((extent+r+255u)&~255u)) continue;
                const float p=probabilities[(query_head+r*gridDim.y)*pitch+column];
                if constexpr(Window) {
                    // Unsigned order excludes -0 as well as negative probabilities.
                    if(__float_as_uint(p)>0x3f800000u)
                        flags|=finite_word(p) ? ZG_OUTSIDE_INTERVAL : ZG_NONFINITE_VALUE;
                }
                // Later rows can populate padding. Preserve +0 * +0 there.
                const float x=Prompt && !common && token>=extent+r ? 0.0f : v;
                carry[r][i]=ordered_fma(x,p,carry[r][i]);
            }
        }
    };
    // Skip causal and padding checks for the entire common prefix.
    unsigned block=0;
    if constexpr(Prompt && Rows>1) {
        for(;block+32<=extent;block+=32) accumulate(block,true);
    }
    for(;block<padded;block+=32) accumulate(block,false);
    // Mapping and probability faults are uniform within each wave.
    if constexpr(Window) {
        if(lane==0 && flags) atomicOr(status,flags);
    }
    __shared__ float partial[Rows][4][32];
    #pragma unroll
    for(unsigned r=0;r<Rows;++r) {
        #pragma unroll
        for(unsigned stride=4;stride;stride>>=1)
            #pragma unroll
            for(unsigned i=0;i<stride;++i)
                carry[r][i]=ordered_add(carry[r][i],carry[r][i+stride]);
        partial[r][stripe][lane]=carry[r][0];
    }
    __syncthreads();
    if(stripe==0) {
        #pragma unroll
        for(unsigned r=0;r<Rows;++r) {
            const float lo=ordered_add(partial[r][0][lane],partial[r][1][lane]);
            const float hi=ordered_add(partial[r][2][lane],partial[r][3][lane]);
            const float y=ordered_add(lo,hi);
            if(!finite_word(y)) atomicOr(status,ZG_NONFINITE_VALUE);
            output[(query_head+r*gridDim.y)*256+dim]=y;
        }
    }
}

#ifdef ZG_BUILD_zg_f32_values
extern "C" __global__ __launch_bounds__(128)
void zg_f32_values(const float* probabilities, const float* values, float* output,
                   unsigned* status, const unsigned long long* info) {
    f32_values<false>(probabilities,values,nullptr,output,status,info);
}
#endif

#ifdef ZG_BUILD_zg_f32_prompt_values
extern "C" __global__ __launch_bounds__(128)
void zg_f32_prompt_values(const float* probabilities, const float* values, float* output,
                          unsigned* status, const unsigned long long* info) {
    f32_values<false,true>(probabilities,values,nullptr,output,status,info);
}
#endif

#ifdef ZG_BUILD_zg_f32_tiled_values
extern "C" __global__ __launch_bounds__(128)
void zg_f32_tiled_values(const float* probabilities, const float* values, float* output,
                         unsigned* status, const unsigned long long* info) {
    f32_values<false,true,ZG_QUERY_TILE>(probabilities,values,nullptr,output,status,info);
}
#endif

#ifdef ZG_BUILD_zg_f32_window_values
extern "C" __global__ __launch_bounds__(128)
void zg_f32_window_values(const float* probabilities, const float* values, const unsigned* mapping,
                          float* output, unsigned* status, const unsigned long long* info) {
    f32_values<true>(probabilities,values,mapping,output,status,info);
}
#endif
