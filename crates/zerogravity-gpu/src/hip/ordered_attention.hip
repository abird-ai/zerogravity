// Native exact-order grouped attention on the qualified IEEE FP32 mode.
// All source BF16 operands remain widened; no online rescaling or new KV format.
__device__ __forceinline__ bool attention_word(float x) {
    return finite_word(x) && (__float_as_uint(x) & 0xffffu) == 0;
}
__device__ __forceinline__ float attention_fma(float a,float b,float c) {
    float r;
    asm("v_fma_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}
__device__ __forceinline__ unsigned attention_group(unsigned tile,unsigned heads,unsigned ht,unsigned rt) {
    const unsigned groups=heads/ht;
    return (tile/groups)*rt*heads+(tile%groups)*ht;
}

// A packed wave owns an independent token tile/stripe. Make the
// wave-uniform coordinate explicit to the scalar address lowering.
__device__ __forceinline__ unsigned attention_wave() {
    return __builtin_amdgcn_readfirstlane(threadIdx.x/32);
}

// Pair the two original 32-lane halves; one aligned uint4 per
// lane contains all four consecutive source reduction terms.
extern "C" __global__ __launch_bounds__(128)
void zg_pack_score_vectors(const float* input,unsigned* packed,unsigned* status,
    const unsigned long long* info) {
    const unsigned i=blockIdx.x*128+threadIdx.x;
    const unsigned vectors=info[0];
    if(i>=vectors*32)return;
    const unsigned lane=i%32, head=i/32, at=head*256+lane;
    unsigned words[4];
    bool invalid=false;
    #pragma unroll
    for(unsigned j=0;j<4;++j) {
        const float a=input[at+j*64],b=input[at+j*64+32];
        invalid |= !attention_word(a) | !attention_word(b);
        words[j]=(__float_as_uint(a)>>16)|(__float_as_uint(b)&0xffff0000u);
    }
    reinterpret_cast<uint4*>(packed)[i]=make_uint4(words[0],words[1],words[2],words[3]);
    if(invalid)atomicOr(status,2u);
}

// Share one arithmetic body. Packing changes only the physical loads and
// moves input validation to the producer, not the dot's rounding boundaries.
template<bool Packed,bool Compact=false>
__device__ __forceinline__ void score_vector(const void* input,unsigned vector,
    unsigned lane,float (&out)[8],bool& invalid) {
    if constexpr(Packed) {
        const uint4 w=reinterpret_cast<const uint4*>(input)[vector*32+lane];
        const unsigned words[4]={w.x,w.y,w.z,w.w};
        #pragma unroll
        for(unsigned i=0;i<4;++i) {
            out[2*i]=__uint_as_float(words[i]<<16);
            out[2*i+1]=__uint_as_float(words[i]&0xffff0000u);
        }
    } else if constexpr(Compact) {
        const unsigned short* p=reinterpret_cast<const unsigned short*>(input)+vector*256+lane;
        #pragma unroll
        for(unsigned i=0;i<8;++i) {
            out[i]=__uint_as_float(unsigned(p[i*32])<<16);
            invalid |= !finite_word(out[i]);
        }
    } else {
        #pragma unroll
        for(unsigned i=0;i<8;++i) {
            const float x=reinterpret_cast<const float*>(input)[vector*256+lane+i*32];
            out[i]=x;
            invalid |= !attention_word(x);
        }
    }
}

// The canonical compact token-major layout is identical on a page.
// Only address resolution changes; the table is produced by the original
// actor from the retained page bindings, never from caller pointer values.
template<bool Paged>
__device__ __forceinline__ const void* compact_page(const void* plane,unsigned token,unsigned shift) {
    if constexpr(Paged)
        return reinterpret_cast<const void*>(reinterpret_cast<const unsigned long long*>(plane)[token>>shift]);
    else return plane;
}
template<bool Paged>
__device__ __forceinline__ unsigned compact_token(unsigned token,unsigned shift) {
    if constexpr(Paged) return token&((1u<<shift)-1);
    else return token;
}

// The original XOR16,8,4,2,1 tree. DPP folds each in-row exchange
// into its FP32 add without changing the tree or the rounding mode.
template<bool Dpp>
__device__ __forceinline__ float score_reduce(float dot) {
#if defined(__gfx1151__)
    if constexpr(Dpp) {
    dot=ordered_add(dot,__shfl_xor(dot,16,32));
    float r;
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:8 row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(dot));
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:4 row_mask:0xf bank_mask:0xf" : "=v"(dot) : "v"(r));
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:2 row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(dot));
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:1 row_mask:0xf bank_mask:0xf" : "=v"(dot) : "v"(r));
        return dot;
    }
#endif
    #pragma unroll
    for(unsigned stride=16;stride;stride>>=1)
        dot=ordered_add(dot,__shfl_xor(dot,stride,32));
    return dot;
}

template<unsigned KT,bool Packed,bool CompactKv=false,bool Paged=false>
__device__ __forceinline__ void ordered_scores(const void* query,const void* keys,float* scores,
    const float* zero,unsigned* status,const unsigned long long* info) {
    const unsigned tokens=info[0], row=info[1], visible=info[2], heads=info[3],
        kh=info[4], ht=info[5], rt=info[6];
    unsigned shift=0;
    if constexpr(Paged)shift=info[7];
    const unsigned wave=Packed?attention_wave():threadIdx.x/32;
    const unsigned token=(blockIdx.x*4+wave)*KT, lane=threadIdx.x&31;
    if(token>=tokens)return;
    // Only complete, aligned four-score tiles use vector stores. Ragged
    // pitches and subviews keep the exact scalar writer.
    const bool vector_ok=CompactKv && Packed && KT==4 && (tokens&3u)==0 &&
        (reinterpret_cast<unsigned long long>(scores)&15ull)==0;
    const unsigned group=attention_group(blockIdx.y,heads,ht,rt);
    const unsigned head=(group%heads)/(heads/kh);
    // Native paged tiles are aligned and entirely within one admitted page.
    const void* tile_page=keys;
    unsigned tile_first=0;
    if constexpr(Paged) {
        static_assert(KT<=16 && (KT&(KT-1))==0);
        tile_page=compact_page<true>(keys,token,shift);
        tile_first=compact_token<true>(token,shift)*kh+head;
    }
    float k[KT][8]; bool invalid=false;
    #pragma unroll
    for(unsigned t=0;t<KT;++t) {
        if(token+t<tokens) {
            const unsigned at=token+t;
            if constexpr(Paged)
                score_vector<Packed&&!CompactKv,CompactKv>(tile_page,
                    tile_first+t*kh,lane,k[t],invalid);
            else
                score_vector<Packed&&!CompactKv,CompactKv>(keys,
                    at*kh+head,lane,k[t],invalid);
        }
        else {
            #pragma unroll
            for(unsigned i=0;i<8;++i)k[t][i]=0.0f;
        }
    }
    const float z=zero[0];
    for(unsigned r=0;r<rt;++r) {
        for(unsigned h=0;h<ht;++h) {
            const unsigned g=group+r*heads+h;
            float q[8];
            score_vector<Packed>(query,row*heads+g,lane,q,invalid);
            float a[KT],b[KT];
            #pragma unroll
            for(unsigned t=0;t<KT;++t)a[t]=b[t]=z;
            #pragma unroll
            for(unsigned i=0;i<4;++i) {
                #pragma unroll
                for(unsigned t=0;t<KT;++t) {
                    if constexpr(Packed) {
                        a[t]=__builtin_fmaf(q[2*i],k[t][2*i],a[t]);
                        b[t]=__builtin_fmaf(q[2*i+1],k[t][2*i+1],b[t]);
                    } else {
                        a[t]=attention_fma(q[2*i],k[t][2*i],a[t]);
                        b[t]=attention_fma(q[2*i+1],k[t][2*i+1],b[t]);
                    }
                }
            }
            const unsigned limit=visible+g/heads;
            auto score_value=[&](float dot,bool unmasked) {
                // Certify the original rounded dot even when masked.
                dot=bf16_round(ordered_add(dot,z));
                invalid |= !finite_word(dot);
                float y=__uint_as_float(0xff800000u);
                if(unmasked) {
                    y=bf16_round(ordered_mul(dot,0.0625f));
                    invalid |= !finite_word(y);
                }
                return y;
            };
            auto store_score=[&](unsigned t,float dot) {
                scores[g*tokens+token+t]=score_value(dot,token+t<limit);
            };
            if constexpr(CompactKv && Packed) {
                // Independent reductions run with the complete wave active.
                // Narrow execution to the score writer once per key tile.
                float dots[KT];
                #pragma unroll
                for(unsigned t=0;t<KT;++t)
                    dots[t]=score_reduce<Packed>(ordered_add(a[t],b[t]));
                if(lane==0) {
                    auto scalar=[&]() {
                        #pragma unroll
                        for(unsigned t=0;t<KT;++t)
                            if(token+t<tokens)store_score(t,dots[t]);
                    };
                    if constexpr(KT==4) {
                        if(vector_ok) {
                            float y[4];
                            if(token+3<limit) {
                                // Almost every long-context tile is entirely
                                // visible. Share its causal test, not its math.
                                #pragma unroll
                                for(unsigned t=0;t<4;++t)y[t]=score_value(dots[t],true);
                            } else {
                                #pragma unroll
                                for(unsigned t=0;t<4;++t)y[t]=score_value(dots[t],token+t<limit);
                            }
                            reinterpret_cast<float4*>(scores+g*tokens+token)[0]=
                                make_float4(y[0],y[1],y[2],y[3]);
                        } else scalar();
                    } else scalar();
                }
            } else {
                #pragma unroll
                for(unsigned t=0;t<KT;++t) {
                    float dot=score_reduce<Packed>(ordered_add(a[t],b[t]));
                    if(lane==0 && token+t<tokens)store_score(t,dot);
                }
            }
        }
    }
    if(invalid)atomicOr(status,2u);
}
#define SCORE_KERNEL(K,P,N) \
extern "C" __global__ __launch_bounds__(128) \
void zg_##N##_##K(const void* q,const void* k,float* y, \
    const float* z,unsigned* status,const unsigned long long* info) { \
    ordered_scores<K,P>(q,k,y,z,status,info); \
}
SCORE_KERNEL(1,false,ordered_scores)
SCORE_KERNEL(2,false,ordered_scores)
SCORE_KERNEL(4,false,ordered_scores)
SCORE_KERNEL(2,true,packed_scores)
SCORE_KERNEL(4,true,packed_scores)
SCORE_KERNEL(8,true,packed_scores)
extern "C" __global__ __launch_bounds__(128)
void zg_compact_scores(const void* q,const void* k,float* y,const float* z,unsigned* status,const unsigned long long* info) {
    ordered_scores<4,false,true>(q,k,y,z,status,info);
}
extern "C" __global__ __launch_bounds__(128)
void zg_compact_packed_q_scores(const void* q,const void* k,float* y,const float* z,unsigned* status,const unsigned long long* info) {
    ordered_scores<4,true,true>(q,k,y,z,status,info);
}

extern "C" __global__ __launch_bounds__(128)
void zg_paged_compact_scores(const void* q,const void* k,float* y,const float* z,unsigned* status,const unsigned long long* info) {
    ordered_scores<4,false,true,true>(q,k,y,z,status,info);
}
extern "C" __global__ __launch_bounds__(128)
void zg_paged_compact_packed_q_scores(const void* q,const void* k,float* y,const float* z,unsigned* status,const unsigned long long* info) {
    ordered_scores<4,true,true,true>(q,k,y,z,status,info);
}

// Common ordered stripe fold and BF16 store for both physical V layouts.
template<unsigned HT,unsigned RT,unsigned D,bool Adjacent>
__device__ __forceinline__ void pv_store(float (&carry)[RT*HT][D],float* output,
    unsigned* status,unsigned tokens,unsigned row,unsigned heads,unsigned group,
    unsigned dim,bool invalid) {
    const unsigned lane=threadIdx.x&31,stripe=threadIdx.x/32;
    __shared__ float partial[RT*HT][D][128];
    #pragma unroll
    for(unsigned h=0;h<RT*HT;++h)
        #pragma unroll
        for(unsigned j=0;j<D;++j)partial[h][j][threadIdx.x]=carry[h][j];
    __syncthreads();
    if(stripe==0) {
        #pragma unroll
        for(unsigned h=0;h<RT*HT;++h) {
            const unsigned g=group+(h/HT)*heads+h%HT;
            #pragma unroll
            for(unsigned j=0;j<D;++j) {
                float x=partial[h][j][lane];
                if(tokens!=1) {
                    x=ordered_add(x,partial[h][j][lane+32]);
                    x=ordered_add(x,partial[h][j][lane+64]);
                    x=ordered_add(x,partial[h][j][lane+96]);
                }
                float y=bf16_round(x);
                invalid |= !finite_word(y);
                output[(row*heads+g)*256+dim+(Adjacent?j:j*32)]=y;
            }
        }
    }
    if(invalid)atomicOr(status,2u);
}

// Four source PV stripes. V is checked once per loaded word, not once per
// head/row/product; probabilities have already been certified by softmax.
// The native mode preserves separate RN multiply and add, even for tiny BF16.
template<unsigned HT,unsigned RT,unsigned D>
__device__ __forceinline__ void ordered_values(const float* p,const float* values,float* output,
    const float* zero,unsigned* status,const unsigned long long* info) {
    const unsigned tokens=info[0],row=info[1],heads=info[2],kh=info[3];
    const unsigned lane=threadIdx.x&31,stripe=threadIdx.x/32;
    const unsigned group=attention_group(blockIdx.x,heads,HT,RT);
    const unsigned dim=blockIdx.y*D*32+lane;
    const unsigned index=(group%heads)/(heads/kh)*256+dim;
    const unsigned stride=kh*256;
    const float z=zero[0];
    float carry[RT*HT][D];
    #pragma unroll
    for(unsigned h=0;h<RT*HT;++h)
        #pragma unroll
        for(unsigned j=0;j<D;++j)carry[h][j]=z;
    bool invalid=false;
    auto step=[&](unsigned t) {
        float v[D];
        #pragma unroll
        for(unsigned j=0;j<D;++j) {
            v[j]=values[t*stride+index+32*j];
            invalid |= !attention_word(v[j]);
        }
        #pragma unroll
        for(unsigned h=0;h<RT*HT;++h) {
            const unsigned g=group+(h/HT)*heads+h%HT;
            const float probability=p[g*tokens+t];
            #pragma unroll
            for(unsigned j=0;j<D;++j)
                carry[h][j]=ordered_add(carry[h][j],ordered_mul(v[j],probability));
        }
    };
    for(unsigned b=0;b<tokens/4;++b)step(4*b+stripe);
    if(stripe==0)for(unsigned t=tokens/4*4;t<tokens;++t)step(t);
    pv_store<HT,RT,D,false>(carry,output,status,tokens,row,heads,group,dim,invalid);
}
#define VALUE_KERNEL(H,R,D) \
extern "C" __global__ __launch_bounds__(128) \
void zg_ordered_pv_##H##_##R##_##D(const float* p,const float* v,float* y, \
    const float* z,unsigned* status,const unsigned long long* info) { \
    ordered_values<H,R,D>(p,v,y,z,status,info); \
}
VALUE_KERNEL(2,1,1)
VALUE_KERNEL(6,1,2)
VALUE_KERNEL(6,2,2)
VALUE_KERNEL(6,4,2)
VALUE_KERNEL(4,1,1)
VALUE_KERNEL(4,2,1)
VALUE_KERNEL(4,4,1)
VALUE_KERNEL(4,1,2)
VALUE_KERNEL(4,2,2)
VALUE_KERNEL(4,4,2)
VALUE_KERNEL(4,1,4)
VALUE_KERNEL(4,2,4)
VALUE_KERNEL(4,1,8)

// Independent member query tiles. Each member uses its actual frontier;
// only the bounded query tile shares a launch. K/V offsets count addresses,
// score offsets count FP32 words.
template<bool Packed>
__device__ __forceinline__ void paged_member_scores(const void* q,const unsigned long long* table,
    float* scores,const float* z,unsigned* status,const unsigned long long* info) {
    const unsigned m=blockIdx.z,heads=info[0],kh=info[1],rows=info[3],row=info[4];
    const auto* member=info+7+4*m;
    const unsigned tokens=member[0],rt=info[6];
    const unsigned long long local[8]={tokens,row,tokens-rows+row+1,heads,kh,heads/kh,rt,info[2]};
    const auto* query=reinterpret_cast<const unsigned*>(q)+m*rows*heads*(Packed?128:256);
    ordered_scores<4,Packed,true,true>(query,table+member[1],
        scores+member[3],z,status,local);
}
extern "C" __global__ __launch_bounds__(128)
void zg_paged_member_scores(const float* q,const unsigned long long* table,float* scores,
    const float* z,unsigned* status,const unsigned long long* info) {
    paged_member_scores<false>(q,table,scores,z,status,info);
}
extern "C" __global__ __launch_bounds__(128)
void zg_paged_member_packed_q_scores(const unsigned* q,const unsigned long long* table,float* scores,
    const float* z,unsigned* status,const unsigned long long* info) {
    paged_member_scores<true>(q,table,scores,z,status,info);
}
