// One wave per short row, or a workgroup of independent ordered stripes.
// No contraction, no approximate reciprocal-square-root, no reassociation.
__device__ __forceinline__ bool bf16_word(float x) {
    return finite_word(x) && (__float_as_uint(x) & 0xffffu) == 0;
}

__device__ __forceinline__ float fold32(float partial, float zero) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned g = lane & 7;
    float sum = ordered_add(__shfl(partial, g, 32), __shfl(partial, g+8, 32));
    sum = ordered_add(sum, __shfl(partial, g+16, 32));
    sum = ordered_add(sum, __shfl(partial, g+24, 32));
    float total = zero;
    #pragma unroll
    for (unsigned i=0; i<8; ++i)
        total = ordered_add(total, __shfl(sum, i, 32));
    return total;
}

// Positive FP32 denominator (at least epsilon), or a rejected nonfinite row.
// Source rounds sqrt first, then the separately rounded reciprocal.
__device__ __forceinline__ float inverse(float den) {
    const float root = static_cast<float>(sqrt(static_cast<double>(den)));
    float q = static_cast<float>(1.0 / static_cast<double>(root));
    unsigned b = __float_as_uint(q);
    if (b > 1u && b < 0x7f7ffffeu) {
        const double r = static_cast<double>(root);
        double best = fabs(1.0 - r * static_cast<double>(q));
        float lo = __uint_as_float(b-1), hi = __uint_as_float(b+1);
        double e = fabs(1.0 - r * static_cast<double>(lo));
        if (e < best || (e == best && ((b-1)&1u)==0)) { q=lo; best=e; }
        e = fabs(1.0 - r * static_cast<double>(hi));
        if (e < best || (e == best && ((b+1)&1u)==0)) q=hi;
    }
    return q;
}

extern "C" __global__ __launch_bounds__(128)
void zg_gdn_qkv(
    const float* activated, const float* beta, const float* exponents,
    const float* final_exponents,
    float* query, float* key, float* k_beta, float* value_rhs,
    float* key_rhs, float* decayed_query, float* decayed_key,
    unsigned* status, const unsigned long long* info) {
    const unsigned rows=info[0], kh=info[1], heads=info[2], batches=info[3];
    const unsigned at=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x&31;
    if (at >= batches*64) return;
    const unsigned t=at%64, dst=at*128;
    if (t >= rows) {
        #pragma unroll
        for (unsigned i=0; i<4; ++i) {
            unsigned d=dst+i*32+lane;
            query[d]=key[d]=k_beta[d]=value_rhs[d]=key_rhs[d]=decayed_query[d]=decayed_key[d]=0.0f;
        }
        return;
    }
    const unsigned batch=at/64, h=batch%heads;
    const unsigned group=((batch/heads)*rows+t)*heads+h;
    const unsigned row=(group/heads)*(2*kh+heads)*128;
    const unsigned qs=row+h/(heads/kh)*128, ks=qs+kh*128, vs=row+(2*kh+h)*128;
    float q[4], k[4], qsum=0.0f, ksum=0.0f;
    bool invalid=false;
    #pragma unroll
    for (unsigned i=0;i<4;++i) {
        unsigned d=i*32+lane;
        q[i]=activated[qs+d]; k[i]=activated[ks+d];
        qsum=ordered_add(qsum,ordered_mul(q[i],q[i]));
        ksum=ordered_add(ksum,ordered_mul(k[i],k[i]));
        invalid |= !bf16_word(q[i]) || !bf16_word(k[i]);
    }
    qsum=ordered_add(fold32(qsum,0.0f),__uint_as_float(0x358637bdu));
    ksum=ordered_add(fold32(ksum,0.0f),__uint_as_float(0x358637bdu));
    float qi=0.0f, ki=0.0f;
    if (lane==0) {
        qi=inverse(qsum); ki=inverse(ksum);
        invalid |= !finite_word(qsum)||!finite_word(ksum)||!finite_word(qi)||!finite_word(ki);
    }
    qi=__shfl(qi,0,32); ki=__shfl(ki,0,32);
    const float b=beta[group], e=exponents[at], f=final_exponents[at];
    invalid |= !bf16_word(b) || b<0.0f || b>1.0f;
    #pragma unroll
    for (unsigned i=0;i<4;++i) {
        const unsigned d=i*32+lane, j=dst+d;
        float qv=ordered_mul(ordered_mul(q[i],qi),__uint_as_float(0x3db504f3u));
        float kv=ordered_mul(k[i],ki), v=activated[vs+d];
        float kb=ordered_mul(kv,b), vb=ordered_mul(v,b);
        float ke=ordered_mul(kb,e), qe=ordered_mul(qv,e), kf=ordered_mul(kv,f);
        query[j]=qv; key[j]=kv; k_beta[j]=kb; value_rhs[j]=vb;
        key_rhs[j]=ke; decayed_query[j]=qe; decayed_key[j]=kf;
        invalid |= !bf16_word(v)||!finite_word(qv)||!finite_word(kv)||!finite_word(kb)
            ||!finite_word(vb)||!finite_word(ke)||!finite_word(qe)||!finite_word(kf);
    }
    if (invalid) atomicOr(status,2u);
}

template<bool Residual>
__device__ __forceinline__ float load_rms(
    const float* input, const float* prior, float* residual, unsigned i, bool& invalid) {
    float x=input[i];
    invalid |= !bf16_word(x);
    if constexpr (Residual) {
        const float y=prior[i];
        x=bf16_round(ordered_add(x,y));
        residual[i]=x;
        invalid |= !bf16_word(y)||!bf16_word(x);
    }
    return x;
}

__device__ __forceinline__ float normalize_word(float x,float inv,const float* gamma,unsigned j,unsigned mode,bool& invalid) {
    float y=ordered_mul(x,inv);
    invalid |= !finite_word(y);
    if (mode!=0) {
        float g=gamma[j];
        invalid |= !finite_word(g)||(mode==1&&!bf16_word(g));
        if (mode==2) g=ordered_add(1.0f,g);
        if (mode==3) y=bf16_round(y);
        y=ordered_mul(y,g);
    }
    invalid |= !finite_word(y);
    if (mode!=3) y=bf16_round(y);
    invalid |= !finite_word(y);
    return y;
}

__device__ __forceinline__ float rms_inverse(float sum, unsigned width, bool& invalid) {
    // FP64 mean preserves the source division; epsilon and sqrt are distinct FP32 boundaries.
    float mean=static_cast<float>(static_cast<double>(sum)/static_cast<double>(width));
    float den=ordered_add(mean,__uint_as_float(0x358637bdu));
    float inv=inverse(den);
    invalid |= !finite_word(mean)||!finite_word(den)||!finite_word(inv);
    return inv;
}

// Each lane owns its distinct BF16 store; no cross-row packing or
// changed rounding boundary. Keep the original widened SSA result too.
template<bool Packed>
__device__ __forceinline__ void store_rms(float* output, unsigned short* packed,
    unsigned i, float value, bool& pack_invalid) {
    output[i]=value;
    if constexpr(Packed) {
        pack_invalid |= !bf16_word(value);
        packed[i]=static_cast<unsigned short>(__float_as_uint(value)>>16);
    }
}

__device__ __forceinline__ float short_inverse(float part,float z,unsigned width,bool& invalid) {
    float carry=width==512?ordered_add(z,part):z;
    float subtotal=width==512?z:part;
    float total=fold32(ordered_add(ordered_add(ordered_add(subtotal,carry),z),z),z);
    float inv=0.0f;
    if ((threadIdx.x&31)==0) inv=rms_inverse(ordered_add(z,total),width,invalid);
    return __shfl(inv,0,32);
}

template<bool Residual, bool Packed=false>
__device__ __forceinline__ void rms(
    const float* input, const float* prior, float* residual, const float* zero,
    const float* gamma, float* output, unsigned short* packed, unsigned* status,
    const unsigned long long* info) {
    const unsigned width=info[0], groups=info[1], mode=info[2];
    const unsigned tid=threadIdx.x, lane=tid&31;
    const float z=zero[0];
    bool invalid=false, pack_invalid=false;
    if (width<=512) {
        // One source row per wave; preserve the complete 512-word carry rule.
        const unsigned row=blockIdx.x*4+tid/32;
        if (row>=groups) return;
        float part=z;
        for (unsigned j=lane;j<width;j+=32) {
            float x=load_rms<Residual>(input,prior,residual,row*width+j,invalid);
            float sq=ordered_mul(x,x);
            part=ordered_add(part,sq); invalid |= !finite_word(sq);
        }
        float inv=short_inverse(part,z,width,invalid);
        for (unsigned j=lane;j<width;j+=32) {
            const unsigned i=row*width+j;
            float x=Residual?residual[i]:input[i];
            store_rms<Packed>(output,packed,i,normalize_word(x,inv,gamma,j,mode,invalid),pack_invalid);
        }
    } else {
        // Ordered 16-iteration stripes. Retain only one partial per stripe,
        // rather than a full row of squares in LDS.
        const unsigned row=blockIdx.x, segments=(width+511)/512, stripes=segments*32;
        __shared__ float partial[10*32], shared_inverse;
        for (unsigned s=tid;s<stripes;s+=128) {
            float part=z;
            unsigned base=s/32*512+s%32;
            for (unsigned j=base;j<width && j<base+512;j+=32) {
                float x=load_rms<Residual>(input,prior,residual,row*width+j,invalid);
                float sq=ordered_mul(x,x);
                part=ordered_add(part,sq); invalid |= !finite_word(sq);
            }
            partial[s]=part;
        }
        __syncthreads();
        if (tid<32) {
            float carry=z, subtotal=z;
            for (unsigned i=0;i<width/512;++i) carry=ordered_add(carry,partial[i*32+lane]);
            if (width%512) subtotal=partial[width/512*32+lane];
            float total=fold32(ordered_add(ordered_add(ordered_add(subtotal,carry),z),z),z);
            if (lane==0) shared_inverse=rms_inverse(ordered_add(z,total),width,invalid);
        }
        __syncthreads();
        float inv=shared_inverse;
        for (unsigned j=tid;j<width;j+=128) {
            const unsigned i=row*width+j;
            float x=Residual?residual[i]:input[i];
            store_rms<Packed>(output,packed,i,normalize_word(x,inv,gamma,j,mode,invalid),pack_invalid);
        }
    }
    if (invalid||pack_invalid) atomicOr(status,(invalid?2u:0u)|(pack_invalid?1u:0u));
}

extern "C" __global__ __launch_bounds__(128)
void zg_rms_direct(const float* input,const float* zero,const float* gamma,
                   float* output,unsigned* status,const unsigned long long* info) {
    rms<false>(input,nullptr,nullptr,zero,gamma,output,nullptr,status,info);
}

extern "C" __global__ __launch_bounds__(128)
void zg_rms_residual(const float* input,const float* prior,float* residual,
                     const float* zero,const float* gamma,float* output,
                     unsigned* status,const unsigned long long* info) {
    rms<true>(input,prior,residual,zero,gamma,output,nullptr,status,info);
}

extern "C" __global__ __launch_bounds__(128)
void zg_rms_direct_packed(const float* input,const float* zero,const float* gamma,
    float* output,unsigned short* packed,unsigned* status,const unsigned long long* info) {
    rms<false,true>(input,nullptr,nullptr,zero,gamma,output,packed,status,info);
}

extern "C" __global__ __launch_bounds__(128)
void zg_rms_residual_packed(const float* input,const float* prior,float* residual,
    const float* zero,const float* gamma,float* output,unsigned short* packed,
    unsigned* status,const unsigned long long* info) {
    rms<true,true>(input,prior,residual,zero,gamma,output,packed,status,info);
}

// Source DirectF32AfterBf16 gamma, optional gamma-result BF16 store, and
// final SiLU-gated BF16 store. No recurrence or state authority.
extern "C" __global__ __launch_bounds__(128)
void zg_gated_rms_packed(const float* input,const float* gate,const float* gamma,
    const float* table,const float* zero,float* output,unsigned short* packed,
    unsigned* status,const unsigned long long* info) {
    const unsigned group=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    if(group>=info[0]) return;
    const unsigned base=group*128;
    const float z=zero[0];
    float part=z,x[4];
    bool invalid=false,pack_invalid=false;
    #pragma unroll
    for(unsigned i=0;i<4;++i){
        x[i]=input[base+i*32+lane];
        float sq=ordered_mul(x[i],x[i]);
        part=ordered_add(part,sq);
        invalid|=!bf16_word(x[i])||!finite_word(sq);
    }
    float inv=short_inverse(part,z,128,invalid);
    #pragma unroll
    for(unsigned i=0;i<4;++i){
        unsigned j=i*32+lane, at=base+j;
        float n=normalize_word(x[i],inv,gamma,j,3,invalid);
        if(info[1]) n=bf16_round(n);
        float g=gate[at];
        unsigned bits=__float_as_uint(g);
        float a=bf16_word(g)?table[bits>>16]:(bits==0x7f800000u?g:__uint_as_float(0x7fc00000u));
        float y=bf16_round(ordered_mul(n,a));
        invalid|=!bf16_word(g)||!finite_word(y);
        store_rms<true>(output,packed,at,y,pack_invalid);
    }
    if(invalid||pack_invalid) atomicOr(status,(invalid?2u:0u)|(pack_invalid?1u:0u));
}

// Packed Q/gate/K/V -> source RMS + split-half rotary, one wave per head.
// Every intermediate is still rounded at its original BF16 boundary.
extern "C" __global__ __launch_bounds__(128)
void zg_attention_qk(const float* packed, const float* gamma_q,
    const float* gamma_k, const float* trig, const float* zero,
    float* query, float* key, float* gate, unsigned* status,
    const unsigned long long* info) {
    const unsigned rows=info[0], qh=info[1], kh=info[2], trig_rows=info[3];
    const unsigned at=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x&31;
    if(at>=rows*(qh+kh)) return;
    const unsigned row=at/(qh+kh), head=at%(qh+kh);
    const bool q=head<qh;
    const unsigned base=row*2*(qh+kh)*256;
    const unsigned raw=base+(q?head*512:(qh+head)*256);
    const unsigned dst=(row*(q?qh:kh)+(q?head:head-qh))*256;
    const float* gamma=q?gamma_q:gamma_k;
    float* out=q?query:key;
    const float z=zero[0];
    float x[8], part=z;
    bool invalid=false;
    #pragma unroll
    for(unsigned i=0;i<8;++i){
        const unsigned j=i*32+lane;
        x[i]=packed[raw+j];
        const float sq=ordered_mul(x[i],x[i]);
        part=ordered_add(part,sq);
        invalid|=!bf16_word(x[i])||!finite_word(sq);
        if(q) gate[dst+j]=packed[raw+256+j];
    }
    const float total=fold32(ordered_add(ordered_add(ordered_add(part,z),z),z),z);
    float inv=0.0f;
    if(lane==0) inv=rms_inverse(ordered_add(z,total),256,invalid);
    inv=__shfl(inv,0,32);
    #pragma unroll
    for(unsigned i=0;i<8;++i){
        x[i]=normalize_word(x[i],inv,gamma,i*32+lane,2,invalid);
    }
    const unsigned pair=(row%trig_rows)*64+lane*2;
    const float sin=bf16_round(trig[pair]), cos=bf16_round(trig[pair+1]);
    const float a=x[0], b=x[1];
    x[0]=bf16_round(ordered_add(bf16_round(ordered_mul(a,cos)),bf16_round(ordered_mul(-b,sin))));
    x[1]=bf16_round(ordered_add(bf16_round(ordered_mul(b,cos)),bf16_round(ordered_mul(a,sin))));
    #pragma unroll
    for(unsigned i=0;i<8;++i){
        invalid|=!bf16_word(x[i]);
        out[dst+i*32+lane]=x[i];
    }
    if(invalid) atomicOr(status,2u);
}
