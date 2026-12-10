// Pack widened BF16 V into temporal vector tiles on the original queue.
// No change to the authoritative KV state or accumulation order.
__device__ __forceinline__ unsigned pv_pair_index(unsigned t,unsigned head,
    unsigned pair,unsigned blocks) {
    return ((((head*4+t%4)*blocks+t/16)*128+pair)*4)+(t/4)%4;
}
extern "C" __global__ __launch_bounds__(128)
void zg_pack_pv_values(const float* values,unsigned* packed,unsigned* status,
    const unsigned long long* info) {
    const unsigned tokens=info[0],kh=info[1],blocks=(tokens+15)/16;
    const unsigned i=blockIdx.x*128+threadIdx.x;
    if(i>=blocks*16*kh*128)return;
    const unsigned step=i%4,pair=(i/4)%128,block=(i/512)%blocks;
    const unsigned stripe=(i/(512*blocks))%4,head=i/(2048*blocks);
    const unsigned t=block*16+step*4+stripe;
    unsigned word=0;
    if(t<tokens) {
        const unsigned at=(t*kh+head)*256+pair*2;
        float a=values[at],b=values[at+1];
        if(!attention_word(a)||!attention_word(b))atomicOr(status,2u);
        word=(__float_as_uint(a)>>16)|(__float_as_uint(b)&0xffff0000u);
    }
    packed[i]=word;
}

// Separate RN product and add, with compiler-visible independent carries.
__device__ __forceinline__ void pv_accumulate(float (&carry)[2],float a,float b,float p) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    const float pa=a*p,pb=b*p;
    carry[0]=carry[0]+pa;
    carry[1]=carry[1]+pb;
}

// Four source stripes, each in original order. Adjacent dimension pairs
// and four consecutive temporal steps arrive in one vector load. Each
// query/head retains its own two independent FP32 carries.
template<unsigned HT,unsigned RT,bool PackedP,bool Temporal=false,bool Direct=false,bool Paged=false>
__device__ __forceinline__ void packed_pv(const float* p,const unsigned* v,float* output,
    const float* zero,unsigned* status,const unsigned long long* info) {
    constexpr unsigned D=2;
    const unsigned tokens=info[0],row=info[1],heads=info[2],kh=info[3];
    unsigned shift=0;
    if constexpr(Paged)shift=info[4];
    const unsigned blocks=(tokens+15)/16,lane=threadIdx.x&31;
    const unsigned stripe=attention_wave();
    const unsigned group=attention_group(blockIdx.x,heads,HT,RT);
    const unsigned dim=blockIdx.y*64+lane*2,pair=dim/2;
    const unsigned head=(group%heads)/(heads/kh);
    auto load=[&](unsigned t) {
        if constexpr(Direct) {
            const auto* page=reinterpret_cast<const unsigned*>(compact_page<Paged>(v,t,shift));
            return page[(compact_token<Paged>(t,shift)*kh+head)*128+pair];
        }
        else return v[pv_pair_index(t,head,pair,blocks)];
    };
    const float z=zero[0];
    float carry[RT*HT][D];
    #pragma unroll
    for(unsigned h=0;h<RT*HT;++h)carry[h][0]=carry[h][1]=z;
    auto step=[&](unsigned t,unsigned word) {
        const float a=__uint_as_float(word<<16),b=__uint_as_float(word&0xffff0000u);
        #pragma unroll
        for(unsigned h=0;h<RT*HT;++h) {
            const unsigned g=group+(h/HT)*heads+h%HT;
            float probability;
            if constexpr(PackedP) {
                const unsigned w=reinterpret_cast<const unsigned*>(p)[g*tokens+t/2];
                probability=__uint_as_float(t%2?w&0xffff0000u:w<<16);
            } else probability=p[g*tokens+t];
            pv_accumulate(carry[h],a,b,probability);
        }
    };
    for(unsigned block=0;block<tokens/16;++block) {
        const unsigned first=block*16+stripe;
        uint4 words;
        if constexpr(Paged) {
            const auto* page=reinterpret_cast<const unsigned*>(compact_page<true>(v,first,shift));
            const auto* start=page+(compact_token<true>(first,shift)*kh+head)*128+pair;
            const unsigned step=4*kh*128;
            words=make_uint4(start[0],start[step],start[2*step],start[3*step]);
        } else if constexpr(Direct)
            words=make_uint4(load(first),load(first+4),load(first+8),load(first+12));
        else
            words=*reinterpret_cast<const uint4*>(v+pv_pair_index(first,head,pair,blocks));
        if constexpr(Temporal) {
            // Source stripe-major P tiles. One uniform vector read per
            // head for the same four temporal steps as the packed V.
            const unsigned vw[4]={words.x,words.y,words.z,words.w};
            #pragma unroll
            for(unsigned h=0;h<RT*HT;++h) {
                const unsigned g=group+(h/HT)*heads+h%HT;
                float probs[4];
                if constexpr(PackedP) {
                    const uint2 pw=*reinterpret_cast<const uint2*>(p+g*tokens+block*8+stripe*2);
                    probs[0]=__uint_as_float(pw.x<<16);
                    probs[1]=__uint_as_float(pw.x&0xffff0000u);
                    probs[2]=__uint_as_float(pw.y<<16);
                    probs[3]=__uint_as_float(pw.y&0xffff0000u);
                } else {
                    const float4 pp=*reinterpret_cast<const float4*>(p+g*tokens+block*16+stripe*4);
                    probs[0]=pp.x;probs[1]=pp.y;probs[2]=pp.z;probs[3]=pp.w;
                }
                #pragma unroll
                for(unsigned j=0;j<4;++j) {
                    const float a=__uint_as_float(vw[j]<<16),b=__uint_as_float(vw[j]&0xffff0000u);
                    pv_accumulate(carry[h],a,b,probs[j]);
                }
            }
        } else {
            step(first,words.x);step(first+4,words.y);step(first+8,words.z);step(first+12,words.w);
        }
    }
    if constexpr(!Temporal) {
        for(unsigned b=tokens/16*4;b<tokens/4;++b) {
            const unsigned t=b*4+stripe;
            step(t,load(t));
        }
        if(stripe==0)for(unsigned t=tokens/4*4;t<tokens;++t)
            step(t,load(t));
    }
    pv_store<HT,RT,D,true>(carry,output,status,tokens,row,heads,group,dim,false);
}
// Same ordered stripe consumer for each qualified shared-head tile.
#define PACKED_PV(H,R,P) \
extern "C" __global__ __launch_bounds__(128) \
void zg_packed_pv_##H##_##R##_##P(const float* p,const unsigned* v,float* y, \
    const float* z,unsigned* status,const unsigned long long* info) { \
    packed_pv<H,R,P>(p,v,y,z,status,info); \
} \
extern "C" __global__ __launch_bounds__(128) \
void zg_temporal_pv_##H##_##R##_##P(const float* p,const unsigned* v,float* y, \
    const float* z,unsigned* status,const unsigned long long* info) { \
    packed_pv<H,R,P,true>(p,v,y,z,status,info); \
}
#define PV_HEAD_TILE(H) \
PACKED_PV(H,1,0) \
PACKED_PV(H,2,0) \
PACKED_PV(H,4,0) \
PACKED_PV(H,1,1) \
PACKED_PV(H,2,1) \
PACKED_PV(H,4,1)
PV_HEAD_TILE(4)
PV_HEAD_TILE(6)


// Canonical BF16 V is already certified by the state append.
#define DIRECT_PV(H,R) \
extern "C" __global__ __launch_bounds__(128) \
void zg_direct_pv_##H##_##R(const float* p,const unsigned* v,float* y, \
    const float* z,unsigned* status,const unsigned long long* info) { \
    packed_pv<H,R,false,false,true>(p,v,y,z,status,info); \
} \
extern "C" __global__ __launch_bounds__(128) \
void zg_direct_temporal_pv_##H##_##R(const float* p,const unsigned* v,float* y, \
    const float* z,unsigned* status,const unsigned long long* info) { \
    packed_pv<H,R,false,true,true>(p,v,y,z,status,info); \
}
DIRECT_PV(4,1)
DIRECT_PV(6,1)

#define PAGED_PV(H) \
extern "C" __global__ __launch_bounds__(128) \
void zg_paged_pv_##H(const float* p,const unsigned* v,float* y, \
    const float* z,unsigned* status,const unsigned long long* info) { \
    packed_pv<H,1,false,false,true,true>(p,v,y,z,status,info); \
} \
extern "C" __global__ __launch_bounds__(128) \
void zg_paged_temporal_pv_##H(const float* p,const unsigned* v,float* y, \
    const float* z,unsigned* status,const unsigned long long* info) { \
    packed_pv<H,1,false,true,true,true>(p,v,y,z,status,info); \
}
PAGED_PV(4)
PAGED_PV(6)

// Same independent member address/score pitch as QK. Temporal eligibility
// is block-uniform and retains the exact per-member probability layout.
template<unsigned H>
__device__ __forceinline__ void paged_member_values(const float* p,const unsigned long long* table,float* y,
    const float* z,unsigned* status,const unsigned long long* info) {
    const unsigned m=blockIdx.z,heads=info[0],kh=info[1],rows=info[3],row=info[4];
    const auto* member=info+7+4*m;
    const unsigned tokens=member[0];
    const unsigned long long local[5]={tokens,row,heads,kh,info[2]};
    const auto* values=reinterpret_cast<const unsigned*>(table+member[2]);
    if(tokens%16==0)
        packed_pv<H,1,false,true,true,true>(p+member[3],values,y+m*rows*heads*256,z,status,local);
    else
        packed_pv<H,1,false,false,true,true>(p+member[3],values,y+m*rows*heads*256,z,status,local);
}
#define PAGED_MEMBER_PV(H) \
extern "C" __global__ __launch_bounds__(128) \
void zg_paged_member_pv_##H(const float* p,const unsigned long long* table,float* y, \
    const float* z,unsigned* status,const unsigned long long* info) { \
    paged_member_values<H>(p,table,y,z,status,info); \
}
PAGED_MEMBER_PV(4)
PAGED_MEMBER_PV(6)
