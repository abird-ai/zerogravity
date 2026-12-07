// Independent full-K wave32 contractions with stock cyclic K traversal.
// Each member retains its own logical output tiles; no merged row identity.
extern "C" __global__ __launch_bounds__(64)
void zg_bf16_wmma_staggered_pair(
    const short* first, const short* second, const short* input,
    float* output, unsigned* status, const unsigned long long* info) {
    const unsigned m=info[0], n=info[1], k=info[2], pitch=info[3];
    const unsigned stride=info[4], offset=info[5];
    const unsigned lane=threadIdx.x&31, wave=threadIdx.x/32;
    const unsigned tiles=(n+31)/32;
    const unsigned member=blockIdx.x/tiles;
    const unsigned tile=blockIdx.x-member*tiles;
    const unsigned j=(tile*2+wave)*16+(lane&15);
    const unsigned i=blockIdx.y*16+(lane&15);
    const short* weights=member ? second : first;
    // DepthU32, stride256 bytes, mapping0, GSU1. The original
    // macro-tile M coordinate chooses the cyclic start, not our grid X.
    const unsigned mask=min(31u,k/128-1);
    const unsigned start=((j/128)&mask)*128;
    typedef short fragment __attribute__((ext_vector_type(128),aligned(32)));
    union Block { fragment data; bf16x16 part[8]; };
    f32x8 acc={};
    for(unsigned off=0;off<k;off+=128) {
        const unsigned at=(start+off)&(k-1);
        Block a,b;
        a.data={}; b.data={};
        if(i<m) a.data=*reinterpret_cast<const fragment*>(input+i*k+at);
        if(j<n) b.data=*reinterpret_cast<const fragment*>(weights+j*pitch+at);
        #pragma unroll
        for(unsigned t=0;t<8;++t)
            acc=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.part[t],b.part[t],acc);
    }
    unsigned invalid=0;
    #pragma unroll
    for(unsigned t=0;t<8;++t) {
        const unsigned row=blockIdx.y*16+2*t+lane/16;
        if(row<m && j<n) output[row*stride+offset+member*n+j]=__uint_as_float(rounded(acc[t],invalid));
    }
    if(invalid) atomicOr(status,2u);
}
