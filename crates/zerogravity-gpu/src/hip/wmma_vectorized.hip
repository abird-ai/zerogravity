// Coalesce consecutive K16 operand loads, preserving their order.
// No split-K, extra weight layout, or shared storage.
#ifndef ZG_WMMA_K_BLOCK
#define ZG_WMMA_K_BLOCK 128
#endif
#ifndef ZG_WMMA_WAVES
#define ZG_WMMA_WAVES 4
#endif
typedef short bf16xblock __attribute__((ext_vector_type(ZG_WMMA_K_BLOCK), aligned(32)));
union Bf16Block {
    bf16xblock block;
    bf16x16 tiles[ZG_WMMA_K_BLOCK / 16];
};

template<bool Packed>
__device__ __forceinline__ void vectorized_projection(
    const short* weights, const short* input, void* output,
    unsigned* status, unsigned block, unsigned m, unsigned n, unsigned k, unsigned pitch,
    unsigned stride, unsigned offset) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned wave = threadIdx.x / 32;
    const unsigned i = blockIdx.y * 16 + (lane & 15);
    const unsigned j = (block * ZG_WMMA_WAVES + wave) * 16 + (lane & 15);
    f32x8 acc = {};
    for (unsigned base = 0; base < k; base += ZG_WMMA_K_BLOCK) {
        Bf16Block w, x;
        w.block = {}; x.block = {};
        if (j < n) w.block = *reinterpret_cast<const bf16xblock*>(weights + j*pitch + base);
        if (i < m) x.block = *reinterpret_cast<const bf16xblock*>(input + i*k + base);
        #pragma unroll
        for (unsigned t = 0; t < ZG_WMMA_K_BLOCK / 16; ++t)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x.tiles[t], w.tiles[t], acc);
    }
    unsigned invalid = 0;
    #pragma unroll
    for (unsigned t = 0; t < 8; ++t) {
        const unsigned row = blockIdx.y * 16 + 2*t + lane/16;
        if (row < m && j < n) {
            unsigned bits = rounded(acc[t], invalid);
            if (Packed)
                static_cast<unsigned short*>(output)[row*n + j] = static_cast<unsigned short>(bits >> 16);
            else
                static_cast<float*>(output)[row * stride + offset + j] = __uint_as_float(bits);
        }
    }
    if (invalid) atomicOr(status, 2u);
}

extern "C" __global__ __launch_bounds__(ZG_WMMA_WAVES * 32)
void zg_bf16_wmma_vector_packed(const short* weights, const short* input,
                              unsigned short* output, unsigned* status,
                              const unsigned long long* info) {
    vectorized_projection<true>(weights, input, output, status, blockIdx.x, info[0],info[1],info[2],info[3],0,0);
}

extern "C" __global__ __launch_bounds__(ZG_WMMA_WAVES * 32)
void zg_bf16_wmma_vector_widened(const short* weights, const short* input,
                               float* output, unsigned* status,
                               const unsigned long long* info) {
    vectorized_projection<false>(weights, input, output, status, blockIdx.x, info[0],info[1],info[2],info[3],info[4],info[5]);
}


// Concatenate independent workgroups, not weight matrices or reduction
// domains. Each block uses the same single-matrix vectorized body.
// An unequal pair does not pad its grid to the larger matrix.
template<bool Packed>
__device__ __forceinline__ void vector_pair(
    const short* first, const short* second, const short* input,
    void* out0, void* out1, unsigned* status, const unsigned long long* info) {
    const unsigned m=info[0], k=info[1], n0=info[2], n1=info[3];
    const unsigned pitch0=info[4], pitch1=info[5], split=info[6];
    const unsigned stride=info[7], offset=info[8];
    const bool peer=blockIdx.x>=split;
    vectorized_projection<Packed>(
        peer?second:first, input, peer?out1:out0, status,
        peer?blockIdx.x-split:blockIdx.x, m,peer?n1:n0,k,peer?pitch1:pitch0,
        stride,peer?offset+n0:offset);
}

extern "C" __global__ __launch_bounds__(ZG_WMMA_WAVES * 32)
void zg_bf16_wmma_vector_pair_widened(const short* first,const short* second,
    const short* input,float* output,unsigned* status,const unsigned long long* info) {
    vector_pair<false>(first,second,input,output,output,status,info);
}

extern "C" __global__ __launch_bounds__(ZG_WMMA_WAVES * 32)
void zg_bf16_wmma_vector_pair_packed(const short* first,const short* second,
    const short* input,unsigned short* out0,unsigned short* out1,
    unsigned* status,const unsigned long long* info) {
    vector_pair<true>(first,second,input,out0,out1,status,info);
}
