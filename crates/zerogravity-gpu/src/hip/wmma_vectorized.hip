// Coalesce K16 operand loads in the qualified original reduction order.
// No split-K, extra weight layout, or shared storage.
#ifndef ZG_WMMA_K_BLOCK
#define ZG_WMMA_K_BLOCK 128
#endif
#ifndef ZG_WMMA_WAVES
#define ZG_WMMA_WAVES 4
#endif
#ifndef ZG_WMMA_OUTPUT_TILES
#define ZG_WMMA_OUTPUT_TILES 1
#endif
#ifndef ZG_WMMA_POLICY
#define ZG_WMMA_POLICY 0
#endif
typedef short bf16xblock __attribute__((ext_vector_type(ZG_WMMA_K_BLOCK), aligned(32)));
union Bf16Block {
    bf16xblock block;
    bf16x16 tiles[ZG_WMMA_K_BLOCK / 16];
};

// An output tile has its own accumulator and original logical row index.
// Several tiles may reuse the activation fragment, with no cross-tile sum.
template<bool Packed>
__device__ __forceinline__ void vectorized_projection(
    const short* weights, const short* input, void* output,
    unsigned* status, unsigned block, unsigned m, unsigned n, unsigned k, unsigned pitch,
    unsigned stride, unsigned offset) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned wave = threadIdx.x / 32;
    // Independent activation tiles share each weight fragment. The existing
    // single-row-tile decode specialization has no additional live registers.
    constexpr unsigned row_tiles = (ZG_WMMA_POLICY & 8) ? 2 : 1;
    const unsigned i = blockIdx.y * 16 * row_tiles + (lane & 15);
    const unsigned first = (block * ZG_WMMA_WAVES * ZG_WMMA_OUTPUT_TILES + wave) * 16 + (lane & 15);
    f32x8 acc[row_tiles][ZG_WMMA_OUTPUT_TILES] = {};
    // Stock BBS TN: DepthU32, SU32, SUS256, SUM0, MT128.
    // One output tile per wave, with an independent original M coordinate.
    unsigned start = 0;
    if constexpr (ZG_WMMA_POLICY & 4) {
        static_assert(ZG_WMMA_OUTPUT_TILES == 1 && ZG_WMMA_K_BLOCK == 128);
        start = ((first / 128) & min(31u, k / 128 - 1)) * 128;
    }
    for (unsigned base = 0; base < k; base += ZG_WMMA_K_BLOCK) {
        unsigned at = base;
        if constexpr (ZG_WMMA_POLICY & 4) {
            at += start;
            if (at >= k) at -= k;
        }
        Bf16Block w[ZG_WMMA_OUTPUT_TILES];
        #pragma unroll
        for (unsigned t = 0; t < ZG_WMMA_OUTPUT_TILES; ++t) {
            const unsigned j=first+t*16*ZG_WMMA_WAVES;
            w[t].block={};
            if (j < n) {
                const auto* src=reinterpret_cast<const bf16xblock*>(weights+j*pitch+at);
                if constexpr (ZG_WMMA_POLICY & 2)
                    w[t].block=__builtin_nontemporal_load(src);
                else w[t].block=*src;
            }
        }
        #pragma unroll
        for (unsigned r = 0; r < row_tiles; ++r) {
            const unsigned row = i + r*16;
            Bf16Block x;
            if constexpr (ZG_WMMA_POLICY & 1) {
                // Replicate a valid activation for inactive lanes; never read padding.
                x.block = *reinterpret_cast<const bf16xblock*>(input + min(row,m-1)*k + at);
            } else {
                x.block = {};
                if (row < m) x.block = *reinterpret_cast<const bf16xblock*>(input + row*k + at);
            }
            #pragma unroll
            for (unsigned k16 = 0; k16 < ZG_WMMA_K_BLOCK / 16; ++k16) {
                #pragma unroll
                for(unsigned t=0;t<ZG_WMMA_OUTPUT_TILES;++t)
                    acc[r][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x.tiles[k16], w[t].tiles[k16], acc[r][t]);
            }
        }
    }
    unsigned invalid = 0;
    #pragma unroll
    for (unsigned r = 0; r < row_tiles; ++r) {
        #pragma unroll
        for(unsigned tile=0;tile<ZG_WMMA_OUTPUT_TILES;++tile){
            const unsigned j=first+tile*16*ZG_WMMA_WAVES;
            #pragma unroll
            for (unsigned t = 0; t < 8; ++t) {
                const unsigned row = blockIdx.y * 16 * row_tiles + r*16 + 2*t + lane/16;
                if (row < m && j < n) {
                    unsigned bits = rounded(acc[r][tile][t], invalid);
                    if (Packed)
                        static_cast<unsigned short*>(output)[row*n + j] = static_cast<unsigned short>(bits >> 16);
                    else
                        static_cast<float*>(output)[row * stride + offset + j] = __uint_as_float(bits);
                }
            }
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
