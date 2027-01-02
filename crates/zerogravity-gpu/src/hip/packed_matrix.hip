#if ZG_MATRIX && ZG_SHORT_BLOCK
// Q8_0 and IQ4_NL scale every 32 terms. Each wave computes four channel
// bands by eight inputs with eight independent dot4 histories per result.
// Interleave channel runs for conflict-free reads; inputs broadcast.
// The spare row shifts each of the four simultaneous block writes by
// eight banks without permuting addresses in the inner product.
template<unsigned Count, unsigned Run>
struct ShortTile {
    unsigned words[4][Count+1][8];
    float scales[4][Count+1];
    __device__ __forceinline__ unsigned& at(unsigned k, unsigned row, unsigned lane) {
        return words[k][(row%Run)*(Count/Run)+row/Run][lane];
    }
};

template<Format F, unsigned stride>
__device__ __forceinline__ void project_matrix(
    const unsigned char* weights, const float*, const float*,
    const float* parameters, const int* codes, float* output, unsigned* status,
    unsigned* certificate, const unsigned long long* info) {
    static_assert(!ZG_INDEXED && (F == Q8_0 || F == IQ4_NL));
    constexpr unsigned M = ZG_CHANNELS, N = ZG_COLUMNS;
    constexpr unsigned R = M == 16 ? 4 : 8, waves = ZG_THREADS/32;
    static_assert(waves*4*R*8 == M*N && M <= N && M%waves == 0 && N%waves == 0);
    const unsigned rows = info[0], blocks = info[1];
    const unsigned base = M * (ZG_INPUTS_FIRST ? blockIdx.y : blockIdx.x);
    const unsigned start = N * (ZG_INPUTS_FIRST ? blockIdx.x : blockIdx.y);
    const unsigned tid = threadIdx.x, lane = tid%8, wave = tid/32, group = (tid/8)%4;
    const unsigned channel = (tid/8)%(M/R)*R, token = (tid/8)/(M/R)*8;
    __shared__ ShortTile<M,R> w;
    __shared__ ShortTile<N,1> x;
    float acc[R][8] = {}, odd[R][8] = {};
    #pragma unroll 1
    for (unsigned k = 0; k < blocks; k += 4) {
        if (k) __syncthreads();
        #pragma unroll
        for (unsigned i = 0; i < N; i += waves) {
            const unsigned a = i+wave;
            const unsigned at = (start+a)*blocks+k+group;
            x.at(group,a,lane) = codes[8*at+lane];
            if (!lane) x.scales[group][a] = parameters[4*at+2];
            if (i < M) {
                const unsigned char* block = weights + ((base+a)*blocks+k+group)*stride;
                w.at(group,a,lane) = small4<F>(block,lane);
                if (!lane) w.scales[group][a] = inline_scale(block);
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (unsigned j = 0; j < 4; ++j) {
            #pragma unroll
            for (unsigned t = 0; t < 8; ++t) {
                #pragma unroll
                for (unsigned r = 0; r < R; ++r) {
                    const float d = ordered_mul(w.scales[j][channel+r],x.scales[j][token+t]);
                    const int v = dot4(w.at(j,channel+r,lane),x.at(j,token+t,lane));
                    if (F == IQ4_NL && (j&1)) odd[r][t] = mad(d,v,odd[r][t]);
                    else acc[r][t] = mad(d,v,acc[r][t]);
                }
            }
        }
    }
    #pragma unroll
    for (unsigned r = 0; r < R; ++r) {
        #pragma unroll
        for (unsigned t = 0; t < 8; ++t) {
            float y = acc[r][t];
            if constexpr (F == IQ4_NL) y = ordered_add(y,odd[r][t]);
            y = ordered_sum_lanes8(y);
            if (!lane) {
                const unsigned dest = (start+token+t)*rows + base+channel+r;
                publish_dot(output,status,certificate,dest,y,finite_word(y) ? 0u : 8u);
            }
        }
    }
}
#elif ZG_MATRIX
// RDNA3 wave32. Four or eight 16x16 products share a 32- or 64-token
// tile. K is transposed into eight separate ReferenceV1 lanes, *not* a
// single 256-term reduction. Each lane has eight groups of four bytes.
using K16 = int __attribute__((ext_vector_type(4)));
using Dot8 = int __attribute__((ext_vector_type(8)));

// Split four signed, scaled codes into signed radix-256 digits. Bias each
// halfword before multiplication so adjacent products cannot carry/borrow.
// For signed bytes, 0x8080 + s*code fits a u16. Undo both byte biases.
__device__ __forceinline__ void digits(unsigned v, int s, int& lo, int& hi) {
    constexpr unsigned sign = 0x80808080u, mask = 0x00ff00ffu;
    const unsigned bias = unsigned(0x8080 - 128*s) * 0x00010001u;
    v ^= sign;
    const unsigned even = (v & mask) * unsigned(s) + bias;
    const unsigned odd = ((v >> 8) & mask) * unsigned(s) + bias;
    lo = __builtin_amdgcn_perm(odd, even, 0x06020400u) ^ sign;
    hi = __builtin_amdgcn_perm(odd, even, 0x07030501u) ^ sign;
}

// One aligned fragment per half-lane and row. Swizzle the row so eight
// adjacent writers use different LDS banks; wave readers still broadcast.
__device__ __forceinline__ unsigned slot16(unsigned half, unsigned lane, unsigned row, unsigned pitch) {
    return (8*half + lane)*pitch + (row ^ lane);
}

template<Format F, unsigned stride>
__device__ __forceinline__ void project_matrix(
    const unsigned char* weights, const float* scales, const float* minima,
    const float* parameters, const int* codes, float* output, unsigned* status,
    unsigned* certificate, const unsigned long long* info) {
    constexpr unsigned N = ZG_COLUMNS;
    static_assert(!ZG_INDEXED && ZG_CHANNELS == 32 && ZG_THREADS == 4*N);
    constexpr bool affine = F == Q4_K || F == Q5_K;
    constexpr bool one = F == IQ1_S || F == IQ1_M;
    constexpr bool pairs = affine || F == IQ1_S;
    constexpr bool lane_bias = F == Q2_K || F == Q6_K;
    constexpr bool single = F == IQ1_S || F == Q2_K;
    constexpr unsigned biases = F == IQ1_M ? 8 : F == Q4_K ? 4 : 1;
    __shared__ K16 x[16*N], lo[512], hi[512];
    __shared__ float xd[N], wd[32], md[32];
    __shared__ int xs[lane_bias ? 8 : 4][N], ws[lane_bias ? 8 : 4][32];
    const unsigned rows = info[0], blocks = info[1];
    const unsigned base = 32 * (ZG_INPUTS_FIRST ? blockIdx.y : blockIdx.x);
    const unsigned start = N * (ZG_INPUTS_FIRST ? blockIdx.x : blockIdx.y);
    const unsigned tid = threadIdx.x, wave = tid/32, j = tid%16;
    const unsigned row = (wave%2)*16 + j, token = (wave/2)*16;
    const unsigned parity = (tid/16)%2;
    float acc[8][8] = {}, corr[biases][8] = {};
    unsigned flags[8] = {};
    #pragma unroll 1
    for (unsigned k = 0; k < blocks; ++k) {
        if (k) __syncthreads();
        const unsigned lane = tid % 8;
        // Each thread stages two inputs, regardless of channel reuse.
        #pragma unroll
        for (unsigned part = 0; part < 2; ++part) {
            const unsigned t = tid/8 + (N/2)*part;
            const unsigned xi = (start+t)*blocks + k;
            const int* q = codes + xi*80;
            if (!lane) xd[t] = parameters[4*xi+2];
            if constexpr (pairs) {
                if (lane < 4) xs[lane][t] = (unsigned(q[72+lane*2])&65535u) | (unsigned(q[73+lane*2])<<16);
            }
            if constexpr (lane_bias) xs[lane][t] = q[64+lane];
            #pragma unroll
            for (unsigned half = 0; half < 2; ++half) {
                K16 a;
                #pragma unroll
                for (unsigned i = 0; i < 4; ++i) a[i] = q[(half*4+i)*8+lane];
                x[slot16(half,lane,t,N)] = a;
            }
        }
        // Decode a weight row once across all input waves.
        #pragma unroll
        for (unsigned part = 0; part < 64/N; ++part) {
            const unsigned r = tid/8 + (N/2)*part;
            const unsigned wi = (base+r)*blocks + k;
            const unsigned char* w = weights + wi*stride;
            if (!lane) {
                wd[r] = scales[wi];
                if constexpr (affine || F == Q2_K) md[r] = minima[wi];
            }
            if constexpr (lane_bias) {
                const unsigned char* m = w + (F == Q6_K ? 192 : 0) + 2*lane;
                const int a = F == Q6_K ? int(static_cast<signed char>(m[0])) : m[0]>>4;
                const int b = F == Q6_K ? int(static_cast<signed char>(m[1])) : m[1]>>4;
                ws[lane][r] = (unsigned(a)&65535u) | (unsigned(b)<<16);
            }
            if constexpr (pairs) {
                if (lane < 4) {
                    const unsigned g = lane*2;
                    int a, b;
                    if constexpr (affine) {
                        const unsigned m = read4(w+8), e = read4(w+12) >> 4;
                        a = factor(m,e,g);
                        b = factor(m,e,g+1);
                    } else {
                        const unsigned m = read4(w+34+2*g);
                        a = (1 + 2*int((m >> 12)&7)) * ((m & 0x8000u) ? -1 : 1);
                        b = (1 + 2*int((m >> 28)&7)) * ((m & 0x80000000u) ? -1 : 1);
                    }
                    ws[lane][r] = (unsigned(a)&65535u) | (unsigned(b)<<16);
                }
            }
            #pragma unroll
            for (unsigned half = 0; half < 2; ++half) {
                K16 b, c;
                #pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    const unsigned g = half*4+i;
                    Fragment f;
                    if constexpr (affine) {
                        const unsigned p = read4(w+(F == Q5_K ? 48 : 16)+(g/2)*32+lane*4);
                        const unsigned h = F == Q5_K ? read4(w+16+lane*4) : 0;
                        f = {affine_codes<F>(p,h,g), factor(read4(w+4),read4(w+12),g), 0};
                    } else if constexpr (F == IQ4_XS || F == Q2_K || F == Q3_K || F == Q6_K) {
                        f = k_fragment<F>(w,g,lane);
                    } else {
                        f = grid_fragment<F,one>(w,g,lane);
                    }
                    if constexpr (F == Q2_K) {
                        b[i] = f.codes * unsigned(f.scale);
                    } else if constexpr (one) {
                        b[i] = f.codes;
                        c[i] = f.shift4;
                    } else {
                        int low, high;
                        digits(f.codes,f.scale,low,high);
                        b[i] = low;
                        c[i] = high;
                    }
                }
                const unsigned at = slot16(half,lane,r,32);
                lo[at] = b;
                if constexpr (!single) hi[at] = c;
            }
        }
        __syncthreads();
        float d[8], minimum[8];
        #pragma unroll
        for (unsigned t = 0; t < 8; ++t) {
            const unsigned pos = token + 2*t + parity;
            d[t] = ordered_mul(wd[row], xd[pos]);
            if (!finite_word(d[t])) flags[t] |= 8;
            if constexpr (F == Q2_K) {
                minimum[t] = ordered_mul(md[row], -xd[pos]);
                if (!finite_word(minimum[t])) flags[t] |= 8;
            }
            if constexpr (pairs) {
                float bias = d[t];
                if constexpr (affine) {
                    bias = ordered_mul(md[row], -xd[pos]);
                    if (!finite_word(bias)) flags[t] |= 8;
                }
                int offset = 0;
                #pragma unroll
                for (unsigned p = 0; p < 4; ++p) {
                    const int packed = ws[p][row];
                    const int pair = weighted_sums(xs[p][pos], short(packed), packed >> 16);
                    if constexpr (F == Q4_K) corr[p][t] = mad(bias, pair, corr[p][t]);
                    else offset += pair;
                }
                if constexpr (F != Q4_K) corr[0][t] = mad(bias, offset, corr[0][t]);
            }
        }
        // Both 16-lane halves supply identical fragments. Each thread owns
        // one output channel and eight alternating prompt positions.
        #pragma unroll
        for (unsigned l = 0; l < 8; ++l) {
            // Bound simultaneous LDS fragments, not device execution. Hoisting
            // all eight lanes spills the independent FP32 histories to scratch.
            __builtin_amdgcn_sched_barrier(0);
            Dot8 low = {}, high = {};
            #pragma unroll
            for (unsigned half = 0; half < 2; ++half) {
                const K16 a = x[slot16(half,l,token+j,N)];
                const unsigned at = slot16(half,l,row,32);
                low = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a,true,lo[at],low,false);
                if constexpr (!single)
                    high = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a,true,hi[at],high,false);
            }
            #pragma unroll
            for (unsigned t = 0; t < 8; ++t) {
                int dot = (single || one) ? low[t] : low[t] + 256*high[t];
                if constexpr (lane_bias) {
                    const int m = ws[l][row];
                    const int offset = weighted_sums(xs[l][token+2*t+parity],short(m),m>>16);
                    if constexpr (F == Q6_K) dot -= 32*offset;
                    else acc[l][t] = mad(minimum[t],offset,acc[l][t]);
                }
                acc[l][t] = mad(d[t], dot, acc[l][t]);
                if constexpr (F == IQ1_M) {
                    // The signed eighth has its own eight-lane FP32 history.
                    corr[l][t] = mad(d[t], high[t], corr[l][t]);
                }
            }
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < 8; ++t) {
        #pragma unroll
        for (unsigned mask = 4; mask; mask >>= 1) {
            #pragma unroll
            for (unsigned l = 0; l < mask; ++l) {
                acc[l][t] = ordered_add(acc[l][t],acc[l+mask][t]);
                if constexpr (F == IQ1_M) corr[l][t] = ordered_add(corr[l][t],corr[l+mask][t]);
            }
        }
        float y = acc[0][t];
        if constexpr (F == Q4_K) {
            const float a = ordered_add(corr[0][t],corr[2][t]);
            const float b = ordered_add(corr[1][t],corr[3][t]);
            y = ordered_add(y, ordered_add(a,b));
        }
        if constexpr (F == Q5_K) y = ordered_add(y,ordered_add(corr[0][t],0.0f));
        if constexpr (one) y = ordered_add(y,ordered_mul(0.125f,corr[0][t]));
        if constexpr (F == IQ2_XXS || F == IQ2_XS || F == IQ2_S) y = ordered_mul(y,0.125f);
        if constexpr (F == IQ3_XXS) y = ordered_mul(y,0.25f);
        const unsigned dest = (start+token+2*t+parity)*rows + base+row;
        publish_dot(output,status,certificate,dest,y,flags[t]);
    }
}
#endif
