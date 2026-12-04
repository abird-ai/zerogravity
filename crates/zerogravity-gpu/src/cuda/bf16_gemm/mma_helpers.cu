__device__ __forceinline__ unsigned pack(const unsigned short* p) {
    unsigned value;
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(value) : "r"(address) : "memory");
    return value;
}
__device__ __forceinline__ void copy16(unsigned short* dst, const unsigned short* src, unsigned bytes) {
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                 :: "r"(address), "l"(src), "r"(bytes));
}

template<int BN>
__device__ __forceinline__ void stage(
    unsigned short* sw, unsigned short* sx,
    const unsigned short* w, const unsigned short* x,
    GemmShape s, unsigned long long base_m, unsigned long long base_n,
    unsigned long long base_k, bool aligned) {
    constexpr int BK = 32, STRIDE = BK + 8;
    for (unsigned vector = threadIdx.x; vector < (64 + BN) * BK / 8; vector += 128) {
        const bool weight = vector < 64 * BK / 8;
        const unsigned local = weight ? vector : vector - 64 * BK / 8;
        const unsigned row = local / (BK / 8), col = (local % (BK / 8)) * 8;
        const auto global_row = (weight ? base_m : base_n) + row;
        const auto global_col = base_k + col;
        const auto limit = weight ? s.columns : s.rows;
        auto* target = (weight ? sw : sx) + row * STRIDE + col;
        const auto* source = weight ? w : x;
        const unsigned valid = global_row < limit && global_col < s.inner
            ? static_cast<unsigned>((s.inner - global_col) < 8 ? (s.inner - global_col) : 8) : 0;
        if (valid) source += global_row * s.inner + global_col;
        if (aligned) {
            copy16(target, source, valid * 2);
        } else {
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) target[i] = i < valid ? source[i] : 0;
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int BN>
__device__ __forceinline__ void stage64(
    unsigned short* sw, unsigned short* sx,
    const unsigned short* w, const unsigned short* x,
    GemmShape s, unsigned long long base_m, unsigned long long base_n,
    unsigned long long base_k, bool aligned) {
    constexpr int BK = 64, STRIDE = BK + 8;
    for (unsigned vector = threadIdx.x; vector < (64 + BN) * BK / 8; vector += 128) {
        const bool weight = vector < 64 * BK / 8;
        const unsigned local = weight ? vector : vector - 64 * BK / 8;
        const unsigned row = local / (BK / 8), col = (local % (BK / 8)) * 8;
        const auto global_row = (weight ? base_m : base_n) + row;
        const auto global_col = base_k + col;
        const auto limit = weight ? s.columns : s.rows;
        auto* target = (weight ? sw : sx) + row * STRIDE + col;
        const auto* source = weight ? w : x;
        const unsigned valid = global_row < limit && global_col < s.inner
            ? static_cast<unsigned>((s.inner - global_col) < 8 ? (s.inner - global_col) : 8) : 0;
        if (valid) source += global_row * s.inner + global_col;
        if (aligned) {
            copy16(target, source, valid * 2);
        } else {
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) target[i] = i < valid ? source[i] : 0;
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void mma_fragment(
    float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Match pack()'s MMA register order; X[rows, inner] already supplies column-major B.
__device__ __forceinline__ void matrix_fragment_a(
    const unsigned short* tile, unsigned lane, unsigned stride,
    unsigned& a0, unsigned& a1, unsigned& a2, unsigned& a3) {
    const auto* p = tile + (lane % 16) * stride + (lane / 16) * 8;
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(address) : "memory");
}
__device__ __forceinline__ void matrix_fragment_b(
    const unsigned short* tile, unsigned lane, unsigned stride,
    unsigned& b0, unsigned& b1) {
    // Repeat valid addresses in lanes 16..31; x2 consumes lanes 0..15.
    const auto* p = tile + (lane % 8) * stride + ((lane / 8) % 2) * 8;
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(b0), "=r"(b1) : "r"(address) : "memory");
}

template<bool MATRIX_LOADS>
__device__ __forceinline__ void load_fragment_a(
    const unsigned short* tile, unsigned lane, unsigned stride,
    unsigned& a0, unsigned& a1, unsigned& a2, unsigned& a3) {
    if (MATRIX_LOADS) {
        matrix_fragment_a(tile, lane, stride, a0, a1, a2, a3);
    } else {
        const auto* a = tile + (lane / 4) * stride + (lane % 4) * 2;
        a0 = pack(a); a1 = pack(a + 8 * stride);
        a2 = pack(a + 8); a3 = pack(a + 8 * stride + 8);
    }
}
template<bool MATRIX_LOADS>
__device__ __forceinline__ void load_fragment_b(
    const unsigned short* tile, unsigned lane, unsigned stride,
    unsigned& b0, unsigned& b1) {
    if (MATRIX_LOADS) {
        matrix_fragment_b(tile, lane, stride, b0, b1);
    } else {
        const auto* b = tile + (lane / 4) * stride + (lane % 4) * 2;
        b0 = pack(b); b1 = pack(b + 8);
    }
}

template<int BN, bool MATRIX_LOADS = false>
__device__ __forceinline__ void gemm_ordered_k64_body(
    const unsigned short* w, const unsigned short* x, unsigned short* y,
    unsigned* status, GemmShape s, unsigned short* shared) {
    constexpr int STRIDE = 72, STAGE = (64 + BN) * STRIDE, FRAGMENTS = BN / 8;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned row = lane / 4, pair = (lane % 4) * 2;
    const unsigned long long base_m = static_cast<unsigned long long>(blockIdx.x) * 64;
    const unsigned long long base_n = static_cast<unsigned long long>(blockIdx.y) * BN;
    const bool aligned = ((reinterpret_cast<unsigned long long>(w) |
                           reinterpret_cast<unsigned long long>(x)) & 15) == 0 && s.inner % 8 == 0;
    float d[FRAGMENTS][4] = {};
    stage64<BN>(shared, shared + 64 * STRIDE, w, x, s, base_m, base_n, 0, aligned);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    unsigned current = 0;
    for (unsigned long long k = 0; k < s.inner; k += 64) {
        unsigned short* sw = shared + current * STAGE;
        unsigned short* sx = sw + 64 * STRIDE;
        if (k + 64 < s.inner) {
            unsigned short* next = shared + (current ^ 1) * STAGE;
            stage64<BN>(next, next + 64 * STRIDE, w, x, s, base_m, base_n, k + 64, aligned);
        }
        #pragma unroll
        for (unsigned kk = 0; kk < 64; kk += 16) {
            unsigned a0, a1, a2, a3;
            load_fragment_a<MATRIX_LOADS>(sw + warp * 16 * STRIDE + kk, lane, STRIDE, a0, a1, a2, a3);
            #pragma unroll
            for (unsigned j = 0; j < FRAGMENTS; ++j) {
                unsigned b0, b1;
                load_fragment_b<MATRIX_LOADS>(sx + j * 8 * STRIDE + kk, lane, STRIDE, b0, b1);
                mma_fragment(d[j], a0, a1, a2, a3, b0, b1);
            }
        }
        if (k + 64 < s.inner) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        current ^= 1;
    }
    #pragma unroll
    for (unsigned j = 0; j < FRAGMENTS; ++j) {
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const auto m = base_m + warp * 16 + row + (i / 2) * 8;
            const auto n = base_n + j * 8 + pair + i % 2;
            if (m < s.columns && n < s.rows) {
                store_bf16(y, n * s.output_stride + m, d[j][i], status);
            }
        }
    }
}
