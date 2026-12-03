// SIMT alternatives retain explicit FMA grouping rather than substituting MMA.
// Each power-of-two lane group owns one output; all lanes reach every shuffle.
template<unsigned LANES, unsigned TERMS>
__device__ __forceinline__ void lane_strided_fixed(
    const unsigned short* w, const unsigned short* x, unsigned short* y,
    unsigned* status, GemmShape s) {
    constexpr unsigned CONTROL = ((32 - LANES) << 8) | 31;
    constexpr unsigned ITEMS = TERMS / LANES;
    const unsigned lane = threadIdx.x & (LANES - 1);
    const unsigned long long col = (unsigned long long)blockIdx.x * (128 / LANES)
        + (threadIdx.x / LANES);
    const unsigned long long row = blockIdx.y;
    float total = 0;
    for (unsigned long long start = 0; start < s.inner; start += TERMS) {
        float partial = 0;
        #pragma unroll
        for (unsigned item = 0; item < ITEMS; ++item) {
            const unsigned long long k = start + lane + item * LANES;
            if (col < s.columns && k < s.inner) partial = add_product(partial,
                widen_bf16(w[col * s.inner + k]), widen_bf16(x[row * s.inner + k]));
        }
        total += partial;
    }
    float result = lane_value(total, 0, CONTROL);
    #pragma unroll
    for (unsigned i = 1; i < LANES; ++i) result += lane_value(total, i, CONTROL);
    if (lane == 0 && col < s.columns) store_bf16(y, row * s.output_stride + col, result, status);
}

// Inner-major B2 input view: X[inner, row]. Arithmetic/reduction order
// matches two independent lane-strided rows while sharing each weight load.
template <unsigned TERMS>
__device__ __forceinline__ void lane_strided_batch2_inner_major_fixed_terms(
    const unsigned short* w, const unsigned short* x, unsigned short* y,
    unsigned* status, GemmShape s) {
    constexpr unsigned LANES = 16, ITEMS = TERMS / LANES;
    constexpr unsigned CONTROL = ((32 - LANES) << 8) | 31;
    const unsigned lane = threadIdx.x & (LANES - 1);
    const unsigned long long col = (unsigned long long)blockIdx.x * (128 / LANES)
        + (threadIdx.x / LANES);
    float total0 = 0, total1 = 0;
    for (unsigned long long start = 0; start < s.inner; start += TERMS) {
        float partial0 = 0, partial1 = 0;
        #pragma unroll
        for (unsigned item = 0; item < ITEMS; ++item) {
            const unsigned long long k = start + lane + item * LANES;
            if (col < s.columns && k < s.inner) {
                const float weight = widen_bf16(w[col * s.inner + k]);
                const unsigned packed = *reinterpret_cast<const unsigned*>(x + k * 2);
                const unsigned short value0 = static_cast<unsigned short>(packed & 0xffffu);
                const unsigned short value1 = static_cast<unsigned short>(packed >> 16);
                partial0 = add_product(partial0, weight, widen_bf16(value0));
                partial1 = add_product(partial1, weight, widen_bf16(value1));
            }
        }
        total0 += partial0;
        total1 += partial1;
    }
    float result0 = lane_value(total0, 0, CONTROL);
    float result1 = lane_value(total1, 0, CONTROL);
    #pragma unroll
    for (unsigned i = 1; i < LANES; ++i) {
        result0 += lane_value(total0, i, CONTROL);
        result1 += lane_value(total1, i, CONTROL);
    }
    if (lane == 0 && col < s.columns) {
        store_bf16(y, col, result0, status);
        store_bf16(y, s.output_stride + col, result1, status);
    }
}

__device__ __forceinline__ void lane_strided_batch2_inner_major_fixed(
    const unsigned short* w, const unsigned short* x, unsigned short* y,
    unsigned* status, GemmShape s) {
    lane_strided_batch2_inner_major_fixed_terms<512>(w, x, y, status, s);
}

__device__ __forceinline__ void lane_strided_batch4_fixed(
    const unsigned short* w, const unsigned short* x, unsigned short* y,
    unsigned* status, GemmShape s) {
    constexpr unsigned LANES = 16, TERMS = 512, ITEMS = TERMS / LANES;
    constexpr unsigned CONTROL = ((32 - LANES) << 8) | 31;
    const unsigned lane = threadIdx.x & (LANES - 1);
    const unsigned long long col = (unsigned long long)blockIdx.x * (128 / LANES)
        + (threadIdx.x / LANES);
    float total0 = 0, total1 = 0, total2 = 0, total3 = 0;
    for (unsigned long long start = 0; start < s.inner; start += TERMS) {
        float partial0 = 0, partial1 = 0, partial2 = 0, partial3 = 0;
        #pragma unroll
        for (unsigned item = 0; item < ITEMS; ++item) {
            const unsigned long long k = start + lane + item * LANES;
            if (col < s.columns && k < s.inner) {
                const float weight = widen_bf16(w[col * s.inner + k]);
                partial0 = add_product(partial0, weight, widen_bf16(x[k]));
                partial1 = add_product(partial1, weight, widen_bf16(x[s.inner + k]));
                partial2 = add_product(partial2, weight, widen_bf16(x[2 * s.inner + k]));
                partial3 = add_product(partial3, weight, widen_bf16(x[3 * s.inner + k]));
            }
        }
        total0 += partial0;
        total1 += partial1;
        total2 += partial2;
        total3 += partial3;
    }
    float result0 = lane_value(total0, 0, CONTROL);
    float result1 = lane_value(total1, 0, CONTROL);
    float result2 = lane_value(total2, 0, CONTROL);
    float result3 = lane_value(total3, 0, CONTROL);
    #pragma unroll
    for (unsigned i = 1; i < LANES; ++i) {
        result0 += lane_value(total0, i, CONTROL);
        result1 += lane_value(total1, i, CONTROL);
        result2 += lane_value(total2, i, CONTROL);
        result3 += lane_value(total3, i, CONTROL);
    }
    if (lane == 0 && col < s.columns) {
        store_bf16(y, col, result0, status);
        store_bf16(y, s.output_stride + col, result1, status);
        store_bf16(y, 2 * s.output_stride + col, result2, status);
        store_bf16(y, 3 * s.output_stride + col, result3, status);
    }
}

// Inner-major B4 input view: X[inner, row]. Arithmetic/reduction order is
// identical to lane_strided_batch4_fixed; each inner position contributes one
// aligned 8-byte load containing the four independent BF16 row values.
template <unsigned TERMS>
__device__ __forceinline__ void lane_strided_batch4_inner_major_fixed_terms(
    const unsigned short* w, const unsigned short* x, unsigned short* y,
    unsigned* status, GemmShape s) {
    constexpr unsigned LANES = 16, ITEMS = TERMS / LANES;
    constexpr unsigned CONTROL = ((32 - LANES) << 8) | 31;
    const unsigned lane = threadIdx.x & (LANES - 1);
    const unsigned long long col = (unsigned long long)blockIdx.x * (128 / LANES)
        + (threadIdx.x / LANES);
    float total0 = 0, total1 = 0, total2 = 0, total3 = 0;
    for (unsigned long long start = 0; start < s.inner; start += TERMS) {
        float partial0 = 0, partial1 = 0, partial2 = 0, partial3 = 0;
        #pragma unroll
        for (unsigned item = 0; item < ITEMS; ++item) {
            const unsigned long long k = start + lane + item * LANES;
            if (col < s.columns && k < s.inner) {
                const float weight = widen_bf16(w[col * s.inner + k]);
                const uint2 packed = *reinterpret_cast<const uint2*>(x + k * 4);
                const unsigned short value0 = static_cast<unsigned short>(packed.x & 0xffffu);
                const unsigned short value1 = static_cast<unsigned short>(packed.x >> 16);
                const unsigned short value2 = static_cast<unsigned short>(packed.y & 0xffffu);
                const unsigned short value3 = static_cast<unsigned short>(packed.y >> 16);
                partial0 = add_product(partial0, weight, widen_bf16(value0));
                partial1 = add_product(partial1, weight, widen_bf16(value1));
                partial2 = add_product(partial2, weight, widen_bf16(value2));
                partial3 = add_product(partial3, weight, widen_bf16(value3));
            }
        }
        total0 += partial0;
        total1 += partial1;
        total2 += partial2;
        total3 += partial3;
    }
    float result0 = lane_value(total0, 0, CONTROL);
    float result1 = lane_value(total1, 0, CONTROL);
    float result2 = lane_value(total2, 0, CONTROL);
    float result3 = lane_value(total3, 0, CONTROL);
    #pragma unroll
    for (unsigned i = 1; i < LANES; ++i) {
        result0 += lane_value(total0, i, CONTROL);
        result1 += lane_value(total1, i, CONTROL);
        result2 += lane_value(total2, i, CONTROL);
        result3 += lane_value(total3, i, CONTROL);
    }
    if (lane == 0 && col < s.columns) {
        store_bf16(y, col, result0, status);
        store_bf16(y, s.output_stride + col, result1, status);
        store_bf16(y, 2 * s.output_stride + col, result2, status);
        store_bf16(y, 3 * s.output_stride + col, result3, status);
    }
}

__device__ __forceinline__ void lane_strided_batch4_inner_major_fixed(
    const unsigned short* w, const unsigned short* x, unsigned short* y,
    unsigned* status, GemmShape s) {
    lane_strided_batch4_inner_major_fixed_terms<512>(w, x, y, status, s);
}

__device__ __forceinline__ void lane_strided_batch8_fixed(
    const unsigned short* w, const unsigned short* x, unsigned short* y,
    unsigned* status, GemmShape s) {
    constexpr unsigned LANES = 16, TERMS = 512, ITEMS = TERMS / LANES;
    constexpr unsigned CONTROL = ((32 - LANES) << 8) | 31;
    const unsigned lane = threadIdx.x & (LANES - 1);
    const unsigned long long col = (unsigned long long)blockIdx.x * (128 / LANES)
        + (threadIdx.x / LANES);
    float total[8] = {};
    for (unsigned long long start = 0; start < s.inner; start += TERMS) {
        float partial[8] = {};
        #pragma unroll
        for (unsigned item = 0; item < ITEMS; ++item) {
            const unsigned long long k = start + lane + item * LANES;
            if (col < s.columns && k < s.inner) {
                const float weight = widen_bf16(w[col * s.inner + k]);
                #pragma unroll
                for (unsigned row = 0; row < 8; ++row) {
                    partial[row] = add_product(
                        partial[row], weight, widen_bf16(x[row * s.inner + k]));
                }
            }
        }
        #pragma unroll
        for (unsigned row = 0; row < 8; ++row) total[row] += partial[row];
    }
    float result[8];
    #pragma unroll
    for (unsigned row = 0; row < 8; ++row) result[row] = lane_value(total[row], 0, CONTROL);
    #pragma unroll
    for (unsigned i = 1; i < LANES; ++i) {
        #pragma unroll
        for (unsigned row = 0; row < 8; ++row) result[row] += lane_value(total[row], i, CONTROL);
    }
    if (lane == 0 && col < s.columns) {
        #pragma unroll
        for (unsigned row = 0; row < 8; ++row) {
            store_bf16(y, row * s.output_stride + col, result[row], status);
        }
    }
}

// Inner-major B8 input view: X[inner, row]. The reduction arithmetic is
// identical to lane_strided_batch8_fixed; only the eight independent BF16 row
// loads for one inner position use one aligned 16-byte load.
template <unsigned TERMS>
__device__ __forceinline__ void lane_strided_batch8_inner_major_fixed_terms(
    const unsigned short* w, const unsigned short* x, unsigned short* y,
    unsigned* status, GemmShape s) {
    constexpr unsigned LANES = 16, ITEMS = TERMS / LANES;
    constexpr unsigned CONTROL = ((32 - LANES) << 8) | 31;
    const unsigned lane = threadIdx.x & (LANES - 1);
    const unsigned long long col = (unsigned long long)blockIdx.x * (128 / LANES)
        + (threadIdx.x / LANES);
    float total[8] = {};
    for (unsigned long long start = 0; start < s.inner; start += TERMS) {
        float partial[8] = {};
        #pragma unroll
        for (unsigned item = 0; item < ITEMS; ++item) {
            const unsigned long long k = start + lane + item * LANES;
            if (col < s.columns && k < s.inner) {
                const float weight = widen_bf16(w[col * s.inner + k]);
                const uint4 packed = *reinterpret_cast<const uint4*>(x + k * 8);
                const unsigned words[4] = {packed.x, packed.y, packed.z, packed.w};
                #pragma unroll
                for (unsigned row = 0; row < 8; ++row) {
                    const unsigned word = words[row >> 1];
                    const unsigned short value = static_cast<unsigned short>(
                        row & 1 ? word >> 16 : word & 0xffffu);
                    partial[row] = add_product(partial[row], weight, widen_bf16(value));
                }
            }
        }
        #pragma unroll
        for (unsigned row = 0; row < 8; ++row) total[row] += partial[row];
    }
    float result[8];
    #pragma unroll
    for (unsigned row = 0; row < 8; ++row) result[row] = lane_value(total[row], 0, CONTROL);
    #pragma unroll
    for (unsigned i = 1; i < LANES; ++i) {
        #pragma unroll
        for (unsigned row = 0; row < 8; ++row) result[row] += lane_value(total[row], i, CONTROL);
    }
    if (lane == 0 && col < s.columns) {
        #pragma unroll
        for (unsigned row = 0; row < 8; ++row) {
            store_bf16(y, row * s.output_stride + col, result[row], status);
        }
    }
}

__device__ __forceinline__ void lane_strided_batch8_inner_major_fixed(
    const unsigned short* w, const unsigned short* x, unsigned short* y,
    unsigned* status, GemmShape s) {
    lane_strided_batch8_inner_major_fixed_terms<512>(w, x, y, status, s);
}

// Exact B8 inner-major LaneStrided<16,512> head arithmetic at the accepted
// one-column-per-lane-group CTA geometry. The eight columns already computed by
// one CTA are reduced to one [token,bits,flags] record per row.
template <unsigned TERMS>
__device__ __forceinline__ void lane_strided_batch8_inner_major_greedy_partials_fixed_terms(
    const unsigned short* w, const unsigned short* x, unsigned* partials,
    unsigned* status, GemmShape s) {
    constexpr unsigned LANES = 16, ITEMS = TERMS / LANES, GROUPS = 128 / LANES;
    constexpr unsigned CONTROL = ((32 - LANES) << 8) | 31;
    __shared__ unsigned record_id[GROUPS * 8];
    __shared__ unsigned record_bits[GROUPS * 8];
    __shared__ unsigned record_flags[GROUPS * 8];

    const unsigned lane = threadIdx.x & (LANES - 1);
    const unsigned group = threadIdx.x / LANES;
    const unsigned long long record = blockIdx.x;
    const unsigned long long col = record * GROUPS + group;

    float total[8] = {};
    for (unsigned long long start = 0; start < s.inner; start += TERMS) {
        float partial[8] = {};
        #pragma unroll
        for (unsigned item = 0; item < ITEMS; ++item) {
            const unsigned long long k = start + lane + item * LANES;
            if (col < s.columns && k < s.inner) {
                const float weight = widen_bf16(w[col * s.inner + k]);
                const uint4 packed = *reinterpret_cast<const uint4*>(x + k * 8);
                const unsigned words[4] = {packed.x, packed.y, packed.z, packed.w};
                #pragma unroll
                for (unsigned row = 0; row < 8; ++row) {
                    const unsigned word = words[row >> 1];
                    const unsigned short value = static_cast<unsigned short>(
                        row & 1 ? word >> 16 : word & 0xffffu);
                    partial[row] = add_product(partial[row], weight, widen_bf16(value));
                }
            }
        }
        #pragma unroll
        for (unsigned row = 0; row < 8; ++row) total[row] += partial[row];
    }
    float result[8];
    #pragma unroll
    for (unsigned row = 0; row < 8; ++row) result[row] = lane_value(total[row], 0, CONTROL);
    #pragma unroll
    for (unsigned i = 1; i < LANES; ++i) {
        #pragma unroll
        for (unsigned row = 0; row < 8; ++row)
            result[row] += lane_value(total[row], i, CONTROL);
    }

    if (lane == 0) {
        #pragma unroll
        for (unsigned row = 0; row < 8; ++row) {
            const unsigned slot = group * 8 + row;
            record_id[slot] = 0xffffffffu;
            record_bits[slot] = 0u;
            record_flags[slot] = 0u;
            if (col < s.columns) {
                const unsigned short rounded = round_bf16(result[row]);
                if ((rounded & 0x7f80u) == 0x7f80u) {
                    record_flags[slot] = 2u;
                    atomicOr(status, 2u);
                } else {
                    record_id[slot] = (unsigned)col;
                    record_bits[slot] = ((unsigned)rounded) << 16;
                }
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < 8) {
        const unsigned row = threadIdx.x;
        unsigned best_id = 0xffffffffu;
        unsigned best_bits = 0u;
        unsigned best_key = 0u;
        unsigned flags = 0u;
        bool found = false;
        #pragma unroll
        for (unsigned candidate = 0; candidate < GROUPS; ++candidate) {
            const unsigned slot = candidate * 8 + row;
            const unsigned token = record_id[slot];
            const unsigned bits = record_bits[slot];
            flags |= record_flags[slot];
            if (token != 0xffffffffu) {
                const unsigned key = numeric_sortable_key(bits);
                if (!found || key > best_key || (key == best_key && token < best_id)) {
                    found = true;
                    best_id = token;
                    best_bits = bits;
                    best_key = key;
                }
            }
        }
        if (!found) flags |= 4u;
        const unsigned long long dst =
            (unsigned long long)row * s.output_stride + record * 3u;
        partials[dst] = best_id;
        partials[dst + 1] = best_bits;
        partials[dst + 2] = flags;
        if (flags != 0u) atomicOr(status, flags);
    }
}

extern "C" __global__ __launch_bounds__(128)
void bf16_gemm_lane_strided_batch8_inner_major_greedy_partials(
    const unsigned short* w, const unsigned short* x, unsigned* partials,
    unsigned* status, GemmShape s) {
    lane_strided_batch8_inner_major_greedy_partials_fixed_terms<512>(
        w, x, partials, status, s);
}

template <unsigned TERMS>
__device__ __forceinline__ void lane_strided_single_greedy_partials_fixed_terms(
    const unsigned short* w, const unsigned short* x, unsigned* partials,
    unsigned* status, GemmShape s) {
    constexpr unsigned LANES = 16, ITEMS = TERMS / LANES, GROUPS = 128 / LANES;
    constexpr unsigned CONTROL = ((32 - LANES) << 8) | 31;
    __shared__ unsigned record_id[GROUPS];
    __shared__ unsigned record_bits[GROUPS];
    __shared__ unsigned record_flags[GROUPS];

    const unsigned lane = threadIdx.x & (LANES - 1);
    const unsigned group = threadIdx.x / LANES;
    const unsigned long long record = blockIdx.x;
    const unsigned long long col = record * GROUPS + group;

    float total = 0;
    for (unsigned long long start = 0; start < s.inner; start += TERMS) {
        float partial = 0;
        #pragma unroll
        for (unsigned item = 0; item < ITEMS; ++item) {
            const unsigned long long k = start + lane + item * LANES;
            if (col < s.columns && k < s.inner) {
                partial = add_product(partial,
                    widen_bf16(w[col * s.inner + k]), widen_bf16(x[k]));
            }
        }
        total += partial;
    }

    float result = lane_value(total, 0, CONTROL);
    #pragma unroll
    for (unsigned i = 1; i < LANES; ++i) result += lane_value(total, i, CONTROL);

    if (lane == 0) {
        record_id[group] = 0xffffffffu;
        record_bits[group] = 0u;
        record_flags[group] = 0u;
        if (col < s.columns) {
            const unsigned short rounded = round_bf16(result);
            if ((rounded & 0x7f80u) == 0x7f80u) {
                record_flags[group] = 2u;
                atomicOr(status, 2u);
            } else {
                record_id[group] = (unsigned)col;
                record_bits[group] = ((unsigned)rounded) << 16;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        unsigned best_id = 0xffffffffu;
        unsigned best_bits = 0u;
        unsigned best_key = 0u;
        unsigned flags = 0u;
        bool found = false;
        #pragma unroll
        for (unsigned candidate = 0; candidate < GROUPS; ++candidate) {
            const unsigned token = record_id[candidate];
            const unsigned bits = record_bits[candidate];
            flags |= record_flags[candidate];
            if (token != 0xffffffffu) {
                const unsigned key = numeric_sortable_key(bits);
                if (!found || key > best_key || (key == best_key && token < best_id)) {
                    found = true;
                    best_id = token;
                    best_bits = bits;
                    best_key = key;
                }
            }
        }
        if (!found) flags |= 4u;
        const unsigned long long dst = record * 3u;
        partials[dst] = best_id;
        partials[dst + 1] = best_bits;
        partials[dst + 2] = flags;
        if (flags != 0u) atomicOr(status, flags);
    }
}

extern "C" __global__ __launch_bounds__(128)
void bf16_gemm_lane_strided_single_greedy_partials(
    const unsigned short* w, const unsigned short* x, unsigned* partials,
    unsigned* status, GemmShape s) {
    lane_strided_single_greedy_partials_fixed_terms<512>(w, x, partials, status, s);
}

__device__ __forceinline__ void lane_strided_body(
    const unsigned short* w, const unsigned short* x, unsigned short* y,
    unsigned* status, GemmShape s) {
    if (s.lane_shift == 4 && s.reduction_terms == 512) {
        lane_strided_fixed<16, 512>(w, x, y, status, s);
        return;
    }
    if (s.lane_shift == 4 && s.reduction_terms == 256) {
        lane_strided_fixed<16, 256>(w, x, y, status, s);
        return;
    }
    const unsigned lanes = 1u << s.lane_shift;
    const unsigned lane = threadIdx.x & (lanes - 1);
    const unsigned control = ((32 - lanes) << 8) | 31;
    const unsigned long long col = (unsigned long long)blockIdx.x * (128 >> s.lane_shift)
        + (threadIdx.x >> s.lane_shift);
    const unsigned long long row = blockIdx.y;
    float total = 0;
    for (unsigned long long start = 0; start < s.inner; start += s.reduction_terms) {
        float partial = 0;
        const unsigned long long end = s.inner < start + s.reduction_terms
            ? s.inner : start + s.reduction_terms;
        for (unsigned long long k = start + lane; k < end; k += lanes) {
            if (col < s.columns) partial = add_product(partial,
                widen_bf16(w[col * s.inner + k]), widen_bf16(x[row * s.inner + k]));
        }
        total += partial;
    }
    float result = lane_value(total, 0, control);
    for (unsigned i = 1; i < lanes; ++i) result += lane_value(total, i, control);
    if (lane == 0 && col < s.columns) store_bf16(y, row * s.output_stride + col, result, status);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided(
    const unsigned short* w, const unsigned short* x, unsigned short* y, GemmShape s) {
    lane_strided_body(w, x, y, nullptr, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_certified(
    const unsigned short* w, const unsigned short* x, unsigned short* y, unsigned* status, GemmShape s) {
    lane_strided_body(w, x, y, status, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch2_inner_major(
    const unsigned short* w, const unsigned short* x, unsigned short* y, GemmShape s) {
    lane_strided_batch2_inner_major_fixed(w, x, y, nullptr, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch2_inner_major_certified(
    const unsigned short* w, const unsigned short* x, unsigned short* y, unsigned* status, GemmShape s) {
    lane_strided_batch2_inner_major_fixed(w, x, y, status, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch2_inner_major_terms256(
    const unsigned short* w, const unsigned short* x, unsigned short* y, GemmShape s) {
    lane_strided_batch2_inner_major_fixed_terms<256>(w, x, y, nullptr, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch2_inner_major_terms256_certified(
    const unsigned short* w, const unsigned short* x, unsigned short* y, unsigned* status, GemmShape s) {
    lane_strided_batch2_inner_major_fixed_terms<256>(w, x, y, status, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch4(
    const unsigned short* w, const unsigned short* x, unsigned short* y, GemmShape s) {
    lane_strided_batch4_fixed(w, x, y, nullptr, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch4_certified(
    const unsigned short* w, const unsigned short* x, unsigned short* y, unsigned* status, GemmShape s) {
    lane_strided_batch4_fixed(w, x, y, status, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch4_inner_major(
    const unsigned short* w, const unsigned short* x, unsigned short* y, GemmShape s) {
    lane_strided_batch4_inner_major_fixed(w, x, y, nullptr, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch4_inner_major_certified(
    const unsigned short* w, const unsigned short* x, unsigned short* y, unsigned* status, GemmShape s) {
    lane_strided_batch4_inner_major_fixed(w, x, y, status, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch4_inner_major_terms256(
    const unsigned short* w, const unsigned short* x, unsigned short* y, GemmShape s) {
    lane_strided_batch4_inner_major_fixed_terms<256>(w, x, y, nullptr, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch4_inner_major_terms256_certified(
    const unsigned short* w, const unsigned short* x, unsigned short* y, unsigned* status, GemmShape s) {
    lane_strided_batch4_inner_major_fixed_terms<256>(w, x, y, status, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch8(
    const unsigned short* w, const unsigned short* x, unsigned short* y, GemmShape s) {
    lane_strided_batch8_fixed(w, x, y, nullptr, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch8_certified(
    const unsigned short* w, const unsigned short* x, unsigned short* y, unsigned* status, GemmShape s) {
    lane_strided_batch8_fixed(w, x, y, status, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch8_inner_major(
    const unsigned short* w, const unsigned short* x, unsigned short* y, GemmShape s) {
    lane_strided_batch8_inner_major_fixed(w, x, y, nullptr, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch8_inner_major_certified(
    const unsigned short* w, const unsigned short* x, unsigned short* y, unsigned* status, GemmShape s) {
    lane_strided_batch8_inner_major_fixed(w, x, y, status, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch8_inner_major_terms256(
    const unsigned short* w, const unsigned short* x, unsigned short* y, GemmShape s) {
    lane_strided_batch8_inner_major_fixed_terms<256>(w, x, y, nullptr, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_strided_batch8_inner_major_terms256_certified(
    const unsigned short* w, const unsigned short* x, unsigned short* y, unsigned* status, GemmShape s) {
    lane_strided_batch8_inner_major_fixed_terms<256>(w, x, y, status, s);
}
