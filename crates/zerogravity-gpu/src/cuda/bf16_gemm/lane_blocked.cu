__device__ __forceinline__ void lane_blocked_body(
    const unsigned short* w, const unsigned short* x, unsigned short* y,
    unsigned* status, GemmShape s) {
    const unsigned lanes = 1u << s.lane_shift;
    const unsigned lane = threadIdx.x & (lanes - 1);
    const unsigned control = ((32 - lanes) << 8) | 31;
    const unsigned long long col = (unsigned long long)blockIdx.x * (128 >> s.lane_shift)
        + (threadIdx.x >> s.lane_shift);
    const unsigned long long row = blockIdx.y;
    float total = 0;
    const unsigned long long step = s.reduction_terms * lanes;
    for (unsigned long long start = 0; start < s.inner; start += step) {
        const unsigned long long first = start + lane * s.reduction_terms;
        const unsigned long long end = s.inner < first + s.reduction_terms
            ? s.inner : first + s.reduction_terms;
        for (unsigned long long k = first; k < end; ++k) {
            if (col < s.columns) total = add_product(total,
                widen_bf16(w[col * s.inner + k]), widen_bf16(x[row * s.inner + k]));
        }
    }
    for (unsigned delta = lanes >> 1; delta; delta >>= 1) {
        const float other = lane_down(total, delta, control);
        if (lane < delta) total += other;
    }
    if (lane == 0 && col < s.columns) store_bf16(y, row * s.output_stride + col, total, status);
}

// Independent physical rows with the exact B1 LaneBlocked<32,32> arithmetic.
// Weight loads are shared across rows; every row retains the original per-lane
// contiguous accumulation order and the same warp reduction tree.
template <unsigned ROWS>
__device__ __forceinline__ void lane_blocked_rows_fixed(
    const unsigned short* w, const unsigned short* x, unsigned short* y,
    unsigned* status, GemmShape s) {
    constexpr unsigned LANES = 32, TERMS = 32, CONTROL = 31;
    const unsigned lane = threadIdx.x & (LANES - 1);
    const unsigned long long col = (unsigned long long)blockIdx.x * (128 / LANES)
        + (threadIdx.x / LANES);
    float total[ROWS] = {};
    constexpr unsigned long long STEP = LANES * TERMS;
    for (unsigned long long start = 0; start < s.inner; start += STEP) {
        const unsigned long long first = start + lane * TERMS;
        const unsigned long long end = s.inner < first + TERMS ? s.inner : first + TERMS;
        for (unsigned long long k = first; k < end; ++k) {
            if (col < s.columns) {
                const float weight = widen_bf16(w[col * s.inner + k]);
                #pragma unroll
                for (unsigned row = 0; row < ROWS; ++row) {
                    total[row] = add_product(
                        total[row], weight, widen_bf16(x[row * s.inner + k]));
                }
            }
        }
    }
    for (unsigned delta = LANES >> 1; delta; delta >>= 1) {
        #pragma unroll
        for (unsigned row = 0; row < ROWS; ++row) {
            const float other = lane_down(total[row], delta, CONTROL);
            if (lane < delta) total[row] += other;
        }
    }
    if (lane == 0 && col < s.columns) {
        #pragma unroll
        for (unsigned row = 0; row < ROWS; ++row) {
            store_bf16(y, row * s.output_stride + col, total[row], status);
        }
    }
}

#define ZG_LANE_BLOCKED_ROWS_ENTRY(ROWS) \
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_blocked_batch##ROWS( \
    const unsigned short* w, const unsigned short* x, unsigned short* y, GemmShape s) { \
    lane_blocked_rows_fixed<ROWS>(w, x, y, nullptr, s); \
} \
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_blocked_batch##ROWS##_certified( \
    const unsigned short* w, const unsigned short* x, unsigned short* y, unsigned* status, GemmShape s) { \
    lane_blocked_rows_fixed<ROWS>(w, x, y, status, s); \
}

ZG_LANE_BLOCKED_ROWS_ENTRY(2)
ZG_LANE_BLOCKED_ROWS_ENTRY(4)
ZG_LANE_BLOCKED_ROWS_ENTRY(8)
#undef ZG_LANE_BLOCKED_ROWS_ENTRY

extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_blocked(
    const unsigned short* w, const unsigned short* x, unsigned short* y, GemmShape s) {
    lane_blocked_body(w, x, y, nullptr, s);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_lane_blocked_certified(
    const unsigned short* w, const unsigned short* x, unsigned short* y, unsigned* status, GemmShape s) {
    lane_blocked_body(w, x, y, status, s);
}
