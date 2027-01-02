using HalfRun = unsigned short __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float half_weight(unsigned short bits) {
    return ZG_BF16 ? __uint_as_float(unsigned(bits) << 16)
                   : float(__builtin_bit_cast(_Float16, bits));
}

// Eight source columns per lane, in a 32-channel band. The prepared
// binding and every relative band/run offset are 16-byte aligned.
__device__ __forceinline__ HalfRun half_run(const unsigned short* weights,
    unsigned columns, unsigned row, unsigned col) {
    const unsigned offset = (row & ~31u)*columns + col*32 + (row%32)*8;
    HalfRun run;
    __builtin_memcpy(&run, __builtin_assume_aligned(weights+offset,16), sizeof(run));
    return run;
}

// Reuse both operands across a rectangle of independent source sums. A lane
// owns every column of each of its dots; never split or reassociate K.
extern "C" __global__ __launch_bounds__(ZG_THREADS)
void zg_half_rows(const unsigned short* __restrict__ weights,
                  const float* __restrict__ activations, float* __restrict__ output,
                  const unsigned long long* info) {
    constexpr unsigned batch = ZG_BATCH, height = ZG_HEIGHT;
    constexpr bool panel = batch == 32;
    constexpr unsigned waves = ZG_THREADS / 32;
    constexpr unsigned lanes = panel ? 16 : ZG_THREADS, groups = ZG_THREADS / lanes;
    constexpr unsigned m = height / lanes, n = batch / groups;
    const unsigned columns = info[0], rows = info[1], inputs = info[3];
    const unsigned tid = threadIdx.x, lane = tid % 32;
    // Schedule adjacent input panels against the same weight tile.
    const unsigned base = (panel ? blockIdx.y : blockIdx.x) * height;
    const unsigned input = (panel ? blockIdx.x : blockIdx.y) * batch;
    const unsigned start = ZG_INDEXED ? unsigned(info[4 + input]) : 0u;
    if constexpr (ZG_BANDED && batch == 1) {
        const unsigned row = base + lane;
        float sum = __uint_as_float(unsigned(info[2]));
        #pragma unroll 4
        for (unsigned col = 0; col < columns; col += 8) {
            const HalfRun run = half_run(weights, columns, start+row, col);
            #pragma unroll
            for (unsigned k = 0; k < 8; ++k) {
                const float v = activations[input*columns + col+k];
                sum = ordered_add(sum, ordered_mul(half_weight(run[k]), v));
            }
        }
        output[input*rows + row] = sum;
        return;
    }
    __shared__ float tile[height][33];
    __shared__ float x[batch][32];
    float sums[m][n];
    #pragma unroll
    for (unsigned a = 0; a < m; ++a)
        #pragma unroll
        for (unsigned b = 0; b < n; ++b) sums[a][b] = __uint_as_float(unsigned(info[2]));
    for (unsigned col = 0; col < columns; col += 32) {
        const unsigned index = col + lane;
        if constexpr (ZG_BANDED) {
            const unsigned first = (tid / 32)*8;
            #pragma unroll
            for (unsigned i = lane; i < height; i += 32) {
                HalfRun run = {};
                if (base+i < rows) run = half_run(weights, columns, start+base+i, col+first);
                #pragma unroll
                for (unsigned k = 0; k < 8; ++k) tile[i][first+k] = half_weight(run[k]);
            }
        } else {
            #pragma unroll 4
            for (unsigned i = tid / 32; i < height; i += waves) {
                unsigned short bits = 0;
                if (base + i < rows && index < columns)
                    bits = weights[(start + base + i) * columns + index];
                tile[i][lane] = half_weight(bits);
            }
        }
        for (unsigned b = tid / 32; b < batch; b += waves)
            x[b][lane] = input + b < inputs && index < columns
                ? activations[(input + b) * columns + index] : 0.0f;
        __syncthreads();
        // Panels require full K tiles. Never add padding to a negative zero sum.
        const unsigned count = !panel && columns - col < 32 ? columns - col : 32;
        #pragma unroll 4
        for (unsigned k = 0; k < count; ++k) {
            #pragma unroll
            for (unsigned a = 0; a < m; ++a) {
                const float w = tile[tid % lanes + a * lanes][k];
                #pragma unroll
                for (unsigned b = 0; b < n; ++b) {
                    const float v = x[tid / lanes + b * groups][k];
                    sums[a][b] = ordered_add(sums[a][b], ordered_mul(w, v));
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned a = 0; a < m; ++a) {
        const unsigned row = base + tid % lanes + a * lanes;
        #pragma unroll
        for (unsigned b = 0; b < n; ++b) {
            const unsigned token = input + tid / lanes + b * groups;
            if (row < rows && token < inputs) output[token * rows + row] = sums[a][b];
        }
    }
}
