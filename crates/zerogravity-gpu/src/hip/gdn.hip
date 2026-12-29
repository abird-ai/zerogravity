// Ordered cached recurrence; arithmetic is supplied by ordered.hip.
constexpr unsigned columns = ZG_COLUMNS;
constexpr unsigned threads = columns * 8;
constexpr unsigned tiles = 128 / columns;

// A workgroup owns one column tile, eight ordered 16-key subtotals.
// No storage aliasing or changes to the canonical key-major state layout.
extern "C" __global__ __launch_bounds__(threads)
void zg_gdn_cached(
    const float* prior0,
#if ZG_MEMBERS > 1
    ZG_EXTRA_PRIORS
#endif
    const float* decay, const float* key, const float* activated,
    const float* beta, const float* query, float* next0,
#if ZG_MEMBERS > 1
    ZG_EXTRA_CANDIDATES
#endif
    float* core, unsigned* status, const unsigned long long* info) {
    const unsigned member = blockIdx.y;
    const unsigned heads = info[0], prefix = info[1];
    const float* prior = prior0;
    float* next = next0;
#if ZG_MEMBERS >= 2
    // Uniform selection, outside both state loops. No pointer-array transfer.
    switch (member) {
        ZG_EXTRA_SELECT
    }
#endif
    const unsigned lane = threadIdx.x;
    const unsigned column = lane % columns;
    const unsigned head = blockIdx.x / tiles;
    const unsigned col = (blockIdx.x % tiles) * columns + column;
    const unsigned first_key = (lane / columns) * 16;
    const unsigned width = heads * 128;
    const unsigned vb = member * width + head * 128;
    const unsigned sb = (head * 128 + first_key) * 128 + col;
    const unsigned cb = member * heads + head;
    const float d = decay[cb];
    bool invalid = d < 0.0f || d > 1.0f;
    __shared__ float partials[threads], deltas[columns];
#if ZG_REGISTERS
    float decayed[16];
#else
    __shared__ float decayed[16 * threads];
#endif
    float sum = 0.0f;
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const float x = prior[sb + i * 128];
        const float v = ordered_mul(x, d);
#if ZG_REGISTERS
        decayed[i] = v;
#else
        decayed[i * threads + lane] = v;
#endif
        sum = ordered_add(sum, ordered_mul(v, key[vb + first_key + i]));
        invalid |= !finite_word(x) || !finite_word(v);
    }
    partials[lane] = sum;
    __syncthreads();
    if (lane < columns) {
        float memory = 0.0f;
        #pragma unroll
        for (unsigned g = 0; g < 8; ++g)
            memory = ordered_add(memory, partials[g * columns + column]);
        const unsigned value = member * (prefix + width) + prefix + head * 128 + col;
        const float delta = ordered_mul(ordered_add(activated[value], -memory), beta[cb]);
        deltas[column] = delta;
        invalid |= !finite_word(memory) || !finite_word(delta);
    }
    __syncthreads();
    const float delta = deltas[column];
    float query_sum = 0.0f;
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
#if ZG_REGISTERS
        const float v = decayed[i];
#else
        const float v = decayed[i * threads + lane];
#endif
        const float y = ordered_add(v, ordered_mul(key[vb + first_key + i], delta));
        next[sb + i * 128] = y;
        query_sum = ordered_add(query_sum, ordered_mul(y, query[vb + first_key + i]));
        invalid |= !finite_word(y);
    }
    partials[lane] = query_sum;
    __syncthreads();
    if (lane < columns) {
        float carry = 0.0f;
        #pragma unroll
        for (unsigned g = 0; g < 8; ++g)
            carry = ordered_add(carry, partials[g * columns + column]);
        const float y = bf16_round(carry);
        core[vb + col] = y;
        invalid |= !finite_word(y);
    }
    if (invalid) atomicOr(status, 2u);
}
