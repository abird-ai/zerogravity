// One lane owns the complete source dot. Only independent outputs run in parallel.
extern "C" __global__ __launch_bounds__(128)
void zg_half_rows(const unsigned short* __restrict__ weights,
                  const float* __restrict__ activations, float* __restrict__ output,
                  const unsigned long long* info) {
    const unsigned columns = info[0], rows = info[1];
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const unsigned input = blockIdx.y;
    weights += row * columns;
    activations += input * columns;
    float sum = __uint_as_float(unsigned(info[2]));
    #pragma unroll 8
    for (unsigned col = 0; col < columns; ++col) {
        const unsigned short bits = weights[col];
        const float weight = ZG_BF16 ? __uint_as_float(unsigned(bits) << 16)
                                     : float(__builtin_bit_cast(_Float16, bits));
        sum = ordered_add(sum, ordered_mul(weight, activations[col]));
    }
    output[input * rows + row] = sum;
}
