#include <hip/hip_runtime.h>

// Same bit packing and sticky invalid-input bit as bf16_projection::pack.
// Pointer arguments are this flight's resolved views, not host metadata.
extern "C" __global__ __launch_bounds__(32)
void zg_pack_projection_pair(const unsigned* input, unsigned* packed, unsigned* status,
                             const void* w0, const void* w1, void* y0, void* y1,
                             const void** tables, const unsigned long long* info) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        tables[0] = w0; tables[1] = w1;
        tables[2] = packed; tables[3] = packed;
        tables[4] = y0; tables[5] = y1;
    }
    if (i < info[0]) {
        const unsigned a = input[2 * i], b = input[2 * i + 1];
        if (((a | b) & 0xffffu) || (a & 0x7f800000u) == 0x7f800000u ||
                                   (b & 0x7f800000u) == 0x7f800000u)
            atomicOr(status, 1u);
        packed[i] = (a >> 16) | (b & 0xffff0000u);
    }
}
