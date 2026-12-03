extern "C" __global__ __launch_bounds__(128) void bf16_gemm_ordered_rows64_k64_ldmatrix(
    const unsigned short* w, const unsigned short* x, unsigned short* y, GemmShape s) {
    __shared__ __align__(16) unsigned short shared[2 * (64 + 64) * 72];
    gemm_ordered_k64_body<64, true>(w, x, y, nullptr, s, shared);
}
extern "C" __global__ __launch_bounds__(128) void bf16_gemm_ordered_rows64_k64_ldmatrix_certified(
    const unsigned short* w, const unsigned short* x, unsigned short* y, unsigned* status, GemmShape s) {
    __shared__ __align__(16) unsigned short shared[2 * (64 + 64) * 72];
    gemm_ordered_k64_body<64, true>(w, x, y, status, s, shared);
}
