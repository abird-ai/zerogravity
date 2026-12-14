// Positive FP32 denominator (at least epsilon), or a rejected nonfinite row.
// Source rounds sqrt first, then the separately rounded reciprocal.
__device__ __forceinline__ float inverse(float den) {
    const float root = static_cast<float>(sqrt(static_cast<double>(den)));
    float q = static_cast<float>(1.0 / static_cast<double>(root));
    unsigned b = __float_as_uint(q);
    if (b > 1u && b < 0x7f7ffffeu) {
        const double r = static_cast<double>(root);
        double best = fabs(1.0 - r * static_cast<double>(q));
        float lo = __uint_as_float(b-1), hi = __uint_as_float(b+1);
        double e = fabs(1.0 - r * static_cast<double>(lo));
        if (e < best || (e == best && ((b-1)&1u)==0)) { q=lo; best=e; }
        e = fabs(1.0 - r * static_cast<double>(hi));
        if (e < best || (e == best && ((b+1)&1u)==0)) q=hi;
    }
    return q;
}
