# Q2 CPU operators

- Q2_0 × Q8_0: two activation groups, alternating block accumulators.
- Q2_K × Q8_K: paired minima enter the same eight lanes before products.
- TQ2_0 × Q8_K: unsigned products then signed activation-sum correction.
- IQ2_XXS/XS/S × Q8_K: odd multipliers, final factor 1/8.

[Portable](../../quantization.rs) and [AVX2/FMA/F16C](../avx2.rs)
read packed weights; model qualification remains source-specific.

Source layout: [Q2 codec](../../../../../zerogravity-artifacts/src/codecs/q2/README.md).
Required acceptance: [format matrix and qualification](../../../../../../.agents/plans/pipeline-composition/FORMATS.md).
