# Q3 CPU operators

- Q3_K × Q8_K: signed subscales and high-bit correction before widening.
- IQ3_XXS/S × Q8_K: odd multipliers, final factor 1/4 vs 1.

[Portable](../../quantization.rs) and [AVX2/FMA/F16C](../avx2.rs)
read packed weights; model qualification remains source-specific.

Source layout: [Q3 codec](../../../../../zerogravity-artifacts/src/codecs/q3/README.md).
Required acceptance: [format matrix and qualification](../../../../../../.agents/plans/pipeline-composition/FORMATS.md).
