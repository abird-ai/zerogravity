# Q1 CPU operators

- Q1_0 × Q8_0: combine four activation groups before applying the
  weight scale.
- TQ1_0 × Q8_K: trits with signed activation-sum correction.
- IQ1_S/M × Q8_K: separate shift correction per block vs per lane.

[Portable](../../quantization.rs) and [AVX2/FMA/F16C](../avx2.rs)
read packed weights; model qualification remains source-specific.

Source layout: [Q1 codec](../../../../../zerogravity-artifacts/src/codecs/q1/README.md).
Required acceptance: [format matrix and qualification](../../../../../../.agents/plans/pipeline-composition/FORMATS.md).
