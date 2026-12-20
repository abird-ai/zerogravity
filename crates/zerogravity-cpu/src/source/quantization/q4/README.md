# Q4 CPU operators

Current owner: [source.rs](../../../source.rs).

Q4_0 and Q4_1 source GEMV bodies exist. Q4_0 also has the distinct
8-row repack schedule. Q4_K and Q5_K use signed dynamic Q8_K;
Q4_K accumulates four minimum lanes, Q5_K one correction per block.
IQ4_NL and MXFP4 share paired Q8_0 accumulation and an odd tail,
not levels or scale encoding. IQ4_XS uses Q8_K. Q5_0/Q5_1 add
a high plane to the Q8_0/Q8_1 schedules respectively. Direct GGML
prefill [stripes eight Q4_0/Q4_1/Q5_0/Q5_1 inputs](../avx2/small.rs).
Keep the affine correction separate from the eight dot lanes.
The dequantized F32 diagnostic remains separate.
[GGML comparison](../../../../../../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md).

## TODO

- [ ] Qualify the exact variant, input coding, reduction/cast schedule and
  supported geometry against independent source-reference operators.
- [ ] Preserve bounded workspace, source-owner joins, cancellation and finite
  results if moving the existing arithmetic into this family directory.
- [x] [Q4_K and Q5_K × Q8_K CPU rows vs GGML Haswell](../../../../../../.agents/plans/model-execution/evidence/CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md).
- [ ] Qualify complete models separately; no bit-width-wide support claim.

Source layout: [Q4 codec](../../../../../zerogravity-artifacts/src/codecs/q4/README.md).
Required acceptance: [format matrix and qualification](../../../../../../.agents/plans/pipeline-composition/FORMATS.md).
