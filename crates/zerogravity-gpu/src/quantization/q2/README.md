# Q2 GPU operators

[Q2_0 × Q8_0](../grouped_q8.rs): two activation groups per 64 codes,
alternating even/odd blocks between independent accumulators.

[Q2_K × signed Q8_K](../low_k.rs): 84-byte blocks. Each pair of
16-code minimum corrections enters its lane before the product FMA.

[TQ2_0 × signed Q8_K](../../hip/packed_rows.hip): two 32-byte stripes
with four two-bit planes each. Subtract adjacent activation sums before scaling.

## TODO

- [ ] CUDA: implement missing exact variants or qualify the existing shared
  body with actual compiler/ABI/source/profile/geometry and device capability.
- [x] Linux HIP gfx1151: [mixed Q2_K diagnostic](../../../../../.agents/plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#mixed-q2_k-and-q3_k).
- [x] Linux HIP gfx1151: [Q2_0 diagnostic](../../../../../.agents/plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#q1_0-and-q2_0).
  Both cover resident single-row projections only. Other variants and devices
  need separate qualification; retain the gfx90c hold.
- [x] Linux HIP gfx1151: [TQ2_0 tiled prefill and vector decode](../../../../../.agents/plans/model-execution/evidence/ROCM_GGUF_TERNARY_2026-12-14.md).
- [x] Linux HIP gfx1151: [IQ2_XXS, IQ2_XS and IQ2_S tiled prefill and vector decode](../../../../../.agents/plans/model-execution/evidence/ROCM_GGUF_GRIDS_2026-12-14.md).
  Even-parity or explicit signs; apply the eighth factor after reduction.
- [ ] Vulkan: implement missing exact variants or qualify the existing shared
  body independently, including shader arithmetic and binding/grid limits.
- [ ] For each selected path, test authentic source bytes, adversarial codec
  cases, complete output, state/SSA joins, cancellation, completion/fencing,
  resource accounting, quarantine and healthy retirement.
- [ ] Qualify full-model accuracy/state separately; operator source or a folder
  is not a serving capability. Reuse applicable unchanged evidence explicitly.

Source layout: [Q2 codec](../../../../zerogravity-artifacts/src/codecs/q2/README.md).
Required acceptance: [format matrix and qualification](../../../../../.agents/plans/pipeline-composition/FORMATS.md).
