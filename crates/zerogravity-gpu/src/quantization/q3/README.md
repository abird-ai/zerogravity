# Q3 GPU operators

[Q3_K × signed Q8_K](../low_k.rs): 110-byte blocks, signed six-bit
subscales and a separate high plane. No minimum term.

## TODO

- [ ] CUDA: implement missing exact variants or qualify the existing shared
  body with actual compiler/ABI/source/profile/geometry and device capability.
- [x] Linux HIP gfx1151: [mixed Q2_K diagnostic](../../../../../.agents/plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#mixed-q2_k-and-q3_k).
  Resident single-row Q3_K projections only. Other variants and devices
  need separate qualification; retain the gfx90c hold.
- [x] Linux HIP gfx1151: [IQ3_XXS and IQ3_S tiled prefill and vector decode](../../../../../.agents/plans/model-execution/evidence/ROCM_GGUF_GRIDS_2026-12-14.md).
  XXS applies a final quarter factor; S uses explicit signs and high bits.
- [ ] Vulkan: implement missing exact variants or qualify the existing shared
  body independently, including shader arithmetic and binding/grid limits.
- [ ] For each selected path, test authentic source bytes, adversarial codec
  cases, complete output, state/SSA joins, cancellation, completion/fencing,
  resource accounting, quarantine and healthy retirement.
- [ ] Qualify full-model accuracy/state separately; operator source or a folder
  is not a serving capability. Reuse applicable unchanged evidence explicitly.

Source layout: [Q3 codec](../../../../zerogravity-artifacts/src/codecs/q3/README.md).
Required acceptance: [format matrix and qualification](../../../../../.agents/plans/pipeline-composition/FORMATS.md).
