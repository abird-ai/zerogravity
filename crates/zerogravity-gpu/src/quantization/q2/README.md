# Q2 GPU operators

[Q2_K × signed Q8_K](../low_k.rs): 84-byte blocks. Each pair of
16-code minimum corrections enters its lane before the product FMA.

## TODO

- [ ] CUDA: implement missing exact variants or qualify the existing shared
  body with actual compiler/ABI/source/profile/geometry and device capability.
- [x] Linux HIP gfx1151: [mixed Q2_K diagnostic](../../../../../.agents/plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#mixed-q2_k-and-q3_k).
  Resident single-row Q2_K projections only. Other variants and devices
  need separate qualification; retain the gfx90c hold.
- [ ] Vulkan: implement missing exact variants or qualify the existing shared
  body independently, including shader arithmetic and binding/grid limits.
- [ ] For each selected path, test authentic source bytes, adversarial codec
  cases, complete output, state/SSA joins, cancellation, completion/fencing,
  resource accounting, quarantine and healthy retirement.
- [ ] Qualify full-model accuracy/state separately; operator source or a folder
  is not a serving capability. Reuse applicable unchanged evidence explicitly.

Source layout: [Q2 codec](../../../../zerogravity-artifacts/src/codecs/q2/README.md).
Required acceptance: [format matrix and qualification](../../../../../.agents/plans/pipeline-composition/FORMATS.md).
