# Q4 GPU operators

Existing shared kernel owners:

- `Q4_0`: [q4_0.rs](../q4_0.rs)
- `Q4_1`: [q4_1.rs](../q4_1.rs)
- `Q4_K` and `Q5_K`: [affine_k.rs](../affine_k.rs) × signed Q8_K.
  Eight product lanes; Q4_K reduces four minimum lanes after all
  blocks. Q5_K combines integer corrections before each block FMA.
- [IQ4_NL and IQ4_XS](../iq4.rs): shared nonlinear lookup, four rows
  per wave32. NL pairs Q8_0 blocks before adding an odd tail; XS
  reconstructs signed six-bit subscales for Q8_K.

Q4_0 × dynamic Q8_0 and Q4_1 × dynamic Q8_1 are distinct operations.
Q4_K scalar decoding cannot select either kernel. Preserve the Q4_0
complete-eight-row eligibility and the Q4_1 zero-point contribution.

## TODO

- [ ] CUDA: implement missing exact variants or qualify the existing shared
  body with actual compiler/ABI/source/profile/geometry and device capability.
- [x] HIP gfx1151: [Qwen3.5 0.8B mixed Q4_0 serving](../../../../../.agents/plans/model-execution/evidence/ROCM_RESIDENT_GGUF_2026-12-14.md).
  Fused activation preparation; other devices need separate checks.
- [x] Linux HIP gfx1151: [Q4_K_M serving](../../../../../.agents/plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md).
  [Matrix prefill and vector decode](../../../../../.agents/plans/model-execution/evidence/ROCM_GGUF_MATRIX_2026-12-14.md), not affine K embeddings or request batches.
- [x] Linux HIP gfx1151: [IQ4_NL and IQ4_XS](../../../../../.agents/plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#iq4_nl-and-iq4_xs).
  Resident single-row projections, not embeddings or native batches.
- [x] Linux HIP gfx1151: [MXFP4 tiled prefill and vector decode](../../../../../.agents/plans/model-execution/evidence/ROCM_GGUF_GRIDS_2026-12-14.md).
  E8M0 and E2M1 with paired Q8_0 blocks and a separate odd tail.
- [ ] Vulkan: implement missing exact variants or qualify the existing shared
  body independently, including shader arithmetic and binding/grid limits.
- [ ] For each selected path, test authentic source bytes, adversarial codec
  cases, complete output, state/SSA joins, cancellation, completion/fencing,
  resource accounting, quarantine and healthy retirement.
- [ ] Qualify full-model accuracy/state separately; operator source or a folder
  is not a serving capability. Reuse applicable unchanged evidence explicitly.

Source layout: [Q4 codec](../../../../zerogravity-artifacts/src/codecs/q4/README.md).
Required acceptance: [format matrix and qualification](../../../../../.agents/plans/pipeline-composition/FORMATS.md).
