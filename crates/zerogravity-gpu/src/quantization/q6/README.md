# Q6 GPU operators

Existing shared kernel owners:

- `Q6_K`: [q6_k.rs](../q6_k.rs)

Q6_K uses signed dynamic Q8_K activations and its existing eight-lane
integer/scale accumulation. Do not replace it with a dequantized F32 dot.

## TODO

- [ ] CUDA: implement missing exact variants or qualify the existing shared
  body with actual compiler/ABI/source/profile/geometry and device capability.
- [x] Linux HIP gfx1151: [Qwen3.5 0.8B Q4_K_M](../../../../../.agents/plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md),
  including the Q6_K embedding/tied head, FFN down and V projections.
  Other devices need separate checks; retain the gfx90c hold.
- [ ] Vulkan: implement missing exact variants or qualify the existing shared
  body independently, including shader arithmetic and binding/grid limits.
- [ ] For each selected path, test authentic source bytes, adversarial codec
  cases, complete output, state/SSA joins, cancellation, completion/fencing,
  resource accounting, quarantine and healthy retirement.
- [ ] Qualify full-model accuracy/state separately; operator source or a folder
  is not a serving capability. Reuse applicable unchanged evidence explicitly.

Source layout: [Q6 codec](../../../../zerogravity-artifacts/src/codecs/q6/README.md).
Required acceptance: [format matrix and qualification](../../../../../.agents/plans/pipeline-composition/FORMATS.md).
