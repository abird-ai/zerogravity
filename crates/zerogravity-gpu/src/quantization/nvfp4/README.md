# NVFP4 GPU operators

The shared codec recognizes GGUF type 40. No GPU execution.
Block preparation refuses before upload: a packed weight without its
external F32 scale is not a valid operand.

## TODO

- [ ] CUDA: implement missing exact variants or qualify the existing shared
  body with actual compiler/ABI/source/profile/geometry and device capability.
- [ ] HIP: implement missing exact variants or qualify the existing shared
  body independently; preserve the local gfx90c launch hold.
- [ ] Vulkan: implement missing exact variants or qualify the existing shared
  body independently, including shader arithmetic and binding/grid limits.
- [ ] For each selected path, test authentic source bytes, adversarial codec
  cases, complete output, state/SSA joins, cancellation, completion/fencing,
  resource accounting, quarantine and healthy retirement.
- [ ] Qualify full-model accuracy/state separately; operator source or a folder
  is not a serving capability. Reuse applicable unchanged evidence explicitly.

Source layout: [NVFP4 codec](../../../../zerogravity-artifacts/src/codecs/nvfp4/README.md).
Required acceptance: [format matrix and qualification](../../../../../.agents/plans/pipeline-composition/FORMATS.md).
