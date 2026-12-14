# Q1 GPU operators

[Q1_0 × Q8_0](../grouped_q8.rs): one 128-code weight scale applied
after accumulating four independently scaled activation groups.

[TQ1_0 × signed Q8_K](../../hip/packed_rows.hip): base-three digits in 32-,
16- and four-byte stripes. Subtract adjacent activation sums before scaling.

## TODO

- [ ] CUDA: implement missing exact variants or qualify the existing shared
  body with actual compiler/ABI/source/profile/geometry and device capability.
- [x] Linux HIP gfx1151: [Q1_0 diagnostic](../../../../../.agents/plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#q1_0-and-q2_0).
  Resident single-row Q1_0 only. No other device grant;
  retain the gfx90c hold.
- [x] Linux HIP gfx1151: [TQ1_0 tiled prefill and vector decode](../../../../../.agents/plans/model-execution/evidence/ROCM_GGUF_TERNARY_2026-12-14.md).
- [x] Linux HIP gfx1151: [IQ1_S and IQ1_M tiled prefill and vector decode](../../../../../.agents/plans/model-execution/evidence/ROCM_GGUF_GRIDS_2026-12-14.md).
  Signed eighths: one correction per block vs eight per-lane chains.
- [ ] Vulkan: implement missing exact variants or qualify the existing shared
  body independently, including shader arithmetic and binding/grid limits.
- [ ] For each selected path, test authentic source bytes, adversarial codec
  cases, complete output, state/SSA joins, cancellation, completion/fencing,
  resource accounting, quarantine and healthy retirement.
- [ ] Qualify full-model accuracy/state separately; operator source or a folder
  is not a serving capability. Reuse applicable unchanged evidence explicitly.

Source layout: [Q1 codec](../../../../zerogravity-artifacts/src/codecs/q1/README.md).
Required acceptance: [format matrix and qualification](../../../../../.agents/plans/pipeline-composition/FORMATS.md).
