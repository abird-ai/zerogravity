# GPU source quantization

Shared packed-source arithmetic and activation coding live here. Provider
compiler/ABI/runtime policy stays under `cuda/`, `hip/` and `vulkan/`; format
names grant no provider capability. Existing kernel files remain in place.

- [q1](q1/README.md)
- [q2](q2/README.md)
- [q3](q3/README.md)
- [q4](q4/README.md)
- [Q5_0 × Q8_0 and Q5_1 × Q8_1](../hip/packed_rows.hip) · [gfx1151](../../../../.agents/plans/model-execution/evidence/ROCM_GGUF_Q5_2026-12-14.md)
- [q6](q6/README.md)
- [q8](q8/README.md)
- [IQ1/2/3 × Q8_K and MXFP4 × Q8_0](../hip/packed_rows.hip) · [gfx1151](../../../../.agents/plans/model-execution/evidence/ROCM_GGUF_GRIDS_2026-12-14.md)
- [nvfp4](nvfp4/README.md)

BF16 has a separate [precision home](../precision/bf16/README.md).

Shared owners:

- [Source factors and available dot paths](../quantization.rs): portable,
  resident wave32, optional or mandatory packed. Check the actual client,
  subgroup and launch limits separately. No staged fallback for packed-only.
- [Activation row](../../../zerogravity-core/src/numerics.rs): codec and
  columns, distinct from weight blocks. Only reuse on the same live input;
  [resident bindings](../resident_program/projection.rs) require adjacent
  projections and identical storage. A serial step, HIP prompt tile and
  CUDA request cohort each start a new run. No cross-step cache.
- [Dynamic activation coding](activation.rs) and [fused preparation](activation_fused.rs):
  one block check per pack; [matrix-local composites](../device_activation.rs)
  use the request's parameters and the original weight row.
- [Portable GEMV launch](gemv.rs): Q4_0, Q4_1, Q8_0 and Q6_K share the
  same dispatch for host- and device-prepared inputs. Preserve the owning
  provider's admission, retention and [readback](projection.rs).
- [Explicit batch layouts and kernels](batch_projection.rs)
- [Declared accumulation/capability policy](../source_accumulation.rs)

Preserve the exact source binding, activation codec, reduction/cast schedule,
feature gates and selected workload guards. Shared CubeCL source is not proof
of CUDA, ROCm (HIP) or Vulkan execution. Complete model support remains model
adapter/source/state/physical qualification under the [format matrix](../../../../.agents/plans/pipeline-composition/FORMATS.md).
