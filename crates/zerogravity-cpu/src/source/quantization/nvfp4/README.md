# NVFP4 CPU operators

[Dense GGUF projection](../../../../../../.agents/plans/model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md)
via `CpuWeights::matvec`. Two Q8_0 inputs per block; four UE4M3
groups, each with 16 E2M1 values. Portable and AVX2 keep eight lanes
and two ordered FMAs per lane. Multiply the final F32 dot by the
same-source scalar or output-row scale.

Model roles, state and physical execution remain unqualified.

Source layout: [NVFP4 codec](../../../../../zerogravity-artifacts/src/codecs/nvfp4/README.md).
Required acceptance: [format matrix and qualification](../../../../../../.agents/plans/pipeline-composition/FORMATS.md).
