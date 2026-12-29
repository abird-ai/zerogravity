Author: Project owner
Co-authors: GPT-6.1 Sol xhigh
Owner: @pvl; ROOT coordinates integration

# Source formats and precision homes

These homes organize existing code and explicit TODOs. They add no source tag,
codec, operator, backend capability or complete model support. A bit count does
not identify a byte layout. BF16 belongs to precision; NVFP4 requires its own
actual floating code/scale format rather than an integer Q4 substitution.

## Ownership

| Responsibility | Home |
|---|---|
| Source metadata and bounded scalar codec | `artifacts/src/codecs/`, existing artifact readers and core `StoredTensorEncoding` |
| CPU source operators | `cpu/src/source/quantization/`, existing `source.rs` and exact `numerics/` contracts |
| Shared GPU packed-source arithmetic | `gpu/src/quantization/` |
| Device compiler, ABI and physical implementation | Existing GPU `cuda/`, `hip/`, `vulkan/` owners |
| BF16 precision | `artifacts/cpu/gpu` `src/precision/bf16/` documentation and linked real implementations |
| Family roles, source eligibility and complete model traversal | Existing model crate |

Here `artifacts`, `cpu` and `gpu` mean the existing `zerogravity-*` crates.
Reserved homes contain documentation only; add Rust modules when real code
exists. Do not create a format registry, alternate graph/runtime, unsupported
compute stub or compatibility alias.

## Current source inventory

“Body exists” describes live source, not executed qualification. CUDA, HIP and
Vulkan are separate implementations/qualification scopes even when sharing a
CubeCL body. This inventory does not revoke or expand earlier bounded evidence.

| Exact format | Metadata/scalar codec | CPU source projection | CUDA | HIP | Vulkan | Complete model support |
|---|---|---|---|---|---|---|
| Q1_0, Q2_0 | 128 / 18, 64 / 18 | Portable and AVX2 × Q8_0; four vs two activation groups | None | gfx1151 packed GEMV and matrix tiles | None | [Separate Q1_0 and Q2_0 diagnostics](../model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#q1_0-and-q2_0) |
| Q2_K, Q3_K | 256 / 84, 110 | Portable and AVX2 × Q8_K; minima vs signed subscales | None | gfx1151 packed GEMV and matrix tiles | None | [Mixed Q2_K diagnostic](../model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#mixed-q2_k-and-q3_k) |
| IQ1_S, IQ1_M | 256 / 50, 56 | Portable and AVX2 × Q8_K; block vs lane shifts | None | gfx1151 packed GEMV and matrix tiles | None | [Mixed diagnostic](../model-execution/evidence/ROCM_GGUF_GRIDS_2026-12-14.md) |
| IQ2_XXS, IQ2_XS, IQ2_S | 256 / 66, 74, 82 | Portable and AVX2 × Q8_K | None | gfx1151 packed GEMV and matrix tiles | None | [Mixed diagnostic](../model-execution/evidence/ROCM_GGUF_GRIDS_2026-12-14.md) |
| IQ3_XXS, IQ3_S | 256 / 98, 110 | Portable and AVX2 × Q8_K | None | gfx1151 packed GEMV and matrix tiles | None | [Mixed diagnostic](../model-execution/evidence/ROCM_GGUF_GRIDS_2026-12-14.md) |
| IQ4_NL, IQ4_XS | 32 / 18, 256 / 136 | Portable and AVX2 × Q8_0, Q8_K respectively | None | gfx1151 packed GEMV and matrix tiles | None | [Separate IQ4_NL and IQ4_XS diagnostics](../model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#iq4_nl-and-iq4_xs) |
| TQ1_0, TQ2_0 | 256 / 54, 66 | Portable and AVX2 × Q8_K | None | gfx1151 packed GEMV and matrix tiles | None | [Requantized diagnostics](../model-execution/evidence/ROCM_GGUF_TERNARY_2026-12-14.md); not published checkpoints |
| MXFP4 | 32 / 17 | Portable and AVX2 × Q8_0; E8M0 × E2M1 | None | gfx1151 packed GEMV and matrix tiles | None | [Mixed diagnostic](../model-execution/evidence/ROCM_GGUF_GRIDS_2026-12-14.md) |
| Q5_0, Q5_1 | 32 / 22, 24 | Portable and AVX2 × Q8_0, Q8_1 respectively | None | gfx1151 packed GEMV and matrix tiles | None | [Mixed diagnostic](../model-execution/evidence/ROCM_GGUF_Q5_2026-12-14.md) |
| Q4_0 | Existing: 32 elements / 18 bytes | Portable and AVX2; distinct 8-row order | Shared body; qualify selected path | gfx1151 packed GEMV and matrix tiles | Shared body; qualify selected path | [Qwen3.5 0.8B GGUF serve](../model-execution/evidence/ROCM_RESIDENT_GGUF_2026-12-14.md) |
| Q4_1 | Existing: 32 / 20 | Portable and AVX2; explicit offset | Shared body; qualify selected path | gfx1151 packed GEMV and matrix tiles | Shared body; qualify selected path | Adapter/source/profile specific |
| Q4_K | 256 / 144 | Portable and AVX2 × Q8_K, four minimum lanes | Shared diagnostic only | gfx1151 packed GEMV and matrix tiles | Shared diagnostic only | [Qwen3.5 0.8B Q4_K_M serve](../model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md) |
| Q5_K | 256 / 176 | Portable and AVX2 × Q8_K, single minimum correction | Shared diagnostic only | gfx1151 packed GEMV and matrix tiles | Shared diagnostic only | [Qwen3.5 0.8B Q4_K_M serve](../model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md) |
| Q6_K | Existing: 256 / 210 | Portable and AVX2 × Q8_K | Shared body; qualify selected path | gfx1151 embedding, packed GEMV and matrix tiles | Shared body; qualify selected path | [Qwen3.5 0.8B Q4_K_M serve](../model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md) |
| Q8_0 | Existing: 32 / 34 | Portable and AVX2; separate closed OpenBLAS F32 contract | Shared body; qualify selected path | gfx1151 packed GEMV and matrix tiles | Shared body; qualify selected path | [Qwen3.5 0.8B GGUF serve](../model-execution/evidence/ROCM_RESIDENT_GGUF_2026-12-14.md) |
| F8_E4M3 | SafeTensors E4M3FN, 1 / 1 | 128×128 F32 inverse scales; ordered weight-only FMA or dynamic W8A8 | None | None | None | Qwen CPU diagnostic only |
| [GGML NVFP4, F8_E4M3](#external-ggml-scales) | 64 / 36, 1 / 1 plus external F32 | [× Q8_0, × F32 respectively](../model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md) | None | None | None | Not granted |
| BF16 precision | Existing: exact 16-bit decode | Explicit numerical bodies/windows | Native/shared bodies; qualify selected path | Shared bodies; qualify selected path | Shared bodies; qualify selected path | Adapter/source/profile specific |

[Embedding gathers](../../../crates/zerogravity-gpu/src/embedding.rs) share
one single/batched source-byte kernel for Q8_0, Q6_K, Q4_K and Q5_K.
Affine K reuses the projection factors and code planes, not its Q8_K
activation or correction order. [Published Q2 mixes](../model-execution/TODO.md#execution-foundations)
use Q5_K (UD-IQ2_XXS) or Q6_K (UD-Q2_K_XL) for the tied embedding/head.
The [Majipa one-bit mixes](../model-execution/TODO.md#execution-foundations)
use the same gathers: IQ1_M with Q5_K, Q1_0 with Q6_K. The 2B files
join QKV/gate and beta/alpha along the output axis. The model splits
activation views after projection, never the original weights.
Q4_K gather has a gfx1151 fixture, not a trained embedding check.

The [shared GPU row diagnostic](../../../crates/zerogravity-gpu/src/quantization/batch_qualification.rs)
adds Q4_K/Q5_K × signed Q8_K to the four portable dots. It grants no
device or model eligibility.

[Native HIP packed rows](../model-execution/evidence/ROCM_PACKED_ROWS_2026-12-14.md):
Q8_0 × Q8_0 and Q4_K/Q5_K/Q6_K × Q8_K on Linux gfx1151.
[TQ1_0 and TQ2_0](../model-execution/evidence/ROCM_GGUF_TERNARY_2026-12-14.md)
use the same signed Q8_K records and adjacent subgroup-sum corrections.
[IQ1/2/3 and MXFP4](../model-execution/evidence/ROCM_GGUF_GRIDS_2026-12-14.md)
use signed Q8_K and Q8_0 respectively. Only adjacent projections
with the same input and activation contract share preparation.
[Matrix prefill](../model-execution/evidence/ROCM_GGUF_MATRIX_2026-12-14.md)
uses 16/8/4/2 positions from one history. All 24 unscaled projections
share the [packed binding](../../../crates/zerogravity-gpu/src/hip/packed_rows.rs).
Four columns share a weight fragment; pairs and decode use one per group.
Same ReferenceV1 and checkpoint contract; not GGML MMQ's Q8_1 activation
or independent request batching.

[CPU evidence and boundaries](../model-execution/evidence/CPU_PACKED_QWEN_AND_FP8_2026-12-13.md):
AVX2 additionally requires F16C and FMA. These are original GGUF
bytes, not derived weights. For FP8, bind a named `weight` and its
`weight_scale_inv` via `zerogravity_cpu::source::fp8::BlockScaledE4M3`
on the same source. The caller must establish the scale convention;
the dtype alone grants neither unscaled projection nor model support.
[Dynamic W8A8](../model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md)
uses complete 128-wide input groups, E4M3FN ties-even, F32 scales
and eight ordered lanes. Portable or x86-64 AVX2+F16C; separate
from weight-only `project`. The caller owns BF16 boundaries.

[K-block CPU evidence](../model-execution/evidence/CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md):
Q4_K and Q5_K share packed scale/minimum metadata, not the high
plane or correction order. File tags such as Q4_K_M can mix formats.
No generic bit-width packing is recognized. Dynamic Q8_1/Q8_K
activation coding does not add source-storage variants.

[GGML CPU checks](../model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md): llama.cpp v1.1.1 has
24 packed CPU weight types not requiring external scales. Q8_1 and
Q8_K lack weight dots. Removed/interleaved layouts are not valid
on-disk alternatives. Model file labels (e.g. IQ2_M) are not type IDs.
GPU support does not follow from shared metadata. The [Qwen3.5 CPU
default](../model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#ggml-cpu-default)
uses GGML logical batches and Log1p GDN. Keep vector ReferenceV1 for
checkpoints and GPU controls. The weight type alone selects neither.

### External GGML scales

[CPU source projections](../model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md)
and [split lookups](../model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#scaled-lookup) have
different consumers. Direct Qwen3.5 CPU plans bind dense layer pairs
and a separately encoded output projection when present in a scaled file.
No product admission. A `*.scale` is not an activation choice or a
standalone dequantization rule.

llama.cpp 1.1.1: `ggml_needs_scale`, `llama-model-loader.cpp`,
`ggml_mul_mat_ext` and CPU `ggml_compute_forward_mul_mat_scale`:

- NVFP4 and F8_E4M3 require same-source F32 `*.scale`, scalar or one
  per output channel for dense `*.weight`. Multiply the completed F32 dot,
  not the input or decoded weights. No implicit scale of one.
- **Not limited to types 40 and 43.** `llama-model.cpp` and
  `llama-graph.cpp::build_lora_mm` also bind optional scales on ordinary
  matrices. A known type such as Q8_0 is insufficient to admit a file.
  `*.input_scale` is a distinct F32 operand, scalar for dense.
  Expert scales can also be per expert or per channel and expert.
- NVFP4 (40): 64 values / 36 bytes. Four UE4M3 scales, one per 16,
  then four eight-byte groups of low/high E2M1 nibbles. GGML CPU
  pairs these with two Q8_0 records. Not MXFP4. Require finite unsigned
  scale codes (0–126); upstream's decoder ignores the high bit and
  maps 0x7f to zero, not a validity check.
- F8_E4M3 (43): signed E4M3FN bytes × F32 activations. Same scalar
  code as SafeTensors, not its 128×128 inverse-scale or W8A8 contract.
- `llama-quantize` refuses to invent either scale. Metadata recognition
  is separate from validated source binding.
- CPU Haswell NVFP4: eight lanes of four signed products. Each lane
  uses its 16-code group’s UE4M3 scale × 0.5 × rounded Q8_0 scale
  with doubled E2M1 levels (0, 1, 2, 3, 4, 6, 8, 12 and their negatives).
  Two ordered FMAs per lane per block, then the GGML horizontal sum.
  F8_E4M3 uses the F32 four-accumulator tree with E4M3FN lookup.
- Do not infer GPU arithmetic from those CPU dots. Upstream MMVQ
  pairs NVFP4 with Q8_1; the graph requests BF16 accumulation before
  applying precision policy. CUDA can fold a scalar scale into the
  epilogue or apply a separate broadcast. Inspect actual selection.

#### Upstream CPU control · 14 Dec 2026

L5, isolated llama.cpp 1.1.1 `libggml-cpu-haswell`, one thread,
`ggml_mul_mat_ext` on two 64-element rows and two input vectors.
Synthetic operator control **only**, not ZeroGravity execution.

- First row: Q8_0 (two unit-scale blocks of +1), F8_E4M3 (0x38),
  or NVFP4 (scales 38/40/44/48 hex, payload 0x21). Second row
  negates the weights. First input: repeat each of
  `[127, 1, 63, 2, 23, 3, m, 4]` eight times. Second input negates it.
- First probe incorrectly assumed unit Q8_0 scales for `m=7`:
  1840 expected vs 1841.08984375 observed. Second 32-code record
  has maximum 23, scale F16(23/127), codes 127/17/39/22.
  Corrected and repeated with both equal and unequal maxima.
- **20 graphs, 80/80 exact F32 outputs** against the following dots
  multiplied by scalar or row scales. Each case included unscaled
  Q8_0 and all three types with scalar, vector, and vector plus
  `input_scale=0.125`. Adding the input scale did not change these
  CPU results. It is not a second output multiplier.

| m | Scalar / row scales | Q8_0 dot | NVFP4 dot | F8_E4M3 dot |
|---:|---|---:|---:|---:|
| 127 | 0.5 / [2, 0.25] | 2800 | 3560 | 2800 |
| 7 | 0.1 / [1.1, 0.2] | 1544 + 1640 × F16(23/127) | 1052 + 3260 × F16(23/127) | 1840 |

#### Admission work

- [x] Single-file CPU: pair dense weights with finite F32 scalar or per-row scales
  in the same immutable GGUF. Check both new code planes. Refuse
  unsupported input scales, expert axes and `prism.hadamard` transforms.
- [x] Refuse unconsumed scales, even on existing types, before Qwen
  model execution. Check both routing metadata and owned sources.
- [x] [Split dense CPU roles](../model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#split-dense-projections):
  pair Qwen4 trunk and readout tiles with the corresponding scale span.
  Ordinary and lookup-only opens still reject dense scales.
- [x] [Split routed CPU roles](../model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#routed-expert-scales):
  `ggml_mul_mat_id_ext` selects scalar, per-expert or per-row-per-expert
  factors by original ID. Keep dense-only opens closed to routed pairs.
- [x] [Direct CPU plan and execution](../model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#direct-qwen35-cpu-plan-and-execution):
  one source-bound projection/scale pair in recording, prefill and decode.
- [ ] Qualify device admission and completion on an actual consumer.
  No automatic bare projection or fallback.
- [x] Distinguish scaled gathers. In llama.cpp 1.1.1
  `src/models/qwen4exp.cpp`, `per_layer_token_embd.weight` is a
  two-dimensional **lookup**, not a projection. Its optional scalar
  F32 `per_layer_token_embd.scale` follows row selection. Required for
  F8_E4M3. Split CPU controls only; no NVFP4 lookup.
- [x] Verified actual Qwen4 [Q4](../model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q4-text-composition)
  and [Q8](../model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-text-composition)
  PLE tables: IQ4_NL and Q8_0 respectively. Neither is a scaled example.
- [x] [AXERA Qwen3.5 2B](../model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#axera-qwen35-2b-nvfp4):
  187 NVFP4 pairs in one GGUF, including per-row QKV and a scalar-scaled
  readout distinct from the Q8_0 lookup. CPU only; not an F8_E4M3 result.
- [x] [Published GGUF F8_E4M3](../model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#published-gguf-f8_e4m3):
  authenticated metadata-free exports preserve framework names up to 128
  bytes. Ordinary and split GGUF stay at 64. Dense dots scale after
  reduction; lookups and rank-four filter planes scale decoded values.
  Filters require one F32 per final-axis channel and reject dense binding.

## Concrete family homes

| Family | Source codec / metadata TODO | CPU operator TODO | GPU CUDA/HIP/Vulkan TODO |
|---|---|---|---|
| q1 | [source](../../../crates/zerogravity-artifacts/src/codecs/q1/README.md) | [CPU](../../../crates/zerogravity-cpu/src/source/quantization/q1/README.md) | [GPU](../../../crates/zerogravity-gpu/src/quantization/q1/README.md) |
| q2 | [source](../../../crates/zerogravity-artifacts/src/codecs/q2/README.md) | [CPU](../../../crates/zerogravity-cpu/src/source/quantization/q2/README.md) | [GPU](../../../crates/zerogravity-gpu/src/quantization/q2/README.md) |
| q3 | [source](../../../crates/zerogravity-artifacts/src/codecs/q3/README.md) | [CPU](../../../crates/zerogravity-cpu/src/source/quantization/q3/README.md) | [GPU](../../../crates/zerogravity-gpu/src/quantization/q3/README.md) |
| q4 | [source](../../../crates/zerogravity-artifacts/src/codecs/q4/README.md) | [CPU](../../../crates/zerogravity-cpu/src/source/quantization/q4/README.md) | [GPU](../../../crates/zerogravity-gpu/src/quantization/q4/README.md) |
| q6 | [source](../../../crates/zerogravity-artifacts/src/codecs/q6/README.md) | [CPU](../../../crates/zerogravity-cpu/src/source/quantization/q6/README.md) | [GPU](../../../crates/zerogravity-gpu/src/quantization/q6/README.md) |
| q8 | [source](../../../crates/zerogravity-artifacts/src/codecs/q8/README.md) | [CPU](../../../crates/zerogravity-cpu/src/source/quantization/q8/README.md) | [GPU](../../../crates/zerogravity-gpu/src/quantization/q8/README.md) |
| nvfp4 | [source](../../../crates/zerogravity-artifacts/src/codecs/nvfp4/README.md) | [CPU](../../../crates/zerogravity-cpu/src/source/quantization/nvfp4/README.md) | [GPU](../../../crates/zerogravity-gpu/src/quantization/nvfp4/README.md) |
| BF16 precision | [source](../../../crates/zerogravity-artifacts/src/precision/bf16/README.md) | [CPU](../../../crates/zerogravity-cpu/src/precision/bf16/README.md) | [GPU](../../../crates/zerogravity-gpu/src/precision/bf16/README.md) |

## Acceptance before support changes

- [ ] Pin the exact released variant: original container metadata, byte order,
  block sizes, codes, scales/offsets, exceptional values and source hashes.
  Add recognition only with independently checked codec fixtures and bounded
  malformed/truncated/overflow refusals. Unknown variants remain Unsupported.
- [ ] Declare each operator's weight/input/output layout, activation coding,
  accumulation/reduction, rounding/cast and geometry contract before measuring.
  Preserve exact existing source-bit limits; a different contract is separately
  qualified rather than silently substituting dequantized F32 or BF16.
- [ ] Validate immutable source backing/identity/ranges, actual producer and
  TeacherSpan/SSA/state joins, ordered matrix segments and complete outputs.
  Descriptors and folder names mint no source owner, root or native permit.
- [ ] Qualify CPU, CUDA, HIP and Vulkan independently using actual original
  source and the selected compiler/SDK/driver/device/source/ABI identities.
  Exercise finite status, source refusals, cancellation, resource accounting,
  completion/fences, quarantine and healthy retirement. Keep gfx90c on hold.
- [ ] Qualify each complete model/checkpoint/profile/context against its pinned
  independent reference with declared model accuracy and state checks; operator
  fixtures do not fill missing model cells. Preserve failed/unsupported records.
- [ ] ROOT reviews assembled source, affected tests and final `scripts/check.sh`.
  Moving identical arithmetic changes source/type/binary/cache identity where
  applicable; do not attach old physical evidence to a renamed binary.

[The common correctness policy](../numerics-and-context/CORRECTNESS_POLICY.md) governs distinct semantic,
operator/model accuracy and determinism claims. This layout adds no tolerance
and no requirement for universal cross-batch or cross-backend bit equality.
