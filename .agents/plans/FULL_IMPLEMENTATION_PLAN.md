# ZeroGravity — implementation plan

Author: Project owner
Owner: @pvl
Updated: 16 December 2026

**One execution fabric. Native models first. Mature operators wherever
possible. Compiled execution where it earns its place.**

This is the sole cross-plan delivery roadmap. It supersedes previous
phase/iteration ordering, frozen takeover narratives and old milestone
status, not the underlying mathematical, safety, source, quality or
ownership contracts. [Current handoff](../docs/CURRENT_HANDOFF.md) gives
the continuation context. [Plan queue](TODO.md) is the sole priority and
ownership index; each owner's TODO retains detailed open items, completed
work and verification. Use those checklists, not a second copy here.

## Delivery order

| Stage | Direction | Exit |
| --- | --- | --- |
| 1. Shared foundations | Accepted bounded native/runtime foundation | Maintain the delivered shared owner and all applicable gates; extend only for real consumers |
| 2. Product/control | UX-11D and PS-F1/F2/F3 accepted in qualified scope | Keep SDK/CLI/TUI/Web/serving unified; later programmable lanes independently qualified |
| 3a. Quantized execution | **User-selected**, shared native GPU execution on Q8_0/Q4_K_M before remaining formats | Trained-source and backend-specific correctness and performance |
| 3a. Prefix/retention lane | Independent tier eviction remains open | Practical resident and reference-aware retention accepted; finish measured per-tier policy improvements |
| 3b. Linux ROCm parity | Resume parked X2 native work after selected retention lane | Match or exceed optimized matched vLLM across feasible real workloads, preserve correctness |
| 4. Linux CUDA parity | A1 NVIDIA execution; source authoring L5 | Close applicable numeric/state/lifecycle gaps, then matched native performance |
| 5. Linux Vulkan parity | Actual model and native backend acceptance | Correct real-model execution, competitive matched Vulkan performance |
| 6. Optional compiled providers | MIGraphX, TensorRT, IREE, ONNX Runtime | Independently useful closed regions/models under original physical and semantic owners |
| Further breadth | Native family/codec/task, memory/topology and product expansion | Independent source/model/backend/quality/operational qualification |

The 11 Dec hold at `6a0bf4eb` applies to the separate BF16 kernel
campaign, not the selected quantized GPU work. Completed cache
milestones do not close performance parity.
Backend ordering is delivery priority, not a fabricated implementation
dependency. Independent authorized work can advance when it has the
same contracts, explicit owners and available execution/build capacity.
No task may overwrite another lane's work. Current priorities and holds
are resolved by [TODO.md](TODO.md); this table is the dependency roadmap.
Windows/macOS foundational builds, dependency/link isolation, installers
and already accepted native smoke checks remain maintained; defer
desktop feature expansion. Gemma 4 remains the later model expansion
priority, not a blocker for current Qwen parity.

### Model and source priorities

Native Hugging Face/Safetensors with verified source roles, indexed
shards, tokenizer/config/processor and BF16/F16/F32 is primary. GGUF
with its own exact metadata, quantization and codec semantics is also
primary. Prefer Q8/F16 rather than new Q4 deployment targets; keep
existing qualified source artifacts and original quantized-codec
regressions, no silent conversion or loss of their verified support.
ONNX and compiled imports are optional interoperability and acceleration,
not dependencies of native execution.

First performance family: original Qwen3.5 0.8B/2B and Qwen3.8 27B.
Small originals for feedback, large model for residency/throughput;
qualify genuine Qwen expansion, dense/hybrid/MoE, Flash/Next and other
model families (Gemma4 E2B/26B-A4B/31B, DeepSeek, GLM, Llama, Mistral,
etc.) through shared contracts, source/reference first and actual
hardware thereafter. Extend embedding/rerank/decision, ASR/TTS,
image/video and coupled media according to the separately owned task
and model roadmap. Format recognition, an acquired checkpoint or a
mock task never implies trained model support.

## 1. Foundations

Bounded Phase 1 exit (25 Nov) and Fabric functional transition
S0–S3/F0–F4 and scoped Q0–Q2 accepted; see
[transition acceptance](fabric-vnext-transition/TODO.md).
Do not reopen the migration. Remaining foundation work is expansion,
not an unmet prerequisite to every backend improvement.

### Semantic execution and native providers

- Shared source-bound ModelProgram/ForwardPlan, typed region/effect and
  prepared executable/bundle; source/format/codec/task registration
  with family math in model owners, reusable operations in shared
  libraries and physical execution in backends. ModelAssembly vs
  TaskPipeline vs closed mathematical region stays explicit.
- Preserve cold provider/capability/precision/execution-mode selection,
  shape/layout/state compatibility and qualified pre-enqueue
  decomposition or refusal. No fallback after uncertain submission.
- Generalize dense, row-wise, normalization/gating, rotary, attention,
  recurrent/convolution and quantized operations only from concrete
  consumers; keep native compact row/batch layout. Borrowed device
  views, actual interop, caller-bound resources and completion; admit
  provider-local intermediates/transfers where sharing is unavailable.
  No universal GEMM wrapper, extra scheduler, parallel allocator or
  second enduring IR. Independently optional providers.
  Owners: [pipeline composition](pipeline-composition/TODO.md),
  [regions/profiles](pipeline-composition/REGIONS_AND_PROFILES.md),
  [shared execution](pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md),
  [CPU/GPU optimization](cpu-gpu-optimization/TODO.md),
  [model execution](model-execution/TODO.md).

### Immutable source and physical state

- Source acquisition/import/cache, exact shard/index/tensor window,
  source license, identity, adapters, tokenizer/processor/quant
  closure; explicit unsupported sources, no arbitrary remote code.
  Single catalog/SDK lifecycle, download/resume and last-reader
  authority. Pre-Client fit, actual source/device eligibility,
  headroom and original typed resource errors; source/prefill/decode/
  state/output/workspace/graph cost from real geometry. UMA aliases
  and host allowances explicitly governed.
- Physical backing/range identity, real leases/readers/completion,
  quarantine, original ResourceArbiter and independent full StateRoots.
  Paged/hybrid/fixed state, compatible complete-domain reuse/COW,
  snapshots, cancellation/recovery. Elastic admission distinguishes
  logical context, guaranteed/elastic credit, actual backing,
  session/step fit and live/configured policy. Original physical
  owners and real retirement before reuse. Native resident/streamed
  tensor access, bounded windows and asynchronous transfer where
  measured; no mandatory host dispatch for fully resident execution.
- Model-neutral invocation/cohort, fair worker, chunked prefill,
  ragged refill/regroup, backpressure and draft/target state, one
  shared scheduler. Typed media clocks and remote placement contracts
  remain extensible without mandatory network or media execution.
  Owners: [acquisition](model-acquisition/TODO.md),
  [memory/streaming](memory-and-streaming/TODO.md),
  [elastic context](memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md),
  [serving](serving-and-speculation/TODO.md),
  [numerics](numerics-and-context/TODO.md).

### Public library and verification

Public Rust facade, independent serving library, runtime/control/capability,
effective config/plan identity, bounded resource snapshots, structured
errors/metrics and one source of model/operation authority. Orthogonal
CPU/model/backend/serve features; ordinary all excludes diagnostics.
Keep clean source/dependency/link boundaries, optional native/compiled
SDKs and actual physical/lifecycle qualification. Correctness gaps gate
their affected paths, not unrelated ready consumers.
Owners: [platform](platform-and-release/TODO.md),
[CLI/routing](cli-device-routing/TODO.md),
[programmable service](programmable-service/TODO.md).

## 2. Product and programmable-service extensions

Maintain UX-11D CLI/TUI/Web and source/route/device/config/lifecycle
semantics. Do not add frontend-owned engine, host or transfer owners.
The bounded PS-F1/F2/F3 common Service/Client, typed programming,
retained live activation, CPU-region/checkpoint and operation foundation
is accepted. Later SDK/MCP/native attachment, task DAG/model authoring,
mapping/experiments, continuation and isolated extension have independent
acceptance paths. Original authorization, retained ownership and portable
typed observations; no implicit broad remote/TLS/OAuth, GPU recovery,
new artifact streams or unqualified multi-backend capabilities.

Owners: [CLI/device routing](cli-device-routing/TODO.md),
[CLI lifecycle](cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md),
[TUI/Web polish](cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md),
[performance UI](cli-ux/LIVE_MODEL_PERFORMANCE.md),
[programmable service](programmable-service/TODO.md),
[phase dependencies](programmable-service/IMPLEMENTATION_PHASES.md),
[composition/adaptive execution](programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md),
[API/protocols](programmable-service/API_AND_PROTOCOLS.md),
[OpenAI serving](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md).
Keep public support bounded by actual implementation, grants and tests.

## 3. Linux ROCm — AMD parity

### 3a. Quantized execution

[CPU GGUF and real FP8 inputs](model-execution/evidence/CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md):
Qwen3.5 Q4_K_M and dedicated Q8_0 run on CPU.
[Batched prefill and vector decode](model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#tuned-cpu-comparison)
share packed kernels across direct and windowed projections. The two
originals trailed llama.cpp at 1K/2K; ReferenceV1 continuations differed.
[Grouped CPU attention](model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-grouped-attention)
then reduced Rust prefill time by 23–44% with bit-identical logits and state.
[Packed CPU projections](model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#packed-cpu-projections)
reuse weight stripes across prompt rows without changing the dot trees.
[CPU GDN heads](model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-gdn-heads)
share one local input check and keep independent state and reductions.
[GGML CPU default](model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#ggml-cpu-default)
matched every logit and greedy decision on both originals at 1K/2K.
ReferenceV1 remains explicit for checkpoint and provider compatibility.
Defer collective tuning until the execution foundations are complete.
[Packed CPU families](model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md) cover the 24 GGML weight dots
without external scales. [NVFP4 and GGML FP8](model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md)
bind explicit output scales on CPU. Operator only; model plans refuse
external scales. Activation layouts are not extra weight types.
[Dynamic FP8](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md)
matched ordered PyTorch logits and sampled state through 1,156 consumed
IDs on CPU. The separate short `bmm` reduction still differs. Continue
[model execution](model-execution/TODO.md#quantized-execution--13-dec)
with independent quality, product eligibility and backend qualification.
[Resident HIP GGUF](model-execution/evidence/ROCM_RESIDENT_GGUF_2026-12-14.md) serves Qwen3.5
0.8B Q8_0, mixed Q4_0 and [Q4_K_M](model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md)
on X2. The [mixed Q2_K/Q3_K](model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#mixed-q2_k-and-q3_k),
[Q1_0/Q2_0](model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#q1_0-and-q2_0)
and [IQ4_NL/IQ4_XS](model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md#iq4_nl-and-iq4_xs)
diagnostics also run there, without a quality claim.

**Shared native execution, upstream GPU kernels first.** Select
projection implementations by source arithmetic, device and phase.
[Packed rows](model-execution/evidence/ROCM_PACKED_ROWS_2026-12-14.md) cover
Q8_0 and Q4_K_M on gfx1151. [Causal prefill](model-execution/evidence/ROCM_GGUF_PREFILL_2026-12-14.md)
first widened projections and compatible operations across eight prompt tokens.
[Direct attention](model-execution/evidence/ROCM_GGUF_DIRECT_ATTENTION_2026-12-14.md)
reads private FP32 KV without restaging. [Fused recurrence](model-execution/evidence/ROCM_GGUF_GDN_2026-12-14.md)
keeps FP32 state columns in registers for the update and readout.
[Ordered FP32 producers](model-execution/evidence/ROCM_GGUF_ORDERED_F32_2026-12-14.md)
fuse softmax, gates, convolution, coefficients and checks.
[Prompt rows](model-execution/evidence/ROCM_GGUF_PROMPT_ROWS_2026-12-14.md)
add ordered RMS, residual, direct rotation and incremental private KV.
[Matrix prefill and vector decode](model-execution/evidence/ROCM_GGUF_MATRIX_2026-12-14.md)
complete the initial gfx1151 foundation on those two originals.
[TQ1_0/TQ2_0](model-execution/evidence/ROCM_GGUF_TERNARY_2026-12-14.md) use the
same path on requantized diagnostics, as do
[Q5_0/Q5_1](model-execution/evidence/ROCM_GGUF_Q5_2026-12-14.md)
and [IQ1/2/3 and MXFP4](model-execution/evidence/ROCM_GGUF_GRIDS_2026-12-14.md).
[Static HIP source hashes](model-execution/evidence/ROCM_HIP_LAUNCH_HASHES_2026-12-14.md)
move host work out of kernel launches without changing device code.
[Split GGUF windows](model-execution/evidence/SPLIT_GGUF_WINDOWS_2026-12-14.md)
authenticate complete families without direct materialization.
[Qwen4 source and lookup](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#source-and-lookup-controls)
plus [causal QSA](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#causal-indexer)
and [residual streams, PLE and MoE](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#residual-streams-and-experts)
pass diagnostic controls. [Transactional CPU traversal](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#transactional-text-traversal)
passed synthetic replay; native text controls passed separately.
[Scaled PLE](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#scaled-lookup) passed
synthetic Q4_0 and F8_E4M3 gathers. [Native greedy generation](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#bounded-cpu-generation)
passed split CPU controls. [Retained state](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#retained-state-admission)
passed long capacity admission with short replay. The corrected GDN
sigmoid gate passed independent synthetic controls. [Scaled dense
projections](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#split-dense-projections) matched split CPU replay.
[Routed scales](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#routed-expert-scales) matched
all three GGML layouts by expert ID. [Native text streaming](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#native-text-streaming)
passed split byte, stop and retry controls with [separately authenticated
text and weight snapshots](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#paired-cache-snapshots).
[Shared CPU GGUF inputs](model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-gguf-input-reuse)
reuse compatible packs across split tiles and siblings.
[CPU source GDN](model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-source-gdn)
preserves state bits with shared AVX2/FMA dots and a portable fallback.
[CPU attention values](model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-values)
use the same reduction order on dense and selected KV slabs.
[Bounded prompt gathers](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#bounded-prompt-gathers)
keep one Qwen4 transaction across authenticated lookup windows.
[Split prompt batches](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#split-prompt-batches)
reuse projection windows and group expert work within that transaction.
[Logical GGML prefill](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#logical-ggml-prefill)
uses per-expert route counts across tiles and absolute sparse KV lanes.
[Qwen4 UD-Q4_K_XL and original text snapshots](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q4-snapshots)
are verified on X2 only (separate 40 GiB managed cache, CPU).
[Short Q4 logits and state](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#corrected-short-cpu-traces)
matched Haswell. [Sparse decode through 2,066](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#multi-batch-sparse-continuation)
matched after correcting tied expert ordering. [Owned generation](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#generation-across-worker-yields)
and the [private scheduler](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-scheduler-composition)
share prefill, checked readout and native feedback. Fresh sparse prefill
matched through 2,090. [Cross-tile expert dispatch](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#cross-tile-expert-dispatch)
reduces repeated reads within the same workspace. [Private CPU preparation](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-cpu-preparation)
binds the approved pair and checks state fit on the scheduler host.
[Private SDK tasks](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-sdk-task-lifecycle)
verified active cancellation, retry and shutdown on X2. The [framed answer](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#framed-natural-stop)
matched Haswell through natural stop on all 102 decisions and all logits.
[Retained output tiles](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#retained-cpu-readout)
avoid rereading the packed head. [Private SDK admission](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-sdk-readout-admission)
verified refusal under pressure and retry. [Full-batch prefill](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#full-batch-retained-prefill)
with retention passed at 3 GiB. Streaming remains the default. No
product enablement. [Q8 streamed CPU](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-text-composition)
used the same engine. [Window plans](model-execution/evidence/SPLIT_GGUF_WINDOWS_2026-12-14.md#extent-manifest-preflight)
refuse oversized indexes before reading weights. The [private Q8 SDK](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-private-sdk)
passed at 512 KiB through stop and shutdown.
[Dynamic FP8 CPU](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#longer-context-and-state-fit--16-dec)
passed longer replay and diagnostic state preflight. Next: physical
host admission for private and retained state on the existing source.
Do not wait on the full format list. No automatic lossy conversion.
The separate BF16 campaign remains parked.
[Optimization plan](cpu-gpu-optimization/TODO.md#quantized-rocm-and-qwen4-35b-a3b).

### 3a. Prefix and retention lane

See [prefix design](serving-and-speculation/PREFIX_REUSE_AND_RETENTION.md),
[ordered checklist](serving-and-speculation/TODO.md#deferred-prefix-reuse-and-cache-retention),
[local tier design](memory-and-streaming/LOCAL_PREFIX_TIERS.md).
Practical prefix/multi-turn reuse, reference-aware pressure retirement,
canonical Reference64 bounded historical/branching reuse and opt-in
GPU/RAM/SSD tiering accepted on measured small original native HIP paths.
H3e conservatively chooses a nearby resident frontier over idle SSD
restore; no change to default or kernel selection.
[H4](memory-and-streaming/evidence/ROCM_SIZE_AWARE_PLACEMENT_2026-12-13.md)
completes equal-capacity heterogeneous LRU/FIFO and physical victim
comparisons, and accepts feasible single-spill idle SSD placement.
No general fewest-victim or size-aware replacement policy is selected.
[H5](memory-and-streaming/evidence/ROCM_RECOMPUTE_RETENTION_2026-12-13.md)
adds explicit resident-only recompute-value replacement, with actual
surviving-compatible loss and original physical fit. Mixed/scan work
improves on both models; short-hot misses and larger occupancy remain.
Original defaults stay unchanged.
[H6](memory-and-streaming/evidence/ROCM_PROTECTED_RECOMPUTE_RETENTION_2026-12-13.md) qualifies bounded
second-use protection on original resident Reference64. Short-hot
and long replay benefits, lower occupancy, adverse phase-shift loss;
both explicit policies retained, not a default switch.
[H7](memory-and-streaming/evidence/ROCM_AGED_RECOMPUTE_RETENTION_2026-12-13.md) qualifies
publication-aware aging without new metadata. Stable/shift reuse
improves, stale protection ages; strict reject-lower-value admission
regresses repeated demand. Original defaults unchanged.
[H8a](memory-and-streaming/evidence/ROCM_NEARBY_RAM_RESTORE_2026-12-13.md) qualifies
nearby RAM64 vs longer SSD at8192..16320, actual tier economics,
mixed full-cache no useful tier restores. No wider eviction/default.
[H8b](memory-and-streaming/evidence/ROCM_FULL_CACHE_PLACEMENT_2026-12-13.md) qualifies
survivor-aware full-cache movement, one-insertion forecast without
early eviction/credit. Actual restores, modest occupied reduction,
local hot-short costs. Original defaults unchanged.
[H8c](memory-and-streaming/evidence/ROCM_TIER_PLACEMENT_VALUE_2026-12-13.md) qualifies
actual reuse and marginal backing rank, reused RAM spill veto;
rank-only rejected, mixed disk restore eliminated, final GPU
occupancy higher. Unchanged defaults.
[H8d](memory-and-streaming/evidence/ROCM_SUCCESSIVE_ADMISSION_SPILL_SCREEN_2026-12-13.md) screens
successive-admission spill feasibility: all controls unchanged,
unused spill remains; reject production selector.
[H8e](memory-and-streaming/evidence/ROCM_REPEATED_IDLE_RESTORE_2026-12-13.md) retains
an exact repeatedly restored idle RAM checkpoint without another
upload. Both models: 8K restores 8→2, same work, faster subsequent
TTFT. Extra retained backing and mixed phase-shift costs remain.
[H8f](memory-and-streaming/evidence/ROCM_IDLE_BACKING_SPILL_VALUE_2026-12-13.md) skips
optional SSD writes when idle backing covers the chosen demotion's
gain. Both models avoid the mixed LRU spill while retaining nearby
movement and useful spill under full-cache pressure.

[H8g](memory-and-streaming/evidence/ROCM_DIRECT_EXPORT_VALUE_2026-12-13.md) defers
oversized exports on smaller misses under logical pressure if the
first append fits. Faster short misses, extra LRU uploads and
earlier allocation. No general throughput claim.

Current priority: all GGML quantizations under the
[format contracts](pipeline-composition/FORMATS.md). Retention queue:

1. Independent tier eviction. Measure later hits, the remaining X
   upload and transient backing. Preserve survivor, fit, ownership
   and Ready checks. No speculative credit.
2. Further adaptive policies, demand/admission history and richer
   tier selection only for measured gaps. Keep negative evidence
   and defaults.
3. Broader prefix/index/scheduling and policy evaluation only as a
   concrete gap requires it; 27B, wider contexts/concurrency, backends,
   cached-vLLM comparison and original quality/lifetime qualification.
   Full authoritative parked continuations, secure persistence and
   cross-device/remote tiers are separate later boundaries.

Owner queue remains authoritative for further subphase order. Default
production is not changed by a diagnostic win. Preserve physical fit,
authorization, actual completion, cancellation, root/reader safety and
recompute equivalence. Revisit rejected candidates only with a new
measured regime or changed economics. The current checkpoint and next bounded experiment are in
[current handoff](../docs/CURRENT_HANDOFF.md).

### 3b. Parked kernel campaign — resume when selected

X2 gfx1151 first, other AMD only when qualified and authorized.
Preserve existing packed GDN, exact/reference vs native projections,
compact device feedback, resident source/workspace reuse, direct
compact paged attention/append, guarded aligned prefill, cohort
ownership and all accepted/rejected results.

- Measure remaining TTFT/prefill and decode/ITL bottlenecks on actual
  Medium/Long/Extended; early C1/C8 feedback and remaining feasible
  matched all-model/concurrency matrix. Optimize large wall-time
  components: native row/normalization/residual/gating, attention/QK/
  rotary, recurrent and projection paths. Keep exact math paths;
  use rocBLAS/hipBLASLt, CK/MIOpen and mature attention kernels where
  actual capability/geometry/economics justify them.
- Native GEMV/GEMM/quantized and batch specialization, actual command
  capture/larger regions/dispatch amortization if material. Shared
  prefill, stateful cohorts, ragged refill/regroup, direct pages,
  prefix/COW, device-resident sampling/feedback and fair scheduling.
- Resident/streamed weights, elastic fit, long context, real
  low-bit codecs/KV formats and SSD execution as qualified. Compare
  equivalent source/quality; do not conflate native arithmetic or
  normalized output with independent numerical equivalence.
- Close actual original Qwen source/capability and matched optimized
  vLLM performance gates. No graph compiler required in this phase.

Owners: [model execution](model-execution/TODO.md),
[backend parity](cpu-gpu-optimization/BACKEND_PARITY.md),
[optimization](cpu-gpu-optimization/TODO.md),
[numerics](numerics-and-context/TODO.md),
[serving/batching](serving-and-speculation/BATCHING_AND_PAGED_STATE.md).
Use [measured baseline](../docs/CURRENT_BASELINE.md) and retained
negative-result records; historical tiny-request ratios are not the
current performance target.

## 4. CUDA — NVIDIA parity

A1 executes NVIDIA work; L5 remains sole source author. Revalidate
live source, available physical devices and applicable existing
qualification. Close deterministic C4/B8 identical-lane divergence,
independent populated all-state and missing approved active-context/
2B reference requirements where still open. Preserve already accepted
ordinary and paged source paths and exact state/numerical boundaries.

Promote owned cuBLAS/cuBLASLt through existing geometry/physical
owners; native tensor-core/CUTLASS, FlashAttention/FlashInfer where
measured. Reuse general ROCm primitives, specialize actual CUDA
attention/paging/batching/feedback and graph amortization. Public
graph serving remains Native until new representative measured gain
justifies complexity. Compare optimized matched vLLM on approved
devices and feasible sources, contexts and concurrency. Expand quant
and residency only with actual source and resource qualification.
Owners: [model execution](model-execution/TODO.md),
[optimization](cpu-gpu-optimization/TODO.md),
[numerics](numerics-and-context/TODO.md),
[serving](serving-and-speculation/TODO.md).

## 5. Vulkan — native parity and portability

Reuse typed shared operations and physical owners; actual source-real
recurrent/KV state, prefill/decode/cohort and resource safety before
parity. Evaluate qualified native cooperative-matrix (VK_KHR and
vendor variants), portable compute, mature quantized and attention
primitives with file-level licensing and layout audit. No fictional
universal Vulkan BLAS. Compare matched real Vulkan baselines (e.g.
llama.cpp/ggml); no nonexistent vLLM Vulkan comparison. Expand devices
and platforms with actual backend and packaging qualification.
Owners: [optimization](cpu-gpu-optimization/TODO.md),
[model execution](model-execution/TODO.md),
[platform](platform-and-release/TODO.md).

## 6. Optional compiled execution providers — after native parity

Use existing closed-region/whole-model seam; programmatic native
semantic region construction before mandatory graph export. MIGraphX
on HIP and TensorRT on CUDA: qualify actual supported closed dense/
FFN/encoder or other useful model regions, external device argument/
stream/context ownership, prepared shape/profile/engine cache,
memory admission and native-vs-compiled full-model performance.
IREE: HAL interop and actual target execution, especially Vulkan.
ONNX Runtime: authenticated graph/external weights through typed
source/region/numerical/effect preparation; explicit admitted I/O
binding/materialization for supported encoder/vision/audio/embedding
and conventional models. Other graph providers only for concrete
consumers. No hidden external model engine or opaque service posing
as a native backend. Bounded compile/autotune caches; source/layout/
shape/quality/device/cost compatible selection before work, actual
completion and fail-closed unknown work. No native dependency on
graph import/SDK. Exit by actual supported consumers and measured
benefit or specific recorded unavailable scope/owner deferral.
Owners: [composition/region contracts](pipeline-composition/REGIONS_AND_PROFILES.md),
[pipeline TODO](pipeline-composition/TODO.md),
[model execution](model-execution/TODO.md),
[platform](platform-and-release/TODO.md).

## Further native breadth and cross-cutting work

- Model/source expansion: CPU/reference truth first, immutable
  admitted source binding, registered native family/task/codec
  execution, no silent lower precision. Dense/hybrid/MoE, Gemma4,
  sparse/indexer/recurrent/lookup/expert tiers, derived codecs with
  distinct quality contract. ASR/TTS, image/video, embeddings,
  decisions and adapter support. [Model execution](model-execution/TODO.md),
  [acquisition](model-acquisition/TODO.md),
  [multimodal](multimodal/TODO.md).
- Shared memory and topology: elastic physical fit, bounded async SSD
  window/parameter/expert/lookup/state/media policies, live full
  continuation and opt-in secure persistence. Local CPU/GPU/NPU
  heterogeneous split, multi-GPU and authorized distributed transport/
  placement, tensor/expert/context/pipeline and prefill/decode splits
  only after actual state/transport/cost proof.
  [Memory](memory-and-streaming/TODO.md),
  [distributed execution](distributed-execution/TODO.md).
- Serving and task/control expansion: target-authoritative MTP/draft,
  RNG/grammar/reasoning/tool/sampling compatibility, multi-model
  residency/replicas/hot reload/QoS, embeddings/structured outputs,
  realtime media and application pipeline support. No tool privileges
  from generated data. [Serving](serving-and-speculation/TODO.md),
  [programmable service](programmable-service/TODO.md).
- Platform and release: feature isolation, native links/builds,
  installers, source/license/NOTICE/SBOM, bounded inputs, auth/privacy,
  actual device support, scoped external release. Maintain desktop
  foundations without delaying Linux parity. [Platform](platform-and-release/TODO.md),
  [release gates](RELEASE_ACCEPTANCE_GATES.md).

## Acceptance and engineering cadence

Follow AGENTS.md. Match real model/revision/tokenizer/source, precision
or declared qualified quality, prompt population, actual context/output,
offered concurrency, device/driver, capacity and optimized provider
settings. [Workload policy](../../tools/serve-workloads/README.md)
owns current numeric matrix; Micro/Short diagnostics, Medium/Long/
Extended primary. Natural EOS, actual tokens/time, TTFT, decode/ITL,
tail latency/goodput/fairness, memory/fit and failures. Raw results
and equal-output estimate separate. Early qualified matched feedback
before exhaustive campaign, not a universal parity claim. Software
policy refusal is not a performance result.

Preserve source/reference/explicit native arithmetic, full-logit/all-state
and independent quality checks in their proper scopes, admission,
lifetime and cancellation. Real physical completion before publication
or retirement; no new unsafe defaults. Small net-positive improvements
can compose; keep correct reusable dormant primitives after a rejected
selector. No extra framework or per-helper bureaucracy. Substantial
coherent verified signed implementation units, one integration owner
and mandatory private-network final assembled gate. No unauthorized
host changes, acquisition or push. No new runtime test claimed for
documentation-only consolidation.

## Plan crosswalk

Historical P00–P23 and S0/H/MM/SSD experiment/gate IDs remain provenance
and acceptance vocabulary, not a separate roadmap. The old master,
phase ordering and dated handoffs are recoverable via the
[retired context index](../archive/2026-q4/RETIRED_CONTEXT.md).

| Original scope | Current owner |
| --- | --- |
| P00–P01, P04–P05, P06–P08 | Shared [pipeline](pipeline-composition/TODO.md), [optimization](cpu-gpu-optimization/TODO.md), [model execution](model-execution/TODO.md), [platform](platform-and-release/TODO.md) |
| P02, P03 | [Numerics](numerics-and-context/TODO.md), [acquisition](model-acquisition/TODO.md) and actual model/source owners |
| P09–P10, P15–P16 | [Serving](serving-and-speculation/TODO.md), [memory](memory-and-streaming/TODO.md), [programmable service](programmable-service/TODO.md) |
| P11–P14, P17 | [Model execution](model-execution/TODO.md), [optimization](cpu-gpu-optimization/TODO.md), [memory](memory-and-streaming/TODO.md) |
| P18 | [Multimodal](multimodal/TODO.md), [pipeline](pipeline-composition/TODO.md) |
| P19 | [Distributed execution](distributed-execution/TODO.md) |
| P20–P23 | [Optimization](cpu-gpu-optimization/TODO.md), [platform](platform-and-release/TODO.md), applicable owners |
| UX and PS | [CLI/routing](cli-device-routing/TODO.md), [programmable service](programmable-service/TODO.md) |
| Fabric E01, E05–E07 | [Model execution](model-execution/TODO.md), [numerics](numerics-and-context/TODO.md), [optimization](cpu-gpu-optimization/TODO.md), [memory](memory-and-streaming/TODO.md), [serving](serving-and-speculation/TODO.md) |
| Fabric E02–E04 | [Serving](serving-and-speculation/TODO.md), [memory](memory-and-streaming/TODO.md), [model acquisition](model-acquisition/TODO.md) |
| Fabric E08–E09 | [Multimodal](multimodal/TODO.md), [pipeline composition](pipeline-composition/TODO.md), [distributed execution](distributed-execution/TODO.md) |
| Fabric E10 | [Optimization](cpu-gpu-optimization/TODO.md), [model execution](model-execution/TODO.md), [platform and release](platform-and-release/TODO.md) |
| Original acceptance references | [Stage-0 gates](INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md), [experiments](EXPERIMENT_PROGRAM.md), [traceability](REQUIREMENTS_AND_TEST_TRACEABILITY.md), [release gates](RELEASE_ACCEPTANCE_GATES.md) |

These references preserve design and independently scoped tests.
Every detailed open item remains in its owner, with no inferred
completion from the consolidation.
