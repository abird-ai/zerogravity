# ZeroGravity — implementation plan

Author: Project owner
Owner: @pvl
Updated: 29 December 2026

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

Stages 1 and 2 established one Rust engine and its product interfaces.
**Stage 3: implement across the full [Qwen CPU and ROCm target](#qwen-cpu-and-rocm-performance-target) first.**
Complete the shared execution and serving gaps across 3a/3b before the
benchmark campaign. Numerical agreement, physical ownership, product
eligibility and competitive performance are separate decisions.

| Stage | Status | Remaining work |
| --- | --- | --- |
| 1. Shared foundations | Accepted in scope | Extend the existing source, operator, state, scheduler and physical owners for real consumers |
| 2. Product/control | UX-11D and PS-F1/F2/F3 accepted in scope | Maintain unified SDK/CLI/TUI/Web/serving; qualify later programming and lifecycle features separately |
| 3a. Native quantized execution | **Active** | [Scaled NVFP4 private CPU delivery through 16K](model-execution/TODO.md#execution-foundations). Wider source, context and backend gaps remain |
| 3a. Exact execution | Private BF16 CPU K=0 control checked | [Further K=0 algebra by manual selection](cpu-gpu-optimization/EXACT_EXECUTION.md). Speculation is independent and deferred |
| 3a. Prefix reuse and retention | Parked after H8g | Independent GPU/RAM/SSD eviction, broader reuse and elastic fit |
| 3b. Linux ROCm parity | Shared implementation on X2 gfx1151 | Packed prefill/decode, qualified contexts, larger BF16 regions and native MoE; compare after implementation |
| 4. Linux CUDA parity | Working paths; incomplete | Close numerical, state and lifecycle gaps before matched optimization on A1 |
| 5. Linux Vulkan parity | Early execution | Qualify real-model state and generation, then competitive native performance |
| 6. Optional compiled providers | Later | Adopt MIGraphX, TensorRT, IREE or ONNX Runtime only for measured benefit under the same owners |
| Model and task breadth | Partial foundations | Qualify each source, task, modality and backend independently |
| Distributed execution | Deferred | Prove placement, transport, state ownership and cost before expansion |

29 Dec owner update: retain existing BF16 results, but pause individual
benchmark campaigns. Serialize builds, acquisitions and physical runs.
Backend order sets priority, not a dependency between implementations.
Independent authorized work can proceed with explicit owners and
available capacity. [TODO.md](TODO.md) resolves priorities and holds.
Windows/macOS foundational builds, dependency/link isolation, installers
and already accepted native smoke checks remain maintained; defer
desktop feature expansion. Gemma 4 remains the later model expansion
priority, not a blocker for current Qwen parity.

### Model and source priorities

Native Hugging Face/Safetensors with verified source roles, indexed
shards, tokenizer/config/processor and BF16/F16/F32 is primary. GGUF
with its own exact metadata, quantization and codec semantics is also
primary. Q8, Q4, Q2 and Q1 are independent targets. Preserve existing
qualified source artifacts and codec regressions; no silent conversion.
ONNX and compiled imports are optional interoperability and acceleration,
not dependencies of native execution.

Original Qwen3.5 0.8B/2B and Qwen3.8 27B remain the first performance
family. Use the small models for feedback and the large model for
residency and throughput. Qwen4-35B-A3B ordinary text precedes
Qwen3.8-Flash-Next, drafts, MTP and vision. A working private CPU
path does not qualify those extensions or public serving.

For [model breadth](../../docs/MODELS.md#model-roadmap), build on
Gemma 4 E2B's bounded text and audio diagnostics and the synthetic
BERT embedding path. Gemma 4 26B-A4B/31B, DeepSeek, GLM, Llama,
Mistral and other families need their own trained-source checks.
Compose shared primitives from actual roles, geometry and state layout;
do not create per-size engines. A recognized format, downloaded file or
mock task never implies model support.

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
[Public text routes](../../docs/MODELS.md#text-generation) include
original BF16 Qwen3.5 0.8B/2B on ROCm and CUDA, and Qwen3.8 27B on
ROCm only. Selected GGUF files have CPU `run` and `serve` or GPU
`serve` support. The Vulkan smoke test is not a public route.

## 3. Native execution and Linux ROCm parity

### Qwen CPU and ROCm performance target

**Beat the matched baseline for every prompt length and concurrency**, not
just on average. Apply each row to Qwen3.5 0.8B, Qwen3.5 2B, Qwen3.8 27B
and Qwen4 35B-A3B. This is a goal, not a claim of current support.

| Execution | Weights | Baseline to beat |
| --- | --- | --- |
| CPU | Original BF16 | llama.cpp CPU and/or vLLM CPU on matching weights |
| CPU | GGUF Q8, Q4, Q2 and Q1, each separately | llama.cpp CPU on the same file; also compare vLLM CPU where compatible |
| ROCm | Original BF16 | Optimized vLLM ROCm |
| ROCm | GGUF Q8, Q4, Q2 and Q1, each separately | llama.cpp HIP on the same file |

**Optimize shared operations, not individual models.** The matrix defines
what to measure, not how many implementations to build. Current and future
models composing the same operations must automatically inherit applicable
optimizations without model-specific switches or duplicated wiring.

- Keep model semantics in model crates. Implement each improvement once in
  the shared layer that owns it: operators, layouts, scheduling, memory or
  execution. Share algorithms and contracts across CPU and GPU; specialize
  only the hardware-dependent work in backend kernels.
- Select by actual operation, shape, layout, encoding, numerical contract
  and device capability, never model name, parameter count or benchmark.
  Prefer small composable primitives and direct APIs. Avoid parallel paths
  and abstractions that add hot-loop dispatch, copies or allocations.
- Check representative consumers across models, formats and backends for
  benefits and regressions. Reuse [qualified primitives](cpu-gpu-optimization/BACKEND_PARITY.md#reusable-optimizations-by-backend),
  not performance claims: new sources still require correctness, resource
  and workload qualification. Keep measured exceptions narrowly scoped.

**Implementation first** · [40-combination tracker](model-execution/TODO.md#qwen-execution-matrix)

1. Close shared gaps across the matrix: packed GPU prefill and decode,
   ordinary GPU GGUF beyond 512 **including output**, original BF16 CPU
   and wider prefill, and native Qwen4 MoE on both backends. Bind real
   mixed encodings, split files, indexed originals and all required roles.
   A larger buffer or diagnostic context alone never lifts a public limit.
2. Batch related implementation and verification. Reuse representative
   real inputs and existing checks for arithmetic, quality, state, rollback,
   admission, cancellation, physical completion and ordinary delivery.
   Include the SDK, `run`, `serve`, discovery and user docs in the same
   implementation phase. Private test paths alone are not delivery.
   No per-cell implementation, fixture suite, receipt or progress pin.
3. Start performance benchmarking **only after** the implementation gaps
   across all 40 are closed and the assembled paths qualified. A blocked
   source, provider or fit stays open; advance independent implementation
   instead of tuning the available subset. Then investigate losses in the
   common owners and rerun affected workloads together.

**Measurement and acceptance**

- Cross actual prompt lengths with concurrent requests. Start with the
  [workload profiles](../../tools/serve-workloads/README.md), then cover
  intermediate lengths, short and long tails, and the full range from C1
  through saturation, including non-power-of-two counts and mixed lengths.
  C1/C8 and selected context sizes are checkpoints, not the finish line.
- Compare completed requests with matched hardware, budgets, prompts,
  cache policy and output work. Require repeatable end-to-end wins. Report
  TTFT, prefill, decode, observed ITL, end-to-end throughput, latency and
  memory fit separately. Preserve numerical, quality, state and lifecycle checks.
- Track results by model, backend, exact source/quantization, prompt size
  and concurrency. No averaging away losses or extrapolating from sampled
  cells. Ties, missing checkpoints or providers, admission limits, incomplete
  runs and unmatched output lengths are not wins. Report CPU offload; it
  does not establish an all-GPU comparison.

### 3a. Exact execution

The [ordinary BF16 CPU control and measured reductions](cpu-gpu-optimization/TODO.md#exact-algebraic-execution)
stand independently. Further [exact algebraic research](cpu-gpu-optimization/EXACT_EXECUTION.md)
is parked until explicitly selected. When requested, begin directly on K=0
with full logits and committed state. Distinguish terminal greedy decisions
and reversible storage from strict arithmetic reduction.

[Speculative verification and trained K=1 MTP](serving-and-speculation/TODO.md#exact-speculative-baseline)
have private CPU results. Further MTP, suffix, external draft and seeded
work is independent and deferred. Compare combined execution only after
each path has its own baseline. Default routes are unchanged.

### 3a. Quantized execution

**Direct CPU execution matched Haswell on [AXERA Qwen3.5 2B NVFP4](model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#axera-qwen35-2b-nvfp4).**
The separate scaled readout also works in the [private CPU worker](model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#private-axera-cpu-serving).
Delivered text matched Haswell through 16K. No public or GPU route. The
[execution checklist](model-execution/TODO.md#execution-foundations)
owns acceptance criteria and remaining work. A verified
[kernel](../../docs/KERNELS.md) does not qualify a checkpoint.

| Path | Qualified result | Boundary |
| --- | --- | --- |
| [Qwen3.5 CPU GGUF](model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#ggml-cpu-default) | Every logit and decision matched batched llama.cpp: 0.8B Q4_K_M and Q8_0 at 1K/2K; [2B Q8_0](model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#unsloth-2b-q8_0-at-8k-and-16k) at 8K/16K | Keep ReferenceV1 for checkpoint and GPU controls. Earlier speed tests trailed llama.cpp. |
| [Qwen3.5 GPU GGUF](model-execution/evidence/ROCM_GGUF_MATRIX_2026-12-14.md) | Resident packed ROCm prefill and decode on 0.8B Q4_K_M and Q8_0; selected mixed Q4_0 files also serve on GPU | [Ordinary gfx1151 serving](serving-and-speculation/TODO.md#serving-and-speculation) delivered 4,088 + 8 on Q4_K_M/Q8_0. Other GPU GGUF backends stay at 512. No general quality or parity claim. |
| [Qwen4 Q4](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#multi-batch-sparse-continuation) and [Q8](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-text-composition) | X2 CPU: both matched Haswell through natural stop. Private SDK passed with opt-in retained Q4 and streamed Q8 at 3 GiB. | Both matched Haswell through 2,090 consumed tokens, past the sparse cutoff ([Q8 replay](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-sparse-prefill-and-retry)). [Q8 state](model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-sparse-state-replay) matched on captured layer inputs only. See [ordinary CPU and ROCm delivery](serving-and-speculation/TODO.md#serving-and-speculation) for current scope. |
| [Surogate dynamic FP8](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#segmented-8k-replay--22-dec) | L5 CPU: Rust matched ordered PyTorch on 106 greedy readouts (8,188 prompt IDs) and sampled state through 8,293 consumed IDs. [Verified source](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#verified-cpu-preparation--23-dec) and [Qwen session](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#model-owned-session--23-dec) on the [private SDK worker](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-worker-startup--23-dec): [1,005- and 122-ID requests](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#mixed-length-sdk-requests--23-dec) together at 2 GiB, prefill cancellation and [peer refusal with exact retry](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#sdk-host-pressure--23-dec). [Private HTTP](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-loopback-completions--23-dec) at 2 GiB: [1K input](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-http-under-load--23-dec), [7,680-cap retry](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#large-output-reservations--23-dec) (three tokens before stop) and [576 generated tokens](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#sustained-http-output--23-dec) (stream survived peer disconnect and matched isolated JSON). [SDK and HTTP discovery](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-cpu-capabilities--23-dec) agree on the loaded model and limits. | [CPU run and serve](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#cpu-product-eligibility--23-dec) refuse before opening weights. At 2 GiB, [two short requests on eight cores](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#eight-core-sdk-fit--23-dec) passed but [two 8,064-token drafts](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#overlapping-8k-drafts--22-dec) did not fit. [32-row retrieval](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#32-row-retrieval-under-load--23-dec): FP8 and BF16 followed Cedar’s code and position changes. Both FP8 pairs matched isolation. [Private CPU](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#anchored-split-and-longer-sdk-context--24-dec): 2,496 + 64 at 1.5 GiB; [8,128 + 64](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#shared-qkv-and-eight-position-attention--26-dec) and [two concurrent 1,984 + 64 requests](model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#concurrent-2k-delivery--26-dec) at 2 GiB. Separate `bmm` control; native chat framing and stop differ. |
| [GGML formats](pipeline-composition/FORMATS.md) | CPU dots for 24 weight types without external scales; separate scaled projection and lookup controls | [Published F8_E4M3 tensors](model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md#published-gguf-f8_e4m3) matched Haswell, not model execution. Both formats need device consumers. Q8_1/Q8_K are activation partners. |

Use shared native operators. Inspect llama.cpp/GGML and vLLM first;
reuse or port compatible kernels with attribution, preserving arithmetic,
admission and completion. Do not silently convert weights. Extend
real-source coverage and qualify ROCm and CUDA independently. Reuse
the [existing checks](model-execution/TODO.md#quantized-execution--13-dec).
See the [optimization owner](cpu-gpu-optimization/TODO.md#quantized-rocm-and-qwen4-35b-a3b)
and [measured wins and gaps](../docs/CURRENT_BASELINE.md).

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

This lane is parked. When selected again, follow the retention queue:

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

A diagnostic win does not change production defaults. Preserve physical
fit, authorization, actual completion, cancellation, root and reader
safety and recompute equivalence. Revisit rejected candidates only
when the workload or cost changes.

### 3b. Linux ROCm kernel campaign

X2 gfx1151 first, other AMD only when qualified and authorized.
The [uncached BF16 comparison](../docs/CURRENT_BASELINE.md#where-performance-stands)
shows why workload matters: 2B led vLLM in throughput at 2K/8K and
trailed at 1K on 11 Dec. The [29 Dec C8 regression](../docs/CURRENT_BASELINE.md#catalogue-recovery)
was a fallback on a rebuilt rocBLAS catalogue. Authenticating its
reindexed solutions gained 13–28% untraced, 23–42% traced.
[Unpadded decode](../docs/CURRENT_BASELINE.md#unpadded-decode) then led
vLLM in raw throughput on all four 2B C8 cells in both orders.
[Current C1/C8](../docs/CURRENT_BASELINE.md#four-model-comparison-scope)
reaches 16K on both small models. The old 0.8B C8 Medium first-text gap
reversed on the measured waves. Retain length guards; singleton and
Long first-text deficits, Auto prefill variation, larger models, longer
contexts and the quantized HIP gap remain.
Preserve existing packed GDN, exact/reference vs native projections,
compact device feedback, resident source/workspace reuse, direct
compact paged attention/append, guarded aligned prefill, cohort
ownership and all accepted/rejected results.

- After implementation, measure TTFT/prefill and decode/ITL across the
  full prompt and concurrency range. Optimize large wall-time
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
- Close source and execution gaps for the [Qwen performance target](#qwen-cpu-and-rocm-performance-target).
  Reduce 27B BF16 first-text cost and preserve small-model gains. Qualify
  more GGUF sources and contexts beyond the bounded 4K gfx1151 route,
  and qualify Qwen4 MoE on original and quantized sources separately.
  Missing routes and non-fitting cells stay open; no graph compiler
  required in this phase.

Owners: [model execution](model-execution/TODO.md),
[backend parity](cpu-gpu-optimization/BACKEND_PARITY.md),
[optimization](cpu-gpu-optimization/TODO.md),
[numerics](numerics-and-context/TODO.md),
[serving/batching](serving-and-speculation/BATCHING_AND_PAGED_STATE.md).
Use [measured baseline](../docs/CURRENT_BASELINE.md) and retained
negative-result records; historical tiny-request ratios are not the
current performance target.

## 4. CUDA — NVIDIA parity

A1 is the source host. NVIDIA execution still needs authorization.
Revalidate live source, available physical devices and applicable existing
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
  distinct quality contract. Embeddings, reranking, classification,
  vision, audio, ASR/TTS, image/video and adapters.
  [Model execution](model-execution/TODO.md),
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
- Serving and task/control expansion: broader continuous batching,
  fairness and cancellation, target-authoritative speculation (MTP,
  drafts and lookup), RNG/grammar/reasoning/tool/sampling compatibility,
  multi-model residency/replicas/hot reload/QoS, structured outputs,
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
and equal-output estimates separate. Follow the [Qwen campaign order](#qwen-cpu-and-rocm-performance-target)
and its backend-specific baselines. Report losses and missing comparisons.
A software refusal, diagnostic replay or lifecycle test is not a
performance result.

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
