# ZeroGravity — comprehensive handoff through planned rocBLAS workspace

**8 December 2026 · accepted implementation a2a0a0276fc5a44810feec39632e44ba1ed90b56 · L5 main**

This requested navigation and recovery snapshot extends the full original
design and all preserved project history through the completed X2-04
provider-workspace milestone. The accepted upload, authentication, compiler
and cohort changes are included. The immediate next unit is X2-05, not
recovery of the historical uncommitted resident-upload candidate.

[History, source/specification inventory and open-work concordance](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md) ·
[Copyable takeover prompt](NEXT_AGENT_2026-12-08_PROVIDER_WORKSPACE.md) ·
[Measured baseline](CURRENT_BASELINE.md) ·
[Historical limitations and opportunity audit](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md) ·
[Live owning checklist](../plans/model-execution/TODO.md#8-dec--host-prioritized-performance-revisit-queue).

## 0. Exact checkpoint and recovery

- Both L5 and X2 independently verified at a2a0a027, existing main,
  one worktree, empty staged and unstaged diff and no untracked source.
  The implementation is signed. Cryptographic signature verification
  reports a good ED25519 signature; allowed-signers file is absent,
  so principal/trust verification is not established. Do not change trust.
- 1,224 commits reachable from accepted implementation; L5 local
  origin/main remains 9ff56b978431f86726d4fd79a8f8f683c83dd2bf
  (40 commits behind). X2's tracking ref is older; it is not the
  publication authority. No remote query or push in this handoff.
- X2 idle: 259,776,512 bytes, GPU busy 0, no KFD owner. No source
  recovery patch required. Older RESIDENT_UPLOAD_CANDIDATE patch
  is history, superseded by selected d21c720a and subsequent work.
  Do not reapply it. No new inference or benchmarks in this handoff.
- Latest physical evidence independently reread: 1,400 workspace queries
  (58 positive/1,342 unchanged status); all executed wide-solve cells
  exact, short views refused; table17 with 14/16 prepared entries.
  Ten state/logit witnesses per original0.8B/2B/27B; small-model
  digests compared against prior accepted logs, 27B prior B2/B4/B8
  comparison records retained in final-run.log and model-replay.sh.
  Normal/tight SDK 27+24 requests (18+16 timed), original exact IDs.
  All13 workspace phases and final affected source/GPU rerun passed.
  No new unknown-completion injection. No implementation change is
  required to accept that completed work.
- This document and its companion are documentation-only, created after
  the verified implementation. The landing documentation commit is
  not a new numerical baseline. Use its ancestry, not a hard-coded
  equality requirement, to take over future newer work.

Read-only preflight on **both** L5 and X2:

    cd /home/pvl/spaces/abird/src/zerogravity
    git status --short --branch
    git rev-parse HEAD
    git diff --cached --stat
    git diff --stat
    git worktree list
    git merge-base --is-ancestor a2a0a027 HEAD
    git log --oneline a2a0a027..HEAD

Inspect any newer or unrelated changes; preserve them and their staging.
Do not reset, clean, stash, create branches/worktrees or alter remotes.
Never infer an active job was transferred from a conversation excerpt;
query the actual owned job and result. Do not cancel another owner's work.

## 1. Reading order — from original design to live execution

1. [AGENTS.md](../../AGENTS.md) in full; [plan rulebook](../plans/README.md)
   and active ownership/delivery order in [queue](../plans/TODO.md).
   [Full ordered implementation plan](../plans/FULL_IMPLEMENTATION_PLAN.md),
   especially Delivery order and ROCm/CUDA/Vulkan. Live source, executed
   results and owning TODOs outrank dated status or prompts.
2. This handoff in full, then
   [complete history and specification concordance](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
   in full. Read [CURRENT_BASELINE](CURRENT_BASELINE.md), especially
   every 8 Dec entry from latest rocBLAS down through shared parallel
   shard authentication, then original prefill/cached decode and the
   separate matched vLLM comparator entries. The baseline is cumulative
   evidence, not a set of current selectors.
3. Read [the recovered opportunity audit](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md)
   in full; it preserves actual measured losses, untested restrictions,
   incomplete comparisons, superseded failures and hardware-dependent
   resume conditions. Follow the [live X2 queue](../plans/model-execution/TODO.md#8-dec--host-prioritized-performance-revisit-queue).
   X2-01/02/03/04 are done; next X2-05.
4. Read [previous resident-upload handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md)
   and its [complete cold-load history](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md).
   Their original design, earlier product, history, specification inventory,
   source map and execution recipes are retained. Their uncommitted
   candidate, stop/resume and old next-step instructions are superseded.
   Then [prefill/submission](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md)
   and [history](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md),
   [staggered K/V](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md)
   and [history](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md),
   [cached decode](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md),
   [desktop](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md)
   and [history](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md),
   [native transfer recovery](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md)
   and [full beginning-to-November history/spec inventory](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md).
   Their linked older handoffs, design records, ledgers and archives
   are integral parts of this record, not optional replacements.
   The companion maps all 1,224 reachable commits without overlapping
   ordinal intervals or losing earlier steps.
5. Read complete owning TODOs: [model-execution](../plans/model-execution/TODO.md),
   [cpu-gpu-optimization](../plans/cpu-gpu-optimization/TODO.md),
   [numerics-and-context](../plans/numerics-and-context/TODO.md),
   [memory-and-streaming](../plans/memory-and-streaming/TODO.md),
   [serving-and-speculation](../plans/serving-and-speculation/TODO.md).
   Read linked specifications and archived completed work as relevant.
   All other active/icebox/closed lanes and their original files appear
   in the companion. Do not reopen an older completed checklist item
   because a historical paragraph still describes it as pending.

## 2. Original design, scope and architectural invariants

The original 10 Oct [master plan](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md),
[vision](VISION_SCOPE_AND_PRINCIPLES.md),
[final architecture review](../archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md)
and [reconciliation and authority](../archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md)
define the product: a native Rust mathematical engine and common execution
fabric, faithful source semantics, local inference across hardware, simple
product interfaces, low marginal cost for new models/devices, and eventually
programmable, elastic and distributed execution. Not a collection of separate
model engines or a thin Python/ONNX wrapper.

- **Semantic model vs prepared execution:** source authenticates config,
  tokenizer/processor, weights, original tensor roles/axes/layout and numerical
  contract. A shared semantic program and prepared closed regions express
  math, state and effects; native/compiled executables are capability-dependent
  lowerings. Fusion must preserve escaping values, order, rounding and effects.
  Compiler IR is transient. Task/pipeline control is not another token scheduler.
  [Semantic IR](SEMANTIC_IR_AND_COMPILER.md) ·
  [minimal spine](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md) ·
  [composition](COMPOSITION_AND_EXTENSION_CONTRACTS.md) ·
  [crate ownership and names](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md).
- **One source owner:** HF is distribution; Safetensors/GGUF are separate
  representations. Original HF/Safetensors primary, independent GGUF codecs,
  derived quantizations separately qualified; Q8/F16 preferred when requested,
  not a substitute for the BF16 workload. No mandatory external model export,
  silent quantization or remote model code. Immutable original source held
  descriptors, complete index/header closure, source identity, exact member/range
  and whole-file/extent SHA checks; an identity/hash is not permission or backing.
  [Model semantics](MODEL_SEMANTICS_AND_COMPATIBILITY.md) ·
  [formats](FORMATS_QUANTIZATION_AND_LOADING.md) ·
  [immutable sharded source spec](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md) ·
  [derived quantization](DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md).
- **One complete private StateRoot:** KV, Conv, GDN/recurrence and position agree
  at a causal frontier. State is private per session; commit all domains before
  exposing committed output. A device event or zero frontier does not prove
  published or zero state. Withheld/cancelled/speculative work preserves prior
  root. Prefix/fork/restore require retained compatible owners, generations,
  all state domains and original numerical semantics.
  [State transactions](STATE_CACHE_AND_TRANSACTIONS.md) ·
  [failure semantics](INVARIANTS_AND_FAILURE_SEMANTICS.md) ·
  [hybrid and drafter semantics](EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md).
- **Physical ownership:** ResourceArbiter accounts for unique device/host
  backing, context/code/compiler, transfers, scratch, retained roots and actual
  overlap; shared/UMA backing not double-counted. Exact original lease and
  stream authorization. Actual completion before reusing storage; unknown
  submission fences/quarantines original resources, no retry/fallback that
  could mutate a published root. Fair worker, real independent rows, no
  fictitious padding requests; cancellation and retirement join.
  [Async resource commands](ASYNC_RESOURCE_COMMAND_IR.md) ·
  [memory and I/O](MEMORY_RESIDENCY_AND_IO.md) ·
  [backend contract](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md) ·
  [scheduling](SCHEDULER_BATCHING_AND_SPECULATION.md).
- **One runtime/control surface:** Service/Client/Rust SDK, CLI/TUI/Web, public
  OpenAI-compatible listener and native MCP operate on the same original owners.
  Control receipts, actual inference and transfer operations retain identity
  across reconnect; grants are explicit and separate. Discover/inspect/preview,
  acquisition consent, load, route selection, activate and serve are different
  operations. Do not silently embed after an attachment refusal or duplicate
  service/model owners. [API and protocols](../plans/programmable-service/API_AND_PROTOCOLS.md) ·
  [routing](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md) ·
  [zero-config CLI/API](ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md).
- **Architecture extensions:** v4.1 minimum execution granularity, v4.2
  independent compute/weights/state/cache placement and authenticated movement,
  v4.3 model routing/residency/product, v5/5.1 genuine multimodal tasks,
  verifiable assemblies, rational media clocks, QoS, rollback and backpressure.
  [Distributed placement](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md) ·
  [multimodal v5](UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md) ·
  [v5.1](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md) ·
  [assemblies](VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md) ·
  [real-time QoS](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md).
- **Correctness first, pragmatic performance:** vLLM is the workload comparator,
  not a universal numerical oracle. Preserve same-contract references and
  physical qualification. Clean reusable primitives may be dormant after
  a losing A/B; remove losing production wiring, not correct useful mechanisms.
  Use simple Rust, static dispatch/borrowed data/zero-cost abstractions where
  natural; avoid speculative indirection and test bureaucracy. Optimize actual
  hot costs and delivered work, not kernel counts alone. [Numerics](NUMERICS_QUALITY_AND_BENCHMARKS.md) ·
  [gfx1151 contract](GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md) ·
  [goodput](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md) ·
  [correctness policy](../plans/numerics-and-context/CORRECTNESS_POLICY.md).

Original requirements/proposals/open questions, P00–23 phases, H01–86
hypotheses and release gates remain in the original
[traceability](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md),
[implementation roadmap](../plans/IMPLEMENTATION_ROADMAP.md),
[experiments](../plans/EXPERIMENT_PROGRAM.md),
[integrated gates](../plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md) and
[release acceptance](../plans/RELEASE_ACCEPTANCE_GATES.md). Do not confuse
historical hypotheses with qualified product claims.

## 3. History from the beginning — exact coverage, including limits

The [previous 8 Dec handoff §3](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md#3-history-from-the-beginning-including-the-preservation-limits)
records the pre-rewrite CPU/GPU milestones, October decisions and each later
implementation phase. The preceding resident-upload companion preserves ordinals 1,203–1,211;
its documentation landing is ordinal 1,212. The new companion covers
1,213–1,224, rechecking all ancestor/count boundaries. Earlier records
preserve 1–1,202 via their non-overlapping appendices.
The original October register, master handoffs and historical design snapshots
remain readable with the exact commands in the companion.

Early history cannot be claimed fully recovered verbatim: the original
rewritten 33-node graph, later 129/191-source aggregates, the complete 70
deleted reports and exact H15 title/evidence were not recovered. The earlier
94-source/13-appendix/three-snapshot aggregate and later decision/owner
records survive. Retain these limits; do not invent the missing content.
The 17 Oct recovered decision register contains 70 user decisions,
96 proposals and 74 questions, not 240 accepted requirements.

Chronological spine (full steps, quantitative details, design decisions,
failed/rejected experiments and remaining work in the linked records):

| Period | Delivered scope and source of detail |
|---|---|
| 10–22 Oct | Architecture review and original Rust/Nix bootstrap, GGUF and real HF config/tokenizer, CPU correctness, P07-A–G3b resource/async/safety and H1–H25 GPU operator and state qualification. [Beginning-to-current chronology](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md#beginning-to-current-chronology). |
| 23 Oct–3 Nov | Source-derived execution, single-binary product, device/context admission, fabric transition S/F and bounded Q0/Q1/Q2 at 8c43844. [Transition contracts](../plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md), [feature parity](../plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md). |
| 5–20 Nov | Populated HIP/27B, source windows and real lifetime/budget repair, CUDA B2/B4/B8, GDN/attention, paged KV/COW and refill. [Completed HIP archive](../archive/2026-q4/plans/populated-hip-serving/TODO.md), 14–20 Nov handoffs in companion inventory. |
| 21–25 Nov | Typed failures, exact source materialization, closed regions, prepared resources/state/observations, bounded Phase 1 exit; matched performance trials. [Phase 1 exit](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md). |
| 25–28 Nov | Shared CLI/TUI/Web/UX; OA compatible supported-subset serving, OA-4B jobs, OA-7D learned transcription, OA-7E translation, text Realtime, P3A/B/C optimized comparisons. [OA-7D handoff](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md), [UX11D](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md). |
| 28–30 Nov | PS-F1/F2/F3 bounded service/SDK authoring/activation and M1/M2 authenticated MCP/native attachment; exact transfers, cancellation and receipt ownership. [Programmable stack](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md), [native transfers](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md). |
| 30 Nov–3 Dec | Attached UIs, original host controls, portable artifact/cache/transport, Darwin exact names/APFS and cross-platform release foundations. [Desktop pack](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md). |
| 3–7 Dec | Hosted desktop qualification, Linux-first delivery, CUDA provider/numerical improvements, X2 original 0.8B/2B cached decode and staggered K/V. [6 Dec](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md), [7 Dec](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md). |
| Early 8 Dec | Exact cyclic pair, native GDN, shared prefill/attention grids, packed edges, pitched head, FP32 pairs and narrow prefill; 2B actual P8 1066/D8 380. [Previous 8 Dec pack](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md). |
| Later 8 Dec | Root device clears; README roadmap/SVG; rejected stock selector; shared singleton lowering; 27B cyclic decode; rejected broad two-tile prefill selection; parallel original-source authentication. The preceding resident-upload pack, §§5–8. |
| Later 8 Dec, through X2-04 | Selected 8 then 24MiB uploads; bounded extent verification, reopened window sweep through128MiB, authentication32, exact-source and independent compiler workers, standalone B2, planned rocBLAS capacity. Current §§5–10 and new companion. |

## 4. Current product and independent delivery lanes

The approved [README](../../README.md) now marks the **core architecture and
execution, CLI/TUI/Web/inference API, programmable service/SDK/MCP, and
cross-platform build foundations completed** in their delivered scopes.
The advanced live-programming examples remain previews. The compact
[model support and early benchmarks SVG](../../docs/model-benchmarks.svg)
combines support badges and throughput bars; do not change the user-owned
README without explicit approval. No current phase percentage or universal
parity claim. The later accepted cold-load and C2 measurements are documented below; no README or chart change is implied.

| Model/support | Qualified scope |
|---|---|
| Qwen3.5-0.8B, 2B | Ordinary CPU GGUF; original BF16 HIP gfx1151 and CUDA on qualified devices/contexts. GPU performance differs by backend. CPU/Vulkan comparable throughput not recorded in public chart. |
| Original Qwen 27B | Original BF16 ROCm 75 GiB bounded path; CUDA same-contract numerical acceptance still open. Not an ordinary CPU or universal multi-GPU claim. |
| Vulkan | Actual bounded 0.8B GGUF one-token musl/RADV path; broader model and performance parity pending. |
| Gemma 4 E2B | CPU text/audio preview on explicitly qualified routes; not general native serving support. Dense/MoE pending. |
| Next families/tasks | Qwen Flash/Next and expansion, Gemma 4, Llama, DeepSeek, Mistral, GLM, BERT/MiniLM trained embeddings, Whisper/Parakeet/TTS, image/video. Metadata, synthetic operator tests and previews do not establish trained model support. |

Delivery: **Linux x86-64 ROCm → CUDA → Vulkan**, while maintaining desktop
builds, existing native smoke and isolated dependencies. Optional MIGraphX,
TensorRT, IREE/ORT later under the same provider contract. No general Metal
implementation, first public release or new publication implied.

Desktop facts preserved from earlier packs: ten GNU/static CPU musl/
dynamic musl-Vulkan/Windows/macOS assets, x64 and ARM64. GNU default installer.
Native Windows SID/private pipes and Mac APFS exact-entry source/cache
semantics, both native Mac and Windows artifact/install cases previously
passed. Hosted workflow 47483753577 at f6e7b1a0 passed 23 jobs, skipped
tag publication; this is the last recorded hosted evidence, not evidence of
today's newer local commits. CUDA optional FlashAttention/FlashInfer qualified
opt-ins have specific numerical and service scope; no automatic selector.
Keep ordinary 0.8B/2B CUDA serving and populated contexts separate from
27B. In particular the Conv3 repair is real, but independent HF CPU/CUDA
cross-profile NMSE is NOT an oracle for CudaSm86Bf16ReferenceV1. See previous
8 Dec handoff §4 and owning numerics TODO. No later work through a2a0a027 closed CUDA27B, desktop, release or Vulkan gaps.

## 5. Selected baseline — distinguish matched comparisons and scope

Native Linux X2 gfx1151, actual ROCm7.2.4, original BF16 Qwen sizes.
Current steady-state path retains the previous selected cyclic and
shared packed singleton/cohort lowering. 2B P8/D8 1066/380 physical
executions (historical vLLM1334/389), cached singleton count379; partial
regions are not comparable to full frames. No new matched vLLM
comparison after the later cold-only or workspace changes.

| Earlier fresh optimized comparator | Native / vLLM aggregate tok/s | Native / vLLM TTFT ms | Native / vLLM delivered ITL ms |
|---|---:|---:|---:|
| 2B47+16 C1 (4f94596f) |43.079 / 48.879|40.461 / 38.748|22.642 / 20.733|
| 2B47+16 C8 (4f94596f) |231.492 / 234.209|97.798 / 101.823|29.256 / 30.139|
| 27B47+3 C1 (ca291428) |3.326 / 3.799|380.974 / 298.817|260.309 / 245.112|
| 27B47+3 C8 (ca291428) |11.164 / 13.316|1545.685 / 1245.834|305.150 / 922.485*|

Each native/vLLM/native campaign had255 exact timed requests and
joined server retirement. vLLM0.33.0+rocm72 optimized cached graphs;
27B C8 SSE delivery irregular (*not physical decode superiority*).
2B 88.1%/98.8% and27B87.6%/83.8% throughput of those particular
comparators. TTFT gap27B ~82ms C1/~300ms C8. Prior separate singleton
A/B 0.8B58.867/303.455 and2B43.120/242.721 tok/s (C1/C8) are not
substitutes for the matched comparator rows. Current approved README
SVG is an early, compact support/performance chart, not a universal
parity claim. Keep CUDA small-model and 27B numerical scope separate.

### 5.1 Cold-load progression

Each row is its own matched or screened campaign on original27B
context1024/cohort8/device75GiB; do not multiply different controls
into a fabricated cumulative matched gain. Ordinary filesystem cache
conditions, not forced-cold SSD. All relevant previous gates/limits
are recorded in the baseline and companion.

| Selected commit / measured campaign | Ready s control → selected | Main measured saving |
|---|---:|---|
|3ead6187 whole-shard authentication|176.907→142.622|verified open60.547→22.744s|
|d21c720a 8MiB direct upload|140.219→107.275|upload94.230→61.367s|
|835000ce parallel extent hashes|101.258→95.885|upload57.329→51.911s; SHA26.141→16.021s|
|618ed965 exact code-object reuse|96.505→92.857|catalogue20.229→17.191s|
|8f3242c4 24MiB single-pass packing|93.627→82.082|upload52.591→41.384s|
|3415f85f authentication32|82.483→59.656|scan21.970→10.175s; staged SHA11.158→3.745s|
|82a30a54 native compiler processes|60.904→45.986|catalogue17.320→3.139s; RTC15.687→1.739s|

Latest matched compiler ABBA had180 timed exact requests. Resident
upload30.988→30.899s, source verification10.802→10.362s; C1
3.36720→3.37078 and C8 11.25183→11.24131 tok/s. These are cold
improvements; not steady-state kernel improvements. No new cold
timing claimed for X2-03 or X2-04. 45.986s is the latest completed
matched readiness result, not an assertion of a newly measured
a2a0a027 startup. Largest remaining phase is ~30.9s resident upload,
including authentication, finite scan, allocation, IO, submission
and barriers. Do not infer physical DMA bandwidth from elapsed
host timers; nested timers are not additive.

### 5.2 Current admitted mechanisms and defaults

- Original source: complete file/config/tokenizer/index identity;
  immutable descriptors, ordered whole-file SHA256 and original extent
  hashes; finite BF16 validation, exact coverage and explicit padding.
  Actual source bytes, physical resident bytes and retained arena
  allocations are separate. No hidden reinterpretation or repin.
- Shared transfer bulk logical cap128MiB, rounded read cap136MiB,
  up to258 extents at the qualified minimum512KiB; ordinary operator
  APIs retain their smaller32MiB bounds. Bulk copy/bounce lease up to
  256MiB, exact actual source host domain. Preferred24MiB for eligible
  native direct uploads with existing padding selector;8/1 fallback,
  4*window + metadata allowance. Direct dense borrows authenticated
  bytes. Direct pitched packing initializes each payload row once,
  only zeros padding, transfers owned allocation without CubeCL's
  unnecessary alignment conversion. Ordinary path unchanged.
  Actual 27B498 matrices/54,286,417,920 physical bytes,2,668 windows,
  56,466,857,760 authenticated rounded bytes.
- Authentication scoped workers32 upper ceiling,1MiB work grain,
  actual CPU count, shard/extent geometry, admitted buffer/stack
  allowance, joined before exposing bytes. No persistent pool.
  27B actual18 shards and up to25 staged hash workers; isolated
  real128MiB spans exercised all32 at36.0GB/s. Hardware CPU-width
  ceiling observed, not universal saturation. Use actual fit on
  wider hosts; no new artificial testing restrictions.
- HIP native compiler:13/106 repeated sources reused by exact string
  equality within one catalogue;93 unique code objects. Serial
  in-process HIPRTC threads1–32 did not scale. Native compiler-only
  exec children: qualified Linux gfx1151 CLI registers held ELF,
  SDK opt-in; up to16x480MiB RLIMIT_AS +512MiB parent within original
  8GiB exclusive compiler owner. Actual host fit controls width.
  Private bounded protocol, selected runtime/library identity and
  target/options, parent-death/descriptor rules, all children joined
  before original actor loads and owns every module. Known failure
  reaps children before serial fallback; unknown wait fences.
  No persistent executable cache or Python dependency.
- Native HIP cohorts0/2/4/8; Auto2 for active2/3, scheduler [2,1].
  Native greedy arena/catalogue priced by admitted width; independent
  root count2*active+2, no padded requests or B3 kernel. CUDA remains
  0/4/8. Current active limit8, GDN region64, context32K and output512
  limits are current software/geometry contracts, not evidence larger
  workloads cannot fit. Do not silently bypass capability checks.
- rocBLAS attached workspace capacity actual immutable admitted bytes,
  planned factored-geometry table capacity instead of fixed8. Existing
  ordinary model allocation64MiB retained. Configuration known refusal
  leaves provider healthy; unknown native attach/handle failure fences.
  Source owner, exact bindings, alignment/nonoverlap, stream and
  completion lifetime unchanged. Query unknown/unsupported => None,
  not zero. No new model math or wider production cohort/prefill.

### 5.3 Standalone B2 and refill

2B native original47+3 context1024, two measured waves per cell after
warmup (public SDK, not separate ABBA load campaign).

| Active | Offered | Sequential tok/s | B2 tok/s |
|---:|---:|---:|---:|
|2|1|36.680|36.564|
|2|2|36.025|70.070|
|2|3|36.270|53.682|
|2|6|36.660|70.210|
|3|1|36.277|36.446|
|3|2|36.037|70.348|
|3|3|36.679|53.897|
|3|6|36.776|53.811|

Width4/active4 control36.075/70.259/53.846/95.102, B4 at C6.
Active3's singleton survivors explain why offered6 can be slower
than active2's full pairs; pair-fill/fairness follow-up X2-09, not
a reason to disable the valid B2 path. Exact0.8B/2B/27B state,
120 timed/180 incl warm SDK requests; ordinary CLI auto17 exact
requests and source-reference HIP18. Actual admitted memory saving
2B active2/3 194.3/106.9MiB vs active4;27B active3 489.7MiB.
These are priced model requirements, not peak RSS/VRAM. All13 gates
passed, no new fence injection. Shared benchmark field is
gpu.fused_cohort, not native_cohort.

## 6. Last completed milestone — provider workspace and factored geometry

a2a0a027 supersedes the original fixed64MiB provider assumption and
fixed8-entry factor table without changing ordinary model defaults.
Actual librocblas5.2.70204 on X2. 1,400 real query cells with checked
status9/10. BF16 TN630, pointer-pair585, FP32 GDN60, factor products30
and inversion37 returned zero additional bytes; this does not imply
all proposed shapes executed or a workspace-free provider. 36 direct
and22 supplied-inverse TRSM queries positive. Exact order64,128 RHS:

| Independent matrices | Direct MiB | Factored MiB |
|---:|---:|---:|
|16|1|0.5|
|48|3|1.5|
|128|8|4|
|384 (27B C8)|24|12|
|768 (27B C16)|48|24|
|1,024|64|32|
|1,536 (27B C32)|96|48|
|2,048|128|64|
|3,072 (27B C64)|192|96|

Order128 doubles those sizes. Direct order256/768 needs144MiB;
order512/3072 needs960MiB (query only). Single-panel factored
order>128 unsupported by layout, not a byte cap. Existing C8
does not require64MiB on these measured provider shapes; 32MiB
model default is an untested whole-model candidate, not a proven
saving. No new provider policy/target qualified by a query alone.

| Actual operator geometry |64MiB|128MiB|256MiB|
|---|---|---|---|
|64/384|both|both|both|
|64/1536|factored|both|both|
|64/3072|unmeasured|factored|both|
|128/1536|unmeasured|factored|both|
|256/768|unmeasured|unmeasured|direct|

All executed cells exact, short views refused. 64/128/256/64
bookends;17 planned slots,14 or16 admitted; original retained
entries reusable. Warm+three timed device intervals; synthetic
unit-diagonal/-1-subdiagonal operands, exact row-prefix oracle.
64/3072 at256MiB two direct solves59.876ms vs shared factor+two
solves6.875ms (8.71x). No established gain from extra scratch once
operation fits. Final128MiB after separating known invalid cold
config from unknown attach failure: six applicable cells exact,
16/17 prepared, invalid unaligned config refused without fencing.
All10 state digests per model (0.8B/2B/27B) exact across singleton
and B2/B4/B8, aligned/split, ragged and withheld. 51 SDK requests
exact normal/tight including width8. All13 workspace phases passed,
final source/GPU rerun passed. No unknown-completion injection.

Actual query and execution recipes: run-local X2
tmp/zg-rocblas-workspace-next/{query.log,wide-64.log,wide-128.log,
wide-256.log,wide-64-repeat.log,wide-final-128.log,final-run.log,
state-2b.log,state-08.log,state-27b.log,normal.log,tight.log}.
L5 target/rocblas-workspace-next-{gate,final-gate}.log. The original
diagnostic scripts exist in both tmp trees; not production test fixtures
or a new mandatory evidence scheme. The companion gives exact paths,
commit diffs and all preceding rejected/blocked/selected decisions.

## 7. Immediate next unit — X2-05 resident transfer economics

Goal: reduce measured cold source/read, packing and transfer overhead
while maintaining exact state/math and physical ownership. Do not
start by repeating the full window sweep, recompiling duplicate
HIPRTC sources, or retesting provider workspace capacity.

1. Revalidate the live source and original admitted model shape.
   Inspect the current24/8/1 selection, especially native_gemm &&
   weight_padding_bytes !=0 and actual available workspace; trace
   dense-only/no-padding eligibility. The large model includes both
   dense and pitched weights. A selector's inability to reach a
   route is not a negative timing result.
2. Profile original 27B (then smaller models when useful) by actual
   matrix geometry: logical/rounded/physical bytes, repeated extent
   boundaries, finite-value scan, allocation/zero-padding, IO/SHA
   preparation, submission and completion. Reuse existing runner
   and measurements where applicable; attribute nested intervals
   correctly. Record actual chosen tier and no silent fallback.
3. Consider clean buffer reuse and extent-boundary reuse inside
   authenticated original source lifetime: retain exact verified
   bytes, not only a digest or permission to reread a mutable file.
   Scope any reuse to immutable source, original extent index and
   exact owner, with charged storage and invalidation. Keep finite
   validation for all consumed BF16, exact logical/physical coverage,
   deterministic padding, and no second competing durable cache.
4. Investigate genuinely independent admitted host preparation and
   transfer buffers (bounded double buffer/prefetch/copy overlap)
   using existing physical completion/retirement primitives. The
   original actor owns every device handle, staged slice and
   completion mark. Never release staging or overwrite/reuse buffers
   while a transfer may read them. On known failures drain/join
   before returning; unknown retains original resources and fences.
   Measure actual overlap, not just additional submissions or
   promises. Distinguish UMA memory traffic from discrete DMA.
5. Revisit larger sizes only for a materially changed staging,
   allocation/IO/overlap mechanism or useful missing matched cell.
   8MiB+single-pass packing is a missing ablation; 16/24/32/64/128
   are already measured with old/new subsets. The first 24MiB cap
   refusal was untested; it was later fastest and selected after
   proper admission/packing. 64/128 became much faster with direct
   packing but still lost against24 in that screen; not permanently
   rejected across all transports. Adjust test/runtime policy when
   authorized and actual fit permits; do not bypass safety or keep
   extending a size cap without a causal hypothesis.
6. Compare a current matched control and candidate (use enough
   repetitions to resolve real drift, actual C1/C8 token IDs,
   usage/finish, independent ownership and retirement). Favor
   worthwhile end-to-end cold improvement without regression.
   Validate original0.8B/2B/27B state as applicable, normal/tight
   SDK and affected physical upload ownership; reuse valid prior
   coverage for unchanged mechanisms. Full assembled workspace gate
   last; sign accepted source/plan changes, synchronize X2 by bundle.
   If a selector loses, remove its production wiring, preserve
   correct reusable primitive where useful, document exact scope.
   If blocked by policy, inspect/fix or ask, mark unmeasured;
   if truly non-fitting defer only that cell with exact resume need.

Relevant source entrypoints:

| Surface | Files (relative to repository root) |
|---|---|
| Original file scans, extents and SHA workers | crates/zerogravity-artifacts/src/ssd_extent.rs; source_weights/tensor_window.rs and its backend_workspace/cache modules; crates/zerogravity/src/qwen35_source.rs |
| Resident transfer | crates/zerogravity-gpu/src/resident_leases/resident_matrix/{layout,source,upload,qualification}.rs; resident_leases/source_page.rs; vendor/cubecl-hip/src/compute/server/source_page.rs |
| Planned resident fit | crates/zerogravity-gpu/src/resident_program/text_execution/{cold,layout,prepared}.rs; resident_program/bf16_projection.rs; hip/native.rs; crates/zerogravity-core/src/resource_arbiter/ |
| Provider capacity and kernels | crates/zerogravity-gpu/src/hip/{dense,native,qualification}.rs; vendor/cubecl-hip/src/{rocblas.rs,rocblas/factored.rs,rocblas/pair.rs,compute/server/rocblas.rs,prepared_native.rs} |
| Compiler | vendor/cubecl-hip/src/compute/context.rs and context/{catalogue,rtc_process}.rs; vendor/cubecl-hip-sys/src/dynamic.rs; CLI main.rs |
| Text execution and cohorts | crates/zerogravity-gpu/src/resident_inference/resident_text{.rs,/cohort.rs,/hip_cohort.rs}; resident_program/text_execution/{cohort,execute,math}.rs; source_gdn; source_attention; crates/zerogravity/src/builtins/text/qwen_source{.rs,/load.rs,/execute.rs}; crates/zerogravity-engine/src/router |
| Qualification | crates/zerogravity-artifacts/tests/{ssd_extent,tensor_window}.rs; resident_matrix/qualification.rs; crates/zerogravity/src/builtins/text/qwen_source/load/ragged_decode_tests.rs; crates/zerogravity/tests/qwen_hip_sdk.rs and tests/support/qwen_hip_population.rs; tools/serve-bench.py |

Paths prefixed vendor/ in this table refer to crates/zerogravity-gpu/vendor/.
Read actual source for current contracts; no new captured-case whitelist.

## 8. User-prioritized remaining work and deferred cells

The live X2 queue in model-execution/TODO.md is the single checklist.
Do not reopen X2-01/02/03/04 or create a parallel checklist.
The detailed audit and companion preserve all past restrictions.

| Order | Work / explicit boundary |
|---|---|
| X2-05 | Resident transfer economics above. Keep preferred24/8/1 unless measured new selection wins. Smaller32MiB rocBLAS whole-model candidate tracked as untested, not prerequisite. |
| X2-06 | True C16/C32/C64 active/member/token geometry, small models first then27B as fit. Use actual provider requirements, full root/arena/code/host accounting, original state and refill. C16/32/64 offered load with active8 is not physical C16/32/64. Do not gate larger experiments on smaller speed superiority. |
| X2-07 | 128/256-row prefill, use existing exact64-token GDN subchunks and share projections/attention before changing recurrence. Single-panel factor through128 measured; >128 needs different packed inverse layout. Target 27B TTFT and weight bandwidth, compare fresh vLLM at meaningful milestone. |
| X2-08 | Compact greedy HIP graph replay; current prepared actor capture prohibition is eligibility/ownership not a measured loss. Reuse existing graph/owner/completion machinery, prove actual capture/provider/stream legality and stable controls. |
| X2-09 | Mixed arrivals, odd singleton survivors/pair fill, split waves and post-commit delivery. Old CUDA eager delivery comparison incomplete because unchanged control also hit compiler exhaustion; revisit actual trace, not blanket retry. |
| X2-10 | Independent authenticated pages and copy/consumer streams on truly constrained resident profiles. Old one-page same-stream runahead measured loss; not evidence against real overlap. |
| X2-11 | Context/output growth and liveness pricing (32K/512 software caps). Source positional/state contracts and actual fit before64K/128K, bounded observations/backpressure; numerical oracle remains separate. |
| X2-12 | Dormant authentic-order row merge, narrow prefill/attention/GDN and other reusable primitives, only with new shape/consumer or causal reason. Actual wrong cyclic arithmetic must be fixed before selection. |
| X2-13 | Trained source MTP/speculation when cached approved tensors exist. Verify target authority, rollback/grammar/state/quality before speed claims. No weight acquisition without authorization. |

Defer specific non-fitting cells (including truly larger cohorts/models,
wider compiler/IO workers on host constraints) until an appropriate
approved physical target fits. NVIDIA-specific graph/eager delivery,
wider CUDA and fully resident CUDA27B require suitable execution
hardware and independent reference. Cross-architecture AMD/Vulkan,
discrete transfer and multi-GPU require actual target. Missing
source/reference/provider version is an independent input blocker,
not solved by hardware alone. Do not buy hardware, acquire weights,
or change clocks/trust/network/device policy. Measured losers are
conditional revisits only. Superseded infrastructure failures remain
historical; remeasure only if present. All other original active/icebox
lanes and decisions in companion; Linux ROCm→CUDA→Vulkan order,
desktop maintenance and Gemma4/model breadth as in full plan.

## 9. Execution, environment, and reproducibility

**Source policy:** dotlink---l5 only, /home/pvl/spaces/abird/src/zerogravity,
existing main. X2 AMD execution/testing only; A1 execution/testing only.
No local held Renoir/gfx90c run. User requested ~30 min turns, substantial
coherent checkpoints; no unsupervised work at boundary. Use independent
agents where available, explicit ownership, simple fast reusable Rust,
no speculative granularity, no repeated gate for each small helper.
Preserve user-owned README and unrelated work/staging. Signed commits
only; no trust bypass, force, destructive history rewrite or new remote.

X2 cached source (verify held manifest, use already approved weights):
- 0.8B d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c
- 2B 88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52
- 27B 98cea13c169310196c4d8a113765f8fe58ab7a7961f0d1be69212c70dba8015e

Cache under /home/pvl/.cache/abird/zerogravity/models, XDG absolute policy.
X2 Radeon8060S gfx1151 PCI 0000:c6:00.0, 96GiB device-reported capacity
(not free host RAM). Read current MemAvailable, swap, KFD owners and GPU
busy/VRAM before launch; no other owner's work. Previous idle 259776512 B.
The actual qualified native closure was ROCm7.2.4, vLLM0.33.0+rocm72
wrapper on pinned ROCm7.2.3, distinct runtime paths recorded in run scripts.
Default Nix native shell previously selected slow 7.2.3 fallback. Do not
mix results. Both arm binaries patched with matching glibc2.44 loader
and GCC16.2 libraries on X2 only for execution; verify current store
paths and original compiled closure. HIP_DEVICE_LIB_PATH must end in
amdgcn/bitcode. Use Nix realization of declared dependencies (including
normal trusted fetches); before isolated execution obtain locked Cargo
deps. Earlier offline cache misses and certificate failure resolved
using existing declared vendor closure and CA bundle, not new arbitrary
pins. No networked inference, no model acquisition without authorization.

Host policy and cadence: dotlink---l5 ONLY for all authored source/docs.
L5 repository is canonical; X2 and A1 execute/test only. Synchronize
through signed Git bundles and fast-forward the existing clean main
after validating ancestry and comparing exact known candidate bytes.
Use no side branch/worktree, no reset/clean, preserve unrelated staging
and user README. Normal declared Nix/Cargo acquisition authorized
under AGENTS; no new model downloads or trust changes. Work in
substantial ~30-minute coherent units with no unsupervised active jobs.

For a current benchmark, adapt an existing L5-authored runner, not
the stale resident-upload recovery script unchanged. Latest matching
cold comparator: tmp/zg-rtc-select-next/bench.py (X2 and L5);
its instrumentation and forced compiler fault overlay are historical
and must not be reapplied wholesale. The existing shared runner uses
tools/serve-bench.py and the actual CLI. Current qualified ordinary27B
load flags: source=<approved snapshot>, backend rocm, numerical native,
cohort-width8, device-mib76800, workers1, active-per-worker8,
max-context1024, max-output3, offline, enable-per-request-metrics.
Use actual loopback listener only, no public deployment. Prompt:

    <|im_start|>user
    Continue this list of integers, separated by commas, for many more terms: 1, 2, 3, 4, 5, 6, 7, 8,<|im_end|>
    <|im_start|>assistant

Use exact retained runner literal including final newline. 27B47+3
expected IDs [248068,198,760], input47/output3/length finish; small
2B47+3 [248068,198,90700]. Do not substitute small-model IDs for
large model. For small47+16 use actual previous reference and24GiB.
Fresh current selected binary (built with default CLI registration)
rather than historical cached instrumented binary; keep compiler
policy constant between controls. Count offered vs actual fused
members independently; exact wire gpu.fused_cohort.

Actual L5 gate:

    export CARGO_BUILD_JOBS=8 RAYON_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
    nix --extra-experimental-features 'nix-command flakes' develop --no-write-lock-file .#default -c bash -c \
      'bwrap --unshare-net --bind / / --dev-bind /dev /dev -- \
        python3 -B scripts/native-gpu.py --require-private-network -- \
        bash scripts/check.sh'

Acquire needed declared dependencies before isolated execution; use
locked/offline build inside. Nix shell can use normal caches; do not
mistake missing offline Cargo entries for a performance failure.
The 13 named phases source/gpu/cpu/sdk/cache/references/cpu-product/
serving/native-protocol/native-ui/acquisition/portable-release/tooling.
Use targeted recovery only when appropriate; no per-helper gate/receipt
bureaucracy. Run full assembled gate last. On X2 previous build
used4 build jobs, release LTO=false/codegen-units16 for controlled
comparison (not new release policy), approved runtime closure.
Inspect current provider identity and actual memory before timing.

Physical replay: reuse ignored real-source
native_hip_ragged_decode_matches_aligned_peers test and public
population::public_source_population_benchmark. The latest
tmp/zg-rocblas-workspace-next/model-replay.sh documents actual
flags, held compiler-worker registration, prior witness comparisons,
normal24GiB/tight10,769MiB SDK. Its historical witness patch must
be rebased/read if needed; not an active production dependency.
Real 27B state uses75GiB, context512 in witnesses; small models
42 domains and27B112. Previous all10 state digests of each model
at max-width8 retained. Use existing tests rather than create new
fixtures/ceremonies. Only exercise actual changed ownership/fault
surface; don't rerun old injection indiscriminately.

Always private user/network isolation; never bypass require-private-network.
X2 build/runner closure uses installed Nix ROCm7.2.4 and matching
glibc2.44/GCC16.2 execution paths; vLLM uses its separately qualified
closure. Use exact existing environment only when relevant to matched
comparison, not permanent hard-coded store pin in implementation.
Confirm no other owner's GPU use; no GPU reset. Wait for original
ownership retirement; preserve actual unknown-state fences. Retrieve
and inspect job completion and all semantic/retirement results, ack
owned jobs, do not leave unsupervised execution running between turns.

## 10. Historical restrictions and maintenance

The user explicitly corrected previous misclassification: software
admission/fixture/selector caps, missing dependencies, missed runs and
incomplete comparisons are not performance failures. Ask before
abandoning exploration solely on a policy requiring approval.
Distinguish known refusal, actual deadline miss, actual measured loss/
neutral/inconclusive, real correctness or unknown-lifetime failure,
and selected implementation. Record real hardware fit and exact
tested geometry. A measured negative on one shape does not authorize
deleting a clean reusable primitive or repeating identical tests.
No force-through of unsafe memory, hash/numerical/completion checks.

The previous handoff captured an uncommitted six-file candidate.
It is now superseded; preserve historic evidence, do not reapply it.
All earlier design/spec paths, old handoff bodies, history appendices,
archive TODOs and recovered October records remain linked in companion.
Original preservation limits (rewritten graph, missing aggregates,
deleted reports and H15) remain explicit; no invention of unrecoverable
history. Keep live plans as only tracker. Exact prior patches are
retrievable with git show. Do not copy all 1,224 patches into current
work or invent a new run-receipt format.

This handoff preserves the accepted implementation and measured
baseline; no source behavior changed, no new performance claim,
no model acquisition, no remote push or publish. Future newer source,
actual executed results and live owner decisions take precedence.
