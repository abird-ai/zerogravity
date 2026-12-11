# ZeroGravity — comprehensive handoff: exact ROCm execution through resident upload

**8 December 2026 · accepted implementation 3ead61872daf7e8130b746cb80740087ac22addb · existing L5 main**

This requested recovery and navigation record extends the complete original
design/history handoff through today's selected ROCm, 27B and cold-loading
work. It also preserves the **unaccepted resident-upload candidate** at the
actual interruption boundary. It does not replace specifications, change
delivery order or create another work queue.

[History, specification inventory and open-work concordance](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md) ·
[Next-agent prompt](NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md) ·
[Actual measured baseline](CURRENT_BASELINE.md) ·
[Live owning checklist](../plans/model-execution/TODO.md)

## 0. Exact takeover boundary — read before running anything

- **Accepted:** signed 3ead6187, `perf(artifacts): parallelize admitted original shard authentication`. Its implementation passed all 13 workspace phases and the original 27B state replay. All nine commits after 06516294 are recorded in the companion. At this implementation cutoff L5 main has 1,211 reachable commits, 27 ahead of local origin/main 9ff56b978431f86726d4fd79a8f8f683c83dd2bf. A documentation-only handoff commit follows; it is not acceptance of the candidate.
- **Uncommitted:** six GPU source files on L5 and X2 contain the same L5-authored resident-upload experiment (see §8). Both release binaries were successfully built. Source, GPU, CPU, SDK, cache and references phases passed. The interrupted full gate was explicitly cancelled at cpu-product during handoff; no reported failure. **No matched candidate serving benchmark, no physical 27B replay, no upload speedup claim, no selection/implementation commit yet.** Do not mistake an executable or a partial gate for acceptance.
- Both checkouts were independently verified at the same accepted HEAD with identical candidate diff, no unrelated changes or staging. X2 GPU was idle at 259,776,512 bytes, busy 0, empty KFD process list. The previous release-build and cancelled gate job handles were retrieved/acknowledged; no owned work is left running. Other host jobs are not ours.
- Historical GitHub attempts failed because the connector's HOME was isolated, the configured GH helper executable missing, the installed gh CLI had no authenticated account in that scope, and Git Credential Manager could not access Secret Service. Existing Nix CA bundle restored TLS verification; no TLS/signature/trust disabling or persistent credential/remote changes. Last verified published hash 9ff56b97, not a new remote check in this handoff. Prior push authorization is not a new grant.

**Do not reset or clean.** The current dirty source is intentional; a
fresh checkout from GitHub will be behind even the accepted implementation.
Read the exact files and diff before applying anything. The one-off
[resident-upload recovery patch](../plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch)
contains the actual uncommitted source delta solely to prevent losing
the user's interrupted work. It is not a production patch applied by
the build, not a fixture, and not proof of correctness. If the exact
candidate is already present, do not reapply it.

## 1. Mandatory reading order and recovery of the full original context

1. [AGENTS.md](../../AGENTS.md), [plan rulebook](../plans/README.md),
   [live queue](../plans/TODO.md), [delivery order](../plans/FULL_IMPLEMENTATION_PLAN.md#delivery-order).
   Current user constraints, source, tests and actual executed results
   outrank historical handoff prose. Only the owning live TODOs are work queues.
2. Read this handoff in full, then the
   [history/specification/open-work companion](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md).
   Read [CURRENT_BASELINE](CURRENT_BASELINE.md) from its latest entry
   through the narrow/short-prefill and cached-decode work, including
   the negative experiments and separate comparator sessions.
3. Read [the preceding full 8 Dec handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md)
   in full, especially §§2–5 and 7–12, plus its
   [complete history and document inventory](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md).
   It covers the beginning through 06516294, including original specs,
   exact early Git ledger intervals, historical preservation limits,
   desktop/CUDA/Vulkan and all work lanes. Its old next-step status
   is superseded by §8 below, not its original design.
4. Follow that record's reading order:
   [7 Dec staggered K/V](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md) /
   [eleven-commit companion](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md);
   [6 Dec cached decode](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md);
   [3 Dec desktop/release](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md) /
   [desktop history/open work](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md);
   [30 Nov native transfers](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md) /
   [beginning-to-30 Nov design/history/spec inventory](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md).
   Their linked archives, source specs, ledger appendices and historical
   records are integral to this comprehensive handoff. Do not replace
   exact prior decisions with a short summary or restart completed migrations.
5. Read the whole [model-execution](../plans/model-execution/TODO.md),
   [cpu-gpu-optimization](../plans/cpu-gpu-optimization/TODO.md) and
   [numerics-and-context](../plans/numerics-and-context/TODO.md) checklists.
   Read relevant linked specs and archived completed sections; older
   historical "next" language may have been superseded. The companion
   routes every other active, deferred and closed lane.

Read-only first:

    cd /home/pvl/spaces/abird/src/zerogravity
    git status --short --branch
    git diff --cached --stat
    git diff --stat
    git worktree list
    git merge-base --is-ancestor 3ead6187 HEAD
    git log --oneline 3ead6187..HEAD

If anything differs, reconcile actual newer work instead of resetting.
No new branch/worktree, arbitrary restoration, remote push or source
authoring from X2/A1.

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
implementation phase. The companion to this handoff verifies all original
ledger boundaries and supplies the exact nine-commit continuation (ordinals
1,203–1,211). Earlier records preserve all 1,202 preceding reachable commits
via their non-overlapping appendices, not via fabricated commit IDs.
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
| Later 8 Dec | Root device clears; README roadmap/SVG; rejected stock selector; shared singleton lowering; 27B cyclic decode; rejected broad two-tile prefill selection; parallel original-source authentication. §5–8 and new companion. |

## 4. Current product and independent delivery lanes

The approved [README](../../README.md) now marks the **core architecture and
execution, CLI/TUI/Web/inference API, programmable service/SDK/MCP, and
cross-platform build foundations completed** in their delivered scopes.
The advanced live-programming examples remain previews. The compact
[model support and early benchmarks SVG](../../docs/model-benchmarks.svg)
combines support badges and throughput bars; do not change the user-owned
README without explicit approval. No current phase percentage or universal
parity claim. Do not use candidate upload data in the chart before acceptance.

| Model/support | Qualified scope |
|---|---|
| Qwen3.5-0.8B, 2B | Ordinary CPU GGUF; original BF16 HIP gfx1151 and CUDA on qualified devices/contexts. GPU performance differs by backend. CPU/Vulkan comparable throughput not recorded in public chart. |
| Qwen3.8-27B | Original BF16 ROCm 75 GiB bounded path; CUDA same-contract numerical acceptance still open. Not an ordinary CPU or universal multi-GPU claim. |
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
8 Dec handoff §4 and owning numerics TODO. No later work in this session
closed CUDA27B, desktop, release or Vulkan gaps.

## 5. Selected performance baseline (do not combine unmatched sessions)

Original BF16 on X2 Radeon 8060S, gfx1151; context1024, one worker,
eight active slots. 24 GiB native small models, 75 GiB native 27B.
C1 = single request; C8 = aggregate across eight offered concurrent
requests, not proof of every wave actually fusing. Pooled output tok/s
includes all offered seconds and slow/split waves. TTFT and ITL are median
wave-p95 delivered measurements; device execution, provider commit,
HTTP delivery, median wave rates and wall-clock cold readiness are different.

| Fresh matched comparator | Native / optimized vLLM tok/s | Native / vLLM TTFT ms | Native / vLLM delivered ITL ms |
|---|---:|---:|---:|
| 2B 47+16 C1, 4f94596f | 43.079 / 48.879 | 40.461 / 38.748 | 22.642 / 20.733 |
| 2B 47+16 C8, 4f94596f | 231.492 / 234.209 | 97.798 / 101.823 | 29.256 / 30.139 |
| 27B 47+3 C1, ca291428 | 3.326 / 3.799 | 380.974 / 298.817 | 260.309 / 245.112 |
| 27B 47+3 C8, ca291428 | 11.164 / 13.316 | 1545.685 / 1245.834 | 305.150 / 922.485* |

Both comparator campaigns native/vLLM/native, 255 exact timed requests
each; all servers retired. vLLM 0.33.0+rocm72 optimized cached graph
configuration. 2B C1/C8 88.1%/98.8%, 27B 87.6%/83.8% throughput of
those specific vLLM measurements. *27B vLLM C8 SSE delivery is irregular;
do not interpret 922 ms as physical decode or native commit superiority.*
27B TTFT gap ~82 ms C1, ~300 ms C8. No fresh matched vLLM run after
the cold-only source change, nor new vLLM physical census.

Latest separate 0.8B selected shared-singleton ABBA+BAAB: C1 58.867,
C8 303.455 tok/s. 2B same A/B 43.120/242.721; **do not replace the
fresh 2B comparator's 231.492 with this different campaign**. Historical
CUDA public chart 0.8B C1/C8 99.1/323.6, 2B 53.8/213.1; different
RTX3060 timing sessions/median methodology. 27B chart 3.3/11.2, short
47+3. See baseline for exact method and original measurements; the
README chart is intentionally compact and early, not a universal comparison.

Cold source selected 3ead6187: verified open 60.547 → 22.744 s
(2.66x), ready 176.907 → 142.622 s (−19.38%), resident upload
93.214 → 96.825 s (unchanged mechanism, timing variation). 180 exact
timed requests, four exit-zero servers. C1 3.33109→3.33111,
C8 11.17940→11.14065 tok/s; no steady-state gain. Ordinary filesystem
cache conditions, not forced-cold SSD. All 13 gates and four prior exact
27B full-state/logit digests including all112 state domains passed.

## 6. Every later implementation and experiment since 06516294

Full cell tables, exact scope, retained slow waves and diagnostic
locations are in CURRENT_BASELINE. The companion records exact commit
IDs and changed paths. Do not repeat these already-completed investigations.

### 6.1 Private root initialization — selected 68161faa, qualified 3a587d9b

Batch checked whole-plane zeroing for native HIP V2/gfx1151 on the
original actor. One scoped PreparedSourceNative weak binding; register
distinct initializing write claims for every private plane, retain
original native owner, then mark submitted writes; no new allocation,
arithmetic or root publication rule. Both pooled/hybrid state paths reuse
the original flight. Fresh/recycled root/tail positive zero validated.
Initial ABBA720 exact timed requests, normal and tight SDK, ten digests
per small model. C8 47+1 TTFT 2B126.006→99.345 ms and 0.8B101.394→71.318;
C1 44.483→40.357 and27.471→24.223. Pooled 2B C8/0.8B C1 initially
regressed; slow waves retained. Follow-up guard180 exact requests/eight
retirements: 2B C8 206.087→213.178 tok/s TTFT135.525→105.816;
0.8B C1 58.810→58.994 TTFT29.533→23.941. Earlier negative pooled
results did not reproduce. All 13 workspace phases eventually passed.
Trace 1344 H2D windows replaced by device fills across finite run;
first timed wave384 fills1.797 ms; no new model kernels. Fresh
68161faa comparator 2B C1 42.467/48.746 and C8 231.114/233.078
vs vLLM; later comparator in §5 supersedes it.

### 6.2 README and benchmark presentation — 18ef2b70, cf68bf13

User approved succinct phase table and unified SVG, not separate
benchmark and support tables. Keep title "Model support and early
benchmarks", shared zero-based throughput scale, backend badges,
CPU GGUF/Vulkan preview/pending, hardware/measurement details and
accessible description; light/dark support. Root README changes were
explicitly approved at that time. Subsequent selected measurement
updates were SVG only. No README redesign is authorized by this handoff.

### 6.3 Opaque stock BF16 solution tuning — rejected (recorded 3a587d9b)

900 configurations,316 exact;52/52 exact boundary invocations.
Stock BBS TN MT128x128x32, MI16x16x16, GSU1/SS1/SU0. Existing
rocBLAS solution −1162084922 for pitched M2048/K2048 or6144,
N192..383, same K16 order; isolated N376 gain ~10.9%/13.9%.
Matched2B ABBA360 exact: C8 221.836→206.491 tok/s (−6.92%),
TTFT100.769→99.316 ms, both order-pairs lose sustained C8.
Removed all three temporary source edits; no full state/tight SDK
qualification of rejected selector. Initial incompatible glibc
diagnostic stopped before launch. Do not reinstate just because
microbenchmarks were positive.

### 6.4 Shared packed singleton decode — selected 4f94596f

Original warmed 2B singleton kernel time ~20.5 ms, ~18.2 ms weight
projection, 115 pack launches. Reuse cohort compact FFN and packed
RMS/GDN edges in unobserved native singleton decode: adjacent sealed
consumer, borrowed original slots/scratch, unchanged observer and
prefill paths. No new kernels/backing. Gather-to-argmax actual
488→379 (−22.34%), packing115→24, 18 separate gated-row RMS removed.
Weight execution unchanged ~18.2 ms; do not claim bandwidth gain.
2B C1 42.533→43.120 tok/s ITL23.113→22.381 ms; 0.8B combined
C1 58.429→58.867, ITL16.568→16.116. 0.8B combined C8 −1.67%
(ABBA and BAAB opposite signs); retain variation. 2B C8 pooled
235.275→242.721, not causally attributed to singleton. 900 exact
timed requests,12 clean retirements, exact ten digest/state
witnesses each, normal and tight SDK, all13 gates. Initial control
raw trace overwritten; rerun in separate directory reproduced counts.
Fresh matched 2B/vLLM §5 completed next turn.

### 6.5 Cyclic full-K 27B decode — selected ca291428

Screen nine original geometries/ten placements, widths1–8:
80 cells/560 alternatives/224 exact. Actual stock selected linear
SU0 small M48/1024,K5120,pitch K+64. Larger M5120,K6144/17408;
M6144/10240/12288/17408,K5120,pitch K+64; unpadded tied
M248320,K5120 select cyclic stock BBS TN (DepthU32, SU32, SUM0,
SUS256, MT128, GSU1/SS1, K16 order). Reuse vectorized body:
start=((logical output tile)&31)*128, wrap at real non-power-of-two
K, independently for paired weights, static cyclic/non-temporal
policy. No split-K, new backing, row padding or storage duplication.
Only exact authenticated rocBLAS closure, gfx1151, resident admission,
qualified pitch and N1–8; retain other stock paths.
27B 47+3 control→candidate C1 3.0986→3.3306 (+7.49%),
C8 10.6325→11.1698 (+5.05%). ITL292.767→258.941 and
343.821→305.039 ms. One matched pair (90 exact requests), not ABBA;
~3 min load forced shortened run: third launch refused before exec
by temporary run-local path withholding, then restored. Both completed
servers retired; no hidden timeout claimed as four-arm pass.
Four exact cross-binary full-state/logit digests all112 domains at
context512/75GiB, withheld singleton, ragged31/47 width8, aligned
and split prefill. Small model smoke36 exact incl warm, all13 gates.
Fresh 27B/vLLM comparison at this code completed subsequently §5.

### 6.6 Weight reuse across activation tiles — primitive retained d47ada12

Screen80 geometry/width cells across three models,1360 alternatives,
728 exact, N47/94/188/376. Reuse vectorized BF16 body with static
two-activation-tile policy, independent accumulator sets and K16
updates, same packed/widened and pair outputs. No persistent extra
storage. Large wide27B stock remains faster. Shorter prefill and
some 2B geometries won isolated screen;59 production-body boundary
cases16,908,288 words exact. Broad small-model selector:720 exact
ABBA requests, eight clean retirements; C1 TTFT 2B40.017→38.885,
0.8B23.859→21.305, but C8 sustained242.523→224.153 (−7.57%)
and311.519→279.693 (−10.22%). Reject all four production wiring
edits. Retain reusable compile-time two-tile mechanism **no consumer**.
All13 gates broad candidate, source/GPU rerun dormant, exact small
models state/tight SDK. Other11 not rerun on dormant, no new full
27B replay at d47ada12 (later 3ead6187 full gate/27B pass supersede
the applicable gap). No throughput claim for dormant body.

### 6.7 Parallel shard authentication — selected 3ead6187

Shared artifact library, not model-specific. Independent held descriptors,
bounded batches <=4 workers, one caller + <=3 scoped worker stacks.
Same whole-file SHA256 and per-extent SHA256 from same bounded scan,
stamps, chunk limits, authenticated parse/index and exact original
order. Admit actual batch buffers plus bounded stacks in original host
ledger before launching; decrease width on Resource refusal to serial
charge. Join all before releasing reservation or exposing complete
source. No new cache, trust, dependency or GPU owner. Cold timings
and steady-state guard in §5. Full13 gates (mutation/cancel/tight
admission included) and uninstrumented 27B replay identical to
accepted ca291428 witnesses. No need to repeat selected 3ead6187
validation merely to continue current experiment.

## 7. Current native execution and code navigation

Small-model 2B normal P8/D8 1066/380 physical executions from 06516294
and unchanged selected cohort lowering; historical vLLM1334/389.
Do not compare a gather-to-argmax partial frame362 with D8 total380.
Cached singleton new count379; weight time dominates. Earlier 988 D8
control, 2677 P8 before compaction. Original small weights M16,512,
2048,4096,6144 and tied head; exact packed adjacent projections, cyclic
K/V and FP32 independent pairs. For actual exact ranges use cold
selector and provider closure; previous 8 Dec handoff §7 plus §6.5
above extend it, not a model-name whitelist. No unverified geometry
generalization. Packed GDN/attention, RMS/SiLU, causal rows and state
remain shared. Earlier 2B stock prefill ~34–35 ms; row merge, prior
cooperative LDS and wide residual RMS losses, gate/up+SiLU and per-head
register-heavy recurrence remain recorded. Do not restart old failed
variants absent a new causal benefit.

| Responsibility | Source entry points |
|---|---|
| Whole original source | [artifact extents](../../crates/zerogravity-artifacts/src/ssd_extent.rs), [tensor windows](../../crates/zerogravity-artifacts/src/source_weights/tensor_window.rs), [Qwen source auth](../../crates/zerogravity/src/qwen35_source.rs) |
| Resident transport/placement | [matrix owner](../../crates/zerogravity-gpu/src/resident_leases/resident_matrix.rs), [upload](../../crates/zerogravity-gpu/src/resident_leases/resident_matrix/upload.rs), [geometry](../../crates/zerogravity-gpu/src/resident_leases/resident_matrix/layout.rs), [source](../../crates/zerogravity-gpu/src/resident_leases/resident_matrix/source.rs), [actor source-page](../../crates/zerogravity-gpu/vendor/cubecl-hip/src/compute/server/source_page.rs) |
| Cold prepared admission | [cold](../../crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs), [layout](../../crates/zerogravity-gpu/src/resident_program/text_execution/layout.rs), [prepared](../../crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs), [BF16 projection](../../crates/zerogravity-gpu/src/resident_program/bf16_projection.rs), [stock provider closure](../../crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas/full_k.rs) |
| Math / packed edges / state | [WMMA](../../crates/zerogravity-gpu/src/hip/wmma.rs), [vectorized HIP](../../crates/zerogravity-gpu/src/hip/wmma_vectorized.hip), [cohort](../../crates/zerogravity-gpu/src/resident_program/text_execution/cohort.rs), [projection helpers](../../crates/zerogravity-gpu/src/resident_program/text_execution/cohort/projections.rs), [singleton execute](../../crates/zerogravity-gpu/src/resident_program/text_execution/execute.rs), [math](../../crates/zerogravity-gpu/src/resident_program/text_execution/math.rs), [resident leases](../../crates/zerogravity-gpu/src/resident_leases.rs) |
| Actual verification | [tensor windows](../../crates/zerogravity-artifacts/tests/tensor_window.rs), [matrix qualification](../../crates/zerogravity-gpu/src/resident_leases/resident_matrix/qualification.rs), [state replay](../../crates/zerogravity/src/builtins/text/qwen_source/load/ragged_decode_tests.rs), [HIP SDK](../../crates/zerogravity/tests/qwen_hip_sdk.rs), [population](../../crates/zerogravity/tests/support/qwen_hip_population.rs), [serve bench](../../tools/serve-bench.py) |

The earlier full owner map covers shared core, engine, model families,
native SDK/client, platform, CLI and serving. Model semantics stay in
model crates; artifact, GPU, scheduling, public lifecycle remain shared.
Do not build parallel transports or a model-specific ownership system.

## 8. Immediate resume: unaccepted resident upload experiment

**Actual source delta** (relative to 3ead6187; same six files on L5 and X2).
Previous turn implemented first, then started builds and gate; this handoff
recovered their status and intentionally stopped before launching hardware.
Source patch is separately retained [here](../plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch).

- Existing uploader verifies complete source rows against immutable
  extent hashes, checks finite BF16, allocates placed physical row
  backing, stages dense or zero-padded bytes, records exact next region,
  calls actor/native write then synchronizes exact view before crediting
  coverage. Every owner stays retained through completion or quarantine;
  no early publication. Standard window is 1 MiB; source chunks on
  ordinary Qwen source are 1 MiB. Unaligned windows may reread/hash
  intersecting chunks. ~96.8 seconds is resident upload wall time,
  *not* proven all transfer/barrier or hashing time.
- Candidate uses existing Geometry with a window_bytes field, standard
  WINDOW unchanged, WIDE_WINDOW=8*WINDOW. Same physical tensor layout
  and exact complete-row/padding coverage; small padded matrices preserve
  dense staging cap. Geometry/source helper wide only under hip-source.
  WIDE_UPLOAD_HOST_BYTES=4*WIDE_WINDOW+4096 conservative extra allowance.
  Preflight: native_gemm, existing pitched/direct route, chunk at least
  WIDE_WINDOW/16 (bounded read chunks), sufficient original host limit
  beyond prior inventory; record optional headroom in host_upper_bytes.
  At actual upload also check direct actor/current source host headroom;
  otherwise retain original window. Exact actual source/staging leases
  are still admitted per window; the headroom observation is not itself
  a new reservation. No forced wider path when unavailable.
- MatrixUpload carries finite stride, existing direct actor and wide
  eligibility. PendingWindow retains original TensorWindow and optional
  Bytes copy. Direct dense transfer borrows the authenticated window
  without a second copy; direct pitched and ordinary backend retain owned
  copies and initialized padding. Conservative 2*physical_bytes staging
  ticket remains. Existing view validation, finite test, actor generation
  and service, coverage/checkpoints/counts, cancellation checks, write
  barrier, retention and pending-write publication remain in the same
  uploader. No async overlap, new device scratch, layout conversion,
  changed kernel or persistent cache.
- Existing pitched coverage regression extended to rows8193 and wide
  configuration incl tail. Portable/CUDA qualifier keeps standard
  geometry. Review this against exact original source and cold budgets
  before accepting. Host inventory/optional wide fallback, physical
  extent accounting, cancelled/unknown ownership and finite checks must
  remain sound. Do not relax caps or accidentally apply large windows to
  streamed source-page or CUDA diagnostic ordinal logic.

Recovery preflight: accepted commit 3ead6187, known dirty GPU files:
resident_leases/resident_matrix.rs and resident_matrix/{layout,source,upload}.rs;
resident_program/bf16_projection.rs; resident_program/text_execution/cold.rs.
No timing/witness source patch remains on either checkout. The exact
binary Git diff at recovery was d546cfab8a9e9af3663e5120f1dc107ce65b8d82c840eda72471151da4a5b6a5
(SHA256 of patch text; useful only for this recovery, not a new pin).
Check current status/diff first; if newer, preserve and reconcile.

Retained run-local assets on both hosts (X2 compiled):
- tmp/zg-resident-upload-next/tested.patch, control-timing.patch,
  candidate-timing.patch, build.sh, bench.py, state27.sh, witness27.patch.
- X2 control-cli and candidate-cli are both successful release builds of
  3ead6187 and the candidate respectively, same temporary stage timers,
  matching ROCm7.2.4/glibc2.44. Build job b506c951-0d2d-4fbc-bdb3-03b233af9e8a
  completed exit0 and acknowledged. No need to rebuild unless source/settings
  or binary availability changes. Build logs retained. Ordinary uninstrumented
  release state test still needed.
- L5 target/resident-upload-next-gate.log: source/gpu/cpu/sdk/cache/references
  passed, cpu-product started (two run_unified tests passed), cancelled
  intentionally for handoff; job 8bd2fdf1-1051-466f-b4f3-2901e3de899b
  terminal cancelled, acknowledged. No failed test observed, no pass for
  cpu-product or later six phases.
- X2 no bench.log existed, no candidate GPU serving or state test launched.
  Original GPU idle baseline verified. No active jobs left from this run.

**Next exact implementation sequence:**
1. Read actual candidate diff against accepted source. Verify both hosts,
   no other device owner or jobs. If scratch files absent, the durable
   patch plus code description is sufficient to restore source; use normal
   Nix builds and re-create simple timing runner from the prior bench recipe,
   not a new fixture system. Only L5 authors any repair; transmit L5-authored
   patch/bundle to X2 for execution.
2. Run the existing instrumented ABBA on X2 (see §9 command). One warm +
   five timed 47+3 waves C1/C8 per load, context1024, 75GiB, cohort8,
   original verified 27B. Both binaries measure source verification and
   resident upload; per-matrix UPLOAD_PHASE records bytes, windows,
   read/authentication, finite check, staging, submit, barrier microseconds.
   Sum by load, compare full ready time as well as stage totals (timers
   not independent physical copy rates). Require actual resident bytes,
   reduced window counts, exact token/text/usage/finish and joined retirement.
   No new vLLM benchmark needed for a cold-only change.
3. If worthwhile, run the existing uninstrumented state27.sh using
   temporary L5-authored 27B witness, compare all four digests with
   tmp/zg-bandwidth-next/control-state27.log, all112 domains and clean
   retirement. Keep relevant small-model state/SDK/pressure/unknown
   transfer coverage proportional: reuse previous accepted evidence where
   unchanged, exercise widened path and ordinary/tight fallback, not
   per-helper artificial fixtures. Verify actual source/physical coverage
   and no retained owners after shutdown. Do not accept on serving IDs alone.
4. Resume missing workspace phases on exact unchanged candidate:
   cpu-product, serving, native-protocol, native-ui, acquisition,
   portable-release, tooling. If code changes, rerun affected scope
   and complete assembled gate. Keep original source/GPU tests incl
   wide coverage. If any correctness/admission issue, repair or reject;
   if no integrated benefit, remove losing policy while preserving only
   clean useful primitives. No speedup claim until measured.
5. Record actual decisions and numbers in CURRENT_BASELINE and owning
   model-execution TODO. Sign owned implementation + results only after
   acceptance, sync X2 by Git bundle, verify clean and idle and no owned
   jobs. Do not push without explicit current approval. Avoid running
   all hardware and gates just to update documentation.

## 9. Execution and environment recipes (verify actual live paths)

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

For existing matched benchmark (on X2; preflight actual ownership first):

    export RAYON_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
    export HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0
    nix --extra-experimental-features 'nix-command flakes' develop --no-write-lock-file .#default -c bash -c \
      'bwrap --unshare-net --bind / / --dev-bind /dev /dev -- \
        python3 -B scripts/native-gpu.py --require-private-network -- \
        python3 -B tmp/zg-resident-upload-next/bench.py'

Redirect to tmp/zg-resident-upload-next/bench.log. Allow a coherent
deadline for four loads and joined cleanup (previous native ~140 s/load,
plus serving/retirements). Never shorten by killing a live GPU process
without managing actual ownership. Runner checks only lo and requires
GPU settled before/after each. It selects original source, backend rocm,
numerical native, cohort-width8, device-mib76800, workers1,
active-per-worker8, max-context1024, max-output3, offline,
enable-per-request-metrics. Prompt:
    <|im_start|>user
    Continue this list of integers, separated by commas, for many more terms: 1, 2, 3, 4, 5, 6, 7, 8,<|im_end|>
    <|im_start|>assistant
Exact expected token IDs [248068,198,760], input47, output3, length finish.
Use actual runner literal (newline after assistant included) and bench
tool; compare text digest and usage too. For small-model 47+16 use
24GiB/max-output16 and their previously recorded expected IDs, not 27B's.
Historical state27.sh builds release test with locked vendor config,
qwen35-hip,serve,acquisition --lib, uses actual original 27B ignored
native_hip_ragged_decode_matches_aligned_peers test, restores temporary
witness before launch, compare four prior digests. Verify no witness
residual even if build/test fails.

For the remaining L5 phases:

    export CARGO_BUILD_JOBS=8 RAYON_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
    nix --extra-experimental-features 'nix-command flakes' develop --no-write-lock-file .#default -c bash -c \
      'bwrap --unshare-net --bind / / --dev-bind /dev /dev -- \
        python3 -B scripts/native-gpu.py --require-private-network -- \
        bash scripts/check.sh --phase cpu-product --phase serving --phase native-protocol --phase native-ui --phase acquisition --phase portable-release --phase tooling'

Never bypass required private netns. Full gate no phase flags; 13 phases
as named. Reuse only appropriate exact-source phase results. Small-model
normal/tight SDK prior flags source root, model2b or08, clients8,
cohort8, NATIVE_GEMM=1, device bytes25769803776 or11292114944 (10769MiB);
see actual support harness. Use Nix Python (plain X2 python3 unavailable).
Run timed work as supervised bounded jobs; retrieve terminal state,
inspect actual logs and every semantic/retirement result, acknowledge
handles. Use no fabricated output, no new run receipt schema.

## 10. Pending work after the candidate (live owner plans authoritative)

- **Immediately:** finish §8 resident upload. Determine whether wider
  windows cut redundant authenticated reads or actor/barrier time. Further
  optimize only measured residuals: finite BF16 scan, row padding,
  dense borrowing, integrity/read granularity, bounded overlap if needed.
  Do not loosen hash/finite validation or asynchronous ownership.
- **ROCm:** 27B first-token gap (~300 ms C8/~82 ms C1) and large stock
  BF16 prefill; remaining singleton weight bandwidth (2B ~18.2ms).
  27B wide stock matrices still beat tested two-tile alternatives;
  narrow short-prefill reuse possible only with integrated gains.
  Row merge independent. Keep original numerics, compare fresh matched
  vLLM after meaningful serving change; do not claim global parity.
- **CUDA:** existing qualified small-model paths, optimize actual gate/up
  and vocabulary head, long-prefill/cached execution, optional providers
  only when qualified. CUDA27B independent same-contract oracle remains
  blocking numerical acceptance; no reinterpretation of cross-profile NMSE.
- **Vulkan:** native qualified full-model/source execution and performance,
  wider supported devices; not a fictitious vLLM Vulkan route. Desktop
  build/installer and native smoke maintenance, broader parity deferred.
- **Model breadth, service, UX, memory, composition, acquisition,
  multimodal and distributed:** all owning plans and their exact open
  items in companion; original delivery order, no hidden scope promotion.
  PS-F1/F2/F3 bounded accepted; advanced live GPU kernels, task DAGs,
  trials, checkpoints/restore, extension isolation, client-local artifacts,
  general distributed/elastic tiers, trained model breadth still pending.

## 11. Handoff maintenance and preservation

The companion is the exact delta ledger, reading concordance and complete
tracked spec inventory. The previous packs' exact historical tables remain
the record for older steps; user decisions and work items live in owning
plans. Do not copy 1,211 patches or every old unchecked marker into a new
active queue. Use git show for exact signed patches, git log --follow for
renames, git show <sha>:<path> for retired specifications. The original
historical object checks and coverage counts were revalidated in this
handoff. Unrecovered early material is explicitly marked in §3.

Run-local locations useful for current evidence: X2 tmp/zg-root-clear-next,
tmp/zg-root-clear-guard, tmp/zg-stock-prefill, tmp/zg-singleton-next,
tmp/zg-bandwidth-next, tmp/zg-large-prefill, tmp/zg-cold-load-next,
tmp/zg-resident-upload-next. Older target/prefill-projection-selected-trace
and earlier packs preserve earlier physical traces. L5 target/*-gate.log
and corresponding tmp sources/patches. These are not required permanent
test fixtures or new evidence machinery. Numerical/capability contracts
and durable results remain in source and CURRENT_BASELINE/TODO.

This handoff is documentation-only. It intentionally preserves an unaccepted
source patch in the working trees and a durable one-off recovery copy.
No new inference run, performance claim, remote push or publication.
The selected implementation is 3ead6187 until a future qualified
implementation commit. Current source and live plan decide next work,
not stale prompts.
