# ZeroGravity — comprehensive handoff through admitted larger prefill

**9 December 2026 (Singapore) · selected runtime f76bc980 · revalidated implementation ed7d4854b5f6a596c81d91fed8f6e511adad04d8 · L5 main**

[Complete history, specification and open-work concordance](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md) ·
[Copyable starting prompt](NEXT_AGENT_2026-12-09_ADMITTED_PREFILL.md) ·
[Current measured baseline](CURRENT_BASELINE.md) ·
[Live X2-first queue](../plans/model-execution/TODO.md#8-dec--host-prioritized-performance-revisit-queue).

This is the requested beginning-to-current takeover. It extends, rather than
replaces, the original design/specifications and every previous handoff.
The companion gives the non-overlapping committed-history bridge, original
decision-register recovery, complete preserved document inventory, source map,
rejected/blocked experiment distinctions, and all owning plans. Use it to
recover details that are deliberately not duplicated here. Live source, actual
executed results and the live owning TODOs take precedence over dated prose.
Do not use historical next-step instructions as permission to repeat completed
work or reapply superseded patches.

## 0. Exact checkpoint, recovery and host contract

- The interrupted 8 Dec UTC run had already landed **f76bc9809ab9ca211065759c9f68b5c691f5dec2**:
  source-owned 64/128 prefill capacity, native 2B singleton selection and
  pre-physical admission fallback. Its retained integrated.patch exactly
  matches the committed runtime diff. Both checkouts were clean and at that
  commit, one main worktree, no outstanding durable shell jobs. All13 full
  workspace phases and physical qualification were recovered and reread.
- Independent recomputation of the original ABBA JSON confirmed all36 exact
  requests and timings, actual prepared max_rows64/128. The final old
  summarizer assertion failed because the public health field prefill_rows
  remained hard-coded64 even on the actual R128 owner. The runtime scheduler
  used the selected plan; output, state and timing evidence remains valid.
  Do not rewrite the historical health JSON. Corrected at **ed7d4854**:
  health derives prefill_rows from the selected source plan. L5 source and
  serving gates pass; fresh ordinary X2 release build reports128 on the
  standard fit and64 on the actual9970MiB fallback. All12 fresh Micro/Short
  requests exact against their corresponding previous samples, same inventory
  and dispatch counts, zero refusals and two clean retirements. This is
  reporting-only, not a new performance selector or full13 gate.
- Exact implementation checkpoint ed7d4854; 1,242 reachable commits.
  This handoff's landing is documentation only. Verify ancestry rather than
  force exact HEAD if legitimate newer work exists. Cryptographic ED25519
  signature is good; principal/trust verification is not established because
  allowed_signers is absent. Never change trust to make a check green.
- **dotlink---l5 is the only source-authoring connector**. Repository:
  /home/pvl/spaces/abird/src/zerogravity. Use existing main only; no other
  branch/worktree, reset, clean, stash, remote changes, destructive operations
  or touching unrelated changes/staging. L5 is source and source-free checks;
  X2 is AMD/ROCm execution/testing only; A1 execution/testing only. Sync
  accepted source to X2 via Git bundle, verify bundle, ancestry and
  fast-forward; X2 never originates source edits. Temporary L5-authored
  qualification patches on X2 are execution overlays, not independent
  authoring. Revert only the exact owned overlay after execution.
- GPU retirement at recovery and after new smoke: X2 PCI 0000:c6:00.0,
  259,776,512B idle VRAM, busy0, no KFD owner. Both hosts' prior job lists
  empty. Recheck current availability; do not kill unrelated processes.
  No outstanding recovery patch. All earlier candidate patches are
  historical run-local diagnostics, not unapplied implementation.
- User requested coherent ~30-minute work units, longer/Medium runs where
  useful for physical work; no needless per-helper acceptance ceremonies.
  Keep active jobs supervised, collect result and join/retire before ending.
  Commit only owned accepted work, signed, no push/tag/publish/deploy,
  acquisition of new model weights, purchase, host/network/trust changes
  without separate explicit authorization. Preserve user-owned root README
  and previously delivered UX/release work.

Read-only on both hosts before writing or launching:

    cd /home/pvl/spaces/abird/src/zerogravity
    git status --short --branch
    git rev-parse HEAD
    git diff --cached --stat
    git diff --stat
    git worktree list
    git merge-base --is-ancestor ed7d4854 HEAD
    git log --oneline ed7d4854..HEAD

Query actual connector-owned job state (job_list/get/output) if prior work
was interrupted. Inspect nonzero exits, partial cases and cleanup separately.
On X2 inspect PCI/GPU/host capacity and KFD owners; do not assume a stale
inventory or a user's copied progress transcript proves completion.

## 1. Reading order and full history

1. [AGENTS.md](../../AGENTS.md) in full; [plan rulebook](../plans/README.md),
   active ownership and delivery order in [plan queue](../plans/TODO.md),
   [full implementation plan](../plans/FULL_IMPLEMENTATION_PLAN.md).
   These, the owning TODOs and current implementation are authoritative.
2. This document in full, then the [new complete history and open-work
   concordance](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md) in full.
   It extends the exact surviving commit history from ordinal1 through1242,
   including the historical landing of the previous handoff. Its inventory
   includes every pre-handoff tracked .agents record, not merely recent work.
3. [CURRENT_BASELINE](CURRENT_BASELINE.md) in full for relevant model-execution
   work. Read the entire newest X2-07, X2-06, realistic-profile and X2-05
   sections (through the provider-workspace entry), then earlier cold-load,
   kernel, prefill and comparator sections. All figures are scoped
   observations; the newest relevant accepted result governs.
4. [Provider-workspace handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md)
   and [its complete history/concordance](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
   in full. Read the [historical performance limits audit](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md)
   in full with the newer distinctions in §7 below and the companion.
   X2-01–06 core milestones are now complete; X2-07 is active. The
   provider pack's X2-05 instruction is historical.
5. Follow the companion's original-history map: resident upload and cold-load
   history; prefill/submission and ROCm performance history; staggered K/V
   and projection history; cached decode; desktop portability; native
   transfer recovery and programmable-stack history, then earlier full
   handoffs and original October specs/decision register. The entire
   original surviving record is integral, not optional. Never mistake a
   historical candidate, snapshot, proposal or stop condition for a current
   selector. The companion gives exact readable Git object references for
   the original October material and its known preservation limits.
6. Read complete relevant owning TODOs, especially
   [model-execution](../plans/model-execution/TODO.md),
   [cpu-gpu-optimization](../plans/cpu-gpu-optimization/TODO.md),
   [numerics-and-context](../plans/numerics-and-context/TODO.md),
   [memory-and-streaming](../plans/memory-and-streaming/TODO.md),
   [serving-and-speculation](../plans/serving-and-speculation/TODO.md).
   Read each linked spec and archived completed work as relevant. For work
   in other lanes, read their complete owning plans before editing.
   The top-level queue owns delivery and owner scopes; do not create a
   second checklist from this handoff or check a whole plan off for a
   bounded milestone.

## 2. Initial design and enduring implementation contracts

The product is a native Rust mathematical engine and common execution
fabric, local inference across real hardware, simple model/source discovery,
loading, routing and serving interfaces, and later programmable/elastic/
distributed/multimodal execution. Do not reduce it to a Python inference
wrapper, ONNX-only engine, per-model runtime, or collection of unconnected
backends. Original [10 Oct master plan](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md),
[vision](VISION_SCOPE_AND_PRINCIPLES.md), [architecture review](../archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md),
and [authority reconciliation](../archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md)
are still the source of the initial design. The full historic decision
register distinguishes 70 user decisions, 96 proposals and 74 questions.

### 2.1 Semantic execution, mathematical identity and source

- One source-authenticated semantic program and prepared closed regions.
  Model crates own real config/tensor-role/layer/position/state/rounding
  semantics. Model-neutral operators, region lowering, resource and
  execution ownership remain shared. Native/captured/compiled provider
  variants are lowerings of the same contract; exact escaping values,
  rounding, reduction order, causal boundaries and effects must hold.
  Compiler/command IR is transient; task and pipeline control are not
  another token scheduler. Preserve clean static dispatch, borrowed views
  and zero-cost Rust abstractions where natural.
- Original HF distribution / Safetensors primary; GGUF separate native
  codec; derived formats/quantization separately qualified. Prefer Q8/F16
  when relevant, not a replacement for the original BF16 comparison.
  No compulsory external export, hidden quantization, remote model code
  or new weight downloads. Source identity covers config, tokenizer,
  index and complete source objects; immutable held descriptors, exact
  axes/layout/row extents, whole-file and extent authentication, finite
  consumed values, explicit padding. Hash identity is not memory backing
  or authorization; retain the actual verified bytes/owner.
- [Semantic IR](SEMANTIC_IR_AND_COMPILER.md),
  [minimal execution spine](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md),
  [composition](COMPOSITION_AND_EXTENSION_CONTRACTS.md),
  [model semantics](MODEL_SEMANTICS_AND_COMPATIBILITY.md),
  [formats](FORMATS_QUANTIZATION_AND_LOADING.md),
  [immutable shards](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md),
  [derived quantization](DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md),
  [crate structure/naming](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md).

### 2.2 State, resources, completion and scheduling

- One private complete StateRoot per session. KV, convolution, recurrent
  GDN and position agree at the committed causal frontier. Commit all
  domains before output; separate candidate from published prior.
  Withheld/cancelled/speculative work preserves prior. Prefix/fork/restore
  require compatible original owner, geometry, generation and complete
  state domains. A GPU event alone is not proof of publication.
- Physical ResourceArbiter prices unique backing, native context, code,
  compiler owners, retained roots, scratch and staging; UMA CPU-visible
  and driver VRAM figures are not independent sums. Only exact admitted
  leases may be touched. Known pre-submission refusal permits bounded
  fallback; uncertain submitted work retains original resources, fences
  and quarantines. Actual completion and joined retirement before reuse.
  Do not spend unmaterialized backing reserved for configured roots.
- Fair scheduling; offered/queued/active/actual physical cohort/step-token
  budgets are different. No fake padded requests or fictitious occupancy.
  Actual original roots remain independent at every width. Greedy device
  feedback is committed authority, not a substitute for original state.
  Output delivery and backpressure independent from physical completion.
- [State transactions](STATE_CACHE_AND_TRANSACTIONS.md),
  [failure semantics](INVARIANTS_AND_FAILURE_SEMANTICS.md),
  [async resource commands](ASYNC_RESOURCE_COMMAND_IR.md),
  [memory and IO](MEMORY_RESIDENCY_AND_IO.md),
  [accelerator contract](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md),
  [batching/speculation](SCHEDULER_BATCHING_AND_SPECULATION.md),
  [goodput](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md),
  [gfx1151 cost/UMA safety](GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md).

### 2.3 Product, control plane and extensions

- Shared Service/Client/Rust SDK, CLI, native TUI, embedded Web,
  OpenAI-compatible serving and native MCP attach to the same original
  owners. Explicit discovery/inspect/preview, authorized acquisition,
  load, route, activation and serve are different operations. Typed
  grants and receipts, actual operation identity and retained observations
  survive reconnect. Attachment failures do not silently create a second
  embedded owner; preserve joined lifecycle and existing API/UX.
- Original architecture evolution v4–v5.1: minimum execution spine,
  independent compute/weights/state/cache placement and authenticated
  movement; routing/residency; actual multimodal tasks and verifiable
  assemblies, media clocks, task/QoS, cancellation, rollback and backpressure.
  Distributed, NPU/cooperative, compiled and broader multimodal lanes retain
  their own qualification and delivery order. Preserve original proposals
  without promoting them to accepted implementation.
- [Control/API protocols](../plans/programmable-service/API_AND_PROTOCOLS.md),
  [zero-config CLI and OpenAI contract](ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md),
  [routing](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md),
  [unified execution v5](UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md),
  [v5.1](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md),
  [verified assemblies](VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md),
  [real-time QoS](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md),
  [distributed placement](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md),
  [hybrid/drafter semantics](EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md).

### 2.4 Engineering and original decisions

Prefer clean, robust, intuitive, scalable and composable implementation;
shared primitives over duplicated model paths. Target measured hot costs
when efficient design is clear; otherwise clarity first. Keep correct
model-neutral primitives after a losing A/B if reusable elsewhere; remove
losing wiring and temporary diagnostics. Do not force deterministic text
by adding inference work or expensive evidence scaffolding. Numerical and
ownership correctness use appropriate actual source references and real
physical tests. vLLM is a workload comparator, not a universal numerical
oracle. Software-policy refusal is not performance failure; fix bounded
limits when authorized and fit permits. Ask before abandoning solely for
a limit that requires user approval. No bypass of source authentication,
numerical identity, actual admission, original owner, completion or trust.

Original [traceability](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md),
[P00–23 roadmap](../plans/IMPLEMENTATION_ROADMAP.md),
[H01–86 experiment hypotheses](../plans/EXPERIMENT_PROGRAM.md),
[integrated gates](../plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md),
[release acceptance](../plans/RELEASE_ACCEPTANCE_GATES.md),
[numerical policy](../plans/numerics-and-context/CORRECTNESS_POLICY.md)
remain the detailed design and acceptance map.

## 3. History and current product — preserve independent lanes

The companion recovers exact historical steps, records and the 18-commit
continuation from a2a0a027 (including the previous handoff). In outline:

| Period | Delivered scope / authoritative historical record |
|---|---|
|10–22 Oct|Initial architecture, Rust/Nix, GGUF and HF metadata/tokenizer, CPU correctness, resource/async/ownership and actual GPU operator/state qualification. [Beginning-to-November history](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md).|
|23 Oct–3 Nov|Source-derived execution, single-binary product, actual device/context admission, fabric transition and bounded Q0/Q1/Q2. [Transition specs](../plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md).|
|5–20 Nov|Populated HIP/27B, original windows/lifetime/budget repair, CUDA B2/B4/B8, GDN/attention, paged KV/COW/refill. [Completed archive](../archive/2026-q4/plans/populated-hip-serving/TODO.md).|
|21–25 Nov|Typed errors, authenticated materialization, closed regions, prepared resource/state/observation contracts, bounded Phase1 exit. [Exit handoff](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md).|
|25–28 Nov|Shared CLI/TUI/Web, OA supported subset and jobs, learned transcription/translation, text Realtime, optimized original-source comparisons. [OA-7D](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md), [UX11D](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md).|
|28–30 Nov|PS-F1/F2/F3, MCP/native attachment, durable receipts, exact control and transfer ownership. [Programmable stack](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md), [native continuation](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md).|
|30 Nov–3 Dec|Attached UIs, portable native transport/cache, Darwin APFS exact-name handling and cross-platform release foundations. [Desktop pack](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md).|
|3–8 Dec|Linux-first native ROCm/CUDA, exact cached decode, staggered and cyclic full-K, packed region lowering, root clears and matched baseline refreshes; cold upload/authentication/compiler and planned rocBLAS. [Provider workspace pack](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md) and preceding complete records.|
|8–9 Dec, new|X2-05 finite/dense transfer, staging reuse, bounded host prefetch, borrowed boundaries; realistic workload tooling; X2-06 real wider native cohorts and exact rotary; X2-07 ordered larger prefill and selected 2B singleton R128. Companion §B and current baseline.|

The approved root README and model-benchmarks SVG summarize the previously
delivered scopes, not current universal performance parity. Do not edit
the README without user authorization. Keep user-facing TUI features,
catalogue/discover, model lifecycle, backend/device selection, live
TTFT/TPS, placement/logs, mouse interactions and themes intact.

| Product/lane | Current qualified scope / explicit limit |
|---|---|
| Qwen3.5-0.8B/2B | CPU GGUF; original BF16 HIP and CUDA on qualified devices/contexts; HIP explicit C16/32/64 independent decode exact. 2B singleton R128 conditional; 0.8B R64. |
| Original 27B | HIP BF16 resident and qualified wide C16/32/64 at context512/85GiB. R64 production. CUDA same-contract independent numerical qualification still open. |
| Vulkan | Actual bounded 0.8B GGUF one-token musl/RADV path; broader native model and performance parity not established. |
| Gemma 4 E2B | Qualified CPU text/audio preview only; broader native support and dense/MoE remain open. Other model families/tasks require their own actual trained-source qualification. |
| Control, SDK/MCP, CLI/TUI/Web, OA | Bounded delivered foundational and supported-subset paths accepted; not universal task/API/extension coverage. Read complete owning service and serving plans. |
| Desktop/release | Maintain ten existing Linux/Windows/macOS artifacts/builds, dependency isolation and native smoke/installer foundations. Native macOS/Windows/APFS and hosted evidence are historical at their exact source; do not claim new hosted qualification for this local checkpoint. No public release or deployment in this handoff. |

**Delivery order: Linux x86-64 ROCm → CUDA → Vulkan.** Optional compiled
providers MIGraphX/TensorRT/IREE/ORT after qualified native parity; Metal
later, not implied. Keep CUDA27B numerical gap, desktop maintenance and
other platform/hardware/input scopes separate. Preserve the local
Renoir/gfx90c launch hold and existing CUDA0/4/8 geometry restrictions.

## 4. Selected runtime mechanisms and completed X2-01–06

### 4.1 X2-01–04 (already accepted before the last handoff)

- Auth32 with 1MiB grain, actual CPU/extent/charged-buffer and stack bound.
  27B matched ready82.483→59.656s. Actual18 shard workers/up to25 staged
  workers; real128MiB isolated spans exercise32. Not universal saturation.
- Exact-source HIPRTC reuse13/106,93 unique; in-process threads1–32
  serialize. Up to16 independent compiler-only exec children under actual
  exclusive8GiB compiler owner (480MiB per child plus parent), original
  target/library/options, joined before native actor module ownership.
  Selected 27B readiness60.904→45.986s, catalogue17.320→3.139s. SDK opt-in,
  qualified CLI registers worker; no persistent code cache or extra authority.
- Standalone native B2, active2/3, exact independent roots, scheduler
  [2,1]. Active3 with offered6 may lose to active2 because singleton survivors;
  do not infer B3 or disable B2. Actual CUDA policy remains separate.
- Dynamic rocBLAS scratch and planned factored geometry admitted by caller.
  Ordinary model floor64MiB (32MiB untested as model default); wide actual
  order64 direct/factored scratch for27B C16 48/24, C32 96/48,
  C64 192/96MiB. Queries cover 1,400 real cases, and actual 64/128/256MiB
  operator screens exact. Unknown query != zero. Factor panel order>128
  is a distinct layout limitation. Direct256/768 executed at256MiB;
  direct512/3072 requires960MiB from query only, not yet executed.
  No global fixed provider64MiB cap or old8-entry factor table.

### 4.2 X2-05 — cold resident transfer selected and qualified

Logical bulk transport through128MiB, ordinary operator read/workspace
bounds unchanged. Preferred24MiB, fallback8/1. Direct dense authenticated
borrow even with zero padding; pitched rows copied once and zero only
padding. Four-lane little-endian packed finite BF16 check (all encodings
tested), no arithmetic or authentication weakening. Reuse only uniquely
physically retired allocations. Independent next-window host preparation
worker retains two independently charged owners and joins on cancellation.
Actual GPU actor and original completion/quarantine authority unchanged.
Adjacent complete extent borrowed from preceding immutable same-issuer/
shard/adjacent descriptor with before/after stamp; copy actual verified
bytes to the next admitted allocation, not a hash permission. No third
staging allocation, no extra cache. NTFS retains authentication.

| Matched scope (each has its own control) | Readiness s control→candidate | Status |
|---|---:|---|
|Packed finite/dense direct 27B|46.485→41.740|selected|
|Packed finite/dense direct tight 2B|13.164→9.150|selected|
|Physically retired staging 27B|42.737→41.354|selected|
|Combined load-scoped scratch alone (pooled)|42.099→42.478|not selected alone; useful primitive retained|
|Host prefetch, initial / hardened|41.356→38.850 / 40.983→39.982|selected; actual fit required|
|Adjacent boundary reuse, 24MiB counterbalanced|39.856→39.351|selected, modest -1.27%|

Actual 27B transfer trace: 498 matrices, 2,668 windows,
54,286,417,920 physical bytes. All2,170 actual prefetches overlap preceding
copy-through-barrier; 3.561s intersection, 2.755s with actual HIP call.
Host copy/API timing is not independent device DMA. Additional R24
host envelope97.016MiB; serial fallback under actual pressure. Boundary
reuse avoids reread/hash of 1,784 actual1MiB extents at R24.
Fresh window screen16/24/32/64/128 all fit original16GiB host:
39.860/39.980/45.108/52.879/59.384s readiness. Larger sizes genuinely
slower in this path. Matched16/24 unchanged nearly tied; borrowed16
slower (40.603s), borrowed24 leads. Uninstrumented final ABBA had an
anomalous slow control (51.687s); don't claim raw15.6% as stable.
No newer matched 27B cold measurement at the R128/health checkpoint.
Existing actual state, SDK and affected/all-phase scopes are in baseline.

Keep missing individual8MiB+packing ablation, cross-matrix first-window
overlap and discrete-device DMA/consumer overlap open, not measured
losses. X2-05 core revisit complete; revisit on causal changes, not by
blindly rerunning old geometry sweeps.

### 4.3 X2-06 — actual native wide execution

Native HIP V2 explicit C16/C32/C64; Auto remains <=8, singleton cohort0.
Shared width algebra, logical 32MiB/member scheduling credit and physical
bounds are separate. Actual projection flattened rows, prepared native
kernels, variable-member convolution, GDN, greedy output, scheduler and
completion counters/wire metadata support wide execution. Physical state
root count2*active+2. No padded requests. The eight-position ragged rotary
bug (beyond member8) was found by independent state oracle, fixed using
one scalar sequence of actual positions in one GPU launch at wider
width, previous small path retained. Do not use pre-fix serving rates as
qualified current selectors.

All nine 0.8B/2B/27B C16/32/64 cases passed independent aligned-vs-ragged
full-logit, compact feedback and state replay. C64 readback host refusal
was a diagnostic ownership lifetime bug; release consumed readbacks,
retain committed feedback only. Attempted20GiB diagnostic host override
refused by original domain; no expansion required.

Actual 27B context512 on85GiB device,16GiB host: all230 measured
Micro/Short requests completed, one C64 Short admission refusal handled
through correct fallback, all three retire. Genuine full-width commits.

| Width | Model+context GiB | Micro tok/s | Short tok/s | Short p95 TTFT s |
|---:|---:|---:|---:|---:|
|16|64.35|28.62|25.31|9.74|
|32|71.57|36.31|40.95|16.64|
|64|84.67|35.57|45.66|32.98|

Single screens, not matched medians or recommendation for Auto. C64
prefill per-lane GDN fallback under complete-root and mandatory scratch
price explains dispatch inflation (Micro prefill70,231 vs C32 3,111;
both decode1,589/step). At86GiB smaller admitted GDN lane tiles preserve
outer C64 and cut total Micro81,898→18,730 dispatches, but35.74→35.57
tok/s; Short tile path unexercised under actual fit, rates44.16→44.11.
All130 pairs exact serving outputs; independent tiled-state witness
not executed. Candidate not selected. Retain design for changed scratch/
stage economics, not a blanket loss for unmeasured Short shapes.
Existing actual packed-prefill, separate from the tile candidate,
passed serial-vs-packed full state/logit/next decode at 2B C32/C64 and
27B C32, two32-row calls (base0/32), actual packed allocations.

## 5. Benchmark policy and honest current performance

Historical 47+3 came from a chat-framed integer-continuation prompt and
small generation limit. It remains an exact correctness/dispatch witness,
not a representative performance gate. User explicitly chose new rapid
profiles:

| Profile | Rendered input target | Natural output cap | Use |
|---|---:|---:|---|
|Micro|32|8|Every performance iteration|
|Short|128|128|Every performance iteration|
|Everyday|1024|128|Extended checkpoints/prefill|
|Standard|2048|256|Prefill/context checkpoints|
|Long|16384|256|Long-context investigations|

[Usage and examples](../../tools/serve-workloads/README.md).
Use committed real engineering corpus, local original tokenizer,
same pre-rendered raw completions bytes and non-thinking frame;
temperature0/top_p1/n1, natural EOS, distinct warmup, disable shared
prefix reuse for primary comparison; actual usage, not requested cap.
Qwen3.5 small-model Micro exactly32 and Short121–133, other bands ~5%.
27B has its own tokenizer manifest. Prepare once and retain same
inputs across arms. No forced output/deterministic runtime additions.
Existing exact mode unchanged; realistic mode records output divergence
and withholds matched ratio if material (per request >max(2 tokens,
20% max)), source/tokenizer or actual input/usage incomplete. C1
successive distinct prompts via closed-loop; explicit C8/other cohort
cells; offered concurrency not actual executed width. ABBA/BAAB
for meaningful selections, small smoke single samples labelled. Track
TTFT, actual output tokens, aggregate output tok/s, post-first-text
time/token (delivery/terminal inclusive, not true token ITL),
end-to-end, actual completed cohorts, admission and memory. No default
routine GPU/long suite.

Corrected original2B native/vLLM ABBA before selected R128, context512,
active ceiling32, pinned optimized vLLM0.33.0 ROCm7.2, all280 requests:

| Workload | Native / vLLM median tok/s | Native/vLLM p95 TTFT | Matched ratio |
|---|---:|---:|---:|
|Micro C1|42.40 / 46.76|35 / 37ms|90.68%|
|Short C1|42.59 / 50.05|85 / 53ms|85.10%|
|Micro C32|242.67 / 520.68|443 / 231ms|46.61%|
|Short C32|328.01 / 540.86|1.237 / 0.802s|withheld (5 length-divergent IDs)|

Actual Micro C32 only four C32 commits each, smaller cohorts complete
remaining work; investigate X2-09. Earlier initial2B C1 context18432
smoke Micro/Short ~76/75% vLLM, Long TTFT52.702 vs5.380s, actual
16,386 input. Neither comparator is a fresh matched vLLM measurement
after R128. Long gap remains substantial. Do not generalize parity from
old 47+3 or compare unrelated capacities as a matched speedup.

## 6. Last accepted implementation — X2-07 selected 2B singleton R128

Immutable original source geometry now explicitly supports 64/128-row
region capacity, distinct from ordered64-token GDN subchunks. Only
authenticated original Qwen2B + HipRocBlasBf16MixedV2 may build128;
larger region requires active1/cohort0 and actual qualified native stock
full-K/ordered FP32 product closure plus fit. Default build_plan stays64.
Larger projection/conv/attention region shares work; recurrent GDN
subchunks alternate an admitted private intermediate plane with final
private candidate, prior root untouched. No intermediate publication,
new per-member kernel, extra root, provider shape guessing or hidden
environment override. Larger shape semantics stay in source plan; provider
geometry/price/physical ownership stay in shared native execution.

HipTextAdmission retains exact source/plan, prepared executable,
cold layout, control lease, device and policy from preflight through
physical preparation. Resource/Unsupported refusal before creating GPU
actor drops candidate and independently admits64; other errors propagate.
No second selection or retry after physical/uncertain work. Scheduler and
tokenizer/model use actual selected plan. Public health now derives
prefill_rows from that plan (ed7d4854), matching prepared max_rows.

| Actual configuration | Production selection |
|---|---|
| Qualified native original2B singleton, stock routes and actual fit | R128 |
| Same geometry, R128 pre-client refusal | R64 |
| 2B C8 or other explicit wider cohorts | R64 |
| 0.8B / 27B native singleton or any unqualified source/profile/backend | R64 |

Full actual integrated native A–B–B–A at context18432/24GiB/16GiB,
four fresh loads, all36 exact requests and zero errors/refusals:

| Workload | R64→R128 median p95 TTFT | R64→R128 median tok/s |
|---|---:|---:|
|Micro|43.830→43.339ms|36.36→36.64|
|Short|106.456→67.966ms|36.65→37.69|
|Everyday|0.892460→0.564855s|21.80→25.44|
|Standard|2.022109→1.363496s|21.61→24.34|
|Long|50.977572→44.866675s|2.05→2.28|

Short -36.16%, Everyday -36.71%, Standard -32.57%, Long -11.99%;
Micro near unchanged. Additional mandatory workspace26,890,240B
(~25.65MiB), unchanged host upper16,596,362,004B, root reserve
1,894,514,688B and4GiB context. Actual9970MiB tight total envelope
(context512) leaves8,918,092B model margin at64, too small for128;
fallback before owner creation, exact old admission inventory and six
matched Micro/Short pairs, unchanged dispatch. C8/0.8B scope smoke
also retained64; total34 additional measured requests.

All65–128 terminal lengths bit-exact in diagnostic same allocation
vs original64 partition; actual selected three real prompts122/1016/2042
full state/logits and subsequent decode match original64 digests.
Earlier aligned320 exact. f76bc980 full13 isolated workspace phases passed;
ed7d4854 source/serving + actual12 Micro/Short exact post-fix. No new
unknown-completion injection and no new whole-gate run for reporting-only
correction; reuse unchanged prior physical safety evidence.
See baseline first section for exact digests, run scopes and all figures.

## 7. Non-selected experiments and limits — don't repeat or mislabel

- 2B R256 whole projection, original0.8B R128 whole, 27B R128/R256
  whole change numerical state. 0.8B Micro serving exact but Short/
  Everyday/Standard/Long differ, and three medium state witnesses differ.
  Real mathematical failures, not policy refusals; do not enable these.
- Restoring actual64-row projection, sibling and compact FFN shapes inside
  larger outer region preserves aligned witnesses (2B R256,27B R128/256).
  2B actual122/1016/2042 full-state/logit/next-decode exact: R64 direct
  prefill.118/.705/1.629s, R128 whole.076/.406/1.052, R256 tiled
  .108/.643/1.514; R128 leads. 27B context2304 R64 vs R128 projection64
  exact .859→.864/7.004→7.003/16.188→16.021s; essentially tied.
  Context4096 requested17,974,151,956B > original16GiB host preflight:
  policy/resource refusal before physical preparation, not speed/numeric
  failure. Context2304 fits actual prompts and unchanged domain.
  Use original approved weights and actual source shape/fit. Larger
  regional timing alone does not qualify source arithmetic.
- X2-05 larger pipeline windows32/64/128 did execute and lose;
  early24MiB refusal was later superseded by actual fastest24.
  Combined packing-only route did not earn selection; selected later
  host overlap and boundary reuse are distinct measured consumers.
  Missing8MiB+packing ablation and independent DMA untested.
- X2-06 C64 actual GDN tile smaller-lane Micro loss/neutral is scoped to
  measured86GiB model; Short never selected that tile. No blanket loss.
  C64 width capability accepted independent of throughput superiority.
- Historical audit retains true cyclic row relocation arithmetic failure,
  unequal-frontier CUDA state mismatch, alternative stock solution,
  occupancy/fusion, two-activation-tile and one-page same-stream losses,
  old graph/eager-delivery/compiler-exhaustion incompleteness and
  dependency/fixture/transport failures. Read original audit §4 plus
  newest baseline. Reopen only on material mechanism, geometry, host,
  provider or fit changes. Keep original exact reduction order; don't
  invent a new tolerance or rerun unchanged losing selectors.

## 8. Immediate continuation — X2-07 remaining work

This is a proposed implementation order within the existing live X2-07
item, not a new user requirement or plan closure. Start from measured
largest real costs. No need to repeat selected 2B singleton integration
or previous full state/terminal sweeps.

1. Profile actual original 0.8B and 27B prefill projection geometries
   and stage costs under the R64 arithmetic and representative Micro/
   Short plus 1K/2K as appropriate. Compare exact selected stock rocBLAS
   solutions/order, grouped sibling and compact FFN path, K tiling/
   stagger, RMS/gate/attention/GDN, mandatory scratch and actual
   provider execution time. Do not treat launch count alone as speed.
2. Investigate fast exact-order larger projection alternatives, with
   same original 64-row reduction/traversal or demonstrably identical
   larger stock solution. Reuse common packing/ordered primitives and
   original native code. Avoid blanket full-projection128/256 for0.8B/
   27B; the existing whole-region route fails. The exact projection64
   variant is a reference/reusable mechanism, not a measured 27B win.
3. Separate peak mandatory activation/projection scratch from optional
   immutable stock-BBS placement and prepared GDN tiles. Preserve all
   configured private roots, real memory liveness/ledger and provider
   workspace. Wider outer prefill cohorts (start actual C8 on fitting
   small models, then C16/32/64/27B as fit permits) are unqualified
   independent work; preserve ordered64 recurrence/one-token tails,
   per-member state positions and original physical publication.
   Use existing same-width packed-vs-serial and independent state tests;
   check actual selected route, not offered concurrency.
4. Profile meaningful long-context stage time, including 16K on fitting
   model and medium prompts where needed. R128 reduced Long TTFT only
   ~12%, still far from earlier vLLM reference. Measure actual
   projection/attention/recurrent/host costs; do not assume a single
   bottleneck from previous dispatch counts. Optimize and benchmark actual
   TTFT/throughput without Micro/Short regression. Refresh matched optimized
   vLLM on the new same-capacity selected baseline at useful checkpoints.
5. Only select exact numerically and physically qualified useful routes;
   retain original fallback, actual fit and lifecycle. Extend actual
   scope when useful, not exhaustive factorial tests. If a software
   ceiling prevents a useful measurement, fix authorized constraints or
   ask before abandoning; distinguish actual non-fit, unsupported math,
   unexecuted, interrupted, measured loss and accepted. Keep 27B CUDA
   numerical gap and desktop work separate.

Next live queue after the remaining X2-07 unit:

| Item | Work to do |
|---|---|
| X2-08 | Compact greedy HIP graph replay, stable controls, actual provider/stream/capture legality, original completion/fence; measure host dispatch and graph children/latency. |
| X2-09 | Mixed arrivals, initial fill, pairing, refill and eager post-commit output. Actual C32 partial fill, active3 B2 singleton survivors. Trace and compare real completion/progress; old CUDA eager attempt incomplete, not universal loss. |
| X2-10 | Truly independent admitted buffers/pages and transfer/consumer overlap under constrained fit; reuse retirement ring. X2 unified memory != independent PCIe DMA; retain fully resident default. |
| X2-11 | Context/output liveness pricing, actual source semantic support for small64K/128K and other fitting cells; current32K/512 policy, bounded observations/backpressure and independent populated-state oracle. |
| X2-12 | Reuse retained exact-order primitives on material changed geometry/consumer; fix genuine arithmetic errors first; no blind repeat of old losses. |
| X2-13 | Actual source-trained MTP and target-authoritative speculative decode, exact rollback/verification/state/grammar; only approved cached input. |

Host-01 compatible NVIDIA, Host-02 genuinely non-fitting larger cells,
Host-03 distinct architecture/discrete/multi-GPU/Vulkan evidence,
Inputs-01 missing independent exact reference/model input and
Conditional-01 historical scoped losers remain live deferral rows with
explicit resume conditions. Read the actual owning queue in full.

## 9. Operational recipe and source map

Use declared Nix/Cargo inputs with trusted normal acquisition, separate
fetch from isolated execution; no invented offline-only dependency
blocker. Do not acquire model weights or change system trust/privileges.
Set PYTHONDONTWRITEBYTECODE=1, python3 -B. Ordinary L5 default
CARGO_BUILD_JOBS=8 RAYON_NUM_THREADS=4, adjust for actual memory. On
connectors sharing outer network, the mandatory existing private harness:

    nix --extra-experimental-features 'nix-command flakes' develop --no-write-lock-file .#default -c       bash -e -c 'export CARGO_BUILD_JOBS=8 RAYON_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1;       bwrap --unshare-net --bind / / --dev-bind /dev /dev --       python3 -B scripts/native-gpu.py --require-private-network -- bash scripts/check.sh'

Phase flags only for concrete failure/affected recovery; complete assembled
gate last when accepting implementation. Physical real source/state,
ownership and serving checks remain separate. Do not run routine long GPU
campaigns or duplicate accepted evidence. No unsupervised work.

X2 gfx1151, qualified ROCm7.2.4, original cached Qwen snapshots under
XDG cache abird/zerogravity/models/snapshots (discover actual configured
root, no new weights). Retained original manifests:
0.8B d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c,
2B 88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52,
27B 98cea13c169310196c4d8a113765f8fe58ab7a7961f0d1be69212c70dba8015e.
Do not hard-code as a general supported-source whitelist or repin
dependencies. Reuse original verified cached vLLM environment and launch
recipes from prior handoffs, source/actual configuration verified.
Run owned native and vLLM serially on same GPU; loopback/private network.
Current run-local logs/binaries are not release inputs or permanent
acceptance gates.

Read relevant actual code (full source map and run-local evidence in
companion):
- Model semantic region: crates/zerogravity-model-qwen35/src/plan/forward.rs
  and source/binding/window_model/forward_source.rs.
- Serving select/health: crates/zerogravity/src/builtins/text/qwen_source/{load,execute}.rs,
  plus load/ragged_decode_tests.rs (existing oracle). Workloads
  tools/serve-workloads.py, tools/serve-bench.py, tools/serve-compare.py,
  tools/serve-matrix.py, tools/serve-lifecycle.py.
- Cold admission and actual owner:
  crates/zerogravity-gpu/src/resident_inference/resident_text.rs
  (HipTextAdmission), resident_program/text_execution/{cold,layout,body,math,execute,prepared,cohort}.rs,
  cohort/{gdn,projections,attention}.rs, source_attention/rows,
  source_rotary/kernels.rs, hip/ordered_rows.rs, source_gdn/chunk,
  resident_program/bf16_projection.rs and its consumers, hip/dense,
  vendored cubecl-hip actual native provider (rocblas/prepared_native).
- Physical/source transfer: zerogravity-artifacts/src/{ssd_extent.rs,source_weights/tensor_window.rs},
  zerogravity-gpu/src/resident_leases/resident_matrix/{layout,source,upload}.rs,
  upload/prefetch.rs, source owner and resource arbiter. No separate
  staging/retirement authority.
- Worker/scheduler/metrics: zerogravity-engine/src/router/{waves,worker,dispatch,statistics,token_metrics}.rs,
  core provider geometry and original state/root contracts.

Closeout: preserve original accepted f76bc980 full13 and actual
ed7d4854 reporting correction evidence. Signed checkpoint, no push.
The new history companion and copyable prompt are navigation, not
additional runtime changes. Proceed with live X2-07, not recovery of any
earlier candidate or blanket repeated tests.
