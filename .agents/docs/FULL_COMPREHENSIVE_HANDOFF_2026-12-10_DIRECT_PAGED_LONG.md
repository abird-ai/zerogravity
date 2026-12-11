# ZeroGravity — full comprehensive handoff through direct paged KV, cohort prefill and Long-context recovery

**10 December 2026 (Singapore). Source-authoring host L5. Last accepted runtime
`db77d1d8fb04f2e14aac5c71404f3c1def28d64f`. Documentation checkpoint before
this handoff `5a34f8d84ec66e54e8bbe71fe2a91557217a8295`.**

[Copyable next-agent prompt](NEXT_AGENT_2026-12-10_DIRECT_PAGED_LONG.md) ·
[Complete new history, measurements and record inventory](ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md) ·
[Live baseline](CURRENT_BASELINE.md) ·
[Owning X2 queue](../plans/model-execution/TODO.md#8-dec--host-prioritized-performance-revisit-queue) ·
[Previous master through compact KV](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md).

**Later continuation:** [Current flight-boundary master](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_FLIGHT_BOUNDARY.md) and [new starting prompt](NEXT_AGENT_2026-12-10_FLIGHT_BOUNDARY.md) supersede this snapshot’s operational starting state. Keep this whole original master and its history as required historical reading.

**Later 10 Dec continuation:** selected QK runtime5bc2cb8a and the
[real-workload policy/retest review](REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)
supersede this snapshot's starting checkpoint and benchmark selection policy.
Read live AGENTS.md, plan, CURRENT_BASELINE and that review before proceeding.
Everyday/Standard/Extended8K/Long and larger admitted contexts are the primary
optimization objectives; Micro/Short remain rapid diagnostics, not vetoes.

This is the current beginning-to-present continuation entrypoint. It connects
the original October design, all surviving historical decisions and plans,
every reachable implementation checkpoint and recent exact results, all
owning work items, and the next coherent engineering task. The new history
companion contains the complete post-35c8d9d6 record and a current navigation
inventory. Existing earlier comprehensive handoffs remain integral; no
older records are removed or replaced by an abbreviated summary. Original
retired documents and the useful rejected recent source variants are
preserved in the documentation archive, not reactivated as current work.

## 0. Verified starting state and operating contract

### 0.1 Last actual state

At 5a34f8d8 before this handoff, both existing main checkouts were synchronized;
the only runtime since db77d1d8 is unchanged. X2 clean, GPU VRAM250830848B,
busy0, empty KFD owner set at the last verified retirement. L5 only unrelated
pre-existing unstaged AGENTS.md Nix store-hygiene addition. No owned dirty
runtime changes, staged paths, or active owned jobs. Other independent jobs
are not ours; do not displace them. Revalidate actual checkout/ancestry,
dirty files and availability on takeover; these observations are not a
future guarantee.

Previous interruption was recovered: outstanding native UI, acquisition,
portable release and tooling passed in retained
`tmp/zg-grouped-long/pending-gate.log`. Old job record expired; log records
all four passes and selected-phase success. Combined pre-narrowing gate
passed first nine, final narrowed release build on X2 and focused
qwen-source-qualification --tests on L5 passed. All categories covered
across split runs; no claim of a single new full gate on the exact final
narrowed bytes. Prior a446d53d and 5a3f1bbc full13 gates passed.
All original physical and serving results retain their actual scope.

The most recent R4 and R2 experiments are **rejected**, not pending applied
code. Both passed all48 fixed-shape full-state/readout comparisons across
eight members through 16,017 prompt tokens plus decode, but failed to
demonstrate meaningful Long serving gains and had unresolved output
differences. The owned candidate diff was verified and reversed on L5,
patches and raw results preserved. 5a34f8d8 is a signed docs-only checkpoint.
The archive copies in this handoff do not change runtime. No old overlay
to apply. No new weights, vLLM run, physical CUDA result, or desktop release.

### 0.2 Host, Git, authorization and cadence

**dotlink---l5 is the only source-authoring connector.**
Repository /home/pvl/spaces/abird/src/zerogravity. Use the existing main
checkout only. X2 is AMD/ROCm execution/testing only; A1 is NVIDIA
execution/testing only. Historical references to L5 GPU qualification refer
to the hardware/permissions at that time, not current authorization to use
L5 for physical execution. Sync accepted code by Git bundle, verify and
fast-forward the existing execution checkout. Temporary L5-authored
qualification overlays on X2 are allowed for execution; reverse exactly the
owned overlay after the run. Never originate source edits on X2/A1.

Preserve unrelated changes, staging, caches, generated work, historical
records and the user-authored root README. No new branches/worktrees, reset,
clean, stash, history rewrite, remote reconfiguration, push/tag/publish,
public deployment, new model weights, spending, host/network/trust changes
without separate explicit authorization. Signed owned checkpoints only.
ED25519 signatures are cryptographically good; allowed_signers principal
verification is unavailable. Do not configure trust to obtain a green check.

Read AGENTS.md in full, including its existing dirty additions: shared
conventions, store hygiene, single-main topology, ownership, source/test
separation, reusable-primitive preservation, user turn cadence and mandatory
private network. Do not incorporate the unrelated AGENTS.md change into the
handoff commit. Normal declared Nix/Cargo dependency acquisition is authorized;
separate it from isolated execution. Do not invent an offline-only requirement.
Never copy a whole worktree into Nix store through builtins.getFlake with a
path fetcher, pin store artifacts via target symlinks, or perform host GC.

User direction: clean, robust, intuitive, scalable, elegant, composable Rust.
Favor static dispatch, borrowed views, zero-cost abstractions, one shared
primitive per actual concept. Prefer a simple fast design when clear;
otherwise clarity first with targeted hot-path optimization. Use substantial
end-to-end units, prioritize largest measured costs (especially TTFT), fast
feedback, and no artificial per-helper acceptance ceremonies. Reuse the
existing meaningful numerical/state/fault/ownership/serving checks; do not
proliferate fixtures, SHA pinning, generated receipts or evidence scaffolding.

Small repeatable net-positive changes compound; do not impose an arbitrary
minimum gain or universal no-regression rule across unrelated regimes.
A measured negative result rejects a selector/consumer, not a useful shared
primitive. Keep correct kernels, layouts, transports and resource mechanisms
cleanly reusable even without a current consumer; remove temporary wiring
and benchmark knobs. Delete only unsafe/incorrect or strictly superseded
implementations. Policy/software bounds are not measured performance losses.
Raise authorized bounded limits when real fit permits, or ask before
abandoning an opportunity requiring authorization. Preserve numerical,
authentication, actual ownership, completion and memory admission contracts.

Work in coherent roughly30-minute turns, shorter where a useful checkpoint
is reached; keep user informed with concrete results. Use independent
subagents/lanes when genuinely available, with explicit scope and shared
device/build ownership; do not pretend delegation exists. Medium/long
physical tests are useful when needed, not ordinary routine fixtures.
Collect terminal results and join/retire all owned work before closeout.

### 0.3 First actions, read-only

Inspect L5 and X2 actual main/HEAD, staged/dirty/untracked files, ancestry
and worktree lists, and relevant known owned jobs. Review any newer work.
On X2 inspect PCI0000:c6:00.0 VRAM/busy and /sys/class/kfd/kfd/proc; do not
kill or displace unrelated work. Compare committed owned bytes to any
retained result only when needed for recovery. If at this checkpoint,
do not repeat previously completed tests for unchanged source. Inspect
actual new work and the recorded split-gate limits before proceeding. No reset, clean, stash,
new branch/worktree, or network/trust changes.

## 1. Required reading order and full historical context

1. Read AGENTS.md in full (including existing unrelated dirty edits),
   [plan rulebook](../plans/README.md), [live queue](../plans/TODO.md),
   [full implementation plan](../plans/FULL_IMPLEMENTATION_PLAN.md).
2. Read this master in full (§§0–9), then the
   [complete direct paged history companion](ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md)
   §§A–F. It contains every subsequent commit, original detailed measured
   records (including rejected/failed cases), live code boundaries, actual
   artifact paths, all preserved record links and owning plans.
3. Read [CURRENT_BASELINE](CURRENT_BASELINE.md), the 10 Dec sections through
   the 9 Dec compact KV/zero-suffix entries; then the actual
   [model-execution TODO](../plans/model-execution/TODO.md) in full and its
   linked specs, particularly X2-07–13 and Host/Inputs/Conditional rows.
   [ROCM parity architecture](ROCM_PARITY_ARCHITECTURE_2026-12-09.md) and
   [performance compounding review](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md)
   in full. Current source and results supersede early priorities.
4. Read the [9 Dec predecessor](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md)
   §§0–9 and its [complete history companion](ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md)
   §§A–E, then the [packed-attention](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md)
   and [admitted-prefill](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md)
   handoffs and [prefill history](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md).
   Their continuation commands are historical; original architecture and
   actual results remain authoritative at their recorded scopes.
5. Follow §3's chronological history and each referenced earlier handoff/
   history pair, original master plan, original decision register and
   actual specifications. The [original October archive](../archive/2026-q4/docs/original-design-2026-10/README.md)
   now includes four exact recovered retired records; distinguish historical
   proposals/questions from user-approved decisions. The full surviving
   file inventory is companion §F. Read long files by sections/line ranges,
   record a reading checklist, do not silently skip truncated output.
6. For X2 performance specifically, read the
   [8 Dec limits/refusal audit](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md),
   [exact-reference prefill screen](ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md),
   [projection history](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md),
   [prefill/submission history](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md),
   [cold-load history](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md),
   and [workspace history](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md).
   Review [rejected Long variants and exact witness overlay](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md)
   as evidence and reusable design, not selected source.

A context-limited agent should establish current core and read all relevant
prior technical records before changing that area; do not claim to have
read the entire huge historical archive if only navigating it. Keep history
as integral context, not competing live instructions. Source, actual
qualification, live owning TODOs and later user decisions outrank dated
snapshots.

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

## 3. Complete chronological history from the beginning

The first surviving root is be95424837deb7919adf34503db71d27d3ad3adb
(13 Oct; original master plan dated10 Oct). The history includes earlier
rewritten source/design provenance; do not claim the current Git root is
the day all design work began. The complete earlier implementation and
decision ledgers are retained in complementary intervals below. Read the
linked main bodies, appendices, actual specs and all original open-work
concordances; no older document is deleted or replaced by this snapshot.

| Reachable ordinal range | Last implementation or documentation checkpoint | Full preserved history |
|---|---|---|
|1–939|05c54e5d|[27 Nov OA7D](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md) Appendix C; its earlier detailed records|
|940–961|683ac065|[30 Nov programmable history](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md) Appendix B earlier bridge|
|962–1001|f9368ec1|[29 Nov programmable stack](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md) Appendix B|
|1002–1023|196f5e05|[30 Nov native history](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md) Appendix B|
|1024–1069|7318982e|[3 Dec desktop history](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md) §B|
|1070–1178|6cab5d4e|[6 Dec cached decode](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md) Appendix A|
|1179–1189|0bb9a5a7|[7 Dec weight projection history](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md) Appendix A|
|1190–1202|06516294|[8 Dec performance history](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md) §A|
|1203–1211|3ead6187|[8 Dec cold-load history](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md) §B|
|1212|d9ba231b|Historical resident-upload documentation handoff and candidate|
|1213–1224|a2a0a027|[8 Dec workspace history](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md) §§A–B|
|1225–1242|ed7d4854|[9 Dec prefill history](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md) §B|
|1243–1252|6ca3a65d|[Packed-attention handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md) §5, all ten intervening commits|
|1253–1267|35c8d9d6|[9 Dec KV-storage handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md) §5 and [complete post-packed history](ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md) §§A–B|
|1268–1275|5a34f8d8|§5 here and [new direct paged history](ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md) §§A–C|

Exact source and recorded decisions are retrievable without a checkout
change: git show <commit>, git log --reverse, git diff <base> <end>.
All older tracked records remain; the complete inventory in previous
companion §F covers .agents/docs, .agents/plans, .agents/prior-art,
.agents/research and original public engineering/specification documents.
At 6ca3a65d there are 207 tracked files in those four .agents surfaces.
The post-ed7d delta adds the admitted-prefill and packed-attention packs,
exact-reference screen, and original decision register; later commits
add parity and compounding records and update the same owning plans.
See the new companion §F for the current inventory. Do not treat generated inventory count as an acceptance gate.

### 3.1 Original decisions and documented preservation limits

Read the original [recovered decision register](ORIGINAL_DECISION_REGISTER_2026-10-17.md)
as historical material, including U-001–070 (70 user decisions),
P-001–096 (96 proposals), O-001–074 (74 open questions) and its process
corrections. A proposal/question is not an accepted requirement; later
user decisions, current AGENTS and actual implementation supersede old
recommendations. The original register bytes came from the readable
1b761119:.agents/plans/DECISION_REGISTER.md; they are now retained in this
docs snapshot, not reactivated as a live plan.

These four original documents are now preserved verbatim under [the original October archive](../archive/2026-q4/docs/original-design-2026-10/README.md). Their source objects are still readable; consult the archived files (or these exact original Git bytes) where historical rationale is needed:
```sh
git show 1a22597d:.agents/docs/FULL_COMPREHENSIVE_AGENT_HANDOFF_2026-10-17.md
git show 7e61cb63:.agents/prior-art/PRIOR_ART_HISTORICAL_MASTER_HANDOFF_V2.md
git show 7e61cb63:.agents/prior-art/DESIGN_EVOLUTION_V3_SNAPSHOT.md
git show 7e61cb63:.agents/research/COMPREHENSIVE_MULTIMODAL_DESIGN_HANDOFF_2026-10-15.md
```
The old 94-source/13-appendix/three-snapshot aggregate survives. The older
rewritten33-node graph, later129/191-source aggregates, complete70 deleted
reports and exact H15 title/evidence were not recovered in the earlier
preservation work. Do not invent them or claim complete reconstruction of
lost history. See previous companion §A and the 17 Oct correction. This
handoff retains all currently known surviving paths and that limitation.

### 3.2 Design and work progression

| Phase | Actual history and required retained records |
|---|---|
|10–22 Oct|Original architecture/master plan, source identity and Rust/Nix foundations, CPU BF16/GGUF math, Qwen/Gemma source semantics, typed resource/state/async ownership, actual early GPU math. Original specs in §2; [beginning-to-Nov history](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md).|
|23 Oct–3 Nov|Source-derived execution, product CLI/device/context admission, fabric transition and bounded Q0/Q1/Q2. [Transition design](../plans/fabric-vnext-transition/README.md), all transition specs/checklist; [fabric-vnext](../plans/fabric-vnext/README.md), decisions and remaining scopes.|
|5–20 Nov|Populated HIP/27B, original windows/lifetime/budget repair, CUDA B2/B4/B8, GDN/attention and paged KV/COW/refill. [Populated HIP archive](../archive/2026-q4/plans/populated-hip-serving/TODO.md); [14 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md), [15 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md), [18 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md), [20 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md).|
|21–25 Nov|Typed failures, authenticated materialization and original resource/page boundaries, actual prepared regions, observation/state transactions, bounded Phase1 exit. [21 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md), [22 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md), [23 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md), [24 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md), [24 Nov foundations](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md), [25 Nov foundations](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md), [Phase1 exit](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md).|
|25–28 Nov|CLI/TUI/Web usability, actual OA supported subset, async jobs, learned transcription/translation and text Realtime. [UX9B](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md), [UX-PM1](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md), [OA4B](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md), [OA7D](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md), [UX11D](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md). OA7E later accepted; no blanket API claim.|
|28–30 Nov|PS-F1/F2/F3 bounded common service foundation, MCP/native attach, original grants/receipts and transfer control, reconnect and retirement. [29 Nov](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md), [30 Nov](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md) and [history](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md).|
|30 Nov–3 Dec|Attached UI source, cache, profile, listener and original owner operations; portable native transport, APFS exact-name fix, desktop/package/build foundations. [Desktop handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md) and [history](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md).|
|3–7 Dec|Linux-first cached decode, actual full-K/cyclic/staggered projection geometry, shared packed paths and precise numerical contracts. [6 Dec](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md), [7 Dec](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md), [projection history](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md).|
|7–8 Dec|Prefill/submission, native root clears, revised comparators, cold resident upload and host authentication/RTC bottlenecks. [Prefill/submission](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md) + [history](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md), [resident upload](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md) + [history](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md), [provider workspace](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md) + [history](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md).|
|8–9 Dec through ed7d4854|X2-05 dense/packed finite transfer, joined retired staging and host overlap, adjacent window reuse; realistic work profiles; X2-06 real wide decode/rotary/fit; X2-07 ordered outer prefill, selected2B R128, actual health fix. [Admitted prefill](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md) + [full history](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md).|
|9 Dec through6ca3a65d|Recovered reusable primitives; exact-reference partial projection; original0.8B/27B R128 selected; shared long attention group/reuse/native lowerings; original2B R256 and packed temporal V selected; §5.|
|9 Dec through35c8d9d6|Recovered packed QK/max; native packed FFN and GDN; parity attribution and scoped compound gains; medium/six-head attention; canonical BF16 KV and certified zero tails. Previous master §5 and its history companion retain every step.|
|9–10 Dec through5a34f8d8|Direct compact HIP immutable paging, cold metadata and table admission, scoped automatic C1/C8 selection, batched append/decode and scoped multi-query prefill, prompt tokenizer lifetime fix, fixed-shape C8 Long oracle, rejected grouped/PV R4 and R2. §5 and the new companion retain every intervening step.|

Older NEXT_AGENT prompts, former candidate patches, CURRENT_HANDOFF and
historical checkout labels are not current recovery instructions. Keep them
for context; never reapply historical code simply because a dated snapshot
mentions it. The new copyable prompt is the only current takeover prompt.

## 4. Current accepted product and baseline

### 4.1 Independent product lanes

| Product/lane | Actual qualified scope and limits |
|---|---|
| Original Qwen3.5 0.8B/2B | CPU GGUF and original BF16 HIP/CUDA on qualified devices/contexts. Native HIP V2 singleton R128 with cold R64 fallback, original2B conditional long-context R256; compact canonical BF16 KV and certified zero-tail reuse. Direct compact paging automatically selected for measured native2B C1 R256 and active8/cohort8 R64 aligned >=16K context, page128, cold contiguous fallback. Explicit C16/32/64 independent decode physical checks exact at earlier scopes; Auto<=8.|
| Original27B | HIP BF16 resident and exact wider singleton R128; compact BF16 KV and six-head attention selected, direct page explicit full-state and C2 ragged qualified, actual explicit C16/32/64 at earlier context512/85–86GiB scopes. No automatic direct page selector or six-head multi-query selection. Larger context/fit and throughput open. CUDA independent same-contract populated-state oracle remains open; do not infer from HIP.|
| Vulkan | Bounded actual0.8B GGUF musl/RADV path. Broad native model and performance parity unestablished.|
| Gemma4 E2B | Qualified bounded CPU text/audio preview, source semantics retained; broader dense/MoE/backend support open.|
| Common service and product | Rust SDK/CLI/native TUI/embedded and attached Web/MCP/native control; explicit original registration/owner/route/download/config/receipt semantics. OA supported-subset HTTP, embeddings/rerank where qualified, background jobs, learned audio transcription/translation and text Realtime retain earlier scopes. Not universal coverage.|
| Desktop/release | Keep existing ten Linux/Windows/macOS build/artifact surfaces, dependency isolation and native smoke/installer foundations green; older actual Apple/APFS/Windows-host evidence remains at exact sources. No new release or hosted/native desktop requalification in this handoff.|
| Distributed/multimodal/programmable expansion | Original design and actual bounded foundational work preserved. Remaining trained sources, task/assembly, remote transport, placement and execution not inferred from API or metadata support.|

Preserve the user's original catalogue/discover (HF/GitHub/local), run/load,
backend/device selection, per-layer placement, live TPS/TTFT, logs/debug
metadata, mouse selection/scroll/resize and dark/light/auto UX. Preserve
Cargo GPU builds, CPU-default Nix behavior and declared runtime discovery/
selection; do not silently change package/backend defaults. Linux
ROCm→CUDA→Vulkan delivery priority; Windows/macOS maintenance in parallel,
Metal later per owning platform plan. Existing public README/model support
SVG are user-owned. Q8/F16 preference for derived formats; current original
BF16 qualification does not imply quantized equivalence.

### 4.2 X2-01–06 completed foundations (full detail in previous handoffs)

- X2-01 bounded independent authentication workers:32 ceiling/1MiB grain.
  Original27B readiness82.483→59.656s; measured32-wide staged SHA36GB/s.
  Earlier extent parallelism and actual source authentication wins preserved.
- X2-02 bounded HIPRTC exact-source catalogue reuse13/106; remaining93
  distinct. In-process1–32 threads serialize. Independent compiler processes
  16 compile93 exact images1.784s vs15.396s serial;32 gives1.665s but much
  higher memory. Selected actual27B readiness60.904→45.986s,
  catalogue17.320→3.139s. All180 timed requests exact, fallback and retirement
  qualified. Linux CLI registers worker, SDK opt-in; no duplicate cache owner.
- X2-03 actual standalone width2, active2/3 and real SDK roots/refill:
  2B C2~36→70tok/s, C1 unchanged. Auto2/3 physical smoke. Offered6 active3
  width2 vs active2 economics remain a scheduler/refill question, not B3.
- X2-04 actual rocBLAS provider queries and dynamic physical workspace/
  planned geometry beyond8; exact64/128/256MiB and actual larger solves.
  Selected normal64MiB default unchanged. Query-only960MiB cell and >128
  single-panel layout boundary remain separately classified; not perf losses.
- X2-05 actual 16/24/32/64/128MiB transfer windows, packed finite validation,
  dense direct path, original authenticated overlap, retired staging and
  adjacent boundary reuse. Selected24MiB with8/1 fallback. Prior standalone
  load-scoped scratch not selected alone, useful primitive retained/consumed
  in prefetch. 32/64/128 measured slower in final changed pipeline; earlier
  policy refusal24MiB was untested, subsequently reopened and measured.
- X2-06 explicit native C16/32/64 across original0.8B/2B/27B, actual
  independent roots, rotary per-position correction and real wide state
  witnesses. Actual packed prefill 2B C32/C64 and27B C32 supported for
  tested scopes; lane2/tile primitives retained without changing default
  full-width-or-serial policy. Do not conflate offered width with committed
  physical cohort or a complete throughput win.

### 4.3 Benchmark discipline

Read tools/serve-workloads/README.md and engineering.md, serve-workloads.py,
serve-bench.py, serve-compare.py, serve-matrix.py, serve-lifecycle.py.
Existing real-text workload shapes (nominal, actual tokenizer counts are
reported; allow natural EOS and +/-5% input corpus sizing):

|Profile|Input/output tokens|Use|
|---|---:|---|
|Micro|32/8|Routine rapid feedback and decode/dispatch checks|
|Short|128/128|Routine realistic short requests and actual target cohort|
|Everyday|1024/128|Prefill milestone|
|Standard|2048/256|Larger prefill milestone|
|Long|16384/256|Long-context/TTFT stage changes|

Original47+3 is a specific regression witness, not representative serving
performance. In the latest C8 Standard and Long comparisons, output is
explicitly capped64, not the nominal256. Long prompts have actual
16120..16405 input tokens. Compare equal output caps and actual EOS. Use same prompt bytes, tokenizer/source/format, temperature0
top_p1, matched context/active/budget, warmup, prefix reuse off and natural
finish, record actual output length, TTFT, decode and end-to-end rates
separately. Exact native comparisons include actual input/output text,
token IDs, usage/finish, state/logits/next decode when affected. vLLM
provider numerical policies/finish lengths may differ; no claim of exact
cross-provider state. Use serialized same-device matched ABBA/BAAB when
selecting a material optimization, quick Micro/Short for routine iterations,
Long only when relevant. Small operator screens guide selection, not
full-model speed claims. Distinguish actual provider refusals, incomplete
execution, measured losers and correct alternatives. No fresh weights.

### 4.4 Current measured baseline and scope

Historical native2B C1 Long TTFT progression from R64 50.978s to
zero-suffix35c8d9d6 6.592696s is recorded in previous master §4.4 and every
matched step in its companion §B. Native0.8B Long6.411322s at R128.
The last fresh optimized vLLM0.33.0 comparison is historical:
2B5.291991s and0.8B4.337919s Long TTFT (original BF16, partial matrix,
87acc0c9; 36/105 paired cells, 85 completed observations and924 requests).
Do not describe these as new matched comparator results or universal
cross-provider numerical equivalence. Full vLLM Micro/Short/Everyday/
Standard table and 27B bounded earlier results remain in previous master.
No new vLLM timing since that partial matrix.

Native2B C1 R256/context18432/24GiB, explicit page128 vs prior contiguous:

|Profile|Contiguous output tok/s|Direct paged tok/s|TTFT before→after|
|---|---:|---:|---:|
|Micro (one pair)|42.1202|41.9803|34.043→33.215ms|
|Short (one pair)|43.9979|44.3554|44.568→42.866ms|
|Long (ABBA)|8.66895|12.1299|6.500979→6.657510s|

All8 requests exact, Long121 output tokens, total latency13.956886→
9.973728s (-28.54%), rate+39.92%, 175457→177689 dispatches.
The large gain is long-history decode, not prefill. Unforced auto-selected
C1 at a446d53d: 18,432 context, page128/R256, Long exact121 outputs,
TTFT6.489440s, latency9.798679s, rate12.3466tok/s; context16385
retains contiguous. No fresh C1 run after the latest cohort changes.

Native2B C8 page128/R64/context18432/24GiB, actual output rate (different
A/B waves; compare within each row, not a synthetic compound ABBA):

|Step and profile|Before→after tok/s|Change|Other evidence|
|---|---:|---:|---|
|35c8d9d6 zero suffix Micro|184.702→222.637|+20.5%|C8 ABBA64 exact across Micro/Short; unchanged commands|
|35c8d9d6 zero suffix Short|127.441→151.152|+18.6%|Same actual widths|
|a446d53d explicit paging Micro|222.0376→223.1322|+0.49%|p95 TTFT95.356→78.738ms|
|a446d53d explicit paging Short|150.7148→149.9046|-0.54%|p95 TTFT500.192→496.303ms|
|a446d53d explicit paging Standard cap64|54.8185→89.8322|+63.87%|ABBA32 exact, p95 TTFT7.084805→3.649975s, both B faster|
|5a3f1bbc batched decode Micro|224.7004→226.6570|+0.87%|5202→3690 dispatches, TTFT+7.30%|
|5a3f1bbc batched decode Short|150.9734→153.6122|+1.75%|68689→56659 dispatches|
|5a3f1bbc batched decode Standard cap64|88.42065→91.41525|+3.39%|82361→67901 dispatches|
|Broad prefill Micro|234.0932→240.84355|+2.88%|3690→3522 commands|
|Broad prefill Short|153.75225→153.56025|-0.12%|56659→56377 commands|
|Broad prefill Standard cap64|91.6312→91.72735|+0.10%|67901→62117 commands|
|db77d1d8 scoped Long cap64|8.1672→8.1729|+0.07%|406426→397642 commands, p95 TTFT58.522644→58.526746s|

The decode ABBA and broad prefill ABBA each had all96 exact requests and
identical width counts. Final narrowed route retains only whole grouped
score tiles for 8Q/2KV. Broad Long (5.2867tok/s and92.747570s TTFT) rejected.
Scoped Long had all8 requests completed, six matching observed histories
exact, two different histories/output unmatched. The later R4/R2 comparisons
use fresh accepted controls7.9337 and7.7445tok/s, TTFT60.398807 and61.262554s;
both rejected. These are distinct control waves, not a parity claim.

Original host limit16GiB (17179869184B) unchanged. Previously contiguous
C8 Long only4/8 admitted, with scratch reservation729–741MB and
123–124MB remaining (exact bounds in companion). Worker tokenization
lifetime fix now admits all8, peak8,512 output cap64, complete IDs,
no errors, original pre/post host reservation13398699149B and
serving532338B identical. Selected scoped Long is the current viable
baseline; not a speed comparison against the failed earlier admission.

Memory: compact BF16 KV reduced actual admitted model by900MiB each
0.8B and2B at18432,650MiB 27B at2560. Root small-model247136256B
vs473628672B; 27B326631424B vs494403584B. Direct C1 root reserve
988545024B unchanged; device upper7199914676→7199916980 (+2304B table),
host upper15010915100→15026881308 (+15.23MiB). Actual C8 scoped
context18432 model required10662499488B, root reserve4448452608B
(18 roots), host upper15324855104B, weight3762552832B; table18432B.
Context device reservation4GiB included in the configured24GiB envelope
(model capacity20GiB), not additive physical capacity. No new
unqualified capacity fit. Exact original charge and source owner details
in companion §§B/C.

27B direct explicit R128/page128/context2560/75GiB Short122, Everyday1016,
Standard2042 full-state/logits/following decode exact vs contiguous;
prefill single observations near flat, no new serving speed claim.
C2 six-head ragged page16/context512/75GiB full/packet/withheld exact.
No new CUDA27B same-contract correctness evidence or automatic 27B paging
selector.

## 5. Every new committed step and unselected experiment

See companion §§A–C for the complete eight-commit ledger, chronological
baseline record with every measurement, implementation map, exact
qualification and known limitations. All previous commits 1–1267 remain
in §3's linked historical intervals; no older decision discarded.

|Checkpoint|Actual result|
|---|---|
|8fe5ed69|Previous beginning-to-current handoff through compact KV and zero suffix. Documentation.|
|bbd6d453|Direct compact page-aware HIP execution integrated through original typed state/flight/admission; explicit policy only. Physical operator exact, actual2B state/Long and ragged state exact; initial health/prefix eligibility errors fixed. C1 Long +39.92% effective rate.|
|a446d53d|Remove inappropriate dense/operator32MiB page metadata cap through actual cold backend host reservation, preserve dense/CUDA staged limits. Qualify actual27B 24Q/4KV, physical unknown-completion fence, actual C8 Micro/Short and Standard. Select C1 native2B aligned >=16K R256 page128 only; full13 phases.|
|ac1e6d4c|Select active8/cohort8 original native2B R64 aligned >=16K page128/maxappend64. Unforced24 requests exact.|
|5a3f1bbc|Batch changed-page append and ragged single-query QK/normalization/PV; eligible C8 40→5 commands/layer including table transfer; actual2B C2/4/8 and27B C2 exact, ABBA96 exact, full13.|
|98a21c16|Scope temporary prompt tokenizer scratch to actual worker encoding; all134 engine tests, real C8 Long8/8 under original16GiB host cap.|
|db77d1d8|Generalize aligned member prefill, retain only whole preferred grouped tile fits and 8Q/2KV multi-query. Broad Long loses35.27% rate and two matching-observed-history outputs differ; reject broad. Scoped Long near-flat rate and fewer commands, six matching observable histories exact. Final narrowed build and focused GPU check.|
|5a34f8d8|Recover remaining four workspace phases. R4 and R2 bounded subgroup/K page hoist/PV reuse experiments both rejected (see §6), all fixed-shape states exact, unresolved HTTP differences and no Long speedup. Docs only, runtime unchanged.|

New source decisions and original ownership are in companion §C. Original
selected scope is deliberately narrow, not a general default switch.
User preference for useful correct reusable primitives remains; preserve
negative variants without enabling them.

## 6. Immediate next implementation — current Long-stage attribution

**Do not start direct paging from scratch. Do not repeat R2/R4 or unrestricted
member tile tests solely because the fixed-shape oracle passed.** All are
already recorded, selected scopes landed, and rejected candidates removed
from the live runtime.

### 6.1 What the two latest screens actually established

Both R4 and R2 combined three changes: largest unpadded member subgroup
that fits a full preferred score tile, resolve one page for the aligned
QK key tile, and direct temporal V reuse across four or two query rows.
At context18432 the existing score arena fits a full16-query tile across
four members only through4608 tokens, two through9216; near16K only one.
No new score arena or history-sized allocation. Actual Qwen2B C8 fixed
same-shape real prompt oracle: all eight members truncated16017,
250×64+17, withheld terminal, full-logit next decode. All48 state/readout
digests exact at1024/4096/8192/16000/16017/16018 for both variants
vs the accepted control. Fixture elapsed100.04/101.02/105.01s includes
cold/readback, not serving speed.

|Actual C8 Long cap64|Accepted control|Candidate|Decision|
|---|---:|---:|---|
|R4 rate|7.9337|7.3127 tok/s|−7.83%; reject|
|R4 p95 TTFT|60.398807|64.921257s|+7.49%|
|R2 rate (BA)|7.7445|7.6771 tok/s|−0.87%; reject|
|R2 p95 TTFT|61.262554|61.693745s|+0.70%|

Both 397642→390838 commands (-6804/-1.71%), all48 HTTP requests per
screen completed. Micro/Short8/8 pairs exact; both Long4/8 exact.
R4 long-4 had same observable decode history but different output;
R2 long-3/4 same visible history and different output. Other differing
histories not paired exactly. Fixed-shape oracle success does not identify
the first divergence in HTTP's hidden prefill partition/member ordering.
Do not attribute the measured loss to one subchange: the screen was
combined. Rejected patches and exact oracle/recipes are now durable in
[archive/rocm-long-attention-2026-12-10](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md).
The accepted runtime is not modified by them.

### 6.2 First coherent next slice

1. Revalidate actual L5/X2 main, owned status, current source, retained
   control binary, cached snapshot and private execution availability.
   Do not touch A1 or other independent work merely to profile X2.
2. Profile **accepted** native2B C8 Long, context18432, page128/R64,
   original24GiB device and16GiB host limit. Use the real Long corpus and
   cap64. Start from existing stage/profile mechanisms, actual trace
   and original physical queue; prefer one representative prefill wave
   over full matrix. Attribute absolute device time to QK, normalization,
   PV, GDN preparation and ordered carry, projection/FFN, rotary/conv,
   page append/table/guard and host scheduling/output. Distinguish
   serialized provider/kernel work from host synchronization and
   time spent by instrumentation. Earlier singleton stage proportions
   are historical and may no longer represent actual C8.
3. Choose the highest measured residual, not the latest hypothesis.
   If attention remains dominant, investigate exact score materialization,
   causal masking/tile reuse, direct page address reuse or smaller
   independently fitted tiles only with a concrete new hypothesis.
   If GDN/preprojection dominates, share independent chunk/session
   preparation using existing packed/factored-solve primitives while
   preserving exact ordered64 recurrence, actual provider traversal,
   source BF16 boundaries and original root effects. If wider projections
   dominate, use shape-general native paths, re-evaluate actual geometry
   and admitted workspace, not a model-name special case.
4. Reuse existing source arithmetic/physical lifetime tests. For changed
   Long arithmetic, reuse the fixed-shape C8 oracle overlay with actual
   complete state/readout digests, then targeted real serving. Localize
   the first true shape-dependent mismatch only where required; keep
   actual member partition/order identity distinct from observable
   decode width/frontier. Never waive same-contract mismatches simply
   because text looks similar. Compare vLLM for performance, not as
   a bitwise numerical oracle.
5. Measure Micro32/8 and Short128/128 for rapid iteration; one relevant
   Standard/Long actual wave to detect real regression, repeat in
   reversed order if selecting a material change. Use the same actual
   source, prompt bytes, cap, budget, warmup, provider lifecycle; natural
   EOS, no artificial padded members. Separate TTFT, end-to-end goodput
   and decode rate. If performance negative or correctness unresolved,
   retain reusable primitive/patch and reject consumer/selector.
6. At a coherent accepted batch, run the full workspace gate last plus
   relevant already-existing physical tests; update baseline and owning
   TODO. If time/fit/input blocks qualification, checkpoint accurately,
   not promote incomplete claims. Signed local checkpoint, X2 bundle
   sync, no unjoined owned jobs, no push.

No new host budget, physical target, model acquisition, release or public
deployment is authorized. The current performance objective remains match/
surpass optimized vLLM with clean native Rust execution. User wants
largest measured gains first; do not over-engineer evidence or fixture
granularity. Small measured reusable net-positive gains compound.

## 7. Remaining opportunities and classification

- Exact tiled QK/normalization/PV and elimination of avoidable
  materialization: prioritize fresh actual C8 stage attribution. Preserve
  full source contraction/rounding, mask, ordered folds, compact canonical
  pages, original private candidates and guard lifetime. Current whole
  grouped tile selector is accepted only on its measured scope. The
  broader subgroup/PV row-reuse screen is rejected, not next default.
- Independently batched GDN preparation: original recurrent ordering
  retained; selected supplied-factor pair/IEEE path already exists.
  Earlier query-only960MiB direct512/3072 solve and >128 panel constraints
  remain unmeasured/bounded-fit questions, not hardware speed losses.
- Wider projections and compact vocabulary reduction: use actual
  source geometry, ordered reductions and on-demand complete logits;
  earlier27B stock FFN pair N32/64 ~6% isolated signal, review current
  cyclic/full-K/WMMA and provider fit. Do not stack superseded losers.
- Shape-stable scheduling/refill: actual arbitrary widths, mixed phases,
  numerical first divergence before changing partition shape; original
  bounded idle fill selected (quiet2ms/limit24ms), no additional wait on
  live decode or sequential route. C32/C64 fragmentation and actual
  device gap open. Long same-visible-history variations require real
  localization; no universal cross-shape equivalence claim.
- X2-08–13 graph replay, independent copy/compute, context/output fit
  and liveness, revisiting reusable dormant primitives and trained MTP
  remain. Larger regions R512/1024 not automatically faster. Distinguish
  software policy, actual hardware fit, missing input, correctness failure,
  incomplete execution, measured slower, and superseded experiment.
- Fresh targeted optimized vLLM comparator when it informs a milestone,
  not broad matrix completion. Separate independent CUDA27B numerical
  oracle, desktop/release, missing model/input and other host deferrals.
  No new source acquisition or permission changes.

## 8. Live work and all owning plans

### 8.1 Active X2-first work

X2-01–06 core foundations completed on their recorded qualified scopes.
X2-07 active, not complete: direct compact paging and scoped cohort paths
landed, tokenizer lifetime fixed, both grouped/PV experiments rejected.
Start current actual Long stage attribution, then §6–7. Live [model-execution TODO](../plans/model-execution/TODO.md)
contains the extensive actual history and current queue, including all
remaining conditional and host/input-dependent rows. It outranks this
summary. No automatic promotion to X2-08 just because one X2-07 slice landed.

|Item|Remaining scope|
|---|---|
|X2-07|Current C8 Long stage attribution (QK, normalization, PV, GDN, FFN/projection and overhead), exact tiled attention/materialization, independent GDN preparation, wider projection/actual prefill geometry and serving wins. Direct pages and tokenizer lifetime landed. Resolve remaining shape/history differences as needed; no new tile-only screen without new evidence.|
|X2-08|Compact greedy HIP graph replay, prepared/capture ownership, actual provider/stream legality, stable controls, original completion/fencing, host/child timings.|
|X2-09|Trace mixed arrivals/split-wave/refill, first actual shape arithmetic divergence, arbitrary-width masked execution, cost/deadline-based prefill/decode fairness and eager output. Selected initial fill remains; no extra live-decode wait.|
|X2-10|Independently admitted transfer buffers/pages and copy/consumer streams for actual constrained models, reuse original retirement ring. No forced streaming on resident path.|
|X2-11|Context/output eligibility and actual liveness/fit; host-only exact fit, source-valid64K/128K and larger models/cohorts where physically admitted. Bounded retained observations/backpressure; earlier32K/512 software caps not hardware evidence.|
|X2-12|Revisit retained exact primitives on meaningful new regimes, including row merge, narrow projection/attention/GDN. Audit correct dormant vs genuinely slower paths.|
|X2-13|Source-trained MTP and target-authoritative speculation where approved cached inputs exist; exact target authority, rollback/state/grammar/quality before speed.|

Host-01: NVIDIA eager-delivery reproduction, compact CUDA graph, larger
prefill/cohort and streams, retained candidate scopes; actual A1 compatible
fit, fix unequal-frontier state/position failure before timing. Host-02:
actual larger27B CUDA/long/wide memory fit and remaining worker capacity;
derive live resource needs, no purchase implied. Host-03: other AMD/NVIDIA/
Vulkan architectures, discrete/peer/transport, later Vulkan priority.
Inputs-01: independent27B CUDA same-contract numerical oracle, missing
populated reference/context/MTP/model inputs; no new model acquisition.
Conditional-01: actual previously slower/neutral paths only with changed
geometry/consumer/implementation/provider. Keep these deferrals independent;
do not confuse host limits or missing inputs with a measured loss.

### 8.2 Complete product lane map

|Owning lane and specification|Remaining independent work|
|---|---|
|[model-execution](../plans/model-execution/TODO.md), [spec](../plans/model-execution/README.md), [archive](../archive/2026-q4/plans/populated-hip-serving/TODO.md)|X2 above; separate CUDA27B correctness; model/backends/actual source geometry and compatible native lowering.|
|[cpu-gpu-optimization](../plans/cpu-gpu-optimization/TODO.md), [parity](../plans/cpu-gpu-optimization/BACKEND_PARITY.md), [optimization](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md), [shared boundaries](../plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md)|CPU/GPU parity, efficiency, actual ROCm first, CUDA optimized small/wide/long and numerical scope, Vulkan later.|
|[numerics-and-context](../plans/numerics-and-context/TODO.md), [correctness policy](../plans/numerics-and-context/CORRECTNESS_POLICY.md), [vLLM correctness-first](../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md)|Actual original full-vocab/all-domain reference, independent CUDA27B same-contract, populated context/reference inputs, original semantic/quantization policies.|
|[memory-and-streaming](../plans/memory-and-streaming/TODO.md), [elastic residency](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md)|Actual elastic state/root/COW/trim/rollback, backing credits, direct page consumption and host/SSD tiers, parking; X2-10/11 actual fit/liveness.|
|[serving-and-speculation](../plans/serving-and-speculation/TODO.md), [OpenAI scope](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md), [batching/paged](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md), [fused](../plans/serving-and-speculation/FUSED_GPU_BATCHING.md)|Actual fill/refill/heterogeneous arrivals, output backpressure/eager delivery, trained target-authoritative MTP, supported API/task coverage, actual embeddings/speech/media gaps.|
|[programmable-service](../plans/programmable-service/TODO.md), [README](../plans/programmable-service/README.md), [phases](../plans/programmable-service/IMPLEMENTATION_PHASES.md), [API](../plans/programmable-service/API_AND_PROTOCOLS.md), [composition](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md)|PS-F1/F2/F3 bounded accepted native/MCP/attached UI; artifact streams/client-local import, typed profile overrides, notifications/auth, actual fan-out/join/authored models, guarded trials/lineage, multi-op substitutions, task/RNG/input/output checkpoint/resume, isolated extensions.|
|[pipeline-composition](../plans/pipeline-composition/TODO.md), [README](../plans/pipeline-composition/README.md), [shared](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md), [regions](../plans/pipeline-composition/REGIONS_AND_PROFILES.md), [structure](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md), [formats](../plans/pipeline-composition/FORMATS.md), [profile reuse](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md)|Real richer task DAG/mixed-source/backend regions and substitutions, provenance/interoperability, common source semantics and zero-cost composition.|
|[cli-device-routing](../plans/cli-device-routing/TODO.md), [README](../plans/cli-device-routing/README.md), [CLI UX](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md), [mouse](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md), [metrics](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md)|Catalogue/CRUD, explainable route, actual layer spill/peers/NPU/deeper observation, earlier user UX preserved.|
|[model-acquisition](../plans/model-acquisition/TODO.md), [README](../plans/model-acquisition/README.md), [implementation](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md), [immutable shard](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md)|Recursive components/bundles/sidecars, cloud/native providers, filesystem/reclamation; discovery not acquisition authority or native loadability.|
|[platform-and-release](../plans/platform-and-release/TODO.md), [release gates](../plans/RELEASE_ACCEPTANCE_GATES.md), [desktop history](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md)|Ten builds/release artifacts, dependency isolation, native CI/installers, public release/signed distribution/NOTICE/SBOM and broader native Windows/macOS support. No new hosted run or public release.|
|[multimodal](../plans/multimodal/TODO.md), [v5.1](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md), [QoS](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md)|Icebox broader trained tasks/media clocks/assembly/cancellation/rollback, earlier bounded audio remains accepted.|
|[distributed-execution](../plans/distributed-execution/TODO.md), [placement](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md), [remote protocol](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md), [parallelism](DISTRIBUTED_PARALLELISM.md)|Icebox authorized peers, partition algebra, actual compute/weights/state/cache placement, transfer/failure. Host Git bundles are not distributed inference.|
|[fabric transition](../plans/fabric-vnext-transition/TODO.md), [architecture](../plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md), [parity](../plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md), [roadmap](../plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md)|Closed bounded S/F and Q0/Q1/Q2; no migration restart. Later work in owning lanes.|
|[fabric-vnext](../plans/fabric-vnext/TODO.md), [decisions](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md), [CLI/API frontier](../plans/qwen-parity/), [CLI UX specs](../plans/cli-ux/)|Preserved unqueued specification and actual open questions; no blanket feature authority.|

For all actual pending items, use the full live queue and owning TODOs
including nested archives/non-Markdown frontiers:
```sh
git grep -nE '^[[:space:]]*[-*] \[[ ~!]\]' -- .agents/plans/
git ls-files .agents/docs .agents/plans .agents/prior-art .agents/research docs
```
No need freeze a second copy of every checklist. The older complete
history/concordance files preserve original work markers. The new companion
§F enumerates all surviving records and owning queues.

## 9. Source, artifacts and practical continuation

### 9.1 Current source map

Read the full actual shared implementation and ownership paths in companion
§C.1–C.3; previous master §9.1 covers weight projection, GDN, rotary,
authentication, shared control/SDK/UI and older source navigation.
These are the immediate files under `crates/`:

|Area|Files|
|---|---|
|Model plan/region/source|zerogravity-model-qwen35/src/plan/{forward.rs,forward/geometry.rs}; source/binding/window_model/forward_source.rs; zerogravity-core/src/accelerator/program/source_program.rs|
|Serving policy and health|zerogravity/src/builtins/text/qwen_source/{load,execute}.rs; load/ragged_decode_tests.rs; zerogravity-gpu/src/resident_inference/resident_text.rs|
|Paged root, append, lifetime|zerogravity-gpu/src/resident_inference/{paged_state.rs,paged_state/direct_hip.rs,state_pool.rs}; resident_leases.rs; resident_leases/backing_pool.rs; resident_program.rs; resident_program/forward_source.rs; resident_inference/resident_text/hip_cohort.rs|
|Native page address resolution|zerogravity-gpu/vendor/cubecl-hip/src/{prepared_native.rs,compute/server/indirect.rs}; src/hip/native.rs; original native context, lease/flight/quarantine|
|Attention lowering|zerogravity-gpu/src/source_attention/rows.rs; rows/{active,grouped_values,members,member_kernels,prepared}.rs; hip/{ordered_attention.rs,ordered_attention.hip,packed_pv.hip,ordered.hip,raw.rs}|
|Actual execution and scratch|zerogravity-gpu/src/resident_program/text_execution/{cold,layout,execute,prepared,cohort,math,body}.rs; cohort/{attention,gdn,projections}.rs|
|GDN/FFN/projection|zerogravity-gpu/src/source_gdn/chunk.rs and chunk/{execution,prepared,normalization}.rs; hip/{small_dense,dense,gdn,wmma}.rs; resident_program/bf16_projection.rs and bf16_projection/{compact_ffn,projection_pair}.rs; vendor/cubecl-hip/src/rocblas/{full_k,pair}.rs|
|Host and scheduler|zerogravity-engine/src/model_instance.rs; router/{dispatch,worker,pending,waves,statistics,token_metrics}.rs; zerogravity-core/src/resource_arbiter and provider.rs|
|Bench/test|tools/serve-workloads.py, tools/serve-workloads/{README.md,engineering.md}, serve-bench.py, serve-compare.py, serve-matrix.py, serve-lifecycle.py; scripts/check.sh, scripts/native-gpu.py|

### 9.2 Latest actual artifacts and durable archive

Companion §E gives exact run-local directories and historical artifacts.
The current accepted X2 CLI is
`tmp/zg-prompt-lifetime/scoped/candidate-cli`, db77d1d8 runtime.
Rejected `tmp/zg-grouped-long/candidate-cli` and
`tmp/zg-grouped-long/r2/candidate-cli` are NOT controls.
Prior retained C1 auto selector binary
`tmp/zg-direct-paged-selection-final/candidate-cli` represents a446d53d;
use actual current binary for new comparisons where possible.
Control and R4/R2 fixed-shape model-test executables and exact logs
under zg-grouped-long; raw serving JSON under serving/ and r2/serving/.
All earlier artifact paths in previous masters. Do not demand every
ephemeral log/binary survive, or rerun tests solely for a new receipt.
The actual original Long oracle overlay and rejected source patches
are tracked in [the archive](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md)
for re-use even if tmp is removed. Original source code remains in Git.

### 9.3 Practical execution

Use existing declared repository Nix development shell and the mandatory
private-network execution harness. For example on L5, subject to actual
available memory and the current AGENTS policy:

```sh
nix --extra-experimental-features 'nix-command flakes' develop --no-write-lock-file .#default -c bash -e -c '
  export CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
  bwrap --unshare-net --bind / / --dev-bind /dev /dev -- python3 -B scripts/native-gpu.py --require-private-network -- bash scripts/check.sh
'
```

Default declared up to8 Cargo jobs; reduce for actual resource sharing/
memory pressure. For targeted recovery use `scripts/check.sh --list-phases`
and selected pending phases only; full gate last for accepted final batch.
Normal declared dependency acquisition separate from isolated execution,
not an invented offline-only restriction. Actual X2 prepared cargo config
`tmp/zg-resident-upload-next/cargo.toml`, native build with
`--locked --offline --release -p zerogravity-cli --features qwen35-hip,serve,acquisition --bin zerogravity`
where existing caches support it. Existing run-local replay scripts show
Nix closure paths, interpreter/rpath, ROCM/HIP environment; verify actual
availability. Do not blindly use old overlays or path pins. No new
trust/host/network policy changes. Author source and new diagnostics on L5;
transfer exactly authored qualification overlays only for X2 execution,
reverse exact owned overlay on clean base after completion. Accepted code
sync via verified Git bundle, not new branches/worktrees.

Approved original HF cached snapshot digests:
- 0.8B d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c
- 2B 88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52
- 27B 98cea13c169310196c4d8a113765f8fe58ab7a7961f0d1be69212c70dba8015e

Respect actual XDG cache root; original X2 cache
`$HOME/.cache/abird/zerogravity/models`. Verify exact snapshot and approved
runtime before physical work. Existing tests
`native_hip_prefill_stage_screen`,
`native_hip_ragged_decode_matches_aligned_peers`,
`aligned_hip_prefill_matches_singleton_state_and_readout`
with the archived Long witness overlay when relevant, and
`actual_direct_compact_paged_attention` /
`actual_direct_compact_paged_unknown` use actual physical ownership.
Use existing ZG_QWEN_CACHE_ROOT, ZG_QWEN_SOURCE_SNAPSHOT,
ZG_RTC_TEST_WORKER, ZG_REAL_REGION_WORKLOADS, test-specific variables
as their live source requires. No new production env switches solely for
benchmarking. For fixed-shape witness reuse, archived overlay uses
ZG_GROUPED_LONG_WORKLOAD pointing at original Long JSON, actual approved
C8 context18432/24GiB, full 250×64+17 plus decode; control and candidate
must have identical run-local oracle source. See archive README and
historical scripts for exact prior recipe.

Actual C8 serving same corpus `tmp/zg-realistic-bench/selected-workloads`,
original native profile/greedy controls, cap64 on Long/Standard as
measured, use tools/serve-compare.py and lifecycle for actual owned
processes; provider slot name is a label for native/native A/B, never
claim vLLM unless it actually ran. Preserve per-request complete provider
IDs/hashes/usage/finish, actual physical widths and timing. Do not infer
same prefill arithmetic from observable decode widths alone.

### 9.4 Closeout

Read-only inspection first; preserve pre-existing dirty AGENTS.md and
user-authored root README, all unrelated work and actual source/caches.
When implementing, compare actual owned diffs and staged paths; sign
only coherent owned work. Record selected and rejected outcomes in
CURRENT_BASELINE and owning TODO, not a duplicate evidence workflow.
Git bundle from actual execution ancestor, verify bytes and bundle,
fetch and merge --ff-only on existing main; no push. Verify actual
HEAD/status and idle/retirement on both hosts, only join or cancel owned
jobs. Good cryptographic ED25519 signature does not mean verified
principal; missing allowed_signers remains, no trust changes. Some prior
wrappers returned tree:leftovers after successful git exit0; inspect
actual results rather than blindly rerun. If a phase times out, preserve
complete results, identify only genuinely outstanding work; no silent
claims or future/background promises.

**Begin with current accepted C8 Long stage attribution and the largest
remaining measured hot cost. Direct paging, tokenizer lifetime, batched
decode and scoped prefill are already landed. Do not reapply rejected
R4/R2 or start the earlier zero-suffix/page implementation again.**
