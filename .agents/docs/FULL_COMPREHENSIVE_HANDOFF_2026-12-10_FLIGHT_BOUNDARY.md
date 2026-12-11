# ZeroGravity — comprehensive handoff through real-context ROCm execution, flight boundaries and workspace retention

**10 December 2026 (Singapore). Source-authoring host: L5. Last accepted
runtime `418f49f736c136f42d094cd32bae57c1f85ed0a8`. Last authorized upstream main `fa45f8cf33a83961828b6815054bc06d4f77fb07`.**

[Copyable next-agent prompt](NEXT_AGENT_2026-12-10_FLIGHT_BOUNDARY.md) ·
[Complete post-direct-paged history and record concordance](ROCM_FLIGHT_BOUNDARY_HISTORY_AND_OPEN_WORK_2026-12-10.md) ·
[Live baseline](CURRENT_BASELINE.md) ·
[Owning X2 queue](../plans/model-execution/TODO.md#8-dec--host-prioritized-performance-revisit-queue) ·
[Previous comprehensive direct-paged master](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md).

This is the beginning-to-present continuation entrypoint. It retains the
original architecture and complete earlier chronological chain, integrates
all post-388ca2ed decisions (including the real-workload policy, reopened
experiments, fresh comparator, host attribution and flight optimization),
and identifies the current accepted source and remaining work. The
companion maps every new commit and every surviving historical record to
the original detailed evidence and owning plans. The old handoffs, source
archives, design/decision/specification documents and live TODOs remain
integral, not superseded by an abbreviated narrative. The new handoff is
navigation and consolidated context, not a second tracking or acceptance
workflow. Current source, actual executed results, current AGENTS.md and
live owning plans are authoritative.

## 0. Verified starting state and operating contract

### 0.1 Last actual state

Accepted runtime `418f49f736c136f42d094cd32bae57c1f85ed0a8` (418f49f7). Both L5 and X2
existing main checkouts were synchronized and X2 clean at the
last verified retirement; X2 gfx1151 GPU busy0, VRAM259768320B,
no KFD owners. L5 only pre-existing unrelated unstaged AGENTS.md
Nix store-hygiene addition; preserve it. Last authorized upstream
`fa45f8cf33a83961828b6815054bc06d4f77fb07` (fa45f8cf), which contains all101 then-pending commits.
Three accepted runtime commits followed locally; this handoff is
a subsequent documentation-only checkpoint, not a new push.
Revalidate actual HEAD/ancestry, status, jobs and GPU availability.

The interrupted GDN scratch-retention phase is **complete and
selected**. Recovered all128 clean ABBA requests; same dispatch
and output counts, Long rate+1.470%, TTFT-1.428%, Extended
+1.048% rate/-0.991% TTFT, smaller near-flat (Standard -.189%
rate/+0.475% TTFT). All48 complete-state/readout digests and
760/760 ordered calls with16/16 output sequences exact to
accepted426cf95f. Both arrival orders reproduce the same five
pre-existing changed lanes. Tight14256MiB SDK Standard all8
complete, no arena retained, original smaller tiles. All13
assembled workspace phases passed; exact source and physical
logs verified, owned jobs terminal/acknowledged, no temporary
X2 overlays. No new host/model authorization or vLLM run.

Original source is in Git. Retain prior neutral actor/table and
R4/R2 alternatives as history, not selected source. No blanket
general persistent workspace cache. Current priority remains
X2-07 exact device attention/projection and X2-08/09 actual
remaining flight boundary/candidate and shape/refill work.
Read the complete recent records before starting. No pending
recovery tests on unchanged 418f49f7.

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
do not repeat completed tests for unchanged source. Inspect
actual new work and the recorded split-gate limits before proceeding. No reset, clean, stash,
new branch/worktree, or network/trust changes.


## 1. Required reading order and full historical context

1. Read AGENTS.md in full (including its existing unrelated dirty edits),
   [plan rulebook](../plans/README.md), [live queue](../plans/TODO.md) and
   [full implementation plan](../plans/FULL_IMPLEMENTATION_PLAN.md).
2. Read this master in full (§§0–9), then the
   [complete post-direct-paged history companion](ROCM_FLIGHT_BOUNDARY_HISTORY_AND_OPEN_WORK_2026-12-10.md)
   (§§A–F). Read the actual [10 Dec QK attribution](ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md),
   [real-workload policy and historical retest review](REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)
   and [fresh baseline / all flight-boundary follow-ups](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md)
   in full. These contain the detailed actual numbers, test populations,
   outputs, refused/failed scopes, source decisions and reproduction paths.
   The companion gives exact section ranges, commit provenance and retained
   diagnostic source. Do not substitute this master's summary for them.
3. Read [CURRENT_BASELINE](CURRENT_BASELINE.md), at minimum every current
   10 Dec section through 9 Dec compact KV/zero-suffix entries, then the
   actual [model-execution TODO](../plans/model-execution/TODO.md) in full
   and its linked specs, particularly X2-07–13 and Host/Inputs/Conditional.
   Read [ROCm parity architecture](ROCM_PARITY_ARCHITECTURE_2026-12-09.md)
   and [performance compounding review](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md).
   All older continuation directions are historical; follow the latest
   accepted source and these live plans.
4. Read the [direct-paged predecessor](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md)
   §§0–9 and its [complete history companion](ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md)
   §§A–F; then the [9 Dec KV-storage predecessor](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md)
   §§0–9 and its [complete history companion](ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md)
   §§A–E; then the [packed-attention](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md)
   and [admitted-prefill](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md)
   masters and [prefill history](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md).
   Their continuation commands are superseded, their original design and
   measured evidence remain authoritative at the recorded scope.
5. Follow §3's complete chronological chain, each earlier handoff/history
   pair and the actual original architecture/design/decision specifications
   linked in §2, §3 and §8. The [original October archive](../archive/2026-q4/docs/original-design-2026-10/README.md)
   retains the four recovered retired original records. Preserve the
   documented missing-history limitations. The companion §F inventories
   all currently surviving records, including .agents/prior-art,
   .agents/research and public docs. Read long files in line ranges and
   check actual end-of-file; never silently skip truncated output.
6. For active ROCm work, also read the
   [limits/refusal audit](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md),
   [exact-reference prefill screen](ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md),
   [projection history](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md),
   [prefill/submission history](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md),
   [cold-load history](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md)
   and [workspace history](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md).
   Review the [old Long variant archive](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md)
   and [new diagnostic/reproduction archive](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/README.md)
   as historical source and recipes, not as patches to apply automatically.

Establish the entire relevant architectural and technical context before
changing a consumer. For a context-limited agent, follow the indicated
reading ranges and historical handoff chain across windows; record what was
actually read, not a claim of having read every older archive after merely
listing it. Keep the original sources integral, not competing instructions.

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
|1268–1275|5a34f8d8|[Direct-paged master §5](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md) and [complete direct paged history](ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md) §§A–C|
|1276|388ca2ed|Previous direct-paged comprehensive documentation checkpoint.|
|1277–1288|418f49f7|§5 and [new complete flight-boundary history](ROCM_FLIGHT_BOUNDARY_HISTORY_AND_OPEN_WORK_2026-12-10.md) §§A–E; all12 intervening commits.|

Exact source and recorded decisions are retrievable without a checkout
change: git show <commit>, git log --reverse, git diff <base> <end>.
All older tracked records remain; the complete inventory in previous
companion §F covers .agents/docs, .agents/plans, .agents/prior-art,
.agents/research and original public engineering/specification documents.
At 6ca3a65d there are 207 tracked files in those four .agents surfaces.
The post-ed7d delta adds the admitted-prefill and packed-attention packs,
exact-reference screen, and original decision register; later commits
add parity and compounding records and update the same owning plans.
See the new flight-boundary companion §F for the current inventory. Do not treat generated inventory count as an acceptance gate.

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
|9 Dec through6ca3a65d|Recovered reusable primitives; exact-reference partial projection; original0.8B/27B R128 selected; shared long attention group/reuse/native lowerings; original2B R256 and packed temporal V selected; [Packed-attention master §5](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md).|
|9 Dec through35c8d9d6|Recovered packed QK/max; native packed FFN and GDN; parity attribution and scoped compound gains; medium/six-head attention; canonical BF16 KV and certified zero tails. Previous master §5 and its history companion retain every step.|
|9–10 Dec through5a34f8d8|Direct compact HIP immutable paging, cold metadata and table admission, scoped automatic C1/C8 selection, batched append/decode and scoped multi-query prefill, prompt tokenizer lifetime fix, fixed-shape C8 Long oracle, rejected grouped/PV R4 and R2. [Previous master §5](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md) and its companion retain every intervening step.|
|10 Dec through418f49f7|Actual Long QK attribution/selection, realistic workload policy and retests, GDN lane tiles, exact R512 tails, fresh vLLM baseline, neutral actor/table diagnostics, borrowed flight proofs/accesses, compact ledger and bounded GDN scratch reuse; current §5 and new companion retain every intervening step.|

Older NEXT_AGENT prompts, former candidate patches, CURRENT_HANDOFF and
historical checkout labels are not current recovery instructions. Keep them
for context; never reapply historical code simply because a dated snapshot
mentions it. The new copyable prompt is the only current takeover prompt.

## 4. Current accepted product and benchmark baseline

### 4.1 Independent product lanes

|Product/lane|Actual qualified scope and limits|
|---|---|
|Original Qwen3.5 0.8B/2B|CPU GGUF and original BF16 HIP/CUDA on qualified devices/contexts. Native HIP V2 original0.8B R128, original2B singleton direct-paged R512 at the existing qualified aligned long-context scope with exact projection tails65..512, R256/R128/contiguous cold fallback; C8 R64/page128 at the qualified scoped native2B envelope. Compact BF16 KV and certified zero-tail reuse, direct page append/attention, packed decode and bounded GDN lane tiling. Borrowed cohort proofs/accesses and compact ledger indexing are selected. Explicit C16/32/64 decode exact only on earlier qualified scopes; Auto<=8.|
|Original27B|HIP BF16 resident, exact wider singleton R128; compact BF16 KV and six-head attention, explicit direct pages full-state and C2 ragged qualified. Explicit C16/32/64 earlier context512/85–86GiB. C1 comparison context2560/75GiB. No blanket automatic paging or six-head multi-query selection; larger contexts and cohort fit open. CUDA independent same-contract populated-state oracle remains open.|
|Vulkan|Bounded actual0.8B GGUF musl/RADV path. Broad native model and performance parity unestablished.|
|Gemma4 E2B|Qualified bounded CPU text/audio preview, source semantics retained; broader dense/MoE/backend support open.|
|Common service/product|Rust SDK/CLI/native TUI/embedded and attached Web/MCP/native control; explicit original registration, ownership, route, download, config and receipt semantics. OA supported-subset HTTP, qualified embeddings/rerank, background jobs, learned audio transcription/translation and text Realtime; not universal API coverage.|
|Desktop/release|Keep existing ten Linux/Windows/macOS build/artifact surfaces, dependency isolation and native smoke/installer foundations green; historical actual Apple/APFS/Windows-host evidence retains exact scope. No new hosted/native desktop requalification or public release.|
|Distributed/multimodal/programmable expansion|Original architecture and bounded foundational work retained; remaining trained sources, task/assembly, remote transport, placement and execution not inferred from metadata/API presence.|

Preserve catalogue/discover (HF/GitHub/local), run/load, backend/device
selection, per-layer placement, live TPS/TTFT, logs/debug metadata, mouse
selection/scroll/resize and dark/light/auto UX. Preserve Cargo GPU builds,
CPU-default Nix, native runtime discovery and selection. Linux ROCm→CUDA→
Vulkan priority, Windows/macOS maintenance in parallel, Metal later per
platform plan. The public root README and model-support SVG are user-owned.
Q8/F16 preference for derived formats; original BF16 comparisons do not
establish quantized equivalence.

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
  tested scopes; lane2/tile primitives were initially retained without changing default
  policy; 1d552119 later selected admitted smaller tiles. Do not conflate offered width with committed
  physical cohort or a complete throughput win.

### 4.3 Benchmark discipline — updated user direction (10 Dec)

Read the live workload README, generator and comparator/lifecycle tools.
**Optimize actual user workloads**, not equally weighted microbenchmarks.

|Profile|Nominal input/output cap|Purpose|
|---|---:|---|
|Micro|32/8|Fixed-cost/launch/decode diagnostic, rapid guard|
|Short|128/128|Small real request, sustained decode and rapid feedback|
|Everyday|1024/128|Primary routine serving anchor|
|Standard|2048/256|Primary larger prefill anchor|
|Extended|8192/256|New 8K bridge, context-scaling evidence|
|Long|16384/256|Long-context latency and throughput|
|Larger|Source-valid admitted 32K-scale and beyond|Actual input plus output headroom, not just configured capacity|

Default preparation Everyday/Standard; all six profiles available.
Actual original cached 2B tokenizer verified all six; Extended
8177..8251 inputs, warmup8166, eight distinct prompts and one warmup,
old five corpora byte-identical. The current cap32768 is not an actual
32768-input test with output headroom. Explicitly smaller real 32K-scale
input or source-valid larger context/admission under X2-11 is required.
Historical47+3 is an exact witness, not a workload target. Later native
ABBA campaigns often use cap64 even for Standard/Extended/Long, while
the comparator refresh uses actual caps8/128/128/256/64/64.
Always state actual caps, lengths and natural EOS.

Retain original source identity, prompt bytes, tokenizer, greedy/raw
completions, warmup, prefix caching off, device/host/active/context
envelope and comparable offered population. Track actual physical
widths and output counts. Compare TTFT, end-to-end rate, sustained
decode/ITL and fit separately; do not claim SSE chunks are token ITL.
Use rapid Micro/Short and meaningful 1K/2K anchors plus relevant 8K/16K
for context-scaling selection. No compulsory matrix per helper.
Accept repeatable small gains and modest small-prompt costs for
realistic wins or a clean qualified foundation, not actual correctness,
ownership, admission or completion failures. Same-ordered-call state/
readout tests matter when natural arrival order changes native results.
vLLM is a workload comparator, not a universal bitwise oracle.
See [full policy and retest decisions](REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md).

### 4.4 Most recent matched native/vLLM HTTP refresh

The last cross-provider refresh is **e8ffb77b / runtime4278f453**, not a
fresh comparison at the final workspace checkpoint. Original Qwen3.5-2B
BF16, X2 gfx1151 native ROCm7.2.4 and pinned optimized vLLM0.33.0 ROCm7.2,
context18432, native24GiB device/16GiB host, vLLM target24GiB on96GiB
partition, C1 R512 and C8 R64/page128, three C1/eight C8 inputs per
profile. Graph capture and compilation enabled for vLLM, HTTP prefill
batch limit8192; no prefix caching. One observed sample population,
not counterbalanced acceptance. The full original table follows.

|C|Profile|ZG p95 TTFT s|vLLM p95 TTFT s|ZG tok/s|vLLM tok/s|ZG/vLLM output tokens|ZG forward dispatches|
|---:|---|---:|---:|---:|---:|---|---:|
|1|Micro|.032144|.037624|42.5464|46.7783|24/24|10707|
|1|Short|.043061|.051958|44.4271|50.4040|156/162|64041|
|1|Everyday|.201883|.164919|41.3414|42.6842|260/275|119962|
|1|Standard|.433604|.401713|39.4419|36.2762|404/428|197068|
|1|Extended|2.238371|2.281953|16.9307|13.0919|192/192|237684|
|1|Long|6.422316|5.301059|7.9627|6.8951|192/192|418083|
|8|Micro|.078444|.101123|238.6283|206.4917|64/64|3522|
|8|Short|.475230|.168028|153.3942|209.1481|530/521|56377|
|8|Everyday|1.925094|1.802696|111.6122|133.0569|780/776|101780|
|8|Standard|3.916934|3.814299|105.4188|105.5543|1245/1298|153885|
|8|Extended|20.927591|22.951545|21.6432|18.8445|511/512|181071|
|8|Long|57.830603|45.446034|8.2611|9.8686|512/512|397642|

#### Additional model coverage (same historical comparator)

0.8B context18432, same native24GiB device/16GiB host envelope,
native R128, vLLM .25 device utilization, three distinct prompts per
profile; same caps8/128/128/256/64/64 and no prefix reuse. Source IDs
and tokenizer inputs verified separately; both providers retire.
All36 measured requests complete,18 matching input/cap pairs.

|Profile|ZG p95 TTFT s|vLLM p95 TTFT s|ZG tok/s|vLLM tok/s|ZG/vLLM output tokens|ZG forward dispatches|
|---|---:|---:|---:|---:|---:|---:|
|Micro|.021888|.031806|60.2352|90.4016|24/24|12981|
|Short|.028661|.033901|62.2013|112.4177|172/169|87918|
|Everyday|.200423|.091360|51.4909|83.9854|262/262|158199|
|Standard|.436008|.262653|47.4060|64.5211|598/590|354303|
|Extended|2.344492|1.800859|15.4582|17.2224|192/192|339288|
|Long|6.635009|4.341722|6.3709|8.3967|192/192|601011|

Everyday fails per-request output length guard despite equal aggregate
tokens. Micro/Extended/Long equal per-request counts. No matched
0.8B physical attribution in this refresh; fixed-cost/region opportunity
is a hypothesis, not a proven stage bottleneck. R512 selection remains
scoped to the exact previously qualified 2B source/provider geometry.
0.8B R128 needs independent geometry/state qualification before widening.
Raw X2 singleton-08-ctx18432-a1-* in same refresh directory.

27B original BF16, context2560, C1 native R128, 75GiB device target
and existing native16GiB host limit. vLLM same 75/96 device utilization.
One distinct prompt per cell; own original tokenizer verified, same
actual input/cap between providers in complete pairs. Micro/Short
caps8/128, Everyday/Standard64. No 8K/16K admission attempted:
beyond current qualified context envelope (historical context4096
host refusal). Native four complete; vLLM first three complete;
Standard timed out under the remaining bounded campaign deadline
(0 completed), not an admission refusal or throughput measurement.
Both processes retire.

|Profile|ZG p95 TTFT s|vLLM p95 TTFT s|ZG tok/s|vLLM tok/s|ZG/vLLM output tokens|ZG forward dispatches|
|---|---:|---:|---:|---:|---:|---:|
|Micro|.309783|.320082|3.8495|3.8095|8/8|9281|
|Short|.402365|.379547|3.8642|3.7955|74/75|76489|
|Everyday|3.301635|2.106801|3.2507|3.3591|64/64|91174|
|Standard|6.764296|incomplete|2.6785|incomplete|64/—|121982|

All three completed pairs pass length guard. Single observations, not
repeatability claim. Raw X2 singleton-27b-ctx2560-a1-*, secondary.log.
Across complete HTTP campaign 175/176 requests complete,87 input/cap
pairs,43 complete provider cells of44 offered. Additional model/width
cross-product (including 0.8B/27B C8 and wider 2B) not refreshed.
Do not treat older cells as current. Raw pairs.txt retains exact
counts/guards.


The historical full fresh comparator (including 0.8B/27B) is in
[ROCM_REAL_WORKLOAD_BASELINE](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md).
Across 44 offered provider cells,175/176 requests complete,87
matched input/cap pairs. 0.8B all six singleton profiles at18432/24GiB,
R128. 27B C1 context2560/75GiB: Micro/Short/Everyday both complete,
Standard native only (vLLM campaign deadline), 8K/16K not admitted
or measured. The fresh2B C1 Standard and C8 Everyday/Standard fail
the per-request length guard; descriptive rates only. C1 and C8 Long
have equal paired output counts, C8 Extended differs by one token.
No cross-provider exactness or equal physical reserved-cache claim.
Do not use a later native cap64 Standard rate against the vLLM cap256
cell as a strict matched comparison.

### 4.5 Current native performance progression

The following are matched **within each experiment**, not a synthetic
ABBA across unrelated dates. All recent C8 host campaigns use the
original frozen prompts, R64/page128/context18432,24GiB/16GiB, cap64,
same actual widths, dispatches and delivered tokens per matched
wave. Exact untraced serving comparisons are distinct from actual
ordered-call and full-state qualification.

|Accepted change|Everyday rate delta|Standard|Extended|Long|Other evidence|
|---|---:|---:|---:|---:|---|
|5bc2cb8a isolated paged QK|+.02%|+.26%|not measured|+3.72%|C1 Long +3.97%; sub-1% tiny costs allowed; 48 state,760 ordered calls exact|
|1d552119 GDN smaller lane tiles (tight14256MiB only)|+.98%|+1.09%|+1.18%|not measured|dispatch -28.28/-44.22/-53.90%;32 state digests exact; clean2K/8K rate+1.79/+1.70%|
|fa45f8cf borrowed cohort proof|+.662%|+1.399%|+1.496%|+1.226%|boundary8.178→7.059s, gap11.137→9.980s|
|0a08902a borrowed state accesses|+.426%|+.538%|+.311%|+.385%|boundary7.059→6.387s normal; access.564→.214s|
|426cf95f compact ledger indexing|+.801%|+.982%|+1.580%|+1.643%|index.218→.006s; ledger1.132→.569s; boundary6.387→5.716s|
|418f49f7 retained GDN scratch|+.089%|-.189%|+1.048%|+1.470%|521/522 reuse; tight per-flight fallback; boundary5.716→5.138s|

Separate C1 R256→refined R512 (4278f453) BAAB: TTFT
-4.37/-3.91/-5.25/-4.96%, rate+.84/+1.56/+3.11/+3.68%,
dispatch-3.28/-4.86/-8.88/-9.92% on real1K/2K/8K/16K.
The initial R512 selector with original tails was Long-positive
but Everyday TTFT+36.23% and Standard+9.79%; it is superseded,
not selected. Exact wider provider tail range257..511 removes
that cost; all35 original-weight operator cells exact on two
patterns,4/4 complete-state prompt digests and next decode exact.
11008MiB tighter budget returns R256/page128, output exact.
Model device upper +104480768B, original host/root bound unchanged.
The earlier R1024 measured loss remains a real loss.

Latest clean native C8 ABBA (426cf95f → 418f49f7, original cap64):

|Workload|TTFT A→B s|Actual effective tok/s A→B|Output / forward dispatches each|
|---|---:|---:|---:|
|Everyday|1.891136→1.887362|117.74525→117.84990|497 / 59746|
|Standard|3.657576→3.674952|94.06635→93.88830|512 / 62117|
|Extended|20.081893→19.882791|22.72170→22.95980|511 / 181071|
|Long|55.202108→54.413696|8.68960→8.81735|512 / 397642|

Both B beat both A at8K/16K, overlapping smaller samples;
all128 complete,57/64 cross-arm exact outputs (all48 through
8K). Long A/A4/8, B/B5/8; actual ordered-call/state replay
exact (not universal shape invariance). This is later native
A/B, not a new vLLM comparison.

### 4.6 Native device versus host attribution and why priorities changed

The last fresh native/vLLM offline diagnostic (different prefill
batch defaults16384 offline vLLM vs8192 HTTP) is not a strict
HTTP A/B: native C8 Long device-active50.978s/gap10.731s,
vLLM offline54.552s/.163s, native433679 vs30446 physical
kernel records. Native's aggregate active device time is already
competitive in that scope; its attention-name group still costs
more (QK/PV/normalization26.579s vs provider-name21.778s).
FFN/other projections15.076s, GDN5.775s native. At8K combined
projection/FFN7.907s, attention6.586s. Reprofile as needed;
these were measured at4278f453, not a fresh stage breakdown at
the final runtime. Do not infer exact fused-provider stage equivalence.

The actual host investigation is essential context:
- 9.304 of10.731s device inactivity outside recorded HIP APIs.
  Initial 10060 correlated table copies only.019s device/.348s
  enqueue API. Not proof of full binding cost or a scheduler fault.
- Actor-only ordered enqueue reduced external blocking calls
  65771→2669, but 2K/8K/16K wall neutral (Long61.388→61.374s).
  All32 paired IDs exact; no selected placement change.
- Direct table binding12.688s actor elapsed was dominated by
  write_to_gpu12.022s; scoped Long11.882s upload contained
  11.725s staging fence wait and.141s driver copy. Coalescing table
  binds10290→2280 removes almost all fence wait, but SDK/HTTP
  neutral (Long SDK61.015→61.277s, HTTP rate+.385%,8K-.106%).
  Matched traces device-active50.654→50.643s/gap11.233→10.913s.
  Keep integrated staging max_bytes_count16 (32 historically hung);
  do not bypass guard/retirement or assume11.7s recoverable.
- 379 adjacent DtoH→HtoD gaps>=1ms total9.122s. Actual339
  cohort-boundary laps measured8.178s (7.143 pre/1.034 post).
  Selected borrowed proof, access reuse and ledger changes remove
  measured CPU construction rather than overlapping GPU waits.
  All whole-state, original ordered calls and completion contracts
  retained. Exact substage timings and limitations in the baseline.
- Retained GDN scratch isolates optional reserve/check1.057s of
  original Long allocation spans (.246s mandatory). Now only
  .000661/.000574s optional normal/reverse,521/522 reuse; same
  physical kernel records per order. Measured total boundary
  5.138/5.126s and gaps7.984/8.067s versus prior normal
  5.716/8.543s. Body-entry elapsed rises (shifted waits).
  No generalized persistent allocation cache.
- Residual normal/reverse: private candidate .863/.295s,
  physical union .380/.407s, call/state/direct-host validation
  .302/.318s, ledger .561/.650s, access index .006/.007s,
  workspace allocation .392/.023s and body entry .703/1.246s.
  These are nested/inclusive elapsed measurements, not guaranteed
  independent savings. Reattribute actual current work, not stale
  pre-retention allocation figures. Detailed latest record is in
  ROCM_REAL_WORKLOAD_BASELINE and owning TODO.

## 5. Every new checkpoint and unselected experiment after 388ca2ed

The companion §A is a complete per-commit ledger for this interval,
with original changed paths and measured-record crosswalk. All
earlier intervals (§3 and preceding master §5) remain integral.

|Checkpoint|Actual decision|
|---|---|
|13a443bf|C8 Long physical attribution and QK-only promising screen. Documentation, no selector.|
|5bc2cb8a|Select isolated exact paged QK page hoist/four-score writer; Long gain at C1/C8, medium near-neutral, exact same-ordered-call evidence.|
|fd6695ed|Durable realistic-workload policy, new Extended8K corpus, historical targeted retest audit. No runtime change.|
|1d552119|Select largest prepared fitting GDN lane tile down to2, then serial, real tight-budget1K/2K/8K. No full-width path change.|
|4278f453|Refined direct-paged singleton R512 and exact wider projection tails; preserve original fallback. Initial R512 without tail correction not selected.|
|e8ffb77b|Fresh six-profile native/vLLM2B C1/C8,0.8B C1 and partial27B; actual native/vLLM physical trace. Measurement only.|
|6c5925b4|Localize host submission, neutral actor-placement, detailed page-binding waits. No runtime change.|
|c269dae7|Isolate staging fences, neutral coalesced serial tables, actual flight-boundary laps. Preserve source patch, no runtime change.|
|fa45f8cf|Borrowed owner-bound cohort maps and one full physical union proof. Selected. Last authorized upstream push includes all101 commits through this point.|
|0a08902a|Reuse borrowed original state/access lists and stable in-place deduplication. Selected.|
|426cf95f|Compact canonical resident/device access index, owned vector, live map point lookups, cold metadata compaction. Selected.|
|418f49f7|Select bounded lazy already-priced GDN scratch retention, exact same-history state/outputs, tight fallback and full13 gate.|

All negative and partial cases retain their original scope. Do not
reclassify true numerical/ownership failures as performance tradeoffs.
The earlier broad prefill and combined R4/R2 are unselected, not
waiting to be merged. Actual same-order replays from 5bc2cb8a onward
establish original member-order sensitivity in both arms, but do
not retrospectively recover untraced HTTP histories. Preserve X2-09.

## 6. Immediate continuation — measure the residual, then implement

Start from accepted418f49f7, not any earlier interrupted overlay.
Revalidate existing main checkouts, actual available GPU, prior
owned job retirement and current source/dirty status. All current
GDN retention tests passed; do not redo them simply to refresh
evidence. First substantive task: inspect the remaining private
candidate/root preparation path and relocated body-entry wait
against the current native real8K/16K traces, then select the
largest measured safe opportunity. In parallel with that design,
return to the major device QK/PV and FFN/projection residuals
under X2-07; attention was52.1% of native Long device work in
the last fresh stage breakdown. Do not continue optimizing an
unmeasured host counter merely because it was formerly large.

For private candidates inspect resident_inference/state_pool.rs,
paged_state.rs/direct_hip.rs, resident_text/hip_cohort.rs,
resident_leases/backing_pool.rs and device_events. Separate
actual page/COW/lease materialization, original allocation and
retirement from deferred actor waits and trace overhead. Prefer
borrowed validated state plans or existing typed resource
mechanisms; do not publish before Ready, bypass ledger/fencing
or retain a general high-water workspace cache. Preserve escaped
logits/feedback and independent original root owners. Consider
a focused attention improvement instead if the current device
measurements dominate: exact tiled QK/normalization/PV, ordered
reduction and current compact page storage, no combined rejected
R4/R2 revival.

Use Micro/Short for rapid feedback, actual Everyday/Standard and
Extended/Long for relevant selection; reuse accepted state and
ordered-call oracles where unchanged. Measure a matched current
native control/candidate, report actual fit and output lengths,
no automatic veto from tiny workload cost. Fresh targeted vLLM
comparison at meaningful milestone, including unfinished 27B
Standard only when it fits and time permits. Wider 2B and
0.8B/27B C8 are not refreshed. Finish coherent unit, run full
workspace gate last on accepted assembled source; update
CURRENT_BASELINE and owning TODO and sign/sync without push.

Do not restart direct paging, repeat grouped R4/R2 or restore an older
47-token selector merely because it reduces launches. Do not spend
another campaign proving that table copies are expensive from inclusive
fence wait measurements: the physical localization already disproved
that inference. Preserve the correct retained mechanisms and use a
meaningful changed hypothesis. The owning X2 queue and current source
outrank these directions if a legitimate newer descendant exists.

## 7. Remaining opportunities and classification

- **Exact tiled attention (X2-07):** C8 Long physical device attribution
  before the host slices was QK14.695s, PV8.487s, normalization3.398s,
  total26.579s (52.1% device work). Reprofile current accepted geometry
  as needed; isolate actual residual of QK/PV, preserve original order,
  contraction, BF16 boundaries, causality, page ownership and exact
  per-layer state. The one-file QK recovery is already selected.
  Combined R4/R2 subgroup+PV lost Long and had unresolved untraced
  differences; do not reapply. Independently scope surviving table/
  subgroup or PV-only primitive if changed measured residual warrants.
- **Projection/FFN and GDN (X2-07/12):** 8K combined projections/FFN
  were7.907s (largest combined group), attention6.586s. Current2B
  singleton R512 and exact partial257..511 source-order solutions
  selected; R1024 previously slower. Independently qualify 0.8B R128
  wider prefill and fixed costs, current27B source geometry, smaller
  GDN tiles at genuinely admitted wider/larger shapes, independently
  batched GDN preparation/ordered64 carry, exact wider reusable
  projections. No blanket extension of the2B solution.
- **Flight boundaries / graphs (X2-08):** host work reduced by borrowed
  cohort proof, state accesses and compact ledger. Original native
  prepared HIP cache still rejects graph_prepare/begin_capture.
  Qualify stable provider/stream/capture legality, original packet/
  page-table/lease lifetimes, completion and fault retention before
  compact replay; no guard deletion, no inferred support. Start a
  stable compact decode/repeated fixed-shape body, not whole ragged
  graph; distinguish graph children and host submissions. Keep
  coalesced-table and actor placement as unselected diagnostic
  alternatives until actual changed residual justifies them.
- **Shape-stable scheduling/refill (X2-09):** real ordered calls
  establish pre-existing member-order sensitivity; reversing the
  eight Long requests changes lanes0/1/2/4/6 in both control and
  qualified candidates. Original untraced HTTP differences cannot
  be forensically resolved from visible width counters. Find first
  actual arithmetic divergence before changing partition or claiming
  universal shape equivalence. Keep fair work-conserving prefill/
  decode, bounded initial fill already selected, no extra live-decode
  wait. Actual short C8 latency remains a separate gap.
- **X2-10–13:** independent admitted transfer buffers/streams only
  on genuine constrained workloads, actual context/output/liveness
  beyond software caps, retained exact primitives on changed regimes,
  source-trained target-authoritative MTP. No invented larger fit,
  no forced streaming for resident models, no new model acquisition.
- **Independent lanes:** CUDA27B correctness, desktop maintenance,
  other hardware/inputs and deferred distributed/multimodal work
  remain their own scopes. See §8 and the original owning plans.
  Policy refusal/timeout/input absence is not a speed measurement;
  measured true losses are conditional, not automatic retries.

## 8. Live work and all owning plans

### 8.1 Active X2-first work

X2-01–06 foundations are completed on their recorded qualified scopes.
X2-07 remains active; X2-08/09 are co-priorities after the actual
physical attribution. Do not mark the parent plan done just because
a scoped source improvement was accepted.

|Item|Remaining scope|
|---|---|
|X2-07|Exact tiled QK/PV/normalization, independently batched GDN preparation, wider projection/FFN and real prefill geometry, actual source-fit and serving gains. Direct pages, tokenizer lifetime, scoped cohort, isolated QK, GDN smaller tiles and R512 projection tails already selected. 0.8B/27B independently qualified.|
|X2-08|Finish measured host-boundary and allocation/retirement residuals; reuse prepared/capture ownership with actual HIP legality; compact greedy replay, stable control/table/packet addresses and original completion/fencing.|
|X2-09|Mixed arrivals and refill, shape invariance, split-wave/member order arithmetic, arbitrary actual widths, cost/deadline fairness and eager delivery. No new wait on live decode.|
|X2-10|Genuine independent admitted transfer buffers/pages, consumer/copy streams and original retirement ring; not resident-path forced streaming.|
|X2-11|Actual source-valid context/output fit, 32K-scale with output headroom and 64K/128K when admitted, state/scratch liveness, bounded output and backpressure.|
|X2-12|Retained correct dormant exact row merge, narrow projection/attention/GDN and launch/transport primitives on a meaningful changed geometry/consumer; see retest review.|
|X2-13|Source-trained MTP and target-authoritative speculation, rollback/state/grammar/quality before speed; approved existing inputs only.|

Host-01 NVIDIA-specific eager delivery/graph/prefill/cohort/streams on A1;
fix unequal-frontier state/position failure first. Host-02 actual larger27B
CUDA/long/wide fit and worker capacity. Host-03 other AMD/NVIDIA/Vulkan/
peer architectures later; respect current host policy. Inputs-01 independent
27B CUDA same-contract numerical oracle and missing reference/MTP/model
inputs. Conditional-01 only previously losing/neutral paths with a meaningful
changed consumer/geometry/provider or implementation; no blind repeat.
All detailed work is in the live [model-execution TODO](../plans/model-execution/TODO.md).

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

Read the full actual shared implementation and ownership paths in the
previous direct-paged companion §C.1–C.3 and current companion §C; previous master §9.1 covers weight projection, GDN, rotary,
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
|Canonical ledger and retained scratch|zerogravity-core/src/device_events.rs and device_events/backing.rs; zerogravity-gpu/src/resident_leases.rs, resident_leases/foreign_provider.rs; text_execution/{cold,layout,cohort}.rs and cohort/gdn.rs|
|Host and scheduler|zerogravity-engine/src/model_instance.rs; router/{dispatch,worker,pending,waves,statistics,token_metrics}.rs; zerogravity-core/src/resource_arbiter and provider.rs|
|Bench/test|tools/serve-workloads.py, tools/serve-workloads/{README.md,engineering.md}, serve-bench.py, serve-compare.py, serve-matrix.py, serve-lifecycle.py; scripts/check.sh, scripts/native-gpu.py|

### 9.2 Latest actual artifacts and durable archive

The current accepted CLI is `tmp/zg-workspace-reuse/candidate-cli`
on X2. See current companion §§B/E and exact archived recipes.
Do not use the older rejected grouped-long/actor/table binaries
as current controls. The detailed records retain every actual
measurement and artifact path, including the complete fresh
vLLM matrix and native/SDK state/ordered histories.
All original historical records remain in the earlier masters
and the [original October archive](../archive/2026-q4/docs/original-design-2026-10/README.md).
[Prior Long source variants](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md)
and [post-direct-paged recipe archive](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/README.md)
retain useful source and reproduction context. Archived scripts
are inert and may assume old base/closure; reconcile, never blindly
run. Host-local raw traces, caches and binaries remain in their
actual directories, not committed.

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

**Begin with the current accepted residual and the largest measured safe cost (§6). The entire recovered retention phase is complete; do not repeat it or revive rejected source patches.**
