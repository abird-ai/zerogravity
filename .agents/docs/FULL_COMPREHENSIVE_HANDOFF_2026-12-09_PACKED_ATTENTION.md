# ZeroGravity — comprehensive handoff through widened exact prefill and interrupted packed QK

**9 December 2026 (Singapore). Source-authoring host L5. Accepted implementation 6ca3a65d295b5a99dadad28a32accfc93a88187f; newer packed-QK work is uncommitted.**

[Copyable takeover prompt](NEXT_AGENT_2026-12-09_PACKED_ATTENTION.md) ·
[Current measured baseline](CURRENT_BASELINE.md) ·
[Live model-execution queue](../plans/model-execution/TODO.md#8-dec--host-prioritized-performance-revisit-queue) ·
[Previous comprehensive handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md) ·
[Complete original history/specification/open-work concordance](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md).

This is the user-requested beginning-to-current handoff. It is a reading and
continuity snapshot, not a replacement plan, additional acceptance protocol,
or instruction to replay old experiments. Live source, actual tests/results
and owning TODOs outrank dated snapshots. The preceding comprehensive packs
retain the complete earlier record; §1 and §3 give the ordered, non-overlapping
history map. §5 records every later landing. §6 records the interrupted phase,
including its actual recovered results, exact remaining work and source backup.
Do not treat an unselected primitive or a passing isolated operator as an
accepted model/serving optimization.

## 0. Exact starting state and operating contract

### 0.1 Accepted baseline versus unfinished work

At handoff recovery both existing main checkouts were at **6ca3a65d**,
1,252 reachable commits. L5 has nine modified source files belonging to the
interrupted packed-QK/parallel-maximum candidate, plus a pre-existing unrelated
unstaged AGENTS.md edit. X2 source is clean. The handoff documentation landing,
if committed, does not change the runtime ceiling. Check actual ancestry and
dirty changes, not an assumed exact tip.

- Last selected original2B singleton R256 path: actual Long16386 warm serving
  TTFT11.947s, versus15.374s in its matched ABBA control; original R128 remains
  the first cold fallback, then R64. Original0.8B and27B singleton R128 are
  separately selected within their real admitted scope. No automatic wider
  cohort/region selection beyond the recorded routes.
- Previous fresh optimized vLLM Long5.443s, single reference arm; remaining
  accepted TTFT ratio2.19x, not exact cross-provider arithmetic. Do not label
  an isolated attention result as a new model TTFT or a new vLLM benchmark.
- Recovered 6ca3a65d's missing acquisition, portable-release and tooling gates:
  **all three passed** in tmp/zg-prefill-major/resume.log. Combined with the
  earlier ten accepted phases, the previous workspace gate is complete.
- The latest candidate's assembled L5 gate really completed **all13 phases**,
  tmp/zg-qk-vector/gate.log. Independently read the final status and compared
  the live nine-file source diff to tmp/zg-qk-vector/selected.patch: identical.
  Existing X2 differential and three isolated attention screens passed.
  **No assembled packed-QK actual-model or HTTP run started.** The last
  attempted tool call was malformed/truncated before execution
  (SyntaxError: Unexpected end of input). No valid candidate model binary,
  state witness or serving ABBA exists in that X2 run directory.
- Preserve the candidate exactly as present on L5. [Recovery-only patch](../plans/model-execution/evidence/PACKED_QK_CANDIDATE_2026-12-09.patch)
  is the already-existing selected.patch (against 6ca3a65d, source diff only).
  It is retained because the interrupted implementation is not committed;
  do not apply it on top of the present dirty source. No new acceptance
  manifests or log snapshots.
- X2 was retired and idle: PCI 0000:c6:00.0, VRAM259776512B, busy0, no KFD
  owners. This is an observation at recovery, not a guarantee of availability.
  The prior owned profiling, three operator jobs and workspace jobs are
  complete; inspect fresh job state before work. Never interrupt an unrelated
  GPU owner. The previous occupied-device episode was correctly treated as
  unmeasured, not a performance rejection.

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

### 0.3 First commands (read-only)

On both hosts:
```sh
cd /home/pvl/spaces/abird/src/zerogravity
git status --short --branch
git rev-parse HEAD
git diff --stat
git diff --cached --stat
git worktree list
git merge-base --is-ancestor 6ca3a65d HEAD
git log --oneline 6ca3a65d..HEAD
```

On L5 compare the candidate only when no intervening edits:
```sh
git diff -- crates | cmp - .agents/plans/model-execution/evidence/PACKED_QK_CANDIDATE_2026-12-09.patch
```
Inspect exact owned differences if it differs; preserve any newer legitimate
work. On X2 inspect the actual GPU owner/memory and connector job list; only
query/ack/cancel your own jobs. Do not re-run a command that already returned
a job handle. A zero exit with cleanup leftovers is not automatic success.
No automatic reset, recovery replay or new physical run just from old status.

## 1. Required reading order and complete retained record

1. AGENTS.md, [plan rulebook](../plans/README.md), [live plan queue](../plans/TODO.md),
   [full implementation plan](../plans/FULL_IMPLEMENTATION_PLAN.md). This
   document in full; §6 first for interrupted execution recovery.
2. [Current baseline](CURRENT_BASELINE.md): read newest candidate note and
   all recent 9 Dec X2-07 sections through the selected2B R128 and
   exact-reference screen. Then X2-06/wide cohort, realistic workloads,
   X2-05 cold transfer and earlier native/CPU/GPU comparator sections.
   Read [exact-reference prefill screen](ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md)
   in full, including selected partial-region extension.
3. [Owning model-execution TODO](../plans/model-execution/TODO.md) in full,
   particularly X2-07–13 and named host/input/conditional deferrals. Read
   relevant owning specifications/checklists as listed in §8. Keep the
   top-level queue and all owner scopes; do not replace them with this handoff.
4. Read the [previous admitted-prefill handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md)
   §§0–9 and [complete companion](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md)
   §§A–F. They cover the entire original retained history through ed7d4854,
   including the original decision register refs, the chronological commit
   ledger, every original specification and preserved document inventory,
   exact runtime mechanisms and all open work. This document extends those
   records; their earlier immediate instructions are historical.
5. Follow the full reading chain in companion §A, summarized in §3 below:
   all earlier handoff/history pairs, then original design, prior art,
   research, original decision register, and all owning plan archives.
   The records are integral, not a choice of one latest summary. Chunk long
   files by sections/line ranges; do not truncate and silently skip them.
   In a constrained context, start with the current core, keep a reading
   checklist and expand the exact older records before changing their area.
6. Read [historical refusal/opportunity audit](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md)
   plus the [weight projection history](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md),
   [prefill/submission history](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md),
   [cold-load history](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md),
   [workspace history](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md).
   Use the distinctions in §§5–8 here to avoid deleting reusable primitives,
   repeating closed work or mislabeling unexecuted candidates.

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
|1243–1252|6ca3a65d|§5 below, all ten intervening commits|
|after1252|uncommitted|§6 below, actual recovered candidate and remaining qualification; handoff is documentation only|

Exact source and recorded decisions are retrievable without a checkout
change: git show <commit>, git log --reverse, git diff <base> <end>.
All older tracked records remain; the complete inventory in previous
companion §F covers .agents/docs, .agents/plans, .agents/prior-art,
.agents/research and original public engineering/specification documents.
At 6ca3a65d there are 207 tracked files in those four .agents surfaces.
The post-ed7d delta adds the admitted-prefill main/prompt/history and exact
reference screen; it updates CURRENT_BASELINE, the two plan entrypoints
and model-execution TODO. There are no historical .agents deletions in
that interval. Do not treat generated inventory count as an acceptance gate.

### 3.1 Original decisions and documented preservation limits

Read the original [recovered decision register](ORIGINAL_DECISION_REGISTER_2026-10-17.md)
as historical material, including U-001–070 (70 user decisions),
P-001–096 (96 proposals), O-001–074 (74 open questions) and its process
corrections. A proposal/question is not an accepted requirement; later
user decisions, current AGENTS and actual implementation supersede old
recommendations. The original register bytes came from the readable
1b761119:.agents/plans/DECISION_REGISTER.md; they are now retained in this
docs snapshot, not reactivated as a live plan.

These older original Git objects were also checked readable during recovery.
Use exact bytes where historical rationale is needed:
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
|9 Dec unfinished|R256 stage reattribution; packed QK and parallel maximum; complete isolated tests and workspace gate; assembled model/serving still pending; §6.|

Older NEXT_AGENT prompts, former candidate patches, CURRENT_HANDOFF and
historical checkout labels are not current recovery instructions. Keep them
for context; never reapply historical code simply because a dated snapshot
mentions it. The new copyable prompt is the only current takeover prompt.

## 4. Current accepted product and baseline

### 4.1 Independent product lanes

| Product/lane | Actual qualified scope and limits |
|---|---|
| Original Qwen3.5 0.8B/2B | CPU GGUF and original BF16 HIP/CUDA on their qualified devices/contexts. Native HIP V2 original singleton R128 with cold R64 fallback, original2B long-context R256 conditional as below. Explicit C16/32/64 independent decode physical checks exact; Auto<=8.|
| Original27B | HIP BF16 resident and exact wider singleton R128, actual explicit C16/32/64 at context512/85GiB. Larger context/fit and throughput open. CUDA independent same-contract populated-state oracle remains open; do not infer from HIP.|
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
performance. Use same prompt bytes, tokenizer/source/format, temperature0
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

### 4.4 Latest accepted original2B C1 Long progression

|Checkpoint / scope|Serving TTFT seconds|Qualification scope|
|---|---:|---|
|Historical R64|50.978|Earlier matched baseline|
|f76bc980 R128|44.867|Original2B whole-stock closure, exact state, matched36 requests|
|79160539|30.274|Shared KV-head grouped attention, exact matched12|
|444c5970|28.003|Cross-query QK16, exact matched12|
|2132d7fe|15.489|Native ordered QK/PV/softmax, exact matched12|
|6ca3a65d|11.947|R256, compact FFN, packed V, exact matched12|
|vLLM last measured|5.443|Fresh single arm at2132d7fe; not rerun after6ca3a65d|
|Packed QK candidate|not measured|Operator and workspace only; §6|

Different paired controls over time vary slightly; do not pool the historical
arms into a single statistically matched experiment. At6ca3a65d Long matched
control15.374s, selected11.947s (-22.29%). Effective rate5.151→6.030tok/s,
forward dispatches230143→186503; Micro44.092→44.467ms, Short67.672→67.828ms.
Additional70,557,696B (67.3MiB) model workspace versus prior R128,
original persistent roots and weights unchanged. Current model required
8,123,382,708B, context18432 and physical24GiB benchmark; context4GiB budget
separate. Tight11800MiB cold fallback R128 exact output/dispatch and retirement.
Model required8,052,825,012B on fallback. Four actual real prompts
122/1016/2042/16386 complete-state/logits/next-decode exact; direct prefill
.094509/.474663/.846361/11.963995s. 6ca3a65d now has all13 workspace phases.

Fresh last vLLM Micro38.548ms, Short53.055ms, Long5.443s; outputs8/44/142
versus native8/43/121 for that comparison, same original input lengths,
BF16, context and C1 but warmup/numerics differ. Do not compare effective
throughput as if output lengths match. The remaining accepted gap is6.50s,
2.19x Long TTFT. Original vs current historical reduction~76.6%.
Latest profile/isolated candidate below is not included in this baseline.

## 5. Every subsequent committed step and decision

This extends previous history companion §B. All ten commits in
ed7d4854..6ca3a65d are accounted for, in ancestry order. Exact diffs in Git.
The owning TODO and CURRENT_BASELINE preserve quantitative details; keep
historical results in their measured scope rather than requalify everything.

### 1243 — 5b1decc6: prior documentation handoff

Main handoff, next-agent prompt, full companion and plan entrypoints only.
No new runtime. ed7d4854 had corrected public prefill_rows reporting to
derive actual selected plan; previous ABBA summarizer had failed only on
the stale hard-coded health value, not runtime state/performance. Preserve
historical JSON; do not rewrite results. Full original2B f76bc980 selected
R128, actual9970MiB fallback R64, exact original arithmetic and GDN64.

### 1244 — c262975f: exact-reference wider stock projection screen

Original0.8B and27B, first real matrix per distinct stock-backed geometry,
actual BF16 weights, original pitches, two independent finite activations.
45 provider solutions per aligned128/256 geometry; all24 cells exact
against consecutive stock64. Native narrow paths and last-active head
excluded. Common solution family -1162084922 or -1162084925. Full table
and raw arithmetic classification in
[ROCM_EXACT_REFERENCE_PREFILL_SCREEN](ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md).
Actual original0.8B/27B six real122/1016/2042 state/logit/next-decode
witnesses exact. 27B medium direct improved, short initially neutral/lost;
same75GiB/context2304 actual HTTP pair eventually fit after host refusal.
27B R64→R128 TTFT .356886→.356847/.805819→.850100/
7.106742→5.405142/16.232381→12.449209s, exact8, one pair not ABBA.
0.8B Micro/Short exact4, .024458→.024109/.062847→.044577s.
No automatic new selection at that point. Host liveness refusal is not
a numerical or performance loss.

### 1245 — 490a6225: retain shared exact-reference projection lowering

Extracted the clean exact-order primitive rather than delete it when
the first model selector was not accepted. Dense explicit projection order,
cold provider capability, exact extent checks, per-operation explicit
solution and borrowed original64 slices for other widths. No global solver
override. Stock and exact-reference projection contracts distinct. Original
R64 traversal includes actual K order and BF16 boundaries, not merely the
same result shape. R128 native state witnesses and HTTP screens retained;
08/27B auto still R64 then. Full gate13/13 and physical witnesses.
Later commits extend actual support; old .with_reference64_projections()
name superseded.

### 1246 — 332b3509: recover shared reusable primitives

User noticed shared implementation had been dropped after losing
optimization experiments. Audited491 source-changing commits since15 Nov,
focused recent180 since29 Nov and145 retained scratch patches. This is
a symbol/history census with explicit limitations, not proof of semantic
exhaustiveness. Recovered four additional missing shared primitives plus
the prior R256 aligned exact-reference extension:

- Smaller-lane packed GDN tile: try prepared power-of-two widths down to
  minimum only after a proven pre-submit allocation refusal, price actual
  cold root headroom/live ledger; reuse one arena with contiguous lane-major
  borrowed views and independent priors/candidates in original ordered
  flight. Original default consumer passes full width as minimum (full
  packed or serial). Prior C64 27B Micro dispatch -77.1%, throughput neutral;
  larger shapes not measured. Preserve tile for other geometry/consumers.
- Distinct stock-equivalent whole rocBLAS prefill alternative, not the
  reference64 contract. Earlier isolated faster but C8 sustained2B -6.92%.
  Whole-stock BF16 m2048,n2048/6144,pitch n+64, requests192..384, explicit
  -1162084922. No default override; paired GEMM rejects explicit nonstock.
- Two-pass direct/residual RMS: region_residual_inverse materializes exact
  BF16 residual and original source square/cascade, shared normalize/store
  tail; preparation API handles Direct and Residual. Existing physical
  tests cover widths1024/2048/5120 and signed zero/subnormal/status. Retain
  fused selected row path.
- Independent padded Q/K wave32 normalization: normalize_plane32 and
  shared qk_inverse_plane32 with fused prepare_qkv_plane32. Same exact
  padded representation and guarded arithmetic, existing physical
  differential all seven geometries/faults/padding/extent. Retain fused
  selected consumer.
- Aligned R256 operator capability for all24 08/27B shape/region cells
  with original common reference64 solutions, no full-model R256 claim.

Physical original2B C8 context512/24GiB two32-row prefills+next decode:
full8 stock, tile2 stock and tile2+stock-equivalent all exact state/logit
ad3ce01a9eea778b0d30fe63369dfb5f98a87fa2b97cd71a02693db652be1f59;
actual tile width and alternate GEMMs observed. All three operator
comparisons passed; all13 final workspace gates. No selected serving
speed gain. Prior retained CUDA segmented/interleaved K64, inner-major
batch projections, stateless RMS/SiLU, activation tile WMMA and recurrent
alternatives already present under renamed/shared modules; don't duplicate.
Some older literal source unavailable and was reconstructed only over
accepted arithmetic in earlier audit, not claimed recovered verbatim.
Audit history and all recovered mechanisms recorded in owning TODO and
CURRENT_BASELINE. Scratch tmp/zg-primitive-audit includes census, patches,
physical/log gate records; not mandatory evidence or reapply instructions.

### 1247 — 01a3a05c: select exact-order wider partial-region prefill

All768 original0.8B/27B stock-backed geometry/width65..128 cells exact
against original64+tail with actual explicit provider solutions. The
semantic original projection partition is independent of physical outer
region, ordered64 GDN unchanged; actual prepared cold capability and fit,
then R64 fallback before physical preparation. Six real122/1016/2042
full-state/logit/next decode exact. Direct prefill 0.8B
.0747/.537/1.098→.0675/.311/.874s;27B .859/7.004/16.188→
.655/4.987/11.986s. Matched Micro/Short ABBA context2304, all16 exact,
eight retirements. Micro24.167→23.561ms (08),367.055→357.625ms (27);
Short45.686→33.924ms (-25.7%),806.738→551.939ms (-31.6%).
Effective Short59.732→60.366 and3.715→3.766tok/s; dispatches
30091→29489 and86544→84878. Additional model bytes23,547,904/
81,981,440, host estimate+8B, original roots/weights unchanged.
Actual8019MiB 0.8B fallback R64 exact, full workspace13/13 split
completion. Selected original08/2B/27B singleton R128. No R256
selection/wider cohort claim yet.

### 1248 — 79160539: grouped long HIP attention

Actual Long R128 profile showed six attention layers dominate increasingly:
all six at frontiers1024/2048/8192/16384 =25.36/58.33/256.45/593.49ms.
Other per-region costs nearly constant: projections22ms, GDN12.5–13,
conv6.7–7, FFN activation8.7–9.2. Reuse K/V registers across four query
heads sharing KV, retain original QK tree and original four PV stripe
sequences plus terminal remainder/left fold; existing score plane for
in-place probabilities, original Vec8 softmax and exceptional certification.
No new root, scratch, provider or format. Retain fused and smaller tiles.
Existing complete-call fault differential and run-local128-query screens
exact. Whole operator1K3.703→2.594ms,8K42.485→24.219,
16K98.192→58.648ms; isolated PV96.592→83.352ms.
Select four-head sharing only, rows>=16/frontier>=1024. Real Long direct
44.489→30.044s, exact complete state/logits/next decode. Matched HTTP
44.710→30.274s (-32.29%), effective2.291→3.151tok/s; all12 exact.
Micro43.337→44.356ms, Short67.392→67.859ms; dispatches225157→228307,
required model bytes8,052,825,012 unchanged. All13 gates after lint repair.
No new vLLM. Prior historical vLLM5.380s.

### 1249 — 444c5970: cross-query reuse

Independent query-row and KV-sharing head tiles. Shared K registers over
more queries without arithmetic change. Packed BF16 P optional in-place
existing score plane; original read-before-write per-tile barrier fixed
initial packed overwrite race. Existing differential exact; actual tested
QK1/2/4/8/16, PV1/2/4, packed/unpacked cells exact, not full Cartesian
qualification. At16K QK1/PV1 58.933ms; QK4/8/16 54.102/52.279/51.450;
larger PV rows slower (68.228/90.652ms vs58.620 first screen).
PackedP QK16/PV1 51.825ms; no material benefit, retain. Select QK16
for8/2 heads/capacity>=8192 within existing eligibility; other shapes
unchanged. Real Long direct30.044→27.726s exact. Matched ABBA
30.146→28.003s (-7.11%), effective3.162→3.351, dispatches
228307→230143 (tile alignment extra launches, no extra memory).
Micro43.939→43.697, Short67.789→67.705ms; all12 exact,
four retirements, all13 workspace phases. No new vLLM.

### 1250 — 2132d7fe: ordered native long attention

At16K/128 queries, actual operator QK11.185, softmax8.926, PV30.903ms,
whole51.258. Targeted largest PV cost first: qualified gfx1151 IEEE/RNE
native separately rounded multiply/add, four original stripes/remainder/
fold and BF16 output. Native QK retains explicit FMA partials and original
tree, checks every operand and masked dot. Native SLEEF mode shares original
polynomial, nearest-even schedule and add/mul/fma rounding without global
fast-math or approximating exp. No duplicated coefficients. Native QK/PV
51.258→30.444ms, PV30.903→10.861; native softmax30.351→24.377,
softmax9.030→2.997; native four-key reuse24.324→21.596ms
(QK7.597/softmax2.932/PV10.824). 1K1.027ms,8K7.738ms.
Wider PV variants exact but lose to simple64-dim single query row.
Retain all independent tested variants. Native QK4-key/16-query,
native softmax and PV1-row/64-dim selected on existing8/2 capacity>=8192.
Exact model direct27.726→15.582s. Matched HTTP27.921→15.489s (-44.53%),
effective3.357→5.125, same230143 dispatches/required model memory;
Micro43.686→43.718, Short67.939→67.853ms. All12 exact, all13 gates,
four retirement. Fresh optimized vLLM reference5.443s Long, as §4.4.

### 1251 — 9df5a6e7: prepare wider exact-order replay

X2 occupied unrelated workload~14.3GB resident,100% busy. No physical
run or speed claim; no interference. Actual vLLM log max prefill batch8192,
native region128; not directly equivalent scheduler semantics. Read installed
BBS TN Euclidean catalogue. Original2B512x2048 K/V switches cyclic SU32
through reference128 to linear SU0 at256; at512/1024 other large shapes
switch too. Wider physical region need not change reduction order.
Prepare wider candidate reusing existing staggered pair and explicit
provider solutions, plus independent compact FFN prefill reusing existing
exclusive-edge path. L5 combined HIP CLI check passed, exact overlay reversed.
Record run-local projection/model/profile replay, classify untested not loss.

### 1252 — 6ca3a65d: widened exact prefill and packed temporal V selected

X2 became free. R128 real Long sampled stage integral estimated attention
7.935s, projection2.905, GDN1.665, FFN activation1.145, conv.882,
remaining.687; total15.219, instrumented direct15.353s, prior state exact.
Actual original2B five distinct stock-backed shapes:
512x2048,2048x2048,2048x6144,4096x2048,6144x2048.
Widths255/256/512/1024, all20 cells exact on two finite BF16 inputs against
tiled64. Cyclic K/V -1162084928, linear shapes -1162084922. Preserve
existing staggered pair's reference traversal across wider outer regions,
unlisted shapes/tails borrowed64. Immediate idle check after projection
screen failed; all cells had completed and next run verified retirement.
Actual Long direct R25613.821s, R51213.568s, R102417.833s, last two
compact FFN; full state/logits/next decode exact. R1024 measured loss,
R512 narrow win not sufficient for selection. Retain explicit wider
capacity (shared SourcePlanGeometry::MAX_ROWS=1024) and actual
qualification scopes; no automatic R512/R1024.

Shared packed temporal V: one per complete attention call, 16-token tiles,
adjacent dimension pairs, temporal vector loads. Original authoritative
widened KV state unchanged. Native four-stripe reduction and store shared,
separate RN mul/add. Validate V once at pack producer; packed/unpacked P
and wider row variants retained. Whole128-query operator 1K .909→.794ms,
8K7.490→6.289,16K21.367→15.279 including packing. Larger PV rows
and packed P exact but slower at16K. Select single-row64-dim packedV.
One private cold-priced scratch plane, no second root or persistent KV.
Compact FFN for >128-row regions uses existing packed projection/activation
edge and scratch, no duplicate allocation. R256 auto only original2B
HIP V2 singleton long-context>=8192; cold fallback original R128 then R64
before physical preparation; other model/cohort/decode routes preserved.
Full model/serving results §4.4. 10/13 workspace phases initially before
deadline; acquisition/portable-release/tooling recovered in current round.
Retain exact data from CURRENT_BASELINE and owning plan.

## 6. Interrupted packed QK and parallel maximum — immediate recovery

### 6.1 What actually ran

The last optimization turn completed the three deferred gate phases, then
profiled the selected R256 actual Long16386 prompt on X2 under existing
private network isolation. Ten sampled actual regions, device-event spans
resolved after submission. Profile includes the existing compact FFN group
as a stage (not additive gate/up/down timings). Integral estimated across
64 complete regions, not exhaustive kernel-busy time:

|Stage|Estimated seconds|
|---|---:|
|Attention|5.917250|
|Compact FFN (projections + activation)|2.110012|
|GDN|1.623026|
|Conv4|0.869312|
|Other projections|0.724877|
|KV append|0.170495|
|RMS|0.165013|
|Other|0.110655|
|Rotary|0.023001|
|Embedding|0.019143|
|Total|11.732786|

Instrumented direct prefill11.899174s, retained exact state/logits/next
decode 30a85046e8203028063963f5812f9aa8ff30732e2bc214bea267bc4c2badc8de.
Attention is still ~50% of real work, FFN and GDN together ~32%;
prior stage rankings no longer hold.

Three successive operator screens on X2, actual 256 query rows,8/2 heads,
capacity18432, existing packed-V path, synthetic original BF16 values,
same original output reference. Two counterbalanced timings per cell,
device events, ms including packing. Widened control uses the shared
refactored QK implementation in the particular build; it is not a new
unmodified production HTTP control. All screened cells exact. First
screen uses packed Q/K with 2/4/8 keys per wave; second adds original
XOR tree DPP exchanges; final adds parallel maximum with packed-only
DPP specialization (other variants preserved). Existing fault differential
passes each screen; final existing test expanded capacity2050 and
base1023/rows9 to exercise long maximum scan. No new permanent test
suite or benchmark probe.

|Frontier|Initial widened4|Initial packed2|Initial packed4|Initial packed8|DPP packed4|Final widened4|Final packed2|Final packed4|Final packed8|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1024|1.461|1.388|1.2935|1.346|1.358|1.8885|1.2355|1.1695|1.1755|
|8192|12.314|11.990|11.2885|11.9075|11.431|10.7725|10.4665|9.904|9.892|
|16384|29.384|25.873|25.8575|27.2065|25.830|26.210|23.1525|22.9705|22.810|

Separate DPP screen widened medians2.113/12.688/29.7115,
packed2 1.410/11.9045/25.8425, packed8 1.3725/11.4285/25.7645.
DPP four-key alone negligible; eight-key improved relative to its own
earlier screen, no material reason to prefer it over simpler4 in final
screen. Keep 2/4/8 compile-time alternatives; no runtime tuning knob.
Final packed4 versus initial widened4 at16K -21.8% isolated operator time.
Not full-model TTFT. Short/early context may be noisier; actual serving
guard remains pending.

### 6.2 Exact candidate source and invariants

Nine L5 modified files, against accepted 6ca3a65d; not committed.
The recovery-only .patch beside this document matches the live diff.
The source gate, GPU/CPU/SDK/cache/reference/product/serving/protocol/UI/
acquisition/portable-release/tooling phases all passed on this assembled
dirty source, not just an earlier synthetic overlay.

- crates/zerogravity-gpu/src/hip/ordered_attention.hip:
  zg_pack_score_vectors packs one 256-element widened BF16 head vector
  to128 u32 words, one aligned uint4 per lane, pairing the original two
  32-lane halves at each of four sequential reduction terms. Certifies
  each original BF16 operand once at pack producer, sticky original fault.
  score_vector<Packed>, ordered_scores<KT,Packed> share arithmetic;
  both original four-term FMA partials and XOR16,8,4,2,1 tree, BF16
  rounding, mask and finite dot check preserved. DPP exchanges only in
  packed gfx1151 instantiation, ordinary shuffle route retained.
  Widened loads were refactored into shared vector helper (possible
  control-path timing change; check actual serving, not assumption).
- hip/ordered_attention.rs: PackScores/PackedScores (2/4/8), checked exact
  16-byte aligned compact views, original owner/status, shared raw launch
  and source identity; no new standalone resource owner or provider.
- source_attention/rows.rs: Geometry packed_score_words checked against
  actual frontier/rows; optional compact Q/K views at grouped eligibility.
  Validate all packed outputs disjoint from original input/output/scores/
  status/zero and each other before packing; two pack launches per used
  complete call, original widened consumer when absent. Existing packed
  V and score plane retained, no persistent packed KV.
- source_attention/rows/active.rs: for admitted ieee && tokens>=1024,
  divide each original maximum stripe into32 consecutive segments across
  256 lanes, combine segments in original order before existing Vec8
  finish. Finite max plus masked -inf is associative with right-biased
  equal-value selection, preserving signed-zero tie position. Original
  ordered summation, SLEEF polynomial, division, BF16 P and PV unchanged.
  The fast maximum can also affect existing native R128 attention (not
  solely packed QK). Fault contract is sticky original score
  certification; invalid output is not a publishable state.
- source_attention/rows/prepared.rs and resident_program/text_execution/prepared.rs:
  cold preparation includes pack/packed-score kernels for actual
  selected views, old prepared routes retained.
- resident_program/text_execution/layout.rs and execute.rs: two transient
  private scratch slots appended only alongside existing packed-V
  eligibility. Use actual borrowed q/k extents per complete call. At
  R256/context18432/8/2, planned added Q1,048,576B and K18,874,368B
  (19MiB combined); derive/verify real plan/admission, no actual new
  model-fit claim yet. Do not add persistent state roots.
- source_attention/rows/tests_active.rs: reuse existing complete-call
  differential, add compact Q/K to existing packed PV alternative,
  larger context and one extra long-max case. Original fault and tail
  checks preserved; no run-local packed_qk_screen in final source.

Keep mathematical identity and checked extent/alias constraints, preserve
prior variants. Assess full integration with actual cold fit/fallback,
actual model state and output; do not weaken checks to meet vLLM.

### 6.3 Exactly what is pending

- Read-only recover first: inspect both checkouts, previous owned job
  results and selected.patch equivalence. No need repeat completed13
  gate if source bytes unchanged. Do not treat previous response's
  unavailable status as loss of observed results.
- **Do the assembled real model and serving replay before further kernels.**
  L5 owns the current nine-file candidate. X2 is at the accepted runtime
  (or docs-only descendant) clean. Transfer the current L5 authored
  selected.patch, witness.patch and bench.py from tmp/zg-qk-vector
  (small source patch backup under docs if scratch unavailable).
  X2 prior malformed tool call did NOT transfer the final artifacts
  or launch the assembled build. Use a short, reviewed shell script,
  avoid enormous repeated environment/tool-call bodies.
- Apply only candidate and run-local witness on clean compatible X2,
  with git apply --check, explicit owned overlay rollback on exit.
  Build release actual zerogravity lib state witness and zerogravity-cli
  with qwen35-hip,serve,acquisition. Existing X2 build config is in §9.
  Keep candidate and current compiled binary distinct from old control
  tmp/zg-packed-pv/candidate-cli. Use retained original2B cached snapshot,
  private network, context18432,24GiB, singleton C1, R256 actual plan.
  Existing state witness patch adds native_hip_prefill_stage_screen,
  only Long in this overlay, no new permanent fixture.
- Require complete Long16386 terminal logits/all-state/next-decode digest
  equal to30a85046e8203028063963f5812f9aa8ff30732e2bc214bea267bc4c2badc8de
  (control tmp/zg-packed-pv/state.log, profile=long).
  Record actual direct time, selected region and model requirement.
  Reuse existing state test; only broaden if concrete regression.
- Run existing matched native ABBA Micro/Short/Long under same budget/
  actual context/real prompt corpus; two A and two B. Candidate bench.py
  already references accepted tmp/zg-packed-pv/candidate-cli. Expect both
  arms R256; exact IDs/usage/output/finish, actual dispatch counts and
  joined retirement. No hard-coded assumption of speed or extra
  dispatch count; ensure new dispatch accounting matches actual work.
  Do not run vLLM repeatedly for tiny iterations; refresh at meaningful
  accepted milestone using cached authorized environment.
- Confirm real cold budget/fallback behavior if added scratch changes
  eligibility (previous11800MiB selected R128; R128's native max may now
  change execution cost). Use an actual admitted bound, not a guessed
  refusal. Preserve R128 then R64 fallback and original owner.
- If real improvement and exactness, finish review and signed
  implementation checkpoint with owning plan/baseline update; reuse
  completed13 gate if bytes match. Sync via Git bundle; reverse only
  owned overlays; no push. If measured neutral/regression, retain correct
  packed-QK/maximum primitives as composable alternatives, remove losing
  selection/wiring, preserve original selected serving path, document
  actual result; don't delete reusable math.
- If numerical mismatch, isolate actual arithmetic/ownership issue with
  existing meaningful checks. Do not silently relax reference64
  reduction, masked-dot certification, signed zero, original state,
  public token semantics or physical admission. Correct safe reusable
  portions and record what remains unqualified.

The last execution failure was a malformed tool call, not a failed build,
GPU fault or model result. No background task is waiting to finish this
phase; next agent must actually perform it.

## 7. Largest remaining opportunities and experiment classifications

Finish §6 before choosing more variants. Then reattribute actual model
prefill; attention remains largest but do not assume old percentages.
At11.9s previous actual profile, reducing attention to zero alone would
not quite reach last vLLM5.443s once other work and overhead are included.
Target algorithmic large-cost wins and shared primitives, not just launch
count. Consider improvements in physical representation/producer reuse,
score/softmax/PV bandwidth, exact arithmetic scheduling, large FFN and
GDN/conv paths. Hardware matrix cores/online softmax with different order
are not automatically exact: preserve the selected numerical contract,
and require separate honest qualification for any alternative arithmetic
profile. Do not substitute approximate math simply to reach vLLM.

- Attention: original grouped KV heads, cross-query reuse, packed P,
  ordered native QK/PV, native shared SLEEF mode, packed temporal V, all
  correct tile alternatives retained. Wider PV rows/dimensions, packed P
  previously neutral/slower on tested shape; not universal rejection.
  Current packed QK and max need actual model/HTTP. Further compact
  layouts or producer packing may avoid repacking entire frontier but
  must preserve actual state owner, padding/extent/validity and cold
  pricing; do not make a second persistent KV cache casually.
- FFN and projections: compact FFN now selected >128 rows, combines
  original exclusive packed edge. Exact-reference vs stock-equivalent
  provider paths distinct. Consider native activation/table and
  projection bottlenecks based on actual stage timing; keep shared
  arithmetic and primitive reuse. Original K traversal, not just output
  shape, defines exact arithmetic. No global rocBLAS solution override.
- GDN: preserve original ordered64 chunks, packed lane scratch and
  smaller tiles. Measure actual recurring cost and scratch economics.
  Actual X2-04 direct256/768 at256MiB exact; direct512/3072 query needs
  960MiB, unexecuted; >128 factor is implementation/layout constraint.
  Do not treat either as measured loss. Host fit and wider actual
  prefill cohorts separate from singleton region capacity.
- Larger region: explicit R512/1024 actual Long exact retained, R1024
  slower, R512 marginal; avoid blindly increasing outer width. Real
  model geometry and admission matters, vLLM8192 batching is not proof
  same region size would help us. Revisit only with changed stage/shape.
- Host liveness X2-11: previous27B context4096 refusal, context2304
  fit at75GiB and actual host15GiB available. Investigate
  resource_arbiter/host_memory.rs conservative availability and
  linux/cgroup observation; possible double charge of logical reservations
  vs backing remains hypothesis, exact call site unproven. CPU-visible
  MemTotal~31GiB and X2 device96GiB are observed partitions; don't add
  GTT/swap/driver figures as free memory. Actual32K/512 software caps,
  higher source-valid64K/128K and output budgets open.
- Profiling: rocprofv3 SDK7.2.3 preloaded normal CLI SIGSEGV even
  --version, plain CLI and profiled Python version fine, explicit loader
  failed. No valid kernel trace; do not infer trace data. Existing
  bounded stream-event stage observer works without sync per operator.
  Use for major stage diagnosis; uninstrumented serving separate.
- Recovered primitive audit §5.1246 and earlier limits audit are complete
  known screens, not blanket all-history proof. Prior 24MiB/worker/workspace
  policy refusal reopened correctly. Preserve conditional retries for
  genuine new geometries/consumers/providers; not indiscriminate reruns.

## 8. Live work and all owning plans

Keep actual owning TODOs and linked specifications; this section is a map
not a replacement checklist. Read [previous complete open-work concordance](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md#d-live-owning-work--whole-queue-and-all-pending-lanes)
and [workspace history §D](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
for the complete retained lane detail. No unrelated closed/open statuses
changed by this handoff.

### 8.1 Active X2-first work

X2-01–06 core accepted as §4. X2-07 remains active: complete packed-QK
qualification, attack major remaining TTFT costs, actual 27B singleton
bandwidth/TTFT and small-model C1/C8, wider original prefill/cohort
geometry and real scratch/fit where beneficial. Then X2-08–13 (current
wording in model-execution TODO, not reordered here):

|Item|Remaining scope|
|---|---|
|X2-08|Compact greedy HIP graph replay; existing prepared/capture ownership, actual provider/stream legality, stable controls, original graph completion/fencing. Compare actual host overhead/children, not dispatch count alone.|
|X2-09|Mixed arrivals, split-wave eligibility, initial fill/refill/fairness and post-commit delivery. Prior C32 actual four full steps then smaller widths; offered vs actual. Active3 max2 vs active2 economics. Revisit eager output only with actual boundary; old CUDA trial incomplete.|
|X2-10|Genuine independently admitted transfer buffers/pages and copy/consumer streams, constrained actual workload, larger16/32/64MiB and original retirement ring. No same-stream one-page runahead resurrection as default, no forced streaming fully resident.|
|X2-11|Actual context/output eligibility, host liveness and memory backing, software32K/512 caps, small-model64K/128K where original source contract allows, actual larger model/wide fit, bounded retained observations/backpressure. Numerical oracle separate.|
|X2-12|Revisit retained row merge, narrow prefill/attention/GDN and other useful primitives on meaningful new shape/provider/consumer; audit §4.|
|X2-13|Actual source-trained MTP and target-authoritative speculation, approved cached tensors, rollback/grammar/quality/state before speed. Missing inputs deferred rather than acquire weights.|

Host-01: NVIDIA-specific eager delivery, graph replay, larger prefill/
cohorts/streams and retained CUDA variants; actual compatible approved host.
Unequal-frontier CUDA state/position mismatch must be fixed before timing.
Host-02: fully resident27B CUDA, larger models/context/cohort actual fit
cells and real high worker capacity; derive exact physical needs. Host-03:
other AMD/NVIDIA/Vulkan architectures, discrete overlap, multi-GPU and
separate-memory transport; Vulkan later in order. Inputs-01: missing
independent27B CUDA same-contract oracle, populated reference/context,
trained model/MTP/source/provider inputs; hardware alone not solution.
Conditional-01: prior measured losers/neutral selectors revisited only on
materially different hypothesis. Keep all in live owning plan. No purchase
or new model acquisition implied.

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
No need freeze a second copy of every checklist. Older complete
history/concordance files already preserve original work markers.

## 9. Source and operational navigation

### 9.1 Actual code boundaries

|Mechanism|Source paths under crates/|
|---|---|
|Semantic source plan and selected capacity|zerogravity-model-qwen35/src/plan/forward.rs, forward/geometry.rs, plan/mod.rs, source/binding/window_model/forward_source.rs; zerogravity-core/src/accelerator/program/source_program.rs.|
|Cold admission, load and health|zerogravity/src/builtins/text/qwen_source/{load,execute}.rs, load/ragged_decode_tests.rs; zerogravity-gpu/src/resident_inference/resident_text.rs (HipTextAdmission), hip/native/source_budget.rs.|
|Actual shared execution|zerogravity-gpu/src/resident_program/text_execution/{cold,layout,body,math,execute,prepared,cohort}.rs; cohort/{gdn,projections,attention}.rs.|
|Weight projection and FFN|zerogravity-gpu/src/resident_program/bf16_projection.rs, bf16_projection/{compact_ffn,projection_pair}.rs, hip/dense.rs, hip/wmma.rs, hip/wmma_staggered.hip, vendor/cubecl-hip/src/rocblas/{full_k,pair}.rs and rocblas.rs. Actual cold provider capability, ProjectionOrder::Reference64/StockEquivalent/Stock.|
|Attention and arithmetic|zerogravity-gpu/src/source_attention/rows.rs and rows/{active,grouped_values,prepared,tests_active}.rs, hip/{ordered_attention.rs,ordered_attention.hip,packed_pv.hip,ordered.hip,raw.rs}, source_arithmetic.rs, source_sleef.rs. See §6 nine-file candidate.|
|RMS/GDN/Conv/rotary|zerogravity-gpu/src/source_rms/{kernels,prepared,region}.rs, source_gdn/chunk/normalization.rs, hip/gdn.rs, gdn.hip, source_rotary/kernels.rs, resident_program/text_execution/{math,kernels}.rs.|
|Authenticated source/transfer|zerogravity-artifacts/src/{ssd_extent.rs,source_weights/tensor_window.rs}, zerogravity-gpu/src/resident_leases/resident_matrix/{layout,source,upload}.rs, upload/prefetch.rs and original prepared native actors.|
|Admission/liveness and scheduler|zerogravity-core/src/resource_arbiter/{host_memory.rs,host_memory/linux.rs}, provider.rs, zerogravity-engine/src/router/{waves,worker,dispatch,statistics,token_metrics}.rs; original root, completion, retirement and independent serving delivery.|
|Actual cohort/greedy|zerogravity-gpu/src/resident_inference/resident_text/hip_cohort.rs, resident_batch.rs, resident_batch_greedy.rs; original private members and cold preparation.|
|UX/protocol/SDK/release|Read previous desktop/service handoffs and their actual source maps. Do not create a second service/owner or repeat foundation migration.|
|Benchmark tooling|tools/serve-workloads.py, tools/serve-workloads/{README.md,engineering.md}, tools/serve-bench.py, tools/serve-compare.py, tools/serve-matrix.py, tools/serve-lifecycle.py.|
|Checks and actual qualification|AGENTS.md, scripts/check.sh, scripts/native-gpu.py and existing source/numerical/physical/state/SDK qualification tests.|

### 9.2 Existing run-local evidence and recovery navigation

Do not retain logs, binary copies, every fixture or per-run SHA as new
mandatory acceptance dependencies. Earlier complete run-local directory
maps in previous companions remain integral. Latest directories on L5/X2:

|Directory|Contents and scope|
|---|---|
|tmp/zg-prefill-costs|order.py/order.log actual solution screen, retained model and paired HTTP screen; retry27.py/recovered27.out, host refusal retry and profiler diagnosis. Historical patches against older code.|
|tmp/zg-prefill-retain|Retained exact-order primitive and exercise overlay; physical08/27 states, final gate and bundle. Not a patch for current main.|
|tmp/zg-primitive-audit|Census scripts/text, recovered primitive/combined/exercise patches, final-gate.log, actual tile and stock-equivalent logs, operator tests. Source landed332b3509.|
|tmp/zg-prefill-tails|Actual65..128 exact-order tail screening and singleton integration/qualification. Use recorded result and actual files, not old overlays.|
|tmp/zg-prefill-stages|Original stage profile and long witness overlay, actual grouped-attention predecessor control and candidate.|
|tmp/zg-cross-query|Cross-query operator screens, exact real state and matched native ABBA, retained candidate-cli; source landed444c5970.|
|tmp/zg-attention-native|Native QK/PV, softmax and tile screens/patches; final physical differential, state.log, candidate-cli, abba.log/JSON, vllm.log/vllm-reference, full gate. Source landed2132d7fe.|
|tmp/zg-prefill-cost-revisit|Prepared profile and real weight projection, wider256/512/1024 and compact-FFN patches, replay.sh/replay-wider.sh; actual profile/projection/wide logs. Initial refusal then physical completion. Historical only after6ca3a65d.|
|tmp/zg-packed-pv|Packed temporal V primitive/screen and selected.patch; physical operator comparison; actual state.log/state-test, candidate-cli, bench.py, abba.log and per-cell JSON, tight.log and per-cell JSON; final gate10/13 initially, resumed in next directory. Source landed6ca3a65d. Current accepted HTTP control.|
|tmp/zg-prefill-major|resume.log three missing workspace phases pass; X2 actual R256 profile.log, state witness and profile-only overlay. Profile result §6.1.|
|tmp/zg-qk-vector|L5 current selected.patch, witness.patch, bench.py, full gate.log all13. Earlier primitive/dpp/parallel-max and screen patches; X2 compiled operator test/dpp-test/max-test and matching operator logs. **No final assembled state-test/candidate-cli/state.log/abba.log for this candidate on X2.** Resume §6.3.|
|tmp/zg-realistic-bench|Existing selected-workloads and corpus/manifest, cached provider comparator smoke, original real workloads.|
|tmp/zg-wide-qualification and tmp/zg-wide-economics|Real original models/wide cohorts/rotary corrected state, actual C32/C64 serving/economics and larger context/host deferrals.|
|tmp/zg-pipeline-window-next, tmp/zg-prefill-integrate, tmp/zg-prefill-handoff|Selected cold transfer and original R128, exact physical/fallback and reporting fix; historical retained binaries, no reapply.|

The current candidate recovery patch is intentionally the only new
source-diff archive. If lost scratch, reconstruct witness/bench from
retained tmp/zg-packed-pv and actual current source (existing witness
patch and benchmark script require only Long selection and control/root
path changes); no production env knobs or permanent fixture duplication.

### 9.3 Practical build/run recipe

Use existing declared Nix development shell. On L5:
```sh
nix --extra-experimental-features 'nix-command flakes' develop --no-write-lock-file .#default -c bash -e -c '
 export CARGO_BUILD_JOBS=8 RAYON_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
 bwrap --unshare-net --bind / / --dev-bind /dev /dev -- \
 python3 -B scripts/native-gpu.py --require-private-network -- bash scripts/check.sh
'
```
All13 phases on current candidate already pass if identical bytes; use
affected gates only for concrete fixes, full assembled gate for final
changed implementation. Never weaken mandatory private isolation.

X2 release build used the existing trusted Nix vendor-cargo configuration
tmp/zg-resident-upload-next/cargo.toml, --locked --offline in the prepared
environment, CARGO_BUILD_JOBS=4, CARGO_PROFILE_RELEASE_LTO=false,
CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16, RAYON_NUM_THREADS=4,
PYTHONDONTWRITEBYTECODE=1. Normal dependency acquisition allowed if missing
before isolation, not new weights. Inside existing nix develop:
```sh
bwrap --unshare-net --bind / / --dev-bind /dev /dev -- \
 python3 -B scripts/native-gpu.py --require-private-network -- \
 cargo --config "$PWD/tmp/zg-resident-upload-next/cargo.toml" test \
 --locked --offline --release -p zerogravity \
 --features qwen35-hip,serve,acquisition --lib --no-run --message-format=json
bwrap --unshare-net --bind / / --dev-bind /dev /dev -- \
 python3 -B scripts/native-gpu.py --require-private-network -- \
 cargo --config "$PWD/tmp/zg-resident-upload-next/cargo.toml" build \
 --locked --offline --release -p zerogravity-cli \
 --features qwen35-hip,serve,acquisition --bin zerogravity
```
Copy the test executable from cargo JSON and CLI to the owned run-local
directory. Do not patch canonical target binaries or Nix store. Existing
X2 launch recipe used absolute patchelf (not necessarily on PATH), verified
glibc interpreter/rpath and actual ROCm runtime/library paths; reuse
tmp/zg-prefill-major/replay.sh and the successful previous
tmp/zg-packed-pv execution environment. Discover/revalidate the actual
paths rather than embed huge repeated shell bodies. For isolated operator
test build, -p zerogravity-gpu --no-default-features
--features hip-source,qwen-source-qualification --lib --no-run --release.
Native operator test env ZG_SOURCE_ATTENTION_GFX1151=1 as before.

Retained actual X2 store paths at this checkpoint (execution environment,
not new dependency pins):
```text
python: /nix/store/bya4ansy58az5133kryqp2cvrxbnz8qy-python3-3.14.10/bin
patchelf: /nix/store/61x24n3w879ayzpcjzijqsg1pc2lvavy-patchelf-0.15.2/bin/patchelf
glibc: /nix/store/r3hvhzl5fxhrgn0rfy5g7rda17702pj4-glibc-2.44-57/lib
gcc: /nix/store/myhwfdgqm39yms5clinafii9i1nmq43h-gcc-16.2.0-lib/lib
ROCM_PATH: /nix/store/ysfm5bd7p888jvb4r7gcgxmzw0ygzx6d-clr-7.2.4
HIP_DEVICE_LIB_PATH: /nix/store/88kx5qqxp64kxpkx4mss6fghxj8584cj-rocm-device-libs-22.0.0-rocm/amdgcn/bitcode
rocBLAS: /nix/store/07yql20vr68m903z1dpsvbc98ps1bfj8-rocblas-7.2.4/lib
ROCm runtime: /nix/store/8fb1pcwzhwdnjx7gi0fmg52dzr9f5pj0-rocm-runtime-7.2.4/lib
```
Use HIP_PATH/ROCM_HOME=ROCM_PATH, PATH ROCM/bin + python, LD_LIBRARY_PATH
rocBLAS:ROCM/lib:runtime:gcc:/run/opengl-driver/lib, unset
ZEROGRAVITY_RUNTIME_MANIFEST for this existing run-local explicit setup,
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0. Verify paths on host first.

Original approved cached snapshot digests (source identities, not model
whitelist):
- 0.8B d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c
- 2B 88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52
- 27B 98cea13c169310196c4d8a113765f8fe58ab7a7961f0d1be69212c70dba8015e

Actual cache root HOME/.cache/abird/zerogravity/models (respect configured
XDG root). For existing run-local Long witness export ZG_QWEN_CACHE_ROOT,
ZG_QWEN_SOURCE_SNAPSHOT=original2B, ZG_RTC_TEST_WORKER=new candidate CLI,
ZG_REAL_REGION_WORKLOADS="$PWD/tmp/zg-realistic-bench/selected-workloads".
Run state-test native_hip_prefill_stage_screen --ignored --nocapture
--test-threads=1 under bwrap/private harness; compare profile=long digest
from actual accepted state.log. Remove temporary profiling/witness from
production; no new runtime test knob.

Existing L5-authored benchmark script tmp/zg-qk-vector/bench.py compares
new candidate-cli and tmp/zg-packed-pv/candidate-cli. Use same private
harness and ZG_SCREEN_PREFIX=packed-qk-abba, actual
A:2b:1:24576:18432:256 B:2b:1:24576:18432:256
B:2b:1:24576:18432:256 A:2b:1:24576:18432:256,
after reviewing script argument schema and idle device. Do not use older
R128 arm settings. Prior script uses Micro/Short/Long, existing corpus,
complete wire IDs and joined lifecycle. Check all12 requests, exit0 and
retirement each arm, actual inventory/dispatches, median TTFT/rate, model
requirements. Use same corpus and cached reference for vLLM milestone;
no concurrent provider or public network listener.

Check actual GPU busy/VRAM and KFD proc before/after each owned run,
allow natural retirement (bounded poll), no process kill on another owner.
Only cancel/ack known owned connector jobs; no unsupervised ongoing tasks.

### 9.4 Closeout

For accepted implementation, verify original candidate/owned diff,
actual outcomes, update CURRENT_BASELINE and owning TODO (not a parallel
evidence system). Sign exact owned logical source/docs/test paths. Verify
signature cryptographic result and report missing principal trust honestly.
Use a Git bundle from execution host's actual ancestor to main, verify
bundle, fetch and merge --ff-only. Do not push. Preserve dirty AGENTS.md
and root README. Check both actual HEADs, staged state, device idle,
and terminal owned jobs. For unqualified candidate, retain useful source
and accurately distinguish operator correctness vs model/HTTP acceptance.

**Next agent: start with §6.3, not another history recap or micro-kernel
search. Complete the missing assembled benchmark and then choose the
next major measured cost.**
