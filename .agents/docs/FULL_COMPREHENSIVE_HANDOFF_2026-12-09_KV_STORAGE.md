# ZeroGravity — comprehensive handoff through compact KV storage and certified zero suffixes

**9 December 2026 (Singapore). Source-authoring host L5. Accepted runtime
`35c8d9d6d923a07f9ee77ce5eda8d15c6080fed6`.**

[Copyable takeover prompt](NEXT_AGENT_2026-12-09_KV_STORAGE.md) ·
[Complete new history and preserved-record concordance](ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md) ·
[Current measured baseline](CURRENT_BASELINE.md) ·
[Live X2-first queue](../plans/model-execution/TODO.md#8-dec--host-prioritized-performance-revisit-queue) ·
[Previous comprehensive packed-attention handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md).

This is the beginning-to-current continuity entrypoint requested by the user.
It joins the complete surviving original architecture, decisions, implementation
and experimental history, current state, and all owning open work. It does
not replace the live TODOs, authorize new capabilities, or impose a second
acceptance/evidence protocol. The earlier full handoffs and history companions
are integral. The new companion preserves the detailed post-6ca3a65d record,
including the negative/incomplete screens and exact qualifications. Follow the
reading map, rather than using only a summary of the latest optimization.

## 0. Verified starting state and operating contract

### 0.1 Recovered final checkpoint

Both existing main checkouts are at accepted signed runtime `35c8d9d6`
before this documentation-only handoff (1,267 reachable commits). The last
interrupted execution actually completed: the live source was initially dirty
during the previous checkpoint's closeout, then the signed commit and bundle
sync completed. X2 main is clean; L5 has only its unrelated pre-existing
unstaged AGENTS.md Nix store-hygiene addition. No current uncommitted runtime
candidate, no pending physical qualification job. Verify actual state again on
takeover, including any legitimate descendant. Do not revert or reapply old
overlays. Preserve the root README, other work, artifacts and caches.

Revalidation checked that the committed source diff d7c78192..35c8d9d6
matches tmp/zg-kv-zero-suffix/final.patch exactly, final source/GPU gates
passed, all retained state/ragged/Long-to-Short/27B tests completed, and
the raw serving data independently recomputed matches CURRENT_BASELINE.
All88 measured requests exact complete IDs, prompt/output hashes, token usage
and finish, no errors/refusals; 24 singleton and64 actual C8. Six singleton
plus four wide serving processes retired. The 27B final actual full-state
witness has no new HTTP speed result. No need to rerun these completed
tests merely because the response stopped. Full workspace gate not rerun
for this final change; no fresh vLLM, higher-width or new tight-capacity claim.
X2 VRAM250830848B, busy0 and empty KFD owner set at recovery, not an enduring
availability guarantee. The signed source checkpoint is synchronized via
the existing accepted.bundle. Cryptographic signature is good; local signer
principal verification still lacks allowed_signers. No trust changes.
The current handoff may have a later documentation HEAD; runtime is unchanged.

The previous packed-QK recovery at45f7933e is also closed: selected3d783c0f
actual state and native serving passed. Its tracked source patch is historical,
not an uncommitted candidate to apply. All intermediate changes are recorded
in §5 and the companion. The original 6ca3a65d all13-gate result is recovered;
the last complete workspace gate was on the broad compound recovery (before
the final scoped selector narrowing); later scoped source/GPU and physical
checks retain their recorded exact scope.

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
the prior phase needs no further execution. No reset, clean, stash,
new branch/worktree, or network/trust changes.

## 1. Required reading order and complete retained record

1. AGENTS.md, [plan rulebook](../plans/README.md), [live plan queue](../plans/TODO.md),
   [full implementation plan](../plans/FULL_IMPLEMENTATION_PLAN.md).
2. This handoff in full (§§0–9). Read the
   [new detailed history companion](ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md)
   §§A–E in full, including the complete new recorded results, chronological
   ledger, all pending scopes, and inventory. Use its explicit supersession
   notes; prior chronological records do not become current commands.
3. [Current baseline](CURRENT_BASELINE.md), all recent 9 Dec sections beginning
   with certified zero suffix through selected packed QK and wider exact
   prefill; relevant earlier sections for the consumer being changed.
   [Owning model-execution TODO](../plans/model-execution/TODO.md), especially
   X2-07–13, deferred rows and the linked specifications.
   [Current parity architecture](ROCM_PARITY_ARCHITECTURE_2026-12-09.md) and
   [compounding review](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md) in full.
4. Read [packed-attention predecessor](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md)
   §§0–9, then the [admitted-prefill handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md)
   §§0–9 and [earlier full history](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md)
   §§A–F. They contain the complete original chronology and source/specification
   map through ed7d4854/6ca3a65d, and exact earlier rejected alternatives,
   decisions and limits. Their interrupted-phase instructions are superseded.
5. Follow the complete historical chain and original design/decision maps
   in §3 here and the previous companion §A/F. Read every required earlier
   handoff/history pair, original master plan, original decision register,
   design specifications, research/prior-art and owning plan archives.
   The records are integral, not alternative summaries. Chunk long files
   by sections/line ranges; maintain a reading checklist; do not silently
   skip truncated content. For context-limited implementation, establish
   current core first, then expand exact historical records before editing
   that area. Prior archives are not current acceptance commands.
6. Read [8 Dec limit/refusal audit](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md),
   [exact-reference prefill screen](ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md),
   [weight-projection history](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md),
   [prefill/submission history](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md),
   [cold-load history](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md),
   [workspace history](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md).
   Live source, actual execution, latest user decisions and owning TODOs
   outrank every dated snapshot.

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
|1253–1267|35c8d9d6|§5 below and [complete post-packed history](ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md) §§A–B|

Exact source and recorded decisions are retrievable without a checkout
change: git show <commit>, git log --reverse, git diff <base> <end>.
All older tracked records remain; the complete inventory in previous
companion §F covers .agents/docs, .agents/plans, .agents/prior-art,
.agents/research and original public engineering/specification documents.
At 6ca3a65d there are 207 tracked files in those four .agents surfaces.
The post-ed7d delta adds the admitted-prefill and packed-attention packs,
exact-reference screen, and original decision register; later commits
add parity and compounding records and update the same owning plans.
See the new companion for the current interval and complete inventory. Do not treat generated inventory count as an acceptance gate.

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
|9 Dec through35c8d9d6|Recovered packed QK/max; native packed FFN and GDN; parity attribution and scoped compound gains; medium/six-head attention; canonical BF16 KV and certified zero tails. §5 and the new history companion retain every intervening step.|

Older NEXT_AGENT prompts, former candidate patches, CURRENT_HANDOFF and
historical checkout labels are not current recovery instructions. Keep them
for context; never reapply historical code simply because a dated snapshot
mentions it. The new copyable prompt is the only current takeover prompt.

## 4. Current accepted product and baseline

### 4.1 Independent product lanes

| Product/lane | Actual qualified scope and limits |
|---|---|
| Original Qwen3.5 0.8B/2B | CPU GGUF and original BF16 HIP/CUDA on their qualified devices/contexts. Native HIP V2 original singleton R128 with cold R64 fallback, original2B long-context R256 conditional as below; canonical compact BF16 KV and certified zero-tail reuse on the qualified geometry. Explicit C16/32/64 independent decode physical checks exact; Auto<=8.|
| Original27B | HIP BF16 resident and exact wider singleton R128; compact BF16 KV and six-head attention selected, actual explicit C16/32/64 at earlier context512/85–86GiB scopes. Larger context/fit and throughput open. CUDA independent same-contract populated-state oracle remains open; do not infer from HIP.|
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

### 4.4 Latest native measurements and actual comparator scope

Historical original2B C1 Long TTFT progression (each candidate has its own
local matched control, not one giant ABBA). Full exact records in companion
§B and the earlier handoffs.

|Runtime|Selected work|Measured Long TTFT|
|---|---|---:|
|earlier R64|original reference|50.978s|
|f76bc980|admitted R128|44.867s|
|79160539|grouped shared K/V|30.274s|
|444c5970|cross-query reuse|28.003s|
|2132d7fe|ordered native attention|15.489s|
|6ca3a65d|R256 + compact FFN + packed V|11.947s|
|3d783c0f|packed QK + parallel maximum|10.511556s|
|9c04bcfe|native SiLU table and packed FFN|8.258171s|
|57e4315f|wave uniform + temporal P|7.543426s|
|5c24b894|paired inverse/native GDN|7.230382s|
|bce5456d|compound exact schedules + projections|7.027043s|
|9df3402c|medium/R128 fast attention reach|6.895840s|
|d7c78192|compact canonical BF16 KV|6.798417s|
|35c8d9d6|certified zero suffix|6.592696s|

Latest zero-suffix native A/B at context18432/24GiB, original 2B R256
(two observations/arm), original0.8B R128 (one/arm), same source,
tokenizer, greedy natural EOS, actual output and independently retired
provider lifecycle. All24 C1 timed requests exact. Numbers are TTFT
seconds and effective output tok/s including prefill.

|Model/profile|Control TTFT → selected|Control rate → selected|
|---|---:|---:|
|2B Micro|.035691 → .034293|39.95775 → 42.8527|
|2B Short|.045079 → .044473|41.15635 → 43.93925|
|2B Everyday|.218534 → .213079|33.44265 → 36.211|
|2B Long|6.637236 → 6.592696|8.56225 → 8.6456|
|0.8B Micro|.024426 → .022721|54.579 → 60.4033|
|0.8B Short|.031459 → .029393|56.7728 → 62.133|
|0.8B Everyday|.212004 → .199389|45.5927 → 50.8542|
|0.8B Long|6.557370 → 6.411322|11.5795 → 11.7457|

C8 actual2B/context18432/24GiB (not context512), one wave/profile/arm
ABBA, all64 exact; Micro pooled184.702→222.637 (+20.54%),
p95 TTFT97.387→96.463ms; Short127.441→151.152 (+18.61%),
p95 TTFT541.092→496.504ms. Same dispatches3426/54679 and actual
cohort widths, both B faster than both A. No claim of higher-width win.

Last fresh three-model optimized vLLM observations (87acc0c9,
runtime5c24b894, pinned0.33.0, original BF16 and same real raw prompts).
Actual paired cells36/105, 85 completed observations and924 requests;
no full matrix completion requirement, per user direction.

|Model|Micro TTFT|Short TTFT|Everyday TTFT|Standard TTFT|Long TTFT|
|---|---:|---:|---:|---:|---:|
|0.8B|31.636ms|32.537ms|.089684s|.249763s|4.337919s|
|2B|37.458ms|39.944ms|.150225s|.371530s|5.291991s|
|27B|.30019s|.34900s|1.95310s|4.24032s|unmeasured|

2B latest Long native6.593s is ~1.25x the older5.292s comparator;
0.8B6.411s is ~1.48x the older4.338s comparator. These are historical
reference ratios, not a fresh matched parity experiment or output
equivalence proof. Different warmup/configuration and natural output
lengths matter. The latest 27B serving comparison remains the six-head
A/B: Everyday4.124→3.326s; Standard10.166→6.846s (one each, original
BF16, context2560/75GiB); direct compact KV/zero-suffix state after that
is exact but no new 27B serving claim. Broad matrix incomplete cells,
including27B Short C16 deadline, are explicitly unmeasured, not fit losses.

Current physical model charges at actual selected capacity (exclude
separate context reservation, retain existing budget semantics):

|Model/context|Before canonical BF16 KV|Current model required bytes|Saved|
|---|---:|---:|---:|
|0.8B/18432|5768792756|4825074356|900MiB|
|2B/18432|8143633076|7199914676|900MiB|
|27B/2560|58697568948|58015994548|650MiB|

Small-model per-root473628672→247136256B; 4-root reserve -864MiB.
27B root494403584→326631424B, reserve -640MiB. The remaining savings
come from removing redundant history scratch. Zero-suffix optimization
does not add a new allocation or change admitted bytes. Host upper
charges reduced by compact state; current exact amounts and unchanged
weight/context fields are in companion §B. No generalized new capacity
fit or permission to assume reserved device bytes are available.

## 5. Every subsequent committed step and decision

All 15 commits in 6ca3a65d..35c8d9d6 are accounted for here, with exact
full details in [companion §B](ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md#b-complete-new-measured-and-decision-record).
Previous history through 6ca3a65d remains in the previous handoff §5.
These rows include documentation checkpoints; never confuse a screen or
documentation-only landing with selected runtime.

|Ordinal / checkpoint|Actual landing and remaining distinction|
|---|---|
|1253 — 45f7933e|Previous comprehensive packed-attention handoff, original decision register and recovery patch. Superseded as current entrypoint; preserve historical bytes.|
|1254 — 3d783c0f|Recovered exact packed QK4 and parallel ordered max; complete model state, exact ABBA12 and R128 tight fallback; Long11.907→10.512s, +19MiB scratch. Original fault/rounding/order retained.|
|1255 — d20c5c8f|Real post-QK stage profile: attention4.437s, FFN2.133, GDN1.647; FFN activation1.157s. Exact compiler-visible QK/PV small schedules screened, no selection at that time; retained.|
|1256 — 9c04bcfe|Device-generated exact 256KiB SiLU table avoids host quota refusal; native BF16 multiply, original rounding and status. Long10.480→8.258s, +14.25% effective rate; exact model/ABBA/tight fallback.|
|1257 — 57e4315f|Shared wave-uniform addressing and widened temporal probability tiles; exact original arithmetic, Long8.247→7.543s; keep certified FMA, packed P and wider PV alternatives with measured costs, no forced selection.|
|1258 — 5c24b894|Shared paired inverse application to two disjoint RHS, original TRTRI; native source SLEEF coefficients/decay/Gram. Long7.548→7.230s, 4626 fewer dispatches; exact witness/ABBA/tight fallback.|
|1259 — 87acc0c9|Fresh three-model partial benchmark against optimized vLLM, 85 observations/924 requests. Historical vLLM identity checks and explicit incomplete cells; user stopped broad matrix. No new runtime.|
|1260 — 72df16e7|Physical native/vLLM attribution, actual C32/C64 fragmentation and scheduler candidate. Medium attention and device scaling gaps, revised architecture; fixed initial fill originally withheld.|
|1261 — c97864be|User accepts measured bounded idle-fill trade-off and compounding policy. quiet2ms/limit24ms; no wait on live decode/sequential path. All13 checks; 1201 same observed history controls exact, 43 unmatched; additional27B146 exact.|
|1262 — bce5456d|Recover exact QK/PV compiler schedules, narrow two-activation-tile prefill, paired compact placement. Long7.347→7.027s, 1152 fewer commands; 0.8B dispatch reduction. Tight R128 loss handled by scoped selector. Old gate/up, two-pass RMS and portable bounded Gram now slower; retain reusable primitives.|
|1263 — 44199196|Once-per-invocation rotary, existing admitted scratch; 27B native M48/1024 K5120 N1..64 exact, instead of old stock pointer array. 27B C32 +0.94% rate, 2B C8 -1.79% retained architecture trade-off. Large27B FFN pairing isolated ~6% opportunity remains.|
|1264 — 9df3402c|Generalize existing 8Q/2KV packed attention to actual medium frontiers/R128, optional capacity-aware scratch, old widened fallback. 2B Everyday.330→.224s; 0.8B Long10.870→7.188s; exact state/40 C1/32 C8. Tight fallback final10.497s.|
|1265 — 7c3aa372|Six-head native QK/PV template for actual24Q/4KV 27B; original folds and rounding, optional scratch. All three full-state witnesses exact; Standard serving10.166→6.846s, +5.4% effective rate, one matched pair.|
|1266 — d7c78192|Canonical compact BF16 KV physical roots, direct K/V consumption, query-only optional packing. No second cache; same logical readback/ownership. Ten actual witnesses, ragged/withheld,24 exact timed requests. Savings900/900/650MiB; native Long6.798/6.595s for2B/0.8B.|
|1267 — 35c8d9d6|Reuse completion-certified physical zero suffix on whole pooled private root backing, bounded compact append. No capacity-wide tail rewrite when already zero; active prefix copies remain. Final state/reuse/27B tests and gates, 88 exact serving requests. Latest accepted runtime.|

All details of decisions, attempted/selected variants, fault cases, actual
fit, controls, output lengths, numerical equivalence, measured losses and
unqualified scopes are retained in CURRENT_BASELINE and companion §B.
The source diff/commit ledger is the implementation record; do not reconstruct
new tests or old selectors merely to produce a new evidence file. User's
current directive overrides earlier "gain too small" acceptance reasoning.
Read [compounding review](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md) for
the full scoped recovery inventory and actual superseded/negative cases.

## 6. Next implementation: direct compact paged KV, then remaining hot costs

### 6.1 Current state and why the immediate next step is not already done

The new canonical compact KV roots store logical BF16 as 16-bit words,
token-major within K/V, read directly by selected native attention. The
backing certificate records a known-zero physical suffix, separate from
the root/lease/publication identity. Whole pooled backing only, consumed
by original exclusive Write before enqueue; exact Ready output may renew
after successful completed/validated private work. Unknown/failure/abandoned
write does not renew; first full clear can certify all zero. Each compact
member writes the max of actual next frontier and prior dirty extent;
other numeric/geometry paths remain F32. This avoids many tail writes, not
copying/validating the active prefix. Do not use the suffix as a read permit,
initialized flag, or permission to mutate a committed ancestor.

The repository already contains paged-state ownership and private append
mechanics: inspect resident_inference/paged_state.rs, state_pool.rs,
resident_inference.rs and resident_program.rs. CUDA's existing contiguous
gather/staging/scatter bridge is functional but not a direct HIP fast path.
Do not simply turn that bridge on to label HIP "paged" or allocate another
canonical shadow cache. The next change should let actual native compact
append/attention consume the retained immutable pages directly.

### 6.2 Recommended coherent implementation slice (not a pre-approved new design)

Read the actual shared page ownership, eligibility and state transactions
before choosing the lowering. Reuse existing page/lease/transaction owners;
separate model-neutral physical representation and model-specific original
arithmetic. Explicit current physical layout, logical causal frontier,
source/model/numerical identity and existing resource/ownership authority.
Price actual private pages, metadata/access bindings and transient buffers
at cold fit, before submission. Preserve existing compatible contiguous
fallback. Do not assume old page sizes or CUDA gather ABI are optimal.

- Reuse immutable complete prefix pages and original actual partial-page COW;
  create only the private changed tail and required new pages. Preserve
  exact per-member logical extent and canonical inactive values. State
  vectors (GDN, convolution, position) stay in original complete StateRoot
  publication; KV and other domains commit together. Root/prefix/fork/restore
  observers may hold old pages; retain every actual lease and independent
  lifetime until completed/retired, including cancelled/withheld work.
- Direct compact attention reads only admitted visible prefix/page views plus
  private append, with stable valid page-to-token mapping. Preserve original
  QK FMA partials/tree, masked score/overflow faults, right-biased max, Vec8
  sum and SLEEF schedule, original BF16 probability/output boundaries and
  four temporal PV stripe folds. No online softmax reassociation, silent
  approximate math or unqualified cross-page reduction order. Handle
  frontier/tails and ragged members without fabricating extra sessions.
- Keep hot addressing simple and reusable (static kernels/borrowed layouts
  where clean); no new universal abstraction layer, cache or graph engine.
  If bounded page-table/metadata costs outweigh the benefit, measure the
  actual primitive and retain it for the appropriate scope. A narrow
  compatible page-aware path can land before more complicated cases.
- First use existing physical/operator differential and actual full-state
  /logit/next-decode replay, including withheld work, original zero/tail
  checks and same-pool long-to-short. Check page boundary/partial COW and
  actual charged bytes/liveness where changed. Reuse existing native
  cancellation/restore/fork tests rather than adding permanent fixtures
  for each helper. Must demonstrate that active prefix staging/copies
  actually disappear, not merely move or become unaccounted device traffic.
- Rapid service feedback: Micro/Short, actual C1/C8; measure a representative
  Everyday or Long if prefill/context changed. Compare current accepted
  35c8d9d6 control (tmp/zg-kv-zero-suffix/candidate-cli where available).
  Use actual long-configured and short-configured regimes distinctly.
  Relevant exact output/usage/finish, actual cohort widths, provider
  retirement and physical fit. Reuse original state oracle and existing
  benchmark runners. Only repeat completed tests if relevant bytes or
  geometry changed. User explicitly prefers fast feedback and no
  overengineered evidence pinning.

### 6.3 Remaining performance direction after that slice

Reattribute current real stage costs after material change; old stage
percentages are not current. Prior physical traces show attention still
dominant on Long, medium geometry now much faster, native C8 GPU work
competitive but C32 device work and dispatches scale poorly. Focus on
meaningful residuals: exact tiled/page-aware QK/softmax/PV and elimination
of needless materialization; independently batched GDN chunk preparation
while exact recurrent carry remains sequential; wider projection and compact
vocabulary reduction; shape-stable scheduling/refill. Target both TTFT and
aggregate throughput, not launch count alone. Keep current native ordered
numerical profile; any alternative numerical contract is a separate
explicitly qualified and user-approved scope.

## 7. Largest remaining opportunities and classification rules

The [physical attribution and architecture](ROCM_PARITY_ARCHITECTURE_2026-12-09.md)
is the priority reset, not a mandate to repeat initial screens. The
[compounding review](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md)
records small positive candidates, already recovered/superseded paths
and real losses. Current source and §5 supersede its early rejection of
bounded ingress fill. Key remaining opportunities:

- Direct page-aware compact KV and exact tiled attention (§6); widen actual
  supported geometries and fit, not model names. Current 8Q/2KV and24Q/4KV
  qualify their measured scopes; broader model/context cohorts remain open.
- Independently batch GDN preparation across chunks/sessions, preserve
  exact ordered64 recurrence, original provider arithmetic. Existing
  supplied-factor pair and IEEE normal-domain path selected. Wider
  direct512/3072 solve query needs960MiB and was not executed; >128 panel
  layout constraint is not a hardware/performance loss. Price actual fit.
- Wide projection/greedy head: shape-general primitives, compact producer
  vocabulary argmax/top-k while preserving complete logits on demand.
  Large27B stock FFN pair at N32/64 has ~6% isolated signal, but recheck
  native wider cyclic projection and true flight-guard economics. Other
  small stock pair, 0.8B FFN pair, old gate/up, RMS and bounded Gram have
  been overtaken or lost at measured scope. Do not stack measured losers.
- Arbitrary ready widths and mixed-phase refill, shape-invariant numerical
  oracle before new partition/reassociation. Existing idle fill is selected,
  not pending. Pre-existing shape-dependent output variation is separate
  from same-history correctness (43 unmatched in fill reanalysis, 13
  unmatched in later compound wide reanalysis). Do not claim universal
  cross-shape equivalence. Existing C32/C64 fragmentation and fully
  populated device gap motivate work, not fixed waits on live decode.
- Graph replay and true independent copy/compute streams, host liveness,
  actual context/output fit, retained page/state owners and backpressure
  remain open. R512/R1024 whole regions not automatically faster. Software
  caps and policy refusal are not measured losses; expand within approved
  bounded actual fit. No blind broad benchmark matrix, no new weights.
- Earlier recorded candidate histories (COW/page transport, native/portable
  provider alternates, exact-reference stock schedules, packed P,
  certified arithmetic, conditional CUDA mechanisms) remain available.
  Reopen for changed measured geometry/consumer or low-cost positive reuse,
  not an indiscriminate repeated losing screen. Separate missing input,
  fit refusal, timeout, correctness failure, and measured slower.
- Fresh targeted vLLM comparator when it informs milestone decisions.
  Last broad matrix is incomplete by user's choice. Kernel traces at C1
  and C8/16/32 in parity doc are real scoped diagnostics; no universal
  inference about vLLM, no exact cross-provider state requirement.
  CUDA27B same-contract numerical mismatch independent of ROCm.

## 8. Live work and all owning plans

### 8.1 Active X2-first work

X2-01–06 core foundations completed on their recorded qualified scopes.
X2-07 active, not complete: begin direct compact paged-state consumption,
then §6–7. Live [model-execution TODO](../plans/model-execution/TODO.md)
contains the extensive actual history and current queue, including all
remaining conditional and host/input-dependent rows. It outranks this
summary. No automatic promotion to X2-08 just because one X2-07 slice landed.

|Item|Remaining scope|
|---|---|
|X2-07|Direct compact page append/read, exact tiled attention, independent GDN preparation, wide projection/actual prefill geometry, current attribution and serving wins.|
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
§D enumerates all surviving records and owning queues.

## 9. Source and operational navigation

### 9.1 Actual code boundaries

|Mechanism|Source paths under crates/|
|---|---|
|Semantic source plan and selected capacity|zerogravity-model-qwen35/src/plan/forward.rs, forward/geometry.rs, plan/mod.rs, source/binding/window_model/forward_source.rs; zerogravity-core/src/accelerator/program/source_program.rs.|
|Cold admission, load and health|zerogravity/src/builtins/text/qwen_source/{load,execute}.rs, load/ragged_decode_tests.rs; zerogravity-gpu/src/resident_inference/resident_text.rs (HipTextAdmission), hip/native/source_budget.rs.|
|Actual shared execution|zerogravity-gpu/src/resident_program/text_execution/{cold,layout,body,math,execute,prepared,cohort}.rs; cohort/{gdn,projections,attention}.rs.|
|Weight projection and FFN|zerogravity-gpu/src/resident_program/bf16_projection.rs, bf16_projection/{compact_ffn,projection_pair}.rs, hip/dense.rs, hip/wmma.rs, hip/wmma_staggered.hip, vendor/cubecl-hip/src/rocblas/{full_k,pair}.rs and rocblas.rs. Actual cold provider capability, ProjectionOrder::Reference64/StockEquivalent/Stock.|
|Attention and arithmetic|zerogravity-gpu/src/source_attention/rows.rs and rows/{active,grouped_values,prepared,tests_active}.rs, hip/{ordered_attention.rs,ordered_attention.hip,packed_pv.hip,ordered.hip,raw.rs}, source_arithmetic.rs, source_sleef.rs. Canonical compact K/V, optional query packing, direct grouped consumers; use the current source.|
|RMS/GDN/Conv/rotary|zerogravity-gpu/src/source_rms/{kernels,prepared,region}.rs, source_gdn/chunk/{execution,prepared,normalization}.rs, source_gdn/chunk.rs, hip/small_dense.{rs,hip}, hip/gdn.rs, gdn.hip, source_rotary/kernels.rs, resident_program/text_execution/{math,kernels}.rs.|
|Authenticated source/transfer|zerogravity-artifacts/src/{ssd_extent.rs,source_weights/tensor_window.rs}, zerogravity-gpu/src/resident_leases/resident_matrix/{layout,source,upload}.rs, upload/prefetch.rs and original prepared native actors.|
|Admission/liveness and scheduler|zerogravity-core/src/resource_arbiter/{host_memory.rs,host_memory/linux.rs}, provider.rs, zerogravity-engine/src/router/{waves,worker,dispatch,statistics,token_metrics}.rs; original root, completion, retirement and independent serving delivery.|
|State and backing ownership|zerogravity-gpu/src/resident_inference/{state_pool,paged_state}.rs, resident_inference.rs, resident_leases.rs, resident_leases/backing_pool.rs, resident_program.rs and source_bindings.rs. Existing typed plane layout, original leases, Ready certificate, immutable pages/private COW; new zero-suffix proof is physical, not logical authority.|
|Actual cohort/greedy|zerogravity-gpu/src/resident_inference/resident_text/hip_cohort.rs, resident_batch.rs, resident_batch_greedy.rs; original private members and cold preparation.|
|UX/protocol/SDK/release|Read previous desktop/service handoffs and their actual source maps. Do not create a second service/owner or repeat foundation migration.|
|Benchmark tooling|tools/serve-workloads.py, tools/serve-workloads/{README.md,engineering.md}, tools/serve-bench.py, tools/serve-compare.py, tools/serve-matrix.py, tools/serve-lifecycle.py.|
|Checks and actual qualification|AGENTS.md, scripts/check.sh, scripts/native-gpu.py and existing source/numerical/physical/state/SDK qualification tests.|

### 9.2 Run-local artifact navigation (not tracked acceptance fixtures)

Prior handoff §9.2 preserves all earlier diagnostic directories. The
new companion records detailed results; this table points to actual
retained scratch for convenient feedback. Do not reapply obsolete
patches or require preservation of every log/binary.

|Path under tmp/ (L5 authored; X2 actual results)|Purpose|
|---|---|
|zg-qk-vector, zg-pv-schedule, zg-qk-schedule, zg-ffn-stages|Recovered packed QK, stage and arithmetic schedules, actual Long witness/ABBA/tight and profile.|
|zg-ffn-native|Exact device SiLU/native packed FFN, full model and serving.|
|zg-pv-certified, zg-pv-temporal, zg-attention-uniform, zg-attention-temporal-selected|Exact isolated variants and selected wave-uniform/temporal attention.|
|zg-gdn-substages, zg-paired-solve, zg-gdn-native|GDN attribution, paired inverse operator screen, state/ABBA/fallback.|
|zg-fresh-matrix-20261209|Partial fresh native/vLLM matrix, actual JSONL/per-cell receipts and earlier references.|
|zg-parity-localize|Actual physical native/vLLM traces, original scheduler fill ABBA and historical source overlays.|
|zg-compound-gains, zg-compound-recover, zg-compound-head|Accepted fill, compounded exact schedule/placement/projection/rotary and 27B pair recovery, raw state and serving.|
|zg-medium-attention, zg-six-head-attention|Exact medium/optional scratch and six-head operator/model/serving results.|
|zg-compact-kv|Canonical compact state/direct attention, existing physical/actual state, ragged and A/B results.|
|zg-kv-zero-suffix|Latest final.patch, final-witness.patch, final-replay.sh, final-gate.log (L5); state-B-2b/08.log, state-reuse.log, state-final-27b.log, ragged logs, abba/ab-08/wide.log and per-request JSON (X2); candidate-cli, accepted.bundle. Latest accepted control.|
|zg-realistic-bench/selected-workloads, zg-wide-qualification, zg-wide-economics|Original real corpus/manifest, wide/27B existing tests and historical fit/serving data.|

### 9.3 Practical execution

Use the declared repository Nix dev shell and existing
scripts/native-gpu.py --require-private-network inside bwrap --unshare-net
--bind / / --dev-bind /dev /dev. L5 checks/authored source only; physical
ROCm X2, NVIDIA A1. Normal declared dependency acquisition separate from
isolated execution. Read actual AGENTS.md (including Nix store-hygiene);
no host policy or trust changes. Existing run-local replay.sh files contain
working Nix runtime/interpreter paths for the current X2 closure; verify
actual paths, not new pins. Reuse tmp/zg-kv-zero-suffix/final-replay.sh and
bench-replay.sh as examples, not run unchanged (they target historical
ancestor/overlay). Accepted source is already committed, so no overlay
required to build it. Author new run-local diagnostics only on L5.
Use cargo --locked with existing prepared vendor config when available;
offline prepared testing does not forbid authorized dependency acquisition.

Original approved cached snapshot digests:
- 0.8B d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c
- 2B 88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52
- 27B 98cea13c169310196c4d8a113765f8fe58ab7a7961f0d1be69212c70dba8015e

Respect actual XDG cache root. Native state replay uses existing
native_hip_prefill_stage_screen and native_hip_ragged_decode_matches_aligned_peers,
ZG_QWEN_CACHE_ROOT/SOURCE_SNAPSHOT, ZG_RTC_TEST_WORKER and
ZG_REAL_REGION_WORKLOADS; check actual test source and run-local script
schemas. Do not add production env knobs or new permanent evidence
fixtures. Preserve all actual state domains, exact logical KV and next
decode; existing snapshot typed readback handles BF16.

For benchmark reuse, actual latest C1 control is
tmp/zg-kv-zero-suffix/candidate-cli. Earlier bench.py embeds the previous
d7c78192 control; update run-local control path/actual ancestry on L5
for a new candidate. Actual nominal profiles, widths, region and budget
in §4.3/4.4; tools/serve-compare.py and serve-lifecycle.py can also perform
owned native-to-native A/B (its second provider slot is only a label).
Fresh vLLM scope must actually use vLLM, not a differently labeled
native binary. Reuse precise corpus, exact input counts and output
observations. No new weights, network listener, or concurrent GPU owner.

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

**Next agent: read the new handoff/companion and inspect the current state,
then begin the direct compact page-aware KV slice (§6), not another
packed-QK or zero-suffix recovery, broad benchmark matrix, or new history
recap. If newer accepted work exists, reconcile the actual owning TODO
before choosing the next coherent slice.**
