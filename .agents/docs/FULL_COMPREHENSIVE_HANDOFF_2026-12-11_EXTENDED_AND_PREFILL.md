# ZeroGravity — comprehensive handoff through native 80K/16K capacity and actual 0.8B prefill attribution

**11 December 2026 (Singapore). Source-authoring host: L5.**
Accepted runtime at recovery: `a4f311393f8f707d07c80f35ac0ffc7821b1d63e`.
Previous documentation checkpoint `6b47ecb7`, previous runtime
`418f49f7`. A separate paging experiment began during this handoff;
verify actual later HEAD and ownership before acting.

[Copyable next-agent prompt](NEXT_AGENT_2026-12-11_EXTENDED_AND_PREFILL.md) ·
[Complete new history and surviving-record concordance](ROCM_EXTENDED_AND_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-11.md) ·
[Harness recovery and cleanup](HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md) ·
[Actual 0.8B C8 attribution](ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md) ·
[Live baseline](CURRENT_BASELINE.md) · [Owning work](../plans/model-execution/TODO.md).

This is the beginning-to-present continuation entrypoint requested by
the user. It preserves the original architectural and chronological
record from the previous comprehensive master, then adds every
intervening checkpoint, benchmark decision, capacity change and
recovered execution result. All prior masters/history, original
architecture/decision/specification documents, original implementation
records and owning plans are integral reading. The companion contains
every new commit plus result/evidence navigation and the surviving record
inventory. Do not substitute an inventory or this consolidated context
for reading the actual source/design records. No parallel tracking
authority, mandatory archive ceremony or synthetic acceptance evidence.

## 0. Verified starting state and operating contract

### 0.1 Recovery status

At06:43 UTC both L5/X2 HEAD a4f31139. X2 working tree clean, GPU
idle274448384B/busy0/no KFD owners. L5 index clean, four prior
comparison-documentation edits and independent docs/DEVELOPMENT.md,
nix/checks.nix, nix/cross.nix, nix/native.nix, nix/source.nix edits.
L5 origin/main then d75eedd6 (concurrent authorized shared-instruction
commit); X2 tracking ref older. No upstream operation by this recovery.
Cryptographic signature good; signer-principal file missing. Do not
change trust configuration.

The 80K/16K implementation is **accepted**, not an unfinished candidate.
All13 phases passed, including the two recovered phases on unchanged
source. Real state beyond64K and actual model generation beyond1024
passed. Both 2B C1 61440:16384 provider samples are complete and cleanly
retired; no repeat required. The actual0.8B C8 attribution also finished;
first profiler compile failed, corrected test-only retry passed, raw
traces survive. Recomputed aggregate exactly matched the retained
summary. Read the two linked recovery/attribution records.

During this handoff a separate lane prepared L5 paging/witness patches,
physically ran an X2 same-R64 contiguous/paged comparison, and started
serving ABBA. It was not initiated by this recovery invocation. At
06:52 UTC X2 qualification log reports all8 lane frontiers4096/8128/
8177/8178 passing, diagnostic durations88.756/19.796s. ABBA was active.
L5 had its uncommitted geometry/load/ragged-test edits. Preserve all of
that work and inspect its actual terminal results, ownership and any
newer accepted descendant before repeating, applying or selecting.
This is not a serving speed acceptance. No concurrent GPU job owned
by the handoff invocation. Never kill unrelated work.

**Later snapshot, 07:07 UTC:** the separate paging lane's physical
comparison, 128-request ABBA and eight-request wire probe completed,
all receipts clean. Median native 8192:128 TTFT81.114→14.985s,
raw11.411→54.573 tok/s. Its exact uncommitted candidate passed11
assembled phases; portable-release incomplete and tooling unrun
after outer timeout. No observed failed phase. See the later
snapshot in [harness recovery](HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md#concurrent-08b-c8-paging-candidate--later-recovery-snapshot-0707-utc)
and live baseline. **Recover only those two remaining phases if
still pending on unchanged source**, then signed checkpoint and
verified bundle. Revalidate newer commits/ownership first. No new
vLLM pair or accepted paging commit asserted here.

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

Read current AGENTS.md in full: shared
conventions, store hygiene, single-main topology, ownership, source/test
separation, reusable-primitive preservation, user turn cadence and mandatory
private network. Preserve the independently landed shared AGENTS.md changes and unrelated edits. Normal declared Nix/Cargo dependency acquisition is authorized;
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

Inspect existing main checkouts, actual HEAD/ancestry/index/working trees
and retained jobs; verify actual current GPU and physical ownership.
Use known job IDs and logs; do not re-run a launch whose response was
lost. Inspect concurrent source/plan edits and their owner before
modification. Verify current stage is not a completed accepted one.
Do not reset, clean, stash or create a worktree. Any legitimately newer
descendant and actual executed results outrank this snapshot.

## 1. Complete required reading order

Read by sections/line ranges, checking EOF and connector truncation.
Record actual reading progress; do not claim a file was read because its
name was listed. A context-limited agent should carry its reading progress
across windows before implementing. Previous recovery notes explicitly
record partially unread older architecture/handoff ranges; those are not
silently treated as complete.

1. Current root AGENTS.md, [.agents/plans/README.md](../plans/README.md),
   [live TODO](../plans/TODO.md),
   [full implementation plan](../plans/FULL_IMPLEMENTATION_PLAN.md).
2. This master §§0–9, [complete new history companion](ROCM_EXTENDED_AND_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-11.md)
   §§A–F, [harness recovery](HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md),
   [actual0.8B trace](ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md).
3. [11 Dec numeric baseline](ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md)
   in full (all historical/new family measurements and recovered
   capacity/normalization), [initial11 Dec refresh](ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md),
   [actual workload specification](../../tools/serve-workloads/README.md),
   [CURRENT_BASELINE](CURRENT_BASELINE.md) including all current
   11 Dec entries and relevant earlier actual measurements.
   Read complete [model-execution TODO](../plans/model-execution/TODO.md)
   and linked specifications, especially X2-07–13, Host/Inputs/Conditional.
4. [10 Dec flight-boundary master](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_FLIGHT_BOUNDARY.md)
   §§0–9, [flight history](ROCM_FLIGHT_BOUNDARY_HISTORY_AND_OPEN_WORK_2026-12-10.md)
   §§A–F. Then actual [10 Dec Long attribution](ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md),
   [real-workload retest review](REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md),
   [fresh 10 Dec baseline including follow-ups](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md),
   [parity architecture](ROCM_PARITY_ARCHITECTURE_2026-12-09.md),
   [performance compounding review](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md).
   Former next-agent prompts are historical, not live commands.
5. Follow the prior master's entire historical reading order, including
   direct-paged predecessor/history, KV-storage predecessor/history,
   packed-attention and admitted-prefill master/history, all December8
   prefill/submission, resident-upload, provider-workspace masters and
   histories, December7 projection/staggered KV and December6 cached
   decode, December3 desktop, Nov30/29 programmable/native stack,
   Nov27 OA7D/OA4B, Nov26 UX/Nov25 Phase1/foundations, all earlier
   comprehensive master/history and the actual October specs.
   The exact chronological links below and prior master §1/§3/§8
   give the complete reading path. Read the original October decision
   register and recovered original architecture/archive, not only
   their README or list. All owning specs, earlier pending scopes
   and historical dispositions remain in the actual records.
6. For active X2 work also read
   [limits/refusal audit](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md),
   [exact reference prefill screen](ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md),
   [projection history](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md),
   [prefill/submission history](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md),
   [cold-load history](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md),
   [workspace history](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md).
   Review the actual archived diagnostic recipes and original design.
   Read earlier [Long variant archive](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md),
   [flight recipe archive](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/README.md),
   and [11 Dec recipe archive](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/README.md).
   These are historical source/evidence, not automatically executable
   recovery instructions. Earlier instructions requiring extra approval
   for normal declared dependencies are superseded by current AGENTS.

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
|1289|6b47ecb7|Previous complete flight-boundary documentation checkpoint.|
|1290–1302|a4f31139|Current [complete 11 Dec history](ROCM_EXTENDED_AND_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-11.md) §§A–E; all13 intervening commits.|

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
|10 Dec through418f49f7|Actual Long QK attribution/selection, realistic workload policy and retests, GDN lane tiles, exact R512 tails, fresh vLLM baseline, neutral actor/table diagnostics, borrowed flight proofs/accesses, compact ledger and bounded GDN scratch reuse; prior master §5 and its companion retain every intervening step.|
|11 Dec through a4f31139|Generic aligned QK writer, realistic corpus, numeric crossed Medium, actual equal-output benchmark normalization, all-model vLLM goal, finite response lifetime, 1K generation, native64K, caller-owned host envelope/explicit CLI admission, native80K/16K, sustained-output comparison, actual0.8B attention trace. See current §5 and companion.|

Older NEXT_AGENT prompts, former candidate patches, CURRENT_HANDOFF and
historical checkout labels are not current recovery instructions. Keep them
for context; never reapply historical code simply because a dated snapshot
mentions it. The new copyable prompt and any newer accepted live work govern takeover.

## 4. Current accepted product and benchmark baseline

### 4.1 Independent product lanes

|Product/lane|Actual qualified scope and limits|
|---|---|
|Original Qwen3.5 0.8B/2B|CPU GGUF and original BF16 HIP/CUDA on qualified devices/contexts. Native HIP V2 original0.8B R128, original2B singleton direct-paged R512 at the existing qualified aligned long-context scope with exact projection tails65..512, R256/R128/contiguous cold fallback; C8 R64/page128 at the qualified scoped native2B envelope. Compact BF16 KV and certified zero-tail reuse, direct page append/attention, packed decode and bounded GDN lane tiling. Borrowed cohort proofs/accesses and compact ledger indexing are selected. Explicit C16/32/64 decode exact only on earlier qualified scopes; Auto<=8. Native HIP V2 source capacity81920 and text cap16384, detailed observations512; actual 2B/0.8B C1 64K and 2B sustained-output qualified as below, not universal fit. C8 0.8B generic path is the current bottleneck; separate paging candidate in flight.|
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

### 4.3 Final workload and comparison policy

User's final target: beat optimized pinned vLLM per original BF16
0.8B/2B/27B, each of the13 workloads at C1/C8, then relevant
admitted wider cohorts. Lower TTFT and generation cost, higher
equal-output throughput; preserve exact numerical/source semantics
and state/ownership/physical completion/fault retention. No averaged
parity, no final Short exemption. Temporary scoped trade-offs may
land as progress. Missing/unfit/timeout is not a measured loss or win.
No compulsory all-profile matrix for every helper.

|Group|Numeric input target:output cap|
|---|---|
|Short|32:8,128:128|
|Medium|1024:128,1024:256,2048:128,2048:256,8192:128,8192:256|
|Long|16384:256,30720:512,30720:1024|
|Extended|61440:1024,61440:16384|

Numeric target—not exact measured input—plus cap. 30720/61440 targets
preserve old 32K/64K headroom. Context allowance includes input
tolerance and requested cap; actual rendered extent always recorded.
Crossed Medium uses identical rendered prompts/warmup at a fixed
input, nested excerpts and task/source start across input sizes.
Natural EOS; no synthetic padding/forced output. Older1K/2K prompt
families preserved separately. Reuse verified identical8192:256
population, never relabel unlike work. 27B cap64 prior results remain
distinct. Use 8 prepared lanes, first-three for C1 small-model
usual cells, all8 for C8, explicit long expensive singleton where
recorded. No prefix reuse. Frozen original source/tokenizer and
same context/active/device target per pair. Optimized vLLM0.33.0
on X2 is a workload comparator, not a universal bitwise oracle.

For actual matched complete outputs, keep the smaller actual provider
population entirely measured. For the larger population contract only
post-first-text intervals by (S-n)/(L-n), preserve actual TTFT,
dispatch/backlog and client overhead; serial subtract summed savings,
single wave subtract changed latest completion. Both real if totals
equal. Rate target S / actual-or-estimated offered window. ABBA/BAAB
pair-specific normalization. Raw data and original per-request
output-length guard retained. No incomplete/unmodeled-refill estimate.
Post-first ms/token is actual service elapsed minus first text per
additional reported output token, median, includes delivery/terminal
overhead; not independent physical ITL. Full formula/limitations in
the actual workload spec and numeric baseline. Short diagnostics
may be dominated by TTFT. Optimize Medium/Long/Extended.

### 4.4 Accepted capacity and actual qualification

|Boundary|Selected scope|
|---|---|
|Native HIP V2 original source|81920 source context, actual model config still independently validates positions; original other numerical/CUDA/legacy/one-shot bounds remain.|
|Ordinary text output|16384 transport and qualified native route; detailed producer observations512, larger observed requests explicitly refused before inference. No silent trace truncation.|
|Response lifetime|Default180s, finite1..3600s configured seconds (SDK Duration), same original owner deadline; progress/speech limits separate.|
|Host admission|Default16GiB; native explicit --host-mib and typed serve.host_mib, min16GiB, finite checked observed OS/cgroup ceiling and original process HOST domain. No physical-fit guarantee/live resize or alternate arbiter.|
|Response wire|--response-mib/serve.response_mib1..16, default1; original per-connection emitted byte bound, body/store quotas distinct.|
|Stored replay|Actual requested event slots, independent base event metadata; finite retained replay quota remains. No full16K retained replay guarantee.|
|Physical state|2B R64 32768/65536 paged exact same prefix, continuation; actual61445 contiguous/paged and77824 contiguous/paged at20GiB/24GiB; all42 domains exact and withheld/terminal/following logits. Same native arithmetic, not independent high-position Torch reference.|

### 4.5 Full latest measurements and important results

All actual cells, raw throughput, normalized time/rate, output counts,
prompt families, incomplete/timeout/refused and recovered scope are in
[the complete numeric report](ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md)
§§Actual baseline results through Recovered sustained-output comparison.
Read all tables rather than substituting this summary. Combined campaign
587/611 completions,60 paired cells/293 matched request pairs,
41 clean lifetimes, including historical populations. Attribution SDK
wave is separate, not an extra clean HTTP comparison.

|Model/C/profile|TTFT ZG/vLLM s|Actual outputs|Equal-output tok/s ZG/vLLM|Post-first ms/token|
|---|---|---|---|---|
|0.8B C8 8192:128|82.187/19.037|1024/1024|11.378/39.541|62.789/104.560|
|0.8B C8 16384:256|340.057/37.466|1897/1940|5.0863/31.4892*|129.020/156.931|
|2B C8 30720:512|143.730/117.849|3844/3763|19.9762*/18.2731|89.877/269.913|
|2B C1 30720:512|16.887/12.542|507/512|15.411/7.830*|31.632/103.176|
|2B C1 30720:1024|16.846/12.518|948/881|19.7131*/8.4569|31.635/104.155|
|0.8B C1 30720:1024|18.509/10.773|825/848|8.7125/9.4126*|92.451/93.294|
|2B C1 61440:1024|56.284/37.112|1024/1024|10.4004/4.4655|41.219/187.876|
|0.8B C1 61440:1024|63.471/33.147|1024/1024|4.1919/4.7811|176.739/176.957|
|2B C1 61440:16384|55.619/36.985|5446/5687|19.0697/4.981747*|42.233/193.976|
|27B C8 historical1024:64|29.774/17.774|512/512|10.2825/14.0526|332.853/296.113|
|27B C8 historical2048:64|79.150/36.887|512/512|5.0782/8.9994|354.471/427.352|

Asterisk one-arm estimate; actual TTFT unchanged. All measured scopes
are retained. Large singleton results are one pair, not repeatability.
Sustained-output2B at fullcap16384 stops naturally5446/5687.
No full physical16384-token generation claim. Same 2B native
original host/device source math, R512 paging. Earlier 16K/30K
deadline failures recovered by explicit540s; no inference speedup.
0.8B long singleton decode near parity but prefill prevents win;
2B sustained generation is strongest, TTFT still loses. See all
small-model crossed Medium cells and 27B histories in report.

### 4.6 Actual latest prefill attribution

Read [0.8B C8 trace](ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md).
Actual accepted a4f31139 SDK ordinary text, R64 contiguous, shared
8192:128 population, eight output128,201515 forward dispatches.
Through last first text80.179775s, device union78.472457s,
idle1.707318s, score_members28.656954s and value_members41.893991s,
6162 each. Two kernels ~88% wall. Whole wave87.867187s.
This makes generic cohort attention—not inclusive host event wait,
projection or general allocation—the largest measured opportunity.
Source coupling of C8 paging to R256 singleton eligibility excludes
0.8B. Qualify independent R64 paging, exact grouped source arithmetic,
actual physical fit and A/B. Concurrent candidate underway; recover
before repeating. Do not generalize to 27B/wider geometry blindly.

## 5. Every new checkpoint, recovered experiment and decision

See [new history companion](ROCM_EXTENDED_AND_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-11.md)
§A for every checkpoint 1289–1302 with full hash, scope, disposition
and qualification, §B for full actual result/decision concordance,
§C for contracts, §D for remaining work, §E for reproduction and
§F for all surviving records. The previous master §5 and companion
§§A–E preserve every preceding post-direct-paged experiment.

Chronological implementation: 9de02c4e selected generic aligned QK
writer; ce71676d realistic larger corpus;58fb592e full vLLM refresh;
7bccce41 output normalization/client bounds;1997e925 numeric crossed
grid;4cca193c full small-model Medium;0a3fc927 lifetime recovery;
e346b2de independent1024 output;325ebe0b native64K/paged cold price;
8cc88102 caller-owned HOST envelope;fa84793c explicit host config;
d75eedd6 concurrent shared agent instructions; a4f31139 native80K/16K.
All actual runtime phases pass at their recorded scope.
No selected 0.8B paging change is asserted in this measured snapshot.
Static/fixed-row QK/unroll/key2/key8/exponent alternatives not
selected; previous R4/R2, actor-only/table coalescing, unrestricted
prefill, general persistent cache remain rejected/conditional.
Keep clean reusable primitives, not losing wiring. First contiguous
64K16GiB/20GiB failures were policy/fit, not numeric failure;
actual corrected full storage witnesses pass. Earlier failed
launch/schema/diagnostic cases resolved as in harness note.

## 6. Immediate continuation

1. Revalidate actual HEADs, all relevant known jobs, current GPU and
   ownership. Recover the separate current0.8B paging candidate
   from its real L5 changes and X2 log/results. Do not repeat
   completed 80K/16K or profile cases merely for handoff.
2. If that candidate is not accepted yet, inspect actual same-R64
   source geometry, page table/cold budget, state/logits, withheld
   terminal and following decode, original ordered-call and ABBA
   results. Preserve original2B scoped paging and singleton R512.
   Do not broaden automatic selection beyond qualified real fits.
   If actual candidate wins in meaningful Medium/Long scopes,
   compound it after full assembled gate; if it fails, preserve
   correct primitives and select next measured QK/PV residual.
3. Reprofile actual selected0.8B C8 at8192:128/256 and16K as useful.
   Now compare against optimized vLLM, same actual prompt/cap/fit.
   Check the biggest remaining QK/PV/normalization, GDN/projections,
   host submission and root copies based on the new profile—not
   a stale host counter. Qualify singleton0.8B separately.
4. Close feasible missing baseline cells. With current explicit
   native host cap, use real admission and available physical budget
   to test longer cases; no forced lower cap or hidden model acquisition.
   Finish 27B full-cap crossed Medium/longer fits, 2B residual TTFT,
   all-model short and generation gaps. See §7/companion §D.
5. Clean up practical harness failures using the existing helpers
   and [harness note](HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md).
   Separate actual runtime/benchmark results from connector cleanup,
   maintain recoverable attempt logs and bounded jobs; no speculative
   generic orchestrator. Keep unit coherent, full gate last on
   selected assembled implementation, signed owned checkpoint and
   verified bundle sync. Preserve other owners and no push.

## 7. Remaining opportunities and classification

- X2-07: 0.8B batched prefill dominates actual measured gap; independent
  R64 paged exact grouped QK/PV first. After actual new profile, target
  residual. 27B geometry and fit distinct. 2B long TTFT, PV/norm,
  exact wider projections/FFN and independent GDN prep remain;
  retain R512, direct compact KV, smaller GDN tiles and aligned
  generic QK store. Do not reapply rejected grouped R4/R2 or
  old selector blindly.
- X2-08: measured remaining private candidate/root materialization,
  flight boundary/ledger and relocated waits on actual changed
  profile; legal HIP capture/provider preparation before replay.
  Existing graph_prepare/begin_capture refusal not permission
  to delete guard. Keep stable packet/page/lease lifetimes, actual
  completion/fault retention. No arbitrary persistent scratch cache.
- X2-09: shape-stable scheduling and refill, actual mixed arrivals,
  order-sensitive numerical divergence (prior Long reversal lanes
  0/1/2/4/6 pre-existing), actual widths and eager delivery/fairness.
  No new wait on live decode. Distinguish graph children, dispatch
  count, host and physical work.
- X2-10: genuinely constrained independent admitted transfer
  streams/buffers and original retirement ring, not forced streaming
  of already resident models.
- X2-11: complete actual feasible model/width/Long/Extended cells.
  Physical full16384 output and retained background replay quota
  remain distinct; independent high-position source oracle remains.
  Beyond81920 source-valid fits when useful, original other routes
  independently bounded. Actual 0.8B C8 30720:512 not measured,
  C8 30720:1024 for both small models and C8 Extended missing at
  snapshot, 0.8B C1 61440:16384 missing, 27B full-cap Medium and
  larger contexts unmeasured. Verify actual newer results. Larger
  host allowance explicitly authorized for fit tests, not OS changes.
  Existing text presenter re-decodes accumulated prefix; investigate
  exact incremental decoder if measured host cost warrants, preserve
  UTF8/replacement/flush semantics and original tokenizer identity.
- X2-12: revisit clean dormant exact primitives only on materially
  changed measured shape/consumer/fit, not automatic repeat of losers.
- X2-13: source-trained target-authoritative MTP; actual independent
  rollback/state/grammar/quality qualification before speed, approved
  existing inputs only.
- Host-01/02/03 and Inputs-01, Conditional-01: independent A1/CUDA27B
  correctness/unequal-frontier position, actual larger fit, other
  devices/Vulkan/peer lanes, missing original numerical/MTP inputs,
  conditional measured retests. Keep desktop maintenance and other
  product plans independent. No new weights/trust/host policy.

## 8. Live work and owning plans

### 8.1 Active execution ownership

Use the live model-execution TODO and all linked specs. X2-01–06
are accepted only at their original scopes (see §4.2); X2-07–13
remain open in the scopes above. No parent plan completion from
one scoped gain. All other active/icebox/closed markers retain
their existing actual owners. Read every owning TODO/spec before
working on that lane. Keep CUDA27B numerical gap and desktop work
independent of ROCm progress. Final all-model goal remains explicit.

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
history/concordance files preserve original work markers. The new companion §F enumerates all surviving records and owning queues.


## 9. Source, artifacts and practical continuation


### 9.1 Current source map

Read the full actual shared implementation paths in the previous direct-paged companion §C.1–C.3, flight companion §C and current companion §C. Previous masters cover projection, GDN, rotary, authentication, service/SDK/UI and prior source navigation.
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

Additional current capacity paths: core run_policy.rs and numerics.rs; source loader loading/{qwen_source.rs} and loading.rs; hip/native/{source_budget,reusable,shared}.rs and native.rs; serving http/{body,transport,responses}.rs, responses/store/{replay.rs}, server.rs, ingress.rs; zerogravity control/serving.rs, client/listener.rs, pipelines/document.rs, configuration.rs; CLI serve/{mod,canonical}.rs and control_host settings/profile/work. Actual test owners load/ragged_decode_tests.rs, tests/support/qwen_hip_population.rs and existing meaningful model/serving tests.


### 9.2 Actual artifacts and practical continuation

[Current recipe archive](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/README.md)
and companion §E map exact L5 run-local source and real X2 evidence.
Latest accepted a4f31139 CLI is retained at
`tmp/zg-extended-output-20261211/candidate-cli` on X2. Verify actual
source/identity; other candidate-cli files may be older or unaccepted.
Do not copy weights/binaries/large traces into tracked docs.
Other earlier raw traces and original archive remain integral.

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

Historical actual C8 serving same corpus `tmp/zg-realistic-bench/selected-workloads`,
original native profile/greedy controls, cap64 on Long/Standard as
measured, use tools/serve-compare.py and lifecycle for actual owned
processes; provider slot name is a label for native/native A/B, never
claim vLLM unless it actually ran. Preserve per-request complete provider
IDs/hashes/usage/finish, actual physical widths and timing. Do not infer
same prefill arithmetic from observable decode widths alone.

### 9.4 Closeout

Use current AGENTS and live owning plans. Approximately30-minute
coherent turns; inspect each actual case and retire/ack owned jobs.
Keep shared build/GPU ownership explicit, no new branches/worktrees.
Run full workspace gate last on accepted assembled implementation;
for same source only recover missing phases after an actual timeout.
Record concrete measured result and failures/refusals separately,
update current baseline and owning TODO, signed explicit-path commit
and verified bundle to existing execution main. Preserve unrelated
staging/dirty files and root README. No push unless explicitly
authorized. Cryptographic signature verification does not authorize
a trust change. The original user goal is end-to-end real-workload
superiority on all three models, not accumulating test fixtures.
