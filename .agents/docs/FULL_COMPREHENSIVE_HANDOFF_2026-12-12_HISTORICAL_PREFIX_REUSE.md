# ZeroGravity — full beginning-to-present handoff: resident retention, branching and generated-history correctness

**12 December 2026 (Singapore). Authoritative continuation entrypoint.**

[Standalone starting prompt](NEXT_AGENT_2026-12-12_HISTORICAL_PREFIX_REUSE.md) ·
[Complete 12 Dec interval, decisions, results and next witness](ROCM_PREFIX_RETENTION_HISTORY_AND_OPEN_WORK_2026-12-12.md) ·
[Complete retained-record reading map](READING_MAP_2026-12-12_HISTORICAL_PREFIX_REUSE.md) ·
[Current performance baseline](CURRENT_BASELINE.md) ·
[Single owning serving TODO](../plans/serving-and-speculation/TODO.md#deferred-prefix-reuse-and-cache-retention).

The user requested an end-to-end handoff from the original design to
the current implementation, without losing the rationale, failed
experiments, specifications, prior evidence or pending work. This
master extends, rather than replaces or duplicates, all earlier
comprehensive masters and actual linked documents. The 12 Dec
companion covers every commit after the previous inspected snapshot;
the reading map covers every surviving tracked agent record at
this handoff, including the approved historical archive. Read those
actual bodies and use their exact source/measurement scopes.
Only the live plan queue and owning TODO select work.

## 0. Reconciled starting point, selected work and authority

### 0.1 Current repository and evidence state

|Item|Verified state at pre-handoff inspection|
|---|---|
|Repository|p/abird/zerogravity, /home/pvl/spaces/abird/src/zerogravity|
|L5 / X2 main|bc1a38b6a8d1247a1ea736c7f8f2fb51dada90a9|
|Latest inference implementation|2824a615, historical checkpoint adaptation|
|Latest measured numerical report|ROCM_HISTORICAL_PREFIX_REUSE_2026-12-12.md, recovery bc1a38b6|
|Previous runtime control|f5f51439, bounded common-frontier sharing|
|Original tested parent for latest overlay|f5f51439|
|Concurrent legitimate build work|74705206, 84a22f35; preserved|
|Working trees and staging|Both clean at inspection|
|X2 sample|272351232B VRAM, GPU busy0, KFD0|
|L5 local origin/main ref|586a04e20bd4f66c728ffb362b0589d1849e89c8, local main ahead25 before this handoff|
|Kernel optimization|Explicitly parked at 6a0bf4eb4c5073f0ead9cfd75a6462f7bbab1f7a|

Revalidate live HEADs and ownership; the new documentation commit will
descend from bc1a38b6, and another legitimate agent may advance main.
Do not use an old SHA as a checkout/reset target. The 12 Dec handoff
companion has exact commit IDs, reachable ordinals, evidence and
recovery disposition. We verified actual source ancestry, the exact
two selected runtime files against the L5-authored X2 overlay, the
13 phase markers on its L5 gate, original aggregate/patch/CLI hashes
and all23 latest actual HTTP result/receipt pairs on X2. The two
build/CI changes landed independently after the tested parent; the
combined revision has not been independently requalified by this
lane. No new inference run or gate is claimed by this docs task.

Prior interrupted phases have been recovered at their measured
scopes. Do not replay successful tests just because an older note
says pending. A timed-out build is incomplete, not an inference
failure or pass. Earlier attempted upstream push was blocked by
GitHub authentication; no push was completed and no trust changed.
The ref above is local, not a fresh remote observation. Sign local
commits normally, don't modify trust or credentials to make a
verification indicator green.

### 0.2 Immediate next coherent unit

Stages 1 and 2 (practical resident prefix reuse, reference-aware
retention) are accepted in the measured native HIP original 0.8B/2B
scope. Stage3 includes accepted first-prefill refresh, explicit
admitted Reference64, bounded identical and divergent active-prefix
sharing, and conservative adaptive historical checkpoint placement.

**Next resolve the inherited decode-origin / prefill-replay numerical
discrepancy before extending generated-history or partial-hit reuse.**
Both the previous f5f51439 and selected adaptive implementation
have exactly the same three mismatched generated-history outputs
versus cache-disabled fresh prefill. New vs old enabled10/10 exact;
both enabled vs fresh7/10. This is not a new adaptive-placement
regression and not a proved kernel root cause. Do not redo the
previous historical adaptation or sparse-cadence comparison; preserve
those accepted decisions. Do not silently widen numerical acceptance
or conflate prior limited sequential multi-turn proof with general
generated-history equality. Section 6 and the companion §G define
the next proposed actual physical witness, acceptance and fallback.

### 0.3 Rules of engagement (read live AGENTS.md)

- **dotlink---l5 is the ONLY source-authoring connector**, including
  docs, plans, test code, scripts and execution overlays. X2 AMD/ROCm
  and A1 NVIDIA execution/validation only. Existing main checkouts,
  no new persistent branches/worktrees. Transfer L5-authored code by
  verified bundle or exact temporary execution overlay. Reverse
  only the owned exact overlay on its correct base after tests.
  No source invention/editing on X2 or A1.
- Preserve unrelated work, original user-owned root README/assets,
  staged files and other agents' ownership. Inspect HEAD, ancestry,
  status, staged diff, build/device occupancy, durable jobs, process
  owners and actual evidence. Do not stop, acknowledge, overwrite or
  reclaim another owner's work. Idle GPU sample/clean Git alone does
  not confer device ownership. Explicit signed owned-path local
  checkpoints. No reset/clean/stash/force/history rewrite, branches,
  tags, push, deploy, publish, trust, privileges, host/network changes
  or new model acquisition/spend without appropriate user authority.
- Normal declared dependency acquisition is authorized per current
  AGENTS.md (normal Nix/Cargo with configured trust). Separate from
  private runtime execution; no additional artificial approval/pin
  or offline-only build mandate. New model weights, exceptional
  manual SDK, privilege/trust changes and unrelated acquisitions are
  separate. Do not bypass the mandatory private-network harness.
- Preserve one mathematical engine, immutable source identity,
  independent StateRoot/SessionAuthority, original physical
  ResourceArbiter/leases, actual completion/quarantine and fair
  workers. Clean, robust, intuitive, scalable, composable and
  maintenance-light high-performance Rust. No needless allocations,
  duplicated math, per-helper acceptance, excessive fixtures/pins or
  evidence ceremony. Reuse meaningful real-state tests and primitive
  operators. Reject losing selectors without deleting a clean useful
  primitive; don't keep incorrect/unsafe arithmetic as production.
- Work in coherent approximately 30-minute turns. Finish/retire owned
  jobs before yielding, checkpoint in logical units with actual
  tested evidence; preserve other build/device owners. Separate
  build, run and recovery when a deadline requires. No unsupervised
  run or future-result promise. Current user-directed priority is
  prefix reuse/retention; kernel lane remains parked except narrow
  correctness attribution needed for this active workstream.

## 1. Complete required reading order

The previous full master remains integral. A context window need not
hold every historical byte at once: read actual files in bounded
line ranges, verify EOF and absence of truncation, keep a compact
reading cursor across windows. A filename or heading inventory,
summary, or counting all lines is not proof of having read them.
This handoff has reconciled the current source and evidence, new
interval and old master chain; exhaustive older archival reading
has not been completed by this agent. The map gives complete
navigation coverage, not a claim of completed reading.

1. Read root [AGENTS.md](../../AGENTS.md), [planning rules](../plans/README.md),
   [live plan queue](../plans/TODO.md), and
   [full implementation plan](../plans/FULL_IMPLEMENTATION_PLAN.md).
   Read this master §§0–9 in full, the
   [12 Dec interval companion](ROCM_PREFIX_RETENTION_HISTORY_AND_OPEN_WORK_2026-12-12.md)
   §§A–I in full, and [new reading map](READING_MAP_2026-12-12_HISTORICAL_PREFIX_REUSE.md).
2. Read the entire previous
   [11 Dec PREFIX_REUSE_AND_RETENTION master](FULL_COMPREHENSIVE_HANDOFF_2026-12-11_PREFIX_REUSE_AND_RETENTION.md)
   §§0–9 and
   [11 Dec prefix interval history](ROCM_PREFIX_REUSE_HISTORY_AND_OPEN_WORK_2026-12-11.md)
   §§A–E. Its previous [reading map](READING_MAP_2026-12-11_PREFIX_REUSE_AND_RETENTION.md)
   remains historical navigation at4a5c7c66; the new map supersedes
   snapshot line counts. Read earlier actual records through that
   master's entire §1/§3/§8 path, not just its index. Dated instructions
   to resume kernel or initial FIFO/LRU are historical, not live orders.
3. Active exact contracts and all current owning TODOs:
   - [Prefix reuse and retention](../plans/serving-and-speculation/PREFIX_REUSE_AND_RETENTION.md),
     complete [serving TODO](../plans/serving-and-speculation/TODO.md),
     [batching and paged state](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md).
   - Complete [memory TODO](../plans/memory-and-streaming/TODO.md),
     [elastic context/residency](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md),
     [state cache and transactions](STATE_CACHE_AND_TRANSACTIONS.md),
     [memory residency/IO](MEMORY_RESIDENCY_AND_IO.md),
     [async resource command IR](ASYNC_RESOURCE_COMMAND_IR.md).
   - [Invariants/failure](INVARIANTS_AND_FAILURE_SEMANTICS.md),
     [model semantics/compatibility](MODEL_SEMANTICS_AND_COMPATIBILITY.md),
     [numerics/quality/benchmarks](NUMERICS_QUALITY_AND_BENCHMARKS.md),
     [heterogeneous prefill/retained replay](HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md),
     [scheduler](SCHEDULER_BATCHING_AND_SPECULATION.md),
     [joint goodput contract](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md),
     [security/reliability](SECURITY_AND_RELIABILITY.md),
     [zero-config CLI/API](ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md).
   - Read actual source and tests at the §5 anchors. For next numerical
     work inspect original invocation/phase, state/readout binding,
     source geometry, projection order, forward lowerings and actual
     consumed-token accounting before changing them.
4. Read all five complete new measured reports in historical order,
   not merely the result table or summary:
   [practical retention baseline](ROCM_PRACTICAL_PREFIX_RETENTION_BASELINE_2026-12-12.md),
   [projection shape attribution](ROCM_PREFIX_SHAPE_ATTRIBUTION_2026-12-12.md),
   [production identical cold sharing](ROCM_COLD_PREFIX_PRODUCTION_2026-12-12.md),
   [common-frontier branches](ROCM_BRANCH_FRONTIER_REUSE_2026-12-12.md),
   [historical adaptation and generated-history discrepancy](ROCM_HISTORICAL_PREFIX_REUSE_2026-12-12.md).
   Read the 12 Dec first-to-final slices of the serving TODO including
   all intermediate gate recoveries and rejected variants; use the
   interval companion's exact ordinal ledger.
5. Read [CURRENT_HANDOFF](CURRENT_HANDOFF.md) and
   [CURRENT_BASELINE](CURRENT_BASELINE.md) in full across windows,
   [numeric grid](ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md),
   [11 Dec real-workload refresh](ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md),
   [workload spec](../../tools/serve-workloads/README.md), complete
   [model-execution TODO](../plans/model-execution/TODO.md).
   Follow [11 Dec EXTENDED_AND_PREFILL master](FULL_COMPREHENSIVE_HANDOFF_2026-12-11_EXTENDED_AND_PREFILL.md)
   §§0–9 and [its history](ROCM_EXTENDED_AND_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-11.md)
   §§A–F, [harness recovery](HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md),
   [0.8B C8 attribution](ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md).
6. Follow that master's full historical chain (every previous master
   and companion through the original October documents). Explicit
   coverage and linked chronology in §3 below and earlier master
   §§1–3/8; new map supplies all surviving current paths, including
   prior-art/research, original decision register, archive, retained
   evidence, live and closed plans. Read original specs and actual
   owning TODOs, not only masters. Relevant previous source/evidence
   recipes remain in the original model-execution evidence archive;
   inspect before using, never blindly execute a dated patch or
   runner. Respect source/model license and trust provenance.
7. Record what was actually read and the next missing range. Do not
   claim full orientation until done. Preserve active task priority
   while reading; do not reactivate older paused work or treat an
   archive plan's Closed label as new completion authority.

## 2. Original product vision and invariant design

Read the actual
[original 10 Oct master plan](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md),
[vision](VISION_SCOPE_AND_PRINCIPLES.md),
[October architecture review](../archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md),
[architecture reconciliation/authority](../archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md),
[decision register](ORIGINAL_DECISION_REGISTER_2026-10-17.md),
and [preserved original designs](../archive/2026-q4/docs/original-design-2026-10/README.md).
The register preserves U-001–070, P-001–096, O-001–074. Proposals
and questions are not automatically accepted requirements. Original
and later decisions, corrections and preserved variants are integral
historical context; current source, explicit user decisions and
executed evidence outrank stale text.

ZeroGravity is a native Rust mathematical engine and common execution
fabric for local, real-hardware inference. It is not a Python wrapper,
per-model/per-backend runtime or independent cache service. Discovery,
authenticated acquisition, model loading, execution, routing, serving,
programmable tasks and later elastic/distributed/multimodal expansion
compose through the same owners and semantic contracts. Foundational
boundaries, fully specified in original docs and owning plans:

- **Model semantics vs execution.** Source-authenticated immutable
  components and semantic program; model crates own source config,
  tensor roles, state/domain/position, numerical order and closure
  of actual model families. Shared Rust libraries own model-neutral
  operators, lowerings, resources and scheduler. Native/compiled/
  captured execution are lowerings of one semantic contract, not
  competing mathematical engines. Task/pipeline graph is not another
  token scheduler. Minimal execution spine, independent compute/
  weight/state placement, verified assemblies and typed extension
  contracts from V4/V5/V5.1 remain intact.
- **Formats and sources.** HF/Safetensors primary, native GGUF codec,
  derived/compiled formats separately qualified. Preference Q8/F16
  over Q4 for derived paths; original BF16 baseline never silently
  quantized. Authenticated exact model/component/tokenizer/template/
  processor/adapter, source revision, layout, extents and padding.
  Verified immutable source content, not metadata authority or a
  downloaded substitute; provenance and licenses retained.
- **State and arithmetic.** Complete committed StateRoot and
  SessionAuthority per logical continuation, causal actual consumed
  frontier across KV, conv and GDN/recurrent domains. Candidate/
  committed roots distinct; withheld/cancelled preserves original.
  Snapshot/fork only compatible complete immutable state. Private
  feedback/sampler/RNG/grammar/task and actual final token consumption;
  last emitted token may not be consumed. Exact token match does not
  prove equivalent arithmetic across execution shapes/phases, as
  both 12 Dec findings show. Preserve numerical and compatibility
  contracts; no fabricated parity.
- **Physical ownership.** Original ResourceArbiter/leases price unique
  backing, code, prepared workspaces, scratch, staging, active,
  candidate, retained roots and transfer peaks. Distinguish live/
  shared/pinned/exclusive/idle/reclaimable/retired. UMA host and device
  overlap, no double accounting. Dropped cache/index reference is not
  physical release. Known refusal before enqueue can allow bounded
  fallback; submitted/unknown work holds resources through actual
  completion/quarantine/retirement. No second allocator/reference
  authority. Dispensable cache is not the sole copy of an authoritative
  parked continuation.
- **Fair scheduling and serving.** Independent queued/active/member/
  token/physical fit budgets, protected decode service, fair ageing,
  guarantees and cancellation. Actual committed device work distinct
  from transport backpressure. Existing Service/Client/SDK, CLI/TUI/
  Web/OpenAI/native/MCP share the same registry and owner, not a
  duplicate service on reconnect. Typed grants and operation IDs;
  discovery/preview/auth/acquisition/route/activation distinct.
  Optional distributed/NPU/multimodal/task-QoS/media-clock/compiled
  execution remains separately staged. No universal provider parity
  claim from compile support.
- **Engineering and delivery.** Rust static dispatch/borrowed views
  and clean reusable primitives; maintenance-light real workloads,
  small compound wins and exact correctness. Linux ROCm first, CUDA,
  Vulkan next; independent desktop build/installer smoke support
  preserved. No per-helper gate proliferation. Use actual measured
  baseline and accepted scopes, not dispatch counts or imagined
  speedup. Do not change user README/assets. See full implementation
  plan, requirements traceability and release gates.

## 3. Beginning-to-present chronology, original and surviving history

First surviving Git root
`be95424837deb7919adf34503db71d27d3ad3adb` (13 Oct); original
master dated10 Oct. Current inspected reachable count1339, including
new interval1323–1339. The entire older master chain and its exact
interval histories are preserved; no older tracked agent record was
deleted since4a5c7c66 (9 added,6 modified before this handoff).
All steps are recoverable from those actual documents and exact
Git history; this is a continuous reading chain, not a substitute
narrative. Dated checkpoints mark evidence, not current orders.

|Reachable ordinal / period|Complete retained sources (read actual linked intervals and appendices)|
|---|---|
|1–939, through05c54e5d|[27 Nov OA7D master Appendix C](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md), earlier archived comprehensive masters and original October architecture, specs and register.|
|940–961 and1002–1023|[30 Nov native/programmable history Appendix B](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md); [30 Nov recovery master](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md).|
|962–1001|[29 Nov programmable master Appendix B](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md).|
|1024–1069|[3 Dec desktop history §B](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md); [desktop master](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md).|
|1070–1178|[6 Dec cached decode Appendix A](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md).|
|1179–1189|[7 Dec staggered KV master](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md); [weight projection history Appendix A](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md).|
|1190–1202|[8 Dec prefill/submission master](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md); [performance history §A](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md).|
|1203–1212|[8 Dec resident upload master](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md); [cold-load history §B](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md); d9ba231b handoff.|
|1213–1224|[8 Dec provider workspace master](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md); [workspace history §§A–B](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md).|
|1225–1242|[9 Dec admitted prefill master](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md); [prefill history §B](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md).|
|1243–1252|[9 Dec packed attention master §5](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md).|
|1253–1267|[9 Dec KV storage master §5](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md); [KV history §§A–B](ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md).|
|1268–1276|[10 Dec direct-paged Long master](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md); [direct-paged history §§A–C](ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md); docs388ca2ed.|
|1277–1289|[10 Dec flight-boundary master](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_FLIGHT_BOUNDARY.md); [flight history §§A–E](ROCM_FLIGHT_BOUNDARY_HISTORY_AND_OPEN_WORK_2026-12-10.md); docs6b47ecb7.|
|1290–1302|[11 Dec Extended/prefill master](FULL_COMPREHENSIVE_HANDOFF_2026-12-11_EXTENDED_AND_PREFILL.md); [extended history §§A–F](ROCM_EXTENDED_AND_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-11.md).|
|1303–1322|[11 Dec prefix master §§0–9](FULL_COMPREHENSIVE_HANDOFF_2026-12-11_PREFIX_REUSE_AND_RETENTION.md); [prefix history §§A–E](ROCM_PREFIX_REUSE_HISTORY_AND_OPEN_WORK_2026-12-11.md), through4a5c7c66.|
|1323–1339|[New 12 Dec complete interval §A–I](ROCM_PREFIX_RETENTION_HISTORY_AND_OPEN_WORK_2026-12-12.md); all17 exact commits throughbc1a38b6, each decision, result, failure/recovery and remaining boundary.|

### 3.1 Historical progress in product terms (read original records)

- **10–22 Oct:** master and original 94-source design aggregate,
  Rust/Nix/CPU BF16/GGUF foundations, Qwen/Gemma semantics, typed
  resources, async, source and state identity, original design register.
- **23 Oct–3 Nov:** actual source-derived forward execution, CLI/device/
  context admission, fabric transition and Q0/Q1/Q2. Read actual
  fabric-vnext-transition and fabric-vnext design/checklists.
- **5–25 Nov:** original populated HIP/27B and CUDA B2/B4/B8,
  GDN/attention, KV/COW/refill and physical completion, original
  prepared regions and minimum Phase1. Original 14/15/18/20/21/
  22/23/24 Nov handoffs, 24/25 Nov foundations and 25 Nov Phase1 exit
  are all in .agents/archive/2026-q4/notes; populated-HIP plan in
  approved archive. Read actual files listed in map.
- **25–28 Nov:** UX-1–11D and polish, common native CLI/TUI/Web,
  selected OA API subsets, async background tasks, transcription/
  translation and text Realtime. Archived UX9B/UX-PM1/OA4B/OA7D/
  UX11D masters retain all accepted/blocked scopes; no full API claim.
- **28 Nov–3 Dec:** bounded PS-F1/F2/F3, native/MCP attach and shared
  controls, grants/receipts, original transfer, reconnect/retirement,
  UI and portable desktop packaging/link work. Preserve independent
  execution verification gaps (including macOS execution).
- **3–10 Dec:** cached decode, full-K/cyclic/staggered projection and
  exact arithmetic, source upload/workspace/RTC/host bottlenecks;
  X2-05/06/07+ native cohort, actual packed attention/GDN/KV, direct
  pages, ordered prefill, QK/PV/probability, flight proof reuse,
  admitted scratch and precise Long attribution. Prior rejected
  grouped PV variants and other negative screens retained, no false
  universal kernel acceptance.
- **11 Dec:** real/numeric workload matrix and actual sustained output,
  64K/80K, 16K cap, explicit host envelopes and bounded wire/
  observation limits; original 0.8B/27B C8 paging and later exact
  kernel stages; user parked kernel optimization at6a0bf4eb. Initial
  FIFO resident prefix plus exact shared-read correction/recovery.
- **12 Dec:** useful LRU/capacity, actual physical pressure eviction,
  cold controls and scoped retirement, repeated/churn baseline,
  first-prefill refresh, rejected stock cold coalescing and projection
  attribution, typed Reference64, selected identical and divergent
  demand, adaptive historical miss placement and measured inherited
  generated-history numerical discrepancy. New full history records
  all steps and controls (not an instruction to replay).

### 3.2 Known preservation limitations

Earlier archives retain the 94-source/13-appendix/three-snapshot
aggregate and original decision register (verbatim recovered bytes
from1b761119:.agents/plans/DECISION_REGISTER.md). The original four
readable source/design objects are preserved under
[October original-design archive](../archive/2026-q4/docs/original-design-2026-10/README.md).
The old rewritten33-node graph, later129/191-source aggregates,
complete70 deleted reports and exact H15 title/evidence were not
recovered by earlier preservation work. Do not invent them. Use
the original register and previous Extended/prefill master §3.1
for the documented limits. This handoff adds no archive move or
duplicate historical bytes. Actual surviving tracked records are
all mapped; Git exact bytes can be read with
`git show <snapshot>:<path>` without a checkout change.

## 4. Current product scope and benchmark baseline

General product status and all outstanding independent delivery
lanes: earlier master §4/8, live full implementation plan and owning
TODOs. Preserve accepted catalog (HF/GitHub/local), run/load,
backend/device placement, live TPS/TTFT, per-layer placement/logs/
debug, native TUI resize/select/scroll/themes, embedded/attached Web,
shared native/SDK/MCP, OA supported text/background/transcription/
translation/Realtime subsets. Preserve CPU-default Nix and native
Cargo GPU options, runtime discovery and packaged platform checks.
No blanket current provider/media/OS parity.

### 4.1 Parked original kernel baseline

At6a0bf4eb preserve selected native original BF16 0.8B C1 contiguous
R512 (qualified context>=8192, actual18432), reference64/ordered64
recurrence, R64/page128 C8 at18432; original2B C1 R512 direct paging
where admitted and C8 R64/page128, earlier R256/R128 fallback;
original27B C1 R128 and qualified C8 R64/page128 context2560/75GiB,
five qualified projection shapes, FFN-down remains stock. Exact
decode, singleton attention, cached GDN, packed QK/PV/probability/
tails and earlier submission/ownership stages are retained. R1024
operator screen not universal route. Wider cohorts, 27B six-head
multiquery, CUDA27B correctness and other missing cells remain open.

Native text context81920, output cap16384, detailed observations512
on prior qualified paths. Actual 2B77824-input state/logit witness,
and original61440:16384 native/vLLM natural EOS5446/5687,
normalized native~3.83x at5446, TTFT55.619/36.985s. No universal
capacity/fit claim. Use exact prior baseline for all results.

Fresh 0.8B native refined R512 C1 ABBA vs optimized vLLM0.33.0
(single measured peer repeat/cell), original frozen corpus,
context18432/device24GiB/host16GiB. All native48 requests/8156
outputs, peer12/2035; five clean lifetimes,44 fixed-call exact,
all13 gate. Prior measured key values:

|Input:cap|Native/vLLM TTFT seconds|Native/vLLM observed post-first ms/token|Native/vLLM equal-output throughput|
|---|---:|---:|---:|
|1024:256|0.158012/0.098308|10.6915/11.2427|1.017x|
|2048:256|0.308117/0.260552|11.0055/14.0543|1.221x|
|8192:128|1.640501/1.802209|12.8640/30.8006|1.749x|
|16384:256|4.908262/4.324974|17.0468/53.4841|1.816x|

Only 8K wins all measured axes; not full parity. Real 8K SDK
projection0.252356s/2346 stock calls, packed QK0.322309s,
PV0.121318s, probability0.072222s; first text1.635870s,
device union1.420714s/complement0.215157s, dispatch105395.
See earlier 11 Dec master and current baseline, numeric grid and
model-execution TODO; don't repeat or erase parked work. Narrow
numerical attribution for generated-history reuse is not reopening
all kernel optimization.

### 4.2 Practical and improved prefix baseline

Original 0.8B/2B HIP V2 R64/page128, context18432, active/cohort8,
24GiB device/16GiB host, actual admitted capacity and same original
BF16/tokenizer. Auto LRU8 (24 roots, 5931270144B reservation) vs
disabled (18 roots,4448452608B), FIFO selectable. Measured real
alternating four histories, churn, warm C8 and Long cap256:
244 requests/16 arms,160/160 exact enabled vs disabled. Repeat
TTFT off->LRU at2K 599->28ms /1187->48ms,8K2960->43/5310->57,
Long7746->56/12333->79. FIFO evicts hot oldest, LRU retains.
2B Long post-first cost26.04->29.63ms/token, overall improvement;
record caveat, not a general decode non-regression. Full report in
[practical baseline](ROCM_PRACTICAL_PREFIX_RETENTION_BASELINE_2026-12-12.md).

Stock C1/C8 arithmetic differs before cache (first observed
projection). Rejected initial singleton coalescing despite savings.
Explicit admitted Reference64 preserves tested singleton digests and
sampled complete state/logits across widths, not stock C8 equality.
Auto remains existing arithmetic, not silently changed. See [shape
attribution](ROCM_PREFIX_SHAPE_ATTRIBUTION_2026-12-12.md).

Same explicit Reference64 accepted identical cold sharing: 2K
C8 steps17408->3072, 8K66432->9536, Long16386:256 actual output
214/121 each and steps132800->18112 /132056->17368. Cold rates
0.8B226.14->373.89/58.15->185.33/34.29->129.06; 2B144.78->216.15/
44.17->108.11/17.27->56.36tok/s. Seven actual waits/hits. Warm
unchanged work. Cancellation, listener stop, one-entry misses,
Auto/disabled and staggered live-decode guard. 234/234 comparisons,
266 requests/14 lifetimes incl Long controls; full13. Exact scope
and data in [production report](ROCM_COLD_PREFIX_PRODUCTION_2026-12-12.md).

Divergent active common frontier: 8K common7054 aligned7040;
pair saves7040, later edit7040, multiple4544/6464 saves11008,
duplicate-group work unchanged17608. Long common14029/aligned14016,
each pair/later saves14016, cap256. 42/42 comparisons,
84 requests/eight lifetimes, six physical arms, engine146/full13.
Post-drain8K pair pages2364->1704 with entries6->7, no freed
VRAM claim. [Branch report](ROCM_BRANCH_FRONTIER_REUSE_2026-12-12.md).

Adaptive historical miss: first edit remains cold, learns7040 or
14016 when actually computed, only if spare logical headroom for
ordinary+extra checkpoint. Later TTFT 8K2883->479/5315->807ms;
Long7821->1609/12686->2351ms. Tight4 skips, matched controls
identical counts/work/occupancy. Fixed75% sparse wins this edit-rich
sequence (first/later6080/6080 vs0/7040) but consumes more entries
before demand; not selected. Unrelated history guard same warm hits.
Latest147 engine/full13 tested overlay, four physical arms and
88/88 matched-control comparisons,161 measured requests/23 graceful
HTTP lifetimes. Separate inherited generated-history7/10 fresh
exact (not counted as new regression or universal acceptance).
Full [historical report](ROCM_HISTORICAL_PREFIX_REUSE_2026-12-12.md)
and companion §§F–G.

## 5. Current implementation map and ownership (read actual source)

These are current code anchors, not instructions to reconstruct
superseded variants. All paths relative to repo root.

|Layer / actual files|Responsibility and important constraints|
|---|---|
|crates/zerogravity-engine/src/state_cache.rs|PrefixSharingScope, PrefixCompatibility, PrefixHit, PrefixCache (bounded VecDeque/semantic weight), PrefixRetention, LRU/FIFO, expiry, longest exact compatible lookup, original-payload record_reuse, eviction/invalidation, publication counter, common_prefix_len and fits_without_eviction. Hint not restorable state. Inspect complete APIs/tests.|
|crates/zerogravity/src/builtins/text/qwen_source.rs and qwen_source/load.rs|Cold QwenServingProfile, original actual source/plan selection, typed retention and projection arithmetic, physical admission and optional capacity. Preserve Auto stock, CUDA original prompt-only behavior and explicit unsupported refusal.|
|crates/zerogravity-core/src/numerics.rs; accelerator/program/source_program.rs; crates/zerogravity-model-qwen35/src/plan/forward.rs and source/binding/window_model/forward_source.rs|Typed ProjectionArithmetic, immutable geometry/reference rows, model-derived invocation and source identity. Actual provider admission and phase/shape semantics.|
|crates/zerogravity-gpu/src/resident_program/text_execution/{cold,execute,cohort}.rs and bf16_projection.rs|Native lowering, admitted Reference64/full-K/ordered FP32, real prefill/decode phase selections; existing bounded observation/diagnostic paths. Prior first observed projection drift not proof of next decode/prefill cause.|
|crates/zerogravity/src/builtins/text/qwen_source/execute.rs|State session/feedback/publication/historical hint; restore_prefix excludes final prompt token, validates complete snapshot key/frontier, fork_shared_prefix and clear feedback, then record_reuse. reference64_prefix_geometry, historical_checkpoint/headroom, retain_prefix, cache_prefix(demanded), cache_completed actual consumed count. reclaim_prefix_slots actual pressure; retain optional on refusal. Cache_completed currently may publish a decode-origin root; this is next numerical boundary.|
|crates/zerogravity-engine/src/model_instance/execution.rs; router/{dispatch,worker,statistics}.rs; router/worker/{prefixes,cohorts}.rs and waves.rs|Executor hooks, original Scheduled/Active/lease, actual consumed and output usage/counters; refresh pristine rows before scheduling, coalesce actual Reference64+scope; inline one-wait dependency, largest future full-chunk common target>=1024, below both private ends, live next-chunk demand, duplicate groups keep suffix producer; fair ageing and independent fallback. Counters not authority.|
|crates/zerogravity-engine/src/router/{prefix_scope,registry,pending}.rs; crates/zerogravity-serving/src/{server,service}.rs and http/; crates/zerogravity/src/{client/listener,serving/facade}.rs|Fresh authenticated listener generation; typed PrefixRequestScope; producer guard travels original queue/active and model-reader lifetime. Stop ingress, join/cancel original protocol tasks, close admission, wait real producers outside locks, purge exact scope in weak original registry. Independent SDK scopes, old reader survives removal. No untrusted request key.|
|crates/zerogravity-gpu/src/resident_inference/{resident_text.rs,resident_text/checkpoint.rs,state_pool.rs}, resident_inference.rs, resident_leases.rs, vendor/cubecl-hip/src/compute/server/indirect.rs|Original complete state snapshot/binding/frontier, identity including actual source/geometry/numerical/layout/state policy/service generation, independent fork/COW, page/vector pool admission/actual release, exact initialized shared Read proofs, no overlapping Writes or speculative reclaim credit. Inspect actual phase/state publication and private readout.|
|crates/zerogravity-cli/src/serve/{mod,canonical}.rs, control_host/settings.rs, tui/settings.rs; crates/zerogravity/src/{models,loading,configuration}.rs and pipelines/document.rs|Shared cold typed settings through CLI/YAML/SDK/config; separate listener auth, explicit Reference64 opt-in, Auto unchanged. No new parallel settings store. Read docs/CLI.md and docs/OPENAI.md.|
|crates/zerogravity/src/builtins/text/qwen_source/load/ragged_decode_tests.rs|Real source tests: native_hip_shared_prefix_fork_matches_replay, native_hip_scoped_prefix_pressure, native_hip_fifo_retention, native_hip_bounded_expiring_retention, native_hip_disabled_retention, native_hip_cold_prefix_producer_lifetimes, native_hip_reference64_prefix_matches_across_widths, native_hip_reference64_branch_matches_replay. Reuse actual domains/readout/fork helpers.|
|crates/zerogravity/tests/support/qwen_hip_http.rs; crates/zerogravity-serving/src/server/runtime_tests.rs; engine router/worker/tests.rs and state_cache.rs tests|Real listener stop/reload/cold prefix retirement, ordinary/background/Realtime and queue/late publication fixtures; cold producer/follower cancellation, common targets/past target/demand cancellation and duplicate group tests; historical common-miss hint no hit/recency. Reuse these rather than new harnesses.|

### 5.1 Selected cold policy, state and compatibility semantics

- Native direct HIP default LRU, FIFO selectable. Entry Auto or0..8
  is upper bound; actual model admission authoritative. CUDA keeps
  existing FIFO/Auto behavior, explicit cap limits entries. Existing
  state root guarantee separate. Positive idle secs lazy monotonic
  expiry at lookup/insertion/pressure, zero off, no timer or clocks
  when off. Cache-only index deletion is not physical reclaim.
  Physical pressure selection is optional bounded scan on actual
  pre-submit capacity refusal and one original retry after real fit.
- Listener prefix_cache default off, authenticated explicit opt-in.
  Fresh process-issued scope each listener. Legacy supplied listener
  key is opt-in only; direct trusted explicit SDK keys unchanged.
  No client-selected sharing/auth. Model settings cold, reload to
  change. Keep independent logical requests and true physical
  completion/retirement. Do not add a second cache or allocator.
- ProjectionArithmetic::Auto or Reference64 separate from retention.
  SDK profile includes both typed fields (Default Auto). Explicit
  Reference64 qualified original Qwen0.8B/2B native HIP V2,
  R64/page128, active/cohort8, aligned context>=16384, authenticated
  full-K/ordered FP32 capability and actual admitted resource fit.
  Refuse incompatible explicit route, no silent contiguous/stock
  fallback. Actual plan geometry participates in resident key; no
  universal deterministic execution or stock equality claim.
- Initial last state-only prompt and actual consumed continuation
  cadence; optional live demanded intermediate exact complete
  chunk. Pristine same-owner scoped Reference64 cold candidate
  can wait once on earlier progressing producer, future aligned
  target>=1024 below both private tails. Same admitted duplicate
  groups keep suffix producer; no future arrival prediction.
  Release at target, original cache lookup/fork; missing/expired/
  evicted/lost/stalled/cancelled producer -> ordinary independent
  work with fair age. No chain, no additional ingress delay,
  original charged active rows only.
- Historical pristine miss learns scalar earlier target from exact
  compatible common prefix, only if Reference64 and no ordinary
  last-prompt redundancy. Headroom for three entries and
  target+2*context weight checked at lookup and publication. It is
  a logical observation, not reservation or physical credit.
  Skip duplicate/insufficient capacity; no eviction just to learn.
  First edit cold; later hit only if real committed root remains.
  Partial hits do not learn yet. Do not extend until decoded-state
  equivalence or exact compatibility/fallback established.

Example public cold settings (illustrative, not permission to load
another model):

```yaml
serve:
  prefix_cache: true
  prefix_cache_policy: lru
  prefix_cache_entries: 8
  prefix_cache_idle_secs: 0
  projection_arithmetic: reference64
  active_per_worker: 8
  cohort_width: 8
  max_context: 18432
```

Use actual canonical CLI/YAML field names in live source; authenticated
API key supplied by existing approved launch mechanism, never store
secrets in docs. Cache-disabled Reference64 retains arithmetic but
does not wait or reuse. Auto is default; no automatic stock change.

## 6. Next implementation boundary — generated-history numerical equivalence

Read companion [§G](ROCM_PREFIX_RETENTION_HISTORY_AND_OPEN_WORK_2026-12-12.md#g-open--generated-assistant-history-decode-origin-vs-prefill-replay)
in full, including the actual two emitted teacher sequences, original
prompt/tokenizer identity, rendered hashes and explicit next witness.
The historical report and raw result arms were independently rechecked
during this handoff.

The concrete current issue:
original8177 raw prompt, cap128/length finish, actual127 consumed
assistant IDs => committed frontier8304. Two followups8330 tokens
restore8304. Assistant interior edit common8239/8241 restores8128,
repeat8320. First turn and all lengths/finish/input hashes identical.
New enabled vs old f5f51439 enabled10/10 exact; both enabled vs
cache-disabled fresh7/10. First differing emitted index9 (0.8B next,
314 vs310), index0 (0.8B sibling,27775 vs3833), index46 (2B next,
35672 vs32). No demonstrated cause yet. Reference64 cross-width
prefill equality is not proof of autoregressive decode-origin
equivalence.

**Do not optimize generated-history cadence, partial-hit learning,
or indexing until this boundary is resolved.** Proposed first unit:

1. Reuse original physical state/readout test rig on X2, same
   approved source/admitted Reference64. Actual teacher sequence and
   same consumed frontier, matched independent roots. Original
   prompt full64 chunks + private49 tail at8177, actual Decode
   consumption of first127 emitted tokens to8304 vs ordinary fresh
   Prefill of exactly same history. Compare same-route repeats,
   actual complete domains and full-vocabulary logits/readout;
   teacher-forced diagnostic only, not an artificial performance
   workload. No added owner.
2. Isolate original prompt-tail boundary vs generated-token phase
   partition with matched-split and actual fresh R64-crossing controls.
   Inspect first differing state at meaningful legal frontiers
   8128/8177/8192/8256/8304/8320/8330 as applicable, actual first
   differing word/producer edge. Bounded original readbacks after
   uninstrumented comparison; avoid altering lowering with
   observation. Distinguish projection, phase recurrence/attention,
   BF16 packing/position, feedback/consumption, and root fork; don't
   assume the same cause as prior C8 projection divergence.
3. Validate fork of decoded checkpoint versus continuing original
   root versus fresh prefill of same followup. If root differs
   before fork, do not redesign COW. Preserve precise source/
   state/numerical/phase identity. Same-token semantic match alone
   is insufficient for an exact continuation under changed schedule.
4. Select a clean exact path using existing provider/plan primitives
   if justified by evidence; otherwise conservative restore
   compatibility/fallback to eligible earlier prefill state or
   recompute. Add only necessary provenance to existing owner/key/
   admission, no second index/allocator. Preserve stock default,
   actual scope, prompt/branch sharing and independent final
   generation. Do not silently accept approximation or claim a
   universal equivalence law. Measure trade-off if fallback lowers
   generated-history hits.
5. Re-run actual three mismatches and exact assistant-edit/repeat
   controls plus relevant existing raw/chat/continuation tests,
   complete-domain/logit and cancellation/pressure/retirement
   coverage as affected. Real original output, natural EOS, exact
   cached and model-token accounting. Guard unaffected Auto/
   disabled and prefill-sharing paths, realistic Medium/Long.
   Assemble gate on current combined build revision; keep source/
   physical evidence scope clear. If exact path not yet established,
   record blocker and bounded fallback. No need to rerun already
   qualified independent earlier physical arms merely for a
   documentation or unrelated build change.

This is a proposed investigation/acceptance boundary, not an
implemented or proven solution. Historical adaptation remains
accepted in its measured comparative scope. No new blanket
kernel/parity campaign, unapproved provider/model or tier work.

## 7. Benchmark and qualification discipline

The user's parked final kernel target is beat optimized vLLM for
each original BF16 0.8B/2B/27B across every admitted real workload
and C1/C8/qualified wider concurrency on TTFT, actual output
throughput and generation cost. No averaged parity or final Short
exemption. Micro is diagnostic, prioritize Medium/Long/Extended.
Preserve actual original frozen inputs, tokenizer/template and
source, numerical policy, resource envelope and natural EOS.
Do not force output or substitute shorter caps. Distinguish
target profile from actual admitted/measured input and cap.

|Family|User target and measured guard cells|
|---|---|
|Micro / Short|32:8, 128:128 (diagnostic/rapid guard, not optimization driver)|
|Medium|1024:128,1024:256,2048:128,2048:256,8192:128; retain 8192:256 when relevant|
|Long|16384:1024 target; original16384:256 guards and historical30720:512/1024 cells|
|Extended|32K/64K family, including 32768:1024, 65536:16384 targets and actual30720/61440 admitted corpus cells; prior61440:1024/16384 guards|

Use numeric baseline and workload README for exact current cells,
original families and actual caps. Earlier 27B cap64/fit results
distinct. For different actual output populations, preserve raw
TTFT and measured throughput, normalize only by actual output and
observed post-first interval to common smaller output; no forced
EOS/cap. For same exact population use actual delivered output /
service window. Observed post-first-text service proxy not
necessarily device ITL. Keep actual decode gaps/fairness/goodput
and physical resource occupancy explicit, no inference from
logical model-token count alone. ABBA/BAAB for repeatability
where feasible; many 12 Dec new comparisons are single-pass
scoped, not broad non-regression or latency/SLO claims.

Cache-off/retention policy comparisons use equal actual resources
and same arithmetic; distinguish disabled original smaller root
inventory from equal enabled capacity. Cache hits intentionally
change cached usage, compare output IDs/text, input/output/
finish, prompt hashes and consumed work, not fabricated throughput.
Report complete/partial/miss, actual avoided prefill, restore/
recompute, cache entry and unique backing observations, live/
pinned/idle/retired, time/pressure. Future matched cached
vLLM/SGLang benchmark separate from ordinary independent-prompt
peer baseline. Full Long:1024 and Extended/27B/physical CUDA
cache qualification still open. No Short-only veto of meaningful
long gains, no hidden correctness relaxation.

## 8. Owning delivery and open work

[Live queue](../plans/TODO.md) and [full plan](../plans/FULL_IMPLEMENTATION_PLAN.md)
remain sole product delivery authority. All actual owning TODOs
and specifications retained and mapped. Do not close or archive
unfinished plans just because one measured slice passed.

|Owner / plan surface|Current boundary (actual TODOs govern)|
|---|---|
|serving-and-speculation / memory-and-streaming|Stage1/2 practical measured scope accepted; stage3 active generated-history exactness or conservative fallback, then generated-history and partial-hit checkpoint placement, actual branch pressure/fairness and index economics. Stage4 parked until improved reuse.|
|model-execution / cpu-gpu-optimization / numerics-and-context / qwen-parity|Parked all-model kernel parity, X2-07–13 remaining, larger fit, exact GDN/attention, Host/Inputs/Conditional, physical CUDA/27B correctness, wider provider/context coverage. Earlier scopes and negative screens preserved.|
|platform-and-release / cli-device-routing / cli-ux|Independent Linux delivery and desktop build/packaging/install smoke/UX; preserve Nix/CI74705206/84a22f35, combined validation caveat. No new deployment; Windows/macOS execution/feature parity separate.|
|programmable-service / pipeline-composition / fabric-vnext / fabric-vnext-transition|Shared original PS/native SDK/MCP and typed control foundation, source/task/graph compatibility, extensions, qualified prepared regions/transfer; keep actual bounded acceptances and unfinished scope.|
|model-acquisition / distributed-execution / multimodal|Original verified acquisition/transport and admission, explicit input authorization, NPU/remote/media/task-QoS contracts; actual later qualifications and holds remain.|
|Closed/icebox/archive|Preserve stable IDs and provenance; old recipe/checklist is historical, not authorization to act. No unauthorized archive relocation. Read actual records from map.|

Stage4 future policy family: simple independently configurable
GPU/UMA/RAM/SSD (optional remote later); FIFO/LRU/monotonic idle
TTL/time, frequency/age/admission, size/reclaimable bytes,
cost/value and only measured ARC/2Q/TinyLFU/GreedyDual etc.
Separate policy rank, admission, placement and physical retirement.
Use existing resource/SDK controls, no policy DSL or new service.
Actual verified promotion/demotion and IO/restore-vs-recompute
economics, transfer/destination peaks, no duplicate UMA credit,
no live authoritative-state eviction. Dispensable cache distinct
from required durable parked sessions. See complete original
retention design §4 and ELASTIC_CONTEXT_AND_RESIDENCY.

## 9. Practical runbook, evidence and closeout

Use current AGENTS.md and existing source/test tools. Approved
original X2 model source identities (verify actual cached content,
do not acquire without authority):
0.8B d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c,
2B 88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52,
27B 98cea13c169310196c4d8a113765f8fe58ab7a7961f0d1be69212c70dba8015e.
Actual approved tokenizer hashes and teacher seed in companion §G.
XDG under abird/zerogravity, actual path resolved per current config.
Original raw frozen Medium corpus tmp/zg-refresh-20261211/numeric-medium,
Long tmp/zg-realistic-bench/selected-workloads; retain original
manifest identities and verify exact bytes if reused/regenerated.

Existing scripts/native-gpu.py, scripts/check.sh, tools/serve-lifecycle.py,
tools/serve-bench.py, tools/serve-compare.py and tools/serve-workloads.py.
Use bounded native jobs and phase selector; example primary L5
validation (subject to observed capacity/current rules):

```sh
nix --extra-experimental-features 'nix-command flakes' develop --no-write-lock-file .#default -c bash -e -c '
  export CARGO_BUILD_JOBS=6 RAYON_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
  bwrap --unshare-net --bind / / --dev-bind /dev /dev -- python3 -B scripts/native-gpu.py --require-private-network -- bash scripts/check.sh
'
```

Do not skip private-netns requirement on connector. Normal warm
primary Cargo target, no target override/pruning. Current dependency
workflow and Nix filesets per AGENTS and docs/DEVELOPMENT.md.
Use `scripts/check.sh --list-phases` / actual --phase options
for bounded recovery. Full gate has source, gpu, cpu, sdk, cache,
references, cpu-product, serving, native-protocol, native-ui,
acquisition, portable-release, tooling. Compile or source-only
is not physical acceptance. Reuse unchanged valid evidence,
rerun affected coverage and assembled required gate after actual
substantial changes; record timeouts/refusals explicitly.
Existing X2 diagnostic build scripts use approved
tmp/zg-resident-upload-next/cargo.toml, existing Nix closure and
RTC worker path; verify present actual host/source, do not assume
historical recipe universally executable. Private loopback setup
must use the existing ownership-verifying harness. Retire every
owned provider and job before closing.

Latest raw evidence root on L5/X2
`tmp/zg-historical-prefix-20261212`: candidate.patch, build.sh/http.sh,
measure/turn/sparse/capacity/tight-control scripts, turns.py,
final-gate.log, X2 build/medium/long/sparse/capacity/tight-control/
turns/turn-control logs and actual result directories, recovery-summary.
All23 latest results/receipts,161 requests, verified in this handoff.
Older roots listed in companion and each durable report, including
original tmp/zg-prefix-reuse-20261211 and all Dec12 slices. Previous
kernel recipe archives in .agents/plans/model-execution/evidence/.
Keep needed raw files with original owners; ignored scratch may be
pruned later under actual rules. Do not invent evidence if missing.
Durable docs preserve decisions, identities, measurements, failure
dispositions and exact witness seeds, not bulk transient build logs.

Closeout: report exact current HEADs, author/execution host,
measured and unmeasured scope, numerical/physical/HTTP results,
actual cleanup and remaining jobs, concrete blockers and next
coherent unit. Signed owned implementation/plan checkpoint; sync
clean existing X2 with verified L5 bundle when safe, no sync over
active unrelated work. Inspect staging/ownership first. Update
live owning TODO and current baseline/handoff, no separate live
checklist. No push, trust, branch/worktree, host change or unrelated
acquisition as a side effect. Historical comprehensive reading is
still incomplete; use the new complete map and older chain to
continue actual orientation, rather than lose it between windows.
