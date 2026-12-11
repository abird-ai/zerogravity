# ZeroGravity — comprehensive beginning-to-present handoff: kernel parity, prefix reuse and retention

**11 December 2026 (Singapore). Source-authoring host L5.**

[Copyable next-agent prompt](NEXT_AGENT_2026-12-11_PREFIX_REUSE_AND_RETENTION.md) ·
[Complete new history, experiments and open work](ROCM_PREFIX_REUSE_HISTORY_AND_OPEN_WORK_2026-12-11.md) ·
[Complete retained-record reading map](READING_MAP_2026-12-11_PREFIX_REUSE_AND_RETENTION.md) ·
[Current baseline](CURRENT_BASELINE.md) ·
[Owning serving checklist](../plans/serving-and-speculation/TODO.md#deferred-prefix-reuse-and-cache-retention).

This is the current continuation entrypoint requested by the user. It
connects the original design and all earlier master/history packs to the
completed 11 Dec kernel campaign, the user's explicit switch to prefix
reuse, the scoped concurrent ownership correction and recovery, and the
next practical retention work. The full earlier bodies and actual
specifications are integral parts of this handoff, not superseded by
their summaries. The history companion covers every commit after the
previous master's runtime snapshot. The reading map enumerates the
surviving records at the inspected source checkpoint, including archive
locations after the quarter-archive migration. No second live checklist,
new acceptance framework, or automatic archive relocation.

## 0. Verified starting point and ownership

At handoff inspection, both existing main checkouts were at
`4a5c7c66a9f04b863b9e3c7d4158caf53c279a69`
(`docs(serving): record recovered prefix retirement qualification`,
reachable ordinal 1322). The latest runtime change is
`56d0bf237bca8c694e99650ca29dd92f77a54ce3`
(`fix(hip): permit exact shared prefix reads in native cohorts`).
The first prefix candidate `9e9a3424` is superseded by this correction.
All original kernel changes through `6a0bf4eb4c5073f0ead9cfd75a6462f7bbab1f7a`
remain accepted and parked, not reverted. The documentation commits
do not create a new measured runtime.

L5 index was empty; unrelated modified files: docs/DEVELOPMENT.md,
nix/checks.nix, nix/cross.nix, nix/native.nix, nix/source.nix. X2 tree
was clean, sampled VRAM276557824B, GPU busy0, KFD owners empty.
A durable X2 job belonging to another invocation was subsequently
observed running (0e6e3cf2-048a-4929-b264-706b272a78a8); neither a
clean tree nor an idle sample grants device ownership. Recheck current
jobs, processes and reservations before any execution. Do not cancel
or acknowledge another owner's job. This handoff launches no physical
run and owns no long-running jobs.

L5 tracking origin/main was `586a04e20bd4f66c728ffb362b0589d1849e89c8`.
Earlier in the user-authorized push attempt, GitHub main was verified
at that commit. The normal /etc/ssl CA link was unreadable in the
connector; an existing installed Nix CA bundle worked for TLS.
Push was blocked by an obsolete credential-helper path and the available
GitHub CLI having no authenticated account. No push was completed, no
force or trust/configuration change made. Reverify actual remote and
authentication only when authorized; do not try alternative accounts
or harvest credentials. Signed local commits are preserved. Signatures
have been created, but allowed-signers principal verification is not
available in the inspected environment; do not alter trust to get green.

**Selected next work:** practical physically byte-bounded, reference-aware
LRU/FIFO retention with useful admitted capacity for several alternating
sessions. Initial FIFO prefix reuse is qualified on the measured HIP
0.8B/2B paths. Milestone 1 remains partially open in the owning TODO for
broader listener retirement/reload and other provider/context scopes.
Do not repeat accepted kernel, sequential reuse or pressure experiments
on the same source merely because an earlier prompt said pending.
No LRU implementation was present in the inspected cache source. A
parallel lane may advance it: recover actual HEAD and preserve newer
legitimate progress before applying anything.

### 0.1 Rules of engagement

- **dotlink---l5 only for source, documentation, plans and test authorship**,
  at /home/pvl/spaces/abird/src/zerogravity. Existing main only. No new
  persistent branches/worktrees. X2 AMD/ROCm and A1 NVIDIA are execution
  and validation only. Historical L5 GPU references are not current
  authorization. Transfer L5-authored code by verified bundle or exact
  temporary execution overlay; undo only that overlay on an appropriate
  clean execution base. Do not originate source edits on X2/A1.
- Read live AGENTS.md, plan index, owning TODO and actual tests first.
  Existing main, unrelated work, staging and original user README/model
  support assets are preserved. Signed explicit-path checkpoints; no
  reset/clean/stash/force/history rewrite or trust changes. No push,
  deploy, publish, tag, model acquisition, spend or host/network change
  without separate appropriate authorization. Previous failed push
  does not authorize arbitrary later publication.
- Work in coherent approximately 30-minute turns, not a milestone for
  each helper. Finish/retire owned jobs before yielding. Check actual
  resource baseline, scope and ownership. Source math and physical
  admission/retirement outrank apparent speed. Reuse meaningful tests;
  no excessive per-helper fixtures, receipts or evidence ceremony.
- Use the mandatory private-network execution harness for local runtime
  tests. Normal declared dependency acquisition is distinct from isolated
  execution; do not invent an offline-only build requirement or bypass
  private network checks. No destructive cleanup of other owners' scratch.

## 1. Complete required reading order

Read actual documents, checking every requested line range and EOF.
The connector may truncate output; use bounded reads and preserve a
short reading-progress record across context windows. A filename
inventory is not orientation. This new handoff was reconciled against
live source/plan status and earlier retained records, not a fresh
line-by-line reading of every historical document. Earlier agents
repeatedly reported incomplete older archival reading. Do not silently
treat it as finished.

1. Root [AGENTS.md](../../AGENTS.md), [planning conventions](../plans/README.md),
   [live plan queue](../plans/TODO.md), [full implementation plan](../plans/FULL_IMPLEMENTATION_PLAN.md).
2. This master §§0–9, [new history and evidence companion](ROCM_PREFIX_REUSE_HISTORY_AND_OPEN_WORK_2026-12-11.md),
   and [complete reading map](READING_MAP_2026-12-11_PREFIX_REUSE_AND_RETENTION.md).
3. Active [prefix reuse/retention design](../plans/serving-and-speculation/PREFIX_REUSE_AND_RETENTION.md),
   complete [serving TODO](../plans/serving-and-speculation/TODO.md),
   [batching and paged state](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md),
   [elastic context and residency](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md),
   complete [memory TODO](../plans/memory-and-streaming/TODO.md),
   [state cache and transactions](STATE_CACHE_AND_TRANSACTIONS.md),
   [failure semantics](INVARIANTS_AND_FAILURE_SEMANTICS.md),
   [memory residency/IO](MEMORY_RESIDENCY_AND_IO.md),
   [async resource commands](ASYNC_RESOURCE_COMMAND_IR.md),
   [scheduler](SCHEDULER_BATCHING_AND_SPECULATION.md),
   [goodput contract](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md),
   [security](SECURITY_AND_RELIABILITY.md), [zero-config/CLI/API](ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md).
   Inspect the actual prefix, resource and actor code in §5.
4. [Previous 11 Dec comprehensive master](FULL_COMPREHENSIVE_HANDOFF_2026-12-11_EXTENDED_AND_PREFILL.md)
   §§0–9, [full prior history](ROCM_EXTENDED_AND_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-11.md)
   §§A–F, [harness recovery](HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md),
   [actual 0.8B attribution](ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md).
   The old pending snapshots are historical; all superseding decisions
   through 4a5c7c66 are covered here and in the new companion.
5. [Current baseline](CURRENT_BASELINE.md) in full,
   [11 Dec numeric grid](ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md),
   [11 Dec original real-workload refresh](ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md),
   [actual workload specification](../../tools/serve-workloads/README.md),
   complete [model-execution TODO](../plans/model-execution/TODO.md) and
   linked specifications. Park—not close—the pending X2-07–13, host,
   inputs, conditional, CUDA27B and platform lanes.
6. Follow the **entire** historical reading chain in the previous master
   §§1–3 and 8, through each dated master/history, original October
   architecture and decisions, all implementation and owning plans.
   The new reading map provides actual paths, lengths and ranges at the
   handoff snapshot so no retained file is missed. Read the complete
   original documents and actual specs, not merely their inventories.
   Earlier NEXT_AGENT prompts and archive recipes are historical, not
   new commands to execute. For older paths moved by 586a04e2 use the
   canonical .agents/archive/2026-q4 location, not duplicate files.
7. Read linked prior-art and relevant retained evidence. Respect source
   and license provenance. Current source and executed evidence resolve
   any stale dated instructions, not the other way around.

## 2. Initial design, engineering and invariant boundaries

The product is a native Rust mathematical engine and common execution
fabric for local real-hardware inference: simple model discovery, verified
acquisition, load, execution, routing, serving and programmable tasks,
with later elastic/distributed/multimodal expansion. Do not turn it
into a Python wrapper, a per-model/per-backend runtime, or a cache
service disconnected from the original execution and ownership model.

The [10 Oct original master plan](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md),
[vision](VISION_SCOPE_AND_PRINCIPLES.md), [original architecture review](../archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md),
[authority reconciliation](../archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md),
and [original decision register](ORIGINAL_DECISION_REGISTER_2026-10-17.md)
retain the founding decisions, alternatives and questions. The register
contains U-001–070, P-001–096 and O-001–074; proposals and questions are
not accepted requirements. The original preserved architecture snapshots
are in [the October archive](../archive/2026-q4/docs/original-design-2026-10/README.md).

- One source-authenticated semantic program and closed prepared regions.
  Model crates own actual source/configuration, tensor roles, position,
  recurrent and attention semantics, and exact rounding/order. Shared
  libraries own model-neutral operators, lowerings, resource and execution
  ownership. Native/compiled/captured variants are lowerings of one
  contract, not alternative semantics. Task/pipeline control is not
  another token scheduler.
- HF/Safetensors primary, separate native GGUF codec; derived formats
  separately qualified. Prefer Q8/F16 for derived use rather than Q4,
  but never substitute quantized weights in the original BF16 baseline.
  Preserve verified source descriptors, exact model/component/tokenizer
  identities, finite consumed values, layout, extents and padding.
  Metadata equality is not proof of physical backing or permission.
- Complete StateRoot/SessionAuthority per logical continuation; causal
  frontier includes every KV, recurrent/GDN and convolution domain.
  Candidate versus committed root distinct. Withheld/cancelled work
  preserves prior. Snapshot/fork/restore preserve source, layout,
  state-domain and authorization compatibility. Last presented token
  need not yet be consumed. Do not publish output before required state
  publication; sampler/RNG/grammar/task state independent.
- ResourceArbiter and original leases price unique physical backing,
  native context, code, prepared workspaces, active/private/retained
  roots, scratch/staging and transfers. UMA driver and host memory
  are not independent sums. Known pre-enqueue refusal may permit bounded
  fallback; unknown submitted work retains original resources until
  completion/quarantine/retirement. No new physical allocator/refcount
  authority for caching or policy. Dropping an index reference is not
  physical reclaim.
- Fair queue/admission, active slots, physical cohort width and step-token
  budgets differ. Do not fake occupancy. Protect active decode service,
  guaranteed credits, cancellation and completion. Separate transport
  backpressure from committed device work. Actual throughput/TTFT and
  goodput must use measured populations and consistent budgets.
- Shared Service/Client/SDK, CLI, TUI, embedded/attached Web, OpenAI
  compatible and native MCP attach to the same original owners. Discovery,
  preview, authorization, acquisition, route and activation remain
  distinct. Typed grants, receipts and original operation identity
  survive reconnect. No silent duplicate service owner on failed attach.
- Architecture v4/v5/v5.1: minimal execution spine, independent
  compute/weight/state placement, verified assemblies, task/QoS and
  media clocks; distributed, NPU, broader multimodal and compiled paths
  have their own staged qualification. Preserve useful future proposals
  without claiming already implemented.
- Clean, robust, intuitive, composable, scalable Rust; static dispatch
  and borrowed views where appropriate. Optimize measured hot paths,
  avoid duplicated math and maintenance debt. Keep useful correct
  dormant primitives after a losing selector; remove losing wiring.
  No fabricated per-helper proof, benchmark padding or forced generation.
  See complete contracts, original traceability and experiment/roadmap
  specifications in the reading map and previous master §2.

## 3. Beginning-to-present chronological continuity

The first surviving Git root is
`be95424837deb7919adf34503db71d27d3ad3adb` (13 Oct); the original
master is dated 10 Oct. Earlier rewritten history is not magically
recovered by this snapshot. The earlier master §3 records continuous
ordinal coverage 1–1302 through `a4f31139`, including the November
foundation/UX/OA/programmable work, December desktop and all intervening
ROCm optimization histories. Its actual linked bodies and companion
appendices remain mandatory. The new companion covers ordinals
1303–1322, every intervening checkpoint, with canonical evidence links.
Use `git show <commit>`, `git diff <base> <end>`, and
`git log --reverse` for exact source or documentation bytes, without
checkout changes.

|Historical period|Delivered direction and full retained chain|
|---|---|
|10–22 Oct|Original architecture, decision register, Rust/Nix/CPU foundations, source identity, Qwen/Gemma model semantics, typed state/resources/async execution. Original specs and master; earlier history ledger.|
|23 Oct–3 Nov|Source-derived execution, CLI/device/context, fabric transition, bounded Q0/Q1/Q2. Read fabric-vnext-transition and fabric-vnext design, decisions and TODOs.|
|5–25 Nov|Populated native HIP/27B, CUDA B2/B4/B8, GDN/attention, KV/COW/refill, original resource, admission and completion boundaries, minimum Phase1 exit. Archived 14–25 Nov handoffs and populated-HIP plan retain each step.|
|25–28 Nov|UX-1–11D and polish, native TUI/Web shared authority, actual OA supported subset, background jobs, learned audio/transcription/translation, text Realtime. Archived UX/OA handoffs retain actual scopes; no blanket API parity.|
|28 Nov–3 Dec|Bounded PS-F1/F2/F3, native/MCP attach, original transfer operations, safe reconnect and retirement, attached UI and portable desktop foundations. Nov29/30 masters/history and Dec3 desktop master/history.|
|3–8 Dec|Linux cached decode, shared full-K/cyclic/staggered projections, exact arithmetic, prefilling/submission, source upload and provider workspace economics. Dec6/7/8 masters/history.|
|8–10 Dec|X2-05 source/window transfer and X2-06 wider cohorts, X2-07 ordered regions, exact attention/GDN/KV and direct pages, actual Long attribution, rejected grouped PV variants, borrowed flight/access proofs and bounded GDN scratch. Dec9/10 masters/history and evidence.|
|11 Dec through a4f31139|Real/numeric workloads, bounded response lifetime, output capacity1024/16384, context64K/80K, caller-owned host envelope, real sustained-output and C8 attribution. Previous 11 Dec master/history and recovery/attribution records.|
|11 Dec b3b6e196–6a0bf4eb|Scoped 0.8B/27B C8 paging and profiling; exact projection, small-model decode, singleton attention, cached GDN IEEE, R256/R512, packed QK, temporal PV/probability, exact tails. New companion and all 11 Dec entries in CURRENT_BASELINE.|
|11 Dec 9e9a3424–4a5c7c66|User switches to staged cache work. Sequential multi-turn reuse, physical partial-page COW, scoped HIP concurrent exact-read correction and retirement recovery. New companion, live serving TODO and current source.|

**Preservation limitation:** the original 94-source/13-appendix/three-
snapshot aggregate survives in the October archive. Earlier preservation
work did not recover the rewritten 33-node graph, later 129/191-source
aggregates, complete 70 deleted reports or exact H15 title/evidence.
These omissions are explicitly documented by the original register and
previous master §3.1. Do not invent them. All currently tracked surviving
records are reachable through the reading map; keep authorized archive
paths rather than moving or cloning them back into live plans.

## 4. Current product and parked performance baseline

Scope is qualified paths, not universal support. The original product
continues to expose catalogue/discovery (HF/GitHub/local), run/load,
backend/device, live TPS/TTFT and placement, logs/debug, native TUI
mouse/resize/selection/scroll and Dark/Light/Auto, attached Web and
control/SDK/MCP. Preserve CPU-default Nix, full native Cargo builds,
runtime discovery independent of compile features, desktop maintenance
and existing public APIs. Detailed status: previous master §4 and live
owning plans. Linux ROCm then CUDA then Vulkan remain the general order;
user has temporarily switched the active lane to cache work.

- Native original BF16 0.8B: selected C1 contiguous R512 (qualified
  context>=8192 selector, actual comparisons context18432), reference64
  and ordered64 recurrence, original cold fallback and no automatic
  singleton paging expansion; C8 R64/page128 scoped original 0.8B
  at context18432. Small-model native exact decode projection, compact
  singleton attention, cached GDN, QK/PV/probability and wide terminal
  paths are selected. R1024 is operator-screen only.
- Native original BF16 2B: selected C1 R512 direct paging where qualified,
  earlier R256/R128/contiguous fallback; C8 R64/page128. Explicit wider
  C16/32/64 evidence is scoped and not automatic universal fit.
- Original BF16 27B: native HIP C1 R128 context2560/75GiB and qualified
  C8 R64/page128 context2560/75GiB; common exact wide stock projection
  selector for five shapes, FFN-down remains stock. Six-query-head
  multiquery prefill not broadly qualified. Separate CUDA27B correctness
  gap; do not count it as ROCm performance or cache result.
- Native text context capacity81920, output cap16384, detailed observations
 512. Actual 2B 77824-input state/logit comparison and ordinary
 61440:16384 native/vLLM natural-EOS outputs5446/5687; normalized native
 ~3.83x at 5446, TTFT55.619/36.985s. No universal capacity/fit assertion.
 0.8B/2B large-context results and host allowances remain explicit in
 CURRENT_BASELINE. Page route observation support None is not producer ITL.
- Preserve qualified CPU GGUF, original CUDA, bounded Vulkan GGUF/musl/RADV,
  Gemma4 text/audio, supported OA endpoints, release and desktop evidence.
  Wider source/model/media/architecture/provider parity, general UMA,
  Windows/macOS execution and later Metal remain separately scoped in
  owning TODOs. Do not infer universal compatibility from build support.

### 4.1 Parked kernel checkpoint, fresh 0.8B peer

At `6a0bf4eb` native refined R512 ordinary C1 ABBA, context18432,
device24GiB/host16GiB, original frozen inputs/caps, all48 native requests
8156 output, and fresh optimized vLLM0.33.0 12 requests/2035 output.
Five lifetimes clean,44 fixed-call checkpoints exact, all13 workspace
phases passed. The peer arm is single measured repeat per cell.

|Input:cap|Native/vLLM TTFT s|Native/vLLM observed post-first ms/token|Native/vLLM equal-output throughput|
|---|---:|---:|---:|
|1024:256|0.158012/0.098308|10.6915/11.2427|1.017x|
|2048:256|0.308117/0.260552|11.0055/14.0543|1.221x|
|8192:128|1.640501/1.802209|12.8640/30.8006|1.749x|
|16384:256|4.908262/4.324974|17.0468/53.4841|1.816x|

Only 8K wins all three observed axes. Different outputs normalized;
8K actual equal384 outputs. 8K SDK actual projection total0.252356s,
2346 stock calls (1536 narrow fallback removed), packed QK0.322309s,
PV0.121318s, probability0.072222s; first text1.635870s, device
union before first1.420714s, complement0.215157s, dispatch105395.
No fresh kernel campaign after the workstream switch. Other singleton
TTFT deficits, 2B C8 1K,27B C8 Standard and FFN-down are tracked in
model-execution TODO; no all-grid parity. Do not resume kernel work
without respecting the user's active prefix/retention priority.

## 5. Current prefix implementation and exact ownership

Read the complete design and current checklist. Initial design at
66768f3a was a bounded scan FIFO, CUDA paged prompt-only reuse and no
native HIP sharing. Current state:

- `PrefixCache<U,T,K>` is in crates/zerogravity-engine/src/state_cache.rs:
  VecDeque, longest exact compatible prefix, max_entries/max_weight,
  checked semantic metadata, duplicate replacement and FIFO eviction.
  Lookup is immutable and clones the payload; **no LRU yet**. Weight
  here is semantic accounting, not physical reclaimable bytes.
  PrefixSharingScope supports caller IDs and fresh process-issued IDs in
  disjoint namespaces. A listener, not arbitrary request data, owns scope.
- crates/zerogravity/src/builtins/text/qwen_source/{load.rs,execute.rs}:
  HIP V2 direct-paged model-local cache retains up to two roots within
  existing 2*active+2 physical envelope; bounded semantic weight and
  host metadata admitted. Optional cache allocation may miss on resource
  pressure. Preserve CUDA's accepted cadence and limits. Contiguous
  unsupported paths miss. restore_prefix matches the prior prompt without
  its last token, validates payload frontier/identity, forks independent
  root and clears feedback. Retain useful state-only prompt checkpoint
  and successfully consumed completed history; not every intermediate
  root, not unconsumed emitted token. A completed cache insert may fail
  without changing already published successful response.
- crates/zerogravity-engine/src/model_instance/execution.rs and
  router/{worker.rs,dispatch.rs}: scoped executor hooks, exact remaining
  prompt and generated history, completion and cancellation. Request
  fields/IDs do not confer sharing scope. Keep actual consumed frontier
  across re-rendered/retokenized conversation history, including delimiters.
- crates/zerogravity-gpu/src/resident_inference/{resident_text.rs,state_pool.rs},
  resident_inference.rs and resident_leases.rs: complete snapshot/fork,
  original immutable leased backing, private COW writes, original root
  capacity and page/vector owner. GPU cache reference does not become
  authoritative sole copy of an active/suspended continuation.
- `56d0bf23` changes resident_leases.rs, resident_program/text_execution/cohort.rs
  and vendor/cubecl-hip/src/compute/server/indirect.rs: exact repeated
  initialized Read of same original lease/range legal; distinct
  overlapping views and overlapping Write forbidden; actor table
  repeat only same managed read claim/stream/range, disjoint writable
  table and original per-slot guards. No weakened alias, COW, completion
  or numerical contract.
- crates/zerogravity-cli/src/serve/{mod.rs,canonical.rs}, args.rs,
  control_host and typed document/configuration/TUI settings expose
  authenticated `--prefix-cache` / `--no-prefix-cache` and
  `serve.prefix_cache: true`. Default off; configured API key required,
  fresh trusted scope per listener; preserve existing public controls.
  Read listener shutdown/invalidation in actual client and service code.
- Existing tests in qwen_source/load/ragged_decode_tests.rs:
  `native_hip_shared_prefix_fork_matches_replay`,
  `native_hip_scoped_prefix_pressure`. Keep these actual tests, not a
  new independent memory/ownership oracle.

### 5.1 Measured scope and recovery

2B C1 R512/page128 and 0.8B eight-slot R64/page128, context18432,
device24GiB/host16GiB: six sequential cache-off/on responses per model
matched text/counts/finish; four lifetimes clean. Repeated 2063-token
prompt reuses2048; 2B TTFT424.4→34.7ms, 0.8B614.5→24.6ms.
2B history extension2078/2084 tokens reuses consumed history,
430.3→33.4ms; next chat2057/2077,433.9→36.2ms. 0.8B next chat
615.0→25.5ms, same2057/2077. Both chat continuations reuse15 consumed
generated tokens; one 0.8B extension naturally EOS with zero output
and no TTFT, completion616.3→23.6ms. Edited unrelated history misses,
unauthenticated request refused. These sequential numbers are not
concurrent C8 throughput. Physical partial-page 127+17 token fork
on both models exact all domains/full logits, immutable cached state
and independent sibling, page/vector pool idle and successful shutdown.

Concurrent original 0.8B/2B active8/cohort8 R64/page128/maxappend64
pressure tests on 56d0bf23: eight readers reached first token before
clearing cache; seven siblings completed with each reused2048, one
independently cancelled per model; natural total per sibling93/104.
Occupied pages300→288 on invalidation; after readers/late inserts retire
and old scope clear, zero occupied pages. Rotated scope and unrelated
history miss; cold/warm/recomputed singleton text/counts match. No
general schedule-invariant numerical claim. Alternating histories
miss under two-entry FIFO because prompt and completed continuation
of one history can consume both slots. This is the measured impetus
for practical retention.

All13 workspace phases covered by recovered evidence: initial source/
GPU and CPU scheduler counter failure; isolated test and full CPU
recovery passed; CPU/SDK/cache/references/CPU product/serving/native
protocol/UI/acquisition passed on 9e9a3424, timeout entering portable
release; rerun affected source/GPU and remaining release/tooling on
shared-read correction, nine unchanged phases reused. Earlier wrapper
observed +2MiB (274460672→276557824B) after successful pressure tests,
KFD0/busy0. Not a proven leak or exact return to original baseline.
Recovered pressure tests on 56d0bf23 both pass (18.69/30.64s), each
returns exactly to its newly sampled starting276557824B, KFD0/busy0,
zero occupied pages, no further incremental accumulation. Earlier
difference unresolved; never reset the device or relabel it away.
4a5c7c66 records this recovery. Broader listener retirement/reload,
fresh CUDA/27B/larger-context and cached-peer comparison open.

## 6. Next coherent implementation unit — practical eviction/retention

The [ordered design](../plans/serving-and-speculation/PREFIX_REUSE_AND_RETENTION.md)
and live [serving TODO](../plans/serving-and-speculation/TODO.md#deferred-prefix-reuse-and-cache-retention)
are the single owners, not this snapshot.

1. Recheck actual source/HEAD/jobs, especially other LRU/capacity work.
   Do not restart completed recovery. Close concrete remaining
   invalidation/retirement issues in the same substantial retention
   unit where safe. No kernel math changes required.
2. Add simple reference-aware **LRU** default, retain deterministic FIFO
   selectable. Recency updates only after a successful complete-state
   fork, not on mere matching, failed/withheld restores or inspection.
   Keep stable ties, bounded metadata, small typed controls and ordinary
   Auto capacity; optional idle expiry only if useful. Do not design
   a policy DSL or introduce radix just to implement LRU.
3. Solve the observed two-root churn: useful additional retained
   checkpoints through existing cold physical admission, preserving
   original active/private candidate guarantees. Price actual vector/
   page backing and host metadata/incoming peaks. Capacity policy ranks
   cache objects; original owner is sole physical truth. Distinguish
   shared, active/in-flight, pinned, exclusive, charged idle pool and
   actually reclaimable/retired bytes. Never use Arc::strong_count alone
   as proof; never grant credit before actual release. Pressure must
   produce real progress, bounded miss/recompute/refusal or deferral,
   not reclaim loops. No second root allocator or reference ledger.
4. Scope eviction is not permanent authorization revocation. In-flight
   requests may hold the immutable reader or make late inserts.
   Rotate/retire old scope, fence/join original producers and clear after
   they retire. Preserve active continuation even if index drops its
   reference. Qualify listener stop/replacement/reload, disabled cache,
   incompatible identity, edited history, cancellation and unknown
   completion. No privacy shortcuts or tenant sharing by token equality.
5. Real original BF16 0.8B/2B alternating sessions and hot older history
   under churn, FIFO versus LRU at identical actual admitted capacity.
   Compare repeated/branching histories, actual cache hits/reused/model
   computed tokens, TTFT and fair goodput, page/vector ownership and
   retirement before/during/after pressure. Keep cold and cache-disabled
   performance intact. Include 27B and CUDA where independently
   qualified and fit, without delaying initial useful local product.
   Matched cached vLLM/SGLang comparison where available; do not use
   ordinary independent-prompt baseline as cache comparison.
6. Run the existing actual fixed-state/COW/pressure suite, focused policy/
   resource regressions and assembled workspace gate. Reuse unchanged
   evidence, rerun affected coverage, inspect source and actual results.
   Commit scoped signed implementation/plan updates and verified X2
   bundle only when safe for other owners; record unmeasured cells.
   Continue in coherent ~30-minute turns.

Remaining order: (3) better prefix reuse after practical retention
works—measure radix/hash/scan, sparse complete checkpoints, branching,
in-flight shared producer and fair cache-aware scheduling; (4) better
retention per tier—GPU/UMA/RAM/SSD and optional authorized remote,
FIFO/LRU, time/TTL, LFU/ageing/admission, size/reclaimable bytes,
cost/value, later adaptive/exotic ARC/2Q/TinyLFU/GreedyDual etc only
with measured benefit. Policy, admission, placement and physical
retirement separate. Admit transfer/destination peaks, verify immutable
replicas before releasing original required state. Never sacrifice
decode service to IO or double-count UMA capacity. Dispensable prefix
cache is different from authoritative parked continuation durability.

## 7. Benchmark and qualification discipline

The final kernel goal remains beat optimized vLLM per original BF16
0.8B/2B/27B on every admitted workload at C1/C8 and qualified wider
cohorts, all TTFT, equal-output throughput and generation cost.
No averaged parity, no Short final exemption. See workload README
and numeric grid for complete formula, original frozen prompt families
and recorded historical caps.

|Workload family|Input target: output cap|
|---|---|
|Short diagnostic|32:8,128:128|
|Medium|1024:128,1024:256,2048:128,2048:256,8192:128,8192:256|
|Long|16384:256,30720:512,30720:1024|
|Extended|61440:1024,61440:16384|

Real work drives decisions; Micro32/8 and Short128/128 useful fast
diagnostics, not dominant optimization target. Preserve actual input
extents, prompt hashes, tokenizer/template, active/cohort and device/
host allowances, natural EOS, complete usage/finish. No forced cap or
shortened substitutes; distinguish refused/unfit, missing, unmeasured
and measured losses. 27B earlier cap64 comparisons remain distinct.
Same original sources. vLLM0.33.0 optimized X2 comparator is not
bitwise oracle. For unequal actual outputs anchor smaller observed
population and estimate only longer arm by observed post-first
intervals; maintain real TTFT, dispatch/backlog and overhead. ABBA
or BAAB; raw values and exact scopes retained. Post-first-text cost
is service proxy, not producer ITL. Device union vs complement, not
additive inclusive host waits. Cache experiments separate cold/off,
FIFO/LRU and hit/miss/pressure scopes; record reused and computed
tokens, actual unique/retained/pinned/retired bytes and IO/recompute
economics when applicable. No inferred speed factor from tokens alone.

## 8. All owning product work remains tracked

Root plan queue and complete implementation plan own general delivery.
The [reading map](READING_MAP_2026-12-11_PREFIX_REUSE_AND_RETENTION.md)
lists every live plan/specification; read all relevant TODOs and
previous master §8 for older phase statuses. Do not close or archive
unfinished work as part of handoff.

- Serving/speculation and memory/streaming: active user-selected
  prefix/cache work; older batching, direct-paged/elastic context,
  speculative/graph, persistence and tiering contracts retained.
- Model-execution, CPU/GPU optimization, numerics/context:
  parked kernel parity/remaining X2-07/08/09/11–13 and larger fit,
  GDN/packed attention, host/inputs/conditional, CUDA27B correctness,
  backend expansion and original evidence.
- Platform/release, CLI/device-routing/CLI-UX: independent desktop
  build/release, packaging, discovery/placement and user-facing
  maintenance; no new release or deployment here.
- Programmable service, pipeline composition, fabric-vnext and its
  transition: original PS/native SDK/MCP, typed control, extensions,
  exact prepared regions and compatibility; qualified parts preserved,
  incomplete work not reactivated by an old historical prompt.
- Model acquisition, distributed execution, multimodal: original
  immutable source/transport, remote, NPU, media, task/QoS and verified
  assemblies; explicit holds and pending input authorization remain.

## 9. Practical runbook, evidence and closeout

Use current AGENTS.md and earlier master §9. Current physical models on
X2 (approved cached original HF snapshot digests; verify actual source):
0.8B d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c,
2B 88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52,
27B 98cea13c169310196c4d8a113765f8fe58ab7a7961f0d1be69212c70dba8015e.
Respect XDG root and actual host/model authorization. Existing tools:
scripts/native-gpu.py, scripts/check.sh, tools/serve-lifecycle.py,
tools/serve-bench.py, tools/serve-compare.py and tools/serve-workloads.
Use `scripts/check.sh --list-phases` for recovery. Typical L5 gate
(subject to observed resources and current rules):

```sh
nix --extra-experimental-features 'nix-command flakes' develop --no-write-lock-file .#default -c bash -e -c '
  export CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
  bwrap --unshare-net --bind / / --dev-bind /dev /dev -- python3 -B scripts/native-gpu.py --require-private-network -- bash scripts/check.sh
'
```

Normal primary target, no override or pruning. Existing X2 diagnostic
build scripts use prepared Cargo config tmp/zg-resident-upload-next/cargo.toml
and original approved Nix closure/RTC worker; verify availability and
current source before reuse. Do not blindly apply stale overlays.
Use prior exact owner/lifecycle harness, independently sample GPU/KFD
and physical/page/vector counters before/after. New sources only L5.
Bundle transfer verify length/hash where needed and fast-forward clean
existing execution checkout; no sync over live source overlay or other
owners. Inspect jobs to terminal exit and only acknowledge owned ones.

Key raw evidence: L5/X2 tmp/zg-prefix-reuse-20261211 and
tmp/zg-prefix-pressure-20261211; latest X2 retirement-recheck.log,
08-retirement-recheck.log,2b-retirement-recheck.log. Full current
durable conclusions and prior failure dispositions in companion and
live owning TODO/baseline. Raw ignored scratch can be pruned by its
owner later; confirm existence and do not treat a listed filename as
proof of availability. Earlier recipe archives are retained under
model-execution/evidence. No source snapshot or artificial receipt
per helper; preserve genuine necessary evidence and its scope.

On each closeout report actual HEADs, author/exec host, measured scope,
tests/phase coverage, any known gaps, failures/refusals/neutral variants,
actual resource retirement and remaining jobs. Update live owning TODO
and baseline/handoff at a coherent signed checkpoint, preserve other
work. No upstream push or trust change without authorization.
