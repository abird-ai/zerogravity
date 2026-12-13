# ZeroGravity — current handoff

Updated: 13 December 2026 (Singapore). Accepted runtime: H8c
`67dc232d`, reuse-aware tier placement. H8d is a measured negative
screen; this documentation checkpoint changes no runtime.

**This is the sole repository-wide continuation guide.** It replaces all
dated handoffs, next-agent prompts, reading inventories and historical
continuation prefaces. It does not replace the technical contracts or the
owning plans. Read the live source and applicable tests before changing a
path; do not reconstruct a previous working tree from a historical note.

## 1. Start here

1. [AGENTS.md](../../AGENTS.md) — binding engineering, host, ownership,
   authorization and verification rules.
2. [Full implementation plan](../plans/FULL_IMPLEMENTATION_PLAN.md) —
   current roadmap and dependency order.
3. [Plan queue](../plans/TODO.md) — priorities, ownership and open work.
   Read the entire relevant owner TODO, design and directly applicable
   source/evidence before implementing. Read other contracts when their
   boundaries change; no compulsory rereading of retired packs.
4. [Performance baseline](CURRENT_BASELINE.md) — actual measured scopes,
   current comparison method and negative-result navigation.

Latest user instructions, live source and actually executed qualification
outrank dated records. The owner TODO is the only detailed checklist.
The [retired context index](../archive/2026-q4/RETIRED_CONTEXT.md) gives
exact historical Git references when earlier rationale or evidence is
needed. No generated handoff, parallel TODO, per-file receipts or repeated
history inventory is required.

## 2. Product and architecture

Build one Rust-owned, modular AI execution fabric, composable from
individual kernels to distributed systems. Achieve competitive real
serving and exceptional eligible hardware/model specialization, without
sacrificing portable correctness or approachable local usage. This is a
measured goal, not a universal performance claim.

- One authenticated source and semantic model definition. Source tensor
  identity, geometry, quantization, tokenizer/processor, adapters, task
  and numerical contract are explicit. Native HF/Safetensors and GGUF
  are primary; ONNX and compiled regions are optional, not a second
  runtime or prerequisite for native execution.
- One source-bound ModelProgram/ForwardPlan and prepared execution
  contract; typed region, value, shape, layout and state effects.
  Lowering and specialized kernels have no per-token semantic
  interpreter tax. Reuse proven native primitives and libraries.
  A closed mathematical region, native ModelAssembly and application
  TaskPipeline are different scopes. Provider capabilities and actual
  numerical qualification govern substitution at a legal boundary.
- One TaskCoordinator/SessionAuthority and independent immutable
  StateRoots with private proposals and complete-domain publication.
  Physical providers own execution and actual completion, not
  publication. Never retry an uncertain/submitted failure as another
  provider. Scope, state, source and arithmetic compatibility precede
  every prefix hit, replay, fork or placement.
- One physical ResourceArbiter and original lease/backing owners;
  immutable readers, paged/contiguous state, COW, tiered residency,
  transfers and scratch have distinct lifetimes under that authority.
  Actual reusable pool backing is not freed VRAM. Unknown completion
  retains handles and charge, fences affected owners, and never
  authorizes timed reclamation or device recovery.
- One shared engine/fair scheduler and Service/SDK control plane.
  The public facade and independent serving library, CLI, TUI, Web
  and MCP use the same native authority. Distinguish cold policy,
  capability, queue admission, session residency, physical step fit,
  logical commit and external delivery. Extend typed media clocks,
  task loops, transport and distributed placement through existing
  ownership seams, not parallel engines.

Core contracts: [engineering specification](../../docs/ENGINEERING_SPECIFICATION.md),
[vision](VISION_SCOPE_AND_PRINCIPLES.md),
[reference architecture](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md),
[minimal execution spine](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md),
[composition](COMPOSITION_AND_EXTENSION_CONTRACTS.md),
[compiler/task](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md),
[state](STATE_CACHE_AND_TRANSACTIONS.md),
[memory](MEMORY_RESIDENCY_AND_IO.md),
[invariants](INVARIANTS_AND_FAILURE_SEMANTICS.md),
[numerics](NUMERICS_QUALITY_AND_BENCHMARKS.md),
[security](SECURITY_AND_RELIABILITY.md),
[structure/naming](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md).
The [original decision register](ORIGINAL_DECISION_REGISTER_2026-10-17.md)
preserves user decisions separately from proposals and open questions.
[Prior-art policy](prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md):
retain attribution and licenses, use our own mechanism/contract names;
no foreign inference engine hidden behind native APIs.

## 3. How the current baseline was reached

| Period | Accepted direction and surviving scope |
| --- | --- |
| Oct 10–17 | Original semantic/compiler design, neutral V3, minimal V4 single-publication spine, optional region providers, topology/routing, V5/V5.1 media/tasks. Packaging and CPU source truth preceded physical GPU work; original Qwen small models progressed through actual source operators, resident execution, shared immutable weights and explicit acquisition. Preserve independent numerical/context limitations and failed hardware/allocator experiments. |
| Oct–Nov | One source identity and actual ownership; model/CPU/GPU, generic engine, facade, platform and serving crates; shared control; Fabric S0–S3/F0–F4 and scoped Q0–Q2 transition accepted. Retired cold-catalog migration did not show useful contention. Deferred model/context/quant/task/transport work belongs to its original owner; migration did not qualify the entire design. |
| Nov 24–28 | Shared closed-region/native provider, prepared physical bindings, state and completion foundations; UX-11D CLI/TUI/Web/serving exit accepted on qualified paths. Populated HIP, source and CUDA scopes remain separately bounded. |
| Nov 29–Dec 3 | PS-F1/F2/F3 common programmable-service foundation accepted. SDK/native attachment, retained operations, authenticated CPU-region and checkpoint contracts; independent later MCP/transport/authoring/composition lanes. Desktop packaging/portability foundational checks delivered; defer further Windows/macOS parity. |
| Dec 5–11 | Linux ROCm first: native rocBLAS/packed GDN, resident source upload, workspace, compact feedback, paged state, wider prefill/decode, ordered attention and measured scheduling/ownership improvements. Keep negative experiments and reusable dormant primitives. Actual matched workload baselines, 64K/80K positional fit and limited sustained generation; not complete model/context/concurrency parity. |
| Dec 11–13 | User parked kernel optimization at `6a0bf4eb` and selected practical prefix reuse and retention. Resident stages 1–3 qualified in measured scope, then explicit RAM/SSD placements and conservative restore selection. H4 feasible SSD placement, H5–H7 resident replay-value policies and H8a nearby RAM restore and H8b survivor-aware and H8c reuse-aware placement accepted in measured scopes. |

Read the [Fabric transition acceptance](../plans/fabric-vnext-transition/TODO.md),
[programmable-service TODO](../plans/programmable-service/TODO.md),
[model execution](../plans/model-execution/TODO.md),
[numerics](../plans/numerics-and-context/TODO.md) and
[platform](../plans/platform-and-release/TODO.md) for exact accepted
and incomplete scopes. The measured [execution history](../plans/model-execution/evidence/PERFORMANCE_HISTORY.md)
and domain evidence retain the tested decisions rather than repeating
the old checkpoint narratives here.

## 4. Active work — prefix reuse and retention

The [ordered serving checklist](../plans/serving-and-speculation/TODO.md#deferred-prefix-reuse-and-cache-retention),
[prefix contract](../plans/serving-and-speculation/PREFIX_REUSE_AND_RETENTION.md)
and [local tier design](../plans/memory-and-streaming/LOCAL_PREFIX_TIERS.md)
are the implementation owners. The existing kernel work remains parked.

Accepted native HIP original BF16 Qwen3.5 0.8B/2B scopes:

- Practical bounded resident prompt/multi-turn reuse, LRU/FIFO and lazy
  TTL, actual vector/page pressure retirement, independent root/COW,
  listener-scoped authorization, reload/cancel/late readers.
- Reference64 is a separate admitted arithmetic identity. Canonical
  aligned prefill roots enable bounded active identical/divergent
  prefix sharing and historical adaptive learning (including partial
  hits). The decode-origin versus fresh-prefill discrepancy is inherited
  arithmetic behavior; `9bca78e2` constrains reusable roots to canonical
  prefill. Preserve the conservative fallback; do not describe private
  decode continuation or generated history as generally reusable.
  Evidence at `9c08ab50` and `731d1b31`.
- H1/H2: exact native host images, opt-in idle GPU→RAM placement,
  immutable upload reuse, one bounded selected fair-prefill live RAM
  promotion using existing idle backing. No general live demotion,
  fresh backing during promotion, automatic pool trim or UMA credit.
- H3a/H3b: explicitly owned anonymous SSD extents, actual checked byte
  quota/free floor and digest; idle-only SSD spill/restore with original
  scope/Ready authority. No live disk IO, durable session persistence,
  or cross-device restore.
- H3c/H3d: both small models 60/60 paired exact HTTP outputs in the
  recency/TTL/mixed study (120 requests/12 lifetimes). LRU saves 8192
  steps in the measured serial trace. Competing restore frontiers
  at 8192/16320: 180/180 logits, 60/60 all-state checks exact;
  nearby resident64 wins, SSD512+ wins, middle crossover depends on
  context/model. No universal size or cost heuristic.
- H3e `e7c448e5`: only opt-in idle SSD at canonical aligned Reference64
  8192..16320 can prefer an eligible resident root within one 64-token
  chunk. Both models 188/188 full logits, 68/68 full states, physical
  guards and 12/12 matched HTTP outputs exact. TTFT 0.8B 146.828→63.798ms,
  2B 160.356→130.669ms; one extra64-token replay avoids disk restore.
  No general decode/throughput win, default or kernel change.
  All 13 workspace phases passed across original and same-source
  resumed runs. See [H3e qualification](../plans/memory-and-streaming/evidence/ROCM_CONSERVATIVE_TIER_SELECTOR_2026-12-13.md).

- [H4 heterogeneous backing and feasible local placement](../plans/memory-and-streaming/evidence/ROCM_SIZE_AWARE_PLACEMENT_2026-12-13.md):
  both models LRU/FIFO26/26 exact, LRU saves16384 steps at equal
  capacity. Eight physical pressure arms pass; independent singleton
  costs320 replay vs254, shared ancestor singleton costs192 vs254.
  Reject unconditional fewest-victim selection. Idle SSD feasibility
  fix20/20 exact HTTP pairs, same work, occupied3168→2412 pages
  (94.5MiB capacity), host/disk charge increases; <1% single-trace
  wall cost. Both physical guards and all13 final workspace phases
  pass. No net UMA saving, default/pressure/kernel change.

- [H5 bounded recompute-value retention](../plans/memory-and-streaming/evidence/ROCM_RECOMPUTE_RETENTION_2026-12-13.md):
  explicit resident-only Reference64 policy; no default change. Real
  page/vector pressure and exact replay select surviving-compatible
  marginal work (independent254, shared254→192, vector128→64).
  Both models84/84 exact HTTP policy comparisons,126 requests/six
  lifetimes. Recompute saves23488 steps vs LRU,39872 vs FIFO, with
  higher peak occupied pages4704→5376 at equal admitted capacity.
  Hot short F2/F3 lose hits; frequency/admission remains necessary.

- [H6 bounded reuse protection](../plans/memory-and-streaming/evidence/ROCM_PROTECTED_RECOMPUTE_RETENTION_2026-12-13.md):
  explicit resident Reference64 `recompute-protected` adds one
  Boolean per entry and half-capacity second-use protection. Actual
  hot-short pressure replay384→320; pinned fallback and exact retry.
  Both models150/150 exact comparisons,200 requests/eight lifetimes.
  H5 first21 work improves2048, both hot-short misses removed, long A
  preserved, peak occupied5376→4704 pages. Extended25 phase shift
  regresses5120 steps vs recompute because scanned X8K must replay.
  Keep both opt-in, no default or kernel change.

- [H7 publication-aware aging](../plans/memory-and-streaming/evidence/ROCM_AGED_RECOMPUTE_RETENTION_2026-12-13.md):
  explicit resident `recompute-aged`, no new per-entry metadata.
  Recent protection preserved; stale-pressure replay384→128.
  Strict admission screen448→512 with four repeated refusals:
  reject unconditional lower-value admission. Both models232/232
  exact,290 requests/ten lifetimes, original H6 controls unchanged.
  First25 saves8192 vs H6,3072 vs H5; full29 saves3072 vs H5.
  Peak occupied5376→4704 pages, hot F/G, long A and shifted X hit;
  old D later misses. All13 gates pass. No default/kernel change.

- [H8a independent tier costs and nearby RAM restore](../plans/memory-and-streaming/evidence/ROCM_NEARBY_RAM_RESTORE_2026-12-13.md):
  existing opt-in idle SSD aligned8192..16320 can prefer nearby
  RAM64 after resident miss, original Ready/capacity fallback.
  Both models342 full logits/114 states exact, guards passed.
  Natural target28/28 exact, +64 steps, SSD restores3→1, first
  and repeated E faster, occupied pages2412→3180, disk charge
 242614272→121307136B. Mixed six-entry controls/candidate exact,
  one demotion/no restores or spills. Combined144/144 paired,
 230 requests/ten lifetimes. All13 gates. No tier eviction change.

- [H8b survivor-aware full-cache placement](../plans/memory-and-streaming/evidence/ROCM_FULL_CACHE_PLACEMENT_2026-12-13.md):
  one-insertion FIFO/LRU conservative survivor view, no early eviction
  or future quota credit; demotion and spill revalidate exact survivor.
  Actual4 native arms release192 pages/one vector, retain through
  actual admission, refuse imminent transfer, exact6 restores.
  Both models144/144 paired,144 new requests/six lifetimes.
  Mixed6 work/cached unchanged, peak4704→4608 occupied pages,
  RAM restores0→2, SSD0→3; small F off-tier TTFT increases.
  Nearby8 unchanged; all13 gates. Original defaults unchanged.

- [H8c reuse-aware placement](../plans/memory-and-streaming/evidence/ROCM_TIER_PLACEMENT_VALUE_2026-12-13.md):
  existing reuse Boolean, exact successful restore only, cold
  logical order unchanged. GPU rank by reuse/unique reusable bytes;
  optional SSD spill excludes reused RAM, smallest sufficient
  unrestored image. Eight physical ranking arms, original guards.
  Rank-only58/58 screen rejected: extra LRU spill, same hot-F disk.
  Refined144/144 exact,144 requests/six lifetimes, mixed work and
  peak occupied4608 unchanged; RAM2→5/SSD3→0 restores, later F
  faster; final occupied higher. Nearby8 work preserved; all13 gates.

- [H8d successive-admission spill screen](../plans/memory-and-streaming/evidence/ROCM_SUCCESSIVE_ADMISSION_SPILL_SCREEN_2026-12-13.md):
  two-admission survivor horizon passes native refusal and positive
  movement guards; all13 gate phases,144/144 exact pairs. All
  observed placement/work unchanged; same unused LRU spill.
  Reject selector, keep original H8c source and defaults.

### Immediate next coherent unit — repeated idle restore promotion

1. Measure actual repeatedly restored RAM roots (H8c short F),
   resident backing gain/cost and original physical idle fit.
   Compare exact output/work, TTFT, placement and actual quotas.
   Qualify promotion only when repeated reuse and admitted backing
   justify it; retain original Ready and one-transfer boundary.
2. Unused spill remains an economic gap; two-admission horizon
   was neutral. Revisit only with concrete evidence of a useful
   decision, not an arbitrary longer forecast or speculative credit.
3. Independent per-tier eviction, wider adaptive policies,
   contexts/models/backends and parked continuations remain open.
   Original defaults and kernel park remain.

Use H8c accepted runtime and H8d report; no duplicate handoff.

## 5. Performance, correctness and remaining work

Prioritize Medium, Long and Extended contexts over tiny-request
scores; keep Short fast iteration. The [actual workload policy](../../tools/serve-workloads/README.md)
owns 13 numeric input:output-cap profiles and corpus identity.
Use real natural EOS, actual observed output, TTFT and useful throughput,
true token timing where available, explicit concurrency/cache/capacity.
Equal-output normalization is an estimate, not a measured run.
Source-real fixed-identity replay, independent reference/model quality,
HTTP usage and physical lifecycle are distinct gates. No broad
cached-vLLM, 27B retention, CUDA/Vulkan or 64K+ parity claim from H3e/H4.

After the selected retention lane, return to Linux ROCm kernel and
matched serving parity, CUDA, Vulkan, then optional compiled providers;
independent ready lanes follow the queue and actual shared ownership.
Keep the incomplete model, numerical, elasticity, residency, provider,
SDK/MCP, transport and platform requirements in their owners.
Retain actual failed/missing cases, not stale "next" instructions.
The local Renoir/gfx90c launch hold and cancelled recurrence remain;
no automatic device recovery. Public CUDA graph serving remains Native
where the measured additional graph lifetime cost was not justified.
No repeat of rejected cold-catalog left/right or loss of dormant reusable
kernel candidates.

## 6. Operational checkpoint and validation

Canonical checkout: `/home/pvl/spaces/abird/src/zerogravity`.
L5 alone authors source, docs, tests, runners and execution overlays.
X2 AMD/ROCm only and A1 NVIDIA only execute/validate. Existing main
checkouts only; signed commits, explicit owned paths. Protect the
user-authored root README, unrelated work/index, source inputs and
other owners. No reset/clean/stash/history rewrite, new branches/
worktrees, unauthorized push/deploy/tag, trust/privilege/host changes,
new model downloads or other spend. Ordinary declared build dependency
acquisition follows AGENTS.md, with standard configured trust.
Transfer exact L5-authored bundles or owned overlays to execution hosts,
not source edits or upstream push as transport.

Last recovery: H8c exact signed commit `67dc232d` was already
synchronized, all13 phases and144/144 comparisons revalidated.
H8d exact overlay fully tested, all13 and144/144, then rejected and
reversed (only owned patch). X2 returned to283406336B idle VRAM,
busy0, empty KFD/extent directory; A1 untouched. Recheck current
HEADs, worktrees, identity, owners and resources before execution.

Use normal warmed main target, actual Nix environment when required,
and private-network harness per AGENTS.md. Reuse valid exact-source
evidence; batch changes and finish relevant real model/physical/
failure/serving checks and complete assembled gate before acceptance.
Record exact changed paths, results, blockers and scopes in the
owning plan; update this handoff only when the continuation boundary
changes. Aim for a coherent signed checkpoint within ~30 minutes,
with owned jobs retired. Documentation-only changes do not rerun
unchanged model/GPU qualification.

## 7. Continuing from another session

Use this prompt; there is no separate dated next-agent document:

> Take over p/abird/zerogravity at the canonical L5 checkout. Read
> AGENTS.md, CURRENT_HANDOFF.md, FULL_IMPLEMENTATION_PLAN.md and the
> live plan queue. Read the selected owner TODO/design/technical
> references and actual affected source and evidence. Reconcile live
> checkouts, jobs and resource ownership; do not replay completed
> phases or trust dated snapshots. Proceed with the currently ordered
> authorized unit, preserving the one native engine and existing
> source, state, numerical, physical completion and safety contracts.
> Author only on L5; X2 ROCm and A1 CUDA execution only. Verify
> meaningful real behavior and retire owned jobs, then sign only the
> owned checkpoint. Do not push without explicit authorization.

This handoff is a compact continuation, not a new grant of authority.
Original pre-rewrite history already had documented missing records;
the consolidation preserves every retired tracked text at its exact
Git reference, not a claim to recover material previously lost.
