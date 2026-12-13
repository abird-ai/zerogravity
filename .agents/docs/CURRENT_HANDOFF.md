# ZeroGravity — current handoff

Updated: 13 December 2026 (Singapore). Source checkpoint:
`e7c448e5ac5e0ce4efcbb284335414f5bbb411c7`.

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
| Dec 11–13 | User parked kernel optimization at `6a0bf4eb` and selected practical prefix reuse and retention. Resident stages 1–3 qualified in measured scope, then explicit RAM/SSD placements and conservative restore selection. Latest source `e7c448e5`. |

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

### Immediate next coherent unit — not yet run

1. Measure heterogeneous short/medium/long independent and shared
   prefixes under equal actual capacity, existing LRU/FIFO, natural EOS.
   Compare actual retained backing, evictions, recomputation, TTFT and
   output identity. Distinguish logical replacement from real physical
   pressure. Preserve existing default and original numerical identity.
2. Reuse `resident_text/retention.rs` bounded subset gains (at most eight
   roots, 256 masks). Count only unique complete vector/page backing
   covered by eligible cache-owned references; skip active/escaping
   readers. Fit actual demand and remaining admitted bytes, then retire
   through original owners, reobserve and retry once on prelaunch
   Capacity. Do not introduce another allocator, cache index, reference
   ledger or speculative credit.
3. Qualify size/reclaimable-byte selection only where a measured policy
   beats current cold order at the same physical limits. Then
   recompute-value, frequency/admission/scan resistance and adaptive
   independent tier policies. Preserve simple controls and qualified
   fallback. Wider contexts/models/backends and authoritative parked
   continuations remain separate gates.

Prepared, syntax/digest-checked but unrun L5-authored measurement:
`tmp/zg-heterogeneous-retention-20261213/{measure.py,http.sh,private.sh}`
on L5/X2. Same H3e candidate CLI, verified source/tokenizers, seven
histories with input lengths 16386,122,2063,8145,8197,1044,8180; shorter/
longer pair shares aligned8128. Six entries, resident target2,
RAM128MiB/SSD512MiB, context18432, active/cohort8, device24GiB/host16GiB,
Reference64, no TTL, natural EOS cap128. Compare 13 requests/arm plus
warmup. Counterbalance policy order by model. This is a retention
diagnostic, not the canonical Long output benchmark. See scratch
`tmp/zg-context-recovery-20261213/continuation.md` for exact invocation
and earlier H3e artifact paths; scratch is optional evidence, not
required project architecture or a second live queue. Reconstruct from
the retained corpus/design if it expires. Do not run a GPU without
fresh ownership/capacity checks.

## 5. Performance, correctness and remaining work

Prioritize Medium, Long and Extended contexts over tiny-request
scores; keep Short fast iteration. The [actual workload policy](../../tools/serve-workloads/README.md)
owns 13 numeric input:output-cap profiles and corpus identity.
Use real natural EOS, actual observed output, TTFT and useful throughput,
true token timing where available, explicit concurrency/cache/capacity.
Equal-output normalization is an estimate, not a measured run.
Source-real fixed-identity replay, independent reference/model quality,
HTTP usage and physical lifecycle are distinct gates. No broad
cached-vLLM, 27B retention, CUDA/Vulkan or 64K+ parity claim from H3e.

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

Last observed during context recovery: L5 and X2 clean at e7c448e5,
L5 15 ahead of tracked bc1a38b6; X2 has older tracking ref.
A1 clean at ancestor a6744b12, no need to synchronize for ROCm.
X2 c6:00.0 idle 283406336B VRAM, empty KFD; A1 RTX4060 9MiB/8188MiB,
idle. No outstanding durable jobs. These are past observations,
not permission to launch or proof of present free capacity.
Recheck live HEADs, ancestry, index/worktrees, source/fixture identity,
jobs/build/device owners, RAM/disk/VRAM before any execution. Keep
other owners and their jobs untouched.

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
