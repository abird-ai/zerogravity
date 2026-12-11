# ROCm real workloads and flight-boundary optimization — complete new history and open work

10 Dec 2026, accepted runtime `418f49f736c136f42d094cd32bae57c1f85ed0a8`. [Master](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-10_FLIGHT_BOUNDARY.md)
· [Starting prompt](NEXT_AGENT_2026-12-10_FLIGHT_BOUNDARY.md) · [Live baseline](CURRENT_BASELINE.md).
Complements the entire [previous direct-paged companion](ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md).
Earlier ordinal1–1276 and original October design/decision preservation
limits remain integral. This record maps every subsequent commit,
actual measurement/decision and live remaining scope. No runtime
selection or new work queue arises merely from this handoff.

## A. Every checkpoint after 388ca2ed (ordinal1276)

### 1277 — 13a443bf docs(hip): attribute C8 Long and preserve promising QK screen

Full source reference: `13a443bfd8a6891920ca5c6209c7ffb7ea10a780`. Original diff and provenance: `git show 13a443bfd8a6891920ca5c6209c7ffb7ea10a780`.

```text
M	.agents/docs/CURRENT_BASELINE.md
A	.agents/docs/ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md
A	.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/qk-page-writer.patch
M	.agents/plans/model-execution/TODO.md
```

### 1278 — 5bc2cb8a perf(hip): select exact paged QK tile scheduling

Full source reference: `5bc2cb8aa5fa56a23e1620346e3db0fe4290f0a4`. Original diff and provenance: `git show 5bc2cb8aa5fa56a23e1620346e3db0fe4290f0a4`.

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md
M	.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md
M	.agents/plans/model-execution/TODO.md
M	crates/zerogravity-gpu/src/hip/ordered_attention.hip
```

### 1279 — fd6695ed docs(perf): prioritize realistic context workloads and reopen scoped candidates

Full source reference: `fd6695ed68397b40724ea2a60bcc23a1d2804e14`. Original diff and provenance: `git show fd6695ed68397b40724ea2a60bcc23a1d2804e14`.

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md
M	.agents/docs/NEXT_AGENT_2026-12-10_DIRECT_PAGED_LONG.md
M	.agents/docs/PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md
A	.agents/docs/REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md
M	.agents/plans/README.md
M	.agents/plans/model-execution/TODO.md
M	AGENTS.md
M	tools/serve-workloads.py
M	tools/serve-workloads/README.md
```

### 1280 — 1d552119 perf(hip): select scratch-bounded GDN lane tiles

Full source reference: `1d552119da86130ecd8c27a8be01dc18f0dccfcd`. Original diff and provenance: `git show 1d552119da86130ecd8c27a8be01dc18f0dccfcd`.

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md
M	.agents/plans/README.md
M	.agents/plans/model-execution/TODO.md
M	crates/zerogravity-gpu/src/resident_program/text_execution/cohort.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/cohort/gdn.rs
```

### 1281 — 4278f453 perf(hip): select paged R512 with exact wider projection tails

Full source reference: `4278f453796e84119647c4af59fa2022356cb702`. Original diff and provenance: `git show 4278f453796e84119647c4af59fa2022356cb702`.

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md
M	.agents/plans/README.md
M	.agents/plans/model-execution/TODO.md
M	crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas/full_k.rs
M	crates/zerogravity/src/builtins/text/qwen_source/load.rs
```

### 1282 — e8ffb77b docs(perf): refresh realistic ROCm and vLLM baselines

Full source reference: `e8ffb77b180d4b69d0379408ad18dd21ba365634`. Original diff and provenance: `git show e8ffb77b180d4b69d0379408ad18dd21ba365634`.

```text
M	.agents/docs/CURRENT_BASELINE.md
A	.agents/docs/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md
M	.agents/plans/model-execution/TODO.md
```

### 1283 — 6c5925b4 docs(perf): localize native HIP page binding overhead

Full source reference: `6c5925b4571baee98704d1a734910d15e32babb1`. Original diff and provenance: `git show 6c5925b4571baee98704d1a734910d15e32babb1`.

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md
M	.agents/plans/model-execution/TODO.md
```

### 1284 — c269dae7 docs(perf): isolate HIP staging fences and flight boundary costs

Full source reference: `c269dae7c78a3581a43e00d4b0b76c7b52e6f08f`. Original diff and provenance: `git show c269dae7c78a3581a43e00d4b0b76c7b52e6f08f`.

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md
A	.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/coalesced-serial-tables.patch
M	.agents/plans/model-execution/TODO.md
```

### 1285 — fa45f8cf perf(hip): reuse borrowed cohort validation and physical union proof

Full source reference: `fa45f8cf33a83961828b6815054bc06d4f77fb07`. Original diff and provenance: `git show fa45f8cf33a83961828b6815054bc06d4f77fb07`.

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md
M	.agents/plans/model-execution/TODO.md
M	crates/zerogravity-gpu/src/resident_inference/resident_text/hip_cohort.rs
M	crates/zerogravity-gpu/src/resident_program/forward_source.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/cohort.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/cohort/attention.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/cohort/gdn.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/execute.rs
```

### 1286 — 0a08902a perf(hip): reuse borrowed cohort state accesses

Full source reference: `0a08902a6f863ee327d348489937aaa458cc63a0`. Original diff and provenance: `git show 0a08902a6f863ee327d348489937aaa458cc63a0`.

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md
M	.agents/plans/model-execution/TODO.md
M	crates/zerogravity-gpu/src/resident_inference.rs
M	crates/zerogravity-gpu/src/resident_inference/resident_text/hip_cohort.rs
M	crates/zerogravity-gpu/src/resident_leases.rs
M	crates/zerogravity-gpu/src/resident_program/forward_source.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/cohort.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/execute.rs
```

### 1287 — 426cf95f perf: consolidate resident and device ledger indexing

Full source reference: `426cf95f1f6482dbbd07fb822e11cf9a9407c6e8`. Original diff and provenance: `git show 426cf95f1f6482dbbd07fb822e11cf9a9407c6e8`.

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md
M	.agents/plans/model-execution/TODO.md
M	crates/zerogravity-core/src/device_events.rs
M	crates/zerogravity-core/src/device_events/backing.rs
M	crates/zerogravity-core/src/device_events/backing/tests.rs
M	crates/zerogravity-gpu/src/resident_leases.rs
M	crates/zerogravity-gpu/src/resident_leases/foreign_provider.rs
```

### 1288 — 418f49f7 perf(hip): retain admitted packed GDN scratch across flights

Full source reference: `418f49f736c136f42d094cd32bae57c1f85ed0a8`. Original diff and provenance: `git show 418f49f736c136f42d094cd32bae57c1f85ed0a8`.

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md
M	.agents/plans/model-execution/TODO.md
M	crates/zerogravity-gpu/src/resident_program/text_execution/cohort.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/cohort/gdn.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/layout.rs
```

## B. Detailed chronological result and decision concordance

Read the actual linked sections in full. These are the preserved
detailed records, not summaries to substitute for their contents.
All raw timings retain actual model, geometry, budget, cap,
population, completion and diagnostic scope.

|Phase|Complete original source record|Raw X2/L5 run directory and retained experiment|
|---|---|---|
|Direct paged predecessor and R4/R2|[Prior master](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md), [prior complete history §§A–F](ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md)|zg-direct-paged-selection*, zg-paged-cohort, zg-prompt-lifetime, zg-grouped-long; [previous source archive](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md)|
|QK attribution and isolated QK selection|[Actual C8 trace, QK-only screen, BAAB, medium follow-up and ordered replay](ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md); CURRENT_BASELINE headings actual C8 Long trace and QK trade-off|zg-c8-long-attribution and zg-qk-shape|
|Workload policy and reopening|[Full user policy and historical retest review §§1–4](REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md); [workload generator policy](../../tools/serve-workloads/README.md); [compounding review](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md)|zg-real-workload-policy/explicit and default; old corpus zg-realistic-bench/selected-workloads|
|Scratch-bounded GDN tiles|[CURRENT_BASELINE GDN subsection](CURRENT_BASELINE.md#10-dec--x2-07-scratch-bounded-gdn-lane-tiling-on-real-prompts), model-execution X2-07 and retest A follow-up|zg-gdn-retile/{probe-14336.log,tight-abba.log,serving/,state-A.log,state-B.log,clean-ba.log,clean-serving/,full-gate.log}|
|R512 and exact projection tails|[CURRENT_BASELINE R512 subsection](CURRENT_BASELINE.md#10-dec--x2-07-r512-direct-paged-prefill-and-exact-projection-tails), model-execution X2-07, retest B follow-up|zg-r512-paged/{abba.log,serving/,tails.log,refined-baab.log,refined-serving/,state-256.log,state-512.log,tight.log,full-gate.log}|
|Fresh comparator and device/host attribution|[ROCM_REAL_WORKLOAD_BASELINE §§ primary matched HTTP, current native physical attribution, fresh vLLM diagnostic, additional singleton, gap intersection](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md)|zg-refresh-20261210/{matrix.jsonl,pairs.txt,primary.log,secondary.log,native-c1,native-c8,vllm-c8,provider-specific lifecycle dirs}|
|Actor and table-binding localization|[Host submission follow-up](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-actual-host-submission-and-page-binding-10-dec), full actor A/B and page substages|zg-host-enqueue/{A,B,detail}/run.log; build/probe/replay scripts|
|Staging fences, coalesced tables and actual flight boundary|[Staging follow-up and boundary attribution](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-staging-fences-and-coalesced-serial-tables-10-dec)|zg-table-coalesce/{A,B,clean-serving,trace-A,trace-B,boundary}, clean-ba.log; unselected source archived|
|Borrowed validated cohort proof|[Complete selected and residual record](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-borrowed-cohort-validation-and-one-physical-union-proof-10-dec)|zg-flight-plan/{serving,abba.log,state-A.log,state-B.log,A.log,B.log,compare.txt,boundary,full-gate.log}|
|Borrowed access list|[Complete selected and residual record](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-reuse-borrowed-state-accesses-throughout-hip-cohort-preparation-10-dec)|zg-borrow-access/{serving,abba.log,state-B.log,A.log,B.log,compare.txt,boundary,full-gate.log}|
|Compact ledger indexing|[Complete selected and residual record](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-compact-canonical-resident-and-device-ledger-indexing-10-dec)|zg-ledger-index/{serving,abba.log,state-B.log,A.log,B.log,compare.txt,boundary,full-gate.log,remaining-gate.log}; measured vs final teardown refinement|
|Retained GDN scratch arena|[Latest allocation and retention record](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-retain-the-already-priced-packed-gdn-arena-10-dec)|zg-workspace-reuse/{allocation,probe.log,serving,abba.log,state-B.log,A.log,B.log,compare.txt,boundary,tight.log,full-gate.log}|

The baseline contains the full measurements (including different
native/vendor output lengths, individual rates and state scopes).
Previous master §3 plus its companions preserve the earlier design
and implementation intervals. Every post-388ca2ed production change
has an exact landing Git diff; raw profiler CSV, model sources and
binaries are execution-host artifacts, not checked into Git. The
new archive is a recovery aid, not a new acceptance manifest.

### B.1 Retest review — retain distinctions

Review [REAL_WORKLOAD_PERFORMANCE_REVIEW](REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)
in full, including A–F and conditional portable/other-backend list.
The review recovered actual opportunities originally scoped by tiny
workloads: smaller GDN lane tiles and exact R512/projection tails
have now been selected. Other surviving prefill producer/placement,
wider projections and isolated attention subgroups still need a
meaningfully changed measured hypothesis. Graph capture legality
and mixed-arrival work are distinct. Correct dormant shared
primitives may be retained without selecting an inferior consumer.
Actual geometry/source/arithmetic failures remain correctness holds.
True same-geometry losses and superseded native kernels are not
blind retry candidates.

### B.2 Original benchmark and fit context

Current real workload policy, source-valid headroom and exact
fixture counts in master §4.3 and the policy doc. Cross-provider
baseline at4278f453, not the current latest runtime. Later native
ABBA cap64 through Standard/Extended/Long; latest physical
normal/reverse SDK traces are not HTTP, and physical active union
and overlapping elapsed host spans must not be added together.
No new 0.8B/27B/CUDA/Vulkan claim from the later host optimization.

## C. Shared execution architecture — what changed, what did not

### C.1 QK, GDN, and singleton region

Direct compact page128 is the original physical state/append
contract, not a second cache. Page address tables and guards
retain original leases through actual completion. QK isolated
page-pointer hoist and four-score writer preserve exact reduction
and writes. Whole-tile grouped prefill remains narrow. GDN lane
tiling chooses largest admitted prepared power-of-two >=2 with
serial fallback, retains independent roots and ordered64 carry.
R512 singleton is scoped to qualified original2B long-paged
admission; exact original provider reduction through all tails
65..512 (only authenticated listed geometry), original R256/R128
fallback. Wider capacity is not a license to change math.

### C.2 Flight preparation and ledger

Live path: resident_inference/resident_text/hip_cohort.rs takes
original bound calls/roots, starts candidate attempts and private
COW state, admits actual output/feedback, prepares source-owned
CohortBuffers, queues the original slot, builds canonical access
list, submits the actual flight, retains source scopes, executes
and waits original readback/Ready, then prepares/publicizes whole
domains. Candidate bindings are borrowed, not cloned; collect
source and geometry validated original lease/access pairs once.
Cold owner-bound plan retains maps, exact invocations, roots and
extra scratch; one complete physical union proof before submit.
At actual launch require exact original armed-flight access
coverage and native capability, not a replacement proof.

Core device_events.rs/backing.rs plus resident_leases.rs and
resident_leases/foreign_provider.rs implement original namespace,
generation, backing alias, init-read, writer/readers, pending
pins, cancellation, fault/uncertain completion and retirement.
Compact sorted original access positions retain caller order
for handles; owned canonical event access vector validates
all entries before mutating pins. Live lease/backing point maps
are HashMap; ordered event/model semantics remain. Original
duplicate, unknown, same-backing overlapping and fenced rejection
preserved. Cold close compacts unused map capacity only after
original close proof. No permanent request-specific proof cache.

### C.3 Retained workspace and liveness

One model-owned OnceLock retains the original full packed GDN
scratch lease lazily only after original physical reserve+actor
check succeeds, and only when the conservative cold bound
(priced configured roots, max mandatory cohort extensions,
full arena and two feedback packets per session after other
optional immutable storage) covers it. The original physical
lease remains charged; add its extent back only to the tile
availability calculation to avoid counting it twice. The
original serialized model workspace and actual armed flight
pin the entire lease with Write access. Exact active subviews,
no escaped readout/root, no independent alias ownership.
Smaller/tight/non-retention routes keep actual per-flight
reservation and largest fitting tile down to2/serial fallback.
Unknown completion retains/quarantines original owner, not
early reuse; retirement drops the one Cold owner and arena.
No new general scratch cache, source/geometry selector,
admission bound or mathematical change.

Actual two Long waves (339 laps each):521 of522 nonempty GDN
reservations reuse the single81986048B arena, exactly one
original full reservation. Per wave251 R64/C8,5 R64/C4,
4 R64/C2,1 R2/C2;78 decode calls no arena. Original probe
Long mandatory.246102301s, optional1.057416920s; candidate
normal.378224726/.000660526s, reverse.008031821/.000573938s.
Workspace allocation1.387569→.392041/.022589s; some actor
elapsed shifted into body entry (.221→.703/1.246s). Boundary
5.715511→5.137736/5.125773s, gap8.543073→7.984364/8.067489s.
Separate trace observations; do not subtract all inclusive
waits as wall-clock savings. Tight14256MiB actual Standard
98 laps/32 nonempty reservations (40993024B), all retention
ineligible,8 complete/512 tokens/91501 forward dispatches.
Fallback smoke only. Clean ABBA is the matched performance
result. All13 phases and actual lifecycle qualification pass.

### C.4 What the neutral diagnostics established

Actor placement and table coalescing reduced counts or inclusive
waits without a reproducible real serving win. Existing staging
retirement waits overlap actual useful device work; APU
max_bytes_count16 is intentionally conservative (32 previously
hung). Keep it. Adjacent DtoH→HtoD intervals localize the real
flight-boundary overhead, not exact causal attribution to a
single function. Host gap and substage counters are inclusive;
they are not independently additive to GPU execution. Native
prepared HIP graph capture remains explicitly rejected by
current backend; no change or qualification of that contract.

### C.5 Qualification and recovery

The established actual C8 Long full-state oracle uses original
eight distinct prompts truncated16017,250×64+17 and following
decode; complete state/readout at1024/4096/8192/16000/16017/16018,
all48 comparisons, withheld terminal preserves prior root.
Retained control can be reused for unchanged path. Actual SDK
normal/reverse waves are eight original ragged prompts cap64,
380 ordered calls per wave,397642 forward dispatches,512 outputs.
Compare phase, readout, ordered membership, frontier and token
extents, not only visible decode width. Reversing arrival order
changes the same five lanes in accepted controls and these
qualified candidates; shape invariance remains open (X2-09).
Existing physical/state/ownership/serving checks and final
13-phase workspace gate are sufficient; no new ceremony.

When interrupted, first inspect actual HEAD, dirty and staged
paths and owned durable job status/logs. Recover completed
work; do not restart a successful job because a response
was lost. Gate deadline: resume only outstanding phases on
unchanged source; distinguish failures, refusals, timeouts,
unexecuted work. Acknowledged spools may be gone; read retained
logs. Verify no owned live job, exact overlay reversed, original
GPU idle baseline, signed coherent commit, verified bundle sync.

## D. All pending work and original plan ownership

Master §§6–8 and [live top queue](../plans/TODO.md) plus all
actual owner-specific TODOs are authoritative. X2-01–06 bounded
foundations accepted; X2-07–13 remain open. Latest residual,
priority and resume conditions in master §6 and live
model-execution queue. No new broad graph, streaming or model
acquisition permission. Prior sections are not a task backlog
to blindly replay. Original CUDA27B numerical gap, other host/
input/conditional items, Linux-first platform priority and
desktop/release maintenance remain separate. Original
programmable/multimodal/distributed and architecture contracts
are not erased by the current ROCm campaign.

Read every relevant specification and actual TODO, including
nested archives and non-Markdown frontiers. The complete lane
map is master §8.2, the inventory below enumerates original
records. Never check off a whole plan on a scoped performance
milestone. Use normal declared dependency acquisition before
the mandatory private-network execution harness; no unapproved
model weights, trust, purchases or host changes.

## E. Retained source and execution artifact navigation

Current accepted runtime: `418f49f736c136f42d094cd32bae57c1f85ed0a8`; source-authoring L5;
X2 executed on existing main, A1 execution only for NVIDIA.
The current accepted X2 CLI is `tmp/zg-workspace-reuse/candidate-cli`. The retained measured control is `tmp/zg-ledger-index/candidate-cli` (426cf95f hot path, before cold map-compaction refinement); the original latest full state and SDK controls are under zg-ledger-index, and final candidate state/replay/trace under zg-workspace-reuse. Exact actual source represented by 418f49f7. Use current source and verify artifact provenance before new experiments.

The [previous Long variants](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md)
and [new flight-boundary source recipes](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/README.md)
are actual original source snapshots for review/reproduction. Read
the base/overlay assumptions and reconcile actual source first.
Scripts contain historical closure and scratch paths, not portable
installer commands. A selected runtime is represented by Git, not
by applying archived overlays. A losing or neutral alternative is
not a pending implementation. Archived recipes are inert text;
they are not part of production or test discovery.

Large raw logs, profiler traces, provider receipts, binaries and
source/model caches remain in their original host-local dirs, as
listed in the detailed records. They are not required to survive
forever; report if an artifact is missing rather than silently
manufacture replacement evidence. The important original numerical/
ownership decisions and measured scopes are tracked. No credential,
machine key, weights or private data should be copied into history.

## F. Complete surviving design/history/plan record inventory

All previously tracked source/specification/history files remain
intact. The following index is a navigation snapshot, not a new
evidence checklist. The original design archive and old history
companions record the known unrecovered historical documents;
do not claim those missing bytes have been reconstructed. For
authoritative latest inventory use `git ls-files .agents/docs
.agents/plans .agents/prior-art .agents/research docs`.


### .agents/docs (239 records)

- [`.agents/docs/ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md`](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md)
- [`.agents/docs/ASYNC_RESOURCE_COMMAND_IR.md`](ASYNC_RESOURCE_COMMAND_IR.md)
- [`.agents/docs/COMPOSITION_AND_EXTENSION_CONTRACTS.md`](COMPOSITION_AND_EXTENSION_CONTRACTS.md)
- [`.agents/docs/COST_MODEL_AND_AUTOTUNING.md`](COST_MODEL_AND_AUTOTUNING.md)
- [`.agents/docs/CURRENT_BASELINE.md`](CURRENT_BASELINE.md)
- [`.agents/docs/CURRENT_HANDOFF.md`](CURRENT_HANDOFF.md)
- [`.agents/docs/DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md`](DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md)
- [`.agents/docs/DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md`](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md)
- [`.agents/docs/DEVICE_KERNEL_AND_CODEGEN.md`](DEVICE_KERNEL_AND_CODEGEN.md)
- [`.agents/docs/DISTRIBUTED_PARALLELISM.md`](DISTRIBUTED_PARALLELISM.md)
- [`.agents/docs/DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md`](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md)
- [`.agents/docs/ENGINE_CORE_EXECUTION_AND_PROTOCOL.md`](ENGINE_CORE_EXECUTION_AND_PROTOCOL.md)
- [`.agents/docs/EXAMPLE_EXECUTION_TRACES.md`](EXAMPLE_EXECUTION_TRACES.md)
- [`.agents/docs/EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md`](EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md)
- [`.agents/docs/FORMATS_QUANTIZATION_AND_LOADING.md`](FORMATS_QUANTIZATION_AND_LOADING.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md`](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md`](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-10_FLIGHT_BOUNDARY.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_FLIGHT_BOUNDARY.md)
- [`.agents/docs/GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md`](GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md)
- [`.agents/docs/HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md`](HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md)
- [`.agents/docs/INVARIANTS_AND_FAILURE_SEMANTICS.md`](INVARIANTS_AND_FAILURE_SEMANTICS.md)
- [`.agents/docs/JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md`](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md)
- [`.agents/docs/LINUX_DEV_NODE_SELECTORS_2026-10-25.md`](LINUX_DEV_NODE_SELECTORS_2026-10-25.md)
- [`.agents/docs/MEMORY_RESIDENCY_AND_IO.md`](MEMORY_RESIDENCY_AND_IO.md)
- [`.agents/docs/MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md`](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md)
- [`.agents/docs/MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md`](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md)
- [`.agents/docs/MODEL_SEMANTICS_AND_COMPATIBILITY.md`](MODEL_SEMANTICS_AND_COMPATIBILITY.md)
- [`.agents/docs/MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md`](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md)
- [`.agents/docs/NEXT_AGENT_2026-11-26_UX9C.md`](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX9C.md)
- [`.agents/docs/NEXT_AGENT_2026-11-26_UX_P4B.md`](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX_P4B.md)
- [`.agents/docs/NEXT_AGENT_2026-11-27_OA4C.md`](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA4C.md)
- [`.agents/docs/NEXT_AGENT_2026-11-27_OA7E.md`](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA7E.md)
- [`.agents/docs/NEXT_AGENT_2026-11-28_UX11D.md`](../archive/2026-q4/notes/NEXT_AGENT_2026-11-28_UX11D.md)
- [`.agents/docs/NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md`](NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md)
- [`.agents/docs/NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md`](NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md)
- [`.agents/docs/NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md`](NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md)
- [`.agents/docs/NEXT_AGENT_2026-12-06_CACHED_DECODE.md`](NEXT_AGENT_2026-12-06_CACHED_DECODE.md)
- [`.agents/docs/NEXT_AGENT_2026-12-07_STAGGERED_KV.md`](NEXT_AGENT_2026-12-07_STAGGERED_KV.md)
- [`.agents/docs/NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md`](NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md)
- [`.agents/docs/NEXT_AGENT_2026-12-08_PROVIDER_WORKSPACE.md`](NEXT_AGENT_2026-12-08_PROVIDER_WORKSPACE.md)
- [`.agents/docs/NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md`](NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md)
- [`.agents/docs/NEXT_AGENT_2026-12-09_ADMITTED_PREFILL.md`](NEXT_AGENT_2026-12-09_ADMITTED_PREFILL.md)
- [`.agents/docs/NEXT_AGENT_2026-12-09_KV_STORAGE.md`](NEXT_AGENT_2026-12-09_KV_STORAGE.md)
- [`.agents/docs/NEXT_AGENT_2026-12-09_PACKED_ATTENTION.md`](NEXT_AGENT_2026-12-09_PACKED_ATTENTION.md)
- [`.agents/docs/NEXT_AGENT_2026-12-10_DIRECT_PAGED_LONG.md`](NEXT_AGENT_2026-12-10_DIRECT_PAGED_LONG.md)
- [`.agents/docs/NEXT_AGENT_2026-12-10_FLIGHT_BOUNDARY.md`](NEXT_AGENT_2026-12-10_FLIGHT_BOUNDARY.md)
- [`.agents/docs/NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md`](NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md)
- [`.agents/docs/NUMERICS_QUALITY_AND_BENCHMARKS.md`](NUMERICS_QUALITY_AND_BENCHMARKS.md)
- [`.agents/docs/OPERATOR_AND_FUSION_CATALOG.md`](OPERATOR_AND_FUSION_CATALOG.md)
- [`.agents/docs/ORIGINAL_DECISION_REGISTER_2026-10-17.md`](ORIGINAL_DECISION_REGISTER_2026-10-17.md)
- [`.agents/plans/model-execution/evidence/PACKED_QK_CANDIDATE_2026-12-09.patch`](../plans/model-execution/evidence/PACKED_QK_CANDIDATE_2026-12-09.patch)
- [`.agents/docs/PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md`](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md)
- [`.agents/docs/PERFORMANCE_HYPOTHESES_AND_RISKS.md`](PERFORMANCE_HYPOTHESES_AND_RISKS.md)
- [`.agents/docs/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md`](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md)
- [`.agents/docs/PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md`](PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md)
- [`.agents/docs/PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md`](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
- [`.agents/docs/REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md`](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md)
- [`.agents/docs/REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md`](REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)
- [`.agents/docs/REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md`](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md)
- [`.agents/plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch`](../plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch)
- [`.agents/docs/ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md`](ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md)
- [`.agents/docs/ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md`](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [`.agents/docs/ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md`](ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md)
- [`.agents/docs/ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md`](ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md)
- [`.agents/docs/ROCM_FLIGHT_BOUNDARY_HISTORY_AND_OPEN_WORK_2026-12-10.md`](ROCM_FLIGHT_BOUNDARY_HISTORY_AND_OPEN_WORK_2026-12-10.md)
- [`.agents/docs/ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md`](ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md)
- [`.agents/docs/ROCM_PARITY_ARCHITECTURE_2026-12-09.md`](ROCM_PARITY_ARCHITECTURE_2026-12-09.md)
- [`.agents/docs/ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md`](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [`.agents/docs/ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md`](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md)
- [`.agents/docs/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md`](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md)
- [`.agents/docs/ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md`](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md)
- [`.agents/docs/ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md`](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [`.agents/docs/RUNTIME_SERVING_AND_UX.md`](RUNTIME_SERVING_AND_UX.md)
- [`.agents/docs/RUST_WORKSPACE_AND_ENGINEERING.md`](RUST_WORKSPACE_AND_ENGINEERING.md)
- [`.agents/docs/SCHEDULER_BATCHING_AND_SPECULATION.md`](SCHEDULER_BATCHING_AND_SPECULATION.md)
- [`.agents/docs/SECURITY_AND_RELIABILITY.md`](SECURITY_AND_RELIABILITY.md)
- [`.agents/docs/SEMANTIC_IR_AND_COMPILER.md`](SEMANTIC_IR_AND_COMPILER.md)
- [`.agents/docs/STATE_CACHE_AND_TRANSACTIONS.md`](STATE_CACHE_AND_TRANSACTIONS.md)
- [`.agents/docs/TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md`](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md)
- [`.agents/docs/TERMINOLOGY.md`](TERMINOLOGY.md)
- [`.agents/docs/UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md`](UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md)
- [`.agents/docs/UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md`](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md)
- [`.agents/docs/UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md`](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md)
- [`.agents/docs/VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md`](VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md)
- [`.agents/docs/VISION_SCOPE_AND_PRINCIPLES.md`](VISION_SCOPE_AND_PRINCIPLES.md)
- [`.agents/docs/ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md`](ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md)
- [`.agents/docs/archive/original-design-2026-10/COMPREHENSIVE_MULTIMODAL_DESIGN_HANDOFF_2026-10-15.md`](../archive/2026-q4/docs/original-design-2026-10/COMPREHENSIVE_MULTIMODAL_DESIGN_HANDOFF_2026-10-15.md)
- [`.agents/docs/archive/original-design-2026-10/DESIGN_EVOLUTION_V3_SNAPSHOT.md`](../archive/2026-q4/docs/original-design-2026-10/DESIGN_EVOLUTION_V3_SNAPSHOT.md)
- [`.agents/docs/archive/original-design-2026-10/FULL_COMPREHENSIVE_AGENT_HANDOFF_2026-10-17.md`](../archive/2026-q4/docs/original-design-2026-10/FULL_COMPREHENSIVE_AGENT_HANDOFF_2026-10-17.md)
- [`.agents/docs/archive/original-design-2026-10/PRIOR_ART_HISTORICAL_MASTER_HANDOFF_V2.md`](../archive/2026-q4/docs/original-design-2026-10/PRIOR_ART_HISTORICAL_MASTER_HANDOFF_V2.md)
- [`.agents/docs/archive/original-design-2026-10/README.md`](../archive/2026-q4/docs/original-design-2026-10/README.md)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/README.md`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/README.md)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/bench.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/bench.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/build.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/build.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/candidate.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/candidate.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/detail-summary.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/detail-summary.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/detail.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/detail.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/prepare-profile.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/prepare-profile.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/prepare.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/prepare.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/profile.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/profile.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/qualify-profile.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/qualify-profile.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/qualify.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/qualify.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/bench.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/bench.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/binding_gaps.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/binding_gaps.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/build.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/build.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/candidate.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/candidate.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/compare.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/compare.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/native-replay.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/native-replay.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-bench.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-bench.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-medium.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-medium.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-replay.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-replay.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/sdk-trace.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/sdk-trace.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/stages.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/stages.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/summarize.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/summarize.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/witness.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/witness.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/bench.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/bench.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/boundary.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/boundary.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/build-boundary.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/build-boundary.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/build.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/build.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/candidate.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/candidate.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/prepare.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/prepare.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/profile.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/profile.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/qualify.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/qualify.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/bench.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/bench.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/build-clean.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/build-clean.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/build-screen.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/build-screen.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/candidate.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/candidate.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/clean-bench.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/clean-bench.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/trace.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/trace.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/witness.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/witness.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/witness.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/witness.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/actor-screen.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/actor-screen.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/build-detail.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/build-detail.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/build.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/build.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/detail.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/detail.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/prepare-detail.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/prepare-detail.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/prepare.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/prepare.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/run.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/run.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/bench.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/bench.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/build.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/build.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/candidate.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/candidate.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/detail.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/detail.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/measured.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/measured.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/prepare.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/prepare.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/profile.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/profile.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/qualify-profile.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/qualify-profile.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/compare.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/compare.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/replay.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/replay.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/trace.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/trace.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/bench-refined.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/bench-refined.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/bench.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/bench.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/build-refined.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/build-refined.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/build.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/build.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/candidate.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/candidate.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/refined-witness.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/refined-witness.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/refined.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/refined.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails-projection.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails-projection.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness-refined.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness-refined.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/build-profile.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/build-profile.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/gaps.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/gaps.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/pairs.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/pairs.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/profile-native.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/profile-native.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/profile-vllm.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/profile-vllm.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/replay-more.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/replay-more.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/replay.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/replay.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/retokenize.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/retokenize.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/run-more.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/run-more.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/run.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/run.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/trace-summary.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/trace-summary.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/trace.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/trace.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/vllm-trace.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/vllm-trace.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/bench.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/bench.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/boundary-summary.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/boundary-summary.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/boundary.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/boundary.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-boundary.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-boundary.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-clean.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-clean.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-screen.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-screen.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/candidate.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/candidate.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/fence.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/fence.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/gap-bands.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/gap-bands.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/long-gaps.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/long-gaps.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/prepare-fences.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/prepare-fences.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/prepare.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/prepare.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/profile.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/profile.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/run.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/run.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/screen.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/screen.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/witness.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/witness.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/alloc.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/alloc.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/bench.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/bench.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/build.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/build.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/candidate.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/candidate.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/detail.patch.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/detail.patch.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/prepare.py.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/prepare.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/probe.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/probe.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/profile-candidate.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/profile-candidate.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/profile.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/profile.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/qualify-profile.sh.txt`](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/qualify-profile.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md`](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md)
- [`.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/bench-r2.py.txt`](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/bench-r2.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/bench.py.txt`](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/bench.py.txt)
- [`.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/broad-paged-prefill.patch`](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/broad-paged-prefill.patch)
- [`.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/coalesced-serial-tables.patch`](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/coalesced-serial-tables.patch)
- [`.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/fixed-shape-c8-long-witness.patch`](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/fixed-shape-c8-long-witness.patch)
- [`.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/grouped-pv-r2.patch`](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/grouped-pv-r2.patch)
- [`.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/grouped-pv-r4.patch`](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/grouped-pv-r4.patch)
- [`.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/interrupted-pv.patch`](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/interrupted-pv.patch)
- [`.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/qk-page-writer.patch`](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/qk-page-writer.patch)
- [`.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/replay-r2.sh.txt`](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/replay-r2.sh.txt)
- [`.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/replay.sh.txt`](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/replay.sh.txt)

### .agents/plans (77 records)

- [`.agents/plans/CURRENT_STATUS_AND_TRACKING.md`](../plans/CURRENT_STATUS_AND_TRACKING.md)
- [`.agents/plans/EXPERIMENT_PROGRAM.md`](../plans/EXPERIMENT_PROGRAM.md)
- [`.agents/plans/FULL_IMPLEMENTATION_PLAN.md`](../plans/FULL_IMPLEMENTATION_PLAN.md)
- [`.agents/plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md`](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md)
- [`.agents/plans/IMPLEMENTATION_ROADMAP.md`](../plans/IMPLEMENTATION_ROADMAP.md)
- [`.agents/plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md`](../plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md)
- [`.agents/plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md`](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md)
- [`.agents/plans/README.md`](../plans/README.md)
- [`.agents/plans/RELEASE_ACCEPTANCE_GATES.md`](../plans/RELEASE_ACCEPTANCE_GATES.md)
- [`.agents/plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md`](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md)
- [`.agents/plans/TODO.md`](../plans/TODO.md)
- [`.agents/plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md`](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md)
- [`.agents/plans/cli-device-routing/README.md`](../plans/cli-device-routing/README.md)
- [`.agents/plans/cli-device-routing/TODO.md`](../plans/cli-device-routing/TODO.md)
- [`.agents/plans/cli-ux/LIVE_MODEL_PERFORMANCE.md`](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md)
- [`.agents/plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md`](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md)
- [`.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md`](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md)
- [`.agents/plans/cpu-gpu-optimization/BACKEND_PARITY.md`](../plans/cpu-gpu-optimization/BACKEND_PARITY.md)
- [`.agents/plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md`](../plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md)
- [`.agents/plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md`](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md)
- [`.agents/plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md`](../plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md)
- [`.agents/plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md`](../plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md)
- [`.agents/plans/cpu-gpu-optimization/TODO.md`](../plans/cpu-gpu-optimization/TODO.md)
- [`.agents/plans/distributed-execution/TODO.md`](../plans/distributed-execution/TODO.md)
- [`.agents/plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md`](../plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md)
- [`.agents/plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md`](../plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md)
- [`.agents/plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md`](../plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md)
- [`.agents/plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md`](../plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md)
- [`.agents/plans/fabric-vnext-transition/HANDOFF.md`](../plans/fabric-vnext-transition/HANDOFF.md)
- [`.agents/plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md`](../plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md)
- [`.agents/plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md`](../plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md)
- [`.agents/plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md`](../plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md)
- [`.agents/plans/fabric-vnext-transition/README.md`](../plans/fabric-vnext-transition/README.md)
- [`.agents/plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md`](../plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md)
- [`.agents/plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md`](../plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md)
- [`.agents/plans/fabric-vnext-transition/TODO.md`](../plans/fabric-vnext-transition/TODO.md)
- [`.agents/plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md`](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md)
- [`.agents/plans/fabric-vnext/HANDOFF.md`](../plans/fabric-vnext/HANDOFF.md)
- [`.agents/plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md`](../plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md)
- [`.agents/plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md`](../plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md)
- [`.agents/plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md`](../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md)
- [`.agents/plans/fabric-vnext/README.md`](../plans/fabric-vnext/README.md)
- [`.agents/plans/fabric-vnext/TODO.md`](../plans/fabric-vnext/TODO.md)
- [`.agents/plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md`](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md)
- [`.agents/plans/memory-and-streaming/README.md`](../plans/memory-and-streaming/README.md)
- [`.agents/plans/memory-and-streaming/TODO.md`](../plans/memory-and-streaming/TODO.md)
- [`.agents/plans/model-acquisition/README.md`](../plans/model-acquisition/README.md)
- [`.agents/plans/model-acquisition/TODO.md`](../plans/model-acquisition/TODO.md)
- [`.agents/plans/model-execution/README.md`](../plans/model-execution/README.md)
- [`.agents/plans/model-execution/TODO.md`](../plans/model-execution/TODO.md)
- [`.agents/archive/2026-q4/plans/populated-hip-serving/TODO.md`](../archive/2026-q4/plans/populated-hip-serving/TODO.md)
- [`.agents/plans/multimodal/TODO.md`](../plans/multimodal/TODO.md)
- [`.agents/plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md`](../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md)
- [`.agents/plans/numerics-and-context/CORRECTNESS_POLICY.md`](../plans/numerics-and-context/CORRECTNESS_POLICY.md)
- [`.agents/plans/numerics-and-context/TODO.md`](../plans/numerics-and-context/TODO.md)
- [`.agents/plans/pipeline-composition/FORMATS.md`](../plans/pipeline-composition/FORMATS.md)
- [`.agents/plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md`](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md)
- [`.agents/plans/pipeline-composition/README.md`](../plans/pipeline-composition/README.md)
- [`.agents/plans/pipeline-composition/REGIONS_AND_PROFILES.md`](../plans/pipeline-composition/REGIONS_AND_PROFILES.md)
- [`.agents/plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md`](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md)
- [`.agents/plans/pipeline-composition/STRUCTURE_AND_NAMING.md`](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md)
- [`.agents/plans/pipeline-composition/TODO.md`](../plans/pipeline-composition/TODO.md)
- [`.agents/plans/platform-and-release/TODO.md`](../plans/platform-and-release/TODO.md)
- [`.agents/plans/programmable-service/API_AND_PROTOCOLS.md`](../plans/programmable-service/API_AND_PROTOCOLS.md)
- [`.agents/plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md`](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md)
- [`.agents/plans/programmable-service/IMPLEMENTATION_PHASES.md`](../plans/programmable-service/IMPLEMENTATION_PHASES.md)
- [`.agents/plans/programmable-service/README.md`](../plans/programmable-service/README.md)
- [`.agents/plans/programmable-service/README_PROPOSAL.md`](../plans/programmable-service/README_PROPOSAL.md)
- [`.agents/plans/programmable-service/TODO.md`](../plans/programmable-service/TODO.md)
- [`.agents/plans/qwen-parity/API_ROUTE_FRONTIER.csv`](../plans/qwen-parity/API_ROUTE_FRONTIER.csv)
- [`.agents/plans/qwen-parity/CLI_OPTION_FRONTIER.csv`](../plans/qwen-parity/CLI_OPTION_FRONTIER.csv)
- [`.agents/plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md`](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md)
- [`.agents/plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md`](../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md)
- [`.agents/plans/serving-and-speculation/FUSED_GPU_BATCHING.md`](../plans/serving-and-speculation/FUSED_GPU_BATCHING.md)
- [`.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md`](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md)
- [`.agents/plans/serving-and-speculation/README.md`](../plans/serving-and-speculation/README.md)
- [`.agents/plans/serving-and-speculation/TODO.md`](../plans/serving-and-speculation/TODO.md)

### .agents/prior-art (12 records)

- [`.agents/docs/prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md`](prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md)
- [`.agents/archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md`](../archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md)
- [`.agents/archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md`](../archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md)
- [`.agents/docs/prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md`](prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md)
- [`.agents/plans/distributed-execution/research/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md`](../plans/distributed-execution/research/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md)
- [`.agents/archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md`](../archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md)
- [`.agents/plans/distributed-execution/research/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md`](../plans/distributed-execution/research/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md)
- [`.agents/docs/prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md`](prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md)
- [`.agents/docs/prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md`](prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md)
- [`.agents/docs/prior-art/RESEARCH_SOURCE_ATLAS.md`](prior-art/RESEARCH_SOURCE_ATLAS.md)
- [`.agents/plans/memory-and-streaming/research/SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md`](../plans/memory-and-streaming/research/SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md)
- [`.agents/plans/serving-and-speculation/research/VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md`](../plans/serving-and-speculation/research/VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md)

### .agents/research (24 records)

- [`.agents/plans/cpu-gpu-optimization/research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md`](../plans/cpu-gpu-optimization/research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md)
- [`.agents/plans/model-execution/research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md`](../plans/model-execution/research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md)
- [`.agents/plans/cpu-gpu-optimization/research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md`](../plans/cpu-gpu-optimization/research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md)
- [`.agents/plans/cpu-gpu-optimization/research/HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md`](../plans/cpu-gpu-optimization/research/HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md)
- [`.agents/plans/cpu-gpu-optimization/research/INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md`](../plans/cpu-gpu-optimization/research/INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md)
- [`.agents/plans/model-acquisition/research/MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md`](../plans/model-acquisition/research/MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md)
- [`.agents/plans/multimodal/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md`](../plans/multimodal/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md)
- [`.agents/plans/multimodal/research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md`](../plans/multimodal/research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md)
- [`.agents/plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md`](../plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md)
- [`.agents/plans/cpu-gpu-optimization/research/NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md`](../plans/cpu-gpu-optimization/research/NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md)
- [`.agents/plans/model-acquisition/research/PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md`](../plans/model-acquisition/research/PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md)
- [`.agents/plans/serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md`](../plans/serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md)
- [`.agents/research/README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md`](../research/README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md)
- [`.agents/docs/prior-art/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md`](prior-art/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md)
- [`.agents/plans/memory-and-streaming/research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md`](../plans/memory-and-streaming/research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md)
- [`.agents/docs/prior-art/STRIX_HALO_OPTIMIZATION_DOSSIER.md`](prior-art/STRIX_HALO_OPTIMIZATION_DOSSIER.md)
- [`.agents/plans/serving-and-speculation/research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md`](../plans/serving-and-speculation/research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md`](../plans/multimodal/research/multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md`](../plans/multimodal/research/multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md`](../plans/multimodal/research/multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md`](../plans/multimodal/research/multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md`](../plans/multimodal/research/multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md`](../plans/multimodal/research/multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md`](../plans/multimodal/research/multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md)

### docs (13 records)

- [`docs/CLI.md`](../../docs/CLI.md)
- [`docs/DEVELOPMENT.md`](../../docs/DEVELOPMENT.md)
- [`docs/ENGINEERING_SPECIFICATION.md`](../../docs/ENGINEERING_SPECIFICATION.md)
- [`docs/OPENAI.md`](../../docs/OPENAI.md)
- [`docs/PUBLICATION_AND_REVIEW_CHECKLIST.md`](../../docs/PUBLICATION_AND_REVIEW_CHECKLIST.md)
- [`docs/README.md`](../../docs/README.md)
- [`docs/REFERENCES.md`](../../docs/REFERENCES.md)
- [`docs/WHITEPAPER.md`](../../docs/WHITEPAPER.md)
- [`docs/architecture-overview.svg`](../../docs/architecture-overview.svg)
- [`docs/model-benchmarks.svg`](../../docs/model-benchmarks.svg)
- [`docs/screenshots/README.md`](../../docs/screenshots/README.md)
- [`docs/screenshots/cli.png`](../../docs/screenshots/cli.png)
- [`docs/screenshots/web.png`](../../docs/screenshots/web.png)
