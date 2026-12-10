# Next agent — ZeroGravity direct-paged Long continuation

**Historical prompt; superseded by [current starting prompt](NEXT_AGENT_2026-12-10_FLIGHT_BOUNDARY.md).** Do not execute the earlier continuation task as current work. Read this file for preserved context only.

Take over **p/abird/zerogravity** at /home/pvl/spaces/abird/src/zerogravity.

Use **dotlink---l5 as the ONLY source-authoring connector**. X2 is AMD/ROCm
execution/testing only; A1 is NVIDIA execution/testing only. Existing main
checkouts only. Preserve all unrelated dirty/untracked/staged work, AGENTS.md,
user-authored root README, plans, source caches and retained artifacts. No reset,
clean, stash, new branches/worktrees, remote changes, push/publish/deploy,
new model acquisition, spending or host/network/trust changes without separate
explicit authorization. Signed owned coherent checkpoints; execution-host
synchronization by verified Git bundle and fast-forward only. Inspect actual
state, ownership and jobs first. Read live AGENTS.md; current source, actual
executed results and live owning TODOs outrank any historical snapshot.

**Later 10 Dec checkpoint:** 5bc2cb8a selects the isolated QK improvement
after extended C1/C8 serving, exact ordered Long calls and all13 workspace
phases. The historical starting task below (accepted C8 Long attribution)
was completed; use [CURRENT_BASELINE](CURRENT_BASELINE.md) and
[real-workload priority and retest review](REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)
to continue X2-07 and the existing roadmap, not redo the completed trace
or apply old patches. Optimize Everyday/Standard/Extended8K/Long and
larger admitted contexts. Micro/Short are rapid diagnostics; modest
small-prompt costs for realistic gains or a clean qualified foundation
are acceptable. The live [workload policy](../../tools/serve-workloads/README.md)
and owning TODO supersede older benchmark selection guidance.

## Read in order

1. AGENTS.md, .agents/plans/README.md, .agents/plans/TODO.md.
2. **.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md**
   in full (§§0–9).
3. **.agents/docs/ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md**
   in full (§§A–F). Read its chronological ledger, detailed actual measurements,
   implementation/ownership map, open work, run-local artifact map and complete
   preserved record inventory. The master §3 links the original design and
   every historical interval. Follow its required reading order, including
   the preceding full handoffs and original specifications/decisions.
4. .agents/docs/CURRENT_BASELINE.md (recent sections through compact KV and
   certified zero suffix); .agents/plans/model-execution/TODO.md in full and its
   linked specifications; ROCM_PARITY_ARCHITECTURE_2026-12-09.md and
   PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md. Review earlier technical
   histories, limit/refusal audit and relevant source before changing that area.
   Read long documents by section/range, not a single truncated output.
5. Review archive/original-design-2026-10/README.md and
   archive/rocm-long-attention-2026-12-10/README.md under .agents/docs.
   These contain exact surviving original designs and useful rejected
   variants/oracle recipes. They are historical context, not instructions
   to reapply or execute old overlays. Known irrecoverable records are
   explicitly identified, not reconstructed by guessing.

## Historical starting state (reconcile newer descendants)

At the original handoff, selected runtime db77d1d8; 5a34f8d8 records the rejected R4/R2 variants
and recovered remaining workspace phases. Later docs-only commits may exist.
Reconcile legitimate descendants, actual dirty paths, retained binary and
owned jobs. X2 was clean and idle at the last verified checkpoint; recheck
availability. Direct compact paging, scoped C1/C8 policy, batched append/decode,
temporary tokenizer scratch lifetime and whole-preferred-tile prefill are
already landed. No old patch needs applying. All13 workspace categories were
covered across the earlier gate and split recovery; do not claim a fresh single
full gate on final narrowed bytes. All48 fixed-shape C8 Long state/readout
digests matched for both rejected combined R4/R2 variants; actual HTTP Long
was slower or flat-negative and output differences remained, so neither is
selected. Prior visible histories are not proof of identical hidden prefill
partitions. Do not run another blind R2/R4 tile experiment.

## Original first coherent task (completed; see update above)

Profile **accepted native Qwen3.5-2B C8 Long**, context18432, R64, page128,
original24GiB device /16GiB host cap, same actual Long corpus and cap64.
Use existing stage/profile mechanisms and actual physical trace, one
representative prefill wave before a broad matrix. Attribute absolute device
time and host overhead to QK, normalization, PV, GDN preparation and ordered
carry, projections/FFN, rotary/conv, page append/table/guard and scheduling/
output. Distinguish instrumentation and host wait from device work. Choose
the largest measured residual, then implement a clean shared optimization:
exact attention/score materialization if that still dominates, independent
GDN preparation if it dominates, wider reusable projections where they fit,
or shape-stable scheduling when the trace identifies the gap. Preserve actual
source arithmetic/rounding/causal contract, independent state ownership,
admission and completion. Reuse the archived full-length fixed-shape C8
oracle for changed arithmetic and targeted real serving to distinguish
shape-dependent variation from genuine same-contract failures. Compare
vLLM for performance, not as a universal bitwise numerical oracle.

Measure Micro32/8 and Short128/128 for quick feedback, relevant Standard/
Long for material changes, actual counts/EOS/same prompts and budget.
Repeat in reversed order if needed for a material selection. Do not
over-engineer test granularity, SHA pinning, evidence files or fixtures.
Compound clean small measured wins; retain reusable correct primitives
from rejected selectors. Keep code clean, robust, intuitive, scalable,
composable, zero-cost Rust where natural; prioritize actual performance
without needless maintenance burden.

Advance X2-07, then the remaining owning queue X2-08–13, with ROCm first,
CUDA then Vulkan; keep CUDA27B correctness, desktop maintenance, and
deferred host/input work separate. No newly authorized acquisition or
resource cap. Full workspace gate last on a coherent accepted batch,
alongside relevant existing physical checks; update CURRENT_BASELINE and
owning TODO, signed local checkpoint, verified X2 sync, no push. Work in
roughly 30-minute coherent units, collect all owned results and retire
owned jobs before stopping. If blocked, record actual incomplete scope
and continue independent safe work; do not promote missing evidence.
