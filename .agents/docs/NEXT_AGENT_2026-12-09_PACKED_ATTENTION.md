# Next agent — ZeroGravity, packed-QK continuation

Copy the following prompt into the next conversation. The current handoff is
a reading map, not permission to replay obsolete recovery steps.

---

Take over **p/abird/zerogravity** in
`/home/pvl/spaces/abird/src/zerogravity`.

**Use dotlink---l5 as the ONLY source-authoring connector.** X2 is AMD/ROCm
execution/testing only; A1 is NVIDIA execution/testing only. Keep the existing
main checkouts. Preserve all dirty/untracked work, the unrelated AGENTS.md edit,
the user-authored root README, existing plans, caches and retained artifacts.
No reset, clean, stash, new branches/worktrees, remote changes, push, publish,
deployment, new weights, spending, host/network/trust changes without separate
authorization. Signed owned coherent checkpoints only; use Git bundles for
execution-host synchronization. Verify actual state before any action.

## Read in order

1. `AGENTS.md`, `.agents/plans/README.md`, `.agents/plans/TODO.md`.
2. **`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md`**
   in full (§§0–9). Its §6 is the interrupted execution recovery; §§2–5
   cover original architecture, complete historical map, accepted baseline
   and every subsequent landing.
3. `.agents/docs/CURRENT_BASELINE.md` newest recovery note and 9 Dec X2-07
   sections, then the relevant earlier sections; the complete
   `.agents/plans/model-execution/TODO.md` and its linked specs, especially
   X2-07–13 and deferred scopes.
4. The preceding `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md`
   and `.agents/docs/ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md` in full,
   then follow the complete retained-record reading map in the new handoff §3
   and companion §§A–F. Read the recovered original decision register
   `.agents/docs/ORIGINAL_DECISION_REGISTER_2026-10-17.md` as historical
   intent, not a new live plan. All initial design, specs, decisions, Git
   intervals, previous experiments and owning open-work records are linked.
   Live source, actual execution and owning TODOs outrank dated snapshots.
   Do not silently skip truncated sections; read them in chunks.

## Recover the actual last phase

Accepted runtime **6ca3a65d** (or a legitimate newer descendant), original2B
R256 Long TTFT **11.947s**; last vLLM **5.443s**. Original0.8B/27B R128
selected within qualified singleton scopes, R128/R64 fallback and exact
numerical/source/state/resource contracts retained.

There are nine **uncommitted packed-QK/parallel-maximum source changes on L5**.
The current source diff matches the recovery-only
`.agents/plans/model-execution/evidence/PACKED_QK_CANDIDATE_2026-12-09.patch`. Preserve it; **do not
apply the patch again on L5**. Prior X2 execution overlays were reversed.
The candidate's 13-phase workspace gate and existing physical differential/
1K–16K isolated operator screens passed. The earlier interrupted three
workspace phases for 6ca3a65d also passed. The actual Long model replay and
serving comparison of the new candidate did **not** start: the tool call
was malformed. No new TTFT baseline, accepted model selector or actual
model-fit result yet. Do not repeat the already-passing gates/screens if
the relevant bytes are unchanged.

First recover both repositories/jobs/device state read-only. Follow
handoff §6.3 and §9 to transfer only the current L5-authored candidate
and run-local witness/bench to clean X2. Reuse existing Long full-state/
logits/next-decode witness and matched native Micro/Short/Long ABBA
against accepted `tmp/zg-packed-pv/candidate-cli` (both R256, C1,
context18432,24GiB), real cold admission/fallback as needed. Exact
output/IDs/usage/finish, actual capacity, resource pricing, joined
retirement. No new weight download or concurrent GPU interference.
Select only with actual model correctness and meaningful performance;
otherwise retain clean reusable primitives and remove losing wiring.
Close a signed coherent accepted unit, reconcile the owning TODO and
CURRENT_BASELINE, sync X2 through Git bundle, leave no owned jobs running.

Then target the largest remaining measured TTFT stages (attention,
compact FFN, GDN and other projections). Last R256 estimated stage
profile: attention5.917s, compact FFN2.110, GDN1.623, conv.869,
other projections.725. Reattribute after major change; don't spend
the next phase on minor dispatch counts. Continue X2-07 then X2-08–13;
keep CUDA27B correctness, desktop maintenance and hardware/input deferrals
separate. vLLM is a workload/performance comparator, not an exact numerical
oracle. Fresh vLLM only at meaningful milestones using existing approved
cached source.

## Engineering directives

Keep the Rust library clean, robust, intuitive, scalable, elegant and
composable. Maximal shared primitive reuse across models/backends; favor
zero-cost abstractions and direct high-performance paths where clean.
Otherwise simple first with targeted measured hot-path improvements.
Do not remove correct reusable kernels/layouts/transports/owners because
one consumer or shape loses. Distinguish unmeasured/refused from actual
losses; expand authorized bounded limits where real fit permits, ask before
abandoning solely on a constraint requiring authorization. Keep exact
source arithmetic, causal state, original physical admission and completion.
No overly engineered test granularity, text fixtures, evidence pinning,
mandatory snapshots or acceptance ceremonies. Micro32+8 and Short128+128
are routine rapid feedback; real Everyday/Standard/Long for material
prefill/context milestones, natural EOS, same tokenizer/prompt/temp/top_p.
Use existing tests and meaningful full-model/serving comparisons. Work in
substantial roughly30-minute coherent units, with active owned job cleanup,
signed local checkpoints and concise actual measured results.

Start by completing the interrupted assembled packed-QK replay, **not by
designing another new kernel or summarizing history again**.

---
