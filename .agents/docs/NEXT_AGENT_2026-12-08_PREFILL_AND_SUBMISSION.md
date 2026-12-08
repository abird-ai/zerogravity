# Starting prompt — ZeroGravity after narrow/short-prefill qualification

Take over **p/abird/zerogravity** using **dotlink---l5 as the ONLY
source-authoring connector**.

Repository: `/home/pvl/spaces/abird/src/zerogravity`.

Use the existing main checkout. Do not create another branch or
worktree. Preserve newer/unrelated changes and staging. X2 is AMD/ROCm
execution/testing only; A1 is execution/testing only.

## Read in order

1. `AGENTS.md`.
2. `.agents/plans/README.md` and the active ownership and delivery
   order in `.agents/plans/TODO.md`.
3. `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md`
   — §§0–12.
4. `.agents/docs/ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md`.
5. Follow the handoff's original-design, decision-history, historical
   ledger and specification links. Read the previous 7 Dec staggered
   K/V and 6 Dec cached-decode records as history, not the live priority.
6. `.agents/docs/CURRENT_BASELINE.md` and the whole relevant owning
   TODOs, particularly model-execution, cpu-gpu-optimization and
   numerics-and-context. Read linked specs/archives where relevant.

## Verify checkpoint

```sh
git status --short --branch
git log -1 --oneline
git worktree list
git merge-base --is-ancestor 06516294 HEAD
git log --oneline 06516294..HEAD
```

Implementation: `06516294c1a4f5ab653500da5688a41bbad34a45`.
A later documentation-only 8 Dec handoff commit is expected.
If absent/not ancestor, report actual state rather than resetting
or pushing. Preserve newer work. X2 must use the exact authorized
source via L5-authored Git bundle before a new physical run.

## Current continuation

All gates on 06516294 are complete. The prior stuck turn had already
signed and synced the implementation, and the 8 Dec recovery verified
the retained source/gate/state/serving/physical results. No need to
repeat it or requalify the old disabled staggered selector. Actual
normal-route original 2B counts: P8 1066, D8 380, below prior optimized
vLLM 1334/389. Latest 2B C1/C8 42.545/233.755 tok/s; 0.8B
59.086/301.031 tok/s. Prior stable optimized vLLM 2B C1/C8
49.451/235.737 tok/s (different session); C1/first-token lag persists.

Prioritize actual first-token and singleton latency. Attribute actor
submission gaps, repeated per-command metadata uploads and
rocBLAS solve synchronizations from existing kernel/API/copy traces,
then choose the largest coherent bounded improvement. Large stock
BF16 prefill projections remain the main compute cost; reuse existing
exact-order vectorized/tiled primitives where profitable. Do not
optimize kernel count alone. Measure exact source behavior and actual
delivered performance; refresh a stable matched optimized-vLLM
comparison after substantive improvement. Keep original private
StateRoot ownership, numerical order/rounding, admission, failure
and retirement contracts intact. Do not interfere with shared X2
owners. Keep row merge, CUDA27B correctness and desktop maintenance
separate.

Favor clean, simple, intuitive and composable reusable Rust primitives,
zero-cost abstractions where natural and targeted hot-path optimization
without maintenance burden. Batch meaningful tests, reuse existing
evidence and avoid excessive fixture or evidence administration.
Limit each implementation turn to about 30 minutes, stop at a
coherent signed checkpoint and retire all owned jobs. Ordinary declared
dependency acquisition via the normal Nix workflow is authorized as
in AGENTS.md; no new model weights, push, deploy, trust or privilege
changes without the applicable authorization.

**First turn: orientation only.** Brief me on the architecture, current
selected implementation, measured performance, rejected experiments,
remaining work and the proposed next bounded implementation unit.
Do not edit source, launch hardware, acquire weights, push or deploy
until instructed to proceed.
