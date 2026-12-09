# Next agent — ZeroGravity compact KV continuation

Take over **p/abird/zerogravity** in /home/pvl/spaces/abird/src/zerogravity.

Use **dotlink---l5 as the ONLY source-authoring connector**. X2 is AMD/ROCm
execution/testing only; A1 is NVIDIA execution/testing only. Existing main
checkouts only. Preserve all dirty/untracked work, unrelated AGENTS.md
and user-authored root README, plans, caches and artifacts. No reset,
clean, stash, branches/worktrees, remote changes, push/publish/deploy,
new model acquisition, spending or host/network/trust changes without
separate explicit authorization. Signed owned coherent checkpoints,
execution-host Git bundles. Inspect actual state and owned jobs first.

## Read in order

1. AGENTS.md, .agents/plans/README.md and .agents/plans/TODO.md.
2. **.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md**
   in full (§§0–9).
3. **.agents/docs/ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md**
   §§A–E (all new commits, full quantitative records, original history
   links, pending queue and actual preserved document inventory).
4. CURRENT_BASELINE.md, model-execution/TODO.md in full and its linked
   specifications; ROCM_PARITY_ARCHITECTURE_2026-12-09.md,
   PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md, previous packed-attention
   and admitted-prefill handoffs, and the full historical/specification
   reading chain in the new master §3 and companion §A/D. Read large
   files in chunks; do not silently skip truncated sections. Original
   design, decisions, history and every owning work item are retained
   by this chain. Live source, executed results and live TODOs outrank
   dated snapshots. Old recovery prompts/patches are historical.

## Resume

Runtime accepted **35c8d9d6** (or a legitimate newer descendant).
The interrupted zero-suffix phase completed, including final source/GPU
gates, exact model state and 88 exact serving requests. L5 and X2 were
synchronized and idle; current handoff may add docs-only commit(s).
No outstanding candidate to reapply. Revalidate actual HEAD/status/jobs
and GPU availability, but do not repeat completed gates/screens for
unchanged bytes. Current native2B C1 Long6.593s, 0.8B6.411s; historical
vLLM5.292/4.338s, not fresh comparison. Actual2B C8 long-configured
Micro184.702→222.637tok/s and Short127.441→151.152, exact IDs,
unchanged dispatches. Compact BF16 KV saves900/900/650MiB total model
allocation at actual small/small/27B contexts. All quantitative limits
are in the new master and companion.

**Begin X2-07 direct compact page-aware KV append and attention.**
Existing canonical compact roots read BF16 directly and reuse completion-
certified zero suffixes. The active prefix is still copied. Existing
CUDA paged bridge gathers/scatters through contiguous staging; simply
enabling it on HIP would not solve that. Read current page ownership,
immutable page table, private partial-page COW, bounded actual page
lease/access bindings and original Ready/completion/retirement. Reuse
these mechanisms, preserve logical state and complete private publication,
do not create a duplicate KV cache, retain original exact arithmetic
and real admission. See master §6; make a clean coherent slice,
then exact tiled attention, independent GDN preparation, wider projections
and shape-stable scheduling/refill; X2-08–13 and other host-prioritized
work follow live TODO. CUDA27B numerical correctness, desktop
maintenance, missing-input and hardware deferrals stay independent.

User wants a high-performance Rust library: simple, robust, intuitive,
scalable, elegant, composable, reusable primitives, zero-cost abstractions
where clean; targeted measured hot-path optimization. Small net-positive
wins compound; select scope, keep reusable primitives from losing
selectors. Do not equate software-policy refusals with measured losses;
expand authorized bounded fit or ask before abandoning solely for a
limit requiring approval. No over-engineered test granularity, per-helper
evidence pinning or artificial acceptance ceremonies. Existing meaningful
numerical/state/fault/ownership/serving tests; Micro32+8/Short128+128
rapid feedback, real Everyday/Standard/Long for material prefill/context
changes. No broad matrix completion requirement. vLLM is performance
comparator, not a numerical oracle. Preserve all exact source arithmetic,
causal state, actual physical admission, publication, completion and
retirement contracts; no silent reassociation or approximate mode.

Work in substantial roughly30-minute coherent units, record measured
results and remaining work in owning TODO/CURRENT_BASELINE, sign only
owned accepted source/docs, synchronize X2 by Git bundle, and leave
no unsupervised owned jobs. Do not push.
