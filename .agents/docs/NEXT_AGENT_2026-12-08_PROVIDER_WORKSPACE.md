# Starting prompt — ZeroGravity continuation after X2-04

Copy the text below into the next agent's first user message. It is a
takeover instruction, not a separate plan. Newer live source/results
and explicit current user instructions take precedence.

---

Take over **p/abird/zerogravity** using **dotlink---l5 as the ONLY source-authoring connector**.

Repository:

`/home/pvl/spaces/abird/src/zerogravity`

Use the existing `main` checkout. Do not create a branch or worktree.
Preserve unrelated changes and staging. X2 is AMD/ROCm execution/testing
only; A1 is execution/testing only. No local held Renoir/gfx90c launch.

## Read in order

1. `AGENTS.md`.
2. `.agents/plans/README.md`, then active ownership and delivery order
   in `.agents/plans/TODO.md`, and the applicable full implementation plan.
3. `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md`
   — read in full.
4. `.agents/docs/ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md`
   — read in full. This is the exact history bridge, original design/specification
   inventory and all owning open-work references. Follow its reading map
   for earlier handoffs, original decisions and preserved historical objects.
5. `.agents/docs/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md`
   — read in full, including updated host-prioritized revisit conditions.
6. `.agents/docs/CURRENT_BASELINE.md` and complete relevant owning TODOs,
   especially `model-execution`, `cpu-gpu-optimization`, `numerics-and-context`,
   `memory-and-streaming` and `serving-and-speculation`.

Current source, actual executed results and live plans take precedence
over historical status and next-step instructions.

## Verify checkpoint

Accepted implementation:

`a2a0a0276fc5a44810feec39632e44ba1ed90b56`

Both L5 and X2 were clean and synchronized at that implementation.
The subsequent documentation-only handoff commit contains this record.
Verify current HEAD, ancestry, main/worktree, staging and existing diff on
both hosts; preserve newer or unrelated work. Verify actual X2 GPU and
host fit before executing. Do not reset or clean either working tree.

X2-01 authentication scaling, X2-02 redundant HIPRTC elimination and
native compiler processes, X2-03 standalone B2, X2-04 planned rocBLAS
workspace/geometry capacity are accepted. The old resident-upload
candidate recovery patch is historical and must not be reapplied.
No unaccepted implementation is carried in this handoff. The most recent
gate had all 13 phases pass, final affected source/GPU rerun passed,
all ten original 0.8B/2B/27B state witnesses each exact, normal and tight
SDK 51/51 exact and clean physical retirement.

## Immediate continuation: X2-05

Follow §7 of the comprehensive handoff and the live host-prioritized
revisit queue in model-execution/TODO.md. Reduce remaining resident
transfer and cold-preparation costs: dense/no-padding eligibility,
allocation and staging reuse, repeated authenticated boundary extents,
host prefetch and actual copy/consumer overlap where useful.

Keep the selected 24/8/1 MiB transfer policy and 32-worker authentication
as the baseline. The bulk mechanism supports 128 MiB; larger-window
retests need a meaningful implementation change or missing matched cell.
Preserve original source verification, finite-value checks, exact
coverage, host/device admission and physical completion/quarantine.
The most recent matched original 27B readiness was 45.986 s, including
30.899 s upload and 3.139 s catalogue; later C2/provider changes passed
state/SDK but have no new matched cold-load timing. Measure the current
source rather than assert those old timings are freshly measured.

A test/runtime policy refusal is not a performance loss. Investigate and
correct authorized bounded restrictions when actual fit permits, or ask
before abandoning the exploration. Defer only a truly non-fitting or
incompatible cell with an explicit resume condition. Do not rerun completed
or measured-losing experiments without a material technical reason.

## Subsequent priorities

Continue X2-06 true wider C16/C32/C64 native cohorts, X2-07 wider
prefill and 27B TTFT/weight bandwidth, compact graph replay, mixed
arrivals/refill, independent streaming, context/output, dormant
primitives and trained MTP as the live queue specifies. Use actual
rocBLAS query/geometry requirements and complete live fit, not query
success as whole-model qualification. Current model scratch64 MiB
unchanged;32 MiB remains untested, and factored orders >128 require a
different packed-panel implementation. Keep CUDA27B same-contract
numerical qualification and desktop maintenance independent.
Continue Linux ROCm → CUDA → Vulkan. Preserve hardware/input-deferred
work for suitable approved hosts or inputs, not as performance failures.

## Engineering and execution

Maintain clean, robust, intuitive, scalable and composable Rust design;
prefer natural zero-cost abstraction, shared primitives and targeted
high performance. Avoid over-engineered fixtures, granular test/evidence
ceremonies, per-helper gates and unnecessary maintenance. Use current
accepted evidence, focused real numerical/state/ownership checks and a
complete assembled gate at the end. Ordinary declared dependency
acquisition using trusted Nix/Cargo workflow is authorized; isolate
execution with the mandatory private network harness. Preserve exact
source/runtime contracts, no new model weights.

Work in substantial end-to-end units, approximately 30 minutes per user
turn, finish at a coherent signed checkpoint and synchronize X2 via
bundle; no unsupervised active work. Preserve the user-owned README and
all unrelated work. Do not push, publish, deploy, create new branches/
worktrees, acquire model weights, alter trust/host/network policy or
perform destructive operations without explicit current authorization.

Revalidate this checkpoint and recover the full project context through
the reading map, then proceed with X2-05.
