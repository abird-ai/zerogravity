# Starting prompt — ZeroGravity resident upload recovery

Take over **p/abird/zerogravity** using **dotlink---l5 as the ONLY
source-authoring connector**.

Repository: /home/pvl/spaces/abird/src/zerogravity.

Use the existing main checkout. Do not create branches/worktrees or
reset/clean the intentional dirty candidate. Preserve unrelated work
and staging. X2 AMD/ROCm execution/testing only; A1 execution/testing only.

## Read in order

1. AGENTS.md, .agents/plans/README.md and the active ownership/delivery
   order in .agents/plans/TODO.md.
2. .agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md
   in full, particularly §§0, 8–9 (exact recovery and execution).
3. .agents/docs/ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md.
   Follow the reading order and original design, spec, historical
   ledger and previous comprehensive handoff links. Do not treat
   earlier dated next-step instructions as live.
4. .agents/docs/CURRENT_BASELINE.md, and the whole relevant owning
   TODOs under .agents/plans/model-execution, cpu-gpu-optimization
   and numerics-and-context. Read their linked specs/archives.
   Other lanes and all earlier records are indexed in the companion.

## Verify the actual checkpoint

Accepted implementation 3ead61872daf7e8130b746cb80740087ac22addb;
a later documentation-only handoff commit follows.
Check git status --short --branch, git diff --cached --stat,
git diff --stat, git log -1 --oneline, git worktree list,
git merge-base --is-ancestor 3ead6187 HEAD, and git log 3ead6187..HEAD.
Preserve newer/unrelated changes. Report absent/non-ancestor
checkpoint rather than resetting. X2 must use the exact L5-authored
source via authorized Git bundle or patch.

Both hosts intentionally retain the same uncommitted six-file resident
upload candidate; the handoff lists its exact paths and hash. A durable
recovery copy is .agents/plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch.
Do not reapply if the candidate is already present. This is NOT
an accepted implementation or a performance result.

## Continue the next work item

Both instrumented release binaries compiled on X2 under
tmp/zg-resident-upload-next. Six L5 phases (source, gpu, cpu, sdk,
cache, references) passed; cpu-product was intentionally interrupted
at handoff. No candidate serving/state run started. No owned active
jobs. Last verified GPU idle: 259776512 B, busy0, empty KFD; recheck.

First review actual candidate and original resource ownership.
Run the existing X2 bench.py from tmp/zg-resident-upload-next under
the private Nix execution environment specified in handoff §9:
matched original27B BF16, context1024, 75GiB, C1/C8 47+3 ABBA.
Measure full readiness, per-matrix authenticated read, finite check,
staging, submit and barrier, exact IDs/text/usage/finish and joined
retirement. Wider 8MiB direct windows and borrowed dense bytes must
preserve source verification, finite validation, exact padding/coverage,
original host charges and physical completion. No claim until measured.

If worthwhile, perform existing full 27B state/logit replay via state27.sh,
appropriate small-model/pressure/ownership guards and the outstanding
cpu-product, serving, native-protocol, native-ui, acquisition,
portable-release and tooling phases. If changed, revalidate affected
scope. Reuse actual accepted evidence; do not over-engineer test
granularity. Select only a useful integrated gain and exact behavior.
Record actual decision in CURRENT_BASELINE and owning TODO; sign
implementation and sync X2, or reject losing wiring and preserve only
safe reusable primitives. No need to repeat the completed 3ead6187 gate.

Current accepted cold baseline: verification60.547→22.744s,
ready176.907→142.622s, resident upload96.825s. Original 2B latest
matched native/vLLM C1/C8 43.079/48.879 and231.492/234.209 tok/s;
27B 3.326/3.799 and11.164/13.316. Compare only matched scopes.
After upload, target remaining 27B prefill and actual weight bandwidth;
broad activation-tile selector and opaque stock-solution selector lost
C8 despite isolated gains. Keep CUDA27B same-contract oracle and
desktop maintenance separate. Linux ROCm → CUDA → Vulkan.

Clean, robust, intuitive, composable Rust; zero-cost abstractions
where natural, targeted high performance, no unnecessary fixtures
or evidence administration. Batch meaningful validation. About
30 minutes per turn, coherent signed checkpoint, no unsupervised
owned jobs. Keep current README unless explicitly authorized.
No new model acquisition, push, tag, publication, deployment, trust
or privilege changes without explicit current approval. Prior failed
pushes were connector credential-scope failures, not permission to
bypass auth. Source and actual results outrank historical prose.
