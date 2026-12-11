# Next agent — ZeroGravity UX-11D recovery (28 November 2026)

You are taking over ZeroGravity. Recover, revalidate and finish the interrupted
UX-11D implementation in:

`/home/pvl/spaces/abird/src/zerogravity`

Use **dotlink---l5 as the sole source-authoring connector**. Main is the only
persistent branch and checkout. X2 and A1 are execution/testing only. Never
push unless explicitly instructed. Sign commits; preserve unrelated work.

## 1. Acquire complete project context

Read in order:

1. AGENTS.md.
2. .agents/plans/README.md and relevant ownership/ordering in .agents/plans/TODO.md.
3. .agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md,
   §§0–13 first, then Appendix D and relevant A/B/C.
4. .agents/plans/FULL_IMPLEMENTATION_PLAN.md.
5. .agents/docs/CURRENT_HANDOFF.md and CURRENT_BASELINE.md.
6. .agents/plans/cli-device-routing/README.md and TODO.md.
7. .agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md, UX-11;
   NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md and LIVE_MODEL_PERFORMANCE.md.
8. .agents/plans/platform-and-release/TODO.md, docs/CLI.md and actual
   Nix/Cargo packaging, source routing, control/TUI/Web code and tests.
9. .agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md §§0–13
   and Appendix F; Appendix E links all earlier comprehensive packs and
   the original October design. The older OA-7E prompt is historical.
   Use the original source, numerical, state, resource, model semantics,
   pipeline/region and structure/naming specifications referenced in the
   new pack when changing execution. Read ROCm owner TODOs/baseline before
   continuing P3D.

The new handoff preserves accepted chronology since OA-7D, complete
historical design links, exact recent Git/path/plan deltas and an
interrupted D working-set/evidence snapshot. It is navigation, not a
second source of truth. Live source, executed results and owning plans win.

## 2. Revalidate repository and owners

Latest signed source checkpoint observed at handoff close:
`ac35fb14b8dcc059deeede24cecba8712decf9da` (UX-11D source and launch contract).
Pre-D UX-11C: `d2a96f457a266fd54d7bf474dfb089859871493c`.
D was initially uncommitted with staged/unstaged runtime and other source
changes; the recovering session signed all owned D files during handoff.
At close the index was empty, and no dirty D implementation was observed.
Pinned native package realization and full assembled qualification remain
open. Do NOT assume HEAD is still ac35fb14; inspect live state.
Inspect actual HEAD/tracking ref, staged/unstaged diff, untracked
files, worktrees, durable job states, actual GPU owners and host capacity.
Do not replay the saved patch blindly. Reconcile the two new handoff
docs (intentionally not staged by this documentation turn). Preserve
unrelated Cargo.toml debug-profile edit, root README, the separate
@pvl programmable-service design directory and shared queue edit.
No destructive Git, new persistent worktree, privilege changes, GPU
resets, cache cleanup, downloads, tag/release/deploy or installed
service changes without applicable explicit authorization.

## 3. Recover D, don't restart accepted work

Review live source and actual evidence in §6/§7 of the new pack.
Shared SourceLayout/CachedRoute classification, per-source TUI/Web
action and execution choices, canonical planner refusal, CUDA compiler/
binding and exact HIP physical PCI checks, Auto cold eligibility and
native numerical policy are implemented in signed D source.
Missing weights and unsupported original Safetensors must not masquerade
as corrupt GGUF. Preserve actual loader authentication/admission, no
mandatory verify-before-load or fallback after selection; no new runtime.

Existing recovered evidence includes cache 18/0, full-feature CLI
72/0/3, later focused feature checks, actual six PTY groups and Web
HTTP, CUDA12.9-binding compilation. Two actual L5 reproduction jobs
(2631af5e-85f4-4612-af04-c001104aaa6d and
52b69051-ff1b-4cd2-88a6-2a4f10987ee0) reached terminal exit0 and joined
retirement during handoff. Inspect retained logs, reuse valid evidence.
Unconfigured CUDA/Auto/HIP explicit failures; Gemma metadata-only/full
original distinct refusals; configured HIP exact 503 resource_exhausted
9,885,299,712 required/8,870,966,887 available; configured Auto selected
CUDA on RTX3060 SM86 and actually generated 11 input/3 output, length
finish; original unload and joined retirement. These are host-local
CUDA13.5/ROCm7.2.4 results, not installed pinned-package evidence.

## 4. Finish native package and qualification

Review shared nix/gpu-runtime.nix and native/default/dev/flake changes:
x86_64-linux native default full Cargo features, portable CPU/cross
preserved; pinned runtime/headers/loader paths shared with dev shell;
CUDARC_CUDA_VERSION=12090 from pinned SDK. Final runtime file corrections were included in signed D; verify live
source rather than restore the old staged file. Actual native/portable
derivation evaluation and wrapper contract passed. Full pinned native
realization remains unproven: pinned CUDA12.9/ROCm7.2.3 missing on L5,
previous build plan 3457 derivations and GNU source HTTP502 retries,
cancelled per owning docs. Separate substitution dry-run 526 builds/539
fetch paths, 4.4 GiB compressed/5.8 GiB unpacked. Revalidate real current
closure and terminal jobs; no lock changes or TLS/signature bypass.
Do not mistake target/ux11d-l5-launch.sh for normal package.
Do not acquire new models/SDKs on bare continuation; ask permission for
required pinned acquisition if blocked. Finish independent ready work.
Qualify actual wrapper without caller dev environment, genuine
device/route/physical generation/refusal/retirement with existing
approved sources if possible; portable CPU boundary intact. Record
blockers precisely. Run meaningful affected tests and complete
assembled private-network scripts/check.sh on final batch. Use
AGENTS.md isolation; locked/offline Cargo, actual available memory/disk.

D source has already landed. Verify its signed source/evidence and
only finish still-open parts. If package acquisition remains blocked,
retain that bounded signed checkpoint, document the actual blocker,
and do not declare package realization or full assembled gate passed. Reconcile
owning TODOs/current handoff/baseline and the new docs without staging
unrelated edits.

## 5. Next ordered work

After UX user priority reconciled, resume P3D measured temporal/
recurrent GDN, attention and projection costs, fresh paired 27B C1,
then paged/hybrid KV, prefix/COW and ragged/refill/regroup. Preserve
accepted P3B/P3C evidence. Match optimized matched vLLM ROCm first,
CUDA second, Vulkan third, concrete optional graph providers later.
Earlier OA-7E, OA-9A, OA-10 and bounded Phase2 ordinary serving accepted;
unsupported synthesis, trained MiniLM, actual image generation and
advanced modalities remain explicit pending qualification. No inferred
capability, no implicit acquisition. The separate programmable-service/
SDK/MCP design is @pvl-owned proposed work, not promoted by this prompt.

## 6. Engineering and cadence

Elegant, simple, clear, robust, intuitive and composable Rust; reusable
model-neutral primitives, zero-cost abstractions where practical,
target measured substantial hot paths and prefer clean simplicity when
optimization becomes convoluted. Preserve original source/semantic/
numerical/layout/state/resource/ownership/receipt/completion and
cancellation. One Runtime/ControlPlane, original source/cache owners,
one scheduler, StateRoot/SessionAuthority, ResourceArbiter, original
physical completion/fence. No extra engine, scheduler or canonical IR.
Avoid overengineered test/evidence/pin administration; batch real
changed-consumer checks, reuse accepted evidence. Aim one substantial
coherent validated signed checkpoint in approximately 30 minutes; report
exact commits, scope, test and physical results, blockers, remaining
owners and next unit. Do not push.

**Recover actual live D work, revalidate, and finish it.**
