# Next agent — ZeroGravity programmable stack, 29 Nov 2026

Use **dotlink---l5 as the ONLY source-authoring connector**.

Continue in `/home/pvl/spaces/abird/src/zerogravity`, on the existing `main` checkout.
Do not create a persistent side branch or worktree.

## Read in order

1. `AGENTS.md`.
2. `.agents/plans/README.md`, the current delivery order and the active
   programmable-service ownership line in `.agents/plans/TODO.md`.
3. `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md`
   — §§0–14 first. Its appendices preserve the original design/specification map,
   complete historical handoff chain, exact post-UX11D Git ledger and stale-prose corrections.
4. `.agents/plans/programmable-service/TODO.md` and current-surface notes plus §7
   in that plan's `API_AND_PROTOCOLS.md`.
5. That plan's `README.md`, `IMPLEMENTATION_PHASES.md` and
   `COMPOSITION_AND_ADAPTIVE_EXECUTION.md`; relevant sections of
   `.agents/plans/FULL_IMPLEMENTATION_PLAN.md`.
6. Actual affected source/tests, current worktree/staging and relevant live jobs.

## Accepted checkpoint

Implementation: `f9368ec1be366cc2453eeadacb6e0005a84786a4`.
Recovery and final-gate evidence: comprehensive handoff §0.

The interrupted operational MCP work is complete on its recorded scope. The
initial host was `b262daba`; the newer checkpoint adds supported native model,
source, settings, listener and cache management plus bounded Service-owned
inference through the same generated MCP schemas. It also fixes SDK internal
error-write stalls, reserved-receipt shutdown draining, source-root authorization
through both edit paths and inactive-feature discovery schemas.

Start by verifying current HEAD/worktree and this accepted boundary. Reuse its
applicable evidence; do not replay completed F1/F2/F3 or the initial MCP host.

## Next implementation unit

Continue the next open **PS-M1 explicit acquisition preview/pull projection** over
existing native `Client` operations. Preserve source selection, explicit acquisition
intent/consent, payload holds, exact cache/source identity, bounded retained
operations, cancellation, fixed grants and reconnect ownership. Source browsing
and model loading must not silently acquire weights. Qualify the complete useful
workflow with existing authorized inputs and controlled fixtures; no new model
weight download is authorized by this prompt.

MCP authorized resources/notifications/HTTP and M2 authenticated native attachment
remain separate following units. Ready ROCm, CUDA and memory/capability lanes are
independent; MCP completion is not their gate. Read their owners before touching them.

## Preserve

- One Rust engine and original source, scheduler, StateRoot, physical resource,
  completion/quarantine and receipt owners. No additional job store or inference loop.
- Simple, elegant, efficient, composable Rust; reuse existing primitives. Work in
  substantial end-to-end units and avoid per-helper fixtures/evidence bureaucracy.
- Service-owned accepted work survives adapter disconnect. Explicit cancellation
  drains original receipts; unknown physical completion never grants retirement.
- Restricted local-source edits cannot grant new filesystem roots. Immutable
  grants and compiled capabilities govern native dispatch and protocol discovery.
- One authoritative dependency/lock/toolchain workflow. Ordinary declared build
  dependency acquisition is authorized; source/payload/device/host-policy boundaries remain.
- Root README bytes and unrelated work. Recovery entry had an unrelated Cargo.toml
  dev-profile edit plus untracked `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md`
  and `.agents/archive/2026-q4/notes/NEXT_AGENT_2026-11-28_UX11D.md`; inspect current status before
  touching anything. Do not stage another owner's changes.
- Signed commits; no push, tag, release, deployment or destructive operation without
  explicit authorization. L5 authors source; X2 is shared AMD execution/testing only.
- Follow required isolation and final scripts/check.sh gate. See the verified L5
  wrapper in comprehensive handoff §14. Keep build/device ownership explicit,
  inspect every outcome and supervise your jobs through joined completion.
