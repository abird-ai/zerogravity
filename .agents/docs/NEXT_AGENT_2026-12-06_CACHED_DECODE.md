# Starting prompt — ZeroGravity, 6 December 2026

Copy this prompt into the next agent's session:

> Take over ZeroGravity on the existing `main` checkout. Read `AGENTS.md`, then `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md`. Follow its reading order for the original design, decisions, complete history, live plans and measured baseline. Check `git status --short --branch` and `git log --oneline 6cab5d4e..HEAD`; preserve any newer work. If the checkpoint is absent, say so rather than resetting or pushing.
>
> Start by briefing me on what actually ships, what was rejected or only measured, the native 2B gap to optimized vLLM, and the open work by owner. Propose the next bounded ROCm weight-projection experiment: what must be proved, measured and preserved before it could ship. Keep the independent 27B CUDA reference gap and desktop maintenance separate. This is orientation only: do not edit code, launch hardware, acquire weights, push or deploy unless separately instructed.
