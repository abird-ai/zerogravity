# Next agent — desktop product parity and release continuation

Copy the text below into a new agent conversation. This is a navigation
prompt; current source and live plans outrank all old prompts.

~~~text
Use dotlink---l5 as the ONLY source-authoring connector.

Continue p/abird/zerogravity in
/home/pvl/spaces/abird/src/zerogravity
on the existing main checkout. No new branches/worktrees. A1 is
execution/testing only; X2 is shared AMD execution/testing only,
with verified exact L5 commit sync by Git bundle when needed.

Read in order:
1. AGENTS.md completely.
2. .agents/plans/README.md and active ownership in .agents/plans/TODO.md.
3. .agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md
   §§0–14 (current source/recovery and all user-priority decisions).
4. .agents/docs/DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md
   (exact post-30-Nov commit history, original doc chain and live owning-plan
   navigation; expand relevant open work/specs, not just the summary).
5. .agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md
   §§0–14 and its appendices. Its complete history/open-work companion
   preserves the original Oct design and all earlier history:
   .agents/docs/PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md.
   Follow actual original design/spec links when relevant. Older prompts
   are historical and do not override the current user-priority order.
6. .agents/plans/platform-and-release/TODO.md, then the linked specs and
   .agents/plans/model-acquisition/TODO.md,
   .agents/plans/programmable-service/{TODO,API_AND_PROTOCOLS,IMPLEMENTATION_PHASES,COMPOSITION_AND_ADAPTIVE_EXECUTION}.md.
   Read the actual cache and native transport source before editing.

Recovered implementation is 7318982eff7469d06c2e82dc6edee1401335463d
(feat(cache): preserve exact artifact names on APFS and enable macOS
acquisition), following 364fb3d0. The handoff documentation commit
does not change runtime source. Inspect live HEAD/status and any known
jobs first, do not reset/reimplement accepted APFS work. Exact names,
case-insensitive APFS and Unicode spelling, descriptor-relative cache,
private ACL/ownership, volume and atomic publication contracts stay intact.
Native macOS execution still needs the actual target runner; distinguish
cross-link/startup from hardware, numerical and filesystem qualification.

Continue the active user-priority platform-and-release lane:
- Next: finish remaining desktop cache/acquisition portability (Windows),
  authenticated local transport and complete product profile on Windows
  and macOS through existing shared owners. Preserve the Mac cache port,
  desktop host admission/cancellation, original cache identity, private
  peer credentials, exact Service grants, serialized attach-or-embed and
  joined cleanup. Resolve concrete pending release-build/native-runner
  issues, without rerunning all previous validation for every helper.
- Then separate compiled CUDA FlashAttention/FlashInfer availability,
  compatible runtime/provider artifacts, cold selection and actual
  qualification. Default CUDA releases should have optional provider
  support without mandatory vendor/C++ startup linkage, built-in retained,
  actual device/shape/ABI/numerical contracts, price only selected scratch,
  no hot-loop discovery/allocations or post-submit fallback.
- Then dynamic musl Vulkan on both architectures (compatible native musl
  loader/driver), keep static musl CPU-only with full product. For CUDA/HIP
  on musl reuse the existing authenticated native Service/Client attachment
  to a compatible GNU GPU host; no per-operator IPC or mixed libc.
- Gemma 4 expansion across distributions and production execution LAST.
  Existing model contracts/candidate features are not proof of support.
  Direct Metal remains later. Windows ARM64 MUST remain CPU/CUDA/Vulkan,
  no HIP/ROCm per explicit user correction. Windows x86-64 retains HIP.

Keep the broader original architecture and all other owning TODOs intact.
One Rust mathematical engine, original source/StateRoot, physical
ResourceArbiter, fair worker/cohort, actual completion/quarantine,
Service/Client and native transport owners. No duplicate runtime/cache/
scheduler/MCP engine. Work in substantial cohesive batches. Favor clean
composable reusable primitives and static dispatch/borrowed data/zero-cost
abstractions wherever natural; keep cold discovery/config out of inference
loops. Simple high-performance design first when straightforward;
otherwise clarity/correctness and measured hot-path optimization.
Do not overengineer granular tests, checks, evidence or per-helper
acceptance. Use existing fixtures and relevant focused checks, full
scripts/check.sh on the assembled batch. Reuse accepted unchanged results;
do not overclaim compilation as physical execution.

Limit each user turn to about 30 minutes, checkpoint at the next coherent
signed commit and pause. Own only explicit files; preserve other work,
root README, existing trust, private network isolation and gfx90c hold.
Use normal declared dependency acquisition, then locked/offline isolated
execution with approved inputs (AGENTS.md harness). No unauthorized model
download, push, tag, release, deploy or destructive operation. No
unsupervised active connector jobs at checkpoint. Report actual completed
behavior, blockers/decisions and the next larger implementation slice.
~~~
