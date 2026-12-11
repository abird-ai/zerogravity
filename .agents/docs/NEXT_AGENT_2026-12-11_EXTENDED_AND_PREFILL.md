# Starting prompt — ZeroGravity continuation, 11 Dec 2026

Copy the following prompt into the next agent session.

---

Take over `p/abird/zerogravity`, repository
`/home/pvl/spaces/abird/src/zerogravity`. Work on the existing main
checkout only. **dotlink---l5 is the only source-authoring connector.**
X2 is AMD/ROCm execution and validation only; A1 NVIDIA execution and
validation only. Never originate source edits on X2/A1.

## Read before implementing

Read the actual documents, not just the inventories, in this order:

1. Root `AGENTS.md`; `.agents/plans/README.md`, `TODO.md` and
   `FULL_IMPLEMENTATION_PLAN.md`.
2. `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-11_EXTENDED_AND_PREFILL.md`
   §§0–9 in full.
3. `.agents/docs/ROCM_EXTENDED_AND_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-11.md`
   §§A–F; `HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md`;
   `ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md`.
4. The new numeric and original 11 Dec real-workload baselines,
   `CURRENT_BASELINE.md`, complete live model-execution TODO and
   linked specifications, benchmark policy in
   `tools/serve-workloads/README.md`.
5. Follow the master's entire historical reading chain, including
   10 Dec flight-boundary and earlier masters/history, original
   October architecture/archive, decision register, all actual
   specifications and owning TODOs. Earlier next-agent prompts are
   historical, not commands. Read large files by line ranges, check
   actual EOF and connector truncation, record completed reading.
   Do not claim full orientation from a filename inventory.

## Recover first, then continue

**Later accepted checkpoint (07:43 UTC):** b3b6e196 accepted the paging
candidate after recovering only the remaining two phases; 963def6c
records the completed 0.8B/27B C8 reprofiles and scoped lifecycle cleanup.
Both L5/X2 main checkouts were synchronized. Use the current baseline and
owning TODO. The dated recovery description below is historical. Next
independently screen explicit 27B C8 R64/page128 at context2560/75GiB,
not another 0.8B attribution or gate recovery.

At the last recovery snapshot accepted runtime on L5/X2 was
`a4f311393f8f707d07c80f35ac0ffc7821b1d63e`. Actual current HEAD,
source, tests and live plans take precedence over this snapshot.
Verify both checkouts, index/working tree, process/job ownership,
device occupancy and actual job/artifact receipts. Preserve unrelated
dirty files and any legitimately newer commit. Do not restart completed
80K/16K or profiler jobs. Both 2B sustained-output provider samples
completed, 13-phase gate passed, and 0.8B contiguous C8 profile
completed on retry. The latter attributed ~88% of wall before last
first text to the two generic member-attention kernels.

A separate lane then implemented the scoped same-R64 0.8B C8 paging
candidate. Actual physical differential, 128-request four-arm ABBA
and the 8-request wire probe passed at their recorded scopes;
the measured 8K:128 native median TTFT improved from 81.114s to
14.985s and raw throughput 11.411 to 54.573 tok/s. This is not a
fresh matched vLLM comparison. At 07:07 UTC the candidate was still
uncommitted; 11 of 13 assembled gate phases passed, portable-release
incomplete and tooling unrun after outer timeout. No observed failed
phase. See `tmp/zg-08-prefill-attribution-20261211/record.md` on L5,
the actual X2 logs, candidate patch/source and live baseline. Verify
whether the original owner has since finished. If the exact candidate
remains pending, recover **only the remaining two phases** on unchanged
source, after checking ownership. Then make the signed accepted
checkpoint and sync X2 using a verified Git bundle. Do not replay
completed measurements or apply stale overlays. If a later accepted
descendant exists, continue from it.

Next follow X2-07/08/09 in the live queue. Reprofile the selected
0.8B path, close remaining long/extended capacity and performance
gaps, and choose the next largest measured safe opportunity.
Keep actual independent GDN preparation, legal HIP capture and
shape-stable refill on the roadmap. Separate CUDA27B numerical
correctness, desktop maintenance and other deferred host/input
work. Address the concrete harness cleanup tasks in the recovery
note while doing the next phase, not a new general orchestration
framework.

## Operating and success criteria

Beat optimized vLLM on original BF16 0.8B/2B/27B across all thirteen
numeric workloads at C1/C8 and qualified wider scopes: lower TTFT
and generation cost, higher equal-output throughput. Medium/Long
and Extended drive optimization; short is useful rapid diagnosis,
not exempt from final acceptance. Natural EOS, real counts, no
forced cap substitution; only estimate the longer arm for
equal-output comparison. Do not hide missing cells or non-fitting
cases or confuse device union with additive host wait time.

Preserve exact source arithmetic, independent state/physical owner,
admission, cancellation, completion and fault-retention semantics.
Keep the accepted direct compact KV, R512 singleton, smaller GDN
tiles, aligned packed QK stores and scoped reusable primitives.
Do not blindly reintroduce rejected grouped R4/R2, unrestricted
prefill, actor-only/table coalescing or arbitrary persistent
workspace caching. Prefer clean, intuitive, robust, maintainable,
composable Rust; measured hot-path optimization, fast feedback
and meaningful existing tests, not evidence ceremony.

Use the existing mandatory private-network harness for actual
execution. Normal declared Nix/Cargo dependency acquisition is
authorized. Explicitly bounded host admission is allowed where
actual physical fit permits; no OS/device/network/trust changes,
new weights or spending. No destructive Git, new branches/worktrees,
push/publish/tag/deployment or changes to another owner's work.
Preserve the user root README. Signed coherent local checkpoints,
verified bundle synchronization of existing execution main.
Never alter trust to resolve missing signer-principal verification.

Work in approximately 30-minute coherent turns. Recover jobs by
known IDs, preserve logs, do not blindly relaunch after a lost
response, separate provider arms and gate phases within outer
deadlines. Complete and retire owned jobs before yielding.
Update live TODO and baseline as work is accepted; historical
handoffs are navigation and evidence, not competing plan authority.
Report actual results, unresolved failures and next action
concisely, then proceed.
