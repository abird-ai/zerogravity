# Starting prompt — ZeroGravity prefix reuse and retention, 11 Dec 2026

Copy everything below the divider into the next agent session.

---

Take over **p/abird/zerogravity** at
`/home/pvl/spaces/abird/src/zerogravity`.

**Use dotlink---l5 as the ONLY source-authoring connector**, including
docs, plans, tests and execution overlays. X2 is AMD/ROCm execution and
validation only; A1 is NVIDIA execution and validation only. Existing
main checkouts only; preserve all other work, staging and user-owned
README/assets. No new branches/worktrees, destructive operations,
trust changes or pushes without explicit authorization.

## Establish complete context first

Read the actual documents, not just their inventories, in this order:

1. Root `AGENTS.md`, `.agents/plans/README.md`, `.agents/plans/TODO.md`,
   `.agents/plans/FULL_IMPLEMENTATION_PLAN.md`.
2. The authoritative comprehensive master:
   `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-11_PREFIX_REUSE_AND_RETENTION.md`
   §§0–9 in full; then
   `.agents/docs/ROCM_PREFIX_REUSE_HISTORY_AND_OPEN_WORK_2026-12-11.md`
   §§A–E and
   `.agents/docs/READING_MAP_2026-12-11_PREFIX_REUSE_AND_RETENTION.md`.
3. The complete active prefix design and serving/memory TODOs:
   `.agents/plans/serving-and-speculation/PREFIX_REUSE_AND_RETENTION.md`,
   `serving-and-speculation/TODO.md`, `BATCHING_AND_PAGED_STATE.md`,
   `memory-and-streaming/TODO.md`, `ELASTIC_CONTEXT_AND_RESIDENCY.md`;
   all linked state, resource, compatibility, scheduler, security,
   authorization, CLI/API and completion specifications. Inspect live
   prefix index, source-text adapter, snapshot/fork, page/vector pool,
   resident lease and HIP actor alias proofs and actual tests (master §5).
4. Current baseline, numeric/workload specs and full model-execution
   TODO. Read previous 11 Dec EXTENDED_AND_PREFILL master/history,
   HARNESS_RECOVERY_AND_CONTINUATION and ROCM_08_C8_PREFILL_ATTRIBUTION.
   Follow the new master's entire historical reading order through
   the older comprehensive masters, original October architecture,
   decision register, all specs and owning plans. The reading map gives
   all surviving paths and actual snapshot lengths. Use line ranges
   for long files, verify EOF/truncation, carry completed reading
   ranges across windows. Do not claim full orientation from inventory.

## Revalidate before implementing

At this handoff's inspected snapshot both L5/X2 main were
`4a5c7c66a9f04b863b9e3c7d4158caf53c279a69`; latest runtime
`56d0bf237bca8c694e99650ca29dd92f77a54ce3`. There may be a newer
documentation checkpoint or concurrent implementation. Revalidate
actual HEADs, ancestry, ownership, working trees/staging, durable jobs,
processes and evidence. Preserve any newer legitimate progress; don't
apply stale overlays or stop another owner's job. L5 had unrelated
docs/DEVELOPMENT.md and nix/{checks,cross,native,source}.nix edits.
X2 initially clean/idle276557824B, KFD0; another invocation's durable
job was observed later. Recheck current ownership before GPU use.

The user has explicitly parked kernel optimization at
`6a0bf4eb4c5073f0ead9cfd75a6462f7bbab1f7a` and activated prefix
reuse/retention. All earlier kernel qualification is preserved.
80K/16K, sustained-output, 0.8B/27B C8 paging and the subsequent
exact projection/decode/attention/GDN/wider-region stages are complete
at recorded scopes. Do not repeat them. The previous upstream push
failed due to missing GitHub authentication; no commits lost. L5
origin/main last verified/tracked586a04e2; do not change trust or
credentials without authorization, do not assume remote is still there.

The initial HIP prefix implementation at9e9a3424 was corrected by
56d0bf23 for exact repeated initialized shared Reads in native cohorts,
without permitting overlapping Writes or distinct overlapping views.
Recovery4a5c7c66 verified all13 recorded workspace phases and both
actual0.8B/2B pressure witnesses. Sequential raw and next-chat reuse,
complete-domain COW and independent cancellation pass. In C8 pressure
seven siblings each reused2048 tokens, one independently cancelled,
occupied pages300→288 on invalidation and zero after final clear;
rotated scope misses. Original +2MiB driver baseline discrepancy
remains unresolved, but both rechecks return exactly to their
newly sampled276557824B, no additional accumulation. Do not rerun
completed recovery solely from the stale provisional note.

Current measured HIP reuse works; stage1 broader listener retirement/
reload and other provider/context cells remain open. Current policy
is two-root bounded FIFO, not LRU. Alternating histories miss because
one conversation's prompt and completed continuation can consume
both slots. Check for concurrent newer LRU/capacity work.

## Continue the active workstream

Follow the single owning serving TODO and explicit milestone order:

1. Practical resident prefix/multi-turn reuse: retain current working
   measured scope; address concrete outstanding listener retirement/
   reload/rotation gaps alongside the next coherent unit.
2. **Practical reference-aware eviction/retention next:** simple
   physically byte-bounded LRU default with FIFO selectable, recency
   only after successful complete-state reuse, stable ties, bounded
   metadata and useful Auto retained checkpoint capacity. Use original
   ResourceArbiter, StateRoot, SessionAuthority and page/vector lease
   owners. Price actual backing and incoming peaks, protect active/
   private/guaranteed work, distinguish shared/live/pinned/idle/
   reclaimable/retired bytes. Do not grant physical credit from index
   reference removal or Arc counts. Compare FIFO/LRU at same actual
   admitted budget under alternating sessions and a hot older history.
   Keep cold/disabled performance and exact independent continuation,
   cancellation, pressure and retirement safe. No second allocator,
   mandatory policy DSL, radix or tier dependency.
3. Better prefix reuse: after practical capacity works, measure
   indexing (radix/hash/scan), checkpoint placement, branching,
   in-flight producers and fair cache-aware scheduling.
4. Better eviction/retention: independently configurable GPU/RAM/SSD
   and optional later remote tiers, FIFO/recency/time/size/frequency/
   cost-aware and measured exotic policies. Qualify actual movement/
   integrity and restore-vs-recompute; no double-counted UMA, no
   speculative reclaim credit, no live-authoritative-state eviction.

Scope invalidation is not permanent revocation: rotate authorization,
join original old producers, clear after retirement. An active reader
must survive cache-reference removal; late inserts cannot cross into
replacement listener scope. Preserve exact effective token history and
all jointly restorable domains, actual consumed frontier including
generated tokens, terminal feedback boundary and original numerical
contract. Missing auth/incompatible identity is a miss. Cache remains
optional, not sole owner of authoritative parked continuation.

Use the mandatory private-network harness and actual approved model
identities. Prefer simple, robust, intuitive, composable, maintainable,
high-performance Rust and meaningful existing real tests. No excessive
fixtures or evidence ceremony. Measure actual reused/computed tokens,
TTFT/ITL/goodput and physical ownership; compare against cache-off,
FIFO/LRU at equal capacity, later matched cached vLLM/SGLang.
Ordinary independent-prompt vLLM baseline is separate. Keep the
parked all-three-model kernel objective and every losing/missing/
unfit workload explicit; no Short final exemption, no forced output.

Work in substantial coherent ~30-minute units. Retire all owned jobs
before yielding, preserve other owners, run assembled checks and
signed local checkpoints with verified X2 synchronization where safe.
Update live owning TODO and baseline/handoff, report actual evidence,
limitations and blockers. No new upstream push without explicit
authorization.

Proceed with recovery/ownership reconciliation and practical retention.
