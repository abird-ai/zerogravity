# ROCm three-tier prefix retention policy comparison — 13 Dec 2026

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

## Reconciled starting point

The intervening signed revisions already completed Reference64 canonical
continuation fallback, partial-hit adaptation, resident-prefix qualification,
native host images, opt-in RAM placement, bounded selected idle-backed RAM
promotion and explicit anonymous local SSD images. No repetition of those
completed increments. The other active owner completed H3b at 8388dd84
while this turn was reviewing its source and evidence. L5 remains source
owner; X2 validation only. Independent read-only audit of H3b's seven prior
RAM/SSD/tight-quota lifetimes: 84 measured requests, 48/48 paired exact, actual
steps match predicted executed work, all retired 283406336B/KFD0/busy0.
The previous owner's final-source edited witness adds one exact pair; not a
new run in this turn. H3b report:
[Idle SSD prefix placement](ROCM_IDLE_SSD_PREFIX_PLACEMENT_2026-12-13.md).

H3b signed source 8388dd846fa3e55eb5cea51bfbf80fe10692233b synced by
verified bundle (SHA256 77303d464688434a5f4006fb3fb83946fd8a401165aa8721ba4732c2683ff72d).
X2 fast-forward successful, independently verified clean exact HEAD.
Exact final-source release CLI reused:
2d6ec7a5df489dbc15cdb5a7b2697f7081e625fc871a81c6b093d06ac084a8ef.
No source or default-policy changes, no live SSD IO, no kernel restart,
no A1 run, no push.

## Matched replacement policy: LRU vs FIFO

Both original small BF16 HIP models, original frozen 8192:128 profile
(the actual prompt lengths and natural EOS are retained), Reference64,
paged128, context18432, active8/cohort8, device24GiB/host16GiB, six
total logical entries, resident target2, host128MiB, SSD512MiB and
1024MiB minimum free space. Both arms use the same cold placement and
selected live RAM option; idle expiry off. Dedicated scratch extent
directory, anonymous files only. Same CLI/model/tokenizer/prompt hashes.
No live concurrency in this comparison. Each lifetime includes a distinct
warmup of cap8 (excluded from measurement), then five initial independent
histories, a touch of history0, two new independent histories, revisit0
and revisit1. All actual responses, cached frontiers, model steps,
transfer counters and charged placement counts retained.

| Model | Policy | Measured requests | Executed model steps | Active wall, s | Touched-history revisit TTFT, ms | Final occupied pages |
|---|---|---:|---:|---:|---:|---:|
|0.8B|LRU|10|66852|39.56|47.95|3840|
|0.8B|FIFO|10|75044|43.36|2993.29|4608|
|2B|LRU|10|66678|69.04|56.04|3840|
|2B|FIFO|10|74870|74.68|5483.10|4608|

Both models10/10 paired exact; all four graceful lifetimes and physical
retirement. At fill, both policies actually have four resident roots,
one RAM image, one SSD extent, 3072 occupied pages. Touch0 restores8192
from RAM. After new5 and new6, LRU retains that touched RAM root whereas
FIFO evicts it. LRU revisit0 restores8192, FIFO replays all8197 actual
prompt tokens. Revisit1 replays in both arms. Same actual output lengths
and wire IDs; exactly8192 fewer executed steps per LRU workload.
Final LRU5 resident/1 RAM/0 SSD versus FIFO6 resident/0 RAM/0 SSD.
This is a recency-sensitive sequence, not an all-pattern policy ranking.
The SSD extent is evicted at the full logical limit; a six-entry store
does not increase logical capacity by virtue of having SSD backing.

The existing LRU default is supported for this workload; keep FIFO
selectable. Do not introduce a new replacement mechanism solely from
these results. Occupied pool pages are not actual freed GPU backing or
global UMA memory credit.

## Exact H3b workspace gate recovery

The previous owner's final-source gate-recovery log passed source, CPU,
SDK, cache and references. Recovered all eight remaining phases on clean
signed8388dd84 under the mandatory isolated private-network harness:
GPU, CPU-product, serving, native-protocol, native-UI, acquisition,
portable-release and tooling. Exit0, all13 exact final-source phases.
No reliance on the earlier pre-visibility-delta GPU check. No source
change or GPU workload on L5.

Evidence:
- L5 `tmp/zg-ssd-placement-20261213/gate-recovery.log` (previous five).
- L5 `tmp/zg-tier-policy-20261213/h3b-gate.log` (remaining eight).

## Actual idle TTL comparison

Same physical budgets, LRU in both arms, expiry off vs60s idle TTL.
Each arm fills six entries, touches history0, holds for an actual61s,
then revisits0/1/4. Warmup excluded. Same prompts and natural EOS;
each completed pair exact.

| Model | Policy | Actual hold, s | First revisit cached tokens | First revisit TTFT, ms | Entries after first revisit | Occupied pages | Disk bytes | Total executed steps | Active wall, s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0.8B|lru-hold|61.002|8192|53.52|6|3072|121307136|42298|29.57|
|0.8B|lru-ttl|61.002|0|2873.91|1|768|0|66746|38.07|

The real idle hold itself does not reclaim entries. Health observes six
retained roots (4 resident/1 RAM/1 SSD) and unchanged charged state
at both endpoints. The first post-TTL lookup expires the old roots;
the subsequent replay publishes one new resident root. SSD charge
drops to zero, RAM images retire, and occupied pages3072→768.
The three revisits replay24448 additional model steps versus no
expiry. This qualifies lazy expiry, not a background deadline for
freeing physical memory. Keep TTL opt-in; a short idle TTL trades
retention for replay cost. No new default.

The 2B expiry comparison did not complete within this bounded
campaign. No paired 2B TTL result claimed. See raw expiry.log;
complete this comparison independently at the next boundary.

## Ownership, exactness and retirement

New policy qualification: 29/29 paired exact, 58 measured
requests across 6 completed matched-arm graceful lifetimes.
All matched requests use actual token/finish/step observations,
one disk operation maximum per request and bounded placement
counts/charged bytes. Every matched lifetime retires its sampled
283406336B baseline, KFD0/busy0, anonymous extent directory empty.
No new source code, default, logical capacity, kernel, live SSD
IO, or persistence changes. No broader provider or live policy
qualification implied.

Evidence X2 `tmp/zg-tier-policy-20261213`: recency.log, expiry.log,
results/{recency,expiry}, report.py, summary.json and lifecycle
receipts. L5 authored and transferred exact harness scripts in
same scratch location, independent H3b audit.py and gate log.
Completed arms only in paired summary; partial raw arms retained.

## Next bounded comparisons

1. Reuse the same signed H3b release, six logical entries and the
   original physical budgets. Repeat a mixed live/idle arrival
   sequence for LRU and FIFO, retaining actual selected RAM
   restore/refusal, disk-only live replay, leader p95/max gap, total
   model steps, TTFT, and tier occupancy. The H3b prior mixed workload
   compares RAM-only vs SSD, not replacement policies.
2. Measure competing compatible frontiers. Construct related canonical
   histories with a longer SSD root and shorter resident/RAM root,
   with a controlled full64 delta (64/128/256/512/1024 tokens).
   Record actual available candidates and placement; refuse the run
   if that competing geometry did not occur. Compare explicit cold
   restore and shorter-root-plus-prefill paths on the same prompt
   and physical budget, exact output and private state witnesses.
   Compare full-path elapsed time and transfer refusal rather than
   inferring marginal prefill cost from full cold prompt TTFT.
   Current idle lookup selects the longest compatible frontier;
   selected live path excludes SSD. Do not change those semantics
   until the measured alternative warrants it. Keep exact semantic
   lookup, authority, publication and admission checks unchanged.
3. Consider one small cost-aware selection refinement only after
   these measurements. Account for additional prefill work, restore
   and verification cost, live transfer restrictions and actual
   reclaimable ownership. If considering size-aware eviction, use
   mixed short/medium/long independent and shared histories, actual
   native byte and physical reclaim eligibility, same quotas and
   access trace; compare against LRU/FIFO, not guessed hit counts.
   No new scoring/registry framework, extra logical entries,
   automatic trim, background transfer, or default-policy change
   without evidence. Frequency/scan resistance and adaptive
   policies follow only as justified by measured workloads.

Bounded-campaign note: the independent 2B no-expiry arm completed
all9 measured requests and retired cleanly. The 2B TTL arm completed
its five initial cold requests and touch, then deliberately refused
the hold because the shared deadline had insufficient time remaining
(TTL+90s guard). No 2B paired TTL outcome claimed. Provider shutdown
restored the sampled283406336B baseline, KFD0/busy0, and an empty
owned-extents directory. Preserve the control and partial raw evidence;
restart only the TTL arm in a separate bounded lifetime.
Paired summary SHA256
de6fc4b1b19a343d3356e887a2686e9d3db4e71eebac14e83b14e67cd159d2af.

## 13 Dec recovery and next measured result

The previously interrupted2B TTL arm completed separately; both
models18/18 matched expiry exact. New mixed live/idle LRU/FIFO
22/22 exact; LRU's selected RAM attempts refuse on current idle
backing, both policies replay. Combined60/60 paired exact across
12 complete lifetimes. Actual competing tier frontiers measured
on both models8K/16320;180/180 logits and60/60 full state exact.
See [follow-up](ROCM_TIER_FRONTIER_COSTS_2026-12-13.md).
The earlier incomplete-arm note is historical; no pending TTL arm.
