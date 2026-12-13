# H8c — reuse, marginal backing and repeated-spill avoidance

13 Dec 2026. Parent H8b `570a8092`. Original native BF16 Qwen3.5
0.8B/2B, X2 gfx1151, explicit Reference64 local tiers. Kernel campaign
parked at `6a0bf4eb`. H8b enables idle movement at full logical
capacity, but moves small F1024 to RAM and later SSD, incurs repeated
restore latency, and some moved checkpoints are evicted without use.
The one-insertion survivor view is a safety forecast, not a value rank.

## Candidate

Use the existing per-entry protection Boolean as actual reuse evidence
on the explicit FIFO/LRU local-tier path. Record only after a genuine
successful exact restore of the original retained payload, with the
existing compatibility/scope/expiry/stale checks. FIFO order remains
FIFO, LRU touches remain ordinary LRU. Exact payload replacement and
exact-key insertion preserve evidence; eviction clears it. The hint
is binary for the bounded retained lifetime, not frequency, recency,
an age window or a pin. The resident-only paths retain their original
record_reuse behavior; recompute policy protections and boundaries
remain unchanged. No new per-entry metadata or history index.

GPU→RAM: among H8b's feasible surviving original snapshots, prefer
entries without observed reuse, then greater independently reusable
physical bytes (complete page sets times page bytes plus complete
vector sets times vector-set bytes), then original cold order.
Compute gains with the existing bounded singleton subset coverage;
shared backing, pinned/escaping snapshots and incomplete planes
remain excluded as before. Never price raw frontier length as
reusable backing. Same host-image reservation and actual remaining
quota; a reused root still may move if no better eligible candidate.

SSD: existing single-spill feasibility against current quota and
one useful surviving resident target. Choose target by the same
resident gain rank among feasible candidates; choose a sufficient
unique surviving host image only if it has no observed reuse,
then smallest payload bytes, then cold order. The completed
publication rechecks that reuse veto. This is a bounded transfer-volume
heuristic, not a calibrated elapsed-time model. Retained metadata
does not count as released RAM. H8b survivor proof, original
publication/Ready, pinning, quota/free floor, expiry/cancel and
physical revalidation/actual retirement are unchanged. If no unrestored host image suffices, decline optional spill.
Reuse is not an eviction or physical pin. No claim that a spill
guarantees a later successful demotion. No new policy
knob, placement owner, allocator, live I/O or arithmetic changes.

## Rejected rank-only screen

The first exact candidate added reuse preference and marginal GPU
backing rank, but only *preferred* unrestored host images.
It still spilled reused F when no other host image sufficed.
Both original models passed all new physical cases, and the
0.8B mixed FIFO/LRU58/58 output comparisons were exact, with
identical cached/work counters and all original quotas/receipts.
0.8B LRU sampled occupied-page sum91476→88704, peak4608 unchanged,
wall80.570→80.145s; FIFO sampled sum91452 unchanged,
wall88.859→88.612s. LRU SSD spills1→2 and peak SSD charge
33226752→121307136B, with no F restore improvement. Both still
two RAM/three SSD restores; hot F2/shift F/return F unchanged
tier choices. This is not enough to select rank-only movement.

Reject that candidate as a whole; preserve exact patch and
completed evidence under `tmp/zg-placement-value-20261213/`.
Patch SHA256 `4a155f3fb783005bcb39e08b8787657ab2bf0a1e2f8ddaa37f43595e670e1cf9`,
native test `740395e734c0d4274b769657deefd913c681412fab05fafb22541a87d2337b01`,
CLI `fc8a81b3204f7bbe073d7df311041d41cc82a73c51a55327e0a098adffde2f13`.
First gate stopped intentionally after six passing phases, before
CPU-product finished; no claim of its full gate. 2B HTTP/nearby
not run for rank-only candidate. The refined candidate below
retains the GPU rank, vetoes reused-host proactive spills, and
qualifies the exact final patch separately.

## Qualification

Engine exact placement reuse evidence, stale hit and foreign scope,
unchanged FIFO/LRU order, exact payload replacement and eviction.
Reuse original H8b physical full-cache/placement guards. LRU
previously spilled a real reused host survivor; now skip that
optional spill and restore the same image from RAM again after
actual insertion. FIFO still evicts original imminent root.
The original SSD guard and new independent spill cases still
qualify actual SSD publication/restore.
New four real FIFO full-cache cases/model: independent64 imminent,
shared1984 parent and2048 descendant plus independent1024;
cold-order would choose1984, new selector chooses actual independent
1024's96 reusable pages/one vector. Separate all-independent
64/128/1024/2048 case, actual successful restore of2048 makes
unrestored1024 preferable. For spill, original independent native
host1024 and128 images plus resident64 imminent and512 survivor;
64MiB host quota, target1, both host images sufficient. Choose
smaller128 unless it has actually been restored, then choose1024.
No fake backing or forced output; verify selected actual movement,
unchanged logical publication, original complete state and logits
after restore and actual extent retirement. Record selected physical
move and restore times, no statistical claim.

Real HTTP: exact H8b candidate controls, frozen mixed6 29 requests
per arm, FIFO and LRU, nearby8 14 requests per model LRU. Original
model snapshots, canonical Reference64 paged128, context18432,
active/cohort8, device24GiB/host16GiB, RAM128MiB/SSD512MiB, resident
target2, selected idle RAM enabled, TTL off, natural EOS cap128.
Equal actual admission limits and full receipt/ID/text/usage/work
audit. Compare individual F/long/phase-shift costs, actual movement,
peak occupied/allocated backing and host/disk charges. Do not
extrapolate net UMA savings or freed VRAM from occupied backing.

## Refined physical results

Eight new native ranking arms on both original models pass. Actual
shared1984/2048 roots do not receive credit for shared backing;
independent1024 moves, releases96 pages and one vector set. Actual
reused2048 is preferred for residency over the independent1024.
Both restore complete original state/logits exactly. Actual128 host
spill is smaller than1024 when both suffice; a reused128 is excluded
and the unrestored1024 moves instead. The actual move/restore ms
(single observations, not statistical bandwidth) are:

| Model | Independent1K move/restore ms | Reuse-ranked1K move/restore ms | 128 SSD move/restore ms | 1K SSD move/restore ms |
|---|---:|---:|---:|---:|
|0.8B|6.210/2.750|6.475/3.322|24.414/13.959|31.150/21.396|
|2B|13.577/4.872|13.415/4.434|40.213/13.958|50.967/21.246|

Four previous full-cache arms still release192 pages/one vector and
survive ordinary insertion; reused LRU RAM stays RAM and restores
twice, FIFO restores once then expires by ordinary eviction.
Original RAM/SSD guard tests pass, all original scope/Ready/quota/
cancellation/retirement unchanged. Eight new complete state/logit
comparisons plus six full-cache restore comparisons exact. Four
refined physical lifetimes retire cleanly. Engine exact reuse test
passes FIFO/LRU and stale/foreign cases without changing replacement.

## Refined serving results

| Model | Policy | Executed tokens old/new equal | Wall old/new s | Demotion/spill/RAM/SSD old→new |
|---|---|---:|---:|---|
|0.8B|lru|102237|80.570/80.356|7/1/2/3 → 6/1/5/0|
|0.8B|fifo|118621|88.859/88.694|8/1/2/3 → 7/0/5/0|
|2B|lru|101939|137.203/137.112|7/1/2/3 → 6/1/5/0|
|2B|fifo|118323|149.547/149.289|8/1/2/3 → 7/0/5/0|

| Model/policy | Shift F TTFT old/new ms | Return F TTFT old/new ms | Peak occupied pages | Final occupied pages old/new | Peak SSD old/new B |
|---|---:|---:|---:|---:|---:|
|0.8B lru|51.799/32.48|52.312/30.146|4608|3072/3840|33226752/121307136|
|0.8B fifo|50.69/33.013|64.479/30.355|4608|3840/4608|33226752/0|
|2B lru|62.579/44.338|65.738/43.246|4608|3072/3840|33226752/121307136|
|2B fifo|62.949/45.01|71.79/40.909|4608|3840/4608|33226752/0|

Both models and original policies retain exact cached/work counters,
all five mixed off-tier restores now RAM rather than two RAM/three
SSD. Peak occupied pages4608 and actual admitted38016 page/22
vector limits unchanged. Extra final occupied backing is retained
because avoided spill prevents a later resident demotion; sample
occupancy and host/disk charge differ. The LRU larger cold-image
spill can still be wasted (no SSD restore); FIFO avoids its spill.
Mixed trace-time changes -0.27%..-0.07% are
single observations, not statistical throughput. No net UMA saving
or freed VRAM claim. This addresses repeated disk-read latency,
not all RAM restores or optimal movement. Keep the negative
rank-only witness and the tradeoff of retained faster backing.

| Model | Nearby8 work | First E old/new TTFT ms | Repeat E old/new TTFT ms | Movements/restores old→new |
|---|---:|---:|---:|---|
|0.8B|43963|79.373/80.786|37.204/36.836|3/2/2/1 → 3/2/2/1|
|2B|43743|107.132/105.195|45.649/45.518|3/2/2/1 → 3/2/2/1|

Refined144/144 exact paired outputs,144 new measured requests,
six serving lifetimes; additional58 same-candidate FIFO/LRU exact.
The prior rank-only58/58 screen is separate, not included in these
144 pairs. Nearby8 retains H8a's compatible RAM64 choice and
subsequent resident publication, with unchanged executed work.
Original opt-in tier route only; resident-only policies/defaults
and kernel unchanged. No additional per-entry metadata.

## Next

Measure spill usefulness across successive ordinary admissions:
H8c preserves reused RAM but LRU still writes one unused cold image.
A one-insertion survivor forecast is sufficient for movement now,
not proof a separate spill will enable a later demotion. Consider
conservative next-admission feasibility and actual observed reuse,
without credit for future physical retirement or adding an allocator.
Then consider safe promotion of repeated idle restores and broader
independent tier eviction/value only where measured.

## Acceptance

All13 final-source workspace phases passed. Exact refined overlay
`cde30885692d7e51a7234789aed94b373fe41796b4d2fefc385d2ab9e7ee9e6f`;
native binary `aa7b4cacc17a0d5c1ec856eecff7f5f6fdf20bbf61a47b6059f271b257c84389`;
CLI `b1789a4f9799cfcf617c164df80911252dc6fe7c069e11509508405956cad499`.
Original rank-only gate intentionally stopped at six passing phases;
refined gate independently rerun. X2 returned to H8b after exact
overlay, idle283406336B, busy0, KFD0 and no named/retained extent.
L5/X2 scratch `tmp/zg-placement-value-refined-20261213/`:
candidate.patch, gate.log, build/guard/HTTP logs, results and
lifecycle receipts, audit-final.log/audit-summary.log.
Reader SHA256 `c08beddafe64a69644252833e4e418ca93e943b08c51c7c8c233351cfdbf91a1`;
audit `3329bdd1dca3935315d190d41af199f7ee9487eb36fecaa25d4b8a7bf06c8684`.
All owned jobs retired, A1 untouched. No upstream push.
