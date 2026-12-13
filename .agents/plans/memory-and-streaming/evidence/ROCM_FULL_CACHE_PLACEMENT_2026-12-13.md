# H8b — survivor-aware full-cache placement

13 Dec 2026. Parent H8a `6efdb9f7`. Original native BF16 Qwen3.5
0.8B/2B on X2 gfx1151, explicit Reference64 local tiers.
H8a mixed six-entry trace demotes one warmup64 image, then no
useful tier work because placement requires logical headroom for
one ordinary incoming checkpoint. Do not spend I/O on the imminent
victim, remove entries early, or count future quota retirement.

## Candidate

Borrow a conservative view of original FIFO/LRU survivors for one
ordinary insertion at the existing full-context upper weight.
Cold victim count is the minimum cold prefix whose removal satisfies
both entry and weight bounds; ignore exact duplicate replacement,
which can only reduce the required cold eviction in this forecast.
Recompute policies refuse this view and remain resident-only.
No eviction, cache mutation, allocation, semantic publication,
or promised physical credit. Ordinary insertion stays authoritative.
Only consider the surviving suffix for resident demotion and both
sides of SSD spill feasibility. Continue to price RAM and SSD
against currently retained bytes; imminent victims release nothing
until actual retirement. Same physical unique-backing test, pinning,
quota/free floor, complete native image, cancellation and exact
payload replacement. Revalidate survival after transfer. One
existing idle admission transfer maximum; no live I/O, no move
on a miss too short to publish an aligned64 checkpoint. Actual
request cancellation/expiry/other later publications or pressure
can change eventual survivors: this is deliberately a one-insertion
forecast, not a future-state reservation or a promise of reuse.

Original logical order and weight are unchanged by movement.
When headroom already exists, all prior candidates remain eligible.
Reference64 ordinary completion roots stay private; historical
learning keeps its original stricter headroom. Coalesced demands
may publish further entries and invalidate the forecast. No new
per-entry metadata, score, allocator, tier knob or ownership.

## Qualification

Generic count and weighted bound witness against actual FIFO/LRU
insertion after successful reuse; refuse the recompute policies.
Actual native full cache: four independent original2048 state
roots under distinct scopes, host quota64MiB, soft resident target2,
six original roots total. Attempted completed export of imminent
victim must not publish. Then ordinary demotion skips the imminent
root, moves its next eligible survivor, actual incoming insertion
evicts only original cold root. With RAM image now imminent, do
not spill it or claim its quota. Actual RAM restore moves the
entry under LRU but not FIFO; subsequent spill only when it
survives admission. Verify actual SSD restore after another
insertion in LRU, FIFO imminent eviction without transfer; exact
complete state and logits compared to original reference, all
physical backing and anonymous disk extent owners retire.

Reuse original RAM/SSD guards and H8a mixed and nearby workloads,
same model/source, actual state geometry, natural EOS and equal
admitted limits. Mixed6 and nearby8, resident soft target2,
RAM128MiB/SSD512MiB, device24GiB/host16GiB, context18432,
active/cohort8, explicit Reference64, selected idle RAM enabled.
Mixed LRU control H8a candidate; FIFO control H8a original
(H8a restore change was never reached in mixed FIFO). Nearby
control H8a candidate. Preserve original binaries/receipts and
audit actual model steps, all tokens/IDs/text/finish, timing,
occupied and allocated pool, RAM/SSD charges and actual transfers.
No claim of net UMA or freed VRAM from occupied backing.

## Results

All four new native full-cache arms pass on both original models:
each demotion releases192 pages and one vector set through actual
retirement, rejects the already-completed imminent-victim export,
skips an imminent host spill, and survives actual logical insertion.
LRU later spills and restores the surviving image; FIFO leaves it
to its original cold eviction. Six restored original full states
and logits exact (RAM and SSD on each LRU arm, RAM on each FIFO arm).
Original RAM/SSD guard tests pass; four physical lifetimes retire.
Engine count/weight comparison with actual insertion passes.

| Model | Policy | Executed steps old/new (equal) | Trace wall old/new s | Peak occupied pages old/new | Demotions / spills / RAM restores / SSD restores old→new |
|---|---|---:|---:|---:|---|
|0.8B|lru|102237|80.496/80.570|4704/4608|1/0/0/0 → 7/1/2/3|
|0.8B|fifo|118621|88.526/88.859|4704/4608|1/0/0/0 → 8/1/2/3|
|2B|lru|101939|136.850/137.203|4704/4608|1/0/0/0 → 7/1/2/3|
|2B|fifo|118323|149.366/149.547|4704/4608|1/0/0/0 → 8/1/2/3|

144/144 exact matched comparisons against retained H8a controls,
144 new measured requests/six lifetimes; extra58 same-candidate
FIFO/LRU comparisons exact. Both models/policies preserve every
cached frontier and executed-token delta. Mixed six-entry actual
admitted38016 pages/22 vectors; peak occupied4704→4608 (12MiB
reusable capacity), peak allocated remains5376. Final resident/
RAM/SSD roots6/0/0→4/1/1; new peak RAM121917440B, peak SSD33226752B,
old peak RAM22306816B and no SSD. This is shifting backing, not
net UMA savings or VRAM released. Trace-time changes range
+0.09%..+0.38% (single observations).
Do not claim throughput improvement. The new placements create
actual off-tier restores, but some moved roots are evicted at
subsequent admissions; one-insertion survival is not proof of
future reuse. Repeated small F now uses RAM and SSD, adding TTFT.

| Model / policy | F2 control/candidate TTFT ms | Shift F control/candidate TTFT ms | Final occupied pages old/new |
|---|---:|---:|---:|
|0.8B lru|25.441/29.779|28.379/51.799|3840/3072|
|0.8B fifo|24.717/28.561|28.357/50.69|4608/3840|
|2B lru|36.433/39.803|39.146/62.579|3840/3072|
|2B fifo|36.941/40.401|40.441/62.949|4608/3840|

Nearby-RAM 8-entry 28/28 exact, per-request cache placement,
transfer counts, cached/work and occupied pages match H8a. Both
retain H8a selected nearby RAM and subsequent resident revisit.
No change to restore selector or other policies.

Select survivor-aware movement for existing explicit local
tier route only. Keep original default/no-tier behavior and
resident-only recompute policy boundaries. The bounded forecast
is useful and safe, but not an optimal choice of which survivor
to move. Next measure tier-specific placement value: distinguish
repeated short-hot roots from one-off cold transfers; quantify
marginal reusable backing and export/spill/restore economics.
Do not assume resident replay-cost scoring is valid for off-tier
images. Independent tier replacement/adaptive admission remain
open. Preserve capacity/ownership, exactness, idle-only SSD,
selected idle-backed RAM, and one-insertion survivor safety.

## Checkpoint and reproduction

All13 final-source workspace phases passed. Exact tested overlay
`535357a64f28727429315d0583eb675b46dfb934d898d31ad0e56d93bf51275d`;
native test `e99106b360f5cb4a0c4c0aed0ae42653cbc001d79cb031f00eb09ca4468eb770`;
CLI `99e7601e1cdd0289db7f4571d51fa708716ed01ed457a27b447f14d4b0616044`.
X2 returned to H8a after exact overlay and idle283406336B/busy0/
empty KFD and anonymous extent directory. Owned jobs retired.
L5 scratch `tmp/zg-full-cache-placement-20261213/` has patch,
gate log(s), reader/auditor and audit-summary.log; X2 actual
build, guard, mixed/nearby logs, all result and lifecycle receipts,
audit-final.log. Reader SHA256
`64462ec065d790c31efb31c555315bcfb91dcfdf79108b5f68387b019b60fdfe`;
audit SHA256
`c6729a96e5383d09157c14dcede04ded1c3494c38cc12f363c1c4ff719f15778`.
A1 untouched; no upstream push, default or kernel change.
