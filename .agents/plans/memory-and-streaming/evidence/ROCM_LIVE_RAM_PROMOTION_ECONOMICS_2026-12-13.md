# H2c — live RAM promotion economics and immutable upload — 13 Dec

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Parent3435fd93, [H2b guards/trim](ROCM_RAM_PLACEMENT_GUARDS_AND_TRIM_2026-12-13.md),
[H2a idle placement](ROCM_IDLE_RAM_PREFIX_PLACEMENT_2026-12-12.md),
[H1 native image](ROCM_NATIVE_HOST_IMAGE_2026-12-12.md).
Kernel optimization stays parked at6a0bf4eb.
H2b outstanding five workspace phases recovered on clean signed
source: native-protocol, native-UI, acquisition, portable-release,
tooling all pass. Combined13/13 (prior8 plus recovery5).
X2 verified bundle d9267f31..3435fd93 from L5, SHA256
1e3fd26ad7f80a970092c420273c8ded202e0aa23af62b9236e88955ba392111;
transfer reported leftover cleanup after successful fast-forward,
independent exact clean HEAD/idle proof. Original sampled
268718080B VRAM, KFD0/busy0. No new branch/worktree, remote/trust,
source acquisition, default, SSD or kernel grant.

## Measure before choosing live scheduler

Isolated experimental patch (never production selected)
allows live-admission RAM restore via original private Ready
publication with no live demotion. Same binary both arms;
ZG_RAM_LIVE_PROBE unset (idle-only replay) vs set (experimental
live host hit). No extra worker, device active slot, scheduler,
or alternate physical completion authority. This is deliberately
blocking on the one original worker, not a concurrent DMA claim.
Instrument host prepare stages using monotonic intervals:
allocation lock wait, allocation+validation, physical queue wait,
copy/write enqueue, completion barrier and total.
The stage measurements include all synchronous work within their
respective intervals; they do not isolate GPU bandwidth.

Actual original small BF16 models, native HIP V2 Reference64,
R64/page128, context18432, active/cohort8, device24GiB/host16GiB,
total8 logical entries, resident target2, RAM768MiB/LRU. Larger RAM
quota than previous 512MiB solely so three independent16K images fit
the common workload setup. Both arms identical quota and policies.
Frozen numeric-medium8192:128 and selected Long16384:256 corpora.
Manifest/model file digests and original tokenizer verified.
One warmup (cap8), five independent cold histories (cap128/256,
natural EOS), two solo resident leader repeats, two mixed pairs:
resident leader histories3/4 and RAM-only followers0/1 respectively.
Launch followers only after active_sessions=1 and actual model
steps cover uncached leader tail plus at least8 decode steps.
Assert overlap, resident leader, appropriate host restore counter
delta1 vs0, no live demotion, all actual model-step counts including
natural EOS, cached frontiers, original response IDs and text
exact against own cold and paired other arm. No forced output.
Existing provider-bound individual token and commit observations,
same request clock per stream. Nearest lower order statistic
floor((n-1)*q) for per-leader p50/p95, actual max. Paired observations,
not broad latency distribution or hard time bound.

## Original immutable-copying image: live probe results

X2 parent3435fd93 + L5-authored scratch probe.patch SHA256
5fff1a870be7dc6de9e3679e996a47c515414235bbce7bf79338021a770105f3.
Ordinary release experimental CLI
631436cfa6e8ae5998ee40260ebb32415f0b9a8a14f5aa7fa28698f82da427c3.
Offline private network original pinned closure. All three matched
workloads11/11 responses exact between policy arms (33 comparisons,
66 measured requests, six graceful lifetimes, warmups excluded).
Long combined330s campaign completed replay but stopped before
promotion solo/mixed requests, after five cold setup requests;
reran promotion alone with separate230s budget, retained earlier
completed replay. Incomplete original promotion arm not counted
as paired evidence. All retire exact sampled268718080B.

| Model/profile/pair | Follower TTFT replay→restore ms | Leader commit p95 replay→restore ms | Leader max replay→restore ms | Pair wall replay→restore s | Executed steps replay→restore |
|---|---:|---:|---:|---:|---:|
|0.8B/8K/0|4389.37→119.01|32.67→15.11|33.45→63.03|6.176→2.093|8510→318|
|0.8B/8K/1|4378.51→121.68|32.70→14.92|34.45→54.66|6.175→2.084|8496→368|
|2B/8K/0|8131.66→176.02|61.67→26.33|63.23→76.21|10.031→3.257|8452→260|
|2B/8K/1|8169.86→178.84|61.47→25.65|66.44→74.25|11.450→3.610|8496→368|
|2B/16K/0|16868.48→264.18|65.13→30.27|66.34→153.99|20.310→5.077|16700→316|
|2B/16K/1|19063.14→224.61|67.88→30.17|73.21→101.28|22.846→7.243|16736→416|

Solo leader commit p95 ~13ms (0.8B8K),24ms (2B8K),26ms (2B16K).
Exact additional cached frontiers8192/8128,16384/16320; matching
actual model steps avoided. Live promotion much lower follower
TTFT, pair wall and sustained decode p95, but larger single
max observed decode gaps. No unrestricted live-admission enable.

| Model/profile/pair | Payload B | Allocate/validate ms | Queue ms | Copy/upload ms | Completion ms | Physical total ms |
|---|---:|---:|---:|---:|---:|---:|
|0.8B/8K/0|121307136|18.561|0.012|15.886|0.511|35.013|
|0.8B/8K/1|121307136|12.813|0.012|13.524|0.583|26.971|
|2B/8K/0|121307136|22.088|0.015|15.014|0.525|37.694|
|2B/8K/1|121307136|12.406|0.016|11.104|0.571|24.137|
|2B/16K/0|221970432|75.235|0.014|25.340|0.749|101.433|
|2B/16K/1|221970432|24.309|0.016|23.376|1.158|48.932|

Lock wait rounded0.000ms on all six serial admissions, queue
negligible. First8K/16K arm may allocate new backing; allocation
and validation grouped, no assertion which inner allocation/scan
accounts for specific excess. Larger first16K interruption important.
Physical queue active capacity1, original import holds allocation
guard through all writes/actual sync. Merely parking/polling same
future while decode synchronously waits on same allocation/queue
cannot make this work preemptible. Do not increase active capacity
or weaken actual Ready coverage to hide delay.

## Small transfer candidate (no scheduler change)

The original read_snapshot_planes validates actual typed bytes,
finite numeric values and zero inactive paged tail before readback
returns. Export copies to independent admitted backing (never
retains unpriced backend staging). HostPlane private, no mutation,
no external constructor/import or serialized format. Store that
validated independent backing as CubeCL Bytes::shared() so upload
clones reference immutable native allocation; backend mutable access
would COW, not mutate retained host image. Original readback
validation is retained; destination import revalidates owner,
frontier, geometry, plane/layout/active extent/count, bytes,
uninitialized leases and actual Ready coverage. No second finite/
tail scan of the same immutable payload. Original ResidentInitialization
accepts owned Bytes directly; contiguous checkpoint's prior owned
Vec path still creates Bytes::from_bytes_vec at callsite.
Original image and staging/model owners remain pinned through
physical completion/quarantine. Keep existing retained/staging
admission bounds unchanged; do not claim backend zero-copy DMA
or reduced physical peak from the shared native clone alone.

Exact source candidate immutable.patch SHA256
eef16e694b8c4e1fcad3a0edff946c9dd58f8857adabfd85b9e6ccb0045829e1.
Combined diagnostic optimized-probe.patch SHA256
06aa36bd848ce2d78523542ae897e922c606ca73f41ccdf617cc6b55e6d626a2.
No timing probe/environment hook in proposed committed source.
Physical qualification and comparisons to be recorded below.
L5 source/GPU/CPU/SDK/cache/references phases pass on exact
immutable source, further phases running separately. No change
to model numerical partition, policy, resident/host quotas or
idle-only production placement. Prior archival reading incomplete.

## Next scheduling decision (pending optimized measurements)

Measure optimized transfer cost and max decoder gap before deciding
on additional machinery. Existing fair_round already selects
prefill waves under live decode protection. Prefer treating a
promotion as bounded selected prefill work rather than arbitrary
blocking in ingress. At most one selected pristine host-promotion
row per scheduler round; existing active/source/scope owners stay
with row. Revalidate original exact host hit and private actual
Ready before commit; update cursor/cached metrics only after success,
remove cold-producer status on hit, keep ordinary tail for next
round. Capacity/stale miss falls back to ordinary selected prefill,
no live demotion or additional transfer burst. This is a candidate
design to test, not implemented/qualified. Select a conservative
measured byte/work boundary, never claim hard latency from samples.
If whole-image allocation/transfer still creates unacceptable gap,
first qualify bounded private allocation/upload cohorts with real
completion witnesses and original complete-domain Ready coverage.
Only then interleave cohorts with existing fair rounds. No detached
transfer thread, self-referential async row, second cache or queue;
do not hold allocation lock or physical slot across work that must
run other decode. Unknown submitted work follows original
quarantine/fence, never drop future to fake cancellation.
Qualify multiple simultaneous host arrivals, cancellation/scope
retirement, exactness, pressure, ITL/goodput, and actual host/physical
admission peaks. H3 local SSD and measured advanced policies later.

Raw L5/X2 tmp/zg-live-ram-20261213: probe.patch/build.sh/run.sh/
private.sh/measure.py, build.log/8k.log/16k.log/16k-recovery.log,
final-results/live and recovered-results/live, actual provider
logs and lifecycle receipts, exact IDs and commit/delivery clocks.
Optimization scripts and separate results under same scratch.

## Immutable source physical safety and idle roundtrips

Combined optimized experimental CLI
25af3418c5b2c158302787396eec60ec635f8d88b7ab366f7ceaeb2d4ad74f52,
feature test
709fc6e82bf111d7ac6334d8edb7cf0c3d4444e701fdd0a2d7f2b0f684bb0d5b.
All existing H2b physical publication/vector/page guards pass on
both models (18.37/21.68s); actual41468/41472 pages held, private
partial allocation refusal and exact retry. Both submitted H1
abort guards pass (10.27/13.58s);228 actual submitted native
writes, destination unchanged, image+staging retained after
caller drop, fenced service and process retirement. No uncertain
completion recovery claim. No live probe flag for physical guards.

| Model | Frontier | Export ms | Restore ms | Independent prefill ms |
|---|---:|---:|---:|---:|
|0.8B|8192|39.010|9.907|2799.208|
|0.8B|16320|71.458|19.461|7594.928|
|2B|8192|38.041|9.979|5274.864|
|2B|16320|74.202|18.024|12219.455|

4/4 actual roundtrips exact all42 domains and248320 logits
including full and half native pages, original source GPU roots
dropped, actual host-pressure refusal, prelaunch cancellation,
nonpristine refusal, unchanged retained charge/drop and final
original pool idle. Previous isolated restore25.484/27.563ms
at8192 and52.898/51.076ms at16320; not contemporaneous distribution.
Existing host retained charges121784320/222840832B unchanged.
All six physical guard/roundtrip/abort processes retire exact
sampled268718080B, KFD0/busy0. Earlier cold trim unchanged;
not newly re-run on optimized source. Actual export still copies
to independently admitted native storage. No global peak claim.
Source-only exact immutable gate: all13 phases pass in three
bounded jobs (source/GPU/CPU/SDK/cache/references,
CPU-product/serving/native-protocol, native-UI/acquisition/
portable-release/tooling). Physical executable includes only
the diagnostic live probe/timing overlay in addition to actual
immutable change; ordinary production source has no such hook.

## Fresh backing explains much of the first-hit cost

Observed post-drain pool counts immediately before/after each
original live-probe pair. On both8K models first pair starts36
idle pages/2 idle vectors, allocated2340/5; after pair828/4 idle,
allocated3132/7 (+792 pages/+2 vectors). Second pair starts
and ends at same count. 2B16K first starts48/2 idle, allocated
4656/5; after1596/4 idle, allocated6204/7 (+1548/+2).
Second pair reuses same allocation counts. These counts include
actual decode/prefill candidates, not exact per-transfer allocation
timing, but clearly distinguish first fresh-backing pressure
from second warm pool reuse.

Refine next selected scheduling experiment: first attempt at most
one eligible pristine host restore as selected prefill quantum
using only already-idle complete backing (actual original full
image geometry, recheck under original allocation authority,
checkout still authoritative). Bound payload to the qualified
8K/16K native scale. No fresh backing allocation surprise, live
demotion, extra ingress loop or stacked transfer burst. Fall back
to original prefill when unavailable. This narrower path may
miss first-pair opportunity, so measure achieved coverage rather
than assume it solves all host hits. If needed, qualify incremental
private backing preparation or bounded native upload cohorts
with actual complete Ready before broadening. No separate
scheduler/worker or increase to physical active slots.

## Optimized live-probe regression

Same experimental admission hook and stage instrumentation,
identical frozen corpus/quota/setup, only immutable native storage
change. Both8K arms11/11 exact against preceding promote and
therefore original replay; same cached frontiers, per-group actual
model-token steps and cache report. Original source-only policy
remains idle-only.

| Model/profile/pair | Follower TTFT ms | Leader commit p95 ms | Leader max ms | Pair wall s | Physical prepare ms |
|---|---:|---:|---:|---:|---:|
|0.8B/8K/0|101.63|15.54|44.47|2.088|17.397|
|0.8B/8K/1|104.11|15.21|43.61|2.071|10.066|
|2B/8K/0|162.42|25.51|63.69|3.226|24.598|
|2B/8K/1|163.46|25.68|74.18|3.600|10.158|

| Model/profile/pair | Allocate/validate ms | Queue ms | Upload ms | Completion ms |
|---|---:|---:|---:|---:|
|0.8B/8K/0|8.063|0.002|8.722|0.575|
|0.8B/8K/1|0.546|0.002|8.957|0.523|
|2B/8K/0|14.360|0.002|9.565|0.633|
|2B/8K/1|0.682|0.005|8.886|0.546|

Warm second-pair physical preparation ~10ms, validation/allocation
<0.7ms. First fresh backing remains more variable. Observed max
decoder gaps improve particularly0.8B, but not every observed
gap is lower than replay; no fairness or zero-delay claim.
Both8K graceful lifetimes retire sampled268718080B. Retained
source-only immutable improvement, not probe. Source-only
workspace gates all13 exit0 across three separately bounded
jobs, logs immutable-gate.log/immutable-serving-gate.log/
immutable-portable-gate.log. Prior test hook remains uncommitted.

Optimized Long2B final arm11/11 exact vs recovered preceding promote
and replay; same cached frontiers, per-group model-token steps and
cache report. Pair0/1 follower TTFT252.94/191.66ms, leader commit
p95 30.28/30.16ms, max146.12/77.74ms, wall5.081/7.196s.
Physical stage allocate/validate71.985/0.985ms, queue0.003/0.002ms,
upload20.723/15.605ms, completion0.839/0.734ms, total93.622/
17.394ms. First fresh backing still produces long delay despite
immutable copy/scan improvement; second warm backing is much
cheaper. Strengthens decision to begin H2d with already-idle
backing eligibility, not unconditional full image allocation.
No claim of bounded worst-case from samples.

All three optimized arms33/33 exact vs prior promote, 33 completed
measured requests (warmups excluded), three graceful lifetimes.
Total completed matched campaigns99 requests/nine lifetimes,
66 paired comparisons (33 original replay/promote +33 optimized
vs preceding promote), excluding incomplete Long setup.
Raw optimized-results/live, optimized-8k.log, optimized-16k.log,
build-optimized.log, optimized-guards.log, optimized-roundtrip.log,
optimized-abort.log. All owned L5/X2 jobs terminal/acknowledged,
X2 clean3435fd93, original268718080B idle/KFD0/busy0. A1 untouched.
Selected actual source-only immutable patch; no probe hooks or
diagnostic timing changes committed. All13 exact-source workspace
phases passed. No automatic live promotion, fresh allocation
expansion, SSD grant or push. Prior archival reading incomplete.
