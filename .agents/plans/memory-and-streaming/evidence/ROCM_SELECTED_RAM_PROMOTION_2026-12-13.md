# H2d — bounded RAM promotion as selected fair prefill — 13 Dec

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Parent bdfe56b0, [live promotion economics](ROCM_LIVE_RAM_PROMOTION_ECONOMICS_2026-12-13.md),
[H2b publication guards](ROCM_RAM_PLACEMENT_GUARDS_AND_TRIM_2026-12-13.md),
[local tier plan](../LOCAL_PREFIX_TIERS.md).
Kernel optimization remains parked at6a0bf4eb. Original small BF16
native HIP Reference64, R64/paged128. Prior selected immutable host
image source all13 workspace phases and physical safety evidence.
No automatic SSD or trim, default backend/partition change, new
source acquisition, branch/worktree, remote/trust change or push.

## Implementation boundary

One new opt-in model-owned control:
`serve.prefix_cache_live_promotion: true` /
`--prefix-cache-live-promotion true`. False/default retains existing
idle-only RAM placement. Requires nonzero host quota; previous
RAM controls, actual admitted R64/page128 support, authenticated
listener permission, model ownership and exact compatibility remain
mandatory. Resident-only and idle-only semantics unchanged. Total
logical entry/weight and retained host admission unchanged. No
new worker, transfer thread, cache/index, physical queue or active
physical slot. Existing host-image staging allowance unchanged.

The worker's existing fair_round forms/ages waves and prioritizes
decode before selected prefill. An original selected pristine scoped
prefill row may try host promotion through Executor's default-no-op
optional hook. One actual attempt per round (including refusal/
error); no attempt on deferred rows, decode, nonpristine or
cancelled rows. No selected promotion in ingress/refresh or live
demotion. Exact host hit and bounded native payload only (frontier
<=16384, payload <=224MiB, measured small-model scale, not a hard
latency promise). If no candidate, ordinary wave unchanged. Safe
refusal continues ordinary selected prefill. Successful restore
consumes that row's selected quantum, updates actual cursor and
cached-prefix metrics only after original complete publication,
clears cold-producer nomination and returns row for fresh private
tail planning next round. Does not invent completed model tokens,
forward dispatch or output. Other selected rows continue through
ordinary cohort path; group counters reflect remaining actual rows.

Physical selection uses original allocation authority via nonblocking
try_lock and current idle pool counts. Crucially the existing
ResidentPool/ResidentPagePool checkout accepts idle-only policy:
if an idle set is absent it refuses rather than allocating new
BackingPlane, even when model envelope still has fresh capacity.
Propagate this through original vector-domain allocation and paged
append plan, preserve original typed exact full frontier,
uninitialized lease checks and actual complete Ready. Idle
inventory preflight is an optimization, not authority or promise;
checkout enforces no-new-backing. No new allocation owner.
Original prepare_host_image still permits ordinary backing for
idle admission and explicit operation. Selected prepare uses the
same function, refuses before physical writes on missing backing,
keeps admitted immutable image/staging and source until completion.
The existing exact entry/expiry/scope check and synchronous
publish_host_restore remain sole semantic commit; a stale Ready
drops unchanged. Uncertain submitted failure remains fenced, not
silently treated as replay. Selected transfer is synchronous in
one selected prefill quantum, not concurrent DMA or a hard ITL
bound; other models/physical streams could add queue delay.
Use original single source worker, no active-capacity increase.

Health retains existing placement counters plus selected_attempts/
selected_restores (only for RAM-enabled cache). Each selected
actual host candidate counts attempt, successful original
publication counts restore. Refusal consumes no cached tokens
or model steps.

## Physical qualification (candidate)

L5-authored candidate.patch SHA256
3deca966bac524b216ae139dbb83c7d0ae5e6670377140792efb13a3295b1a53.
X2 parent bdfe56b0 via verified L5 bundle
d38659bb82b7eb1461a1ddf4cba64e427e7cf0b53b1884379195ae23e9d1bcbb.
Fast-forward reported cleanup leftovers after actual success;
independent exact clean HEAD and268718080B idle confirmed.
Ordinary release CLI
c9563d93cdf5bd44d4159d8b0228e71a4ed6c21dd3075bda354dc6ea4855d175,
feature lib test
dfbc881a2ada7bfd807f93cecc36798319b01bdd20641578c5010671141dcc18.
Mandatory private-network offline original pinned closure; no
test override to production policy.

Both original H2b placement guard processes pass18.66/23.15s.
Same real revoke/replace/expire/cancel completed transfer boundary,
full24-vector pool and41468/41472-page pressure. New guard holds
all but4 already-idle pages while41268 fresh allocations remain
possible in admitted envelope. Selected restore refuses, exact
allocated/idle counts, binding, image and host accounting unchanged.
Then release pressure and restore same2048 image through selected
adapter: no new allocated pages or vector sets, selected publication
count1; all42 domains/full248320 logits match original continuation.
Both retire exact268718080B, KFD0/busy0. Physical test does not
claim arbitrary concurrent HTTP listener teardown during DMA.
Prior H1 submitted-abort and H2c shared immutable byte tests remain
separate evidence, no change to completion/quarantine owner here.

## Actual serving comparison

Same binary with explicit false/true live control. Original frozen
numeric-medium8192:128 and selected Long16384:256 prompts, original
model/manifest/tokenizer hashes, natural EOS, complete provider-bound
actual IDs and provider commit observations. Native HIP Reference64,
context18432, active/cohort8, one worker, 24GiB device/16GiB host,
total8 logical entries, soft resident2, RAM768MiB/LRU. Quota
preserves prior H2c experiment, fits three16K images.
Warmup cap8; five independent cold histories, host warmup/0/1,
resident2/3/4. First two resident solo repeats, first mixed pair
resident3 and host0 (little idle backing), idle host1 hit and
three concurrent resident repeats2/3/4 to create useful actual
idle capacity, second mixed pair resident4 and host1.
No synthetic backing allocation in serving. Followers launched
only after leader actual uncached tail plus at least8 decode
steps. Measure original cached counts, actual model steps, wall,
provider commit p50/p95/max, exact per-token IDs and response
hash/usage/finish/wire vs own cold and paired arm. Nearest lower
order statistic, not latency distribution.

0.8B8K all15/15 paired exact, each full15 measured requests
(two graceful lifetimes, warmup excluded). First pair starts36
idle pages/two vectors, selected attempt1/refusal; both work8510
steps and cached0 follower. Idle history1 creates792 idle pages,
resident three-row repeat yields5 idle vectors. Second pair
selected attempt1/success, cached8128, work368 vs8496.
No live demotions in either pair. Raw timing:

| Pair | Policy | Incoming TTFT ms | Leader p95/max commit ms | Pair wall s | Model steps |
|---|---|---:|---:|---:|---:|
|0|replay|4599.48|32.87/33.66|6.426|8510|
|0|selected|4520.54|32.81/39.68|6.336|8510|
|1|replay|8952.93|91.92/115.51|13.052|8496|
|1|selected|140.09|15.57/44.42|2.125|368|

Host timing notably variable (loadavg22.31 sampled in selected
cold setup; only original KFD process visible, no ownership
changes). Cold/solo/primer and replay pair1 timings vary substantially.
Do not treat these as controlled speedup distributions or attribute
all wall-time difference to promotion. Exact work and selected
refusal/success evidence remains valid. Both retire exact
268718080B. Further models/multi/Long comparisons below.

Scratch L5/X2 tmp/zg-selected-ram-20261213: candidate.patch,
candidate.tgz/build.sh/guard.sh/run.sh/private.sh/measure.py,
build.log/guards.log/pairs-08.log and final-results/pairs,
actual provider logs and lifecycle receipts. L5 check.log passed
combined test compilation before final test additions; gate-a.log
source/GPU pass, remaining selected phases pending.
Prior historical archival reading remains incomplete.

2B8K all15/15 paired exact, two graceful lifetimes. Same first
pair refusal, second8128 hit and identical work368 vs8496.
Solo p95 ~24–26ms across arms. Both retire268718080B.

| Pair | Policy | Incoming TTFT ms | Leader p95/max commit ms | Pair wall s | Model steps |
|---|---|---:|---:|---:|---:|---:|
|0|replay|8285.98|62.57/63.69|10.200|8452|
|0|selected|8364.47|63.34/66.92|10.381|8452|
|1|replay|8180.18|61.64/62.82|11.478|8496|
|1|selected|238.39|26.06/75.46|3.683|368|

Sustained decode and incoming work improve on warm-backed hit;
maximum observed individual commit gap remains somewhat longer
than replay. One selected quantum after decode, not a strict
latency limit. Engine's existing scheduling-only StatusOnly test
selected_prefix_promotion_consumes_one_quantum_without_model_work
passes: exactly one selected restore, no model work on promotion,
private tail next round; other selected rows follow ordinary path.
This is a policy test, not numerical evidence.

### Multi-arrival 0.8B8K

Same independent cold setup; idle histories0/1 and concurrent
resident2/3/4 prime actual idle backing, then resident leader3
with two overlapping host-only followers0/1. Both13/13 paired
responses exact vs own cold, all actual model-step accounting.
One selected attempt/success for history0 (8192 reused); other
selected row follows ordinary prefill rather than stacking
another transfer. No live demotion. No assertion that the other
row received an actual capacity refusal; one attempt budget
alone can limit opportunity. Whole-group accounting includes
actual ordinary replay and later cache retention.
Both start804 idle pages/5 idle vectors, allocated3108/8.
Replay ends3900 allocated/60 idle pages,9 allocated/4 idle
vectors; selected ends3372 allocated/300 idle pages,8/4 vectors.
These counts include all actual forward candidates and retained
roots, not an attribution of fresh allocation to the promotion.
Direct physical guard proves promotion itself cannot create backing.

| Metric | Replay | Selected |
|---|---:|---:|
|History0 TTFT ms|6041.56|178.90|
|History1 TTFT ms|5958.22|4808.64|
|Leader p95/max commit ms|38.87/51.16|34.27/53.21|
|Three-row wall s|8.053|6.634|
|Model steps|16817|8625|
|Selected attempts/restores|0/0|1/1|

Both graceful lifetimes retire268718080B. Total8K qualification
86 measured HTTP requests across six lifetimes (30+30+26),
43 paired exact comparisons. Natural EOS, no forced outputs.
No repeated hot scheduling transfer or separate device queue.

Initial gate-a passed source/GPU/CPU including actual scheduler
unit test;720s deadline during SDK compilation. Acknowledged.
Recover SDK/cache/references and subsequent workspace phases
against unchanged exact candidate. No incomplete phase counted.

### Long 2B16384:256

Both arms complete,15/15 paired exact vs own cold and counterpart.
Separate255s benchmark budgets to avoid prior combined deadline.
First pair starts48 idle pages/two vectors, selected attempt1/
refusal, same actual16700 model steps. Idle history1 and actual
three-resident repeat leave1560 idle pages/five vectors; second
pair attempt1/success with16320 cached, actual416 vs16736 steps.
No live demotion, same scope/original publication.

| Pair | Policy | Incoming TTFT ms | Leader p95/max commit ms | Pair wall s | Model steps |
|---|---|---:|---:|---:|---:|
|0|replay|16878.55|65.16/67.70|20.321|16700|
|0|selected|16811.99|65.16/66.40|20.247|16700|
|1|replay|18787.14|67.02/69.20|22.605|16736|
|1|selected|271.75|30.36/76.06|7.219|416|

Solo leader p95 ~26ms across both. No observed fresh backing
surprise in selected promotion; complete backing requirement
enforced by actual checkout. Latency distributions/hard ITL
limits not established. Both retire268718080B exactly.

Total116 measured HTTP requests/eight graceful lifetimes (warmups
excluded),58/58 paired exact (15+15+13+15), actual cached token and
model-step accounting. Two original-model feature physical guard
processes pass. Final raw pairs-2b.log, multi-08.log,
long-replay.log/long-selected.log, final-results/{pairs,multi},
all lifecycle receipts and actual provider token observations.
All owned X2 jobs complete/acknowledged; clean bdfe56b0,
268718080B idle, KFD0/busy0. A1 untouched.

## Selection and remaining work

Select opt-in H2d in measured small native HIP Reference64 scope.
Keep default idle-only, no broader context/provider eligibility.
At8K and16K first low-idle arrival refuses then ordinary replay;
warm-backed next arrival restores, multi admits only one. That is
deliberate limited coverage, not failure to allocate fresh.
No hard max-gap promise; actual warm-backed Long p95 improves
67→30ms, max69→76ms. Do not add another transfer worker or
automatic fresh backing/trim. Broader multi-arrival/partial
allocation and upload cohorts can follow measured demand.
Next H3 explicit local SSD image persistence with original semantic
owner and bounded storage/transfer admission after final workspace
recovery. No persistent storage enabled here.

Final exact-source workspace status:8/13 phases pass across gate-a
(source/GPU/CPU) and gate-recovery (SDK/cache/references/CPU-product/
serving). gate-b refused missing Cargo incremental dependency graph
during mcp_http compile, not a failed test; recovery retried without
cleaning shared target and passed SDK. gate-recovery hit380s deadline
compiling native-protocol. Recover native-protocol, native-UI,
acquisition, portable-release and tooling on signed checkpoint.
All owned jobs terminal/acknowledged. No incomplete phase counted.
Source-only candidate reverse-check exact, prior unrelated index
untouched. No default/live-policy expansion, push or kernel restart.

Recovered on exact signed37d2b872 before H3 source authoring:
native-protocol, native-UI, acquisition, portable-release, tooling
all pass (tmp/zg-selected-ram-20261213/recovery-gate.log, exit0).
All13 H2d workspace phases now complete across original/recovery
runs. No change to the separate opt-in/default idle-only behavior.
