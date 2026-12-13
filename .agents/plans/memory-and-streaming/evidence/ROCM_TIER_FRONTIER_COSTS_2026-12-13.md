# Native HIP local-tier policy and competing-frontier costs — 13 Dec

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Runtime8388dd84, docs97bf16f8; [preceding policy comparison](ROCM_THREE_TIER_POLICY_2026-12-13.md).
Original runtime unchanged, all13 workspace phases previously recovered.
No new default, numerical contract, capacity, live SSD IO, kernel or
persistent-storage change. New test-only witness reuses the original
physical qualification and actual source placement APIs.

## H3c recovered TTL and mixed arrival qualification

Recovered only the missing 2B TTL arm with separate260s budget.
Original incomplete arm preserved as interrupted-2b-ttl. Both
small BF16 models, original actual8K cap128, six logical entries,
resident target2, host128MiB, SSD512MiB, device24GiB/host16GiB,
same original admitted Reference64 R64/page128 and exact CLI
2d6ec7a5df489dbc15cdb5a7b2697f7081e625fc871a81c6b093d06ac084a8ef.
The newer checkout differs only in .agents documentation.
Both models actual61s hold vs60s idle TTL and no-expiry control.
18/18 paired exact. No expiry at idle health observation; original
six roots (4 GPU/1 RAM/1 SSD) remain until next cache access.
After first TTL replay one GPU root, 768 occupied pages vs3072,
disk bytes121307136→0, original RAM image charge retires.
Three post-idle revisits execute24448 additional steps per model.
Keep TTL opt-in; not a deadline for background physical release.

| Model | No-expiry first TTFT ms | TTL first TTFT ms | No-expiry total steps | TTL total steps |
|---|---:|---:|---:|---:|
|08|53.52|2873.91|42298|66746|
|2b|62.66|5156.91|42124|66572|

Mixed LRU/FIFO: same six-entry trace as original recency comparison,
except history0 returns after history6 has committed actual prompt
tail plus at least eight model steps and is still decoding.
No new request, model, source or arithmetic selection policy.
Actual provider commit intervals, complete wire IDs, original
natural EOS; compare to own cold response and paired policy.
All22/22 exact,44 measured requests/four graceful lifetimes.
The older RAM hit exists for LRU, selected attempt1/restore0
on both models (idle-only physical refusal); FIFO has no hit
or attempt. Both replay8197 prompt tokens and exact outputs.
No live SSD transfer in either arm. No evidence to widen the
idle-only guard or change replacement policy from this trace.

| Model | Policy | Returning TTFT ms | Pair steps | Pair wall s | Leader p95/max commit gap ms | Selected attempts/restores | Total steps |
|---|---|---:|---:|---:|---|---|---:|
|08|lru|4400.53|8507|6.201|32.49/33.14|1/0|75227|
|08|fifo|4500.12|8507|6.312|32.88/33.76|0/0|75227|
|2b|lru|8137.71|8449|10.041|61.55/63.70|1/0|75053|
|2b|fifo|8216.35|8449|10.131|62.07/63.09|0/0|75053|

Combined H3c completed matched populations: recency20/20,
TTL18/18, mixed22/22, total60/60 exact;120 measured requests/
12 graceful lifetimes. This turn adds53 requests/five lifetimes
(recovered TTL9 and mixed44); prior incomplete TTL six requests
excluded. Same actual work counter accounting and charged bounds,
all retire sampled283406336B, KFD0/busy0, anonymous directory
empty. X2 scratch tmp/zg-tier-policy-20261213: expiry2b-recovery.log,
mixed.log, results/{expiry,mixed}, next-report.py and next-summary.log,
summary.json and mixed-summary.json. Recovered aggregate copies
on L5 recovered/ under same scratch. No blanket LRU advantage:
serial reuse benefit can vanish at the physical live restore guard.

## Physical competing compatible frontiers

Test-only original Reference64 fixture. Both original small models,
frozen Long corpus longest actual token history, target8192 or16320
plus17-token private tail. Build one original complete canonical
prefix and shorter original snapshots at full64 deltas64/128/256/
512/1024. Actual native host image and anonymous verified SSD
extent of the longer root. Original complete prefill plus private
tail defines the exact state/logit reference. Each shorter snapshot
also exported as a real host image. Keep same physical owners during
comparisons, use same original prepared owner/scope and exact
semantic prefix. In SSD arm actual original idle lookup sees both
shorter resident and longer SSD roots, selects longer; shorter
resident/RAM control exposes only that shorter entry in semantic
cache, retaining original physical owners. No force-tier runtime
hook. Both choices use existing source idle restore method and
original private tail. This is a controlled physical counterfactual,
not natural HTTP placement or scheduler/ITL qualification.

Three samples per path, alternate order. First SSD sample uses
per-file advisory cache drop (not proof of cold media); later samples
ordinary reads. Time actual original idle restore plus state-only
replay and first full logits readout; session creation, source setup,
cache insertion and diagnostic complete-state readback excluded.
180/180 full248320 logits exact;60/60 full42-domain digests exact
(first repeat of each path). Both physical test processes pass,
all original pool backing idle after each target, disk owner retired,
X2 sampled283406336B restored. No production selector change.

Median restore+replay/readout milliseconds (not HTTP TTFT):

| Model | Longest frontier | Shorter delta | Resident | RAM | SSD (longer) | Lowest median |
|---|---:|---:|---:|---:|---:|---|
|08|8192|64|50.25|60.88|116.67|resident|
|08|8192|128|76.39|87.98|116.34|resident|
|08|8192|256|129.36|140.22|114.78|ssd|
|08|8192|512|232.97|244.16|115.66|ssd|
|08|8192|1024|442.89|446.99|117.50|ssd|
|08|16320|64|70.09|88.69|204.37|resident|
|08|16320|128|111.22|130.27|198.16|resident|
|08|16320|256|193.05|213.02|201.14|resident|
|08|16320|512|356.55|379.67|204.19|ssd|
|08|16320|1024|718.49|723.58|222.47|ssd|
|2b|8192|64|78.97|89.53|127.57|resident|
|2b|8192|128|122.78|135.58|128.00|resident|
|2b|8192|256|211.20|223.03|131.12|ssd|
|2b|8192|512|399.37|409.53|143.09|ssd|
|2b|8192|1024|768.97|775.03|156.96|ssd|
|2b|16320|64|100.85|118.60|216.15|resident|
|2b|16320|128|159.93|181.26|216.65|resident|
|2b|16320|256|278.42|296.49|214.74|ssd|
|2b|16320|512|534.66|580.22|233.12|ssd|
|2b|16320|1024|1044.78|1073.20|232.18|ssd|

Measured crossover:0.8B8K resident wins64/128, SSD256+;
0.8B16320 resident64/128/256, SSD512+;2B8K/16320 resident64/128,
SSD256+. Shorter resident64 wins decisively across all four
configurations; RAM64 also wins, but actual host/physical admission
and fallback cost differ. At128 on2B8K resident median122.78 vs
SSD128.00ms, RAM135.58ms; do not select broad fixed thresholds from
narrow margins or three-sample results. At512/1024 SSD clearly
wins. Longer exact prefix is not necessarily the lowest latency
available path; same owner/scope/compatibility remains mandatory.

Evidence: L5-authored test-only overlay
7ada362b2d8f3f39d575c7ffbfc1b6e97e17097c57bf9fa71cf6009905f597fb,
X2 release test df2f914a17dd9cafaa816c830673bd4f497e5987a1905d8528a9e91212fb1551.
L5/X2 tmp/zg-tier-frontier-20261213 candidate.patch, build.sh, run.sh,
report.py; X2 build.log,run.log,frontier-08.log,frontier-2b.log.
Physical summary transferred to L5 SHA256
81f0a7342ef47836619f2f4ec3c7bef38f1a8c1fb27607c741917173f5d9b061.
Exact L5 test patch applied after successful X2 qualification.

## Next scoped implementation

Measure one conservative idle-only selector refinement using existing
bounded lookup and original physical eligibility. Initial candidate:
when a longer SSD root competes with a compatible resident root
one full64 chunk shorter, prefer the shorter resident/replay path.
No general context-independent cost scoring or additional policy
registry. Keep original longest eligible fallback and exact private
publication, no disk IO in live prefill/decode; keep host-only choice
and admission/fallback separate until measured. Verify actual mixed
frontier availability, stale/expiry/scope/cancel/refusal, exact
outputs and work, real HTTP cost and unchanged existing long-SSD
path when delta is large. Use measured evidence to decide if broader
margin/context/model-aware choice is warranted; not a new default
until qualified. Later size/reclaimable-byte/recompute-value
replacement and placement, scan resistance/frequency, separate
per-tier controls when warranted. No premature capacity/index
change. Physical CUDA/27B/full Long/Extended and broader provider
qualification remain open. Kernel6a0bf4eb parked. No persistence,
host/storage authority expansion or upstream push from this test.

Final exact test-only source and GPU feature-boundary gates pass on
L5 (final-gate.log), and the exact release physical test passes on X2.
Prior runtime8388dd84 all13 assembled phases remain the runtime gate;
the other11 phases were not repeated solely for this test/docs change.

Follow-up: [H3e conservative idle selector](ROCM_CONSERVATIVE_TIER_SELECTOR_2026-12-13.md).
