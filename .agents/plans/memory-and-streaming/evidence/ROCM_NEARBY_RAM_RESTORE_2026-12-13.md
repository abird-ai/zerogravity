# H8a — independent tier costs and nearby RAM restore

13 Dec 2026. Parent `76cb131e` (H7). Original BF16 Qwen3.5 0.8B/2B,
X2 gfx1151, native HIP Reference64. Kernel campaign parked at `6a0bf4eb`.
This unit measures actual tier economics and extends the existing idle
restore decision; it does not introduce a cross-tier eviction score or
change the user-selected resident-only policies.

## Existing control and candidate

H3d measured actual RAM+one64 replay faster than longer SSD in the
original8192/16320 scopes; H3e chose nearby resident only. If longest
compatible retained root is SSD at an aligned8192..16320 frontier,
keep H3e's nearby resident-first behavior. When that misses, consider
a compatible RAM checkpoint no more than one64 chunk shorter. Restore
through the original host image preparation/private Ready and exact
publication/record_reuse. If capacity refusal or stale RAM publication,
keep the original longer disk choice and its original fallback.
No live RAM/SSD transfers, new policy flag, model admission, quota,
placement target, eviction, arithmetic or kernel change. Ordinary
resident-only and RAM-only longest selection unchanged. Outside the
measured range, longer gaps and absent/foreign nearby roots use the
original path. A measured bounded heuristic, not a universal latency
model. No new retained score, metadata, allocator or owner.

Extract only the original idle host restore body into a shared helper.
Same frontier/identity validation, cancellation before preparation and
afterwards, capacity refusal handling, private Ready and synchronous
contains_hit+commit; no lock across await. The additional nearby lookup
uses exact state identity, scope and token prefix, and does not publish
or earn reuse on lookup. Hold original SSD hit while trying RAM. The
original SSD owner remains charged/pinned until normal retirement.

## Physical cost measurement

Extend the original competing-frontier test (not synthetic model
outputs). Targets2048,8192,16320. Deltas64/128/256 at all targets,
plus512/1024 at8192/16320. Three counterbalanced repeats for resident
short, RAM short, actual resident+SSD competing; also SSD-only and
RAM+SSD for64/128/256. Same original immutable physical owners, vary
semantic availability; exact canonical reference and private suffix.
Measure original host image export and disk spill once per target,
actual payload/reserved RAM/disk/meta bytes, restore plus replay/readout,
not HTTP TTFT or freed VRAM. Advisory per-file cache drop only;
no claim cold physical media. All-state first sample each path,
complete vocabulary all samples.

Additional actual8192 competing RAM guard: foreign scope RAM must
not mask same-scope disk; hold real remaining host admission to make
nearby RAM and original SSD fallback refuse. Destination must remain
pristine, host reservation return, SSD failure count increment without
restore count. Release hold and retry exact nearby RAM. Existing
2048 SSD/RAM publication revocation, replacement, expiry, cancellation,
capacity and original physical retirement tests remain applicable.
No new source/host trust or policy changes.

## Natural matched serving workloads

Original frozen H7 29-request mixed/phase-shift trace with six
logical entries. LRU/FIFO, actual same state geometry, context18432,
active/cohort8, device24GiB/host16GiB, host128MiB/SSD512MiB,
resident soft target2, live selected RAM enabled, TTL off.
Compare resident H7 controls from the exact same model source,
prompt digests and output IDs, not a cross-policy capacity claim.
No forced EOS; cap128, distinct122 warmup cap8.
Measure all actual steps/TTFT, occupancy, host/disk reservations,
demotion/spill/restore counts, clean provider lifetime.

Targeted natural nearby RAM trace uses eight entries in both arms,
same remaining quotas and geometry. Warm E8197 (cap8), G/X/Y/Z cold
from original8K lanes, D8145 shorter exact prefix, touch X/Y/Z,
cold B122 and independent F1029. Normal idle admission demotes E,
spills it, demotes G, spills it, then demotes D to RAM. At E revisit:
5 GPU / 1 RAM / 2 SSD; RAM122738688B, disk242614272B, both exact
compatible frontiers retained, no compatible resident. Revisit E twice,
D and G; 14 measured requests/arm. Original provider H7 CLI
`699eb45aa87855111e39a3c82f86876760355dc028025b40d2c678493d2a8153`.
Same H7 exact source and candidate overlay as documented below.

Baseline targeted: both models first E revisit cached8192 via SSD,
not nearby RAM. 0.8B work43899, wall35.714951s; 2B work43679,
wall59.390267s; 57152 cached per model, one RAM and three SSD restores,
three demotions/two spills. E first/repeated TTFT144.26/141.09ms
and144.76/131.83ms.

## Qualified physical results

342/342 full248320-logit comparisons,114/114 full42-domain checks.
Both models new competing guard and original RAM/SSD placement guards
pass. Native physical lifetimes all retire. Actual image sizes are the
same on both original small models in this geometry.

| Frontier | Payload B | Reserved RAM B | Reserved SSD B | SSD metadata RAM B |
|---|---:|---:|---:|---:|
|2048|45809664|45991936|45809664|182272|
|8192|121307136|121784320|121307136|477184|
|16320|221970432|222840832|221970432|870400|

Single export/spill ms at2048/8192/16320:
0.8B24.322/41.156,89.736/96.326,228.036/157.916;
2B70.464/38.127,104.115/94.415,166.055/163.691.
Do not infer uniform bandwidth or uncharged storage.

| Model / frontier | RAM-short64 only median total ms | Longer SSD only | Actual competing RAM/SSD |
|---|---:|---:|---:|
|0.8B2048|43.309|48.986|51.515 (SSD)|
|0.8B8192|61.485|135.520|61.115 (RAM)|
|0.8B16320|90.982|246.549|90.550 (RAM)|
|2B2048|73.099|62.427|62.341 (SSD)|
|2B8192|94.448|165.309|105.267 (RAM)|
|2B16320|117.995|252.368|119.570 (RAM)|

Actual SSD-only medians vary across delta samples; retain full logs.
128-token near crossover depends on model/context (2B8192 RAM143.842
vs SSD143.015ms); 256-token cases do not support a universal RAM
preference (2B16320 RAM300.783 vs SSD223.460ms). 2B8192 delta256
actual RAM+SSD arm selected original SSD and had a noisy712.101ms
median vs SSD-only193.011ms; not evidence of an altered selector.
Larger gaps keep original path. 2K2B64 is a concrete negative
for extending the range downward. Keep original8192..16320/64
boundary, no wider threshold or generalized cost formula.

## Serving results

| Model | First E SSD/RAM TTFT ms | Repeated E SSD/resident TTFT ms | Executed old/new | Wall old/new s |
|---|---:|---:|---:|---:|
|0.8B|144.258/78.601|141.089/37.176|43899/43963|35.715/35.654|
|2B|144.758/106.827|131.834/45.676|43679/43743|59.390/59.346|

28/28 targeted pairs exact. Actual identical pre-revisit placement and
admitted41472 page/24 vector capacity. Candidate uses8128 RAM, replays64
and publishes8192 resident by original cache path; repeated E avoids
another disk restore. Both models RAM restores1→2, SSD3→1, same
three demotions/two spills. Final SSD242614272→121307136B; occupied
2412→3180 pages at E revisit, peak3084→3180, resident vectors5→6.
Peak allocated pages0.8B3216→3972,2B3204→3972; no net memory
or freed VRAM claim. Peak RAM unchanged122738688B. Trace wall
essentially unchanged. Later D/G can be slower; single trace, not
statistical throughput. Preserve all request timings.

| Model | Mixed six-entry FIFO/LRU steps | Candidate LRU steps | LRU old/new wall s |
|---|---:|---:|---:|
|0.8B|118621/102237|102237|80.261/80.496|
|2B|118323/101939|101939|136.881/136.850|

58/58 baseline FIFO/LRU mixed pairs,58/58 candidate LRU pairs,
116 resident-control exact cross-checks. Combined targeted and mixed
144/144 matched comparisons,230 measured requests/10 lifetimes.
Mixed admitted38016 pages/22 vectors. Original and candidate LRU
same work/cached/occupied/charge; original FIFO control likewise
has no tier restores. One short warmup64 root demoted to RAM
(22306816B) then logically evicted; zero SSD spills/restores or
RAM restores. Full logical cache prohibits further proactive
movement via fits_without_eviction. Thus no useful mixed-trace
tiering benefit, and no basis to claim tier-aware eviction accepted.
Candidate FIFO mixed not repeated (existing original FIFO never
uses the changed SSD branch); baseline FIFO included as control.

Select narrow nearby RAM selector for existing opt-in tier route;
not a new default or cross-tier replacement policy. Next measure
steady full-cache placement: current guard avoids transfers before
imminent logical eviction. Consider only roots that would survive
actual bounded admission and release useful unique backing, and
price export/spill versus measured reuse; retain headroom and cold
controls. Do not introduce speculative capacity, extra storage owner
or broad live IO. Per-tier independent eviction/value, broader
contexts/models and adaptive admission remain open.

## Acceptance and reproduction

Exact tested overlay SHA256
`8110431992591da9832b18191a18fedbb79854efdc42a22596a4fe2bfc99f179`.
Native test binary
`b9126edb7f28efcc4cbdbd9ce9e2ec66fa1dc664c7dc512902def543451aab79`;
candidate CLI
`878ae72c90f647eb1d2327226ddd328695ab5884084f78fa64bc0d084824f3e6`.
X2 tested on H7 then reverted only owned overlay. All13 final-source
workspace phases passed across original and same-source resume. Initial
CPU test mixed_encoder_and_generation_share_fifo_slots_and_rounds
failed expected2/observed1 in unchanged engine; complete CPU and
remaining phase rerun passed without source/test edits. Not diagnosed
as a runtime change. X2 idle283406336B, busy0, empty KFD/SSD directory,
all owned jobs retired; A1 untouched.
Evidence under `tmp/zg-tier-cost-20261213/`: L5 candidate.patch,
gate.log/gate-resume.log, audit-summary.log, record-draft.md;
X2 build.log/frontiers.log, actual per-model physical logs,
ssd-guards.log/ram-guards.log, nearby/mixed baseline/candidate logs,
results and lifecycle receipts, independent audits. Reader SHA256
`ad6a2e40b6ddc08257994da53289f17c8678d5697231827e7e1a0b881e97dc86`;
audit SHA256
`17e562992bc2694ad4fd072605ee801bd70116092c504b57679c2f0009a1d3bd`.
Scratch is optional reproduction evidence, not a second handoff.
