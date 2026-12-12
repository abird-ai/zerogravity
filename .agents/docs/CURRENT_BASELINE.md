# Current performance baseline — selected results through 12 Dec 2026

[Authoritative comprehensive handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-12_HISTORICAL_PREFIX_REUSE.md) ·
[Complete 12 Dec interval](ROCM_PREFIX_RETENTION_HISTORY_AND_OPEN_WORK_2026-12-12.md) · [next-agent prompt](NEXT_AGENT_2026-12-12_HISTORICAL_PREFIX_REUSE.md).
Inspected bc1a38b6; latest inference2824a615, full13 tested overlay/
147 engine,88/88 matched-control exact. Inherited generated-history
fresh7/10 exact remains OPEN (old and new same three mismatches);
see historical report and interval §G. No inference change in this
handoff. Combined independent build changes remain separately
unqualified in this lane. The older baseline text below preserves
its original measurement scopes and dates.

# Historical performance baseline — selected results through 11 Dec 2026

[Current comprehensive handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_FLIGHT_BOUNDARY.md) ·
[Full new history and owning work](ROCM_FLIGHT_BOUNDARY_HISTORY_AND_OPEN_WORK_2026-12-10.md) ·
[Next-agent prompt](NEXT_AGENT_2026-12-10_FLIGHT_BOUNDARY.md).
Handoff runtime418f49f7; the 11 Dec aligned packed-paged QK writer below is selected subsequently. Original source, actual results and owning TODOs outrank dated prose.
[Preceding direct-paged handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md) remains integral historical context.
Previous accepted runtime db77d1d8; current runtime selects the QK-only page-hoist/four-score writer and the subsequent scratch-bounded GDN lane-tiling policy, refined R512 direct-paged singleton selection and borrowed HIP cohort validation/access reuse plus compact ledger indexing and bounded packed GDN scratch retention described below. 5a34f8d8 records rejected grouped Long PV variants and recovery of the remaining four workspace phases. Direct compact paging, scoped C1/C8 selection, batched append/decode, tokenizer scratch lifetime and scoped whole-tile prefill landed. X2-07 active: actual accepted C8 Long traced, QK largest measured residual; QK-only optimization selected after extended C1/C8 results and exact ordered-call replays; both R4/R2 variants rejected despite exact fixed-shape state, with unresolved HTTP differences. Fresh 10 Dec real-workload native/vLLM baseline and physical attribution linked below; no new host/model authorization.
The [9 Dec compact-KV handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md)
records the preceding runtime35c8d9d6 and all88 exact serving requests.
Measurements below retain their original scopes and chronology.


## 12 Dec — historical miss adaptation

[Report](ROCM_HISTORICAL_PREFIX_REUSE_2026-12-12.md). Reference64
learned one compatible earlier full64 target with spare logical
headroom;147 engine,13/13 tested gate,4 physical arms. Historical
28/28 adaptive,14/14 matched tight,14/14 sparse,22/22 capacity,
10/10 previous enabled generated exact. Later edit7040/14016 reused.
Fixed wins edit-rich work; adaptive preserves slots before edit.
Both old/new generated-history7/10 exact vs fresh, same inherited
three differences. Next physical decode/prefill numerical attribution.
88/88 matched exact,161 requests/23 HTTP lifetimes; all retired.
Implementation2824a615; no push.

## 12 Dec — bounded common-frontier reuse

[Measured report](ROCM_BRANCH_FRONTIER_REUSE_2026-12-12.md).
Selected exact Reference64 divergent common-frontier demand, preserve
duplicate groups. Engine146/146,6 physical arms,13/13 workspace.
42/42 HTTP comparisons exact,84 requests/eight arms. 8K shared
7040 and later edit7040; multi4544/6464; duplicate steps17608 unchanged.
Later edit TTFT2885->479/5330->803ms. Long cap256 shares14016,
later TTFT7889->1566/12657->2306ms. Post-drain8K pair entries6->7,
occupied pages2364->1704; Long4668->3372/4644->3348. All return
272351232B. Not arbitrary historical hit, peak/freed VRAM or general
provider/performance claim. Next historical/consumed-history cadence.

## 12 Dec — production sharing Long/fairness guards and branch baseline

[Complete report](ROCM_COLD_PREFIX_PRODUCTION_2026-12-12.md).
Selected b57bf8fc,13/13 workspace phases. Same canonical Long
actual16386:cap256 C8 both exact; actual214/121 outputs/request,
steps132800->18112 /132056->17368, TTFT42.16->8.02/50.37->12.76s,
output34.29->129.06/17.27->56.36tok/s. Fresh stock Auto56/56 and
disabled40/40 exact, zero waits/hits; staggered 8K live decoder
finishes during later follower wait, restore8128; all10 exact.
234/234 comparisons,266 requests/14 lifetimes including Long
controls, all retire272351232B. Separate branch baseline10/10
exact,20 requests/four lifetimes,7054 common tokens but cache0
on first edit, legal full64 frontier7040, last checkpoint8128.
Next demand-aware complete-domain branch publication, no index
rewrite merely to match missing state. Full Long/Extended and
other provider qualification remain open.

## 12 Dec — bounded production cold-prefix sharing

[Owning checkpoint](../plans/serving-and-speculation/TODO.md#12-dec--bounded-production-cold-prefix-sharing-stage3).
Prior59324371 all13 phases recovered. Selected identical cold >=1024
token prompts, same original scoped Reference64 model with admitted
cache; no additional queue or state owner. Engine143, source and
strict engine/CLI Clippy, four actual lifecycle witnesses pass.
96/96 HTTP exact vs independent Reference64. Cold C8 steps17408->3072
and66432->9536, seven waits/hits each. 0.8B2K/8K output226.14->373.89/
58.15->185.33,2B144.78->216.15/44.17->108.11tok/s. Mixed duplicate
pairs17328->9328, four waits/hits. Warm wave no additional waiting.
Both cancellation roles, scope/eviction and listener stop pass.
Idle272351232B restored. New full workspace and Long/stock/disabled
guard remain open; next branch/generated-history reuse after practical
qualification. Evidence tmp/zg-cold-prefix-20261212.

## 12 Dec — typed admitted Reference64 arithmetic

[Owning checkpoint](../plans/serving-and-speculation/TODO.md#12-dec--typed-admitted-reference64-arithmetic-stage3-foundation).
Prior88a9eafd all13 phases recovered. Auto unchanged; explicit
Reference64 uses authenticated HIP V2 R64/paged128 cohort plan,
original0.8B/2B, active8/cohort8, aligned context >=16384.
Existing immutable geometry/state identity includes reference partition.
Four physical arms 2K/8K exact across widths1/2/4/8, private1/49 tails.
Eight completed HTTP arms192 requests,176/176 comparisons exact;
8K disabled preserves outputs and zero hits. Cold/warm8K reference64
58.15/366.58 and44.17/234.17tok/s, steps66432/1408.
No production coalescing or new cold sharing speedup. Source/GPU final
gate pass; remaining workspace coverage and Long guard below owning TODO.
All X2 backing retires; next bounded canonical producer sharing.

## 12 Dec — prefix arithmetic attribution, diagnostic canonical coalescing

[Detailed evidence](ROCM_PREFIX_SHAPE_ATTRIBUTION_2026-12-12.md).
Selected runtime88a9eafd unchanged. Stock C8 differs from singleton
by frontier64 in all42 domains for both models; actual producer
readbacks locate first observed divergence at QKV/Z projection.
Existing authenticated Reference64 yields exact sampled all-domain
and full-logit comparisons at widths1/2/4/8 through2048+2, preserves
singleton digests but not stock C8. Isolated canonical policy
independent vs coalesced HTTP96/96 exact,192 requests/eight lifetimes.
Cold C8 steps17408->3072 (2K),66432->9536 (8K); 0.8B output
227.26->370.22/58.15->183.85tok/s, 2B145.16->214.95/
44.25->106.84. Mixed 2K17328->9328. Stock policy not replaced.
All physical/HTTP arms return272363520B KFD0/busy0.
Selected gate10/13; remaining native-ui/acquisition/portable-release.
Next typed admitted arithmetic plan and qualified coalescing; no
radix/tier work or broad numerical/performance acceptance.

## 12 Dec — first-prefill refresh and cold-producer numerical screen

[Owning serving checkpoint](../plans/serving-and-speculation/TODO.md#12-dec--first-prefill-refresh-and-rejected-cold-producer-coalescing).
Prior unchanged runtime a5874f1a all13 workspace phases covered.
Rejected singleton producer experiment: both original models at C8
2049:128 reduce steps17408->3072; TTFT0.8B2388->707ms,2B3674->1366ms;
rate224.8->375.5 and142.0->215.6tok/s. But32/32 concurrent cold/warm
outputs differ;22/22 serial outputs exact. Not a selected speedup.
Narrow publication-version first-prefill refresh selected instead.
140 engine tests, source and strict engine/CLI Clippy pass; original
physical late restore and COW/pressure on both models exact. Ordinary
HTTP54/54 exact versus prior LRU, cold/warm counters17408/1024.
X2 retires272363520B/KFD0/busy0. Full narrow workspace gate pending.
Next attribute singleton/cohort complete-domain divergence at matched
frontiers and qualify shape-preserving common work reuse; no forced
deferral, radix rewrite, new state owner or tier work. Evidence
`tmp/zg-prefill-recheck-20261212` on L5/X2.

## 12 Dec — practical retention workload qualification

[Full same-runtime HTTP comparison](ROCM_PRACTICAL_PREFIX_RETENTION_BASELINE_2026-12-12.md). Native HIP
0.8B/2B on `a5874f1a`, original18432/R64/C8/active8,24GiB
device/16GiB host. Disabled/FIFO8/LRU8, natural EOS, exact delivered
token IDs/text/usage/finish. Medium12 arms/228 requests,152/152
enabled exact. LRU repeat TTFT0.8B599->28ms and2960->43ms,
2B1187->48ms and5310->57ms at2K/8K. At2K C8 warm wave
220->477 and142->283tok/s; model steps17408->1024, identical
1024 outputs. Oldest LRU repeat survives fifth-history churn, FIFO
misses. Long16384:256: 4/4 planned disabled/LRU arms completed; 0.8B repeat TTFT7745.9->55.6ms, output rate20.68->64.44tok/s, cached32704/32730; 2B repeat TTFT12333.1->79.0ms, output rate8.18->33.29tok/s, cached32704/32730.
Total recorded 16 lifetimes/244 requests, enabled exact160/160;
original idle VRAM272363520B restored. 11/13 phases covered on unchanged runtime (source prior; gpu, cpu, sdk, cache, references, cpu-product, serving, native-protocol, native-ui, acquisition recovered). Remaining: portable-release, tooling.
No runtime change. Single pass; no broad old-runtime or new
cross-provider comparison. Next bounded cold-prefix producer reuse.

## 12 Dec — authenticated listener producer retirement and reload

Original native HIP 0.8B/2B,18432/R64/C8/active8,24GiB device,
16GiB host, page128, Auto8. Public HTTP completion raw2063-token
prompt; both independent listeners use the same compatibility opt-in
key, but distinct issued scope identities. Per-model cold/warm exact
generated IDs, text, completion counts and finish. Warm2048 reused,
independent peer0, surviving peer2048, restarted listener0, first
request after model reload0, warmed reload2048. Background Responses
on actual user content accepted; stop original listener and all its
producers then purge its checkpoints. Both models occupied408->204
pages on first stop, then0 after final stop; all vector sets idle.
Whole lifecycle tests23.75/32.57s (not latency/throughput estimates).
Both physical arms return exactly to VRAM272363520B, KFD0/busy0.
X2 `tmp/zg-listener-retirement-20261212/run.log`, `08-http.log`,
`2b-http.log`. Controlled completion/background/Realtime late terminal
and queued unrelated-worker tests also pass; these are transport
fixtures, not new physical Realtime qualification. New CUDA physical
and broad cold/disabled comparisons remain open.

## 12 Dec — explicit bounded retention and expiry

Original native HIP 0.8B/2B,18432/R64/C8/active8,24GiB device,
16GiB host, page128, raw2063-token prompt. Typed policy/entry upper
bound/idle timeout resolved by the original cold owner. FIFO4/idle5s
admits20 complete roots,4942725120B state reserve; Auto8=24 roots,
5931270144B; disabled=18 roots,4448452608B and no index. Original
active/candidate reserve unchanged, lazy physical allocation.

| Model | Cold ms | Warm ms | Expired ms | Disabled repeat ms |
|---|---:|---:|---:|---:|
| 0.8B | 634.28 | 23.87 | 620.60 | 613.18 |
| 2B | 1226.09 | 33.32 | 1210.50 | 1201.37 |

First observed SDK token. Warm2048/2063 reused, expired and disabled0;
exact generated IDs, text, usage and finish. Four-entry cache holds two
histories; lazy expiry removes elapsed entries on next access. Default
Auto LRU/FIFO8 churn recheck both models passes. All eight physical
arms return to sampled VRAM272363520B, KFD0/busy0. Logs X2
`tmp/zg-prefix-controls-20261212/run.log`. No broad cold/disabled
throughput comparison or new CUDA/HTTP physical claim. Gate and
remaining work in serving TODO.

## 12 Dec — reference-aware pool-pressure retirement

Native HIP direct-page cache, original physical owners. Saturated
context512 diagnostic witnesses on X2 0.8B/2B: vector-only pressure,
6 occupied vector sets; evict two eligible references to one shared
set, idle vectors0->1 and pages12->24. Independently held page-only
pressure, all288 physical pages occupied; append127+17 needs24. Pinned
branch histories refuse unchanged; remove both after reader retirement,
36 unique pages become idle, allocated backing unchanged. Retry and
active complete-state oracle exact. Pressure hints are not credit;
actual PoolUse retirement and re-observed fit permit one retry.
All six ordinary arms and both extra page-pressure arms return to
sampled272363520B, KFD0/busy0. Eight-checkpoint ordinary C8 churn
recheck, oldest revisit first observed SDK token:

| Model | FIFO (0 reused) | LRU (2048/2063 reused) |
|---|---:|---:|
| 0.8B | 613.77 ms | 24.25 ms |
| 2B | 1204.72 ms | 33.70 ms |

Exact original outputs; no new cold-path comparison or broad
throughput claim. Logs X2 `tmp/zg-retention-pressure-20261212` and
`tmp/zg-retention-page-20261212`; gate status and next work in serving
TODO. Global idle backing trim/tier accounting remain open.


## 12 Dec — practical retained capacity and LRU

Original BF16 0.8B/2B on X2, context18432, R64, active8/cohort8,
24GiB device/16GiB host, direct paged128/max-append64. Native HIP
retention defaults to successful-complete-fork LRU. Existing CUDA
FIFO unchanged. Auto increases the admitted cache from two to up to
8 complete checkpoints, only after reserving selected execution
requirements. Same 24-root bound / 5931270144B vector+page reserve
for both policies/models (18 roots / 4448452608B previously).
Required model inventory 9826059424B/12145317024B; host upper
14667100256B/14667702368B. No new eager device allocation.

Four independent original histories, actual token counts, first observed
SDK token (ms; includes original request/worker latency):

| Model / policy | Input:reused | Cold ms (four histories) | Warm ms (four histories) | Hot oldest revisit reused / ms |
|---|---|---|---|---|
| 0.8B LRU | 2063:2048,2046:1984,2046:1984,2040:1984 | 612.38,597.54,597.23,597.02 | 25.93,27.28,26.75,25.90 | 2048 / 24.47 |
| 0.8B FIFO | same | 659.72,606.56,601.13,597.29 | 24.38,27.77,27.36,27.16 | 0 / 619.28 |
| 2B LRU | same | 1206.07,1177.51,1181.02,1183.17 | 34.39,48.06,48.14,47.75 | 2048 / 34.23 |
| 2B FIFO | same | 1566.96,1179.52,1180.98,1183.67 | 33.76,48.68,48.91,48.34 | 0 / 1206.95 |

After warming four histories, revisit oldest then introduce a fifth;
LRU retains hot earlier state-only checkpoint, FIFO evicts it. Exact
singleton generated IDs, text, usage and finish match cold references;
no broad cross-schedule numerical or throughput claim. In both LRU
arms, original shared-reader eviction witness: 300->288 occupied
pages, seven sibling completions and one independent cancellation.
Rotated scope misses. Final clear leaves zero occupied pages and
all vector sets idle; idle bytes remain physically owned until model
retirement, not reclaimed by index removal. All four initial runs
return to sampled VRAM272363520B (KFD0/busy0). Logs X2
`tmp/zg-retention-20261212/run.log` and per-model/policy logs.
Final recheck and gate closure are in the owning serving TODO.


## 11 Dec — 0.8B C8 direct-paged cohort candidate

Accepted base a4f31139 synchronized; recovered2B Extended pair
native3.8279x normalized throughput, TTFT+50.38%, both clean.
Actual0.8B C8 ordinary SDK8192:128 trace at18432/R64 contiguous,
24GiB device/16GiB host: all1024 output, wave87.867187s,
last first-text80.179775s, device union78.472457s before that,
idle1.707318s. Value members41.893991s and score members28.656954s
(88.0% elapsed). Original model8343223456B/host15246355264B.
Independent R64 storage selector for exact sealed0.8B/2B geometry,
aligned context>=16K, active/cohort8, page128, original cold fallback.
No widened singleton or27B geometry, no new source arithmetic.
Actual physical C8 same8 distinct real prefixes8177, R64, both
storage policies: all42 state domains/lane at4096/8128/8177/8178,
terminal readout/following full logits exact; withheld preserved.
88.755858/19.796014s including snapshots, clean owners.
Model8343223456/8343241888B, host15246355264/14644775744B.

Actual ordinary HTTP ABBA at18432/24GiB/16GiB, R64/C8,
same frozen shared Medium prompts/caps, lifetime540 both. All128
requests complete, zero refusals, all4 lifetimes clean.
Medians per-arm measured TTFT/rate; pair normalized B/A ratios:

|Profile|TTFT A/B s|Raw rate A/B tok/s|Normalized B/A pairs|B/prior vLLM normalized pairs|
|---|---|---|---|---|
|1024:128|2.063559/1.215684|181.4889/230.92055|1.2466/1.3006|0.888807/0.920081|
|2048:256|6.159451/2.472053|111.1532/170.12685|1.5167/1.5446|0.868096/0.874401|
|8192:128|81.113591/14.985153|11.41105/54.5727|4.6927/4.8144|1.377627/1.382675|
|8192:256|81.489514/14.751628|18.60925/73.91095|3.8861/4.1062|1.175279/1.235613|

Prior matched vLLM actual input/prompt hashes/cap/context/active/budget
checked. Legacy8192:256 request labels aligned only in temporary
comparator view after ordered prompt/length checks; no raw mutation.
Not a fresh vLLM run. Actual output totals A0/B1/B2/A3:
1005/1000/1005/1005;1906/1906/1906/1906;
1024/1024/1024/1008;1895/1866/1895/1895.
Paired identical text counts B1/A0 and B2/A3:4/8,8/8,6/6,6/8
(each denominator8); same-arm A/A and B/B:8/4,8/8,6/6,8/6.
Fixed-call state exact; no universal schedule-invariant output
claim or causal explanation for untraced concurrent differences.
Existing paged route advertises observation_support None rather
than AtProducer; wire probe Bwire all8 provider-bound complete
token IDs,1005 output, no errors, clean retirement. Producer
timestamp capability remains unavailable on paged route.
Selected for strong real-context gains. All13 assembled phases pass:
original11 plus portable-release/tooling recovered on unchanged crate
bytes, job891ead8d-b73f-4ab2-baeb-7317d5c3ef63 exit0/ack.
Candidate SHA25675322ac7cfa67ee219ff41a462ae080e232bd55986058d620262ba24a6a8d268
verified against the L5 diff from a4f31139 before and after recovery.
Original timeout and recovered log retained separately. Physical and
serving jobs already exit0/ack; X2 idle at recovery. This checkpoint
accepts only the previously qualified scoped selector and witness.
Accepted signed b3b6e1964db68175ef077b169de952ef3c0bfe7f;
verified bundle fast-forward on X2, clean and idle. No repeated
physical/ABBA/wire work. Raw evidence tmp/zg-08-prefill-attribution-20261211.

### 11 Dec — selected 0.8B and 27B C8 physical reprofiling

Actual ordinary SDK traces on b3b6e196, private-network harness,
test-only diagnostic overlays restored, all owned jobs exit0/ack.
No new HTTP/vLLM comparison or runtime selector change.

|Original BF16 scope|Output|Wave s|Last first-text s|Device union before last first text s|Outside union s|Forward dispatches|
|---|---:|---:|---:|---:|---:|---:|
|0.8B C8 8192:128 paged R64/page128, context18432/24GiB|1024|18.651381|14.754420|12.531974|2.222445|220517|
|27B C8 2048:64 contiguous R64, context2560/75GiB|512|99.584269|77.915887|76.450378|1.465509|178977|

Both host16GiB. Same frozen prior prompt populations, all length
terminals and retirement assertions pass. 0.8B previous wave
87.867187s/last first-text80.179775s/union78.472457s; improvement
despite increased dispatches. Paged prefill-dominated kernel
durations: compact packed QK2.171460s, member packed QK0.888167s,
temporal PV1.011767s, member PV0.519038s, normalization0.636350
and0.216084s, largest BF16 projection1.272908s, GDN QKV0.563119s.
Whole wave active union15.528613s; gaps3.122768s. HIP inclusive
event synchronize5.298382s, module launch3.681662s, ext launch
1.299694s; not additive wall time. Original contiguous comparison
and new paged trace are ordinary SDK, not HTTP TTFT measurements.

27B prefill-dominated generic value/score families19.960551,
17.921455,0.604259,0.562780s: sum39.049045s (~50.1% of elapsed).
Largest single matrix kernel family21.771759s. Whole wave active
union97.250009s; gap2.334260s. Actual retained matched serving
2048:64 TTFT79.150497/36.887230s, equal-output rate5.0782/8.9994
tok/s native/optimized vLLM; 1024:64 TTFT29.773656/17.774142s,
rate10.2825/14.0526. No claim trace equals HTTP or all attention
time is removable. Prior exact R128/27B page128 and page16/C2
qualification are not C8 R64 eligibility. Next independently
admit explicit 24Q/4KV 27B C8 R64/page128 at original2560/75GiB
context/device and host16GiB. Check actual grouped path (six-head
multiquery still unqualified), exact same-shape state/logits,
page/tail/withheld and subsequent decode using existing witness;
then original 1024:64 and 2048:64 matched serving, natural EOS,
before any narrow automatic selector. Do not simply widen the
small-model >=16K predicate, alter arithmetic or mask cold refusal.
Retain other model gaps and complete historical reading before
new hot-path implementation. Raw traces/summaries:
tmp/zg-08-paged-profile-20261211 and
tmp/zg-27b-prefill-profile-20261211; jobs
24e5ba6e-4bb1-4294-9ec2-cf354f73a7b0 and
bc190f8f-0a97-43c5-8636-b03d58712d17.
No push; preserve unrelated edits and untracked docs.

### 11 Dec — 27B C8 direct-paged cohort

Selected on authenticated original 27B geometry only, HIP V2,
context2560, active8/cohort8 R64/page128, unchanged75GiB device
and16GiB host. Small-model and singleton predicates unchanged;
typed cold Resource/Unsupported may fall back to contiguous
before GPU work. Existing member-wise direct-page route reused;
six-head multiquery prefill still unqualified, no new math.

Actual eight-lane original BF16 physical differential: original
real prompt prefixes through2001 (31x64+17), all112-domain state
hashes at1024/1984/2001/2002, terminal readout and following full
logits exact, withheld prefill/decode preserves state. Contiguous
85.646596s, paged49.284576s including snapshots (1.738x).
First diagnostic at1985 refused one-row cached prefill under
existing phase contract; corrected diagnostic to2001, no runtime
phase change. Model-required bytes62752090272/62752092832,
host upper15830057792/15355577152B, unchanged resident weights.

Original matched HTTP Everyday1024:64 and Standard2048:64, C8,
ABBA contiguous/paged/paged/contiguous, both actual512 output
per arm/profile, identical native text and wire IDs across pairs
and same-arm repeats; 64/64 complete,4096 tokens, zero errors or
refusals. Producer observations remain unavailable on paged route.

|Profile|A median TTFT s|B median TTFT s|A tok/s|B tok/s|retained vLLM TTFT s|retained vLLM tok/s|
|---|---:|---:|---:|---:|---:|---:|
|1024:64|29.599959|22.392945|10.3308|12.50285|17.774142|14.0526|
|2048:64|78.725191|42.099096|5.1002|8.48135|36.887230|8.9994|

B throughput +21.0%/+66.3%, TTFT -24.35%/-46.52%;
89.0%/94.2% retained optimized vLLM throughput, actual equal
output, no fresh vLLM execution. Standard median post-first-text
service time ~299ms/token vs retained vLLM427ms/token, not
producer ITL. Dispatches A/B132474/143226 and178977/200513;
throughput improved despite more dispatches.

All13 assembled workspace phases pass. Physical and ABBA jobs
exit0 and ack, all4 model lifetimes clean; X2 VRAM274448384B,
busy0, no KFD owners. Raw evidence tmp/zg-27b-paging-20261211
(physical.log, abba.log, comparison.txt, assembled-gate.log
on L5). Next reprofile selected 27B C8 Standard, measure residual
prefill/attention/projection before changing kernels. Other
geometry/capacity/profile eligibility and all-model parity open.

### 11 Dec — selected 27B paged prefill attribution and stock-equivalent projection screen

Actual ordinary SDK Standard2048:64 C8, selected0f78fd93,
context2560/R64/page128, 75GiB device/16GiB host. Same eight
original prompts and distinct warmup as the earlier contiguous
trace. All512 output. Whole wave60.264884s, first/last first-text
39.939743/41.971821s, 200513 dispatches. Device active union
57.431532s and complement2.833352s over wave; through last
first text40.219140/1.752680s. Earlier contiguous SDK wave99.584s,
last first-text77.916s, not a fresh matched HTTP comparison.
Largest stock BF16 family (TN BBS, MT128x128x32, SU0, SS1,
WGM8) now22.012069s/11408 calls, 52.4% of elapsed through last
first-text. Paged packed QK1.531476s, probability rows0.622842s,
temporal PV6 0.599532s; these three total2.753850s (not the
whole attention stage), previous four generic QK/PV39.049s.
Other material families include cyclic stock1.806s, strided FP32
1.936s and, across whole wave, vector-pair packed7.083s,
vector-widened6.350s, vector-pair widened2.782s. Inclusive HIP
API waits/launches not additive to elapsed.

Actual 512 physical-row projection screen, original authenticated
BF16 weights (one authentic matrix per shape), pitch K+64, same
whole-product stock arithmetic. 45 listed solution IDs per shape;
16 alternates plus default bit-exact on two independent input
sets, 29 different per shape. Alternated events, three repetitions
of four GEMMs; these are isolated event timings, not service.

|M (outputs)|K|stock us|common WGM4 us|change|
|---:|---:|---:|---:|---:|
|5120|6144|837.138|755.660|-9.73%|
|5120|17408|3269.564|3358.832|+2.73% (leave stock)|
|6144|5120|854.438|781.749|-8.51%|
|10240|5120|1457.112|1293.766|-11.21%|
|12288|5120|1771.954|1646.717|-7.07%|
|17408|5120|2562.043|2298.770|-10.28%|

Use one common solution -1162084922 rather than a per-shape
solution table (17408 best -1162084920, 2280.160us). Existing
cold authenticated provider capability, same stock whole-product
linear K16 order, physical pitch and 512-row geometry. No wider
row selection or new resource; retain stock down projection.
Previous dormant losing smaller-stock selector not enabled;
reference64 separate unchanged. Actual same-paged-path control
and candidate full-domain/readout comparison all32/32 exact at
1024/1984/2001/2002 through all eight lanes, including withheld
state and terminal/continuation logits. Candidate kernel trace
confirms9424 full-width WGM4 calls and1984 stock WGM8 down calls.
No new memory/ownership/dispatch model. All13 assembled workspace
phases pass on tested source bytes. During validation cbfd4f3b
landed planning docs only; actual crate diff unchanged.

Selected after ordinary HTTP serving A/B. Everyday1024:64
C8 one pair; Standard2048:64 C8 ABBA, context2560, same
75GiB device/16GiB host and original ordered prompts. All48
requests complete,3072 output (all64/request,length finish);
all pairs/repeats exact native IDs/text, zero errors/refusals.
No admission/dispatch change (143226/200513).

|Profile/arm|TTFT s|tok/s|post-first-token ms (request median)|
|---|---:|---:|---:|
|Everyday A0|22.283298|12.5698|307.389|
|Everyday B1|21.895926|12.6680|308.480|
|Standard A0|41.982959|8.5109|297.897|
|Standard B1|41.057162|8.6341|298.907|
|Standard B2|41.137383|8.6269|298.486|
|Standard A3|42.121672|8.4829|298.814|

Standard arm medians42.052315->41.097273s TTFT (-2.27%),
8.4969->8.6305tok/s (+1.57%). Everyday -1.74%/+0.78%.
Both Standard B arms beat both A arms; decode proxy essentially
unchanged. Retained matched vLLM (not rerun) Everyday17.774142s/
14.0526tok/s, Standard36.887230s/8.9994tok/s. Selected reaches
90.1%/95.9% of retained throughput; TTFT remains behind.
All four lifecycle receipts clean, X2 idle274448384 VRAM bytes,
busy0, empty KFD. Raw data and scripts on X2 under
tmp/zg-27b-paged-profile-20261211 and
tmp/zg-27b-stock-prefill-20261211; L5 candidate, gate and
authorship records under same scratch names. Scope remains
the authenticated closure/geometry; do not extrapolate to
other widths/models. Next X2-07: residual FFN down and wider
exact projection opportunities, with selected smaller-model
Medium attribution and broader fit cells still open.

## 11 Dec — small-model Medium attribution and exact native decode projections

Base 8ec49cd3. Actual selected SDK traces, frozen Medium family,
original BF16 weights, context18432/24GiB device/16GiB host.
C1 first authentic prompt, C8 eight prompts; natural EOS, all five
tests and retirement pass. 0.8B C1 contiguous R128, C8 paged R64;
2B C1 paged R512, C8 paged R64.

|Model/width/profile|Output|Window s|Last first text s|Device union s|Dispatches|
|---|---:|---:|---:|---:|---:|
|0.8B C1 1024:256|256|4.757432|0.244718|4.209710|135607|
|0.8B C8 1024:256|1728|9.630200|1.253018|8.148310|251623|
|0.8B C8 2048:256|1906|11.479427|2.423471|9.706452|270415|
|2B C1 1024:256|74|1.982421|0.235488|1.744787|35959|
|2B C8 1024:256|1234|9.531863|1.845811|8.571146|143227|

0.8B C1 four leading stock BF16 families 2.919564s/61.4% of
wave; normalized_values0.467133s and cached_log_shift0.181471s.
After first text actual stock head0.695529s, FFN down0.639688s,
M3584/K1024 0.534722s, M6144/K1024 0.421703s, M1024/K2048
0.356265s, M2048/K1024 0.181105s, M4096/K1024 0.078902s.
C8 1K five leading stock families5.814241s/60.4%; 2K same
families6.184169s/53.9%. 2B C8 already mostly native
vector_widened3.035204s, pair_packed1.830553s, pair_widened
1.042748s. Select 0.8B decode projection work rather than
another unmeasured 27B down alternative.

Authenticated 0.8B original windows, one real weight per seven
geometry/pitch combinations, two finite input patterns including
signed zeros, all physical activation widths1..8. Five alternating
event repetitions of four operators. Selected all56 shape/width
combinations bit-exact. Original stock linear K16 order for three
shapes; SU32/SUM0/SUS256 K16 cyclic order for four. Shared WMMA
K128 start mask bounded by min(31,K/128-1); K1024 uses eight
stagger offsets, K>=4096 unchanged. Admit smaller power-of-two
K at128-aligned cyclic geometry. Cached small matrices, streaming
dense head. No new layout; existing authenticated provider guard,
physical pitch and small decode width scope, other widths stock.

|M x K|Pitch|Stock D1/D8 us|Selected D1/D8 us|
|---|---:|---:|---:|
|1024x2048|2112|42.409/42.509|12.800/13.160|
|1024x3584|3584|77.308/77.648|22.529/22.020|
|2048x1024|1088|24.750/24.729|12.330/12.410|
|3584x1024|1088|37.699/36.039|19.170/19.090|
|4096x1024|1088|36.169/36.169|21.429/21.590|
|6144x1024|1088|73.078/72.988|29.579/28.239|
|248320x1024|1024|2727.954/2753.781|2410.310/2436.049|

Dense head linear traversal rejected (31406 mismatches across
widths); exact padded alternative2326.861/2324.841us D1/D8 not
selected: avoid extra resident pitch/memory for modest benefit.
Other wrong-order alternatives rejected. Operator timings not service.
Ragged actual singleton full/packet/withheld state/logits hash
1343a5406eb3c49cf3824ce9707e0527ef1d4b345eacb45acd0db306e92fdfd2
both binaries exact; C2/4/8 independent ragged 31/47 and two
decode steps pass. Same paged control/candidate C8 all32/32
full-domain/readout checkpoints at4096/8128/8177/8178 exact.
Candidate physical trace confirms vector native lowering including
dense head and selected sibling pairs. Admission unchanged.
All13 assembled workspace phases passed on exact candidate crate
patch b65fcb84e160604e77127657962a64281db946f7d2e21b65ee2e65acd8dda8b4.

Actual ordinary HTTP ABBA at same admission/corpus, C1 serial
three prompts/profile, C8 one eight-request wave/profile. 120/120
complete,22810 output, zero errors/refusals; all8 lifetimes clean.
Medians measured raw throughput/TTFT/post-first-text service cost;
equal-output pair ratios and retained matched optimized vLLM ratios:

|Cell|Raw A/B tok/s|TTFT A/B s|Post A/B ms|Normalized B/A pairs|B/prior vLLM pairs|
|---|---|---|---|---|---|
|C1 1024:256|54.71775/70.30625|0.216479/0.256368|17.211/13.048|1.294012/1.275717|0.822654/0.805915|
|C1 2048:256|46.68755/57.63835|0.428264/0.427162|18.891/14.777|1.235287/1.233824|0.903562/0.903194|
|C8 1024:256|186.53485/233.07885|1.211846/1.198064|33.541/25.276|1.255597/1.247492|0.867129/0.857003|
|C8 2048:256|169.38235/206.26820|2.461077/2.404563|34.471/26.800|1.216268/1.219279|1.056549/1.049200|
|C8 8192:128|54.87670/55.80795|14.898508/14.848962|30.461/27.423|1.032806/1.013809|1.432899/1.406059|

Retained matched vLLM TTFT/post ms for these five cells respectively
0.098275s/11.2215,0.257121s/14.089,1.342138s/20.3694,
2.830575s/29.0114,19.036725s/104.5605. Not rerun. Normalizer
anchors smaller measured output; estimates longer arm only.
C1 1K B1/B2 TTFT0.218875/0.293861s: slower second repetition
retained, no TTFT improvement claimed. C1/2K stable. Raw dispatch
medians C1 1K320757->263621,2K291321->245631; C8 1K251623->
204437,2K270415->223947,8K220517->211445.

Actual outputs A0/B1/B2/A3: C1 590/590/590/590 and
471/471/471/471; C8 1728/1704/1702/1728,
1906/1906/1906/1906,1024/1024/1008/1024.
Native paired identical text counts: C1 3/3 for both cells and
pairs; C8 6/6,8/8,8/6 (denominator8 per pair). Same-arm repeat
counts A/A and B/B: C1 3/3 each; C8 8/4,8/8,8/6. Fixed-call
exact; no claim of schedule-invariant text or causal attribution
of concurrent differences. Ordinary HTTP, not a new wire ID
or producer observation qualification. Previous paged baseline
already showed concurrent same-arm text differences. Select scoped
shared exact operators for repeatable real generation gains.
C8 2K/8K now beat retained vLLM on all three observed axes;
other cells and global all-model objective remain open.

Same selected SDK reprofile, exact frozen 1K:256 populations
(256/1728 output), both physical tests/retirement pass:
C1 wave4.757432->3.666988s, first text0.244718->0.234592s,
device union4.209710->3.186512s, dispatches135607->110871.
C8 wave9.630200->7.783717s, last first text1.253018->1.246001s,
device union8.148310->6.318220s, dispatches251623->206317.
Remaining C1 vector_widened1.490732s (head0.624445s,
two M1024 linear projections total0.388819s after first text),
pair_packed0.431788s, normalized_values0.468204s,
cached_log_shift0.181079s. C8 vector_widened2.901143s
(head1.140392s after last first text), pair_packed0.824052s,
cached_log_shift0.341983s, device idle1.465497s. Do not infer
host savings solely from dispatch count. Next investigate exact
singleton value lowering and GDN log-shift, residual native
projection bandwidth, 1K prefill and submission/overlap. Preserve
27B FFN-down and broader geometry/capacity lanes. No new vLLM run.

Evidence on X2: tmp/zg-small-medium-profile-20261211 (five
profile dirs), tmp/zg-08-decode-projections-20261211
(screen.log, candidate/control-ragged.log, candidate/control.log,
candidate-trace, abba.log, compare.log, per-arm JSON and receipts).
L5 candidate and assembled gate in corresponding scratch. All
implemented source changes authored L5; X2 transient build
overlays reversed before serving. No 27B or 2B new arithmetic,
no additional head padding.

## 11 Dec — native compact singleton attention

Selected the existing ordered shared-head native score/probability/PV
lowering for compact KV, native-grouped, four-query shared head tile,
one row and at least128 visible tokens. Score rows1; prefill, paged
cohorts, noncompact, six-query 27B and smaller history paths unchanged.
No new kernel family, scratch, allocation, layout or arithmetic order.
The former two-launch path becomes three launches for selected rows.
Both original 0.8B/2B actual contiguous R128 singleton state/logit
witnesses pass all16 checkpoints each: real nested prefixes
127/1023/2047/8191 and next3 tokens through8194, all domains, full
vocabulary, greedy ID/max bits, withheld decode preserves prior.
This covers 2B contiguous fallback, not a new 2B paged selector.
Existing physical attention operator suite extended at 127/128,
1024/2048 boundaries; original reference, guard/status/fault cases
pass, including selected dispatch boundary. All13 assembled phases
pass. No new model/math eligibility beyond the tested selector.

Actual 0.8B native ordinary HTTP, original frozen Medium prompts,
context18432, 24GiB device/16GiB host, C1 contiguous R128 ABBA,
C8 paged R64/page128 paired guard. Natural EOS/caps unchanged.
52/52 complete,9592 actual output, zero errors/refusals, six clean
lifetimes; exact output text for every matched pair and C1 same-arm
repeat. No new wire-ID or general schedule-invariant claim.

|Cell|Raw A/B tok/s|TTFT A/B s|Post A/B ms|Equal-output B/A pairs|
|---|---|---|---|---|
|C1 1024:256|70.41805/80.6149|0.216360/0.215987|13.078/11.374|1.147953/1.141672|
|C1 2048:256|57.6733/70.318|0.429914/0.427472|14.794/11.635|1.219061/1.219434|
|C1 8192:128|23.8614/32.088|2.212792/2.294930|25.017/13.673|1.339400/1.350157|
|C8 2048:256|208.1699/208.5564|2.374013/2.362098|26.592/26.573|1.001857|

C1 medians of two runs per arm; C8 single guard pair, no meaningful
C8 improvement claimed. Same actual outputs590/471/384 per C1 arm,
1906 per C8 arm. Throughput gains14.5%/21.9%/34.5%, post cost
reductions13.0%/21.4%/45.3%. C1 8K TTFT regression3.7% retained.
C1 dispatches263621->267155,245631->248457,396216->398502;
C8 unchanged223947. Device savings rather than launch reduction.

Fresh optimized vLLM refresh on the same actual prompts, cap,
context, active slots and device budget: all17 complete, zero
errors/refusals, both provider lifetimes clean. Not a new full-grid
campaign. Native candidate C1 B1/B2 normalized against one fresh
vLLM arm each; C8 B1 only. Post = median observed post-first-text
service ms/token, not producer ITL or matched-token arithmetic.

|Cell|vLLM output|vLLM raw tok/s|vLLM TTFT s|vLLM post ms|B/vLLM equal-output ratios|
|---|---:|---:|---:|---:|---|
|C1 1024:256|524|83.329|0.099753|11.524|0.957569/0.957100|
|C1 2048:256|502|63.4606|0.261482|14.312|1.114759/1.114825|
|C1 8192:128|384|22.3839|1.802618|30.995|1.431131/1.435929|
|C8 2048:256|1819|200.0242|2.819180|28.741|1.030070|

Measured smaller output arm anchored; longer arm estimated at same
output. C1 8K both measured at identical output count. C1 TTFT
still loses all three; C1 1K throughput still loses, near generation
parity. C1 2K/8K throughput and generation win; C8 2K all three
axes win in this pair. Native same-variant exact text does not imply
vLLM text identity. Other profiles/models remain open.

Selected post-change ordinary SDK traces: C1 1K input1033/output256,
same frozen population, wave3.666988->3.254677s, device union
3.186512->2.756763s, first text0.234592->0.235709s,
dispatch110871->112401. Prior generic normalized-values wave
0.468204s; new decode native score/probability/direct PV total
~0.055s. No claim of host savings from dispatch count. Remaining
wave vector_widened1.492737s, pair_packed0.433901s,
cached_log_shift0.181192s, RMS0.103317s. New absolute C1 8K trace
input8197/output128, wave4.015620s, first text2.270172s, device
union3.479232s, dispatch133133; after first text score/probability/PV
~0.176s. No previous matching 8K SDK trace for this base.
Cached GDN log-decay currently uses widened software arithmetic;
staged coefficients already have native IEEE finite fast path.
Investigated reuse of that arithmetic, but no GDN implementation or
physical qualification yet. Next prioritize exact GDN and remaining
projection bandwidth/TTFT; retain 27B down and all-model objective.

Evidence X2 tmp/zg-singleton-attention-20261211:
08/2b control/candidate state/logs, operator.log, abba.log,
compare.log, vllm-refresh.log, compare-fresh.log, per-arm JSON,
receipts and reprofile. L5 candidate.patch/assembled-gate.log.
All temporary X2 source overlays reversed; eight serving lifetimes
and physical jobs retired, X2 idle. Intervening 8c6f7763 AGENTS-only
commit preserved, runtime diff identical to all13-gate candidate.
Relevant source/specs and sections of Dec3/6/8/9 historical
handoffs reviewed; complete archival chain still unfinished.
No new push.

## 11 Dec — shared exact cached GDN coefficient arithmetic

Base e972c700. Reuse the already selected finite native IEEE
softplus/add/multiply schedule in cached log-decay via the common
coefficient_log_decay helper; dormant coefficients_decode retains
portable mode. Original standalone-exp A_log domain/implementation,
exceptional software fallback, FP32 log, physically stored F64 shift,
row-local sigmoid and sticky status unchanged. Same two launches,
scratch, source math, admission and completion. No new kernel family.

Existing physical cached_coefficients_match_five_private_stages
passes on actual X2 (16/32/48 heads, widths1/2/4/8, signed-zero,
tail witness and exceptional/overflow/range status). Both original
small models actual R128 contiguous C1 16/16 prior exact witnesses
each, real127/1023/2047/8191 prefixes and next3 decode tokens.
Fresh actual paged C8 R64 original 0.8B/2B context18432/24GiB and
27B context2560/75GiB all32/32 per model, full state/logit/readout
at1024/1984/2001/2002, withheld state preserved. All128 checkpoints
exact. All13 assembled workspace phases pass on unchanged candidate
crate diff 415a2aba6fae719deaa3b1fb2e2c06e089ae1debb166979ce053185a8d105450.

Ordinary native HTTP, frozen Medium prompts and natural EOS,
small models context18432/24GiB/16GiB host. C1 0.8B R128
contiguous, 2B R512 paged; C8 both R64 page128. C1 0.8B and C8
2B ABBA, other small cells one matched pair.

|Cell|Raw A/B tok/s|TTFT A/B s|Post A/B ms|Equal-output B/A|
|---|---|---|---|---|
|0.8B C1 1024:256|80.64165/84.62615|0.215919/0.215958|11.369/10.764|1.047059/1.051756|
|0.8B C1 2048:256|70.07925/73.50595|0.427750/0.427846|11.668/11.022|1.046790/1.051016|
|0.8B C8 1024:256|234.4812/241.5575|1.193833/1.190428|25.758/24.884|1.030179|
|2B C1 1024:256|41.9929/42.7105|0.225244/0.313540|21.827/21.455|1.017089|
|2B C1 2048:256|40.0374/40.6479|0.425604/0.428608|22.189/21.794|1.015248|
|2B C8 1024:256|130.91105/131.35055|1.814828/1.813322|34.966/34.817|1.012659/0.991792|
|2B C8 2048:256|127.56425/128.5502|3.677444/3.692007|34.875/34.428|1.006718/1.008740|

Medians for ABBA; post is observed post-first-text service cost,
not producer ITL. 0.8B C1 +4.9% repeatable, C8 pair+3.0%.
2B singleton pairs +1.7%/+1.5%, 1K TTFT higher in that sample.
2B C8 1K mixed near-neutral, Standard repeatable+0.8%.
Actual outputs per arm 0.8B C1 590/471, C8 1728;
2B C1 358/421, C8 1K1234/1234/1251/1234, 2K1545 all.
Native ordinary text matches all paired/repeated requests except
2B C8 1K B2/A3 and B1/B2 (6/8 each); fixed-call exact, no
schedule-invariant or wire-ID claim. Dispatch counts unchanged
for equal populations: 0.8B 267155/248457/206317; 2B C1
160373/202769; C8 1K143227, B2 149789; 2K161838.

Retained matched vLLM comparisons (no new peer run): latest prior
0.8B C1 1K/2K fresh peer, older C8 1K and 2B numeric grid.
B/peer normalized ratios respectively1.001154/1.007644,
1.166040/1.164624,0.891494; 2B C1 0.992015/1.122771,
C8 1K0.919036/0.894314 and2K1.075277/1.077453.
C1 0.8B 1K near equal-output throughput parity, TTFT still behind.
27B C8 Standard recovery: initial A0/B1 retired cleanly before timed
requests because the adapted harness asserted the small-model tokenizer
manifest against the large model. Corrected only the harness, retaining
the failed logs; model-specific retokenized input counts, prompt hashes,
cap64, context2560 and75GiB device/16GiB host verified. Fresh A4/B5
8/8 per arm, 512 output each, exact ordinary text, dispatch200513 both.
A/B tok/s8.6644/8.6519, TTFT40.972206/41.145959s, post296.929/295.543ms.
Throughput ratio0.998557 (near-neutral); retained matched vLLM8.9994
tok/s, TTFT36.887230s, post427.352ms, B/peer0.961386.
Total native measured132/132 requests,21415 output, all16 lifetimes
retired including the two untimed harness starts; physical GPU idle.
Selected shared arithmetic on repeatable smaller-model gains, neutral
27B. No new vLLM run, no schedule-invariant/wire-ID claim, no broad
all-model parity. Exact tested source and all13 gates retained.
Recovered selected residual SDK profiles at6fe0009f, same
frozen1K:256 populations and original admitted routes:
0.8B C1 256 output, wave3.158629s, first text0.246626s, device
union2.597632s, dispatch112401. Cached log shift0.181192->0.022859s
from preceding same-population trace; previous wave3.254677s,
device union2.756763s. 0.8B C8 1728 output, wave7.505300s,
last first text1.227741s, device union6.016685s, dispatch206317,
cached log shift0.043226s vs earlier0.341983s. 2B C8 1234 output,
wave9.460739s, last first text1.878165s, device union8.443389s,
dispatch143227, cached log shift0.022285s. All three actual
physical tests pass and retire. 0.8B C1 prefill dominated by
0.186405s device activity and0.060221s complement through first
text. Leading stock projection families0.072767s. Next target
wider exact original projection64 region and remaining bandwidth.
Raw traces in tmp/zg-cached-gdn-ieee-20261211/reprofile.
Evidence: tmp/zg-cached-gdn-ieee-20261211 on L5/X2; compare.log,
recovery-27b.log, operator.log and assembled-gate.log. Relevant older
GDN/source/numerical design and decision records read; full older
archival chain incomplete.

## 11 Dec — original 0.8B exact R256 singleton prefill

Base6fe0009f. Prior R256 exact provider projection primitive was
operator-qualified but not selected for0.8B. Permit authenticated
original0.8B R256 contiguous singleton plan, retaining existing
projection reference64 and ordered64 recurrence, original cold
admission/fallback, layouts, math and device owner. Separate
singleton paging eligibility from prefill region support (2B
only, unchanged), all other model/cohort region scopes unchanged.
Existing serving guard context>=8192, active1/cohort0; no new R512
or page selection for0.8B. Actual qualification context18432,
24GiB device/16GiB host; other context/fit cells not freshly tested.

Same executable, explicit R128/R256 and actual original prompt
prefixes127,256,1023,1033,2047,2063,8191,8197; all32 state/
full-vocabulary logit/greedy checkpoints exact including three
next decode steps per prefix and withheld state. Both retire.
Single direct prefill diagnostics (excluding state/logit readback
and continuation, not serving medians):
1033 0.210658->0.168083s,2063 0.419667->0.336107s,
8197 2.183315->1.807230s. Model required4825074356->4870630068B
(+45555712B, ~43.4MiB); host upper15010312988, resident
1503789056, root247136256, state reserve988545024 unchanged.
No additional weight/KV layout or kernel family.

Actual ordinary HTTP balanced ABBA original frozen Medium and
Extended prompts, C1 three distinct serial requests per cell,
R128/R256 actual health and same configured context/budgets.
Additional genuine Long single pair uses original16K corpus,
cap256, same retained peer prompts/input usage. All42 complete,
6968 output, no refusals/errors, all matched native text/output
lengths and same-arm repeats exact. Six clean lifetimes.
No new wire ID or schedule-invariance qualification.

|Cell|TTFT A/B s|Raw tok/s A/B|Post A/B ms|Dispatch A/B|
|---|---|---|---|---|
|1024:256|0.216317/0.174598|84.7541/85.81915|10.757/10.783|267155/259487|
|2048:256|0.427433/0.348605|73.50335/75.88485|11.051/11.036|248457/234129|
|8192:128|2.262691/1.984978|32.932/35.31985|13.034/13.100|398502/338868|
|16384:256|6.444876/5.786865|20.3444/21.7152|17.204/17.208|744601/625765|

First three ABBA medians of two runs/arm; actual590/471/384
output per arm. Long single pair594/594 output. TTFT reductions
19.3/18.4/12.3/10.2%, throughput gains1.3/3.2/7.2/6.7%.
Observed post-first-text service cost essentially unchanged.
Both candidate TTFTs beat both controls for each repeated cell.
Compared to retained matched optimized vLLM (not rerun here):
candidate equal-output ratios1.029876/1.011623,1.202372/1.203721,
1.551151/1.604676,1.631109. Peer TTFT0.099753/0.261482/
1.802618/4.379492s; singleton TTFT still behind across all four.
Peer post-first cost11.524/14.312/30.995/53.406ms. Normalizer
anchors shorter measured output only; unlike-output longer arm
estimated, no cross-provider math equivalence implied.

Selected on repeatable actual TTFT and throughput, including Long
context trend. Exact physical and all13 assembled phases pass.
Post-selection actual SDK traces (same frozen populations) C1
1K input1033/output256 wave3.061743s, first text0.190805s,
device union2.562355s, dispatch109845. Through first text device
union0.150625s, complement0.040179s, previous0.186405/0.060221s.
Two leading stock projection families0.044248s, previously0.072767s.
C1 8K input8197/output128 wave3.582645s, first text1.915800s,
device union3.116477s, dispatch113117. Through first text device
union1.657018s, complement0.258782s; packed QK0.407839s,
temporal PV0.156970s, probability0.099956s and two leading
stock projection families0.348543s. Both tests/retirement pass.
No matching R128 trace at8K on the immediately preceding GDN base.
Next inspect compact packed attention at larger frontiers, shared
projection costs and prefill host gaps; raw reprofile in same scratch.
Raw L5/X2 tmp/zg-08-r256-prefill-20261211, candidate.patch,
r128/r256 state and logs, abba.log, long-pair.log,
compare-long.log, assembled-gate.log. Next residual singleton
prefill/TTFT and projection bandwidth, 2B C8 1K and27B FFN
down remain open. No new push. Relevant exact-reference prefill
history/source inspected; complete older archival reading incomplete.

## 11 Dec — shared exact contiguous packed QK score writer

Runtime base3c15b267; intervening586a04e2 archive migration
docs only, identical crate/script/tool/Nix source. Reuse existing
packed-paged four-score writer for canonical compact contiguous
packed-Q kernels. All independent wave reductions before one
writer branch; 16-byte output alignment and multiple-of-four
pitch required for float4 store. Ragged/misaligned scalar fallback,
masked dot certification, BF16 scale/rounding and sticky status
unchanged. Existing page/widened/unpacked paths and all tiling,
scratch, admission, layouts and completion unchanged.

Run-local exact QK screen on X2 current operator, 8Q/2KV aligned
and misaligned score views, 24Q/4KV aligned, 12 cells each
(1K..16K, actual region-sized batches, offset/ragged rows).
All36 geometry/view cells exact with original score bytes,
guard and masked-overflow/nonfinite status controls. Common
K4 writer gives 8Q/2KV aligned1024 533.826->394.160us,
2048 626.874->465.458,4096 552.121->415.794,
8192 571.250->432.184,16384 575.015->428.554.
At 8197 ragged pitch592.095->469.688; 8197 five-row tail
137.052->132.592. Misaligned and six-head screens also exact.
K2/K8 and larger row tile32 screened; no consistent additional
gain, retain original K4/8-or16-row tiling. Operator timings
not service. Existing complete attention differential passes
with aligned/ragged packed and masked-overflow cases added.
Actual0.8B R25632/32 and2B R12816/16 contiguous exact to
retained witnesses; 27B R12812/12 fresh same-shape original
control/candidate through2045; full state/logits, greedy and
withheld decode exact. 0.8B8197 direct prefill1.807230->1.702007s
(single observations). 27B direct2042 6.650997->6.606626s.
All13 assembled gates pass on exact tested crate patch
0b5b48355cb7d4d1d9b7eb184adbe8f0a5ab2575b96efd4db7c4cc8d381eeb6c.
Initial diagnostic control build type mismatch corrected in
run-local budget argument, no production source change.

Actual0.8B ordinary C1 R256/context18432/24GiB/16GiB host
ABBA all four original Medium/Extended/Long cells. 27B C1
R128/context2560/75GiB/16GiB host one matched pair for each
original cap64 Everyday/Standard. All52/52 measured requests,
8412 actual output, zero errors/refusals, all matched native
text/counts and small-model repeats exact, six clean lifetimes.
Natural EOS unchanged; dispatch counts equal for every pair.
No wire ID or general schedule-invariance claim.

|Cell|TTFT A/B s|Raw tok/s A/B|Post A/B ms|Dispatches both|
|---|---|---|---|---|
|0.8B 1024:256|0.174486/0.171597|86.4939/86.7334|10.740/10.731|259487|
|0.8B 2048:256|0.344821/0.337913|75.9245/76.3579|11.054/11.013|234129|
|0.8B 8192:128|1.949666/1.838417|35.75055/36.9108|13.024/13.004|338868|
|0.8B 16384:256|5.828299/5.390275|21.73925/22.84095|17.216/17.209|625765|
|27B 1024:64|3.276625/3.257486|3.2897/3.2910|256.784/256.958|91174|
|27B 2048:64|6.725377/6.679892|2.7477/2.7538|262.950/262.859|121982|

Small-model medians across two repetitions/arm, actual590/471/
384/594 tokens per arm. Both candidate TTFTs beat both controls
at every cell; reductions1.66/2.00/5.71/7.52%, rate+0.28/
+0.57/+3.25/+5.07%. 27B pairs near-neutral, no repeatable
27B speed claim. Post is median observed post-first-text
service ms/token, not producer ITL. No admission change.
Retained matched vLLM candidate equal-output ratios small
1.031332/1.031940,1.211177/1.209915,1.655525/1.642453,
1.715875/1.715462; 27B0.928821/0.907109. No fresh vLLM.
All four small-model throughput cells ahead; TTFT still behind
at all input lengths. Larger models and all-workload goals open.

Actual selected SDK same frozen 8197-input/128-output population,
R256 contiguous. Wave3.582645->3.498914s, first text
1.915800->1.828747s; device union3.116477->3.015875s,
dispatch113117 unchanged. Through first text device union
1.657018->1.558149s, complement0.258782->0.270598s.
Packed QK876 calls0.407839->0.308120s (-24.45%); temporal
PV0.157195s, probability0.099659s and two leading stock GEMM
families0.348983s now residual. Same output population and
successful ordinary SDK retirement. Next optimize measured
remaining attention/projection/TTFT costs, not more score
writer variants absent a changed physical regime.

Evidence L5/X2 tmp/zg-contiguous-qk-20261211 (screen*.log,
candidate.patch, operator.log, physical model logs/states,
abba.log, compare.log, per-arm JSON, gate and reprofile).
Select shared exact writer on measured longer-context benefit.
No new push. Relevant prior packed attention and direct-page
history/source reviewed, full older archival chain incomplete.

## 11 Dec — wider contiguous temporal PV and exact probability preparation

Base65dc05a2. Original canonical BF16 V: shared direct temporal
load loop uses two or four adjacent dimensions, one query row per
block group, original four independent accumulation stripes and
left fold. Unpack each loaded tile once before shared-head reuse;
separate RN multiply/add, original output BF16 rounding/status
unchanged. Select four dimensions on contiguous complete16-token
temporal layout and batch>=16; smaller/tail and non-temporal
paths retain two dimensions. Packed/paged PV retain their original
lowering. No new state format, scratch, allocation, layout or
admission policy. Shared native probability body unrolls each
complete256-token ordered Vec8 stripe without changing addition
order, preserving first-term initialization; partial tiles retain
original loop. Widened native temporal probability permutation
uses wave-local involutive 4x4 register transpose and contiguous
stores instead of workgroup barrier. Original exp, max, reciprocal,
BF16 rounding, masked zeros and fault checks unchanged. Packed
probability and portable fallback retain existing behavior.

Run-local PV exact operator screen on X2, both shared-head
geometries, nine cells each with actual region-scale multirow
batches at1K..16K and single-query long tails. All18 cells exact
for screened legal variants, including signed zeros, subnormal
inputs and overflow status; guard unchanged. R1D4 isolated
8Q/2KV timings at1024 205.729->162.751us,2048
236.694->176.285,4096 232.154->151.181,8192
196.570->150.441,16384 261.623->230.059. D2 unpack hoist
benefits singleton; wider D8 and R2/R4 variants mixed, no
new multirow PV selection. This is a synthetic operator screen,
not isolated timing of the final assembled template. Complete
attention operator test passes. Actual contiguous0.8B R256
32/32,2B R128 fallback16/16,27B R128 12/12; actual selected
paged C8 R64 all32/32 each original model against retained
fixed-call witnesses. All156 state/readout checkpoints exact,
including withheld-state/continuation checks. All13 assembled
workspace phases passed on source patch
92f7cd0b857aef9e79b0839ebf86922cf4998cfe34a1fb50d491d846f2e348e1.

Actual original BF16 ordinary HTTP,0.8B C1 R256/context18432/
24GiB device/16GiB host ABBA all four real input sizes,
2B C8 R64/page128/context18432 same budgets one pair for
1K and8K;27B C1 R128/context2560/75GiB/16GiB host one
Standard cap64 pair. All82/82 requests,12670 actual outputs,
all matched native text/counts and small-model same-arm repeats
exact; zero errors/refusals and eight clean lifetimes. Natural
EOS/caps and actual dispatch counts unchanged. No new wire-ID
or general schedule-invariant qualification.

|Cell|TTFT A/B s|Raw tok/s A/B|Post A/B ms|Dispatches both|
|---|---|---|---|---|
|0.8B C1 1024:256|0.171968/0.172814|86.67505/87.03705|10.747/10.682|259487|
|0.8B C1 2048:256|0.336803/0.334008|76.34395/76.5032|11.041/11.015|234129|
|0.8B C1 8192:128|1.838580/1.752472|36.9313/37.927|12.990/12.874|338868|
|0.8B C1 16384:256|5.412302/5.142461|22.81815/23.6199|17.211/16.953|625765|
|2B C8 1024:256|1.808199/1.805641|133.0615/133.2333|34.238/34.218|143227|
|2B C8 8192:128|19.673243/19.484589|35.5646/35.8157|59.134/59.134|249974|
|27B C1 2048:64|6.668198/6.634911|2.7559/2.7578|262.752/263.029|121982|

0.8B medians of two repetitions per arm, actual590/471/384/594
tokens per arm. TTFT change +0.49/-0.83/-4.68/-4.99%;
throughput +0.42/+0.21/+2.70/+3.51%. Both candidate arms beat
both controls at8K/16K; 1K minor TTFT trade-off retained.
2B 8K pair -0.96% TTFT/+0.71% rate,1K near-neutral;
27B guard neutral. Post is observed median post-first-text
service ms/token, not producer ITL. Admission unchanged.
Retained matched vLLM candidate equal-output ratios small C1
1.035157/1.035281,1.213230/1.212469,1.696782/1.691993,
1.778865/1.769491;2B C8 0.920643/1.210385;27B C1 0.908426.
No fresh vLLM. Existing remaining TTFT and model/grid gaps open.

Actual selected SDK same frozen8197-input/128-output population,
R256 contiguous. Wave3.498914->3.539020s, first text
1.828747->1.837139s; device union3.015875->2.939338s,
dispatch113117 unchanged. Through first text device union
1.558149->1.492396s, complement0.270598->0.344743s.
Temporal PV876 calls0.157195->0.115944s (-26.24%); probability
876 calls0.099659->0.068949s (-30.82%). Packed QK0.308120->
0.307249s; two leading stock GEMM families0.350421s remain.
Single instrumented observation has more host/device gap and
slightly higher elapsed despite lower device time; serving ABBA
establishes real uninstrumented improvement. No isolated
serving attribution between the two combined changes.
Same output population and clean SDK retirement.
Both selected8K C1 serving TTFTs1.742217/1.762726s beat
retained matched vLLM1.802618s; throughput and observed
post-first-text cost also win. 1K/2K/16K C1 TTFT gaps remain.
2B C8 8K retained comparator wins on all three observed axes;
2B C8 1K throughput still behind. Not a fresh comparator
campaign or an all-grid parity claim.

Evidence tmp/zg-temporal-pv-20261211 on L5/X2: screen.hip,
screen.py, four/six.log, candidate.patch, operator.log,
actual model witness/state logs, abba.log, compare.log,
per-arm JSON/receipts, assembled-gate.log, reprofile.
Select shared exact PV/probability candidate on repeatable
long-context benefit. Do not infer isolated contribution of
each combined change from serving. No new push. Relevant
packed attention/direct page history and actual sources read;
full older archival chain incomplete.

## 11 Dec — original 0.8B exact R512 contiguous prefill

Base513d50ec. Actual stock BF16 prefill attribution identifies
original six stock-backed projection shapes. Re-screen same
authenticated rocBLAS closure/weights/pitches with two finite
BF16 inputs (including signed zeros) against original 64-row
partition; five alternating event repeats of four operations,
current selected256 products compared to whole256/512/1024.
All18 shape/width cells have exact alternatives. 256 choices
already near-optimal; prior isolated outlier not reproduced.
At512 current two common IDs -1162084922 (linear) and
-1162084925 (cyclic) retain exact reference order for all six.

|M x K|Two R256 us|One R512 us (common ID)|
|---|---:|---:|
|1024x2048|84.535|58.879|
|1024x3584|150.844|105.777|
|2048x1024|63.518|67.598|
|3584x1024|120.497|98.058|
|4096x1024|119.457|122.947|
|6144x1024|209.544|169.976|

Four beneficial, two isolated losses. Do not add per-shape
solution tuning; R1024 screen only, not model-qualified or
selected. Extend original0.8B explicit source R512 capacity
and existing exact-reference64 solution scope; no change to
27B or2B selection. Only the same singleton context>=8192,
active1/cohort0 candidate ordering/fallback; R512 contiguous
allowed for0.8B,2B R512 remains independently paged, neither
0.8B singleton page eligibility nor C8 widened. Original
ordered64 recurrence and cold prepared owner; no new kernel
family or arithmetic schedule. Unlisted widths retain existing
64 partition and all smaller plans remain cold fallbacks.

Actual same executable R256/R512 physical original0.8B,
context18432/24GiB device/16GiB host; 11 real nested prompt
frontiers127,256,511,512,529,1023,1033,2047,2063,8191,8197,
each full state/vocabulary logits/greedy plus next3 decode
states, withheld preservation. All44/44 exact, both retire.
Initial 513 terminal prefix diagnostic refused existing
cached-single-row prefill contract; corrected to529, no
production change. Direct prefill observations (not warmed
serving medians) 1033 0.164706->0.156372s,2063
0.325942->0.310139s,8197 1.629690->1.574250s. Tail511
0.094348->0.112279s,1023 0.171942->0.184919s,
2047 0.327238->0.334615s. Conservative unlisted-tail
partition remains material; no isolated causal service
attribution. Required model4870630068->4961741492B
(+91111424B,86.9MiB); host upper15010312988, resident
weights1503789056, root247136256, state reserve988545024
all unchanged. No new device/host allowance.

Actual ordinary HTTP balanced ABBA C1 frozen Medium/Extended/
Long original prompts, three distinct serial prompts per cell,
same actual inputs, caps, configured admission and natural
EOS. All48/48 complete,8156 output, zero refusals/errors,
all matched and repeated native text/counts exact, four
clean lifetimes. No new wire-ID or cross-schedule claim.

|Cell|TTFT A/B s|Raw tok/s A/B|Post A/B ms|Dispatch A/B|
|---|---|---|---|---|
|1024:256|0.172271/0.162247|86.76275/87.26665|10.717/10.691|259487/257147|
|2048:256|0.334986/0.341700|76.3696/76.524|11.024/11.007|234129/230553|
|8192:128|1.746476/1.684662|38.02105/38.69485|12.874/12.863|338868/320862|
|16384:256|5.142821/5.001266|23.6267/23.9085|16.973/17.076|625765/590023|

Two repetitions per arm, actual590/471/384/594 outputs
per arm. Both B beat both A on1K/8K/16K TTFT; changes
-5.82/+2.00/-3.54/-2.75%, rate+0.58/+0.20/+1.77/+1.19%.
2K TTFT loss6.7ms retained; Long post-first-text proxy
slightly higher. Select scoped repeatable larger-context
benefit, next recover partial-region and narrow projection
losses. No additional context/fit qualification claimed.
Retained vLLM ratios for B1/B2 equal-output throughput:
1.038779/1.038147,1.213025/1.213333,1.735832/1.721550,
1.795623/1.796089. Peer TTFT0.099753/0.261482/
1.802618/4.379492s; peer observed post-first-text service
cost11.524/14.312/30.995/53.406ms. No fresh vLLM.
8K wins all three observed axes, other C1 TTFT gaps open.

Actual selected SDK same8197-input/128-output, R512
contiguous. Wave3.539020->3.339356s, first text
1.837139->1.682506s, device union2.939338->2.895908s,
dispatch113117->106931. Through first text device
union1.492396->1.452416s, complement0.344743->0.230090s.
All stock BF16 BBS TN device time0.359256->0.287635s,
4554->3882 calls. Two leading families0.350421->0.243091s,
but narrow512x1024 fallback1536 calls0.035683s now
material; don't misreport leading-family reduction as total.
Packed QK0.307249->0.321497s, temporal PV0.115944->
0.121124s, probability0.068949->0.072253s, convolution
0.029632->0.046668s. This trace is one actual observation,
not proof of stable per-kernel speedups. Matched uninstrumented
ABBA establishes service improvement. Both actual SDK tests
and owners retired; all13 assembled phases passed on source
patch829ffe7f112f9c6eab0241b59f0db4b88dbfcab619fbfd79e8fbc1835fa91867.

Evidence L5/X2 tmp/zg-08-wide-projection-20261211:
screen.log, candidate.patch, r256/r512 logs and states,
retained failed tail diagnostic, abba.log, compare.log,
per-arm JSON/receipts, gate and reprofile. Select R512 for
original0.8B on qualified envelope; no fresh2B/27B change
or full-grid claim. Next exact projection tail decomposition
and narrow512x1024 at wider region, residual QK and projection
bandwidth; larger-model lanes remain open. Relevant prior
exact-reference64 history/source read; full older archival
chain incomplete. No new push.

## 11 Dec — exact R512 terminal and narrow projection recovery

Runtime base66768f3a; intervening2c0f53ad planning-only prefix
reuse/retention roadmap preserved, identical runtime source.
Reuse existing authenticated reference64 rocBLAS IDs
-1162084922 (linear) and -1162084925 (cyclic) over65..512
for the original six small-model pitched weight shapes. Same
K16 arithmetic, logical output tile, original BF16 rounding
and provider closure; larger original27B shape bounds retain
65..128 or256, existing2B solution range unchanged. Extend
existing cached linear K128 native512x1024 through512 rows
only under Reference64 (old <=384 stock selection unchanged).
No new kernel family, shape-specific tuning table, scratch,
layout, owner or admission policy. Existing exact fallback
retained outside qualified shapes/order. Focused extent/scope
test extends original shared provider regression.

Actual authenticated original BF16 weights, two independent
finite activation patterns including signed zero, against
original64+tail stock partition.20 widths each of six shapes
(129,160,191,192,255,256,257,320,383,384,385,449,488,492,
498,500,506,510,511,512): all120 cells exact. These are
representative range boundaries/real tails, not exhaustive
all-width enumeration; same inspected provider traversal.
Five alternating event repetitions of four operators.

|Weight M x K|N511 tiled64 us|Exact region us|
|---|---:|---:|
|1024x2048|325.511|62.668|
|1024x3584|600.543|105.637|
|2048x1024|193.135|72.788|
|3584x1024|286.912|96.397|
|4096x1024|290.962|121.497|
|6144x1024|586.534|155.186|

Original512x1024,pitch1088, native cached linear K128 screen
at12 widths385,400,448,480,488,492,498,500,506,510,511,512:
all exact to original64 stock partition, two input patterns,
sticky finite status unchanged. N512 isolated stock184.395us
to native30.669us. Do not extrapolate operator timing to
serving or change stock whole-product eligibility.

Actual identical retained R512 witness, original0.8B/context18432/
24GiB device/16GiB host, eleven real prefix frontiers127,256,511,
512,529,1023,1033,2047,2063,8191,8197 and three following decode
steps each: all44 state/readout checkpoints exact including
withheld-state preservation. Original full vocabulary logits and
all committed domain hashes match; retirement passes. Direct
single observations (not serving medians):511 .112279->.068879s,
1023 .184919->.139948s,2047 .334615->.285932s,8197
1.574250->1.537879s. Same model required4961741492B,
host15010312988B, resident1503789056B, root247136256B and
state reserve988545024B. All13 assembled quality gates pass
on unchanged crate patch233a4aef0da5afab98b038fe51de4b3dfcfeb15f4e81e86d8aad78c650daf826.

Actual ordinary HTTP C1 original frozen prompts and natural EOS,
same selected R512/context18432/device24GiB/host16GiB. All
48 native requests complete,8156 actual outputs, zero errors/
refusals, all matched and same-arm repeat text/counts exact.
Four clean native lifetimes. Two repetitions per arm,3 distinct
serial requests per cell.

|Workload|TTFT A/B s|Raw tok/s A/B|Post A/B ms|Forward dispatches A/B|
|---|---|---|---|---|
|1024:256|0.162626/0.158012|87.1690/87.48555|10.6917/10.6915|257147/256571|
|2048:256|0.342063/0.308117|76.42475/77.901|11.0175/11.0055|230553/227469|
|8192:128|1.675263/1.640501|38.87895/39.30575|12.8154/12.8640|320862/315288|
|16384:256|4.971075/4.908262|24.01885/24.26885|17.0661/17.0468|590023/578875|

Both candidate TTFTs beat both controls at every cell; median
TTFT -2.84/-9.92/-2.08/-1.26%, rate+0.36/+1.93/+1.10/+1.04%.
Recovers prior R512 Standard tail regression. Post-first-text
cost essentially stable;8K +0.38% retained, not a pure producer
ITL measurement. No new capacity, dispatch accounting or memory.

Fresh optimized vLLM0.33.0 same original C1 four cells, same
actual prompts/input usage/caps/context/device budget, one arm,
12/12 complete,2035 actual output, clean lifecycle. Native
actual outputs per arm590/471/384/594 vs vLLM524/502/384/625.
No cross-provider output or arithmetic equivalence implied.
Equal-output normalization anchors smaller observed output,
estimates longer arm using observed service intervals.

|Workload|vLLM TTFT s|vLLM raw tok/s|vLLM post ms|Native candidate normalized ratios B1/B2|
|---|---:|---:|---:|---|
|1024:256|0.098308|85.3313|11.2427|1.015969/1.017733|
|2048:256|0.260552|64.1992|14.0543|1.220800/1.220919|
|8192:128|1.802209|22.4746|30.8006|1.749976/1.747818|
|16384:256|4.324974|13.5551|53.4841|1.818820/1.813724|

8K both sides384 tokens, actual measured rates, native wins
TTFT/throughput/post-first-text cost. Other three still lose
TTFT despite normalized throughput and generation-cost wins.
Total60 measured requests/10191 outputs across native and
fresh peer, all five provider lifetimes clean.

Actual selected SDK same8197-input/128-output, R512:
wave3.339356->3.288903s, first text1.682506->1.635870s,
device union2.895908->2.863531s, dispatch106931->105395.
Through first text device union1.452416->1.420714s and
complement0.230090->0.215157s. Stock BF16 BBS TN
3882->2346 calls,0.287635->0.252356s. The1536 narrow
stock fallback calls (0.035683s) absent. Packed QK
0.321497->0.322309s, temporal PV0.121124->0.121318s,
probability0.072253->0.072222s; these remain major residuals.
Single matched-population physical trace, not a separate
serving attribution proof. SDK retirement and X2 clean idle.

Select exact tail/native scope; no change to model/page/fit
eligibility, no fresh2B/27B measurements here, all-grid
objective remains open. Raw L5/X2 scratch
tmp/zg-08-tail-projections-20261211 (tails.log,screen.log,
candidate.patch,witness-attempt.log,r512.state,abba.log,
compare.log,vllm-refresh.log,compare-fresh.log,per-arm
JSON/receipts,reprofile,assembled-gate.log). Next prioritize
remaining measured 2B C8 1K and27B C8 Standard deficits
and exact packed-QK/host gaps; retain 0.8B singleton TTFT
and larger-capacity work. Relevant earlier exact-reference
and native projection history inspected; full older archival
chain incomplete. No new push.

## 11 Dec — native HIP 80K/16K capacity

Accepted host policy8cc88102 and native explicit host config
fa84793c, both all13 workspace phases pass. X2 atfa84793c;
L5 subsequently received unrelated docs-only d75eedd6
(.gitignore/AGENTS.md), same accepted crate source.
Selected native HIP V2 extent81920, transport81920/16384;
original non-native source/legacy/one-shot bounds retained.
Ordinary text generation16K independent of detailed observations512.
Explicit finite --response-mib/serve.response_mib1..16 default1
uses original connection output-byte admission; body/store quotas
unchanged. Replay metadata baseline independent of observation
cap; original per-request presentation/tokenizer charges retained.
Actual2B R64/context81920/24GiB device/20GiB test host:
real natural77824 input, contiguous/page128 paged both admitted,
host20471898908/17522819868B, model10273573556/10273583796B,
root1027276800B/reserve4109107200B. All42 actual domains exact at
65536/77824/77825, full terminal/following logits exact, withheld
unchanged. Actual304.43s physical test pass, both owners retired.
Same native arithmetic storage comparison, not independent Torch
oracle. Original source-binding/optional HIP profile bounds pass,
original presenter stream/nonstream16384 length terminal and
observation512 limit, full serving phase including CLI/lifecycle/
comparator pass. Actual2B C1 61440:16384 complete native:
context81920/24GiB device/20GiB host, R512/page128,
61441 input/5446 actual output, natural stop, full cap16384.
TTFT55.618992s, latency285.577083s, rate19.0697tok/s,
post-first42.232891ms/token; native2527810 forward dispatches,
no refusals/errors, actual model10457473716B/host17522819868B.
Wire allowance16MiB, lifetime1400s, text-only, oversized detailed
observation probe400 before generation. Clean owned retirement.
This qualifies real generation beyond1024 and the actual long
HTTP stream, not all16384 physical output tokens or full retained
background replay. Actual chunk mean intervals by generation quarter
41.278/41.874/42.627/43.120ms (delivery, not physical ITL).
Recovered vLLM arm completed5687 output natural stop, identical
actual61441 input/prompt/cap/context/device configuration.
TTFT36.985218s, latency1139.934985s, raw4.9889tok/s,
post-first193.976392ms. Equal-total5446: native measured
19.0697tok/s /285.583498s offered window; vLLM estimated
4.981747tok/s /1093.190702s, TTFT unchanged. Native3.8279x rate,
TTFT+50.38%. One matched pair, not repeated measurement.
Both lifecycle receipts accepted/clean exit0. Combined587/611
attempts,60 paired cells/293 matched pairs,41 clean lifetimes.
All13 assembled phases pass (original11, recovered portable-release/
tooling on identical source after outer build deadline). Other model/
cohort fit and independent high-position numerical oracle remain open.
Exact qualified crate patch SHA256
4c8fdc3ce3b0792fed62f4f750995ee1bf7573b86a472326e76fd36a582948c6,
tmp/zg-extended-output-20261211/selected-candidate.patch.
Exact CLI built and native/vLLM full-cap pair complete; preserve
both actual lengths, no cap substitution. Do not repeat completed state/serving cases
merely for closeout. Retained replay remains separately byte-limited.
Next performance work: actual0.8B C8 8192:128 attribution (ordinary
SDK text, same shared corpus/shape), then independently qualify
R64 paged storage rather than tie to wider singleton projection.
Long-generation presentation re-decodes every accumulated prefix;
run-local original-tokenizer screen0.021ms at128 IDs,0.955ms at5446,
2.942ms at16384 (Python binding, not runtime timing). Investigate
only against measured host/device costs; no claim of causation.
Accepted a4f31139 synchronized both hosts; both measured owners
retired. No new weights, OS config or push.

## 11 Dec — explicit native HIP host allowance

Original-source native ROCm serving accepts explicit --host-mib
and typed serve.host_mib, carried by HipSourceBudget::with_host_bytes.
Default16GiB, explicit min16GiB, finite configured cap; CLI validates
native HIP route before transfer. Actual source loader validates a
larger cap against observed OS/cgroup ceiling and original process
HOST arbiter; existing cold physical fit/lease checks remain.
No global default increase, no live cap resize or alternate domain.
Captured CUDA and non-native source overrides remain refused.
Actual X2 0.8B C1 61440:1024 with --host-mib20480, context65536,
24GiB device, R128 contiguous: host19062010652B/model7164447412B.
61433 actual input,1024/1024 output, both length terminal; native/vLLM
TTFT63.471362/33.147306s, raw4.1919/4.7811tok/s, post-first
176.738880/176.956527ms, latency244.275236/214.173833s.
Both measured, no normalization, native1136266 dispatches/no refusals.
One pair, no repeatability; native generation near parity, input-side
cost remains1.915x vLLM. Both owned server receipts clean.
Physical tested exact original explicit-host.patch and accepted
host-envelope runtime; rustfmt-only changes on L5. All13 assembled
workspace phases pass. Combined585/609 completions,59 paired cells/292 pairs,
39 clean server lifetimes. Next actual80K/16K capacity qualification
is a separate candidate; old 64K/1024/512 limits remain selected
until actual validation. See tmp/zg-host-config-20261211.

## 11 Dec — caller-owned HIP host envelope

Accepted64K checkpoint325ebe0b on L5/X2, full13 phases pass.
User-authorized20GiB process-local contiguous reference exposed
fixed16GiB native compiler host-domain equality. Selected
resident HIP text uses the actual already registered finite
source HOST allowance (minimum16GiB), checks canonical process-
shared arbiter/key, retains it on Context and matches detached
compiler leases and reusable-context allowance. Captured
qualification/shared profiles retain original limits. No CLI
default/host OS config/physical backing or source identity bypass.
Actual2B R64/context65536/page128/24GiB/20GiB test: contiguous
host upper19062612764B, paged16703357724B; both admit. Real
61445 input, same complete42 state domains at32768/61445/61446,
full terminal/following logits exact, withheld state unchanged.
Actual217.76s test passes; both model owners shut down, X2 idle.
Original16GiB serving pair remains accepted below. All13 assembled
workspace phases pass. Exact
selected crate patch SHA25640e730d8ece114475b7a7a34495e3a73db62062bdb2e8eb3211e369cec28a57c
qualified before commit. Run-local tmp/zg-context64-20261211/host-selected.patch,
host-storage.log, host-gate.log, record.md. No push. Independent
Torch high-position operator oracle still distinct; no universal
other-model/cohort fit claim. Next expose explicit original-source host admission, then
other model/width fit and61440:16384 extent/output capacity.
Do not rerun completed serving or storage tests for checkpointing.

## 11 Dec — native HIP context64K

Accepted source/resident65536 only native HIP V2, transport65536
distinct from actual fit, one-shot/other profiles/CUDA32K unchanged.
Original1024 text output/512 detailed observations retained.
Contiguous64K under16GiB refused host18860204828B vs17179869184B.
Corrected paged host initialization bound:3x actual vector planes
plus unchanged4x full-root snapshot and all other resource charges.
Actual32K/64K R64 page128 same source/prefix,24GiB device/16GiB host:
host upper15064433436/16703357724B, model7832492724/9459886772B.
All42 actual state domains exact at32768; expanded prefill32785
and decode32786, withheld state unchanged, repeated full logits
exact, actual105.96s pass. Capacity/continuation differential, not
an independent complete arithmetic oracle above32K.
Actual2B C1 Extended61440:1024 at65536/24GiB/16GiB, R512 page128:
61433 actual input,1024/1024 output; TTFT56.284126/37.112138s,
raw10.4004/4.4655tok/s, post-first41.218553/187.875901ms,
latency98.450706/229.309185s. Both measured, no normalization.
Native model9643776692B host16703357724B, zero refusals,826650
dispatches. Both lifetimes retired; one actual pair, not repeatability.
Full assembled13 phases pass; production bytes unchanged from
physical candidate. Restore original passed optional state witness
for this checkpoint; separate20GiB contiguous comparison found
fixed native host-domain constraint, not numerical failure.
User-authorized host-envelope generalization is a separate
candidate, not included in this checkpoint. Other model/width
fit, high-position independent numerical reference and16K output
remain open. Combined583/607 requests,58 paired cells/291 pairs,
37 clean server retirements. Evidence tmp/zg-context64-20261211.
No host default or model acquisition change, no push.

## 11 Dec — independent text output capacity1024

X2-11 shared serving CLI/router output cap1024, independent detailed
observation cap512 (early explicit refusal, no truncated traces).
Original configured context32768, source math and prior small-request
conservative charges unchanged. Background replay event slots sized
to actual request cap+8, old byte budgets and additional owner
metadata pricing. Physical original BF16 small models both admitted
at context32768/24GiB/C1, actual30714 input, cap1024, natural EOS.
2B R512 page128: output948/881, TTFT16.845929/12.517627s,
normalized19.713107*/8.4569tok/s, post-first31.635/104.155ms.
0.8B R128 contiguous: output825/848, TTFT18.509196/10.772748s,
normalized8.7125/9.412589*, post-first92.451/93.294ms.
One matched request per model, both native HTTP observations above512
refuse400 before inference, ordinary text-only all4 complete.
No new inference optimization; old wire/storage byte limits remain.
Focused generation/serving regression pass; all13 workspace phases
passed across the original and recovered run. Corrected stale optional
HIP profile test now passes at1024/1025; runtime bytes unchanged.
Recovered both historical27B C8 cap64 vLLM peers; actual512/512
output in each, 1024:64 TTFT29.774/17.774s rate10.2825/14.0526,
2048:64 TTFT79.150/36.887s rate5.0782/8.9994. Combined campaign
581/605 completed,57 paired cells/290 pairs,35 clean retirements.
C8 new cap,64K context and16K sustained outputs not yet qualified.
[Detailed results](ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md#independent-text-generation-capacity-and-30k1k-qualification).

## 11 Dec — all-model target and bounded response lifetime

User objective: beat optimized vLLM per original0.8B/2B/27B
model on every13 profiles, C1/C8 then admitted wider/regimes.
Do not average away losses; temporary scoped trade-offs remain
open. [Plan](../plans/model-execution/TODO.md#8-dec--host-prioritized-performance-revisit-queue).
X2-11 finite configured response lifetime (default180s, max3600s)
through serving/SDK/CLI/typed settings. One absolute deadline
retained by original semantic/embedding/foreground/background/
realtime response paths; no change to inference or admission,
speech/transport progress limits. Isolated serving phase and new
cold bounds + receipt cancellation regressions pass.
Explicit540s X2 physical release candidate recovered both prior
native deadline cells, all16 complete, no refusals. Original
matched retained vLLM arms, exact prompt/inputs/caps/fit, normalized
one longer arm only. 0.8B C8 16384:256 R64 contiguous:
TTFT340.057/37.466s, normalized5.0863/31.4892*tok/s,
post-first129.020/156.931ms. 2B C8 30720:512 R64 paged:
TTFT143.730/117.849s, normalized19.9762*/18.2731tok/s,
post-first89.877/269.913ms. No inference speedup claimed.
All owned X2 jobs retired; all13 assembled workspace phases passed.
Next: finite longer output/observation/ingress/context eligibility;
actual0.8B prefill profile and independently admitted R64 paging
screen;27B,2B residual costs. See [numeric recovery](ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md#all-model-target-and-response-lifetime-recovery).

## 11 Dec — numeric workload families and equal-output baseline

[Current numeric/crossed baseline](ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md)
at unchanged runtime9de02c4e; tooling7bccce41/1997e925.
Thirteen profiles: Short32:8/128:128; Medium1024/2048/8192
x128/256; Long16384:256/30720:512/30720:1024; Extended
61440:1024/61440:16384. Medium byte-identical cap pairs and
nested excerpts across input sizes, actual8-request corpus.
New1K/2K populations explicitly versioned, old bytes/results
retained; 8K/256 reused only on matching actual hashes and counts.
All24 paired Medium cells on0.8B/2B C1/C8 complete;132 matched
request pairs,220 fresh completions and44 reused completions.
Equal-output estimates preserve one actual arm and actual TTFT,
contract longer post-first intervals only, serial/single-wave
windows with actual dispatch overhead. Raw measures and length
guard retained; no estimate on incomplete cells.
2B C8 normalized1024:128 near parity,1024:256 -10.6% rate,
2K/8K both caps native ahead; 0.8B C8 8192:128 equal1024 output
but TTFT82.187/19.037s, rate11.378/39.541. Different model/
geometry attribution required. Native 180s response deadline
actually blocks0.8B C8 16384:256 (0/8) and2B C8 30720:512
(1/8), despite admission. X2-11 owns finite configured lifetime,
priced longer generation/observations and source-valid capacity;
no new runtime optimization. Actual total545/569 completed,
51 complete paired cells/256 matched request pairs including
historical families; all28 lifecycle receipts clean. 27B C8
two reduced-cap Medium comparators unrun; new full-cap27B
Medium unmeasured. Prior baseline below is historical.

## 11 Dec — refreshed real-workload vLLM comparison and Long32

[New matched baseline](ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md)
uses accepted runtime9de02c4e and optimized vLLM0.33.0 on X2.
Canonical full output caps (8/128/128/256/256/256), unlike prior
64-output 8K/16K rapid diagnostic. All six2B C1/C8 and0.8B C1
profiles measured; retain output-length guard and incomplete
cells from actual campaign. New benchmark tooling ce71676d
adds Long32 (30720/512,32768 context) and Long64 (61440/1024,
65536 context) with actual original tokenizer counts and existing
six-profile prompt hashes unchanged. First genuine2B C1 Long32
actual30714 input,507/512 output, TTFT16.886612/12.541946s,
rate15.4113/7.8447tok/s, latency32.892317/65.264653s, both
retire. Length guard passes; one measured pair, not repeatability.
Long64 corpus prepared, native forward/router/attention/layout
and output-observation caps require X2-11 qualification.
Actual209/218 complete,88 matched request pairs, all11 servers retired;
0.8B C8 and27B Standard comparator incomplete, longer/27B C8
not refreshed. Complete outstanding baseline before selecting more
optimizations. No runtime change or new physical numerical claim.

## 11 Dec — aligned packed-paged QK score stores

Control418f49f7. On the existing packed four-key wave, use one
128-bit store for four consecutive independently rounded scores
only when pitch is a multiple of four and the output view is
16-byte aligned. Share the causal test for wholly visible tiles;
retain per-score masked-dot certification, reduction order, BF16
scale/rounding, sticky faults and scalar fallback for ragged pitch,
misaligned views and other kernel geometry. No new model-specific
kernel, launch, scratch, admission or state/publication contract.
20 integrated operator cases exact (8Q/2KV,24Q/4KV, ragged and
misaligned), both fault controls pass. Aligned16K operator
450.383->405.344us (-10.00%). Static geometry/fixed-row and
key/unroll/scale alternatives not selected; retain run-local screens.

Actual clean ABBA2B BF16 C8/R64/page128/context18432,24GiB,
six real profiles, cap64 except Micro8. All192 requests complete,
same work, all four graceful retirements. TTFT changes
+.626/+.570/-.075/+.518/-1.353/-2.423%; throughput
-.552/-1.217/-.118/-.310/+1.348/+2.299% in Micro/Short/Everyday/
Standard/Extended/Long order. Both candidate arms beat both
controls at8K/16K; modest Short trade-off and near-flat middle
profiles. All80 paired IDs/text through8K exact, Long6/8+8/8;
unchanged A/A6/8, B/B4/8. Real full-state/readout48/48 exact
through16018, both ordered Long SDK histories760/760 and16/16
outputs exact; reversal changes the same five lanes in both arms.
No claim that untraced HTTP variation is fully explained.
All13 final assembled workspace phases passed; selected. X2-07/08/09 remain active.
[Detailed results](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-aligned-packed-paged-qk-score-stores-11-dec).

## 10 Dec — retain already-priced packed GDN scratch

Control426cf95f. Actual2B C8 R64/page128/context18432,
24GiB/16GiB, allocation split probe Long339 laps mandatory
.246102s, optional GDN reserve/check1.057417s (81.1%).
Reuse one full81986048B original scratch lease after successful
original physical reservation, only when complete configured
roots, conservative mandatory width extensions, full arena
and feedback packets fit after other optional storage. No new
cold allocation, inventory upper or root/host bound. Exact active
subviews, same tile selection with already charged arena added
back only to availability, original flight pins/alias/fault/
completion; no escaped output reuse or general geometry cache.
Actual clean ABBA real1K/2K/8K/16K cap64 all128 complete;
TTFT-.200/+.475/-.991/-1.428%, rate+.089/-.189/+1.048/+1.470%.
Both B beat both A at8K/16K; small Standard cost/overlap.
Same widths/dispatches/outputs,57/64 matched IDs (48/48 through
8K, Long6/8+3/8; unchanged A/A4/8). All48 state/readout
digests and760/760 ordered calls/16/16 outputs exact to accepted
426cf95f, same five lanes change on reversed arrival.
Normal/reverse339-lap traces reuse260/261 and261/261 GDN
requests, optional reserve.000661/.000574s, same active
extents and actual kernel counts per order. Boundary5.138/
5.126s, gaps7.984/8.067s; prior normal5.716/8.543s.
Separate observations, some shifted actor time, not all
reservation elapsed is recoverable. Tight14256MiB Standard
actual8 complete/512 outputs/91501 dispatches, no retained
arena; four-member tiles remain available. All original
retirements and all13 assembled workspace phases pass.
Selected. Next private candidate preparation and remaining
boundary/attention work, not generalized scratch caching.
[Details](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-retain-the-already-priced-packed-gdn-arena-10-dec).

## 10 Dec — compact resident/device ledger indexing

Control0a08902a. Original2B C8 R64/page128/context18432,
24GiB/16GiB, clean ABBA real1K/2K/8K/16K cap64. Sorted
contiguous access positions preserve original retained caller
order; owned canonical event vector avoids repeated tree
uniqueness maps. Standard HashMap live identity lookup in
resident/core ledger, one resolved lease for alias validation,
sole-view fence checked, overlapping selected/inflight aliases
unchanged. Original namespace/service/generation/init/owner,
all-or-nothing admission, pin/Ready/fault and publication
contracts unchanged. Cold model close compacts identity maps
after original zero-bytes/no-events check; serving binary
predates that cold-only refinement, final physical source
qualified including retirement. No device allocation/math change.
TTFT-.023/-.718/-1.357/-1.376%, rate+.801/+.982/+1.580/+1.643%
(117.092→118.030,93.110→94.025,22.300→22.653,8.527→8.667tok/s).
Both B rates beat both A all cells, same width/dispatch/output.
All128 complete,55/64 cross-arm exact (48/48 through8K, Long
4/8+3/8; unchanged Long A/A5/8 and B/B4/8). Actual final
candidate48/48 complete state/readout/next-decode digests
exact,760/760 normal/reverse ordered calls and16/16 output
sequences exact to retained accepted witness. Same five lanes
change with reversal; X2-09 remains open, no forensic claim.
Profile normal/reverse339 actual cohort laps, same forward and
corresponding physical kernel records. Boundary5.716/5.308s,
gaps8.543/8.389s vs prior normal6.387/9.221s; separate
trace observations. Index.00595/.00702s, ledger.5686/.6781s
(prior normal.2175/1.1316s). Residual allocation1.388/1.055s,
physical union.393/.449s. Next localize actual transient
allocator/check/retirement, price reusable workspace under full
configured root reserve and current optional GDN fit. Existing
workspace geometry/run owner; independent escaped outputs,
no changed staging count or early reuse. All X2 retired.
All13 assembled workspace phases passed (initial deadline after9;
remaining4 recovered on unchanged source). Selected.
[Details](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-compact-canonical-resident-and-device-ledger-indexing-10-dec).

## 10 Dec — borrowed state access reuse / canonical access list

Control fa45f8cf (verified pushed upstream). Original2B C8 R64/page128/
context18432,24GiB/16GiB, clean ABBA real1K/2K/8K/16K cap64.
Borrow exact candidate binding slices, collect validated original
lease/access pairs once, prove physical union using borrowed iterators,
reuse original read/write list for submission and armed-flight checks.
Common stable access sort/dedup retains first owner, exact duplicate
identity and Write dominance. Original ledger, admission, native
capability, state init, completion/fault and math unchanged. No new
cache or allocation extent. TTFT-.823/-.491/-.391/-.242%, rate
+.426/+.538/+.311/+.385%; small average positives, overlapping
samples in some cells, both Long B rates beat both A. All128 complete,
58/64 cross-arm outputs exact (48/48 through8K; Long6/8+4/8).
Long unchanged controls3/8 and candidates6/8 match each other.
Actual candidate48 complete state/readout digests exact to retained
fa45f8cf oracle; normal/reverse replay all760 ordered calls and16/16
outputs exact, same five lanes change with order. Baseline sensitivity
remains X2-09; no forensic claim for untraced HTTP histories.
Original lifecycle checks pass. Two profiled339-lap waves:
boundary6.387/6.366s, gaps9.221/9.372s (prior normal7.059/9.980s);
same397642 forward dispatches, actual kernel records differ in
diagnostic traces. Access construction .214/.258s versus prior .564s.
Residual workspace1.286/.959s allocations, .501/.568s union,
.306/.306s call/state validation; submit ledger1.132/1.554s,
index.218/.269s. Separate observations, not strict matched timing.
Next optimize actual allocation/retirement and ledger admission,
reuse canonical indices while preserving backing and completion proof.
All13 final assembled workspace phases passed. All X2 owners retired.
[Details](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-reuse-borrowed-state-accesses-throughout-hip-cohort-preparation-10-dec).

## 10 Dec — borrowed validated cohort plan / one physical union proof

Control runtime4278f453, previous docs checkpointc269dae7. Recovered
completed clean ABBA after interrupted conversation; X2 overlay
removed, actual all four process retirements verified. Original native2B
C8 R64/page128/context18432,24GiB/16GiB, real1K/2K/8K/16K cap64.
Owner-bound prepared cohort borrows actual immutable calls and state
bindings/maps, retains cold and extra scratch owners, validates once,
one complete workspace/root/extra physical union proof before submit
rather than repeated subset checks. Exact armed flight lease/access,
generation, live provider, ledger, admission and completion unchanged.
Singleton uses same original state collection/alias proof.
TTFT +.275/-.836/-1.270/-1.039%, rate+.662/+1.399/+1.496/+1.226%
(114.763→115.523,90.143→91.405,21.761→22.087,8.345→8.448tok/s).
Both B rates beat both A across all profiles, same dispatches
59746/62117/181071/397642. All128 complete,61/64 matched outputs
exact; three untraced Long differences in first pair (lanes3/4/7),
second Long pair8/8 exact. Actual aligned C8 Long witness all48
state/readout/next-decode digests exact. Ordered real Long SDK normal/
reverse replay all760 calls match,16/16 output IDs exact; reverse
changes same five lanes0/1/2/4/6 in both arms, existing shape
sensitivity remains X2-09. Both state and SDK lifecycle checks pass.
Selected tested borrowed plan. Actual fresh boundary trace all339
laps,8/8 IDs exact, same397642 dispatches/434293 physical kernels.
Window61.512→60.533s, GPU gap11.137→9.980s (-10.39%), host
boundary8.178→7.059s. Workspace/access/body-entry grouped
4.195→3.169s; residual workspace incl proof2.210s, submission
1.432s, private candidate.811s, access.564s, body-entry.395s.
All physical owners retired. All13 final assembled workspace phases passed.
[Full results](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-borrowed-cohort-validation-and-one-physical-union-proof-10-dec).
No new vLLM, wider-context, or other-backend claim.

## 10 Dec — staging fences / actual flight boundary localization

Runtime unchanged4278f453. Real2B C8 R64/page128/context18432 cap64,
24GiB/16GiB. Scoped actual table uploads Extended2.812125s incl
2.764592s fence wait; Long11.882244 incl11.725293s fence wait,
actual copy.041856/.141357s. Coalesce table-only at serial member
fallback within existing combined table and original queue limit;
no QK/PV change, same individual math. Long binds10290→2280,
dispatch397642→389632, fence wait11.725→.001022s, SDK window
61.015→61.277s. Standard/Extended/Long all24 paired IDs exact.
Clean HTTP BA all24 paired exact; TTFT-0.62/+0.13/-0.46%,
rate+.31/-.11/+.39%. Physical traced Long all8 exact, device active
50.654→50.643s, gaps11.233→10.913s. Neutral, preserve exact
coalesced serial-table patch unselected; no state-domain run or new
runtime gate. No increased APU staging count or changed retirement.
Actual379 gaps >=1ms adjacent DtoH→HtoD total9.122/8.836s.
Final accepted-path trace all339 actual cohort boundary laps:
bind/materialize.573s, inner pre5.431s, body-entry1.139s,
post-readback/commit1.034s (~8.178s host elapsed).
Largest validation/access/submit/body-entry3.968s; candidate/
workspace2.503s; queue wait.007s. Reuse immutable validated
invocation/state/access plans without bypassing original ownership,
generation, alias and completion checks; measure root/candidate and
workspace lifetimes. Continue exact tiled QK/PV independently.
[Detailed follow-up and retained patch](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-staging-fences-and-coalesced-serial-tables-10-dec).
All owned jobs retired, no runtime mutation.

## 10 Dec — native host submission / table binding localization

Runtime unchanged 4278f453. Original C8 real SDK1K/2K/8K/16K cap64:
actor-local ordered enqueue versus caller A/B windows
4.330717/4.333139,5.776166/5.744596,23.421680/23.508344,
61.388159/61.374354s. All32/32 paired output sequences exact, identical
forward dispatches, full retirement. Actor placement neutral, not selected;
no production poll-once wrapper. Long external blocking calls65771→2669
without throughput improvement. Original-placement detailed 8K/16K
repeat exact16/16 outputs to A; binding actor2.854619/12.687849s,
write_to_gpu2.652243/12.022429s (92.9%/94.8%). Inclusive host elapsed
includes device completion waits; cannot subtract it from device time.
Page resolution/sort/guards are small. Actual shared staging drop queue
rotates and synchronously waits previous fence; existing HIP integrated
count16 vs discrete64 stability policy must remain intact. Isolate
fence wait versus copy, then qualify bounded coalesced/flight-owned
table staging without weakening completion/guard/pacing/capture rules.
No graph support claim or runtime change. Detailed raw results and
method in [host localization follow-up](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md#follow-up-actual-host-submission-and-page-binding-10-dec).
All owned X2 jobs retired; no runtime gate rerun for docs.

## 10 Dec — fresh real-context native/vLLM baseline

[Complete fresh tables and physical traces](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md).
Current accepted runtime4278f453, original2B BF16, native ROCm7.2.4,
pinned optimized vLLM0.33.0, context18432,24GiB device target/
16GiB native host, no prefix reuse. C1 R512/page128 three prompts
per cell, C8 R64/page128 eight; caps8/128/128/256/64/64,
all six profiles. All132 measured requests complete;66 matched
actual input/cap pairs. One sample per cell, natural EOS;
length guard flags C1 Standard and C8 Everyday/Standard.
C1 Extended native/vLLM TTFT2.238/2.282s, rate16.931/13.092;
Long6.422/5.301s,7.963/6.895. C8 Extended20.928/22.952s,
21.643/18.845; Long57.831/45.446s,8.261/9.869.
Short C8 .475/.168s remains a separate small-request gap.
0.8B C1 R128 all six profiles complete (36 requests/18 input pairs).
Extended native/vLLM TTFT2.344/1.801s,15.458/17.222tok/s;
Long6.635/4.342s,6.371/8.397. Everyday length guard fails.
Wider exact region and fixed-cost opportunities need independent 0.8B
qualification, not automatic transfer of 2B-specific R512 selection.
Fresh native SDK physical 8K/16K at C1/C8 and vLLM offline C8
(cap64) complete and retire. C8 Long native device50.978s,
gap10.731s; QK14.695,PV8.487,normalization3.398,FFN9.293,
other projection5.783,GDN prep2.777/carry2.998. vLLM offline
54.552s device/.163s gaps, attention-name21.778s,30446 physical
kernel records vs native433679. Offline default prefill batching
16384 vs HTTP8192; diagnostic not strict HTTP A/B.
Prioritize exact attention scaling and host submission gaps;
at 8K projections/FFN dominate. Gap intersection C8 Long
1.428s inside recorded HIP API,9.304s outside; correlated table
transfers .019s GPU/.348s inclusive enqueue API, not full binding
cost. 27B C1 context2560/75GiB Micro/Short/Everyday paired,
3.850/3.810,3.864/3.796,3.251/3.359tok/s; Standard native
2.679tok/s, vLLM campaign timeout. Across refresh175/176 complete,
87 matching input/cap pairs; unmeasured wider cells and 27B 8K/16K
remain open. Do not attribute all gaps to scheduler/graph without
measurement. Native prepared HIP graph
capture currently explicitly refused; qualify stable owner/stream/
capture legality, not bypass it. Runtime unchanged; no new
speedup selection from this measurement checkpoint.

## 10 Dec — X2-07: R512 direct-paged prefill and exact projection tails

Control1d552119. Original2B native ROCm7.2.4 gfx1151, C1,
context18432/page128, 24GiB device/16GiB host. Reuse existing
source R512 capacity, original64 ordered GDN chunks, compact FFN,
exact-reference projection and direct paged KV. Cold candidate
tries R512 only in existing singleton long-paged eligibility;
R256 and R128 remain original fallbacks. No new model or resource
policy. Actual model upper7199916980->7304397748B (+104480768B);
host upper15026881308B, state/root reserve and original source
unchanged. No C8 region or new larger-context claim.

Initial clean R256/R512 ABBA, three distinct actual prompts/cell,
cap64; all48 requests complete, all24 paired IDs/prompt/usage/
finish exact, all4 native processes retire. Mean per-wave p95
TTFT/rate across two samples per arm:

|Workload|A TTFT s|B TTFT s|A tok/s|B tok/s|Dispatch A->B|
|---|---:|---:|---:|---:|---:|
|Everyday|.210758|.287104|39.74305|37.83170|90104->90050|
|Standard|.453027|.497379|34.71805|34.60195|119910->115044|
|Extended|2.351760|2.301152|16.55510|16.84405|260850->238650|
|Long|6.619413|6.394410|7.73470|7.91070|464145->420015|

Long -3.40% TTFT/+2.28% rate, Extended -2.15%/+1.75%.
Everyday +36.23% TTFT/-4.81% rate, Standard +9.79%/-.33%.
The real Everyday regression merits improving the implementation
rather than adding prompt-length heuristics or claiming a blanket
win. Source review: exact-reference solution covers65..256,
512,1024 for the original2B shapes; arbitrary R512 terminal
257..511 falls back to borrowed64 products. Actual short/mid
prompts near1024/2048 frequently have those tails.

Reused existing physical original-weight projection screen on
five admitted M/K shapes (512x2048,2048x2048,2048x6144,
4096x2048,6144x2048), N257/320/383/384/449/500/511,
K+64 pitches, two signed finite-pattern inputs (including signed zeros),
poisoned weight padding. All35 cells exact BF16 output versus
original64 stock partition including terminal tail, two input
comparisons each. Same authenticated rocBLAS solutions
-1162084928 cyclic K/V and -1162084922 linear other shapes;
same K16 order and logical M tiles. Operator speed ratio
1.92..6.91x vs tiled64, no refusals. At N500, M512 325.319->47.334us,
M2048/K2048 333.066->127.007us, M2048/K6144 968.705->341.866us,
M4096 564.980->234.030us, M6144 1040.763->302.055us.
No general provider/shape identity claim; unlisted geometry
keeps original tiling. Extend existing exact reference64
solution range for these shapes through512 only, preserve old
1024 selection and all other geometry guards. No extra launch
or scratch; evaluate real refined R512 against current R256.

X2 raw tmp/zg-r512-paged/{abba.log,serving/,tails.log,tail-run.log};
L5-authored candidate.patch, tails-projection.patch, refined.patch,
bench.py, bench-refined.py and retained state witness adaptations.
Refined clean release BAAB, same actual source, context/page,
cap64 and three distinct prompts/cell. All48 requests complete,
all24 paired IDs/prompt hashes/usage/finish exact. All4 processes
retired. Two samples per arm, mean per-wave p95 TTFT/rate:

|Workload|A TTFT s|B TTFT s|A tok/s|B tok/s|Dispatch A->B|
|---|---:|---:|---:|---:|---:|
|Everyday|.211435|.202190|39.59680|39.92995|90104->87152|
|Standard|.454614|.436840|34.47660|35.01520|119910->114078|
|Extended|2.361972|2.237975|16.48280|16.99520|260850->237684|
|Long|6.642769|6.313008|7.70210|7.98520|464145->418083|

TTFT -4.37/-3.91/-5.25/-4.96%; rate+.84/+1.56/+3.11/+3.68%;
dispatch-3.28/-4.86/-8.88/-9.92%. Both B faster than both A in
all cells; actual output177/192/192/192 per wave. Recovered the
real Everyday/Standard regression without new selector, threshold
or alternate accumulation. Initial broad R512 without tail
extension is superseded, not selected. No extra memory over
initial R512. No new vLLM comparison or C8 claim.
Raw X2 tmp/zg-r512-paged/refined-baab.log and refined-serving/.
Complete-state real-region oracle reused in run-local test: actual
1016/2042/8197/16386-token prompts, same original R256 vs refined
R512 direct-paged policy, full terminal logits/greedy max bits,
all42 state-domain digests and following full-logit decode.
All four aggregate state/readout digests exact; each arm discards
one terminal proposal per prompt and verifies prior binding and
all domain digests unchanged before replay. Both original SDK
model shutdowns pass and retire. Diagnostic R256/R512 witness totals
24.05/23.31s include cold and readback; not serving speed claims.
No additional permanent fixtures. Source, ordered64 recurrence,
page ownership and original completion unchanged.

Tight actual11008MiB total device/16GiB host, context18432:
candidate automatically selects R256/page128 (model upper
7199916980B, admitted model capacity7247757312B), not wider
contiguous R512. Standard and Extended cap64 first prompts
complete, IDs/prompt/usage/finish exact to retained full-budget
R256; dispatch39396/87237. One smoke, not comparative timing.
Both state processes and tight serving process retired; X2
clean idle250830848B, no KFD owners, owned jobs acknowledged.
Retained raw witness-run.log/state-{256,512}.log/tight.log and
refined-serving/. Select refined R512 for existing long-paged
singleton eligibility only; original smaller/fallback paths remain.
All13 final assembled workspace phases passed (L5
tmp/zg-r512-paged/full-gate.log). Refined R512 selected.

## 10 Dec — X2-07: scratch-bounded GDN lane tiling on real prompts

Control runtime5bc2cb8a, docsfd6695ed. Reuse 332b3509's prepared
smaller-lane GDN primitive, not its historical consumer. Original2B,
C8 R64/page128/context18432, original16GiB host. Diagnostic14GiB
probe had fixed10474992288B/headroom262425952B and full tile8
fit; both R64 C8 1K/2K smoke waves complete. At14256MiB device
(total model capacity10653532160B +4GiB context), fixed bytes same,
cold headroom178539872B. Prepared arena81986048B, mandatory full
R64 flight extra126943232B; full eight-member tile cannot fit after
mandatory reservation, tile4=40993024B can. Live free reflects lazy
root backing; keep the complete configured-root bound, not merely
current free. Padding/SiLU lookup/packed query are absent in BOTH
arms. Same paged state policy, model upper10556978336B, root
reserve4448452608B, host upper15324855104B.

Temporarily screen largest admitted prepared GDN tile down to2,
preserving the original full tile when it fits, serial fallback
when none fits. No outer cohort split, new persistent allocation,
arithmetic, provider or ownership. Use one original arena in queue
order across independent contiguous member views. Existing prepared
per-width solves and original completion/guard checks remain.

Real original 1K/2K/8K corpus, cap64, C8, same tight envelope,
same diagnostic binary with run-local policy switch/flight tracing,
fresh ABBA processes. Two p95 TTFT/rate samples per arm averaged:

|Workload|A TTFT s|B TTFT s|A tok/s|B tok/s|Dispatch A->B|
|---|---:|---:|---:|---:|---:|
|Everyday|4.473472|4.378516|43.59210|44.01770|124095->88995|
|Standard|8.222580|8.087480|38.73135|39.15545|164041->91501|
|Extended|38.063288|37.542430|11.63115|11.76840|551399->254219|

TTFT -2.12/-1.64/-1.37%, rate +.98/+1.09/+1.18%, dispatch
-28.28/-44.22/-53.90%. Both B faster than both A in all three
cells. All96 requests complete, all48 paired outputs exact
(IDs/prompt hashes/usage/finish), actual output497/512/511 per wave,
zero cohort admission refusals, identical actual width counters.
Each process has173 full R64 C8 prefills across these workloads;
A serial GDN for all173, B tile4 for all173; smaller-width/row
calls retain original fit. All4 processes retired. No fresh vLLM
or normal24GiB speed claim. The normal full-width fit path is
unchanged. Larger27B/wide real prefill economics remain open.

Existing full-state witness adapted run-locally to same real
Standard corpus, eight independent2001-token prompts,31x64+17,
same device/context/page/host envelope, withheld terminal append,
compact feedback and following full-logit decode. All32 complete
state/readout digests match at1024/1984/2001/2002. Both state
runs pass and retire37.42/36.89s including cold/readback; no serving
speed inference. Actual R64 serial vs tile4, both use full tile8
for the17-row terminal/withheld calls. Reuse previous 332b3509
tile2/full-width and actual packed/serial state evidence; do not
claim new27B C64 full-model tiling qualification here.

X2 tmp/zg-gdn-retile/{probe-14336.log,tight-abba.log,serving/,
state-A.log,state-B.log,witness-run.log,screen-cli,lib-test}.
L5-authored run-local trace.patch, witness.patch and clean
candidate.patch; no diagnostic knobs in product source.
Clean release BA pair (actual one-line policy patch vs accepted QK
CLI), same14256MiB/context18432/cap64, uninstrumented Standard and
Extended. All32 measured requests complete, all16 paired exact
IDs/prompt hashes/usage/finish, identical actual cohort counts.
Standard TTFT8.088899->7.876693s (-2.62%), rate39.1387->39.8381
(+1.79%); Extended38.120577->37.391634s (-1.91%),
11.6158->11.8135 (+1.70%); same164041->91501/551399->254219
dispatches. Both processes retired. X2 clean, busy0, VRAM250830848,
no KFD owners; all owned physical jobs joined/acknowledged.
Raw tmp/zg-gdn-retile/clean-ba.log and clean-serving/.
Select largest prepared fitting tile>=2, retain serial fallback,
no policy switch or new layout. All13 final assembled workspace
phases passed (L5 tmp/zg-gdn-retile/full-gate.log). Selected shared
policy; no new27B/wide serving performance claim or new vLLM run.

## 10 Dec — real-workload priority and historical retest review

User direction: Everyday1K/Standard2K/Extended8K/Long16K and larger
admitted source-valid contexts drive optimization. Micro/Short are
rapid diagnostics and guardrails; modest costs can be accepted for
repeatable real-context gains or a clean qualified foundation. No
universal no-regression/minimum-gain rule. Actual numerical/state,
source, admission and completion contracts unchanged. Default workload
preparation Everyday/Standard; new Extended8192/256 available.
Original cached2B tokenizer offline generation passes all six
profiles; Extended8177..8251 actual input tokens, cap256, distinct
warmup8166. All five existing profile/warmup bytes unchanged.
Larger contexts need actual input+output fit and source validity;
32K configured capacity does not establish 32K-input performance.
[Durable workload policy](../../tools/serve-workloads/README.md);
[historical review and retest rationale](REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)
and owning X2-07/08/09/11/12/Conditional-01 queue updated.
Prioritize remaining actual bottlenecks, requalify smaller-lane
GDN and exact R512 where current fit/shape justify it, recover only
surviving shared prefill/projection work, isolate attention variants.
Old tiny/short-only dispatch reductions are not blanket losses.
Already-selected work, real Long losses, superseded kernels and
numerical/ownership failures distinguished. No new runtime or
physical serving result from this audit; accepted 5bc2cb8a unchanged.

## 10 Dec — X2-07: QK trade-off and actual ordered-call replay

[Full results](ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md#user-follow-up-compound-long-wins-extended-workload-qualification).
User accepts small short-workload costs in exchange for repeatable
Long improvement. Same retained native2B QK candidate/control and
admission, no new weights. Additional ABBA C8 Everyday/Standard and
C1 Everyday/Standard/Long: all100 requests complete, all50 matched
IDs/prompt hashes/usage/finish exact. C8 Everyday1.935817->1.913137s
TTFT/112.093->112.117tok/s, Standard3.781365->3.754506s/
90.588->90.823; C1 Everyday.215162->.213971s/40.961->40.705,
Standard.459952->.457145s/34.580->34.559, Long6.950189->6.584084s
(-5.27%)/7.410->7.704tok/s (+3.97%). Both C1 Long B faster
than both A; same dispatches and admission, all8 processes retire.
Prior C8 Long -3.85% TTFT/+3.72% throughput, Micro/Short <1% rate
cost, medium near-flat; no arbitrary gain threshold.

Actual SDK normal/reverse arrival order: all760 ordered call
signatures and16 complete Long outputs match A/B; unchanged control
order changes five sequences (lanes0/1/2/4/6), candidate same five,
matches each control order. Prior untraced HTTP shape cannot be
recovered retrospectively; no new same-ordered-call difference.
Both SDK original retirement checks pass; direct page physical and
compact-attention/fault differential pass. Prior48 exact full-state
comparisons retained. Select one-file page-hoist/four-score writer
without new thresholds; all13 final assembled workspace phases passed. Shape-invariant
numerics independent X2-09; no broader equivalence or new vLLM claim.

## 10 Dec — X2-07: actual C8 Long trace

[Physical attribution and isolated QK screen](ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md).
Accepted db77d1d8, original Qwen3.5-2B C8 R64/page128/context18432,
24GiB device/16GiB host, same real Long corpus and cap64. Fresh
HTTP58.218s p95 TTFT/8.217tok/s, all8x64 output,397642 dispatches.
SDK physical trace62.936s, all8 IDs exact to fresh HTTP, same
dispatches. CLI profiler startup SIGSEGV; stale SDK retirement
assertion after completed wave, GPU physically idle. Device kernels
52.277s, QK16.794, FFN9.089, PV8.127, other projection5.706,
normalization3.322, GDN carry2.991/prep2.758, convolution.725,
rotary/input-QK.115, append.018. Gap10.658s;9.214 outside traced
HIP calls. Table transfer correlation .020 device/.384 host HIP
enqueue, not total host binding. No new vLLM or host budget.
QK first, no dispatch-only hypothesis. One-file page-address hoist
and combined four-score lane-zero write section passes all48
retained fixed-shape C8 Long digests. Actual BAAB Long mean TTFT59.171->56.893s (-3.85%),
rate8.092->8.393 (+3.72%); both candidates faster than both controls,
same397642 dispatches. All96 requests complete; paired Micro/Short
32/32 exact. Long5/8 and8/8 exact; unchanged A/A6/8, B/B6/8;
one A/B differing result has matching visible history. Promising
but unselected pending actual ragged shape/state replay. Runtime
db77d1d8 unchanged. No new full gate or new vLLM run.

## 10 Dec — X2-07: grouped-tile and direct temporal PV screen

Recovery at db77d1d8: outstanding native-ui, acquisition,
portable-release and tooling phases all passed (L5
tmp/zg-grouped-long/pending-gate.log). The old job record expired;
retained log has each phase PASS and overall selected-phase PASS.
The interrupted eight-file PV/QK experiment survived unchanged on L5.
X2 clean/idle at db77d1d8. No new weights or host policy changes.

Combined R4 candidate: hoist page resolution across the existing
aligned QK key tile; choose the largest unpadded power-of-two member
subgroup fitting a complete preferred grouped score tile. Bind one
original actor page table and partition exact member activation/table
views; pack Q once, reuse the original score arena across subgroups.
Width1 retains original per-member lowering. For native8Q/2KV,
temporal frontiers>=1024 and rows>=32, share each direct V load across
four query rows with independent exact carries/stripe folds.
No new canonical storage, physical/host charge or reduction order.
Source/GPU gates passed.

Actual native2B C8 page128/context18432/24GiB fixed same-shape model
witness: original Long corpus truncated16017 per member,250x64+17,
withheld terminal and following full-logit decode. All48 complete
state/readout digests exact across 8 lanes at 1024/4096/8192/
16000/16017/16018. Original control100.04s, candidate101.02s total
fixture time (includes cold and complete readback, not a serving speed
measurement). Both retired. Prior aligned C8 model-state coverage
was short; this witness directly covers the long subgroup and
singleton fallback transitions.

Actual C8 same budget/context one fresh A/B serving pair:

|Workload|Control tok/s|R4 candidate tok/s|Rate change|p95 TTFT A->B s|Dispatches A->B|
|---|---:|---:|---:|---:|---:|
|Micro|221.4328|236.5995|+6.85%|.082887->.081045|3522->3522|
|Short|142.3064|149.4599|+5.03%|.620244->.475586|56377->56377|
|Long cap64|7.9337|7.3127|-7.83%|60.398807->64.921257|397642->390838|

All48 requests complete, width counts identical per profile; Micro
and Short all8 pairs exact. Long only4/8 exact: long-1/6/7 different
visible execution histories and outputs; long-4 same visible history
but different output. Do not equate visible decode history with
hidden prefill/member partition identity. Fixed-shape model state
passed but does not excuse HTTP mismatch. R4 combined candidate
rejected for Long regression and unmatched output, not selected.
Short inputs do not use wider PV; no causal claim from short rates.

R2 screen uses the same subgroup/table/K hoist and two-query direct
temporal PV reuse, removes unselected R4 cold modules. Retained
run-local patches and raw evidence:
L5/X2 tmp/zg-grouped-long/{candidate.patch,witness.patch,gate.log,
state-A.log,state-B.log,bench.log,serving/,r2/}; L5
interrupted-pv.patch. R2 source/GPU gates pass; same fixed-shape
C8 witness all48 digests exact (105.01s including cold/readback).
Fresh reversed BA pair:

|Workload|Control tok/s|R2 candidate tok/s|Rate change|p95 TTFT A->B s|Dispatches A->B|
|---|---:|---:|---:|---:|---:|
|Micro|219.8456|226.2786|+2.93%|.086422->.082232|3522->3522|
|Short|140.1967|139.1184|-0.77%|.511686->.523282|56377->56377|
|Long cap64|7.7445|7.6771|-0.87%|61.262554->61.693745|397642->390838|

All48 complete, same width counts. Micro/Short all8 pairs exact;
Long4/8 exact, long-3/4 different outputs with matching observable
histories, long-6/7 different histories/output. Reject R2 as well:
no meaningful Long speedup, unresolved serving exactness. Neither
candidate selected; original runtime db77d1d8 retained. Both
exact code patches and actual binaries/raw receipts kept under
tmp/zg-grouped-long (R4) and r2/; reverse only verified owned
experiment diff on L5, unrelated AGENTS.md untouched.
Next profile actual C8 Long on accepted runtime, distinguish QK,
normalization, PV and independent GDN/projection time; prioritize
largest measured remaining stage. Reuse fixed-shape C8 Long oracle
for changed arithmetic. Recover exact member partition/order evidence
only where needed to resolve the existing HTTP variation; no new
vLLM comparison or broader numerical equivalence claim.

## 10 Dec — X2-07: scope tokenizer scratch to actual encoding

Original router/dispatch request_from_reader reserved PromptBounds.scratch_bytes
together with durable prompt token Vec and decode presentation storage, then
worker Active retained the combined lease through all generation. This was the
identified reason to investigate the prior C8 Long host refusals, not a reason
to reduce the tokenizer's conservative bound.

Ingress still admits durable prompt/presentation storage and exact model-owned
PromptBounds before enqueue. One PromptAdmission carries that charge and
bounds. Worker acquires the original full scratch_bytes as a temporary
ServingHost Scratch charge immediately before semantic_prompt_tokens.
Release on success/error before executor/session open; keep durable storage,
source reader and event owners unchanged. Actual returned Vec capacity must
fit the admitted token storage bound. Deferred scratch admission can fail
through the existing worker typed error path (not an HTTP pre-queue reserve);
no retry/spin, no uncharged encode or weakened model bounds. Count-only
path unchanged; existing direct diagnostic fixtures omit this owner as before.
New scoped-reservation and pressure refusal test plus all134 engine tests pass.
Initial test typo on static error code corrected.

Actual X2 native2B C8/context18432/page128/24GiB/R64, original host limit
17179869184B. Combined batched-prefill + lifetime candidate, prior real Long
corpus16120..16405 input tokens, cap64. All8 requests complete,512 tokens,
exact input usage, complete provider IDs, no errors/refusals, peak active8.
p95 TTFT92.747570s, effective5.2867tok/s,369616 commands, actual width
counts8:299/4:20/2:20. Before/after same total host reserved13398699149B,
serving532338B, original remaining3781170035B. Original earlier contiguous
control admitted only4/8; not a speed comparison. No physical memory or
host policy increase. Actual matched host-only control also all8/8 completed with peak8,
512 output tokens, complete IDs, no refusal. p95 TTFT58.522644s,
rate8.1672tok/s,406426 commands. Broad prefill candidate slower and
two outputs differ; scoped route restores latency58.526746s and rate
8.1729tok/s. Six matching visible histories exact, two unmatched,
see below. No Long parity claim.

Artifacts L5 tmp/zg-prompt-lifetime/{host.patch,prefill.patch,engine-test-v2.log,
full-gate.log}; X2 same directory candidate-cli, long-c8.log, long-c8/
raw JSON/lifecycle. Original contiguous host refusal in
tmp/zg-direct-paged-selection-v2/long-c8-capped/. All candidate providers
retired. No new weights.

## 10 Dec — X2-07: batched aligned prefill over direct pages

Control 5a3f1bbc. Generalize the member-axis native QK/PV wrappers and
existing normalization body to a bounded query tile of each actual
member. One table binding for the whole invocation; original causal
mask, grouped row selection, packed-Q dot order and temporal PV stripe
folds retained. Pack each original frontier's score rows into the
existing arena, tile by aggregate actual words, no padded reduction.
Use the original cohort projection packing lease only when its
single-use edge is dead and exact extent fits. Otherwise retain the
existing per-member path. No new score arena, canonical storage or host
binding charge. Width<=8, rows<=64, actual4096 address bound as before.

Existing aligned prefill fixture run-local overlay selects native V2
page16/context512, active4/cohort4, actual C2. Same native cohort
arithmetic in both builds, not singleton shape equivalence. Distinct
real prompts, chunks64+64+17, withheld terminal prefill then greedy
feedback, following full-logit decode. All eight complete domain/readout
digests at frontiers64/128/145/146 match exactly. Packed-Q frontier128,
temporal and non-temporal tails, bounded score tiling. Both actual
model processes retired. Source/GPU gates passed.

Actual native2B C8 page128/context18432/24GiB ABBA previous batched
decode vs new prefill, all96 requests exact complete provider IDs,
hashes, usage/finish; identical actual width histories, no refusal.

|Workload|Before tok/s|After tok/s|Change|Mean p95 TTFT A->B ms|Dispatches A->B|
|---|---:|---:|---:|---:|---:|
|Micro|234.0932|240.84355|+2.88%|81.785->77.121|3690->3522|
|Short|153.75225|153.56025|-0.12%|474.283->474.916|56659->56377|
|Standard cap64|91.6312|91.72735|+0.10%|3715.348->3706.029|67901->62117|

Measured medium-scope net benefit; Standard saves5784 commands
per wave (-8.52%) but rate essentially flat. Broad candidate NOT
accepted: newly admitted actual C8 Long cap64 with both arms using
the tokenizer fix, original attention8.1672tok/s/p95 TTFT58.522644s/
406426 commands, broad multi-query5.2867tok/s/92.747570s/369616.
Rate-35.27%, TTFT+58.48%; grouped tile loses K reuse when the aggregate
arena cannot hold preferred rows. All8 requests completed both arms.
Six matched complete IDs, two differed (long-3/4) despite equal observed
decode frontier/width history; underlying cause unresolved, do not
waive exactness. Two other matching outputs had different visible
histories. No new vLLM claim. Narrow candidate requires whole preferred
grouped score tile fit before table binding, preserves per-member path
otherwise and limits new multi-query selection to 8Q/2KV. New six-head
multi-query physical qualification deferred; previous decode path remains.
Scoped Long replay (same tokenizer fix, same corpus/width counts):
8.1729tok/s, p95 TTFT58.526746s,397642 commands (-8784/-2.16%
vs host-only control), all8 completed,512 output. Six of eight match
both observable frontier/width histories and exact IDs/hashes/usage/
finish; remaining two have different visible histories and output.
No same-observed-history mismatch in the scoped pair; hidden partitions
not proven identical and no blanket cross-shape equivalence claim.
Select only the scoped whole-grouped-tile 8Q/2KV route; broad lowering
rejected. Final scoped release build on X2 and L5 qwen-source-qualification
check --tests pass. Full assembled gate before scope adjustment passed
source, GPU, CPU, SDK, cache, references, CPU product, serving and native
protocol; native UI was still running at checkpoint deadline. Full final
workspace gate not established; finish remaining phases at next boundary. Preserve all raw unfavorable results for next investigation.
Artifacts tmp/zg-prompt-lifetime/{host-only/,scoped/,long-c8/},
including exact scoped source overlay and final binaries on X2. Evidence L5/X2
tmp/zg-paged-prefill/{candidate.patch,witness.patch,check.log,gate.log,
state-A.log,state-B.log,bench.log,abba/}; control/candidate test executables
and candidate-cli retained on X2. All physical runs retired.

## 10 Dec — X2-07: automatic C8 paging and batched direct decode

Control a446d53d. Extend the serving loader to the measured native V2
Qwen2B active8/cohort8 scope, context>=16384 divisible128. Preserve the
original R64 plan, direct page128/maxappend64; a cold Resource/Unsupported
refusal leaves the ordinary contiguous plan. Same singleton selector and
generic explicit/observed paths. No automatic new geometry or physical retry.

Unforced selector-only X2 CLI: context18432/24GiB, actual health paged
page128/maxappend64. Micro232.4751, Short151.3978, Standard cap64
89.1332tok/s, p95 TTFT .077859/.473590/3.682907s, dispatch5202/68689/82361.
All24 exact complete IDs, output/prompt hashes, usage/finish vs original
contiguous receipts. Provider retired. Retain this binary as the A arm.

Batch changed-page append only when every actual independent member has
exactly one changed K/V page. Reuse original member append kernel and
shared append_row arithmetic with page-local prior lengths, actual COW
proof and unread one-word zero for a fresh page. Cross-page append uses
the previous per-member path. No inherited full-page writes/copy.

For single-query attention (including ragged decode), group original page
lists K then V for each member in one actor-local address table. Compact
score scratch packs each actual frontier; no padded score or reduction.
One native QK grid with member axis, one probability kernel sharing the
original normalization body and per-member temporal layout, one native
PV grid with exact original stripe order. Table transfer plus three
kernels, one append when eligible: C8 40->5 commands per attention layer.
Reuse same physical page guard/flight/quarantine and host charge. Existing
one-member and multi-query attention fallback remains; no new capture
eligibility. Cold catalogue/actual table extent bound by supported width
<=8 and4096 actual addresses; C8/context18432/page128 table2304->18432B
(+16128B); original aggregate host binding charge and score arena unchanged.
No new canonical state or cohort scheduler.

Actual Qwen2B context512/page16/24GiB existing full-state/logit/packet
oracle: singleton digest unchanged, withheld work, C2/C4/C8 exact
aligned-peer comparison at prefixes31/47 then frontiers32/48,33/49
(partial-page and fresh page, temporal/non-temporal). Test overlay only
selects explicit page16 policy; no test fixture replacement. Actual Qwen27B 24Q/4KV context512/page16/75GiB, active2/cohort2,
same original ragged state oracle: singleton and C2 exact aligned-peer
full/packet/withheld, test51.56s, model57839523432B/host14701908776B.
Both model test processes retire. Existing single-member
unknown-completion witness covers the shared binding owner; no new
batched-specific unknown test or cross-binary27B speed claim.

Fresh actual C8/native2B/context18432/page128/24GiB unforced ABBA
selector-only vs batched, two repetitions each. All96 complete requests
exact, identical actual width histories, zero refusals, all providers
retired. Standard output capped64 as prior; natural EOS for Short.

|Workload|Before tok/s|Batched tok/s|Rate change|Mean p95 TTFT A->B ms|Dispatches A->B|
|---|---:|---:|---:|---:|---:|
|Micro|224.7004|226.6570|+0.87%|82.822->88.868|5202->3690|
|Short|150.9734|153.6122|+1.75%|479.479->474.639|68689->56659|
|Standard cap64|88.42065|91.41525|+3.39%|3721.454->3721.708|82361->67901|

Dispatch reduction29.07/17.51/17.56%; Micro TTFT +7.30%, Short -1.01%,
Standard near-flat. Select reusable net-positive batch path within actual
admission; no claim of universal speedup. Compared to earlier contiguous
Standard ABBA54.8185tok/s, the new91.41525 is a historical cross-run
comparison, not a new matched contiguous or vLLM benchmark.

Artifacts L5 tmp/zg-paged-cohort/{selector.patch,batch.patch,batch-final.patch,
ragged.patch,check.log,gate.log,full-gate.log}. X2 same directory
selector-cli, batch-cli, ragged-test, selector-bench.log, ragged-2b.log,
ragged-27b.log, batch-bench.log, batch-abba/ (raw JSON/lifecycle),
selector-only receipts.
Initial strict Clippy flagged CubeCL scalar modulo; corrected with same
existing scalar-lowering allowance (no math/source logic change).
All13 workspace phases passed on final assembled source (full-gate.log).
The optional additional ineligible C8 smoke did not start; cold fallback
logic is implemented but no new physical capacity refusal was induced.

Next biggest: batch aligned multi-query prefill QK/softmax/PV across
members instead of per-member table/attention calls. Reuse current
native member-axis bodies and packed-Q mode, price/fit actual score
tiles in existing scratch; preserve each original row/causal/frontier
and temporal normalization. Reuse cohort projection packing arena if
its exact views/liveness and alignment permit; otherwise cold-price
bounded query scratch or preserve existing fallback. Prefer no extra
history buffers and no unnecessary contiguous member kernel catalogue
on direct policy. Then exact tiled attention, independent GDN and
shape-stable scheduling. C8 16K input host-admission constraint
remains. Concrete inspection (not implemented): router/dispatch.rs
request_from_reader combines prompt_backing_bytes (token Vec bound plus
semantic PromptBounds.scratch_bytes) and decode_scratch_bound into one
RecurrentState ServingCharge on Scheduled. worker.rs Active::new
tokenizes once, but retains _prompt_charge through all generation.
Separate genuinely temporary tokenizer scratch from the pending/active
durable prompt and presentation charges. Existing ServingHost is already
passed into Active::new; charge the original exact per-prompt scratch
only across semantic_prompt_tokens, release before A::open, preserve
pending durable admission and model/tokenizer/source ownership.
Bound actual concurrent tokenizers and propagate typed admission failure
without spin/retry or weaker token bounds. Count-only request already
has local scratch scope. Verify actual 16K C8 admission and exact
outputs after the change; this is a proposed lifetime optimization,
not a measured fit. No host policy increase.

## 10 Dec — X2-07: select scoped long-context HIP paging; widen admission

Original explicit direct execution bbd6d453. C8/context18432 page128
initially refused the dense backing metadata 32MiB limit; then refused
the 32MiB tensor workspace cap during pool installation. Both were software
policy refusals, not performance or physical capacity losses. Direct page
metadata uses the existing checked backend host reservation, with the
vector/page metadata and aggregate flight binding charge acquired during
cold admission and transferred to the original pools. Same physical
envelope, original process host arbiter, no extra ownership scheme.
Preserve the previous dense and CUDA staged metadata limits; no new CUDA fit.

Original 27B 24Q/4KV, R128/page128/context2560/75GiB: all three full
state/logits/following-decode hashes exact vs retained accepted contiguous
Short122, Everyday1016, Standard2042. Direct prefill single samples
.437684/3.239008/6.682765s (control .431081/3.214434/6.694492s).
Admitted model58015995060B (+512B), host upper15598766876B,
state reserve1306525696B unchanged. No speed or larger-27B fit claim.

Existing physical native witness extended with actual unknown completion
after frontier32 plus one private append and indirect attention (inherited
complete pages are in flight). Original host owner, submitted handles and
native context retained; service fenced, pool checkout refused, private
candidate cannot publish, native retirement refused. X2 physical test
passed in18.42s, process retired. Reuse prior known-completion/withheld
evidence; no new fixture topology.

Actual C8 2B native24GiB/context18432, page128, original R64, one A/B
wave each Micro/Short. All32 requests exact complete provider IDs, prompt
and output hashes, usage and finish; same physical width histories and
no admission refusals. Both processes retire.

|Profile|Contiguous tok/s|Paged tok/s|p95 TTFT A->B ms|Dispatches A->B|
|---|---:|---:|---:|---:|
|Micro|222.0376|223.1322|95.356->78.738|3426->5202|
|Short|150.7148|149.9046|500.192->496.303|54679->68689|

Micro/Short rate essentially flat; per-member append/attention increases
dispatches. Additional Standard C8 cap64 with actual 2003..2076 input
tokens, same active8/context18432/24GiB/R64, warmed ABBA: all32 requests
exact, identical width8:91,width4:7 per wave, 512 output tokens each,
all four providers retired. Means:

|Profile|Contiguous tok/s|Paged tok/s|p95 TTFT A->B s|Dispatches A->B|
|---|---:|---:|---:|---:|
|Standard C8|54.8185|89.8322|7.084805->3.649975|60395->82361|

+63.87% rate, -48.48% p95 TTFT, both B outperform both A. Direct path
remains explicit for C8 in this checkpoint only because the newly qualified
automatic C1 selector and full gate are already complete. Immediate next
scope: select qualified 2B C8 long-capacity page128 via the same cold
admission and contiguous fallback; verify actual unforced serving.
Then batch changed-page append and direct attention across members,
avoid per-member table submissions and extra normalization dispatches
while preserving each exact frontier/order. No universal paging speed claim.

16K-input C8 Long, cap64: accepted contiguous control only, four requests
completed, four host-admission refusals (3 host_budget503 and one
resource_exhausted; requested728466184..741408768B, available123390948..
123968784B). No candidate measurement, no speed loss inference. X2
physical MemTotal32483084KiB; original host domain limit16GiB retained.
Revisit request-host charge/actual prompt resource bounds or separately
authorized host budget. Do not abandon the cell or relax host policy
silently. Standard ABBA is the measured medium-context result.

Serving selector: only existing native V2 Qwen2B R256 singleton route,
context capacity >=16384 and multiple128, page128/max_append256.
Use existing cold candidate, prefer direct state; on typed Resource or
Unsupported admission refusal try contiguous same region before reducing
region. Other errors propagate; no retry after GPU work. Generic explicit
API and per-node observed/contiguous paths unchanged. Chosen cutoff reflects
measured long configuration; not a claim for every context or model.
Report actual prepared state_policy in health. Unforced final CLI:
context18432 auto page128, Long exact121 outputs vs retained control,
TTFT6.489440s, latency9.798679s, effective12.3466tok/s, same177689 dispatches
as explicit. Context16385 auto contiguous R256, Micro completed,
3473 dispatches. Both retired. Ineligible path tested; no induced resource
refusal of otherwise eligible C1 selector. Initial C8 Long runner rejected
all requests for invalid max_tokens (fixture override); corrected capped
run hit real host admission as above. All13 workspace phases passed on
the final assembled source, L5 tmp/zg-direct-paged-selection-v2/full-gate.log.
No new vLLM benchmark; historical parity figures unchanged.

Retained X2 evidence: tmp/zg-direct-compact-integration/state-27b-paged.log;
tmp/zg-direct-paged-selection/{metadata-lifetime.patch,unknown.log,wide-B.log};
tmp/zg-direct-paged-selection-v2/{selection.patch,wide-B.log,
standard-c8-capped.log,standard-c8-repeat.log,standard-c8-capped/,
standard-c8-repeat/,long-c8-capped.log,long-c8-capped/,raw C8 JSON};
control tmp/zg-direct-compact-integration/suffix-wide-2b-8-0-A/;
tmp/zg-direct-paged-selection-final/{final.patch,auto-long.log,
auto-contiguous.log,raw JSON,candidate-cli}. Final source patch on L5 too;
forced policy used only for explicit C8 qualification. No weight acquisition.

## 10 Dec — X2-07: integrate direct HIP paging (ordinary selector unchanged)

The direct page primitive below is now integrated with original resident text
preparation, shared vector/page pools, private candidate/Ready publication,
and singleton and ragged cohort execution. Explicit
`admit_hip_forward_source_with_state_policy` selects direct paging on
the qualified native compact geometry. The ordinary admission wrapper remains
contiguous. No contiguous staging allocation for direct HIP paging, no
duplicate canonical cache, no new ownership or publication protocol.
CUDA staged paging remains distinct. Per-node observations are not
supported for direct paging; committed state snapshot witnesses remain.
Prefix-sharing eligibility is still CUDA-only. Pool health reports zero
staging sets for direct paging. Cold admission prices the actual page pool,
metadata and aggregate per-domain/member flight bindings; one device
address table is reused on the original stream. Direct access metadata is
prepared once per private append, reused for validation/enqueue, and
aggregate host demand is checked before submission.

Actual X2 2B BF16 native R256, page128, context18432, 24GiB:
Short122 and Long16386 complete state/logits/following decode match retained
35c8d9d6 exactly. Final math build v3 direct prefill single samples
0.063506s and 6.500765s; not a matched serving benchmark.
Model admission7199916980 vs7199914676 (+2304B), root reserve988545024
unchanged, host upper15026881308 vs15010915100 (+15966208B).
Context512 active8/width8: singleton and ragged C2/C4/C8 exact aligned
peer comparisons, withheld work, full and packet decode; model admission
6689688992, host upper13707754304. Both test processes retired.
Source/GPU feature gates passed on the assembled v3 math source.
Initial HTTP v2 rejected the mismatched CUDA prefix policy; v3 loaded and
started its listener but health returned500 because direct paging has no
staging pool. Both are integration/diagnostic failures, not measured losses.
Health correction v4 changes only optional staging-pool telemetry.
Final v4 source/GPU gates passed. Actual C1 HTTP at same context/24GiB:
Micro and Short one A/B pair; Long ABBA (completed two separate pairs
around the telemetry fix; same accepted A binary, final B binary for both).
All eight requests matched complete provider token IDs, prompt and output
hashes, usage and finish, no refusals/errors; all four measured providers
retired. Historical vLLM data not rerun.

|Workload|Contiguous tok/s|Paged tok/s|Change|
|---|---:|---:|---:|
|Micro (A/B)|42.1202|41.9803|-0.33%|
|Short (A/B)|43.9979|44.3554|+0.81%|
|Long (ABBA mean)|8.66895|12.1299|+39.92%|

Long mean TTFT6.500979->6.657510s (+2.41%), total latency
13.956886->9.973728s (-28.54%), 121 output tokens exact; dispatches
175457->177689 (+1.27%). Decode against long history is the large win,
not prefill. Candidate admitted device/host inventory matches state test.
Retain direct explicit policy as a tested implementation checkpoint;
ordinary selector unchanged pending wide serving, geometry and lifetime
qualification, and final assembled full gate. No physical CUDA result.
Artifacts: tmp/zg-direct-compact-integration/{integrated-v3.patch,
integrated-v4.patch,selector.patch,witness.patch,gate-v4.log} on L5;
state-v3-2b.log, ragged-v3-2b.log, abba-v3.log, abba-v4.log,
repeat-v4.log and raw JSON on X2. Selector/witness overlays are
qualification-only and not committed.

## 10 Dec — X2-07: initial direct compact page primitive (historical, superseded above)

At the initial operator checkpoint, accepted runtime remains35c8d9d6, handoff8fe5ed69. Direct page-aware
append/attention implemented on L5, tested using a reversible overlay
on X2 (9 Dec UTC). Existing immutable planner and original resident
submission own all page reads, partial-page COW, private writes and
retirement. No contiguous active-prefix staging, new canonical cache
or new physical ownership scheme. Append reuses original BF16 kernel
on changed page-pair views; no copy of inherited complete pages.
Actor-local indirect table consists of actual K then V page addresses
(16B per page pair), with checked views/service/ranges, backing guards
and ordinary write scope; capture refused. Native ordered QK/PV
reuse existing reductions, causal mask, optional Q packing and
normalization; temporal PV resolves page once per 16-token block.
No ordinary runtime selector change. The candidate is not a release
or accepted production phase.

Actual X2 gfx1151 differential, 8Q/2KV, page16, capacity256, finite
14-module catalogue. Comparison against the existing contiguous
compact attention path and expected physical BF16 page contents:

|Frontier|Append tokens|Page-pair append dispatches|Attention incl table transfer|Exact|
|---:|---:|---:|---:|---|
|15|15|1|4|yes|
|18|3|2|4|yes|
|32|14|1|4|yes|
|33|1|1|4|yes|
|128|95|6|11|yes|

All full physical pages including +0 tails, outputs, sticky status
and inherited full page identities exact; covers partial/boundary
append, decode, ragged and packed-Q/temporal-PV calls. The finite
witness `actual_direct_compact_paged_attention` passed (20.13s).
L5 test compilation `cargo check --locked --offline -p
zerogravity-gpu --features qwen-source-qualification --tests` passed;
X2 release test compilation passed (36.24s). Initial compile errors
corrected. No full gate or model/serving/performance result for this
candidate. Existing contiguous selection and historical measurements
below remain authoritative.

L5 retained source patch `tmp/zg-direct-compact-pages/candidate-v2.patch`
SHA256 `9f5fd7c33f25ff001f481f0cb45922347fa546651cede1cba37952c873fb788e`;
L5 `check-tests-v2.log` and mirrored X2 `physical-v2.log` in the same
folder, physical SHA256
`03926e4abf23f060ad33d3dc2b9450a3855276958ef0ecbbc57112a9975159b2`.
X2 retains its test executable and build log; overlay reversed,
HEAD8fe5ed69 clean, GPU idle. No owned jobs left active. L5 retains
uncommitted candidate plus unrelated pre-existing AGENTS.md change.
No accepted code commit or new bundle yet.

Next integrate with original cold admission and prepared native
catalogue, singleton/ragged execution and actual root publication.
Enforce aggregate host/table/guard accounting for all concurrent
domain/member bindings rather than allowing an insufficient shared
host charge. Check six-head shape, fault/retirement, real-state
witness and targeted native serving; evaluate page geometry, per-page
append launches, table transfer and bound-address construction cost.
Do not select solely on operator exactness. Keep existing accepted
path and unchanged evidence; then continue X2-07 onward as specified
in the owning model-execution TODO.


## 9 Dec — X2-07: skip certified zero KV suffix on reused backings

Control d7c78192. Keep contiguous canonical compact BF16 roots and
independent private candidates. Existing CUDA paged bridge gathers into
contiguous staging, so selecting it on HIP would not remove prefix
movement. First remove unnecessary full-capacity tail writes without
changing canonical physical +0 tails.

A whole pooled recurrent-state backing can retain the earliest byte
of its known zero suffix (full extent = unknown). Original exclusive
Write admission consumes this proof before enqueue. A status-validated
completed private output, checked against its exact Ready lease, can
renew it before exposure to any other writer. Fresh/unpooled/unknown
backings use full writes; abandoned/failed/uncertain writes do not
renew it. No transfer of initialized flag, logical generation, lease,
root or publication authority. Initial complete root clear also
certifies zero. No new cache, allocation class, wait, kernel or
device scratch. Existing shared compact append writes through the
maximum of actual frontier and candidate's dirty extent. Each cohort
member has its own checked extent, grid covers largest needed extent;
inactive suffix is already physically zero. Other F32 paths unchanged.
Active prefix is still copied/validated; no COW/page or root-clear
speed claim. Keep existing independent retirement/withheld semantics.

Existing actual 2B R256 and0.8B R128 full-state/logit/following-decode
witnesses all7 exact, same native capacities and admitted bytes.
2B C2/4/8 plus singleton and0.8B C32 existing actual ragged oracle
pass, full/compact and withheld. Initial Clippy nested-if lint fixed;
final source/GPU gates pass. No new permanent fixture; reuse existing
witness and runner. Final source differs from first physical candidate
only equivalent guard syntax. Retained direct prefill diagnostic
2B Long6.536123->6.450409s, Everyday.213217->.209590;
0.8B Everyday.208395->.195195, Standard.427879->.403835.
Single direct observations, not matched end-to-end speed claims.

Fresh native serving24GiB/context18432,2B R256 ABBA (two/arm),
0.8B R128 A/B (one/arm). All24 timed requests exact complete
IDs/prompt/output/usage/finish, no errors/refusals. TTFT seconds
and effective delivered rate:

|Model/profile|TTFT A->B|tok/s A->B|
|---|---:|---:|
|2B Micro|.035691->.034293|39.95775->42.8527|
|2B Short|.045079->.044473|41.15635->43.93925|
|2B Everyday|.218534->.213079|33.44265->36.211|
|2B Long|6.637236->6.592696|8.56225->8.6456|
|0.8B Micro|.024426->.022721|54.579->60.4033|
|0.8B Short|.031459->.029393|56.7728->62.133|
|0.8B Everyday|.212004->.199389|45.5927->50.8542|
|0.8B Long|6.557370->6.411322|11.5795->11.7457|

Dispatch counts unchanged; no extra device allocation. 2B Short
+6.76%, Everyday+8.28% rate. 0.8B Short+9.44%, Everyday+11.54%
(single pairs). Long smaller gain as most of the capacity is active.
All6 serving processes retire. Actual 2B model7199914676B,0.8B
4825074356B, same root/reserve/host/weight charges as control.
Final same-pool 2B Long16386 then Short122 replay: both
complete state/logits/following decode exact, physical +0 tail
retained across backing reuse; direct6.441564s/.043693s. Final
27B R128/context2560/75GiB all3 original full-state witnesses
exact, model58015994548B, root326631424B, host15592868636B,
same resident weights and original admission. Direct Short
.431081s, Everyday3.214434, Standard6.694492; no new serving
comparison. Run-local dynamic budget type fixed (u64) after
diagnostic compile error; no production change. Both tests retire.
Actual native2B C8/active8/context18432/24GiB warmed ABBA,
Micro and heterogeneous Short, one wave per profile per arm.
All64 timed requests exact complete IDs/prompt/text/usage/finish.
Pooled Micro184.702->222.637tok/s (+20.54%), median p95
TTFT97.387->96.463ms; Short127.441->151.152tok/s (+18.61%),
p95 TTFT541.092->496.504ms (-8.24%). Dispatches3426/54679
unchanged. Actual Micro8 width8 steps in every wave; Short
width8:41,width4:29,width2:35 in every wave (singleton remainder
also unchanged). Both B faster than both A for each profile.
All4 servers retire. This is long-configured short-workload
native A/B, not the earlier context512 vLLM comparison. No
higher-width performance or full matrix claim. All owned
GPU work complete, X2 idle.

Next direct compact page-aware append and attention without the
existing full-capacity staging bridge: existing immutable page table,
private partial-page COW, bounded actual page lease/access bindings
and original completion. Then tiled attention, independently batched
GDN and shape-stable scheduling. Do not introduce another canonical
cache or enable gather/scatter solely to label it paged. No fresh
vLLM, full workspace rerun, new tight-capacity or27B Long fit claim.
Run-local artifacts tmp/zg-kv-zero-suffix.

## 9 Dec — X2-07: canonical compact BF16 KV, direct attention

Control7c3aa372. Native V2 original8Q/2KV and24Q/4KV select the
existing typed BF16 physical state requirement for KV only.
Canonical token-major order, little-endian BF16 word pairs; the
existing logical state/readback, generation, private candidate,
publication and retirement owners are unchanged. Conv/recurrent
and other numerical/geometry routes keep original F32 storage.
Append certifies both new BF16 source words before packing;
copies/validates finite prior pairs and writes the original
canonical +0 tail. No duplicate cache, persistent shadow or
in-place mutation of committed state. Singleton and member paths
share the same append and compile-time compact load. Native
grouped scores read compact K directly, optional query packing;
PV consumes canonical compact V pairs with the original temporal
probability and stripe fold. Portable small-call/member
arithmetic retains its original order. Direct diagnostic logical
readback reuses typed plane conversion/tail validation. Removed
the redundant production transient K/V scratch selector; keep
the original widened/packed primitives and scratch sizing for
other consumers. No prefix copy elimination yet: next use
existing immutable pages/private append tail ownership rather
than duplicate caching.

Existing physical attention differential extended to compact
KV for both geometries (invalid low-bit BF16 producer case still
belongs to append); exact finite outputs, masked overflow, guard
and sticky flags. Run-local existing operator screen, all seven
geometry/frontier cells exact. Old transient packed versus
compact with optional query pack median microseconds:
8Q64rows/128tokens195.92->69.19;128/1024 459.13->449.60;
256/2048 1709.38->1788.86 (small loss);
256/8192 7452.10->7394.12;256/16384 19750.03->19182.28;
24Q128/1024 1286.80->1309.55;128/2048 2759.09->2741.40.
Direct compact without query pack also exact, generally slower
at medium/long; retain as fit fallback. Two history pack launches
and the history-sized scratch eliminated; not a universal operator
speedup. Actual seven small-model full-state/terminal-logit/
next-decode witnesses exact against retained previous results.
Direct2B R256 Long6.757093->6.536123s, Everyday.235853->.213217;
0.8B R128 Everyday.285101->.208395, Standard.461409->.427879.
Single retained diagnostics, not matched service medians.
Actual2B singleton and ragged C2/4/8,0.8B C32 pass existing
full/compact state oracle including withheld work.

At context18432 /24GiB: root473628672->247136256B per root;
four-root reserve1894514688->988545024B (864MiB saved);
2B model8143633076->7199914676B,0.8B5768792756->4825074356B
(both save900MiB including eliminated K/V scratch); host upper
2B16596362012->15010915100,0.8B16595759900->15010312988B.
Resident weights/context budget unchanged. Initial strict Clippy
flag on CubeCL modulo corrected with existing lint convention;
source/GPU gates pass including final removal of dead selector.
Actual small-model paths unchanged by final selector cleanup.
Actual final27B R128/context2560/75GiB all3 original
full-state/terminal-logit/next-decode witnesses exact against
7c3aa372. Model58697568948->58015994548B (-650MiB),
root494403584->326631424B,4-root reserve1977614336->1306525696
(-640MiB); host16767273756->15592868636B. Weights/context
unchanged. Direct Short.435869->.541707s (single negative cell),
Everyday3.260399->3.235241,Standard6.713660->6.736592.
No claimed27B serving improvement; exact state and memory win.
Final original model test retires.
Final native serving, context18432/24GiB,2B R256 ABBA
(two observations/arm),0.8B R128 A/B (one observation/arm).
All24 prompt/text/complete IDs/usage/finish exact, no error/refusal.
TTFT seconds / effective delivered tok/s:

|Model/profile|TTFT A->B|tok/s A->B|
|---|---:|---:|
|2B Micro|.036921->.035293|38.5432->40.1299|
|2B Short|.048204->.045086|38.1487->41.16885|
|2B Everyday|.223971->.224941|31.86635->33.0666|
|2B Long|6.964476->6.798417|8.07305->8.45585|
|0.8B Micro|.026879->.023924|50.4381->55.415|
|0.8B Short|.033028->.031386|53.4855->56.9392|
|0.8B Everyday|.220531->.213159|42.65->45.5652|
|0.8B Long|7.165381->6.594770|10.6944->11.5015|

2B Short effective+7.92%,Long TTFT -2.38%,rate+4.74%,
Long commands176225->175457.0.8B Long single pair TTFT -7.96%,
rate+7.55%, commands276322->274786. Micro/Short commands
unchanged, Everyday2B TTFT near-flat. All6 servers retire;
X2 idle, no new context admission or wide throughput claim.
Accepted architecture: smaller canonical state, lower traffic
and removal of K/V scratch, measured small-model net gains.

No full workspace rerun, new broad matrix or fresh vLLM comparator.
No actual new tight-budget capacity, 27B wide-cohort or Long fit
claim. Keep original page ownership work separate; next address
capacity-wide append/copies using the existing paged-state
foundation, then exact tiled attention and GDN/scheduler plan.
Run-local artifacts tmp/zg-compact-kv.

## 9 Dec — X2-07: six-head native attention for 27B

Control9df3402c. Extend the shared exact packed PV template and
native QK geometry from four to six query heads per KV head for
actual24Q/4KV. Same native/widened/packed paths and existing actual
frontier/row tile selection, no new arithmetic, reduction order
or authoritative KV representation. Static tile dispatch, same
cold catalogue and capacity-aware optional scratch. The original
mandatory R256/large-context reservation remains specific to8Q/2KV;
all new24Q/4KV packed scratch is optional. Other geometries unchanged.

Existing physical full-call differential extended to both geometries;
remove stale exact launch-count assertion on the auto-selected path
(the medium path uses three instead of two launches). Masked overflow,
nonfinite, signed zero, output guards and original KV checks pass.
One run-local operator screen, ten geometry/frontier cells and existing
lowerings, all exact. Complete operator median old->selected:
128 rows/128 tokens1.418->.262ms;128/1024 11.722->1.330ms;
128/2048 26.783->2.700ms;128/8192 134.612->13.364ms.
Last cell is isolated, not actual27B long-context fit.

Actual original27B R128,context2560/75GiB, both arms all active
state domains, terminal logits and next decode exact (same retained
Short/Everyday/Standard digests). Direct prefill seconds:
Short122 .444307->.435869, Everyday1016 4.015574->3.260399,
Standard2042 10.063015->6.713660. Model58685510324->58697568948B
(+11.5MiB transient), host16767273756B, root494403584B,
resident weights53786705920B unchanged. Both retire.
Initial stale test assertion corrected; final source/GPU gates pass
after cold-only fit guard. Physical R128 and small-model paths are
identical to the screened patch; final guard preserves existing
admission on untested larger 27B regions.

Fresh native A/B at same context/budget/region, one warmed
natural-EOS observation per profile/arm. All8 prompt/text/IDs/
usage/finish exact, no errors/refusals. TTFT seconds / tok/s:
Micro .311947->.311792 /3.8059->3.8074;
Short .421221->.403649 /3.8268->3.8277;
Everyday4.123713->3.325908 /3.2293->3.3218;
Standard10.165635->6.845532 /3.1567->3.3275.
Everyday TTFT -19.35%, Standard -32.66%, rate +5.41%.
Micro commands9281 unchanged; Standard263078->265174: latency
win, not a dispatch reduction. Both serving processes retire.
Retained historical vLLM Everyday1.953099s/Standard4.240320s;
current ratios1.70x/1.61x. No fresh comparator or repeated
serving medians. Full workspace not rerun.

No fresh vLLM comparator, 27B long-context fit or wide-cohort
qualification. Next producer-side packed KV and exact tiled
attention, then GDN preparation/shape-stable scheduler. Keep
existing shared primitives; no new benchmark fixture or full matrix.
Run-local artifacts tmp/zg-six-head-attention.

## 9 Dec — X2-07: medium-context native attention and optional packed scratch

Control44199196. Existing native grouped QK/PV/softmax on measured
8Q/2KV geometry: rows>=32, actual frontier>=64; native widened
for frontier<128 or no admitted packing, packed at >=128.
Medium score reuse4 rows widened/8 packed; original16 for frontier
>=4096. Other geometries and cached decode unchanged. No new
kernel; prepare widened and packed alternatives once. Reuse
original disjoint scratch and sticky fault checks. Private packed
Q/K/V scratch grouped in one capacity descriptor. Preserve
existing R256/large-context allocation; for other regions fit
largest complete16-token frontier into remaining device room
after existing root/cohort/weight/padding/SiLU reservations.
Full capacity if it fits, no extra quota or lost ordinary fit;
larger frontier uses existing widened path. No new root format.

Physical existing fault differential and one medium operator
screen (17 capacity/region/frontier cells, 12 existing lowerings,
all exact). Complete operator medians including packing, us:
128/128 at capacity2560: old484.9->packed8-row102.5;
256/1024 at18432: old7180.3->872.2;
248/1016 terminal:6887.2->1140.2;
128/2048 at18432: old grouped5440.7->884.9.
Short native widened64/64 at512:178.0->50.1us.
Seven actual full-state/logits/next-decode witnesses exact (2B
Short/Everyday/Standard/Long,0.8B Short/Everyday/Standard).
Direct2B Everyday.345874->.235853,Standard.510089->.446530,
Long6.855015->6.757093s. 0.8B Everyday.331183->.285101,
Standard.550209->.461409. Single diagnostics.

Native singleton ABBA,24GiB/context18432,2B R256/0.8B R128.
All40 timed requests complete, exact prompt/text/IDs/usage/finish,
no refusal/error. Median TTFT seconds, delivered effective rate:

| Model/profile | TTFT A->B | tok/s A->B |
|---|---:|---:|
|2B Micro|.038333->.037989|37.671->38.618|
|2B Short|.050238->.047916|39.173->39.230|
|2B Everyday|.329813->.223620|29.771->31.872|
|2B Standard|.518762->.455310|29.742->30.183|
|2B Long|6.989025->6.895840|8.065->8.110|
|0.8B Micro|.026709->.026414|50.930->52.487|
|0.8B Short|.035912->.033192|53.453->53.493|
|0.8B Everyday|.320954->.222821|40.574->42.710|
|0.8B Standard|.557413->.455880|39.019->39.469|
|0.8B Long|10.870327->7.188441|9.013->10.669|

2B Everyday -32.2%, Standard -12.2%;0.8B Long -33.9% TTFT,
+18.4% effective rate. Micro commands unchanged. New separated
probability and packing increase forward commands:2B Everyday
25736->25832, Long176171->176225;0.8B Long273976->276322.
Measured latency wins, not dispatch-count wins. Model2B8143633076B
unchanged;0.8B5730519732->5768792756B (+36.5MiB); host/root/
weights unchanged. All8 retire. Historical (not rerun) vLLM2B
Everyday.150225/Standard.371530/Long5.291991s;0.8B
.089684/.249763/4.337919s. Remaining gaps; no parity claim.

Actual11800MiB R128 2B scratch fits partial capacity:
model8078219956B vs total model budget8078229504B (original
8053119668B with rotary). Initial Long10.669169s vs retained
12.307144s (different checkpoint/single sample). Short.047228s,
Everyday.322445,Standard.655862. Keep original16-row reuse
also for long widened fallback; final only affects beyond packed
capacity, not normal ABBA routes. Final10.497003s/6.5368tok/s,
exact complete token IDs/text/usage/finish; all5 initial tight
profiles and final Long match roomy control. Partial packed
frontier12000 tokens, actual beyond-frontier widened fallback.
Both tight processes retire. Single samples, not matched speedup.
Actual2B C8/active8/context512/24GiB native Short ABBA:
all32 timed requests exact across all4 waves (530 outputs/wave),
pooled148.390->148.854tok/s, median p95 TTFT504.976->504.899ms;
near-flat. All4 retire. The existing compare CLI's second slot
named vllm was the native candidate, not a comparator run.
Source/GPU gates passed on assembled candidate; passed again
on final long fallback. No full13 rerun; no new27B physical
scope or complete0.8B Long state witness (complete serving IDs
are exact).
One existing physical differential, one run-local screen, reused
state test and serving runner; no new permanent fixtures. Actual
run logs tmp/zg-medium-attention; not a new evidence framework.
Next 27B 24Q/4KV group geometry, producer-side packed KV and
tiled attention, independent GDN preparation, arbitrary-width
scheduler. Keep main plan and small-gain policy; no broad matrix
restart or silent numerical reassociation.

## 9 Dec — compound recovery: share rotary preparation and widen 27B small projections

Control bce5456d. The old packed Q/gate/K/V head-local consumer has
been superseded by native OrderedRows::attention_qk (already two
launches including trig). Recover the surviving duplication instead:
same positions, original immutable frequency/table and 64 rotary
dimensions across all attention layers. Native V2 reserves its
existing TRIG scratch slot for region_rows*64 FP32 words (at least64
rows, also covers up to64 ragged members). Invocation-local readiness,
never persistent cache, reuse only across the validated same call/
member span; aligned prefill broadcasts its original span. The old
portable route unchanged. No new root, allocation owner or arithmetic;
first trig launch performs original sticky fault checks. Planned
trig launches per forward6->1 for0.8B/2B,16->1 for27B.
Actual 2B R256 model8143567796->8143633076B (+65280);
0.8B R128 5730487220->5730519732B (+32512). Host upper/roots/
resident weights unchanged. All7 direct original state/logit/next
decode witnesses match previous accepted control exactly (2B
Short/Everyday/Standard/Long,0.8B Short/Everyday/Standard).
Direct 2B Long6.946787->6.855015s, Everyday.327999->.345874s;
0.8B Everyday.317114->.331183s, Standard.550341->.550209s.
Single sequential samples; not reliable per-profile performance claims.
Existing actual native ragged differential passed2B C2/4/8 and
singleton,0.8B C32 (31/47 original prefixes,two steps,all domains,
full logits and compact packet, withheld work). Relevant source/GPU
gates passed. Transfer of the planned new benchmark Python runner
was blocked by a tool safety check; did not retry the blocked transfer.
Existing state test and existing comparison CLI used instead.

Stock pointer-array BF16 pair recovery: run-local isolated native HIP
operator screen (same original pitches, independent equal matrices,
no trained weights or address readback). Each mode compared complete
compact output planes to separate stock TN. Mode1 includes one
device pointer-table init, excludes actual flight PageGuard/setup
overhead. Mode2 is original native vector pair, already selected for
small2B/0.8B and tiny27B. Warm repeated device-event medians, us:

| M x K, input rows | Separate stock | Stock pair + table | Native pair |
|---|---:|---:|---:|
|16x1024,N8|47.286|26.552|4.690|
|16x2048,N8|78.115|40.596|6.850|
|48x5120,N8|190.688|98.755|13.202|
|48x5120,N32|192.700|94.875|13.467|
|48x5120,N64|182.745|94.329|13.542|
|512x1024,N32|48.409|27.954|6.790|
|1024x5120,N32|202.157|104.917|42.866|
|1024x5120,N64|204.720|105.872|79.105|
|3584x1024,N8|70.571|75.288|--|
|3584x1024,N32|70.516|75.618|--|
|3584x1024,N64|70.798|75.616|--|
|17408x5120,N32|1801.319|1693.330|--|
|17408x5120,N64|1824.491|1704.834|--|

All19 measured shape/width stock pairs exact, native alternatives
exact when exercised. Additional 27B M48 and1024,K5120,lda5184,
N1..64 each (128 geometry cells), mixed exponent/signed-zero/
subnormal finite input set: both native output planes exact to
stock for every cell. No claim for N>64 or arbitrary providers.
Recover existing VectorizedK128 route for these two authenticated
27B geometries up to64 rows (original 64-row reference partitions
remain respected; >64 stays provider). No new kernel/catalogue/
allocation. Actual original Qwen3.8-27B C16 at context512,86GiB:
ragged31/47 two decode steps, aligned reference controls, full
logits and compact packet, withheld state all pass, model charge
64797760576B; clean retirement. This is intra-candidate ragged
equivalence plus isolated cross-implementation arithmetic,
not a cross-binary complete27B state digest. Combined source/GPU
gates pass. Small-model scopes unchanged from trig-only selection.

Actual native-to-native ABBA Qwen3.8-27B C32,active32,
context512/86GiB,8 repeated real corpus prompts per32-request
wave, cap8, distinct warmup, exact inputs and complete provider IDs.
All128 timed requests agree in raw prompt/text/IDs/usage/finish;
all4 waves produce8 complete width32 groups and256 output tokens.
Pooled effective rate43.437066->43.846895tok/s (+0.94%);
median p95 TTFT2.953511->2.964393s (+10.88ms/+0.37%).
A rates43.7659/43.1131; B44.1263/43.5710: overlapping samples,
small positive observed pooled change, not a robust isolated speedup.
All4 providers retire. Both are native; existing compare CLI's
second slot named vllm is only the candidate label, not a vLLM run.
No new current comparator claim. Small2B C8/active8/context512/24GiB native Micro ABBA,
same real corpus and cap8, all32 measured requests exact across
four fully aligned8-step waves and all4 retire. Pooled rate
232.418073->228.255207tok/s (-1.79%); median p95 TTFT
81.064675->85.750364ms (+4.69ms/+5.78%). A rates231.4101/
233.4349; B225.5412/231.0353. Keep the negative cell. Select
the small architecture improvement (same trig work once per
invocation and fewer dispatches; no arbitrary shape-dependent
regeneration) under the user compounding rule, not a claim of
small-model speedup. Reassess if a sustained relevant regression
appears in subsequent actual main-plan benchmarks. All8 serving
processes and earlier physical tests retired, X2 idle. Source/GPU
gates passed on final combined batch; full13 not rerun this slice.

Do not restore stock pointer-array path for already faster native
small matrices or slower0.8B FFN. For remaining27B large FFN pair
N32/64 signal -6.0/-6.6% operator time incl table; recheck against
native cyclic full-K widening and actual original flight guards,
not a full-model gain. Prior complete-head GDN fusion still
superseded/lost wide occupancy; no new consumer. Resume main
attention/general producer-reuse and arbitrary-width decode plan;
keep CUDA-specific recovery and deferred stock large-pair signal
in owning plan. Raw X2 logs, L5 scripts/patches under
tmp/zg-compound-head. No new permanent fixture.

## 9 Dec — compound recovery of exact attention and projection primitives

Control c97864be (selected idle fill in both arms). Restored compiler-
visible packed QK explicit FMA and packed/temporal PV separate RN mul/add
(no contraction/reassociation), original reduction/fault behavior. Narrow
singleton two-activation-tile weight reuse on authenticated original
linear stock shapes and pitches,33..128 only when Stock region>128;
Reference64 limited to64 and partial region. Do not enable on cohorts. Recovered paired compact
placement of adjacent dense siblings using two distinct aligned views of
the existing accumulation arena, only if both fit and no native pair or
direct route applies. Same cold prepared catalogue/flight, no allocation,
authoritative state or projection arithmetic change.

Existing physical attention/fault/guard, paired placement, native WMMA
and fused gate/up differential passed. Fresh direct full-state/logits/
following decode A/B, 2B R256 Short122/Everyday1016/Standard2042/Long16386
and 0.8B R128 Short/Everyday/Standard: all7 exact. Long digest
30a85046e8203028063963f5812f9aa8ff30732e2bc214bea267bc4c2badc8de.
Direct2B Short.069299->.068299, Everyday.369539->.327999,
Standard.515679->.513452, Long7.238194->6.946787s. Single direct
samples, not isolated component or matched serving speed claims.

Actual native singleton warmed ABBA,24GiB/context18432, one request/
profile/load, all36 complete IDs/prompt/text/usage/finish exact,
zero errors/refusals,8 clean retirements. Median TTFT seconds,
effective output rate, physical forward command counts:

|Model/profile|TTFT A->B|tok/s A->B|Dispatch A->B|
|---|---:|---:|---:|
|2B Micro|.037234->.038227|38.4217->38.3647|3513->3513|
|2B Short|.049826->.050440|39.0822->39.1103|17589->17547|
|2B Everyday|.326939->.328322|29.8474->29.6867|26073->26001|
|2B Standard|.524638->.520651|29.5977->29.6932|63323->63179|
|2B Long|7.347441->7.027043|7.83025->8.0365|178253->177101|
|0.8B Micro|.025868->.026118|51.9079->52.5105|4535->4367|
|0.8B Short|.035732->.035394|53.1483->53.0099|29453->28421|
|0.8B Everyday|.321582->.321084|40.5011->40.5439|50231->48491|
|0.8B Standard|.561354->.562049|38.8805->38.8527|139439->134591|

2B Long TTFT -4.36%, effective rate +2.63%, latency15.4524->15.0549s.
Both candidate Long samples faster than both controls. Short/medium
and small-model service near-flat;0.8B dispatches -3.48..3.70% with
no new allocations. No isolated attribution of individual changes.

Wide ABBA context512/active32/24GiB, 2B+0.8B, Micro C8/C32 four
waves/arm, Short C8 two/arm:40 waves/704 requests, all complete.
339/352 B requests with matching observable width/frontier histories
exact all IDs/hashes/usage/finish,13 unmatched; no claim of full
shape-invariant equivalence. Both arms all Micro waves fully aligned.
Pooled tok/s and median p95 TTFT:
2B MicroC8 232.932->233.764,79.428->79.360ms,3484->3466 dispatches;
C32 366.480->369.179,311.093->307.668ms,4602->4566;
ShortC8 148.180->148.155,500.946->501.319ms,55470->55398.
0.8B MicroC8 294.417->298.905,65.075->63.451ms,4416->4272;
C32 470.316->471.738,234.718->234.929ms,4896->4728;
ShortC8 175.165->175.325,340.818->342.163ms,91208.5->87325.5
dispatch medians with differing shape histories. All8 wide processes
retired. No new vLLM comparator; retained fresh2B Long5.292s reference
ratio1.328x, not current matched parity.

Other retained candidates screened against CURRENT selected operator:
old fused gate/up (current streaming vector pair + native table SiLU)
D1 210.366->259.300us, D4 208.422->259.960, D8 209.361->259.654;
all exact, three rotating6144x2048 pairs, warm matched events.
Two-pass RMS width128 now loses to native direct: groups1024
18.799->43.098us,4096 34.399->140.482,6016 46.855->195.447,
16384 117.909->498.374. Exact. Bounded portable Gram now loses
against selected IEEE path; heads128 74.798->203.435us and512
129.836->1046.912;16 cold-first events dominated, retained not
a warm comparison. All exact. Keep primitives, do not restore
superseded selectors. These are current operator measurements,
not whole-model losses for every possible future consumer.

Broad reuse first tight11800MiB R128 candidate Long14.655s vs
historical12.323s and fewer commands; full-R128 reuse not a good
default. Excluding full regions restored matched Long12.280572
->12.256827s (single pair), but Short.050118->.067945s and
rate39.1573->38.4408. Keep measured small wins without this
uncompensated tight Short penalty: final Stock reuse requires
prepared region>128, Reference64 <=64/partial region. Normal
2B R256 and0.8B R128 and both wide scopes unchanged by correction.
Final physical11800MiB R128 replay (one candidate sample against
the fresh control above): all3 complete IDs/prompt/text/usage/finish
exact. Micro38.144->37.821ms, Short50.118->50.838ms,
Long12.280572->12.307144s; rate37.662->37.6438,
39.1573->38.9556,5.9621->5.9511. Dispatches3513 unchanged,
17589->17547,221161->215785. Final tight fallback essentially
flat; no claimed speedup from single samples. Model8053087156B,
host16596362012B, roots/weights unchanged. Normal2B model8143567796B,
0.8B5730487220B, unchanged host upper/resident/root inventories.
All4 tight candidate/control processes retired cleanly.
Full13 workspace phases passed on broad assembled batch; relevant
source/GPU phases passed on partial-region-only narrowing and
again on final Stock region>128 selection.
No additional permanent fixtures. All L5 source/scripts and X2
raw records under tmp/zg-compound-recover. Retain broad patch
and binary only as run-local evidence. 27B fresh physical scope,
remaining head-prep/stock pair and CUDA-dependent screens remain
open; no generalized performance claim. Next recover remaining
surviving cheap producer/rotary edges, then medium attention
and architectural roadmap.

## 9 Dec — compound gains: bounded idle-ingress fill

User re-evaluated the earlier rejected bounded-fill scheduler: modest
wide-server singleton latency is acceptable for higher aggregate
throughput. Exact previous seven-source-file candidate restored,
optional shared InitialFill quiet2ms/deadline24ms from first dequeue,
only initially idle HIP source fused-wave route. No wait in sequential
cohort0 or live-decode/finite/restored-prefix paths; original queue,
admission, arithmetic, publication and resource owners. Existing
112-wave ABBA/2488 requests: pooled 2B C32 Micro338.98->370.12tok/s
(+9.2%), 0.8B C16 361.78->401.78 (+11.1%), C32 411.93->473.39
(+14.9%), C64 404.91->413.93 (+2.2%). Wide-server C1 TTFT
32.78->36.48ms (2B),21.47->24.24ms (0.8B); 0.8B Short C8 pooled
181.32->171.83 with output variation. All original cells retained.
Same observable width/frontier-history reanalysis:1201/1244 B
requests match control histories, all exact IDs/prompt/text/usage/
finish,43 unmatched. Baseline itself exhibits shape-associated
variation; no demonstrated same-history mismatch, not proof of
shape-invariant states. Track first arithmetic divergence independently.
Additional actual27B A/B Micro C1/8/64 at active64/86GiB/context512:
all146 exact, same dispatch14337/13850/81898, C8/C64 all8 full-width
steps per wave. Both retire; rate essentially flat, single pair,
no speed claim. All owned GPU work retired. Full13 workspace phases passed on
exact restored source; existing physical evidence reused. Prior raw fill records
and candidate binary in tmp/zg-parity-localize; L5 smoke in
tmp/zg-compound-gains. New compounding policy in repo-specific
AGENTS.md; detailed [review](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md).
Reopen small positive scoped candidates, not broad losing selectors,
then combine compatible changes with medium attention and architecture
work. No requirement to finish exhaustive matrix or prove large
standalone gain per helper. Preserve exact numerical/ownership/fit
contracts and separate unqualified scopes.

## 9 Dec — physical parity localization and architecture reprioritization

[ROCm parity architecture](ROCM_PARITY_ARCHITECTURE_2026-12-09.md): fresh
actual native/vLLM kernel traces at short, medium, Long and C8/16/32.
Long attention subtotal3.930s vs vLLM1.278s; Everyday old score/PV
121.128ms vs vLLM attention-name7.667ms. Native C8 Micro GPU sum
223.390 vs268.974ms; C32 566.155 vs441.223ms even fully populated.
Initial fill A/B 112 waves/2488 requests: pooled C32 +9.2% 2B/+14.9%
0.8B, but singleton latency, Short loss and pre-existing shape-associated
output divergence. Candidate not selected. User requests focused work,
not broad matrix completion. Runtime unchanged. Prioritize attention
fast-path reach, producer-side packed KV, shape-stable ragged/refill
scheduling, independently batched GDN preparation and compact decode.
## 9 Dec X2-07 — fresh three-model benchmark, partial matrix checkpoint

Runtime unchanged: `5c24b894`. X2 gfx1151, original BF16 snapshots,
pinned vLLM 0.33.0, same raw prompts, greedy natural EOS, prefix reuse
disabled. Five established realistic profiles; offered C1/2/4/8/16/32/64.
Single measured population per cell, warmup up to eight output tokens.
Fresh results are observations, not a new paired optimization acceptance.
C1 small models: 24 GiB/context18432/active1; 27B: 75 GiB/context2560.
Wide Micro/Short: context512; 0.8B active64 and 2B active32 at 24 GiB,
27B active64 at 86 GiB. C1 wide-server cells are distinct configurations.

85 completed observations, 924 requests, exact input lengths, no completed
cell errors/refusals. Unique native 45/105, vLLM 36/105, paired 36/105.
11 providers retired; GPU idle, no KFD owners. 27B Short C16 hit the
checkpoint time deadline (16 timeout errors), not a device-fit refusal.
No throughput/TTFT result for incomplete cells. No full-matrix claim.

Fresh singleton TTFT seconds / delivered tokens per second (ZG / vLLM),
Micro, Short, Everyday, Standard, Long in order:
- 0.8B TTFT .025762/.031636, .036203/.032537, .322916/.089684,
  .559022/.249763, 11.07109/4.337919; rate 52.5514/89.8557,
  53.0857/111.8591, 40.4673/85.0896, 38.8339/65.5351, 8.9277/13.4041.
- 2B TTFT .037518/.037458, .050536/.039944, .328820/.150225,
  .525148/.371530, 7.403127/5.291991; rate 38.0127/46.5604,
  39.0089/50.5668, 29.7917/40.8505, 29.5807/35.1886, 7.8383/9.9146.
- Qwen3.8-27B TTFT .32524/.30019, .42747/.34900, 4.14519/1.95310,
  10.29678/4.24032; rate 3.7822/3.9771, 3.8119/4.0454,
  3.2214/3.6246, 3.1429/3.4891. Long unmeasured.

2B C32 Micro rate 237.9137/516.7566, TTFT .433028/.234782;
Short 326.3578/542.9029, 1.270874/.872097. 0.8B C64 Micro
347.5789/974.9700, .810789/.306762; Short 403.5287/1111.2049,
1.898192/1.312223. 27B native Micro C64 36.8662, 8.229865;
Short C8 12.8705, 7.756509. Output lengths diverge in several Short
populations; raw observed rates retained, strict matched-work speed
ratios withheld where the existing 20% rule fails.

Historical vLLM raw identity comparison: exact-profile 2B C1 inputs,
output hashes, counts, finish reasons match retained December results.
Long TTFT 5.380354 (8 Dec), 5.444231 (earlier 9 Dec), 5.291991 fresh;
rates 9.9347, 9.7751, 9.9146. Fresh native/vLLM Long ratio 1.399x.
Do not interpret single-sample/warmup variation as a regression.
C32 Micro older vLLM median 520.6837, .231350 vs fresh 516.7566,
.234782; Short 540.86165, .801708 vs fresh 542.9029, .872097.
Exact input identity, output identity differs at concurrency.
Legacy 47+3 observations are separate, not matched fresh checks for
0.8B or 27B. No universal historical consistency claim.

Raw `tmp/zg-fresh-matrix-20261209/matrix.jsonl`, per-configuration
JSON and lifecycle receipts on X2; L5 authored runner and summarizer
in the matching tmp directory. User-facing HTML/CSV exported separately.
Next (superseded by user direction below): do not finish remaining 69
paired cells as a condition of optimization. Target discriminating
performance experiments instead. Keep 27B CUDA and desktop separate.

## 9 Dec X2-07 — paired inverse application and native GDN arithmetic

Actual original2B Long16386 R256 substage screen: exact complete
state/logits/next-decode witness; direct7.628216s with profiling.
Sampled ten actual regions, integral over64 full regions:
GDN1.571786s (prior coarse1.353104s; fine-event overhead, not a
regression comparison), solve.367979, coeff.206234, Gram epilogue
.192958, decay.118974, prior GEMM.109107, Gram.099601, QKV.099340,
state GEMM.075384, RMS.070582, core GEMM.057697, gate.048763,
state epilogue.044892, prior epilogue.042645, core epilogue.037630.
Not exhaustive device busy time. L5 tmp/zg-gdn-substages profile
overlay and replay; X2 profile.log.

Shared PanelPair retains provider TRTRI and packed inverse pitch128;
disjoint RHS column tiles own all64 rows, reuse factor for both
128-column RHS, original sequential K64 FMA and +0 epilogue.
All reads complete before in-place writes; no new workspace.
Physical gfx1151 supplied-factor TRSM-EX reference: all56 candidate
cells (7 tiles x16/32/48/128 heads x2 finite mixed-exponent input
sets including subnormals/cancellation/signed zero) exact.
Selected 32x16_4x4 apply-only medians, pair microseconds:
16 30.679->16.479; 32 45.119->20.840; 48 61.559->24.480;
128 132.476->47.879. Factor generation unchanged. Native selection
only for qualified ordered_f32 factored singleton heads16/32/48;
other routes retain provider methods. Initial standalone diagnostic
loader failure repaired only generated executable interpreter/rpath,
not host settings. L5 tmp/zg-paired-solve; X2 screen.log.

Native V2 coefficients reuse the original SLEEF softplus schedule
and existing IEEE add/mul/fused operations for finite operands;
division/correction and exceptional portable fallback retained.
Native negative exp uses original MKL HA normal-range schedule;
rare/underflow portable FP64 retained. Native decay_rows and
Gram-decay epilogue retain masks, signed zero, sticky status;
original bounded exp primitive remains. Existing complete padded
Gram/fault and coefficient private-stage differentials pass.
Source/GPU feature gates pass; no full workspace rerun.

Actual full Long direct7.481749->7.168928s; exact full witness
30a85046e8203028063963f5812f9aa8ff30732e2bc214bea267bc4c2badc8de.
Matched native ABBA original2B C1 R256 context18432 24GiB, one
measured request/profile/arm, all12 complete IDs/text/prompts/usage/
finish exact, no refusals/errors. Median TTFT micro32/8
39.087->37.522ms; short122/43 52.290->49.558ms; Long16386/121
7.548425->7.230382s (-4.21%); both B faster than both A on Long.
Long effective offered-window output rate7.7722->7.93195tok/s;
latency15.566959->15.253261s. Dispatch micro3531->3513,
short17625->17589, Long182879->178253 (-4626). Required device
model8143567796 bytes, host upper16596362012, root/weights/context
unchanged. Tight11800MiB R128 actual fit8053087156 unchanged;
all3 exact complete IDs vs previous tight, no errors/refusals.
Tight Long12.621201->12.323186s (single sample, not ABBA);
dispatch225787->221161. All jobs retired, X2 idle.
L5 tmp/zg-gdn-native selected.patch/gate.log/replay scripts;
X2 gram.log/coeff.log/state.log/abba.log/tight.log and JSON.
Historical vLLM Long5.443s; remaining gap1.787s / ratio1.328x.
No fresh comparator, broader model/cohort benchmark or isolated
end-to-end attribution of the combined changes. Post-selection
stage profile deferred to next phase; reuse existing observer.
Continue substantial exact attention/producer reuse and remaining
GDN/FFN costs, then broader models/cohorts. Avoid marginal repeats.

## 9 Dec X2-07 — wave-uniform packed attention and temporal P

Following the SiLU selection, actual Long attention dominated the
sampled stage integral (4.463s of8.163s). Three isolated screens
on X2, same 256-query8/2 geometry, exact output and existing fault
differential including tail, nonfinite V and masked dot overflow:
- Certified BF16 FMA: nonzero |V| in [2^-32,2^32], |P| in
  [2^-100,1], products exact FP32 (least bit >=2^-146);
  preserve signed zero, original stripes and separate RN fallback.
  Certify V during packing, P at probability producer; no new
  numerical approximation. 16K PV8.139->7.671ms, complete
  attention23.691->23.285ms; gain too small for extra certificate
  storage/reset and branches. Retain full run-local implementation
  in tmp/zg-pv-certified; no production selector.
- Temporal P: in-place complete 16-token stripe-major tiles,
  widened or packed BF16. Same original probability rounding and
  score pitch, read-before-permuted-write barrier, four original
  temporal steps per uniform vector load. At8K whole10.079ms,
  uniform-index only9.908, widened temporal1-row9.000,
  widened temporal2-row8.910; at16K22.998,21.722,21.628,21.569.
  Packed temporal P slower at16K; wider widened tile marginal.
  Both exact and retained without selection.
- Packed QK wave-uniform token coordinate and PV wave-uniform
  stripe coordinate. Combined screen, no static-head specialization:
  8K10.1925->8.5875ms,16K23.2305->20.978ms (15.7%/9.7%).
  Four-head unroll little extra benefit; retain run-local variant.
  All screen cells exact; no attribution to isolated arithmetic
  alone. Retained overlays/scripts in L5 tmp/zg-pv-temporal,
  tmp/zg-attention-uniform, corresponding X2 screen.log/fault.log.

Selected shared attention_wave() native scalar address lowering on
packed QK/PV, and widened temporal P for complete 16-token tiles
on existing packed V route; original token-major fallback for
incomplete tiles and nonpacked routes. Prepare both producer and
consumer at cold catalogue, not runtime compile. Packed P and
wider row temporal primitives remain available. Original QK FMA
tree, probability and output BF16 boundaries, separate PV RN
mul/add, stripe fold, all status, authoritative KV and private
flight unchanged. No additional scratch, root or dispatch.
Assembled physical differential passes (existing test plus two
complete-tile fault cases). L5 source/GPU feature gates pass.

Actual original2B Long16386 direct7.481749s vs prior8.312588s
(-10.0%), complete state, terminal logits and next decode exact.
Matched warmed native ABBA C1/R256/context18432/24GiB:

| Input/output | TTFT control -> candidate | Effective tok/s | Dispatches |
|---|---:|---:|---:|
|Micro32/8|39.353 -> 39.412ms|37.784 -> 38.288|3531|
|Short122/43|52.882 -> 52.683ms|38.977 -> 38.899|17625|
|Long16386/121|8.246578 -> 7.543426s|7.434 -> 7.775|182879|

All12 complete wire token IDs, prompt/text hashes, usage and finish
exact, no errors/refusals; both candidate Long runs beat both
controls. Long TTFT -8.53%, effective rate +4.60%, latency
16.2763->15.5608s. Historical optimized vLLM5.443s ratio1.386x
(not fresh comparator). Model bytes8143567796, host16596362012,
context4GiB, roots/weights unchanged. Actual11800MiB selects R128,
model8053087156B unchanged; all3 outputs/dispatches exact vs
retained tight control. Long12.6555->12.6212s single samples
(no matched speed claim). All5 servers retire; no additional fit
or broader model/cohort claims. L5 tmp/zg-attention-temporal-selected
selected.patch/gate.log/profile.patch and scripts; X2 fault.log,
state.log, abba.log/tight.log and per-request JSON.
Post-selection actual Long split profile exact, direct7.533772s;
same ten-region interpolation over64 full calls, terminal2 excluded.
Attention3.782349s (prior4.462585, -15.24%), GDN1.353104,
other projection.703876, FFN1.031762 (activation.039190,
gate/up.675514, down.303382, pack.013675), convolution.065852,
remaining.482911; total7.419854s. Sampled stream-event estimate,
not exhaustive kernel busy time. Attention still51.0%; GDN next
largest individual stage. Investigate actual GDN substages and
material attention algorithm/data reuse rather than re-running
marginal instruction screens. Remaining2B gap to historical vLLM
2.100s, so further exact work needed before parity. Other models,
wider cohorts and a fresh comparator remain open.

## 9 Dec X2-07 — device-initialized SiLU table and native packed FFN

Actual Long R256 FFN split localized1.156755s to activation. Existing
lookup was not selected: diagnostic mandatory host16393954076B,
limit17179869184B, current reservations2547269209B, device headroom
13436527692B, immutable fit and host FP environment both true;
after optional host table reservation, remaining quota below full
conservative mandatory envelope. Do not remove this guard or assume
all current reservations overlap the model inventory. Generate the
same immutable 256KiB table in its original admitted device allocation
using the shared exact source SiLU kernel. No host table staging,
host FP-mode dependency, new lease authority, or loosened host limit.
Cold V2 catalogue includes the table producer only if device fit
allows; initialize through original owned write/completion. Other
numerical profiles and no-fit arithmetic fallback unchanged.
Retain shared host reference table generation. Compact FFN uses
existing IEEE/RNE multiply for finite BF16 operands with original
exceptional arithmetic; keep both source BF16 rounding boundaries.
Existing table differential checks all65536 words exactly including
invalid slots; existing compact FFN sticky fault and output differential
passes for lookup and direct arithmetic. Isolated256-row6144-wide:
direct portable705.819us, existing lookup40.492us, IEEE lookup
17.875us (32 lanes; 64/128/256 no material gain). Preserve portable
variant. Initial operator screen retirement guard saw idle VRAM
fall from259776512 to250830848B; no KFD owner/busy work, both tests
passed; corrected diagnostic idle criterion to accept lower than
prior idle floor while still requiring zero busy/KFD owners.
Actual original2B Long16386 direct8.312588s vs diagnostic control
10.513955s, complete state/logits/next decode exact.
Matched warmed native ABBA same C1/R256/context18432/24GiB:

| Input/output | TTFT control -> candidate | Effective tok/s | Dispatches |
|---|---:|---:|---:|
|Micro32/8|44.543 -> 39.139ms|36.016 -> 38.333|3783 -> 3531|
|Short122/43|67.747 -> 52.632ms|36.549 -> 39.019|19173 -> 17625|
|Long16386/121|10.479670 -> 8.258171s|6.500 -> 7.426|187235 -> 182879|

All12 requests exact IDs, text hash, prompt, usage, finish;
zero errors/refusals, four exits0 and clean retirement. Long TTFT
-21.20%, effective tok/s +14.25%; historical vLLM5.443s ratio1.52x.
Model required8143305652->8143567796B (+256KiB); host upper,
context, resident weights and roots unchanged. Shared lookup also
enables previously qualified gated/cached paths; combined gain,
not attribution solely to packed FFN multiplication.
Actual11800MiB selects R128, model8053087156B (+256KiB);
all3 outputs exact to retained tight control, Long14.765->12.656s
(single sample), dispatches230143->225787. All5 servers retire.
L5 source/GPU feature boundary gates passed; no redundant full13
run for this scoped GPU change. Physical actual-model scope is2B C1;
no new 0.8B/27B or wider cohort benchmark claim. X2 tmp/zg-ffn-native
state.log, abba.log, tight.log, table.log, fault.log, screen.log
and per-request JSON; L5 gate.log and run-local overlays.
Post-selection actual Long split profile exact, direct8.422469s;
same ten-region interpolation over64 full calls, terminal2 excluded.
Attention4.462585s, GDN1.363689, other projections.728855,
FFN1.047576 (gate/up.683845, down+widen.309807,
activation.039977, pack.013946), convolution.066986, rest.493996;
total8.162686s. Compared to prior same split profile, activation
1.156755->.039977s, convolution.880700->.066986s, GDN
1.643430->1.363689s. These are sampled stream-event estimates;
not exhaustive kernel busy time. Attention now54.7%, largest
remaining target; GDN and projection/FFN next. Prior direct
measurement of admission refusal was recorded above; profile.log
now contains the post-selection split replay. Retained L5
admission.patch/selected-profile.patch and replay scripts.
Next investigate material exact attention reuse/producer packing
and recurrent GDN costs, then wider/other models at relevant
actual fit; no repeat of marginal instruction scheduling screens.

## 9 Dec X2-07 — selected packed QK and parallel maximum

Recovered exact nine-file candidate from the 45f7933e handoff;
no reapplication on L5. Existing 13/13 gate and physical attention
screens reused unchanged. Release-built actual original2B R256
Long16386/context18432 witness passes: direct prefill10.422544s
(previous direct11.963995s), complete terminal logits, all state
domains and next decode exact to the accepted witness.
Matched warmed native ABBA, same original BF16/tokenizer/raw prompts,
C1, 24GiB, actual R256, one measured request/profile/arm, natural EOS:

| Actual input/output | TTFT control -> candidate | Effective tok/s |
|---|---:|---:|
|Micro32/8|43.170 -> 44.708ms|35.972 -> 36.253|
|Short122/43|67.225 -> 67.680ms|37.263 -> 37.338|
|Long16386/121|11.906744 -> 10.511556s|6.042 -> 6.491|

Long -11.72% TTFT, +7.44% effective tok/s; both candidate samples
beat both controls. All12 requests exact input and output token IDs,
text hash, usage and finish; zero request errors/refusals. Micro
TTFT +3.56% with near-identical latency/rate; Short +0.68%.
Long dispatches186503->187235, not a dispatch-count win.
Model required bytes8123382708->8143305652 (+19MiB transient Q/K);
root, resident weights, host upper and 4GiB context unchanged.
Actual11800MiB cold fallback R128, model8052825012B, matches
prior tight inventory, outputs and dispatches on all3 profiles;
Long14.765s single sample, not a new matched comparison.
All5 native serving processes exit0, retire to idle GPU; replay
overlay reversed exactly. Accepted packed4-key score and parallel
ordered maximum preserve original arithmetic and prepared views.
Prior vLLM5.443s remains historical (1.93x current Long TTFT).
Post-selection actual Long stage replay exact to the same complete
witness; direct10.434289s. Ten region event spans, linearly interpolated
over 64 full R256 calls (terminal2 excluded); same method on prior
profile: attention5.829281->4.436810s, compactFFN2.109081->2.132899,
GDN1.627142->1.647200, conv.868907->.882049, projection.750405->.697772,
remaining.490514->.478201; total11.675332->10.274930s. Estimate, not
exhaustive kernel busy time. Attention still largest (43.2%); non-attention
alone ~5.84s, so substantial FFN/GDN/conv gains also necessary.
Two run-local arithmetic scheduling variants screened on X2 against
selected packed QK/PV, original fold and rounding preserved. Existing
fault differential and 256-query1K/8K/16K complete output checks pass.
PV compiler-visible separate RN multiply/add: at1K1.2845->1.2685ms,
8K10.594->10.133,16K23.507->22.932; QK builtin fmaf:
1K1.3925->1.479,8K10.258->9.9725,16K23.331->22.924ms.
ABBA medians per screen (including packing, with event instrumentation);
not assembled model speed claims. Both small gains, not selected,
not discarded or marked incorrect. Reproducible source overlays and
scripts retained on L5 in tmp/zg-pv-schedule and tmp/zg-qk-schedule,
X2 corresponding fault.log and screen.log. No new runtime knobs or
permanent fixtures. Next prioritize material FFN/GDN/conv improvements
and algorithmic attention bandwidth/reuse, not marginal dispatch work.
Actual compact FFN substage replay on same Long/R256, split event spans
without per-op synchronization: direct10.526678s, exact full witness.
Integrated FFN2.148778s: activation1.156755 (53.8%), gate/up.666010,
down+widen.311807, pack.014205. Attention4.438168, GDN1.643430,
total10.281643s by same ten-region integration. The surprising
activation cost is the next substantial reusable target: determine
actual lookup/source rounding and generated scalar arithmetic costs;
screen exact native/vectorized packed SiLU*up and table path, preserve
sticky status and both BF16 rounding boundaries. Do not assume a faster
approximate multiply or change provider traversal. Existing FFN fault
differential, actual Long witness and matched serving are sufficient
qualification if promising. Run-local L5 tmp/zg-ffn-stages
profile.patch/replay.sh/witness.patch; X2 profile.log, no product change.
Run-local X2 tmp/zg-qk-vector/state.log, abba.log, tight.log and
per-request JSON; unchanged L5 gate.log. No new evidence pinning.

## 9 Dec X2-07 — historical interrupted packed QK checkpoint (recovered above)

Accepted runtime remains6ca3a65d, Long TTFT11.947s. Recovery
confirmed its deferred acquisition/portable-release/tooling phases
all pass; previous gate now13/13. Current nine-file L5 candidate
matches retained selected.patch; its assembled13/13 gate also
completed. X2 clean at accepted runtime, retired/idle. Actual
assembled candidate build/state/HTTP did not start (malformed tool
call before execution). No new model/performance selection.

Real accepted R256 Long profile (10 actual stream-event samples,
integral estimate): attention5.917250s, compact FFN2.110012,
GDN1.623026, conv.869312, other projection.724877, KV append.170495,
RMS.165013, other.110655, rotary.023001, embedding.019143; total
11.732786s. Instrumented direct11.899174s, prior full state/logits/
next decode exact. Profile spans are not exhaustive kernel busy time.

Packed Q/K one uint4/lane, original BF16 certification at pack,
shared ordered score arithmetic, 2/4/8-key alternatives, packed-only
gfx1151 DPP XOR tree. Parallel maximum partitions each original
stripe into consecutive segments; right-biased finite/masked score
ties and original Vec8/sum/SLEEF/probability/PV unchanged.
Existing physical differential and three 256-query operator
screens exact; 16K complete attention including packing
29.384->25.8575->22.9705ms (-21.8% successive isolated screens),
four-key selected candidate, wider variants retained. DPP alone
negligible for four keys. Final packed4 at1K1.1695ms,8K9.904ms.
Actual model scratch/admission, state and matched serving pending.
Two transient Q/K planes planned +19MiB at R256/context18432;
no additional persistent root. Fast max also affects native R128.
Preserve current candidate; do not reapply on dirty L5.
[Full handoff and exact recovery](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md#6-interrupted-packed-qk-and-parallel-maximum--immediate-recovery).

## 9 Dec X2-07 — wider exact prefill and packed temporal values

X2 free again. Replayed the real Long16386 R128 prompt on
2132d7fe; ten sampled region device-event spans integrated over
the prompt (estimate, not exhaustive kernel busy time): attention
7.935s, projection2.905, GDN1.665, FFN activation1.145, conv.882,
KV append.321, RMS.200, remaining.166; total15.219s.
Actual instrumented direct prefill15.353s, exact previous state.

Same authenticated stock provider, original2B matrices
512x2048,2048x2048,2048x6144,4096x2048,6144x2048:
all20 geometry/width255/256/512/1024 cells match original64
partition on two BF16 inputs with an explicit solution. Cyclic
K/V -1162084928, linear shapes -1162084922. Preserve original
cyclic pair traversal independently of physical width; unlisted
shape/tails retain borrowed64 slices. Actual Long full state,
terminal logits and next decode exact at R256/512/1024:
13.821/13.568/17.833s. The latter two include compact FFN.
R512 only narrowly beats R256; R1024 loses. Keep wider explicit
plan capability and shared row bound, do not select larger than256.

Attention: pack V once per complete call into a private BF16
temporal vector plane (16-token tiles, adjacent dimension pairs).
Original KV state stays widened and authoritative. Shared
native stripe fold/store, original per-stripe separately rounded
mul/add, no changed reduction or online rescaling. Certify each
V word at pack producer; widened/packed P variants retained.
Existing complete-call differential incl faults/terminal tails
exact. Synthetic128-query whole attention (packing included):
1K .909->.794ms,8K7.490->6.289ms,16K21.367->15.279ms.
Larger PV row tiles and packed P correct but slower at16K;
retain them without selection. Select single-row64-dim packed V
for admitted wider original8/2 attention, capacity>=8192, same
grouped-prefill eligibility. Price only one transient packed
plane in wider layout, no second root or persistent KV copy.
Reuse existing compact FFN for >128-row regions; no duplicate
scratch or new kernel. Original narrow/decode route preserved.
Automatic original2B singleton R256 for context>=8192, cold
fallback R128 then R64. Other model selections unchanged.
Assembled actual122/1016/2042/16386 prompts reproduce all four
retained terminal state/logit/next-decode digests; direct prefill
.094509/.474663/.846361/11.963995s. Long -23.2% against prior
15.581729s direct. Model bytes8052825012->8123382708
(+70,557,696B: larger region51,683,328B and packed plane18,874,368B).
Original root/host/context budgets unchanged. Matched native
ABBA R128/R256, context18432/24GiB, all12 requests exact,
four retirements. Micro TTFT44.092->44.467ms, Short67.672->67.828ms,
Long15.374->11.947s (-22.29%); effective tok/s5.151->6.030,
dispatches230143->186503. Fresh vLLM from previous checkpoint
5.443s, not rerun; remaining ratio2.19x. No cross-provider exact
output claim. Actual11800MiB budget admits prior R128 only,
unchanged model8052825012B; exact Micro/Short/Long outputs and
dispatches, clean retirement. No new R64 path or root policy.
Workspace gate initially10/13 pass; 850s deadline during acquisition.
Deferred acquisition/portable-release/tooling subsequently all passed
(tmp/zg-prefill-major/resume.log). Complete13/13 for accepted source.
No observed test failure. Projection screen completed all20
cells; its final immediate idle check exited1, subsequent
physical retirement verified before the next GPU job.

## 9 Dec X2-07 — ordered native long attention

Target the largest measured stages instead of further dispatch-only
tiling. Original2B grouped QK16/PV1, 128 query rows at16K,
actual device event spans (ms): QK11.185, softmax8.926, PV30.903,
whole51.258. Native ordered PV removes repeated portable
denormal/FP64 fallback arithmetic using the same qualified gfx1151
IEEE/RNE mode, exact separately rounded mul/add, original four
stripes/remainder/fold and BF16 output. Certify V per load, P at
original probability producer. Native QK uses explicit FMA and
original tree, checks every BF16 word and masked dot. Preserve
original root, score plane, status, scratch and flight.

Shared SLEEF exp polynomial and nearest-even schedule use the
admitted IEEE mode without copying coefficients or changing source
rounding. Original portable lowering remains. Cross-key register
reuse shares Q loads for independent dots. Existing differential
including exceptional values/masked faults, actual synthetic
128-query 1K/8K/16K screens all exact. No new permanent suite.
Separate successive screens:
- Native QK1/PV2-dimension-stripes:51.258->30.444ms.
  QK10.256/softmax9.016/PV10.861ms (PV2.85x).
- Same native QK/PV + native softmax:30.351->24.377ms,
  softmax9.030->2.997ms.
- Native4-key QK/PV2-dimension-stripes:24.324->21.596ms,
  QK7.597/softmax2.932/PV10.824ms. At1K1.027ms,8K7.738ms.
  Wider PV tiles do not beat selected PV1 row/64 dimensions;
  native2/4-row and wider dimension alternatives retained.
All numerics use original order; no online softmax reassociation,
new numerical profile, global solver/compiler override or extra
buffer. Select native QK4-key/16-query, native softmax,
PV1-row/64-dimension tiles for existing 8/2 heads, capacity>=8192
and grouped-prefill eligibility. Other geometries and Micro/Short/
decode keep their prior route. Final physical differential uses
selected four-key/64-dimension variants with real fault cases.
Actual Long16386 R128 direct prefill27.726->15.582s, exact
terminal logits, all state domains and next decode. Model-required
bytes unchanged8052825012, context4GiB and original roots unchanged.
Matched native ABBA R128/context18432/24GiB, all12 exact and
four retirements. Micro TTFT43.686->43.718ms, Short67.939->67.853ms,
Long27.921->15.489s (-44.53%); effective tok/s3.357->5.125
(+52.6%), dispatches230143 unchanged. Fresh optimized vLLM
single arm (same inputs/BF16/context/C1, distinct Long warmup):
Micro38.548ms, Short53.055ms, Long5.443s; output lengths8/44/142
vs native8/43/121, numerical policies differ. Remaining Long
TTFT ratio2.85x; no cross-provider exactness claim.
All13 workspace gates pass. Next reattribute whole-model stage
costs after this large change, then attack the largest measured
PV/projection/GDN/FFN or other stage; do not assume old rankings.

## 9 Dec X2-07 — cross-query attention tiles

Shared grouped QK/PV now independently tile query rows and KV-sharing
heads. Reuse K registers across query rows, retain the original per-dot
tree and guarded exceptional path. Independent PV tile carries retain
the source four-stripe contraction. Packed BF16 probabilities are an
optional in-place representation of the existing score plane; uniform
read-before-write barrier per tile protects the alias. No new scratch
lease or KV/root format. Cold prepare selected QK tile and original
single-row remainder, no runtime compile or selector knob.

Actual X2 synthetic128-query attention,8 heads/2 KV heads,
capacity18432, original grouped lowering as control. All screened
QK1/2/4/8/16, PV1/2/4 and packed/unpacked combinations exact in
their tested cells, not the full Cartesian product. Existing fault
differential passes. Initial packed overwrite race fixed with the
per-tile barrier before accepted screen.
At16K median ms QK1/PV1 58.933; QK4/PV1 54.102;
QK8/PV1 52.279; QK16/PV1 51.450 (-12.7%).
At8K QK16 24.389->23.276ms; at1K 2.615->2.526ms.
Larger PV tiles lose long-context performance (PV2 68.228ms,
PV4 90.652ms vs58.620ms in first screen). Packed QK16/PV1
51.825ms at16K; no material win. Retain alternatives, keep PV1
and unpacked default. Select QK16 only for8/2 heads/capacity>=8192
within existing grouped-prefill eligibility; other shapes use QK1.
Actual Long16386 R128 direct prefill30.044->27.726s, exact
terminal logits, all state domains and next decode. Required
model bytes unchanged8052825012.
Matched uninstrumented ABBA R128/context18432/24GiB, all12 exact,
four retirements: Micro TTFT43.939->43.697ms, Short67.789->67.705ms,
Long30.146->28.003s (-7.11%); Long effective tok/s3.162->3.351,
dispatches228307->230143. Extra launches from aligning the
existing scratch batch to full query tiles, not extra model memory.
All13 workspace phases passed (source, remaining12 after lint-only
correction). No new matched vLLM result. Next: reduce repeated arithmetic
certification and actual long-row softmax/PV cost before further
outer-region/cohort widening.

## 9 Dec X2-07 — long-context attention

On original2B R128/context18432, actual Long16386 prefill,
bounded existing stream-event windows resolved after submitting
each sampled region, no synchronization per operator. Six attention
layers dominate increasingly; elapsed ms for all sampled operators:

| Frontier | Attention | Projections | GDN | Conv4 | FFN activation |
|---:|---:|---:|---:|---:|---:|
|1024|25.36|22.31|12.50|6.69|8.73|
|2048|58.33|22.01|12.54|6.68|8.73|
|8192|256.45|22.32|12.96|7.02|9.17|
|16384|593.49|22.79|12.74|6.77|8.74|

These are stream spans, not profiler kernel-busy accounting. Original
long prefill44.489s, complete terminal logit/state/next-decode witness.
New shared grouped attention reuses register K/V values across query
heads sharing a KV head, retains original QK tree and four sequential
PV stripes (parallel independent stripes, original terminal remainder
and left-fold finish). In-place BF16 probabilities use the existing
score plane and original Vec8 softmax. Bounded ordinary BF16 QK tree
uses hardware add, with guarded original exceptional path otherwise.
No new root, scratch lease, KV format, provider, owner or global override.
Original fused path retained; explicit grouped alternatives cover
1/2/4-head PV and 2/4-head QK, independent of model label.
Existing complete-call attention differential exact including fault
cases; run-local128-query synthetic operator screen exact.
PV-only at16K96.592->83.352ms. Combined grouped QK/PV matched
operator medians at1K3.703->2.594,8K42.485->24.219,
16K98.192->58.648ms. Select four-head sharing geometry only,
rows>=16/frontier>=1024; other groupings and short/cached rows
retain fused route. Real Long16386 direct prefill30.044s with
complete terminal logits, state and next-decode exact to 44.489s
instrumented control. Matched uninstrumented singleton ABBA
R128/context18432/24GiB: all12 requests exact, four retirements.
Micro TTFT43.337->44.356ms; Short67.392->67.859ms; Long
44.710->30.274s (-32.29%), end-to-end effective tok/s
2.291->3.151 (+37.6%), dispatches225157->228307.
Model requirement unchanged8052825012B. All13 workspace phases
passed after correcting two lint issues. Historical optimized
vLLM Long5.380s still far ahead; no fresh vLLM arm.
Next: cross-query reuse and softmax/PV traffic, then wider
region/cohort eligibility.

## 9 Dec X2-07 — selected exact-order singleton prefill

Original0.8B/27B: all768 stock-backed geometry/width65..128
cells exact against original64 + tail, explicit provider solutions
reduce two products to one. Original projection partition is
independent of physical region capacity; original ordered64 GDN.
Six real122/1016/2042 state/logit/next-decode witnesses exact.
Direct prefill seconds vs retained R64: 0.8B .0747/.537/1.098 ->
.0675/.311/.874; 27B .859/7.004/16.188 -> .655/4.987/11.986.
Matched Micro/Short singleton ABBA context2304: all16 exact,
eight retirements. Micro TTFT 0.8B24.167->23.561ms,
27B367.055->357.625ms. Short TTFT45.686->33.924ms (-25.7%),
806.738->551.939ms (-31.6%). Effective Short tok/s59.732->60.366,
3.715->3.766; dispatches30091->29489,86544->84878.
Model bytes +23,547,904/+81,981,440; roots/weights unchanged.
Select R128 HIP V2 singleton for original0.8B/2B/27B; actual
8019MiB 0.8B cold fallback64 exact Micro/Short and model device
requirement; host metadata estimate +8B.
No wider cohort or R256 model selection. No fresh vLLM arm.
Workspace gate complete13/13 on 01a3a05c: the original11
passed; portable-release and tooling passed in resumed run.
No observed test failure.
Next: outer-region/cohort eligibility, actual long stage/scratch
costs. [Detailed result](ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md#selected-partial-region-extension).

## 9 Dec — shared primitive preservation audit (not selected)

Recovered packed GDN smaller-lane tiling and stock-equivalent
rocBLAS projection from retained experiments, and standalone
two-pass residual RMS and wave32 padded Q/K normalization from
Git history. The existing exact-reference64 projection alternative
now accepts the measured aligned128/256 geometry. All24 original
0.8B/27B shape/region cells have the retained common solution
exact against the tiled64 reference; R256 is operator evidence
only, not a whole-model selection.

Original2B C8, two32-row prefills then next decode, same24GiB/
context512: full-width8 stock, tile2 stock, tile2 with explicit
stock-equivalent solution all exact all-state/logit witnesses.
Confirmed actual tile2 and selected alternative N256 GEMMs.
Existing physical RMS and Q/K differential tests and projection
pair contract test pass on X2. Retain original full-width-or-serial
GDN policy, default stock projection and selected normalizers.
No new production selection, extra owner, workspace or speed
claim. See the [owning plan](../plans/model-execution/TODO.md)
for the audit scope and remaining caveats.

## 9 Dec X2-07 continuation — exact-reference projection screen (not selected)

[New diagnostic record](ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md):
explicit aligned stock-provider solutions recover original64 projection
order for all twelve tested original0.8B/27B geometries at128 and256.
Candidate128 real122/1016/2042 terminal logits/state/next decode exact
on both models. Direct 27B longer prefill 7.004→5.555s /16.188→12.475s,
not warmed matched HTTP; 122-token slower,0.8B mixed.
Actual 0.8B single warmed Micro/Short pair exact all four requests;
TTFT .024458→.024109/.062847→.044577s. 27B initial HTTP control
host-refused; successful retry same75GiB/context2304 at recovered
host availability. All8 Micro/Short/Everyday/Standard HTTP requests
exact; R64→R128 TTFT .356886→.356847/.805819→.850100/
7.106742→5.405142/16.232381→12.449209s. Longer -23.9/-23.3%;
Short slower. Single paired screen. Shared exact-reference64
rocBLAS/Dense lowering retained in main without automatic consumer;
at that checkpoint kept selected2B R128 and original0.8B/27B R64.
Superseded by the selected tail extension above. Wider/long stages
and host liveness economics remain open.
No fresh vLLM result or automatic selection.

## X2-07 — Selected 2B singleton larger prefill

Control 5a024371 (runtime eb59613d). Original source plan now
has an explicit immutable 64/128-row region capacity, independent
of the ordered64 GDN chunk. Default source seal build stays64.
Only authenticated original Qwen2B geometry under HIP V2 permits
the new128-row plan; original0.8B/27B and non-V2/CUDA plans retain64.
Shared semantic/source attention bounds accept128; HIP larger region
requires active1/cohort0. Existing ordered64 recurrent operators
use one admitted intermediate private state plane and final original
candidate. No prior/root mutation or separate publication. Native
projection/conv/attention can share the full region. Workspace derives
from actual plan dimensions; original all-root, provider and host
admission remains authoritative.

Cold serving selection proposes128 only for the qualified geometry,
HIP V2 singleton. Retain one HipTextAdmission owning exact original
source/plan, control credit, device policy, and actual cold layout.
Require qualified native stock full-K and ordered FP32 product closure
with actual immutable placement fit. Resource/Unsupported refusal at
this pre-client stage discards the candidate and independently admits
the original64 plan; no retry after creating the physical owner or
uncertain work. Other errors propagate. Preparation consumes that
same cold admission, preserves source issuer and exact prepared
program identity, and constructs the original owner through the
shared resident loader. Tokenizer/source and serving scheduler retain
the actual selected plan. No user/environment selection flag,
runtime probing in the hot loop, or extra source authentication.
No widening of automatic cohort selection.

Recovered original run-local terminal-region witness (base64, one
fixed128 allocation, compare original64 partition vs larger actual
region on original2B): all 65..128 inclusive exact full logits and
committed state digests, including65's one-token recurrent tail.
All64 terminal sizes tested; process retired. This complements the
independent previous aligned320 and actual122/1016/2042 state
witnesses. New source-model unit test verifies explicit128 capacity,
129 refusal, unqualified0.8B/CUDA128 refusal and original64 retention.
It passed in the full CPU gate (the first isolated cargo test command
without source-binding selected zero tests, not counted).

Matched actual serving ABBA, original2B snapshot/tokenizer,
X2 gfx1151/ROCm7.2.4, native BF16, context18432,24GiB configured
device,16GiB original host, active1/cohort0, same raw original
non-thinking prompt corpus/greedy settings/no prefix reuse,
ordinary serving binary, detailed token metadata. Distinct warmup
per Micro/Short/Everyday/Standard; Long uses preceding warmup.
Three successive measured Micro and Short requests, one each
Everyday/Standard/Long per fresh process. All36 measured requests
exact token IDs/text/usage/finish, zero request errors/admission
refusals, actual prepared max_rows64/128. The original health
prefill_rows field remained64 in both arms; this was a reporting
defect, corrected and revalidated below. Four exit0/physical retirements. No fresh vLLM run; compare only
native control to integrated native.

| Profile (actual input) | R64 p95 TTFT s (A1/A2) | R128 p95 TTFT s (B1/B2) | Median TTFT s R64→R128 | Median tok/s R64→R128 | Dispatches per sample R64→R128 |
|---|---:|---:|---:|---:|---:|
|Micro32,3 requests|.043964/.043696|.042899/.043780|.043830→.043339|36.3581→36.6376|11349→11349|
|Short121–122,3 requests|.107008/.105905|.068349/.067583|.106456→.067966|36.6509→37.6921|69990→68724|
|Everyday1016|.892052/.892868|.564516/.565193|.892460→.564855|21.80245→25.43855|34293→30917|
|Standard2042|2.021532/2.022686|1.364232/1.362759|2.022109→1.363496|21.6088→24.33615|80615→73863|
|Long16386|50.742968/51.212176|44.832126/44.901224|50.977572→44.866675|2.0477→2.28355|278441→225157|

TTFT Short -36.16%, Everyday -36.71%, Standard -32.57%, Long
-11.99%; Micro near unchanged. Total generated counts per arm
24/156/49/127/121. Throughput includes prefill+generation, not pure
decode TPS. Original Long historical vLLM 5.380s not a current
matched comparison. Required model8,025,934,772→8,052,825,012B
(+26,890,240B), context4GiB unchanged; host upper16,596,362,004B
and original root reserve1,894,514,688B unchanged. The same-config
capacity change adds about25.65MiB, no host/device envelope increase.
Prior broad R256 and 27B whole-projection numerical differences
remain unselected. Original projection64 tiling exact but neutral
on27B; do not weaken math to obtain speed. Run-local ABBA
tmp/zg-prefill-integrate/abba.out, abba-summary.json, per-cell JSON.

Tight physical fallback at context512, active1,9970MiB total
device envelope (model6,159,335,424B plus4GiB). Original64
required6,150,417,332B, leaving8,918,092B; enlarged mandatory
workspace adds26,890,240B, exceeding the same envelope. Both
actual original and integrated loader admit64 and identical
model/host/root inventory; all6 matched Micro/Short request
pairs exact, dispatches15495/97545 unchanged. Actual A/B rates
14.5932/14.6263 Micro,14.4033/14.3603 Short; not a new
speedup. No enlarged limit or post-submission retry. Other
affected-policy smoke:2B C8/context512/24GiB retains64,
all16 Micro/Short requests complete, actual4/41 C8 commits,
zero refusals. Original0.8B singleton retains64,6 requests
complete. All34 additional measured requests across four
loads completed, all4 clean retirement. Only tight A/B is
a matched output comparison; C8/0.8B are retained-policy
smokes, not new performance or numerical claims.
Run-local fallback.out and per-cell JSON on X2.

Integrated selector independent real prompt replay through
open_source_for_serving, actual retained cold admission and
physical preparation (no environment selector). Original2B,
context4096,24GiB device, actual128 rows. Short122/Everyday1016/
Standard2042 all bit-exact full terminal logits and active state
domains plus subsequent full decode against the original64-row
reference digests recorded above. Direct prefill time
.089034/.406183/1.044358s (single observation, not HTTP TTFT).
Actual model required6,636,460,980B, host upper14,130,897,684B,
four original roots; clean retirement. The run-local comparison
patch is not part of production. No new fault injection; existing
ownership/cancellation/validation tests and unchanged physical
queue publication are retained.

Separate 0.8B diagnostic (not integrated): retained earlier same-binary
region screen, original0.8B,context18432,24GiB device,16GiB host.
Both actual64 and128 load; all10 measured HTTP requests and
eight distinct warmups complete and retire. Micro exact; Short,
Everyday, Standard, Long all differ in visible output and token IDs.
Actual work and timing, no matched ratio for divergent outputs:

| Profile | R64/R128 output tokens | R64/R128 TTFT s |
|---|---:|---:|
|Micro32|8/8|.031192/.030462|
|Short122|55/49|.065563/.050974|
|Everyday1016|78/109|.579157/.448072|
|Standard2042|232/165|1.413161/1.130792|
|Long16386|214/207|46.080560/42.851004|

Independent real prompt state replay using retained diagnostic binary,
context2304,24GiB: Short122/Everyday1016/Standard2042 all three
full state+logit+next decode digests differ between64 and128.
Direct prefill .074655→.067294/.536635→.314351/1.098272→.878379s.
These are actual numerical failures of the broad whole-projection
route for0.8B, not memory refusals or measured losses of exact-order
variants. Keep production0.8B R64. Next investigate actual original
stock projection order for0.8B and27B, and separately shared
larger-region attention/GDN scratch at real wide cohort fit.
Run-local screen08.out, state08.out and per-arm logs; original
diagnostic binary and overlays retained, no selected source changes.


All13 workspace phases passed on the exact integrated source
(private-network harness): source/gpu/cpu/sdk/cache/references/
cpu-product/serving/native-protocol/native-ui/acquisition/
portable-release/tooling. Physical qualification above is separate.
Run-local full-gate.log on L5. All diagnostic work retired; no
experimental selector in selected source.

### 9 Dec recovery and actual health capacity

Recovered signed f76bc980, clean and synchronized L5/X2. Retained
integrated.patch matches the committed runtime diff exactly. All13
workspace phase completions reread; independently recomputed all36
ABBA exact identities and medians from original JSON, verified all64
terminal rows, all34 additional fallback/scope smoke requests,
tight A/B inventory/dispatch equality, three selected state digests
against the R64 reference and the three 0.8B differing digests.
The old summarizer failed its final health-field assertion because
the public source_models.prefill_rows was a constant64 while the
prepared max_rows and actual serving chunk selection were128.
Do not rewrite original raw records. Corrected this one diagnostic
field to use model.source.plan.max_chunk_rows(); no runtime/math/
selection/resource change. L5 source and serving phases pass.
Fresh release-built X2 ordinary 2B serving, 24GiB/context18432
and9970MiB/context512 fallback, both report actual health prefill_rows
equal to prepared max_rows128/64. Twelve measured Micro/Short
requests exactly match their respective prior ABBA/fallback
controls in IDs/text/usage/finish and dispatches (11349/68724
and15495/97545); identical preparation inventories, zero refusals,
both exit0 and retire to259,776,512B VRAM/busy0/no KFD.
No new throughput claim; no fresh full13 gate after reporting-only
fix. Reuse f76bc980 full13 and physical numerical qualification.
Run-local tmp/zg-prefill-handoff/{health.out,health-*-initial.json,
health-*-c1.json} on X2, gate.log on L5; recovered summary at
tmp/zg-prefill-integrate/abba-summary.json. Retained historical
summarizer explicitly records stale public fields, not corrected
historical data. All jobs finished.

## X2-07 — Ordered larger prefill region and packed-GDN qualification screen

Historical diagnostic screen; the qualified 2B singleton R128 route
is selected in the newer entry above. Other diagnostic routes remain
unselected.

Control 1afef773 (accepted runtime eb59613d). Preserve original
numerical contract, all-root admission, queue completion and private
candidate publication. Physical test on X2 gfx1151/ROCm7.2.4;
L5 source authoring only, exact temporary patches on X2 reversed
after each test. No new weights, no new public configuration knobs,
no change to CUDA or selected production source.

Existing packed GDN prefill coverage carried from X2-06: same
outer projection geometry, original independent prior/candidate
roots and inputs, two 32-row calls at base0 and32, first state-only,
second compact logits, following full decode and domain digests.
Force the existing serial per-member fallback only in a temporary
witness; compare to observed actual packed allocation, not merely
an admitted width. All six isolated loads pass and retire.

| Model | Outer width | Actual packed bytes | Serial dispatches at base0/32 | Packed dispatches at base0/32 |
|---|---:|---:|---:|---:|
|2B|32|310,970,368|12272/12361|1166/1255|
|2B|64|621,940,736|24032/24201|1406/1575|
|27B|32|932,911,104|32722/32891|3106/3275|

Exact state/logit digests for serial/packed respectively:
2B C32 33dfef7d119a0500b82e63a23a374170ea6dc14dd2d305026eb7222c02512c99;
2B C64 79357c57a2de89442a68a13a3a046b933c938d6713da6735379a4fb84e824b90;
27B C32 cd0f00b6a1b7cac67daa104220c4bf8b41d6ae7b906f126367fd45cd1e04c87c.
This qualifies those existing packed shapes, not every width/row
combination or the previously unselected smaller-lane tile.

### Separate outer region from ordered recurrence

Run-local candidate permits 128/256 original source plan rows only
for HipRocBlasBf16MixedV2, singleton owner (active1/cohort0).
Dynamic region capacity flows through authenticated plan template,
materialization, row storage bounds and actual scratch pricing.
Projection/conv/attention cover full region. GDN continues exact
64-token ordered subchunks. One admitted intermediate recurrent
plane ping-pongs with the final private candidate, final step lands
in original candidate; immutable prior never overwritten. No
intermediate publication, extra root or separate queue. Tail1
inside a larger region uses cached GDN (other operators' exact
tail reduction remains subject to qualification).
Whole-projection region initially uses actual wider GEMM shape.
Explicit temporary environment selector is run-local only; do not
ship as a production setting. Generic 64-row plans remain unchanged.
L5 CLI and combined diagnostic test compile checks pass.

Initial same-binary 2B C1 HTTP screen: original BF16, original
tokenizer, context18432,24GiB configured device,16GiB original host,
Micro/Short/Everyday/Standard/Long fixed real corpus, temperature0,
natural EOS and no prefix reuse, distinct warmups except Long
uses preceding Standard warmup. One measured request per profile
per region, fresh processes64/128/256, detailed token observations
enabled for all. Not a repeated median or fresh vLLM comparison.
Actual plan max_rows confirmed64/128/256, all15 measured requests
complete with matching input counts, all three processes retire.

| Profile (actual input) | Output count R64/R128/R256 | TTFT s R64/R128/R256 | tok/s R64/R128/R256 | Dispatches R64/R128/R256 |
|---|---:|---:|---:|---:|
|Micro (32)|8/8/8|0.044034/0.044626/0.043828|25.8511/28.6712/36.4595|3783/3783/3783|
|Short (122)|43/43/43|0.106191/0.067707/0.068131|36.1392/37.1736/37.3264|19595/19173/19173|
|Everyday (1016)|49/49/49|0.891683/0.565888/0.491607|21.7664/25.4228/26.5227|34293/30917/28509|
|Standard (2042)|127/127/95|2.022884/1.375712/1.230925|21.5884/24.1419/23.0724|80615/73863/55815|
|Long (16386)|121/121/121|57.286434/45.776078/42.886633|1.8495/2.2452/2.3627|278441/225157/187025|

R128 all five exact token IDs/text/usage/finish compared to R64.
R256 exact first three; Standard different output count and
Long different IDs/text despite equal count. Do not treat R256
Standard raw rates as matched work. R128 TTFT reductions
Short36.2%,Everyday36.5%,Standard32.0%,Long20.1%.
R256 lower TTFT but numerical gate pending; Micro same dispatch
count and short sampling variance, no new decode improvement.
All actual host upper16,596,362,004B. Required model bytes
8,025,934,772 / 8,052,825,012 / 8,104,508,340 (plus4GiB context).
No memory-policy expansion. Long16K remains far from historical
vLLM5.380s baseline; not a matched current ratio.

### Independent larger-region witness and exact projection geometry

Same original320 token history; common64-token prefix, then
four64 vs two128 vs one256; state-only before final full logits,
final state domain digests and following full decode. Same
cold region template and actual source, separate processes,
context512,24GiB for2B,75GiB for27B. All first64 states exact.
Whole-projection2B R128 exact; R256 differs36 of42 domains
at320 (first differing Conv4). 27B R128 differs all112 domains
(first differing Conv0); R256 also differs, despite same first64.
No claim that a successful serving sample proves exact state.

Then retain original64-row projection geometry inside each
larger outer region, including native shared-input sibling
projection and compact FFN. Use contiguous input/output subviews
of original leases and original queue, same per-tile packing,
shape, arithmetic and cold provider. Keep all other larger
region operators shared. No new intermediate weights, copies,
or publication. Exact-order tiling restores all three aligned
witnesses that had differed:2B R256,27B R128 and27B R256.
The 2B reference state/logit digest
f65c6db8aab03656a7205464c4dc24ec0889e7e96dacd37deba16c182726f513;
27B reference
87218e10fd932bc596518e65b83ed89efbbdceb08195db975b42fd867dc02b45.
All nine aligned region loads pass the individual oracle and
retire; only cross-process digests establish equality.
The original 128/256 broad whole-projection route is not
automatically qualified. Actual tail shapes and performance of
exact-order tile route still need qualification.

Real-prompt direct model state witness, context4096, same prepared
raw Short/Everyday/Standard prompt bytes retokenized by original
model tokenizer, full terminal logits and active domain digests,
then one subsequent full decode. Stopwatch covers prefill from
first prepare to final commit; excludes state/logit hashing and
next decode, not HTTP TTFT or repeated performance medians.
R64/R128 whole and R256 projection64 all exact on 2B, including
unaligned final region lengths.

| Prompt | R64 prefill s | R128 whole prefill s | R256 projection64 prefill s |
|---|---:|---:|---:|
|Short122|0.117891|0.076218|0.107791|
|Everyday1016|0.705186|0.406144|0.642907|
|Standard2042|1.629322|1.051584|1.514004|

Exact digests across all three arms:
Short 1730bf94c1da76241a668752b4e133e18c55cb14f0adaa1acc2c52618dcffdc6;
Everyday 5931a6cb9511ab9f1408fa7e2f3e61fc01b429cc47142094683819ccd6eeaa4e;
Standard b2dd0f4f2076be4ece528459c1a5134f659b2e05006da3951d3355af1c10a08a.
Whole R128 leads on actual2B (direct prefill -35.35/-42.41/-35.46%),
even after the exact state qualification. R256 original-shape
projection tile is exact on these prompts, but slower than R128.
Not a blanket loss for other model geometries.
27B context4096 both R64 and R128 refused before preparation
by original complete host preflight: requested17,974,151,956B,
available17,179,869,184B. Not a performance loss, numerical
failure or observed physical OOM. Retest context2304, sized to
actual prompt and one decode. No fixed original process-host
domain expansion.


27B context2304 retest fits unchanged host policy (host upper
16,532,392,724B both; model required58,468,623,284B R64 and
58,550,604,724B R128 projection64, plus4GiB context).
Same real prompt and full state/logit/decode witness: all three
digests exactly equal between arms.

| Prompt | R64 prefill s | R128 projection64 prefill s |
|---|---:|---:|
|Short122|0.859214|0.864100|
|Everyday1016|7.004247|7.002625|
|Standard2042|16.188075|16.020669|

Exact digests respectively:
39e9cb25f21e1a58bc1d198f5a71942cc64b7e4c0522764390300181b6373c3a;
3b4eeb1ba2cb86dacf2a5f30f4e8a1e632945b8a3a5e38598072e163d13091f2;
026ae27a45ea3abce18c168a0fbdba7ce9d924cbaefaf8c207fbd0297fcaadc5.
Essentially tied at sampled timings; no selected 27B speedup.
Context4096 host refusal is not a loss for context2304. Both
medium runs retire cleanly.

Decision: advance 2B singleton R128 whole-projection as the
leading integration candidate, not yet a production selection.
Keep default64 and exact ordered recurrence. Need source-owned
explicit capacity, actual fit/fallback and repeated same-config
Micro/Short/medium/long gates on integrated source, including
remaining tail and model/width coverage. 0.8B,27B and C8 are
separate qualification cells. 27B requires fast exact-order
projection shape work rather than silently relaxing numerics.
No diagnostic environment knobs shipped. All temporary source
overlays reverted; accepted runtime unchanged. L5 CLI and
combined test compile checks passed; no new full workspace gate.
Run-local artifacts on L5 and X2 under tmp/zg-prefill-regions:
region.patch, project64.patch, packed-witness.patch,
region-witness.patch, real-witness.patch, medium-witness.patch;
X2 packed-witness.out, region.out, project64-witness.out,
real-witness.out, medium-witness.out and per-arm logs. Retain for
clean integration and causal follow-up; not selected source.

## X2-06 — Corrected matched 2B serving and packed GDN lane economics

Control d8cbbb4c (runtime eb59613d), original verified Qwen3.5-2B
BF16 snapshot and its tokenizer; X2 gfx1151 native ROCm7.2.4,
pinned vLLM0.33.0 optimized ROCm7.2, context512, active ceiling32,
native24GiB configured total/device budget and vLLM0.25 utilization,
no prefix cache, raw original non-thinking prompt frame, temperature0,
top_p1, natural EOS. Same Micro/Short prepared workload across
native/vLLM/vLLM/native; one distinct warmup per profile/concurrency
per process; C1 three successive distinct requests, C32 one population
of32 drawn cyclically from the fixed8-prompt corpus. All280 measured
requests,16 warmups and four owned process retirements complete.
Not a claim of full numerical/quality equivalence.

| Profile | Native two rates | vLLM two rates | Native/vLLM median tok/s | p95 TTFT native/vLLM s | Matched-work ratio |
|---|---:|---:|---:|---:|---:|
|Micro C1|42.087/42.718|46.999/46.524|42.402/46.761|0.03533/0.03741|0.90678|
|Short C1|42.505/42.676|50.170/49.926|42.591/50.048|0.08459/0.05310|0.85099|
|Micro C32|234.654/250.680|524.981/516.386|242.667/520.684|0.44287/0.23135|0.46605|
|Short C32|330.741/325.273|554.315/527.409|328.007/540.862|1.23676/0.80171|withheld|

Post-first-text latency per additional reported token (ms, not true ITL):
Micro C1 21.718/19.089; Short C1 22.278/19.335; Micro C32
86.943/36.159; Short C32 63.501/36.835. Short C32 actual native
output2209/2209 vs vLLM2127/2182; five request IDs exceed the
declared length-divergence rule (short-5,-7,-15,-23,-31).
All input counts match and usage complete. Native Micro C32 actual
four C32 commits in both samples, plus four C16/C8/C4 and four/eight
C2; dispatches14228/12100. Short C32 actual41 C32 commits each,
30 C16,36 C8,48 C4,2 C2; dispatches72501 each. Offered32 does not
imply every step executed width32. Mixed-fill and scheduler economics
remain X2-09; the wider native path remains far from parity.
Run-local X2 tmp/zg-wide-qualification/compare32-{samples,summary}.json,
compare32.out, lifecycle receipts. Earlier pre-fix wide timings are
not current performance selectors.

27B actual C64 dispatch inflation trace, same corrected source
with temporary observations of actual cold layout and per-flight
allocations/dispatches. Micro32+8, context512, original tokenizer.
85GiB device budget C32 vs C64; actual86GiB budget C64 retains
the default physical headroom (no process HOST expansion).
Observed exact shape and counts, not a kernel timing trace.

| Width/budget GiB | Cold free after complete root reserve B | Prepared GDN width | Arena cap B | Mandatory 32-row extra B | Live free before extra B | Actual GDN allocation B | Prefill dispatches | Decode dispatches/step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|32/85|15,902,512,000|32|983,832,576|827,654,144|16,923,941,970|932,911,104|3,111|1,589|
|64/85|1,339,514,112|32|983,832,576|1,655,308,288|2,860,487,640|0|70,231|1,589|
|64/86|2,413,255,936|64|1,967,665,152|1,655,308,288|3,934,229,464|0|70,231|1,589|

C32 has499,712,000B weight padding and stock full-K/ordered F32
paths; both C64 cells have zero padding and disabled optional stock
paths due complete cold extension+arena bounds. SiLU lookup was
false in all three observations; not the cause. Decode fused
dispatch count497 and total1589 per step across both widths.
C64 total81898 vs C32 14522; difference is principally prefill,
where the GDN path processes members separately. Micro rates
36.5353/35.6975/35.5150, all exact input/complete outputs, retired.
Increasing to86GiB permits prepared C64 arena but still fails full
flight scratch after mandatory extra. Actual root backing pool is
lazy, so do not spend unmaterialized full configured root reserve
just because current ledger free exceeds conservative cold headroom.

Candidate: select largest actual prepared power-of-two recurrent
lane tile within full configured-root and live ledger capacity;
retain one arena and use contiguous lane-major views of already
admitted shared activations, exact independent prior/candidate
roots and original ordered queue. Repeat GDN over tiles inside
each layer, not an outer-cohort split. No duplicate weights,
extra device memory copy, numerical contract change, or publication
authority. Existing allocation-refusal check can try a smaller tile
only on proven pre-submit refusal, never uncertain completion.
Full width remains one tile; singleton fallback unchanged. The
85GiB C64 Micro cell may still lack conservative tile headroom;
86GiB can fit actual smaller lanes while keeping outer C64.

Uninstrumented release A/B at same86GiB total budget, actual C64,
original 27B snapshot, context512, Micro/Short canonical profiles,
distinct warmups, C1 and one full population each. Both release
processes completed all130 measured requests each; all130 paired
request IDs have equal input, visible output digest, token IDs,
usage counts and finish reason. Exact serving output is not
independent state qualification.

| Profile | Control tok/s | Tiled tok/s | Control/candidate p95 TTFT s | Control/candidate dispatches | Output tokens |
|---|---:|---:|---:|---:|---:|
|Micro C1|3.0125|3.0145|0.41894/0.41755|14337/14337|8|
|Micro C64|35.7431|35.5735|8.67763/8.74083|81898/18730|512|
|Short C1|2.9595|2.9600|1.11326/1.11418|127067/127067|74|
|Short C64|44.1609|44.1094|34.04280/34.16915|440189/440189|5202|

Micro C64 actual eight C64 commits both, no refusals; dispatches
reduce by63,168/77.13%, but aggregate throughput changes -0.47%
and TTFT +0.73%. Short actual62 C64,24 C32,26 C16,21 C8,4 C4,2 C2
both; no admission refusals. No dispatch change: the tested larger
row shapes did not exercise the new tile path under the unchanged
cold+live fit contract. This is not a measured loss of tiled GDN
on the unexercised Short geometries. Neither workload shows a
meaningful speed improvement. Retain the design and run-local
patch, do not select it or add dormant production knobs. Source/gpu
gates passed with candidate; independent tiled-prefill state witness
was authored but not run, since no speedup earned selection.
No claim of numerical equivalence of all tiled states. Only
owned candidate source diff reversed on L5; original accepted
source unchanged. No branches/stash/reset. Candidate and trace
binaries and overlays retained under tmp/zg-wide-economics on X2;
tiled.patch sha256 eba846037dfd7282684357e5aae75c499ee5951519445bd9d3703681501d2580.
L5 retains authored patches, witness.sh and witness.patch,
gate.log, record.md. Revisit only after meaningful change in
mandatory activation scratch, exact provider order or stage costs.
Potential actual opportunities: compact peak activation/projection
scratch while preserving full configured root reserve; separate
optional immutable padding fit from peak prefill workspace; measure
actual per-region device time. A launch-count decrease alone is
not a serving speedup.


Original27B independent aligned-vs-ragged decode replay, same
corrected unmodified runtime and existing compiled oracle (no tiled
selection). Context512,85GiB device and16GiB host policy, 31/47
prefixes, two decode steps, full logits and compact packet, domain
digests, original roots, foreign packet and reordered commit
refusal. C16 passed in84.40s; C32 passed in131.37s; both clean
retirement. C64 passed in235.38s, all130 root inventory fit and
clean retirement within the bounded physical replay. All nine
original 0.8B/2B/27B C16/C32/C64 independent ragged-decode cases
are now exact. No wider automatic selection change. X2-06 core
physical width/decode qualification complete. Move remaining
independent wide packed-prefill coverage into X2-07 as an explicit
pre-selection gate; extend matched model/width cells at useful
performance checkpoints, not a compulsory campaign.
Run-local X2 tmp/zg-wide-qualification/state-27b-c{16,32,64}.log
and tmp/zg-wide-economics/replay27.out.

## X2-06 — Wide ragged rotary correctness and large-model fit

Control c3adb0ef. The initial wide serving screen was not an independent
numerical qualification. The existing aligned-vs-ragged same-width oracle
found an actual error beyond member8: native decode trig carried only eight
explicit positions, so member9 at frontier48 used member0's position.
0.8B C16/C32 greedy ID198 retained but max bits1102184448 vs1102249984;
2B C16/C32 first logit411f0000 vs411e0000. No claim that previous wide
serving output quality or exact state was established. Current fix:
for >8 ragged members pass actual runtime positions in one scalar sequence,
cold prepare each admitted width, preserve the existing source trig
arithmetic and <=8 specialization. No new GPU buffer, memory transfer,
per-member dispatch, or device authority. Existing completion guards retain
the original admitted position/member coverage.

The original C64 test additionally held a complete previous readback scope
per lane while requesting the next scope, exhausting the 16GiB process
host domain (32MiB request,30,182,468/28,565,996 available). An attempted
20GiB test-only allowance was refused by the fixed original native host
domain contract before model readiness; not a correctness or physical GPU
capacity failure. The oracle now releases already-observed full readbacks
and retains only cloned committed feedback packets, like production.
All state/logit comparisons unchanged. Reordered-session rejection now
also exercises widths >=4. Test geometry derived from authenticated
original plan (KV width, conv channels, value heads and layer coverage)
rather than hardcoded small-model sizes. Optional existing worker/budget
environment supports physical replay without a separate fixture.

Final physical full-logit/compact-packet aligned-vs-ragged replay, original
0.8B/2B, prefixes31/47, two decode steps, same exact physical width
in both controls, original independent state domains, packet-origin
refusal, withheld/reordered completion. 24GiB configured device envelope,
16GiB original process host. All six pass and retire.

| Model | Width | Model required bytes (excludes 4GiB context) | State reserve bytes | Host upper bytes |
|---|---:|---:|---:|---:|
|0.8B|16|5,097,106,752|1,129,709,568|14,019,537,732|
|0.8B|32|6,324,522,112|2,192,965,632|14,559,062,864|
|0.8B|64|8,779,090,688|4,319,477,760|15,637,326,684|
|2B|16|7,416,364,352|1,129,709,568|14,020,139,844|
|2B|32|8,643,779,712|2,192,965,632|14,559,664,976|
|2B|64|11,098,348,288|4,319,477,760|15,637,928,796|

Every lane checked at three frontiers against same-width aligned controls;
224 lane histories across model/width configurations, full and compact
readouts, independent domain digests, exact greedy max bits. This is an
exact ragged-decode qualification, not an independent numerical reference
for every wide packed-prefill geometry. Release build and affected source,
GPU, SDK and serving gates passed, including previously unformatted
flattened projection constant (format-only correction). Full13 sweep not
repeated. Original source/native root/host admission preserved. No change
to automatic width selection. Revisit that choice after matched
Micro/Short economics, not solely because explicit wider modes fit.

27B has distinct original tokenizer artifacts: prepare its own fixed
Micro/Short workloads (8 measured prompts: Micro32 each, Short121..133).
Original default 16GiB host domain, 85GiB configured device envelope,
context512, single worker; default physical device headroom remains.
Initial runner supplied redundant legacy --host-mib and was rejected at
configuration, before GPU fit; corrected without changing host policy.

Actual original27B cold inventory, including all configured roots and
the actual prepared workspace, not derived from small-model fit:

| Width | Model bytes | Model + 4GiB context GiB | Root reserve bytes | Host upper bytes |
|---:|---:|---:|---:|---:|
|16|64,797,482,304|64.3474|7,682,916,352|15,396,488,004|
|32|72,554,120,320|71.5713|14,913,896,448|15,938,634,576|
|64|86,617,406,208|84.6687|29,375,856,640|17,022,927,696|

Original source weights53,786,705,920B, one root225,968,128B, root
counts34/66/130. C64 has355,681,536B of configured model upper-bound
headroom and156,941,488B of host upper-bound headroom. These are
admission inventory differences, not actual free-memory readings.
All three actual loads reached readiness (40.866/40.851/37.358s);
no enlarged process host domain and no change to default physical
device headroom. No automatic selection from mere population fit.

Actual 27B serving screen, corrected rotary implementation eb59613d.
All 230 measured requests across 12 C1/full-population cells completed,
exact input token counts and no request errors. Six singleton warmups.
Each model/width loaded once; natural EOS with capped generated tokens.
Rates are aggregate wall-clock output tokens/s, TTFT and latency are
p95 seconds. These are single-population screens, not repeated matched
medians or a numerical comparison of different cohort geometries.

| Max width | Profile | Offered | Output tokens | tok/s | p95 TTFT | p95 latency | Actual max-width commits | Dispatches | Refusals |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
|16|Micro|1|8|3.7332|0.3546|2.1405|0|10425|0|
|16|Micro|16|128|28.6222|1.8534|4.4683|8|14074|0|
|16|Short|1|74|3.7398|0.7950|19.7864|0|86544|0|
|16|Short|16|1316|25.3122|9.7399|51.9832|64|197675|0|
|32|Micro|1|8|3.7219|0.3566|2.1483|0|10425|0|
|32|Micro|32|256|36.3137|3.8985|7.0463|8|14522|0|
|32|Short|1|74|3.7375|0.8048|19.7984|0|86544|0|
|32|Short|32|2640|40.9534|16.6399|64.4527|64|203646|0|
|64|Micro|1|8|2.9968|0.4195|2.6683|0|14337|0|
|64|Micro|64|512|35.5655|8.7342|14.3859|8|81898|0|
|64|Short|1|74|2.9588|1.1239|25.0095|0|127067|0|
|64|Short|64|5246|45.6644|32.9802|114.8596|61|430260|1|

C16/C32 no admission refusals. C64 Short one admission refusal, handled
by fallback; all64 requests complete and actual C64 commits observed.
All three processes exit0 and retire. C32 improves Short throughput
over C16; C64 further improves aggregate Short throughput but roughly
doubles p95 TTFT, raises dispatches, and lowers singleton rates.
Investigate actual workspace/path economics, not an assumed cause.
No recommendation to change auto width from this single screen.
Remaining X2-06: corrected repeated matched Micro/Short native/vLLM
(C1 and real wide cohorts), 27B independent state replay and separate
wide packed-prefill numerical coverage. Prepared compare32.py retained
under tmp/zg-wide-qualification; not executed this turn. Prior pre-fix
small-model serving numbers are historical evidence of physical widths
only, not current qualified throughput selectors. X2-06 remains open.


## X2-06 — Explicit wider HIP V2 execution, preliminary serving screen

Historical pre-fix screen: subsequent independent replay isolated the
wide ragged rotary defect described above. Do not use these timings or
outputs as qualified current selectors.

2026-12-08, X2, same canonical cached 0.8B and 2B snapshots, original
Micro32+8/Short128+128 prepared corpus (natural EOS), 24GiB device budget,
context512, one worker, active=offered=explicit cohort ceiling. All
12 full-population cells and their 12 C1 cells completed with exact
input counts, zero admission refusals and clean device retirement.
Actual widths observed via completion health counters and validated
token-ID wire metadata; no inference from active count alone.

| Model | Ceiling | Micro tok/s | Short tok/s | Micro exact-width commits | Short exact-width commits |
|---|---:|---:|---:|---:|---:|
| 0.8B | 16 | 399.21 | 266.08 | 8 | 38 |
| 0.8B | 32 | 460.53 | 442.51 | 8 | 38 |
| 0.8B | 64 | 300.83 | 364.93 | 4 | 50 |
| 2B | 16 | 303.31 | 236.73 | 8 | 41 |
| 2B | 32 | 234.20 | 324.69 | 4 | 41 |
| 2B | 64 | 273.99 | 319.82 | 8 | 40 |

Earlier same-active split-at-eight screen Micro/Short: 0.8B C16
303.78/254.24, C32 310.06/281.76, C64 240.15/278.67; 2B C16
196.94/201.35, C32 184.57/225.89, C64 201.79/211.72. Earlier C8
control 0.8B 189.95/177.58, 2B 233.59/148.36. These are single
populations in separate screen runs, not interleaved matched medians.
Natural EOS output counts differ; not numerical equivalence proof.
C64 Short p95 TTFT 2.588s/3.535s (0.8B/2B).
Earlier failed cells were software bounds, not physical fit failures:
256MiB logical wave credit, 8-root decode convolution specialization,
512 flattened projection/QK rows, old wire width validation.
All corrected in explicit modes; final release screen logs on X2
tmp/zg-wide-cohort/next.out and per-cell JSON. Source/engine/GPU/serving/
SDK gates passed during staged implementation; latest flattened-row
extension release-built and physically served, benchmark self-test
passed. Full gate and independent exact wide-state replay pending.
Keep automatic selection <=8, CUDA/non-V2 qualified widths unchanged.
Explicit wider modes available for further qualification. Next:
independent ragged/aligned replay, repeated matched native/vLLM
Micro/Short, 27B actual memory inventory and fit. X2-06 remains open.

Selected resident transfer: 24MiB bounded host preparation overlap plus
authenticated adjacent-boundary reuse at this checkpoint. X2-05 core
revisit complete; next X2-06 wider native cohorts. Prior fully qualified
resident staging:25817315 (all13 phases); prefetch c1b2d87c and
load-scoped scratch100cb08e retained.
Prior accepted finite scan/dense upload: a6cbc26f.
Prior accepted provider-workspace implementation: a2a0a027.
The [comprehensive handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md)
and [complete history/open-work inventory](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
map the original design, all recorded prior experiments and next X2-05 unit.
The historical control 06516294 and [prior resident-upload handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md)
remain in the earlier record; the old interrupted candidate is superseded.
Dated entries below retain their actual measured scope. Newer selected
results supersede older pending/negative selectors; current source,
tests and owning TODOs remain authoritative. Do not combine separate
control sessions into a new matched performance claim.

**Current rapid benchmark policy:** Micro32+8 and Short128+128
are the default new serving performance workloads, at C1 and the
actual cohort being investigated. Preserve fixed prepared prompts
and matching control/provider configuration. Everyday1024+128,
Standard2048+256 and Long16384+256 are explicit milestone or
prefill/context screens, not routine iteration requirements.
Historical47+3 remains available for exact regression and dispatch
attribution, not a general parity claim. The initial2B C1 Micro/Short
smoke is ~76%/~75% of vLLM throughput; 16K TTFT remains ~9.8x vLLM.
No new physical benchmark is implied by this policy change.

## 8 Dec — initial realistic serving profiles

Benchmark-only tooling; inference source remains db3106d6. The old 47+3
prompt is a retained historical integer-continuation dispatch/correctness
witness, not the canonical workload for new performance campaigns.
New Micro32+8, Short128+128, Everyday1024+128, Standard2048+256,
Long16384+256. Input targets include actual original chat framing;
output caps allow natural EOS. Frozen real engineering review corpus
and original tokenizer prepare eight distinct measured prompts plus
a separate warmup per profile. Actual Qwen3.5 input ranges:
32 exactly,121–133,1012–1035,2003–2076,16120–16405.
All 45 rendered prompts within the declared tolerance. Source-free
benchmark/comparator/lifecycle/matrix self-tests pass, including
realistic distinct output text, materially different output length
guard, optional context-only matrix and successive distinct closed-loop
C1 prompts; original scheduled/exact behavior preserved.
[Usage](../../tools/serve-workloads/README.md).

Initial small physical smoke on X2 gfx1151, original Qwen3.5-2B BF16:
native db3106d6, explicit ROCm7.2.4, pinned optimized vLLM0.33.0
ROCm7.2 with compilation and graphs enabled, same independently
verified original cached snapshot/tokenizer, context18432, active1,
native24GiB configured budget/vLLM0.25 memory utilization, no prefix
reuse (actual vLLM flag false, Qwen HIP no shared prefix cache),
raw original non-thinking chat framing, temperature0/top_p1/n1.
One distinct warmup and one measured request per profile per process,
grouped profiles in native/vLLM/native order to avoid reloading for
each cell. Not an ABBA/BAAB campaign, statistically dense sample,
or full cross-model/concurrency benchmark. Native C1 uses Auto width0;
initial explicit width1 launch rejected before readiness and corrected,
not a measured performance loss. No host policy expansion,
downloads, forced output, runtime instrumentation or new dependencies.

| Profile | Actual input | Native/vLLM output tokens | Native/vLLM TTFT s | Native/vLLM E2E s | Native/vLLM output tok/s |
|---|---:|---:|---:|---:|---:|
| Micro |32|8/8|0.0464/0.0388|0.231/0.176|34.530/45.445|
| Short |122|43/44|0.1076/0.0503|1.192/0.915|36.036/48.031|
| Everyday |1016|49/50|0.8977/0.1673|2.257/1.256|21.707/39.786|
| Standard |2042|127/101|2.0624/0.3960|5.954/2.929|21.328/34.478|
| Long |16386|121/142|52.7018/5.3804|61.881/14.290|1.956/9.935|

Two native sample medians, one vLLM sample, one measured distinct
prompt per profile per process. All15 measured and15 warmups
completed. Native repeat output counts identical on all five;
Micro/Short/Everyday visible output text hashes match across
providers; no universal quality/numerical equivalence claim.
Natural stop vs cap and EOS accounting differences retained.
Standard output-length difference exceeds max(2,20% of maximum),
so the realistic summary deliberately withholds its comparison
ratio while preserving raw timings. Long output lengths comparable
by that relaxed rule, not exact. Long-context median native first
text ~9.80x vLLM; actual input matches, no pure prefill-kernel
attribution. Post-first-text per additional reported token
native/vLLM ms:26.441/19.548,25.831/20.118,28.317/22.222,
30.889/25.329,76.489/63.191. This includes terminal/delivery
overhead, not true ITL. No request batching, memory peak, or
statistical confidence claim. Provider readiness11.686/63.488/11.635s
separate; changed vLLM context/graph preparation, not a cold-load
comparison. All three exit0 with accepted lifecycle shutdown and
physical retirement to259,776,512B VRAM, idle0/no KFD owners.
Run-local X2 evidence: tmp/zg-realistic-bench/selected-workloads/
manifest.json and prepared prompts, smoke.out, smoke-samples.json,
smoke-summary.json, lifecycle/owned-compare-a9rzwzqh. Local runner
grouped cells via existing bench/realistic_summary/LifecyclePlan.
Routine tests remain source-free; full C8/other-model campaign
and long-context fit deferred to relevant performance checkpoints.
X2-06 remains next; the 16K TTFT gap materially motivates X2-07.

## 8 Dec — physical prefetch window-size screen and adjacent boundary reuse

Control c1b2d87c, original27B BF16, X2 gfx1151/ROCm7.2.4,
context1024, active/cohort8,75GiB device admission,16GiB host
admission,1MiB original extents,32 auth workers and parallel HIPRTC.
Same temporary diagnostic release binary for all requested tiers;
strict exact geometry preflight, actual selected size for each
matrix and count of completed next-window preparations. Ordinary
filesystem cache; no host policy expansion, new weights or forced
cache eviction. Fresh processes in order24/16/32/64/128/24MiB.
One warm and one measured C1/C8 47+3 wave per load.

| Window MiB | Ready s | Resident upload s | Uploads | Prefetch flights | Host upper bytes |
|---:|---:|---:|---:|---:|---:|
|24 (first)|40.610|24.041|2668|2170|15,595,176,760|
|16|39.860|24.872|3584|3086|15,528,067,896|
|32|45.108|29.623|2040|1542|15,662,285,624|
|64|52.879|37.953|1260|762|15,930,721,080|
|128|59.384|44.077|1030|532|16,467,591,992|
|24 (last)|39.349|24.366|2668|2170|15,595,176,760|

24MiB median39.980s readiness/24.204s resident upload. Every tier
actually selected the requested geometry on all498 matrices,
54,286,417,920 physical bytes, exact completed flights (windows
minus one per matrix), and no concurrent Resource fallback.
All108 warm/measured requests exact IDs/text/usage/length finish;
six exit0 and clean physical retirements. 128MiB fit original
17,179,869,184B host envelope with double-window admission;
no software refusal. 32/64/128 are measured slower on this
pipeline and workload, not permanently excluded geometries.
One run per non-control size in this initial screen, not a matched
confidence interval or a universal throughput claim. Larger windows
reduce the number of overlapping preparations (the first window per
matrix remains serial) but total resident upload time increases;
no claim of complete IO/allocator/authentication phase attribution
or independent device DMA. 16 and24 competitive; repeat in both
orders with adjacent-boundary candidate.

### Borrow the adjacent immutable extent without a third allocation

The prefetch worker gets an Arc of the current immutable PendingWindow
in addition to its independently retired allocation. Same sealed
SourceOwner pointer, held shard, exact adjacent logical byte range,
complete last extent index/length and unchanged original descriptor
stamp are required. Copy only the actual authenticated prefix into
the independently charged next stage; reread/hash all other extents.
Check the original stamp before and after reuse, exactly like serial
staging reuse; NTFS never skips authentication. Foreign, nonadjacent,
cached or changed source falls back to ordinary verification.
Worker drops the predecessor before returning the next owner.
After the actual current-copy barrier, join/consume the preparation
result before recovering unique retired buffers. No third allocation,
no separate cache/digest authority, new stream, policy cap or
completion authority. Cancellation/unknown completion continues to
join the host worker while the original pending upload owner retains
the submitted allocation. Extend existing source and worker lifetime
fixtures rather than a new test framework.

Eight-load counterbalanced diagnostic comparison:
24/control,16/control,16/borrow,24/borrow,24/borrow,16/borrow,
16/control,24/control. Exact same selected pipeline geometries;
actual original24MiB and16MiB controls use the screen binary,
candidate adds borrowed-boundary and actual read counters.

| Window/mechanism | Ready s (forward/reverse) | Median ready s | Resident upload s (forward/reverse) |
|---|---:|---:|---:|
|24 original|40.614/39.098|39.856|24.461/23.902|
|16 original|40.357/39.349|39.853|25.056/24.175|
|16 borrowed|40.351/40.855|40.603|25.220/25.364|
|24 borrowed|39.847/38.854|39.351|24.394/23.796|

All144 warm/measured requests exact and eight physical retirements.
Original16/24 essentially tied in readiness; 24 had fewer uploads
and lower median resident upload. At16MiB boundary reuse did not
earn selection (+0.750s/+1.88% median readiness). At24MiB both
order comparisons favor borrowing (-0.505s/-1.27% median readiness;
resident upload -0.087s, small). Retain24/8/1MiB preferred/fallback
geometry, qualify the 24MiB mechanism in uninstrumented release.

Actual extent/positional-read counters during the candidate's
resident upload only; identical across its two runs per size:

| Window | Borrowed 1MiB extents | Borrowed bytes | All reused bytes | Actual positional read bytes |
|---:|---:|---:|---:|---:|
|16MiB|2910|3,051,356,160|3,300,917,248|54,124,338,976|
|24MiB|1784|1,870,659,584|2,120,220,672|54,346,637,088|

Each borrowed extent directly avoids rereading and rehashing its
actual bytes. Control lacks source IO counters (the runner's zero
placeholders are not measurements); do not claim a measured net
SSD bandwidth or whole-model control read-volume delta. Counts
include existing ordinary/retired-source reuse, not a new cache.
No inference of independent GPU DMA or consumer overlap.

Source extent/tensor-window tests all40 passed after correcting
the first fixture's insufficient recycled allocation geometry.
The extended fixture verifies exact charge retention, immutable
predecessor, and changed boundary reauthentication. Focused worker
test passed borrowed predecessor released before result, joined
drop and stack admission refusal. Source/gpu/cache/sdk/tooling gates passed.

Final uninstrumented release ABBA against the signed c1b2d87c
prefetch implementation, same original27B workload:

| Arm | Ready s |
|---|---:|
| Control A1 |41.612|
| Boundary B1 |39.857|
| Boundary B2 |38.850|
| Control A2 |51.687|
| Raw median control→candidate |46.650→39.353|

All72 requests exact and four clean retirements. Last control
was anomalously slower than other current-control runs; cause
not isolated. Do not claim the raw ~15.6% median reduction as
a stable improvement. Initial uninstrumented order-pair improves
1.756s and both candidate loads remain near39s. The counterbalanced
diagnostic comparison (-1.27%) and directly avoided extent IO
are the conservative selection evidence. Short steady serving
samples are not evidence of a new decode speedup.

Final exact-source diagnostic replay: all30 original 0.8B/2B/27B
state/logit witnesses bit-exact against accepted reference results.
27B state context512 independently reproduced 498 matrices,
2,668 windows/2,170 flights,1,784 borrowed extents (1,870,659,584B),
54,346,637,088 actual positional-read bytes,24.179s resident upload.
Normal2B SDK:187 matrices,414 windows/227 flights,3,867,549,696B
physical upload,104,996,864B padding. Tight2B SDK:187 matrices,
227 windows/40 flights,3,762,552,832B upload,zero padding. Both
exact replay, language pipeline owner1/stages2/final tokens3,
native and tokenizer retired,4GiB device context,10,820,471,254B
host with support,unfenced,closed. All18 cold benchmark loads
and324 warm/measured requests passed, not a pooled timing estimate.
X2 retired to259,776,512B VRAM,idle0%,no KFD process.
Affected five workspace phases passed; prior full13 qualification
retained, not a new full13 run or GPU unknown-completion injection.

Run-local evidence: tmp/zg-pipeline-window-next/{screen.out,
boundary.out,final-abba.out,state-08.log,state-2b.log,state-27b.log,
normal.log,tight.log} on X2; L5 source/gpu/cache/sdk/tooling logs
and exact boundary.patch. Temporary execution instrumentation
removed; production contains no diagnostic selection override.

X2-05 core revisit complete. Optional individual 8MiB+packing
ablation, cross-matrix first-window overlap and independent
discrete-device DMA remain separate untested follow-ups, not
refusals or measured losses. Next X2-06 actual 0.8B/2B native
C16/C32/C64, then 27B where actual fit permits.

## 8 Dec — bounded resident host preparation overlap

Control100cb08e, selected default conditional on actual host admission.
One joined load-scoped host-only worker, one outstanding next-window
flight, two independently charged staging/packing owners. Synchronous
first window, then prepare the next distinct region before submitting
the current copy on the unchanged scoped HIP actor. Checkpoint only
after the original exact-view physical barrier. Reuse the uniquely
retired owner, never a live copy's storage; the original pending
UploadOwner/quarantine retains current transfer authority. The worker
performs the same authenticated source reads, finite scan and exact
packing; main rechecks the sealed original row binding. No new native
stream, device event, durable cache, dependency or public switch.
One bounded channel in each direction; flight Drop closes/joins and
drains unsent results. Actual worker stack reservation before spawn;
close releases only after join. Refusal to admit/start a worker uses
serial loading; actual concurrent Resource refusal retires the current
copy, disables and joins the worker, then retries the next row region
serially. No masking of source/numerical/copy errors. Optional scratch
cannot force smaller transfer tier. Non-pipeline paths preserve the
accepted packing and per-matrix fallback.

24/8/1MiB remains selected. Additional cold host envelope for
24MiB prefetch is101,728,256B (97.016MiB), second window plus
1MiB worker stack; no global cap expansion. Actual staged allocations,
packing, bounce and auth stacks retain their individual reservations.
Direct bulk windows >8MiB and multi-window matrices only, with actual
double-window host headroom. 27B observed host upper15,125,414,712B,
actual worker selected. Alternating retired owners do not automatically
reuse the immediately preceding authenticated extent; no claimed
cross-flight boundary-byte saving in this trace.

Fresh original27B BF16 CLI, X2 gfx1151/ROCm7.2.4, context1024,
active/cohort8,75GiB budget,24MiB,32 auth workers, parallel HIPRTC.
Ordinary filesystem cache, one warm and one measured C1/C8 47+3
wave per process. Initial ABBA and final BAAB (fallback hardening
and focused host lifetime test between builds, no intended change
to the admitted fast path). Keep the sets distinct.

| Order / source | Control A1/A2 s | Candidate B1/B2 s | Control→candidate median s |
|---|---:|---:|---:|
| Initial ABBA |41.602/41.109|38.847/38.853|41.356→38.850|
| Final BAAB |40.605/41.361|40.857/39.107|40.983→39.982|

Initial -2.506s/-6.06%; final -1.001s/-2.44%. Three of four adjacent
order-pairs favor candidate; final first pair +0.253s, second
-2.255s. All144 warm/measured requests exact IDs, text, usage and
length finish, eight clean retirements. Limited short serving
samples show no material steady-state change; no pooled performance
claim across differently built candidates. Initial failed rebuild
was Rust E0499 in pressure fallback, corrected by consuming the
flight before reborrowing the worker; not a GPU/performance result.

Separate final instrumented state profile, context512/cohort8:
498 matrices,2,668 windows,54,286,417,920 physical bytes. Actual
2,170 next-window preparations; all2,170 intersect their preceding
copy-through-barrier interval, 2,073 intersect actual HIP copy API.
Per-flight monotonic timestamps from preparation, original actor
hipMemcpyHtoDAsync invocation and exact completion. All intervals
paired against the actual bytes and submission; no GPU clock/DMA
or kernel-consumer overlap inferred. X2 unified memory.

| Observed 27B interval | Seconds |
|---|---:|
| Resident upload (inclusive) |24.169|
| All copy-through-barrier intervals |3.846|
| All actor submit intervals |3.593|
| All actual HIP copy API calls |2.920|
| Copy-through-barrier with prefetch |3.620|
| Preparation intersecting those intervals |3.561|
| HIP copy API with prefetch |2.771|
| Preparation intersecting HIP copy API |2.755|
| Next-window preparation |19.077|
| Preparation tail after completion |15.516|

Copy API overlap is not extra additive to the copy-through-barrier
overlap. These are separate instrumented timings, not a new matched
comparison to historical26.026s resident upload. 2B actual227/227
flights overlap copy interval,201 intersect API,0.186/0.147s overlap;
0.8B182/182 and164,0.090/0.058s. No trace-derived DMA bandwidth.

Qualification: initial affected source/gpu/sdk/cache/tooling passed;
final focused host test using original matrix fixture passed actual
prepared result, dropped-flight join/release and typed stack-pressure
refusal, then final source/gpu gates passed. Physical state/SDK
replay passed all10 original state/logit witnesses per0.8B/2B/27B,
normal24GiB and tight10,769MiB SDK replay, pipeline2/owner1/final3
tokens, joined native/tokenizer retirement, context4GiB and host
10,820,471,254B restored, no fence. Tight2B observed padding0,
40 actual prefetched windows (40/40 copy intervals,39 HIP calls),
0.062s/0.049s overlap, upload0.894s. Normal2B227 actual flights,
227/227 copy overlap,205 HIP calls, upload1.259s. All physical
processes retired to259,776,512B VRAM, busy0/no KFD. Prior full13
gate retained; no new full13 sweep or new GPU unknown-completion injection.
Run-local tmp/zg-prefetch-next: L5 gate.log/final-gate.log;
X2 abba.out/baab-final.out/state-{08,2b,27b}.log,normal.log,tight.log,
overlap.out, overlap.py. Witness observer only, not release inputs.

Next X2-05: this materially changed mechanism warrants controlled
pipeline window-size screen, retaining original24/8/1MiB baseline.
Consider16/32/64/128MiB only with full double-window host pricing,
actual fit, exact coverage and joined lifetime; report policy
unavailability distinctly. Adjacent authenticated boundary reuse
across concurrent immutable owners may recover read/hash overhead;
only retain actual charged bytes of same original held descriptor,
not hash-only permission. Measure actual read volume if exploring.
No inference of independent DMA from current host overlap. Keep
X2-06 wider cohorts next after useful resident-transfer work.

## 8 Dec — load-scoped source and pitched packing reuse (not selected)

Control25817315, all13 prior workspace phases completed on unchanged
source (a0d5483f records resumed five). Candidate uses an optional
load-scoped UploadScratch. Consume the original uniquely retired
TensorWindow and PackedBuffer after the physical barrier; separate
packed allocation charge from per-copy bounce. Retain exact capacity
under the original source issuer; cross-matrix/shard reuse retains
allocation only, unless actual bytes are adjacent on the same held
shard with unchanged stamp. Fully reread/hash all other extents;
source corruption/foreign owner/ordinary bounds remain fail-closed.
Restore existing small-window cache eligibility with reusable staging
on cache miss. No second in-flight owner, new cache, global policy or
new dependency. Optional scratch cannot force smaller transfer tier:
drop it and re-evaluate fit. Dense route retains conservative charge.

Original27B context1024/cohort8/75GiB, X2 gfx1151/ROCm7.2.4,
same24/8/1MiB,32 auth workers, parallel HIPRTC. Two fresh-process
ABBA/BAAB sets using the same release binaries, ordinary filesystem
cache, one warm and one measured C1/C8 47+3 wave per load.

| Order | Control A1/A2 s | Candidate B1/B2 s | Control→candidate median s |
|---|---:|---:|---:|
| ABBA |43.608/41.341|42.103/42.109|42.474→42.106|
| BAAB |41.346/42.851|42.847/42.849|42.099→42.848|
| Pooled | | |42.099→42.478|

All144 warm/measured requests exact IDs, text, usage and finish,
eight exit0/physical retirements. Short serving samples unchanged.
Order-sensitive result, pooled +0.379s/+0.90% slower; not a
worthwhile selected gain. No model-level claim against any of the
individual mechanisms in isolation. Keep the clean optional primitive;
ordinary text cold load passes None, retains accepted per-matrix source
reuse, original small-tail bulk fallback and original direct packed
Bytes + combined copy/bounce reservation. Shared pack_rows preserves
single-pass zero padding and checks capacity before filling.
No public switch, default change or unqualified fallback.

Separate instrumented candidate context512/cohort8 profile:
498 matrices,2,668 windows,53,786,705,920 logical/
54,286,417,920 physical bytes. Actual source staged groups2,567
(previous selected trace2,668); reused2,421 source allocations,
2,279 retained1MiB boundary extents (2,389,704,704B),
actual reads54,077,153,056B. All 101 additional read groups in
the prior selected trace removed by restored ordinary cache eligibility.
Actual packed windows2,464; recycled2,461 (three new allocations),
max retained packed capacity25,154,816B; not aggregate peak RSS.
Previous source/pack present at497/495 of498 matrix starts; presence
does not prove a successful reuse. Prior selected trace had1,809
source allocation/boundary reuses and54,675,889,952B reads.
Current read volume is598,736,896B smaller than that historical trace,
not a newly matched phase comparison.

| Observed candidate phase | seconds |
|---|---:|
| Inclusive authenticated read |19.193|
| Positional IO (nested) |14.758|
| Extent verification (nested) |3.726|
| Allocation/reuse/metadata (nested) |0.572|
| Finite validation |1.657|
| Packing/admission |2.500|
| Submission |3.306|
| Barrier |0.116|
| Whole resident upload |26.864|

Historical selected profile26.026s upload,18.276s inclusive read,
2.670s packing/admission. Do not attribute the separate trace
difference to a particular change without a fresh matched phase
comparison. Actual allocation savings not enough to justify combined
selector; pack-only/source-only/cache-only benefit unmeasured.

Combined candidate qualification: all40 source tests including
cross-shard exact reuse, original-shard corruption and zero final
charges pass. All10 state/logit witnesses per0.8B/2B/27B exact,
normal/tight SDK replay and physical retirement pass. Combined
workspace gate passed source/gpu/cpu/sdk/cache/references/cpu-product/
serving; cancelled during native-protocol once combined selector
not selected, no failure. Final retained-source affected source,
gpu, sdk, cache and tooling phases pass; prior accepted production
path has all13 gates. Final uninstrumented default CLI 27B
smoke41.863s, C1/C8 exact and clean retirement (single load,
not a matched improvement). Actual final explicit Some scratch
interface (temporary witness only) passes all10 original2B
state/logit digests, tight zero-padding SDK and joined retirement.
All owned GPU runs ended at259,776,512B VRAM, busy0/no KFD.
The full13 gate was not repeated on the dormant final interface;
reuse completed baseline/combined coverage plus affected final
checks. No production selection of the combined mechanism.
No new unknown-completion fault injection; original coverage and
quarantine preserved. Run-local tmp/zg-pack-reuse-next:
abba.out,baab.out,state-{08,2b,27b}.log,normal.log,tight.log;
L5 gate.log and retained-gate.log; X2 retained-default-0-retained-cli.log,
retained-state-2b.log,retained-tight.log. Temporary witnesses removed.

Next X2-05: independently admitted host read/pack prefetch, actual
copy/consumer overlap. The existing source actor submit_blocking and
hipMemcpyHtoDAsync host interval account for ~3.2s while the
completion barrier is only ~0.11s. Do not equate the latter with
copy time or infer DMA bandwidth. One load-scoped joined host worker,
bounded second scratch with actual source/host charge and stack,
original actor/stream/coverage/quarantine; prefetch only preparation
of a distinct next window while issued storage remains immutable.
Alternating buffers lose immediate adjacent-boundary reuse unless
actual verified boundary bytes also remain charged. Compare
end-to-end and overlapping intervals, not queue count.
Retained cross-matrix scratch is available for that new consumer;
no repeated identical combined experiment.

## 8 Dec — recycle completed resident source staging

Control fafe9a5a (selected finite/dense source a6cbc26f). Same admitted
original BF16 source, actual completion barrier and immutable row coverage.
An adjacent bulk window may consume uniquely retired TensorWindow
storage from the exact same sealed matrix issuer. Keep the original
payload/offset capacity charge, resize within it, and recover at most
one window after the original physical checkpoint and Arc uniqueness.
Insufficient capacity drops the old allocation before fresh admission;
foreign/incompatible binding or cached storage falls back to verified
bulk reads. When the previous final extent is the next first extent,
copy the actual retained bytes to the new leading range only if the
original held descriptor stamp agrees before and after the operation.
Changed stamps reread and hash all extents; NTFS does not skip hashes.
All new ranges retain independent SHA checks, all consumed BF16 values
retain finite validation, exact original coverage and padding. No new
durable cache, unsafe code, second in-flight allocation or changed
unknown-completion authority. Enable only for direct admitted >8MiB
windows; the 24/8/1MiB policy and smaller ordinary paths remain.

Fresh original27B context1024/cohort8/75GiB on X2, same compiler/auth
policy, two fresh release binaries, ABBA, ordinary filesystem cache.
One warm and one measured C1/C8 47+3 wave per load. No instrumentation
in matched CLI binaries.

| Arm | Ready seconds |
|---|---:|
| Control A1 | 43.368 |
| Candidate B1 | 41.359 |
| Candidate B2 | 41.349 |
| Control A2 | 42.105 |
| Median control→candidate | 42.737→41.354 |

Both paired orders improve, -1.382s/-3.23%. All72 warm/measured
requests exact IDs, text, usage and length finish; four clean physical
retirements. Short C1/C8 samples show no material steady-state change.
Do not combine this with historical matched controls.

Separate same-instrumented-binary 27B state profile (context512,
cohort8), temporary reuse-disable control and candidate. Same 2,668
upload windows, 53,786,705,920 logical/54,286,417,920 physical bytes.

| Measured scope | Control | Reuse |
|---|---:|---:|
| Allocated staged read groups |2567|2668|
| Recycled allocations |0|1809|
| Fresh stage allocations |2567|859|
| Actual read bytes |56,466,857,760|54,675,889,952|
| Reused authenticated extent bytes |0|1,896,873,984|
| Allocation/admission/metadata/reposition s |1.217|0.446|
| Positional IO s |14.459|14.259|
| Extent SHA/worker time s |3.504|3.451|
| Inclusive authenticated read s |19.314|18.276|
| Finite scan s |1.730|1.664|
| Packing/admission s |2.919|2.670|
| Upload submit s |3.274|3.217|
| Barrier s |0.117|0.110|
| Resident upload s |27.528|26.026|

Actual retained1,809 boundary extents at1MiB each. The candidate
also replaces some small ordinary cache hits with bulk tail reads:
101 additional staged read groups and105,906,176 bytes of rounded coverage
relative to the control. Net actual positional IO decreases1,790,967,808B;
do not claim every retained byte is a net SSD saving. Timers are nested,
and positional IO includes filesystem/cache behavior, not measured disk
or DMA bandwidth. Staging savings lead; packing buffers themselves
are not yet recycled. Separate source profiles:0.8B160 and2B204
actual recycled allocations and boundary extents.

Qualification: all40 source extent/tensor-window tests pass. The first
fixture incorrectly expected a smaller allocation to serve a larger
rounded tail; corrected extent geometry tests actual reuse and changed
boundary rejection. All10 state/logit witnesses per0.8B/2B/27B
cross-binary exact against accepted digests, plus all10 on 27B
same-instrumented-binary control. Normal24GiB and tight10,769MiB
SDK replay/pipeline pass, original selected owner1/final tokens3,
joined native/tokenizer retirement, context4GiB and host
10,820,471,254B restored, no fence. All owned physical processes
returned to259,776,512B VRAM, busy0/no KFD. Existing unknown
completion fence retained; no new direct upload fault injection.
Full isolated workspace gate completed source, gpu, cpu, sdk, cache,
references, cpu-product and serving (8/13). At the requested turn
boundary explicitly cancelled during native-protocol, no test failure
reported. Resume native-protocol, native-ui, acquisition,
portable-release and tooling on unchanged source before full acceptance.
Resumed all five remaining phases on unchanged signed25817315:
native-protocol, native-ui, acquisition, portable-release, tooling
all passed (gate-resume.log, exit0). All13 workspace phases now
complete; physical results unchanged. No unsupervised jobs.
L5/X2 run-local tmp/zg-upload-reuse-next; gate.log and
source-tests-final.log on L5; abba.out, state-{08,2b,27b,27b-control}.log,
normal.log and tight.log on X2. No diagnostic overlays in production.

X2-05 remains open: examine clean packed allocation reuse under
original retained charge, useful across-matrix reuse, preserve small
cached tail eligibility where worthwhile, and independently admitted
host prefetch/copy overlap. Do not skip the completion barrier or
add extra in-flight storage without pricing and joined retirement.
No broader window sweep until a material mechanism change.

## 8 Dec — packed finite BF16 validation and dense direct resident upload

Control33b37619; selected a6cbc26f. X2 gfx1151/ROCm7.2.4, original
cached Qwen BF16; ordinary filesystem cache, not forced cold SSD.
One portable little-endian BF16 validator checks four words at once
without cross-lane borrow, allocation, alignment assumption or unsafe.
All 65,536 encodings exercised in every packed lane and the tail;
odd lengths refuse. Shared resident finite check (including CUDA
qualification's existing source path); no arithmetic or source
authentication change. Native dense resident upload no longer requires
padding; retain the original scoped direct actor and its allocation
identity, exact window binding, barriers and quarantine. Non-scoped
dense fallback and pitched actor requirement preserved. Existing
24/8/1MiB fit,32 auth workers and parallel HIPRTC unchanged.

Two matched ABBA sets, fresh CLI release processes, context1024,
active/cohort8, 47+3 tokens, one warm and one measured wave each
C1/C8. Initial control-only 27B revalidation49.875s (not included
in ABBA). No instrumentation in matched executables.

| Workload / total device budget | Control A1 s | Candidate B1 s | Candidate B2 s | Control A2 s | Median control→candidate s |
|---|---:|---:|---:|---:|---:|
|27B /75GiB|46.864|41.871|41.610|46.107|46.485→41.740|
|2B /10,769MiB|13.291|9.024|9.276|13.038|13.164→9.150|

27B readiness -4.745s/-10.21%; tight2B -4.014s/-30.49%.
Both order-pairs improve. All144 warm/measured requests across the
eight matched loads and all18 initial-control requests exact IDs,
output, usage and length finish. Every process exited0 and returned
GPU to259,776,512B VRAM, busy0/no KFD. Limited serving samples:
no material steady-state improvement asserted. Do not combine these
with prior45.986s historical matched control.

Separate actual state/SDK observer (temporary overlay, NOT the matched
CLI timings): 27B selected499,712,000B padding,24MiB,2,668 windows,
53,786,705,920 logical bytes and54,286,417,920 physical bytes.
Resident upload26.533s; inclusive authenticated read18.632s, finite
scan1.637s, packing/admission2.807s, submit3.223s, barrier0.116s.
Total staged charge observed56,626,491,152B includes rounded/cache
and metadata charges; it is not an exact SSD IO count. Earlier
finite scan ~5.6s is a historical profile, not a fresh matched phase
comparison. Tight SDK2B directly observed padding0,24MiB selection,
dense1,017,118,720B matrix in41 windows,227 total upload windows,
3,762,552,832 logical=physical bytes; resident upload0.915s with
0.556s read,0.106s finite,0.000231s staging,0.238s submission,
0.004610s barrier. Normal SDK retained104,996,864B padding.

Qualification: source/GPU selected gates and three encoding tests
pass; all ten state/logit witnesses for each original0.8B/2B/27B
cross-binary exact against accepted witness. Normal24GiB and tight
10,769MiB SDK pipeline/replay exact, selected owner1, final tokens3,
native/tokenizer retired, context4GiB and host10,820,471,254B
restored, no fence. Existing ownership/coverage primitives unchanged;
no new unknown-completion fault injection. All temporary diagnostic
overlays removed. L5/X2 run-local tmp/zg-transfer-economics-next;
source-gpu-gate.log,encoding.log on L5; abba.out,tight-abba.out,
state-{08,2b,27b}.log,normal.log,tight.log on X2.

X2-05 remains active. Next attack the inclusive authenticated read
and allocation cost. Recycle unique completed source staging only
after the original physical barrier; same sealed owner/admission and
exact retained capacity, no second durable cache. Reuse a repeated
boundary extent only as the original verified bytes under the existing
held-descriptor stamp/identity contract, never as a digest-only grant.
Fallback to full authenticated read on incompatible geometry/identity
or unavailable reusable storage. Keep charges until storage drops,
including cancellation/unknown completion. Measure allocation/zeroing,
actual repeated IO/SHA and separately admitted prefetch/copy overlap.
No assumption that more in-flight submissions are overlap; no window
sweep until a meaningful mechanism change or missing matched cell.

## 8 Dec — actual rocBLAS scratch requirements and planned geometry capacity

Control8531102e, X2 gfx1151/ROCm7.2.4, actual installed librocblas
5.2.70204. Existing one-stream provider and original resident leases.
The default64MiB is not a physical or vendor upper limit. New immutable
workspace bytes on the attached provider; all GEMM, paired GEMM,
direct solve, factor and factored solve binding extents and the actual
rocblas_set_workspace call agree with this capacity. Original exact
length/alignment/nonoverlap/service/read/write checks and flight
ownership remain. Default existing text64MiB allocation unchanged;
future planned workloads may admit a different size without changing
the vendor backend's constants. Dense requirements use actual owned
workspace. No global host/device increase, new math or dependency.

Factored geometry metadata now preallocated from the actual distinct
planned (64,128,batches) singleton/packed geometries, with an exact
source host lease and checked vector capacity; no fixed8-entry table.
Cold configuration/allocation happens before attaching or creating
a native handle. Known invalid/insufficient configuration leaves the
original owner healthy; query/handle failures retain existing fence.
A full explicitly admitted table or unsupported panel returns optional
unavailability, not a measured loss. No eviction or growth in flight.
New original-actor query for direct and optional single-panel factored
workspace, using the exact existing solve ABI and inspected query
symbols. Unobservable/unsupported library or numerics mode => None,
not zero. Query uses start/stop and checked9/10 statuses, no device
math, preserves the actual handle and original numerical traversal.

Physical provider sweep: 1,400 query cells, all9/10 status, original
cached projection geometry inventory (dense and pitched, including
head) and proposed wider token/independent-batch dimensions.
630 BF16 TN,585 pointer-pair BF16,60 GDN FP32,30 actual two-block
factor SGEMMs and37 inversion queries reported0 extra workspace.
36 direct and22 supplied-inverse TRSM queries positive. Ordinary
provider own32MiB initial size unchanged by diagnostic query. These
are size observations, not proof of executing every proposed shape.

| Order64 independent batch | Direct MiB | Factored MiB |
|---:|---:|---:|
|16|1|0.5|
|48|3|1.5|
|128|8|4|
|384|24|12|
|768|48|24|
|1024|64|32|
|1536|96|48|
|2048|128|64|
|3072|192|96|

Current16/48 heads x8 max384 batches: direct24MiB, factored12MiB.
Small-model C64 (1024 independent heads) direct64/factored32.
27B C16/C32/C64 (768/1536/3072 heads): direct48/96/192,
factored24/48/96MiB. The existing64MiB does not block current
C8; direct C32 and both C64 methods may be policy-blocked at64.
Order128 doubles those order64 values (same128 RHS columns).
Order256 direct768 batches144MiB; order512 direct3072 batches960MiB.
Factored order>128 is a single-panel layout/implementation restriction,
not a workspace limit or measured negative. Wider recurrence/geometry
remains X2-07; no larger GDN regions or cohorts enabled by query alone.
Use actual provider query plus complete live fit for wider plans.

Physical original-actor leased workspace64/128/256/64 (bookend):
existing owned lifecycle qualification expanded in run-local overlay
only, one cycle per arm, exact original BF16 GEMM, NN/NT/TN FP32,
direct and shared-factor-two-RHS checks,17 planned geometry slots.
Query actual provider (direct and optional factored), require actual
fit before launching. All short scratch views refused before write;
actual independent lower matrices have unit diagonal and -1 subdiagonal,
patterned RHS, exact row-prefix output oracle. One warm and three
timed device profile intervals, each two original RHS solves plus
one shared factor for factored route. Full outputs validated on every
repetition. Not a trained-model performance benchmark.

| Order/batches | Method | 64 MiB ms | 128 MiB ms | 256 MiB ms | 64 repeat ms |
|---|---|---:|---:|---:|---:|
|64/384|direct|7.070817|6.984081|6.995420|6.980772|
|64/384|factored|1.333125|0.760141|0.749381|0.759430|
|64/1536|direct|unmeasured|30.957144|30.109936|unmeasured|
|64/1536|factored|3.621187|3.629877|3.615797|3.618617|
|64/3072|direct|unmeasured|unmeasured|59.876034|unmeasured|
|64/3072|factored|unmeasured|6.952661|6.874684|unmeasured|
|128/1536|direct|unmeasured|unmeasured|93.507004|unmeasured|
|128/1536|factored|unmeasured|40.144939|39.970463|unmeasured|
|256/768|direct|unmeasured|unmeasured|54.938461|unmeasured|

All executed cells exact; unmeasured cells were explicitly insufficient
admitted scratch, never executed. Order256 factored separately
unsupported panel. 64MiB admitted14/17 factored geometry rows;
128/256 admit16/17 (last is order256), first retained and reusable.
The repeat64 and larger128/256 controls agree for common shapes;
do not treat first64 factored384 timing drift as capacity speedup.
Extra scratch has no established gain once required size fits.
At64/3072, factored6.875 vs direct59.876ms on256MiB (8.71x);
both available and physically executed with exact integer results.
Keep64MiB default for current original text until a smaller-scratch
whole-model candidate is qualified; query screen suggests32 may
suffice for current stock shapes, not proof for every provider policy.
128MiB suffices for the order64 factored C64-size operator;256MiB
also covers direct. No claim of actual C64 full-model fit/performance.

Final small correction separates configure (known invalid extent or
host-table admission failure) from handle attachment/creation
(unknown native failure keeps original fence). Full planned table
retains ordinary optional refusal, never evicts. Final128MiB physical
repeat: invalid nonaligned cold extent refused while original owner
remained healthy, valid attach succeeds,16 retained exact geometries,
short views refused, all6 applicable wide direct/factored cells exact,
one joined lifecycle. Original64/128/256/64 campaign preceded only
that cold known-refusal correction; successful execution ABI identical.

Final candidate physical state replay: original0.8B/2B/27B all10
singleton/B2/B4/B8 ragged and aligned/split-prefill witness digests
each match the prior accepted controls. Actual2B SDK normal24GiB
and tight10,769MiB profiles:51 requests (34 timed) exact expected
IDs, actual fused8 on C8, pipeline2/native/tokenizer retirement pass,
no fence. All physical work joined; GPU returned259776512B/busy0,
no KFD owner. Final invalid-cold and short-view refusals exercised;
no new physical unknown-completion fault injection. Diagnostic build
type mismatch and early width2-only replay runner corrected, not
performance failures. All13 workspace phases passed; last known-cold
refusal correction also passed the final targeted source/GPU rerun.
Run-local X2 evidence tmp/zg-rocblas-workspace-next/{query.log,
wide-64.log,wide-128.log,wide-256.log,wide-64-repeat.log,
wide-final-128.log,final-run.log,state-2b.log,state-08.log,
state-27b.log,normal.log,tight.log}. No temporary witness changes
retained. Next X2-05 resident transfer economics; wider model
admission and provider sizing X2-06/07.

## 8 Dec — standalone HIP two-member cohorts and active2/3

Control82a30a54. Admit explicit width0/2/4/8 in shared serving profile,
configuration/CLI, HIP cold admission and original resident cohort
preparation. Auto chooses2 at active2/3; scheduler advertises [2,1]
and retains independent session roots, phase/frontier compatibility,
original finite/greedy observation and commit/cancellation contract.
No B3 kernel or padding. CUDA auto candidate set and explicit
standalone eligibility remain0/4/8 (2 refused before source IO).
Native V2 greedy arena and its member-dependent prepared kernels
now follow cohort_width.max(1), not active session count; selected-row
gather specializations also follow that native width. Root reserve
still exactly2*active+2. Existing primitive reuse, no new math,
backend, scheduler, budget or dependency.

X2 gfx1151/ROCm7.2.4 original BF16; actual native max-width2,
context512. State/logit/packet withheld and original root clear:
2B active2 and0.8B active2 all four exact witnesses each equal to
prior accepted B2 subcohorts in max-width8. 27B active3 actual B2
passes independent aligned-vs-ragged full-logit/state and compact
greedy, aligned/split prefill and withheld publication; singleton
digest exact against prior27B. Separate max-width4/active4 27B
control same B2 witness checks the new capacity; original112 domains
vs42 domains each small model. No new numerical reference repin.

Actual native 2B public SDK context1024/output3/device24GiB,
same held executable and previous47-token prompt, offered1/2/3/6.
One warm and two measured waves each; no forced equal arrival
schedule beyond issuing the finite population. Active2 sequential,
active2 native2, active3 native2, active3 sequential; independent
roots observed, expected original IDs [248068,198,90700], exact
repeat/output/usage/retirement. Six requests force refill beyond
the active limit. Actual native widths2 only (no width4/8), peak
active2/3 as configured, no cohort admission refusals or failed
GPU quanta, all pipeline2/native/tokenizer retirement checks pass.

| Active | Offered | Sequential tok/s | B2 tok/s | Seq median ms | B2 median ms |
|---|---:|---:|---:|---:|---:|
|2|1|36.680|36.564|81.789|82.047|
|2|2|36.025|70.070|166.549|85.628|
|2|3|36.270|53.682|248.137|167.654|
|2|6|36.660|70.210|490.994|256.372|
|3|1|36.277|36.446|82.696|82.313|
|3|2|36.037|70.348|166.497|85.291|
|3|3|36.679|53.897|245.371|166.985|
|3|6|36.776|53.811|489.451|334.505|

Pooled aggregate output/time; 2 timed waves per cell, not an ABBA
repeated-load selection of throughput. Actual B2 primitive already
qualified; standalone configuration now measured ~1.945x C2, no
meaningful C1 change. Active3's singleton survivor work means the
even offered6 population is slower than active2's full pairs;
do not infer actual B3 execution. Revisit pairing/fill/scheduling
under mixed arrivals X2-09, and wider cohorts X2-06.
Four initial loads:96 timed/144 incl warm exact requests; no
state sharing, padding, or hidden larger cohort. SDK test reuses
existing population helper with actual active capacity and supported
offered2/3, actual fused observation bounds and per-wave fused
counter delta rather than cumulative singleton assertion.

Former minimum capacity control active4/width4, same 2B SDK:
C1/C2/C3/C6 36.075/70.259/53.846/95.102tok/s, B2 at C2/C3 and
actual B4 also at C6. All24 timed/36 incl warm exact; root identities,
pipeline2 and retirement pass. 27B width4 active4 control: all
four B2 hashes equal standalone active3 width2; original B4 ragged
and aligned/split prefill also pass, no numerical/layout regression.
Actual preflight model requirements (not observed RSS/VRAM peaks):

| Model, context | Active / width | Roots | State reserve bytes | Model required bytes |
|---|---|---:|---:|---:|
|2B,1024|4/4|10|458096640|6621894096|
|2B,1024|3/2|8|366477312|6509754984|
|2B,1024|2/2|6|274857984|6418135656|
|27B,512|4/4|10|2259681280|59005169616|
|27B,512|3/2|8|1807745024|58491720552|

2B reduction194.319MiB active2,106.944MiB active3 vs4/4.
27B reduction489.663MiB active3 vs4/4. Actual required bytes
include optional retained geometry; no change to global budget.
Other cells separately measured; do not claim this is a change to
GPU total memory or every model's peak.

Ordinary CLI Auto physical smoke2B native, context1024 active2 and3:
health reports selected2, widths[2,1], max_members2 and max_tokens128,
unequal_decode=true; actual B2 fused wire observations, no B4/8 or
admission refusal, exact IDs/usage/length on offered2/6 and3/6,
17 requests total, two clean retirements. First HTTP smoke checked
the old wrong diagnostic field name and stopped after correct IDs;
fixed shared tools/serve-bench.py validation/self-test to actual
wire gpu.fused_cohort (not native_cohort), then completed. No production
wire schema change. Corrected source-free comparator self-test passes.

Reference (TorchCpuAvx2Bf16MixedV1) HIP0.8B active2 width0/2,
context1024 same prompt/C1/C2, exact IDs [248068,198,90700] across
18 requests (12 timed), nine B2 publications in width2, no wider
width/admission refusal, both pipeline2 and retirement pass.
C2 pooled16.337→17.967tok/s, limited smoke not a new numerical
reference qualification. This covers the other HIP auto selection;
CUDA eligibility unchanged. No new physical cancellation/fence fault
injection; original withheld-publication state test exercised.
All physical owners retired; original idle GPU259776512B/busy0/no KFD.

Run-local X2 tmp/zg-cohort2-next/{qualify.log,extra.log,
wire-and-reference.log,state-2b.log,state-08.log,state-27b.log,
state-27b-control4.log,sdk-{2-0,2-2,3-2,3-0,4-4}.log,
reference-{0,2}.log,cli-auto.log}. L5 same scripts/patches,
target/cohort2-next-gate.log: all13 workspace phases passed.
The comparator field correction landed before tooling and its focused
self-test passed. Temporary witness overlays removed;
existing ignored physical test helpers generalized rather than new
fixtures. X2-04 provider workspace/geometry query next.

## 8 Dec — select native HIPRTC compiler workers

Control2d778927. Ordinary Linux HIP CLI registers its own held ELF
(/proc/self/exe) after the private worker entry check; SDK embeddings
can explicitly register a trusted executable or keep serial. Existing
gfx1151/runtime admission, up to16x480MiB address-space bounds plus
512MiB parent within8GiB, exact source reuse, joined compiler lifetime,
module admission and fallback/fence contract unchanged. No new
dependency, binary, persistent executable cache, or memory-policy
expansion. Source change for selection only main.rs registration.

Original27B BF16, X2 gfx1151/ROCm7.2.4, context1024/cohort8/75GiB.
One instrumented candidate-capable executable ABBA, fresh processes,
ordinary filesystem cache, not forced cold SSD. Original24MiB window
and32-worker authentication policy. One warm and five measured C1/C8
47+3 waves per load. Require actual worker selection, 93 distinct
generated source strings, exact common source/code digest mapping,
same actual module/weight geometry and no live children at readiness.
All180 timed (216 incl warm) requests exact; four clean retirements.

| Arm | Ready s | Source scan s | Catalogue s | RTC s | Upload s |
|---|---:|---:|---:|---:|---:|
| serial0|60.901|11.151|17.040|15.423|30.640|
| parallel1|45.858|10.324|3.126|1.750|30.750|
| parallel2|46.115|10.400|3.152|1.728|31.047|
| serial3|60.908|10.452|17.599|15.952|31.335|
| serial median|60.904|10.802|17.320|15.687|30.988|
| parallel median|45.986|10.362|3.139|1.739|30.899|

Both comparison orders win. Readiness -14.918s/-24.49%;
catalogue -14.181s/-81.88% (5.52x), compiler-only -13.948s/-88.91%.
Same106 independent module routes,93 compiled code objects totaling
1,408,056B per arm,498 matrices,54,286,417,920 physical weight bytes,
2,668 windows. Parent VmHWM911164/921212KiB serial,844308/843000KiB
parallel; separate worker peaks not included. No steady-state gain
asserted; C1/C8 within ordinary noise.

| Workload | Pooled tok/s serial→parallel | TTFT ms | Delivered ITL ms |
|---|---:|---:|---:|
| C1 47+3 |3.36720→3.37078|376.856→376.184|256.681→255.839|
| C8 47+3 |11.25183→11.24131|1532.951→1536.483|304.019→303.140|

Fresh-process source variation resolved diagnostically: first two
actual CLI captures93 each,89 common with exact code digests.
Remaining four pairs differ exclusively by bijections of generated
shared-memory slice variable names. Their complete source texts become
identical under those diagnostic identifier substitutions; offsets,
types, operations and order unchanged. Upstream cubecl-opt
AllocateSharedMemoryBlockPass collects analysis.allocations.values()
before replacing slice operations, explaining variable assignment order.
No normalization used for compilation, code reuse, acceptance or
runtime changes. Every original exact source independently recompiled:
serial capture via actual native16-worker protocol93/93 byte-identical,
2.030s, sampled aggregate RSS2,254,028KiB, max individual VmPeak384,000KiB.
Parallel capture via one native compiler process93/93 byte-identical,
15.759s, VmPeak385,532KiB. Same explicit target and selected runtime
identity as production, enforced480MiB per child. No source substitution
or code-object cache. Earlier opt-in eligibility/mapping failures are
superseded, not negative timing evidence.

Additional real failure load: kill one actual owned child after valid
handshake, all16 joined (success=false, unknown=false) BEFORE serial
RTC begins. Failed parallel attempt3.096s; original serial catalogue
17.327s; ready63.405s. All93 resulting code/source mappings exact on
common input, nine timed (18 incl warm) requests exact, no children
at readiness, healthy physical retirement. Unknown wait/fence fault
not injected; original fence retained. Total189 timed/234 incl warm
requests across five loads; GPU returned to259,776,512B, busy0/no KFD.

Final physical exact replay:27B4/4 original112 domains (16 workers,
93 unique/106 modules,84.21s);2B10/10 (16 workers,96/116,19.24s)
and0.8B10/10 (16 workers,92/103,13.37s),42 domains each. SDK2B
normal24GiB (16 workers,96/116) and tight10,769MiB (16 workers,
90/94) both exact pipeline2, one selected owner,3 final tokens,
native/tokenizer joined retirement and no fence. Host/context
retention10820471254/4294967296 bytes unchanged. State/SDK parent
has temporary selection observer and explicit registration of the
actual uninstrumented production worker ELF; all temporary test
and benchmark overlays removed. All13 final workspace phases
pass (L5 target/rtc-select-next-gate.log). Select ordinary CLI default
on the qualified policy; unobservable identity, unavailable/trusted
worker executable, insufficient admitted width, other backend/target,
or previous serial compiler usage keep the original serial route.

Run-local X2 tmp/zg-rtc-select-next/{bench.log,qualify.log,
rtc-0-serial.log,rtc-1-parallel.log,rtc-2-parallel.log,rtc-3-serial.log,
rtc-4-fallback.log,captured-serial,captured-parallel,candidate-state27.log,
state-2b.log,state-08.log,normal.log,tight.log}. L5 same run-local
patches/scripts. Next X2-03 standalone max-width2 and active2/3
eligibility; no further duplicate compilation campaign required.
Cold IO, wider source windows and overlap remain separate X2-05.

## 8 Dec — bounded native HIPRTC subprocess catalogue (opt-in checkpoint)

Control3415f85f. Native Rust private compiler-only entry and explicitly
registered trusted executable; no PATH lookup, model-controlled command,
Python dependency, new package or persistent executable cache. Linux
gfx1151 resident source, original measured runtime policy only; same
loaded RTC identity, exact SDK include, target and optimization.
Original actor lowers all106 kernels, deduplicates93 exact source strings,
retains each route's entrypoint/geometry/shared-memory/IO metadata, loads
each module through the original checked admission and ownership path.
Children compile only: private socket frames, no model state or device
calls, bounded catalogue bytes and returned code, full joined lifetime
before any module load. Parent-death signal, exec close-range CLOEXEC,
480MiB address-space limit per child; admitted 16-worker maximum plus
512MiB parent reserve within the existing exclusive8GiB compiler charge.
Current measured host availability and independent work determine width.
No global memory allowance increase. Known failure joins children and
falls back serial before any module load; unknown retirement fences.

Initial native standalone compiler-only screen: 16 workers, 93/93 exact
code objects vs original captured state-test catalogue,1.847585s;
sampled aggregate RSS2,331,488KiB; maximum observed worker VmPeak
383,404KiB under its491,520KiB enforced address-space limit.
This is not full startup or full-process RSS. The subsequently added
identity check initially refused actual parallel admission: X2 Btrfs
stat device0:27 differs from maps superblock device00:25 for the same
canonical Nix library and inode213815359. map_files inspection refused
EPERM. Corrected to require mapped canonical path and inode plus exact
file stamp before/after load, without comparing incompatible device
representations. Existing actual host policy admitted8GiB; no physical
resource refusal and no parallel performance loss. Another early control
completed but its comparison against the earlier separately built
state-test kernel source identities was invalid; compare source/code
maps within the SAME CLI executable. Retired all diagnostic owners.

Corrected actual27B physical screen on X2: admitted width16 under the
original8GiB,93 distinct sources /106 modules. Child compile+join
1.858522s, complete native catalogue3.346035s; readiness48.368s,
scan10.715s, upload32.190s. Same498 matrices,54,286,417,920 bytes,
2,668 windows. All18 short requests (C1/C8 warm+measured) had exact
tokens/usage/length, all worker children retired before readiness,
healthy GPU shutdown to259,776,512B idle. C1 3.363tok/s and C8
11.359tok/s, limited one-wave screen only.

Same instrumented executable serial-after-parallel reached readiness,
catalogue17.241983s, scan10.464s, upload30.850s. The exact map assertion
then stopped before serial serving/timing record: four generated source
strings differ across fresh processes in each arm (89 common of93,
all89 common code digests equal;89/93 code multiset overlap).
Earlier independently repeated serial catalogues likewise overlap only
88 sources with the last serial catalogue, all88 common code digests
equal. Do not infer a compiler numerical defect from different inputs,
nor claim all93 equal across these model loads. Catalogue phase timing
is a useful observed screen (17.242 to3.346s, approximately5.15x);
not a completed matched cold-load/serving comparison. Both arms retired
cleanly. The standalone exact-input compiler screen remains valid.
Next compare compiler outputs on all93 identical actual CLI sources
using a passive capture or same-source validation, not normalize away
source differences; investigate nondeterministic source generation
if it persists. Complete matched repeat and full physical/failure gate.

Default CLI remains serial pending full physical qualification. The
compiler-only entry and explicit trusted host registration are retained,
not a selected ordinary startup path. Final source compile check
(qwen35-hip,serve) passed. Earlier workspace gate passed11 phases
(source,gpu,cpu,sdk,cache,references,cpu-product,serving,native-protocol,
native-ui,acquisition) before its timeout during portable-release;
tooling not reached. The final identity and exec-fd corrections were
made during that earlier gate, so do not claim a full final-tree gate.
Need repeat matched measurement, 27B/2B/0.8B exact state, normal/tight
SDK replay and actual child failure/retirement before default selection.
Prior32-worker authentication selection unchanged.

Run-local on X2 tmp/zg-rtc-process-next/{final-instrumented-cli,
final-bench.py,final-bench.log,final-0-parallel.log,final-1-serial.log,
native-screen.log,mapped-rtc.sh,eligibility-1-parallel.log,state27.sh,
state-small.sh,register-test-worker.patch,passive-test.patch}.
L5 target/rtc-process-next-gate.log, target/rtc-process-final-check.log.
Restore CLI registration only as a temporary qualification overlay
(or explicitly register the held final binary in existing state tests).
The active benchmark overlay includes registration; ordinary committed
CLI intentionally does not. A qualifying repeat must assert actual
worker selection and exact same-executable source/code mapping.

## 8 Dec — scale independent authentication through 32 workers

Control383530e4 (runtime8f3242c4). Original27B BF16, X2 gfx1151/
ROCm7.2.4,16 cores/32 logical CPUs, context1024/cohort8/75GiB,
selected24MiB single-pass upload. Sweep one instrumented executable,
fresh process per arm; ordinary filesystem cache, no forced cold SSD.
One warm and one timed C1/C8 47+3 wave per load. Separate scan/hash
requested widths; high-width diagnostic reduces per-hash-worker
minimum from2MiB to1MiB to avoid silently clipping24MiB at12 workers.
Actual independent shard count, chunk count and stack/buffer admission
still constrain width. No digest, source stamp, immutable descriptor,
ordered whole-file hash or completion policy change.

| Requested scan/hash | Verified open s | SHA s | Upload s | Ready s |
|---|---:|---:|---:|---:|
|4/4 control0|21.741|11.063|41.589|82.506|
|8/8|14.088|6.738|35.427|67.916|
|16/16|12.985|5.300|32.850|64.658|
|32/32|10.291|3.677|30.862|59.650|
|2/2|38.292|18.772|48.106|105.286|
|1/1|58.247|23.799|53.149|129.830|
|4/4 control6|22.198|11.252|41.871|82.460|
|32/32 repeat|10.058|3.813|30.654|59.662|
|4 median|21.970|11.158|41.730|82.483|
|32 median|10.175|3.745|30.758|59.656|

Selected high-width repeated gain: ready -22.827s/-27.67%;
verified open -11.795s/-53.69%; staged hash -7.413s/-66.44%;
resident upload -10.972s/-26.29%. Same498 matrices,54,286,417,920
physical bytes,2,668 windows;56,466,857,760 authenticated read bytes
and53,865 extents per arm. 32 request actually scans all18 shards
together;2042 large upload read groups use24/25 hashing workers
(675/1367),52,822,016,000 bytes in those groups. Smaller/tight
groups use fewer workers. Do not report full32-way hashing or
32 concurrent shards for these24MiB model loads. Both control
readiness values agree within46ms; both high-width values within12ms.
Source verification includes IO/manifest/header closure, and staged
SHA includes scoped-thread handling; not isolated hardware SHA rates.

All72 timed (144 incl warm) requests exact, eight healthy retirements.
Short serving controls C1~3.354 vs high-width3.363/3.376tok/s;
C8~11.465 vs11.342/11.389. Limited one-wave/load serving screen;
no steady-state gain asserted. No auth workers retained into inference.
VmHWM control897452/910512KiB, candidate920472/922760KiB;
not total system RAM or device memory. Actual GPU idle unchanged.

Production change only shared ssd_extent.rs: one measured
32-worker ceiling, one MiB minimum work per staged hash worker,
actual available CPUs/independent geometry and original typed
stack/buffer admission with serial fallback. No extra dependency,
persistent pool or environment switch. The metadata envelope already
sums all shard chunk records and stays unchanged; workers join before
staged bytes are exposed. Existing small/tight/corruption/retirement
tests reused. Focused source/cache phases passed.

Independent actual CPU-width screen, same original shard manifest digest,
one whole-file scan per process and three retained authenticated128MiB
spans (384MiB total) under512MiB diagnostic transfer/stack ledger. Rotate
spans, three warm + nine timed verification calls, no disk IO/copies
in timed section; all digests exact, original stage charge unchanged
after each call, zero charge after drop. All requested widths actual,
including32; reverse/repeat16 and32.

| Actual workers | Median ms | Effective GB/s |
|---|---:|---:|
|1|54.180|2.477|
|2|36.803|3.647|
|4|20.077|6.685|
|8|10.083|13.311|
|16|5.480 (5.543/5.416)|24.494|
|32|3.727 (3.806/3.648)|36.012|

Improvement persists through all32 logical CPUs; no universal saturation
claim beyond this hardware or on different memory/cache/IO workloads.
Selected cap32 is an engineering ceiling for this measurement, not a
physical prohibition. Actual work and admission reduce it; remeasure
wider hosts or different grain/worker lifetime when justified.
No persistent diagnostic runner/source/test in production. Run-local
X2 tmp/zg-auth-workers-next/{bench.log,repeat.log,large-hash-run.log}.
L5 target/auth-workers-next-gate.log.

Physical state/SDK gate: 27B exact4/4 against the prior selected
112-domain witness (passive RTC input/output capture only);
2B10/10 and0.8B10/10 exact uninstrumented,42 domains each.
Normal24GiB and tight10,769MiB SDK replay exact, pipeline2,
3 final tokens, native/tokenizer retirement, original context
host/device accounting restored. No new physical fault injection;
original failure/ownership mechanism unchanged. Source/cache workspace
phases passed; remaining11 not rerun on this auth-only diff.
All eight CPU span tests passed. All temporary diagnostic overlays removed.

### Remaining HIPRTC compilation — exact captured catalogue and parallel screen

Existing618ed965 reuse eliminated13/106 repeated generated sources.
On the actual27B state witness with the selected auth candidate, passively
capture only original RTC input/output pairs in run-local scratch, not
a cache and never loaded back as executables. All93 captured source
strings and93 code objects are distinct (source6,220,995B, code1,408,056B;
maximum source417,229B/code51,904B); target hip-kernel_gfx1151.
No additional byte-identical reuse opportunity in this catalogue.
Original state witnesses remain exact. The first standalone screen
stopped before compilation on incompatible shell Python/glibc2.42 vs
installed ROCm LLVM requiring2.44; retry uses existing compatible
Nix Python3.14.10, no runtime/trust/dependency change.

Fresh isolated compiler-only processes on the exact installed HIPRTC9.0,
same original --std=c++17 / SDK include / -O3, explicit actual
--gpu-architecture=gfx1151. No GPU module load or execution. All93
outputs byte-for-byte equal to original implicit-target actor output
at every requested width. ctypes CDLL releases the GIL during native
calls, so measured process CPU and elapsed time distinguish native
serialization from Python scheduling.

| Threads in one process | Wall s | Process CPU s | RSS peak MiB |
|---|---:|---:|---:|
|1|15.396|15.251|235.0|
|2|15.441|15.348|263.0|
|4|15.593|15.518|314.3|
|8|15.582|15.498|427.9|
|16|15.728|15.645|613.2|
|32|16.128|16.039|898.4|

Real in-process parallelism does not improve the compiler wall time;
one CPU's worth of work, summed per-job latency scales with concurrent
callers. Evidence supports serialization inside this library/runtime
closure, not an identified internal mutex or universal HIPRTC claim.
All widths execute and fit; no compiler memory refusal. Keep selected
serial exact-source reuse; no in-process compiler-worker complexity.
The existing8GiB opaque lifetime allowance is not inferred to equal
actual compiler peak or safe to reduce solely from this compiler-only
RSS measurement.

Independent compiler processes partition the same93 original unique
sources, with the same explicit target/options/runtime, and join fully
before completion. Every width physically fits and produces93/93
byte-identical code objects. No GPU module loading or execution.
Aggregate sampled RSS counts shared pages in each process; sum of
individual peaks is a conservative upper observation, not an
allocator reservation or a simultaneous measurement.

| Independent processes | Wall s | Total CPU s | Sampled aggregate RSS MiB | Sum peak RSS MiB |
|---|---:|---:|---:|---:|
|2|8.122|15.743|342.8|428.9|
|4|4.771|16.652|639.8|798.4|
|8|2.784|17.139|1251.8|1552.6|
|16|1.784|18.978|2383.9|2866.5|
|32|1.665|26.478|4519.7|5300.4|

Against the15.396s serial compiler-only control,16 processes
give8.63x/88.41% reduction,32 give9.25x/89.18%. 32 save only
0.119s more with1.90x sampled RSS and1.40x CPU work. Leading
candidate16; choose actual admitted width, not a fixed process count.
No end-to-end readiness claim or production concurrent compiler
selected yet. Diagnostic process timing includes launching and joining
workers; run-local X2 tmp/zg-auth-workers-next/rtc/process-run.log
and preceding thread screen. Next implement bounded independent
native compiler workers (no Python production dependency), exact
runtime/target/options/source identity, bounded IPC and charged host
memory, joined worker lifetime and original actor module loading.
Preserve existing serial fallback, native failure/unknown fences and
no persistent executable cache. Physically qualify actual cold-load
gain and full exact state/SDK/lifetime contract before selecting.

## 8 Dec — single-pass 24MiB resident upload and historical limit audit

Control a0f17c87, original27B BF16, X2 gfx1151/ROCm7.2.4,
context1024/cohort8/75GiB. Preferred24MiB admitted direct native upload;
existing8MiB/1MiB fallback. Direct dense windows still borrow exact
authenticated bytes. Pitched direct windows reserve exact capacity,
append each payload once, initialize only padding and transfer the owned
allocation with Bytes::from_elems, avoiding the redundant alignment copy.
Ordinary upload retains its original Bytes conversion and shared owner.
Same finite checks, exact row/padding coverage, conservative copy/bounce
charge and original completion/quarantine owner. No global limit increase.

Same instrumented executable, fresh processes ABBA, ordinary filesystem
cache (not forced cold SSD). Explicit temporary per-process geometry and
packing switches; verify every matrix actually used requested mode.
All498 matrices and54,286,417,920 physical bytes identical. One warm
and five timed C1/C8 47+3 waves per load. All180 timed requests
(216 incl warm) exact, four clean retirements.

| Arm / load | Ready s | Verified open s | Resident upload s |
|---|---:|---:|---:|
| 8-old 0 | 93.741 | 21.986 | 52.646 |
| 24-pack 1 | 81.956 | 22.228 | 41.256 |
| 24-pack 2 | 82.208 | 22.186 | 41.511 |
| 8-old 3 | 93.513 | 22.277 | 52.536 |
| 8-old median | 93.627 | 22.132 | 52.591 |
| 24-pack median | 82.082 | 22.207 | 41.384 |

Both pairs improve: ready -11.545s/-12.33%, upload -11.208s/-21.31%.
Combined window+packing change; this A/B does not isolate their individual
effects. Windows6,864→2,668 (-61.13%), authenticated file bytes
60,866,682,656→56,466,857,760 (-7.23%), extents58,061→53,865.
Process VmHWM898,408/875,372KiB control vs912,948/911,012KiB candidate;
not total system RAM or device allocation.

| Median nested elapsed stage | Control s | Candidate s |
|---|---:|---:|
| Read incl verification | 37.430 | 29.134 |
| Positional IO | 15.499 | 16.674 |
| SHA incl scoped worker handling | 16.410 | 11.003 |
| Finite scan | 5.588 | 5.688 |
| Staging/padding | 4.333 | 2.972 |
| Submit | 4.739 | 3.303 |
| Completion barrier | 0.294 | 0.119 |

| Workload | Pooled tok/s control→candidate | TTFT ms | Delivered ITL ms |
|---|---:|---:|---:|
| C1 47+3 | 3.36960→3.37294 | 376.869→376.402 | 256.224→256.012 |
| C8 47+3 | 11.27501→11.26454 | 1529.993→1531.280 | 303.794→302.729 |

No steady-state gain asserted; no material regression observed. Actual
GPU retirement returned to259,776,512B, busy0, no KFD. Focused source/GPU
workspace phases passed on the production diff; the other11 phases were
not repeated (all13 passed on the immediate bulk-transfer precursor).

Uninstrumented production selection qualified: exact state/logit witnesses
against prior accepted binaries:27B4/4 (112 domains),2B10/10,0.8B10/10
(42 domains each smaller model), singleton/aligned/ragged/split and
withheld. SDK2B normal24GiB C1/C8 and tight10,769MiB C8 pass exact replay
and native/tokenizer retirement; no fence. No new direct pitched-window
unknown-cut fault injection; existing upload-owner/quarantine mechanism
unchanged. All benchmark instrumentation and temporary witness changes
removed. Select combined24MiB+single-pass direct packing, retain8/1
fallback. Prior bulk screen remains useful, not a claim that larger
windows cannot benefit from new overlap/allocation work.

[Historical limit/untested opportunity audit](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md):
correct the earlier24MiB classification; distinguish measured scoped
negatives, policy-blocked cells, incomplete runs, deadline misses and
actual correctness failures. Reopen only opportunities with a reason.
Next measure the four-worker authentication ceiling, unique HIPRTC
compiler admission/concurrency, max-width2 and then wider real cohorts,
larger prefill regions and compact graph replay. Preserve actual fit,
original math and completion ownership. Keep CUDA27B and desktop
qualification separate. Run-local X2 tmp/zg-direct-pack-next/;
L5 target/direct-pack-next-gate.log.

## 8 Dec — reopen bulk resident transfers through 128MiB

User direction: software-imposed/test limits are not performance evidence.
Raise bounded limits when authorized, preserve actual resource/ownership
checks, and ask for guidance before closing an exploration solely because
a policy cannot accommodate it. The earlier24MiB refusal was untested,
not a measured loss. Prior16MiB negative result was a real measurement.

Control618ed965, original27B BF16, X2 gfx1151/ROCm7.2.4,
context1024/cohort8/75GiB. Separate admitted bulk transfer from ordinary
operator/source read caps; original 32MiB ordinary read and workspace
APIs unchanged. Bulk logical window up to128MiB, rounded span up to
136MiB, at most258 chunks (original scans at least512KiB on this route).
Bulk copy/bounce reservation up to256MiB, actual TransferStaging charge
on original host domain/owner. Parameterized cold upload geometry,
requested tier or existing8MiB/1MiB fallback after source geometry and
host headroom checks. Conservative additional allowance4*window+metadata,
actual read bytes and offset table admitted, original scoped hash workers
join before copy; exact row/padding coverage and physical completion
owner unchanged. No global host/device limit increased. Actual preflight
headroom1,787,100,328 bytes;128MiB tier allowance536,887,296 bytes fits.
Production default remains8MiB during exploration.

Same instrumented executable, explicit temporary per-process requested
window. Require selected tier and every actual matrix geometry match,
not silent smaller fallback. All498 matrices and54,286,417,920 physical
bytes identical. Fresh process per arm; ordinary filesystem cache,
not forced cold SSD. One warm/one timed C1/C8 47+3 wave per load;
63 exact timed requests (126 incl warm), seven clean retirements.

| Window MiB / load | Ready s | Upload s | Windows | Read bytes | SHA s | Staging s |
|---|---:|---:|---:|---:|---:|---:|
|8 /0|94.024|52.697|6864|60866682656|15.635|4.433|
|24 /1|91.225|50.529|2668|56466857760|11.010|11.775|
|64 /2|112.267|71.703|1260|54990462752|9.102|24.374|
|128 /3|111.527|70.589|1030|54749290272|8.737|23.905|
|32 /4|112.519|71.332|2040|55806254880|10.137|23.309|
|16 /5|104.526|63.846|3584|57425256224|12.258|14.152|
|8 /6|93.509|52.352|6864|60866682656|16.309|4.534|
|8 median|93.766|52.525|6864|60866682656|15.972|4.484|

All requested larger windows complete; no policy refusal.24MiB screen
wins by2.541s/-2.71%; not yet a repeated matched selection.16MiB still
loses;32/64/128MiB stage costs dominate.128MiB reduces windows85.0%
and rounded bytes10.05%, but total readiness +18.94% with old packing.
Do not infer the optimum independent of staging implementation.
Bookend controls differ0.515s. Process VmHWM as logged includes
runtime/host process memory, not device allocation or total system RAM;
128MiB956,880KiB vs8MiB904,476/882,848KiB. AllGPU retirement at
259,776,512 bytes, busy0, no KFD.

Inspect actual direct staging: CubeCL Bytes::from_bytes_vec erases
Vec<u8> alignment and enforces MAX_ALIGN using reported allocation
alignment (u8=1), which recopies the full payload. Direct HIP actor
only requires immutable raw bytes and original retention, as already
used for dense windows. Test safe single-pass row copy + zero only
the padding, Bytes::from_elems for direct (ordinary path unchanged).
Retain conservative copy/bounce and original physical owner. Revisit
larger tiers with this materially different packing implementation.

Independent second screen, same instrumented binary with per-process
old/direct-packing switch.8-old vs24/64/128 direct pack. Same model,
geometry/admission and output contract. All36 timed requests (72 incl
warm) exact, four clean retirements. No causal inference throughput
gain claimed. Retain copy/bounce charge despite reduced copies.

| Arm | Ready s | Upload s | Read s | Staging s | SHA s |
|---|---:|---:|---:|---:|---:|
|8 old|94.247|52.702|37.181|4.387|16.381|
|24 pack|81.954|40.917|28.621|2.969|11.017|
|64 pack|96.492|55.563|31.299|10.025|8.993|
|128 pack|95.747|54.661|30.976|9.663|8.769|

24MiB+direct packing leads: readiness -12.293s/-13.04%, resident
upload -11.785s/-22.36% vs same-executable8-old. Each size only one
screening load in second campaign, not a repeated matched qualification.
64/128 substantially improved vs respective original sweep, still
slower than24 in this campaign. Further investigate page allocation/
IO costs, safe reuse and pipelining rather than reject large transfers
in general. Compare 8-pack and nearby sizes only if useful after
qualification; don't needlessly repeat entire sweep.

Bulk transfer primitive with8MiB default: all13 workspace phases passed
(source through portable-release in initial job; tooling interrupted by
execution timeout, resumed separately exit0 with unchanged source).
New34-extent read verifies exact bytes across old cap, corrupt extent
refusal and typed actual-budget refusal, zero final charge. All eleven
physical benchmark processes retired and99 timed requests exact.
No new uninstrumented full-state/SDK replay or large direct fault
injection in this turn. Keep conservative default until combined
candidate qualified; not a rejection or constraint refusal.

Run-local both hosts tmp/zg-large-resident-next/: bench.log,
packing-bench.log, instrumented-cli/packing-cli on X2, tested.patch
(now committed bulk primitive), direct-packing.patch (ready to apply
against this checkpoint), packing-instrumented.patch (against618ed965,
diagnostic only). L5 target/large-resident-next-gate.log and
target/large-resident-next-tooling.log. Next apply direct-packing.patch
on L5, select24MiB preferred with8/1 fallback, compare same-executable
8-old/24-pack both orders (or enough repetitions to resolve actual
gain), run uninstrumented exact real-model state and tight SDK replay,
then select if retained. Do not repeat initial cap refusal or entire
large-window sweep. Next compiler work separate.

## 8 Dec — bounded exact-source HIP catalogue code reuse

Control7dfae457 (production835000ce). One synchronous original
prepared native actor catalogue; C++ path with existing durable
compilation store disabled. Optional 16MiB source-owner workspace,
within the already priced non-overlapping 32MiB initialization
allowance; leave the full existing module-host allowance available
and fall back on optional resource refusal. Non-resident/legacy/
persistent-cache/LLVM routes unchanged. Complete generated source
string equality (no hash authorization), fixed actor target and
process-selected runtime/options. Retain moved source and code
capacities plus fixed entry table only, bounded by the lease.
Store only after successful RTC destruction and module acceptance;
each routed kernel uses its own current IO/launch/shared metadata,
original separate ELF inventory/admission/load/retirement. Drop
transient catalogue bytes/lease before sealing; original opaque
compiler owner, unknown-failure fencing and module retention unchanged.
No extra compiler instance, dependency or persistent executable cache.

Original27B BF16 on X2 gfx1151/ROCm7.2.4, context1024/cohort8/75GiB.
Same instrumented executable with a temporary serial-control switch;
fresh processes ABBA, ordinary filesystem cache state, no cold SSD
claim. One warm and five timed C1/C8 47+3 waves per load.

| Arm / load | Ready s | Catalogue s | HIPRTC s |
|---|---:|---:|---:|
| Control0 | 96.748 | 20.204 | 18.595 |
| Reuse1 | 92.481 | 17.160 | 15.569 |
| Reuse2 | 93.233 | 17.222 | 15.603 |
| Control3 | 96.262 | 20.254 | 18.629 |
| Control median | 96.505 | 20.229 | 18.612 |
| Reuse median | 92.857 | 17.191 | 15.586 |

Both pairs improve. Catalogue -3.038s/-15.02%, RTC -3.026s/-16.26%,
ready -3.648s/-3.78%. Both arms load106 separate modules; exact-source
hits13, RTC106→93 (-12.26%). Confirm prior13 repeated source hashes
by actual equality, not hash-only reuse. Original verified open
22.254→22.153s and resident upload52.288→52.027s; identical498
matrices,54,286,417,920 physical bytes,6,864 windows. Do not combine
separate control campaigns into cumulative matched speedup.

| Workload | Pooled tok/s control→reuse | TTFT ms | Delivered ITL ms |
|---|---:|---:|---:|
| C1 47+3 | 3.37536→3.37762 | 376.279→376.103 | 255.963→255.521 |
| C8 47+3 | 11.24567→11.24926 | 1535.050→1533.704 | 304.149→303.700 |

All180 timed requests (216 incl warm) exact token IDs/text/usage/
length finish, four clean retirements. No steady-state performance
claim. The model-free exact-source/retention bound unit test passed:
Cargo excludes the vendored crate as a workspace test target, so
compile the original test module in a run-local rustc test harness
linked to the current real CubeCL dependency; no workspace or
dependency change. No new physical host-pressure or unknown RTC
failure injection; existing load and fence mechanism unchanged.

All13 workspace phases passed on unchanged production diff.
Original physical27B state/logit witnesses4/4 (112 domains,133.02s),
2B10/10 (33.23s),0.8B10/10 (25.66s) exactly match prior accepted
state logs, including singleton/ragged/aligned/split/withheld.
Original2B normal24GiB and tight10,769MiB public SDK exact replay,
two pipeline stages, three final tokens, selected owner1, native and
tokenizer retirement, no fence. Final retained host/context
10,820,471,254/4,294,967,296 bytes match prior SDK baseline;
temporary reuse ownership does not extend the live model lifetime.
All owned processes retired, X2 idle259,776,512 bytes, busy0, no KFD.
Run-local X2 tmp/zg-catalogue-reuse-next/{bench.log,state-run.log,
normal.log,tight.log}; L5 target/catalogue-reuse-next-gate.log
and target/catalogue-reuse-focused.log. No timing switch committed.

Next investigate the remaining15.586s of unique HIPRTC work. Do not
multiply opaque compiler allowances or assume thread safety, current
device/target on workers, or safe shared compiler memory. Screen
bounded independent compile workers with explicit target, SDK/runtime
identity and actual host admission; keep module loads and per-kernel
metadata on the original actor, join before sealing/fencing. If the
existing8GiB opaque compiler envelope cannot safely price concurrency,
retain the serial selected path and investigate a different reduction
or separately qualify a bounded compiler memory policy. Remaining
resident read/staging and prior27B TTFT/bandwidth are separate targets.

## 8 Dec — resident window sizing rejected; cold catalogue attribution

Control 835000ce. Keep the selected8MiB/1MiB admitted native HIP
direct upload. A temporary24MiB tier within the rounded extent
reader's 32MiB bound hit the separate original 32MiB source workspace
cap on its first real matrix: the retained 2*physical_bytes copy/
bounce allowance exceeds that cap. Original load refuses cleanly,
process exits2, GPU idle baseline restored; no cap relaxed. Screen
16MiB instead (2*16MiB within the original bound), preserving 8/1MiB
fallback, all exact source, finite, padding, coverage and completion
contracts. Additional host allowance64MiB+4096. The 24MiB arm was
policy-blocked and unmeasured; the 16MiB arm lost on measured performance.
Both temporary policies were removed and six production files restored
byte-for-byte. The later bulk-transfer sweep supersedes the 24MiB refusal.

Original27B BF16, X2 gfx1151/ROCm7.2.4, context1024/cohort8/75GiB,
same instrumented executable, temporary process-local tier control,
fresh process per ABBA arm; ordinary file cache state, not cold SSD
cache. One warm and five timed C1/C8 47+3 waves per load.

| Arm / load | Ready s | Verified open s | Resident upload s |
|---|---:|---:|---:|
| 8MiB 0 | 98.007 | 22.377 | 53.125 |
| 16MiB 1 | 99.001 | 22.412 | 54.961 |
| 16MiB 2 | 106.277 | 22.119 | 62.363 |
| 8MiB 3 | 95.998 | 22.142 | 52.079 |
| 8MiB median | 97.002 | 22.260 | 52.602 |
| 16MiB median | 102.639 | 22.266 | 58.662 |

Both pairs lose. Readiness +5.637s/+5.81%, upload +6.060s/+11.52%.
Identical498 matrix uploads,54,286,417,920 physical bytes; 6,864→3,584
windows (-47.79%), 58,061→54,779 authenticated extents,
60,866,682,656→57,425,256,224 rounded read bytes (-5.65%).
Median stage sums (nested IO/SHA included in authenticated window):

| Stage | 8MiB s | 16MiB s |
|---|---:|---:|
| Positional IO | 15.463 | 17.173 |
| SHA256 incl scoped workers | 16.284 | 12.165 |
| Authenticated window preparation | 37.236 | 35.120 |
| Finite BF16 validation | 5.740 | 5.642 |
| Staging / padding | 4.425 | 10.716 |
| Upload submission | 4.718 | 4.154 |
| Completion barrier | 0.290 | 0.187 |

Fewer reads/hashes are real, but staging regresses 2.42x and offsets
the savings. Do not infer a specific allocator or OS cause from these
elapsed timers. Don't promote by reduced command count.

| Workload | Pooled tok/s 8→16MiB | TTFT ms | Delivered ITL ms |
|---|---:|---:|---:|
| C1 47+3 | 3.37425→3.35030 | 376.108→376.237 | 255.897→256.874 |
| C8 47+3 | 11.25068→11.24607 | 1534.108→1534.672 | 303.780→303.373 |

All180 timed requests (216 incl warm) exact token IDs/text/usage/length
finish; four clean retirements. Reject the measured16MiB selector at
this checkpoint; defer the then-unmeasured24MiB policy. Both trials
reached source/GPU checks; corrected16MiB candidate also CPU/SDK/cache/
references/cpu-product phases. Remaining candidate checks and state
replay not run after rejection; unchanged835000ce production evidence
(all13 gates, prior state/SDK/ownership) retained.

**Other cold preparation attributed:** for the 8MiB control the
previously unattributed ready - scan - upload is22.141s median.
Native catalogue prepare/compile20.300s (91.7% of residual), device
policy/admission0.845s, post-upload parameters/scratch0.311s, source
member open0.032s, context/catalogue construction, initialization
barrier, binding and root pool each under0.011s. Four actual native
catalogue intervals20.241–20.389s. These are nested elapsed
preparation boundaries, not independent GPU busy time. Serial native
actor compiles and loads the complete admitted catalogue. Existing
CubeCL durable compilation store defaults off; no new executable
cache, trust policy, provider cap or concurrency change.

Independent diagnostic on restored835000ce/8MiB: original27B
same source, context1024/cohort8/75GiB, one warm and one timed C1/C8
wave (9 timed requests,18 incl warm) exact, clean retirement.
Instrument actual native prepare and transpile/RTC/module-load path:
106 modules, compilation cache=false, total20.342s;
generated-kernel definition/transpilation1.414s,
HIPRTC create/compile/get-code/destroy18.680s,
module loading0.230s, remaining ~0.018s. Source text totals6,356,985
bytes and compiled objects1,837,664 bytes. 93 distinct diagnostic
128-bit source hashes among106 compilations, 13 later occurrences
account for3.152s HIPRTC time; not yet proof of exact source equality,
compatible metadata or a reusable compiler result. No cache enabled,
no parallel compiler invocation or new production selection.

Next attack native catalogue preparation: first screen bounded
in-catalogue reuse of compiled code for byte-identical generated
source and identical target/options/RTC environment, not hash-only
authorization or sharing mutable module/stream state. Preserve each
original routed kernel's IO/launch metadata, module load and lifetime
charge, exact preparation owner and unknown-failure fence. Price
retained source/code bytes under the existing host owner, fall back
to original compilation if reuse does not fit. Avoid persistent
executable cache or additional opaque compiler instances without an
explicit trust and admission contract. After this, measure any
remaining compile concurrency opportunity under actual host cap.
Separately consider simpler pitched staging (avoid redundant initial
zeroing while initializing all padding), boundary reuse or load
ordering; do not increase window sizes again on the same transport
without addressing the measured staging regression.

Run-local X2 tmp/zg-cold-window-next/{bench.log,comparator-1-candidate.log},
tmp/zg-cold-window16-next/{bench.log,comparator-*.log} and
tmp/zg-catalogue-next/{profile.log,comparator-0-control.log};
L5 target/cold-window{,16}-next-gate.log. Temporary diagnostic patches
and losing production changes removed. X2 idle259,776,512 bytes,
busy0, no KFD. No new runtime acceptance claimed.

## 8 Dec — shared bounded parallel extent verification

Control d21c720a. Large authenticated extent reads already own a bounded
staging Vec under the original source transfer admission. Share its
immutable bytes across up to four scoped CPU workers, including the
caller, with independent original SHA256 digest checks. For at least
4MiB and two extents, limit width by available CPU parallelism, extent
count, and 2MiB per worker; admit the additional 1MiB stack per spawned
worker before launch, reduce width on typed Resource refusal, and
retain serial verification for small/tight reads. Join all workers
before releasing their stack lease or exposing verified bytes. Original
held descriptor, exact positional IO/extent hashes, staged bytes and
their physical owner unchanged. No persistent pool, new dependency,
cache, GPU copy, changed upload ownership or numerical policy.

Original27B BF16, X2 gfx1151/ROCm7.2.4, context1024/cohort8/75GiB.
Instrument the same otherwise identical release executable for both
arms, with a temporary process-local serial-control switch removed
from production source. ABBA fresh process per arm; ordinary filesystem
cache state (not cold SSD cache). One warm and five timed waves at
C1/C8 47+3 per load.

| Arm / load | Ready s | Verified open s | Resident upload s |
|---|---:|---:|---:|
| Serial 0 | 102.002 | 21.997 | 57.777 |
| Parallel 1 | 96.264 | 21.983 | 51.835 |
| Parallel 2 | 95.506 | 21.828 | 51.987 |
| Serial 3 | 100.515 | 21.673 | 56.881 |
| Serial median | 101.258 | 21.835 | 57.329 |
| Parallel median | 95.885 | 21.906 | 51.911 |

Both order-pairs improve. Full readiness -5.373s/-5.31%; resident upload
-5.418s/-9.45%. Identical 498 matrices, 54,286,417,920 physical uploaded
bytes, 6,864 upload windows; actual resident-stage file reads total
60,866,682,656 verified bytes, 58,061 extents, 6,763 read groups in
each arm. This includes rounded extent boundaries; logical source
and physical padded resident bytes are different quantities.

| Median stage sum per load | Serial s | Parallel s |
|---|---:|---:|
| Positional IO within authenticated reads | 15.034 | 15.313 |
| SHA256 verification incl worker management | 26.141 | 16.021 |
| Other authenticated window overhead | 1.211 | 5.284 |
| Total authenticated window preparation | 42.386 | 36.618 |
| Finite BF16 validation | 5.509 | 5.659 |
| Staging / padding | 4.002 | 4.525 |
| Upload submission | 4.949 | 4.654 |
| Completion barrier | 0.293 | 0.297 |

Nested elapsed host timers; do not add IO/hash totals to the already
inclusive window preparation time. SHA256 verification improves
38.71%, but other read/preparation overhead grows; the measured net
read and cold improvement is smaller. The other cold preparation
outside verified open and resident upload is ~22s in both arms.
Do not combine different control sessions into a cumulative matched
speedup.

| Workload | Pooled tok/s serial→parallel | TTFT ms | Delivered ITL ms |
|---|---:|---:|---:|
| C1 47+3 | 3.35704→3.37473 | 376.652→376.297 | 256.146→255.688 |
| C8 47+3 | 11.24093→10.18031 | 1536.158→1537.129 | 302.755→303.756 |

All180 timed requests (216 incl warm) exact token IDs/text/usage/finish.
Four clean retirements. Two slow 3.25s C8 parallel waves (one in each
arm) are included; median TTFT/ITL essentially unchanged. No causal
steady-state gain asserted. Existing model/worker math unchanged.

Independent follow-up BA guard (one warm +20 timed C8 waves per
load,320 exact timed requests,336 incl warm): serial11.22440 vs
parallel11.23627 tok/s, median TTFT1539.983→1537.587ms,
ITL304.156→304.345ms. The earlier pooled regression does not
reproduce; both processes exit0 and retire. Readiness101.508→96.747s,
upload57.119→52.547s, verified SHA26.218→16.156s. Keep both campaigns
separate; select for the cold gain, not a steady-state improvement.

All13 workspace phases pass on the exact production diff. Added
large source-only read regression: exact staged bytes under serial
tight and admitted parallel paths, changed middle extent refuses,
all temporary/retained credits return to zero. Original physical27B
full state/logit witnesses4/4 (112 domains,134.25s), original2B10/10
(38.11s),0.8B10/10 (28.51s) match prior accepted binary, normal24GiB
and tight10,769MiB SDK replay plus native/tokenizer retirement pass.
Reuse d21c720a upload-owner healthy/unknown coverage; no new
post-submission ownership changes or new direct-path fault injection.
All owned processes retire; X2 idle259,776,512 bytes, busy0, no KFD.
Run-local X2 tmp/zg-extent-hash-next/{bench.log,guard.log,state-run.log,
normal.log,tight.log}; L5 target/extent-hash-next-gate.log.
Next measure remaining rounded extent reads, window preparation and
other cold preparation (~22s); consider bounded reuse of verified
boundary bytes or better load ordering before introducing any worker
pool. Keep source proof, bounded admission and exact lifetimes;
27B prefill/TTFT and singleton bandwidth remain independent.

## 8 Dec — X2 ROCm: wider authenticated resident upload

Control 3ead6187, recovery handoff d9ba231b. Select wider 8MiB windows
for the original finite/native HIP direct resident upload only, when
the existing host inventory and current source workspace can price
the extra bounded allowance (32MiB+4096); original 1MiB fallback for
tight, non-direct, or small-chunk source. Actual read/staging tickets
remain admitted on the original host owner. Borrow the original
authenticated dense TensorWindow directly; pitched and ordinary
paths retain owned copies and full initialized padding. Same finite
BF16 check, exact physical views, original source identity, coverage,
completion barrier and quarantine. No new dependency, persistent cache,
GPU weight backing, numerical selector or execution arithmetic.

Original27B BF16, X2 gfx1151/ROCm7.2.4, context1024/cohort8/75GiB.
Fresh process per ABBA arm, ordinary filesystem cache state (not cold
SSD cache). Instrument both otherwise matched release binaries; no
timers committed. One warm and five timed 47+3 waves at C1/C8 per load.

| Arm / load | Ready s | Verified open s | Resident upload s |
|---|---:|---:|---:|
| Control 0 | 136.336 | 22.825 | 89.943 |
| Candidate 1 | 107.028 | 22.907 | 61.166 |
| Candidate 2 | 107.521 | 22.915 | 61.568 |
| Control 3 | 144.102 | 22.611 | 98.516 |
| Control median | 140.219 | 22.718 | 94.230 |
| Candidate median | 107.275 | 22.911 | 61.367 |

Both order-pairs improve. Full readiness −32.944s/−23.49%;
resident upload −32.863s/−34.87%. Identical 498 matrix uploads and
54,286,417,920 physical bytes (50.56GiB) per arm; 52,934→6,864 windows
(−87.03%). Median per-load sums of actual elapsed stage timers:

| Stage | Control s | Candidate s |
|---|---:|---:|
| Authenticated read (IO + hash) | 68.994 | 44.482 |
| Finite BF16 validation | 6.007 | 5.840 |
| Staging / padding | 3.031 | 4.507 |
| Upload submission | 12.117 | 5.751 |
| Completion barrier | 3.459 | 0.450 |

These are elapsed host stage intervals, not independent physical
DMA bandwidth. Read/authentication supplies the largest saving;
staging is more expensive despite borrowing dense source bytes.
Unattributed cold preparation outside verified open and resident
upload is ~23s in both arms. Do not combine different control
sessions into a cumulative matched speedup.

| Workload | Pooled tok/s control→candidate | TTFT ms | Delivered ITL ms |
|---|---:|---:|---:|
| C1 47+3 | 3.31209→3.33614 | 380.342→380.078 | 259.173→258.843 |
| C8 47+3 | 9.77320→11.16690 | 1545.417→1542.585 | 305.856→304.576 |

All180 timed requests (216 incl warm) exact tokens/text/usage/length
finish, four clean process retirements. Retain slow control waves;
no steady-state gain attributed to this cold-only change.
Original27B uninstrumented release state test at context512/75GiB:
four cross-binary full-state/logit digests exactly match the accepted
witness, all112 domains, singleton/ragged/aligned/split/withheld,
146.73s test, clean retirement. Original2B/0.8B state witnesses
10/10 each match the retained original logs, widths2/4/8 and singleton,
same complete domain/logit checks. All13 workspace phases passed
on exact unchanged candidate, six inherited and seven resumed.

Original2B public SDK at 24GiB and tight 10,769MiB: exact
replay, selected single owner, two pipeline stages, three final tokens,
joined native/tokenizer retirement; both dense backing profiles retain
3,762,552,832 source/resident weight bytes. Tight C8 delivers the
original token sequence with real width8. Model-free pressure probe
initially failed on both candidate and unchanged control: the older
assertion expects Error::Limit, but e79814ce changed budget exhaustion
to Error::Resource. Update qualification-only assertion to check the
structured requested/available bytes; no allocator behavior change.
Corrected physical HIP probe passes three healthy matrix geometries
(6,448,128 compared bytes total), exact whole tables/row retry,
pressure refusal, cancellation, two roots each and zero final
resident/event/reserved/quarantined bytes. First/last unknown upload
cuts pass (1/0 and 3/2 commands/checkpoints), no root/Ready,
retain source/transport, one pending event and quarantined handle,
64MiB reserved, fence unusable service until process retirement.
This is the ordinary shared upload owner; no separate fault injection
on the widened direct path. All physical processes retired, idle
259,776,512 bytes, busy0, no KFD processes.

Run-local logs: X2 tmp/zg-resident-upload-next/{bench.log,state27-run.log,
state-small-run.log,normal.log,tight.log,matrix-ownership-run.log,
matrix-followup-run.log,matrix-fixed-run.log}; L5 target/
resident-upload-next-{gate,remainder-gate}.log. Next isolate positional
read vs SHA256 within remaining 44.482s authenticated upload reads;
screen bounded parallel extent hashing or avoiding repeated boundary
reads without changing source proof, host charge or completion ownership.
Also measure the ~23s other cold preparation. 27B prefill/TTFT and
steady-state weight bandwidth remain independent targets.

## 8 Dec — shared bounded parallel shard authentication

Control d47ada12. Independent original held-file scans now use up
to four scoped CPU workers, one caller plus at most three workers.
Original whole-file SHA256, every extent SHA256, file stamps,
chunk limits, cancellation and exact parser/index closure unchanged.
Reserve the whole batch's actual scan buffers and bounded worker
stacks in the original host domain before spawning; reduce width on
resource refusal down to the original serial charge. Join every
worker before releasing staging or exposing the complete source.
No new dependency, persistent cache, extra trust or GPU owner.
Retain input shard order and authenticate parsed header bytes
against the verified extents, with original metadata admission.

X2, verified original27B BF16 (18 original shards), 75GiB device
envelope, context1024/cohort8, native ROCm7.2.4. Instrument both
otherwise matched release builds at the source-open and resident
upload boundaries (temporary timers removed from source).
Control/candidate/candidate/control, fresh model process per arm,
ordinary filesystem cache state; do not claim cold SSD caches.
One warm and five timed 47+3 waves at C1 and C8 per load.

| Arm / load | Ready s | Verified open s | Resident upload s |
|---|---:|---:|---:|
| Control 0 | 173.188 | 60.426 | 89.468 |
| Candidate 1 | 143.107 | 22.781 | 97.368 |
| Candidate 2 | 142.138 | 22.707 | 96.282 |
| Control 3 | 180.626 | 60.668 | 96.959 |
| Control median | 176.907 | 60.547 | 93.214 |
| Candidate median | 142.622 | 22.744 | 96.825 |

2.66x faster verified open (−62.44%); −34.284s/−19.38%
end-to-end readiness. Both order-pairs improve. Upload unchanged
in code; measured variation retained, not counted as gain.
All180 timed requests match exact IDs/text/usage/length finish,
four clean server retirements.

| Workload | Pooled tok/s control→candidate | TTFT ms | Delivered ITL ms |
|---|---:|---:|---:|
| C1 47+3 | 3.33109→3.33111 | 380.149→379.166 | 259.380→259.004 |
| C8 47+3 | 11.17940→11.14065 | 1542.620→1545.305 | 305.197→305.092 |

No steady-state inference performance gain asserted. Cold source
preparation only; no selector, arithmetic, roots or scheduler change.
All13 workspace gates pass on final source, including original
source mutation, cancellation and tight-admission regressions.
Uninstrumented original27B physical replay at context512/75GiB
matches all four prior cross-binary state/logit digests, all112
domains, full/packet, withheld work and aligned/split prefill.
Temporary witness removed; no new fixture. GPU retires to259776512 B,
idle and no KFD owner.
Run-local X2 tmp/zg-cold-load-next/{bench.log,comparator-*-*.log,
qualification27.log}; temporary timing patch not committed.

Next: attribute remaining ~97s resident upload among source-window
IO/rehashing, finite BF16 validation, row padding and upload barriers.
Consider wider admitted resident-only windows and avoiding redundant
copies/verified reads without changing exact coverage or the original
completion ownership. Separately continue 27B prefill compute gap.

## 8 Dec — X2 ROCm: reuse weight fragments across activation tiles

Control ca291428. Extend the original vectorized BF16 projection
body with a static two-activation-tile policy: independent accumulators,
same ordered K16 updates, packed/widened and independent pair outputs,
no new storage/weight backing. Default one-tile path is unchanged in
selection and arithmetic. Reusable primitive retained without a
production consumer; broad candidate selector rejected.

Original-weight screen, N47/94/188/376, original physical pitches:
80 geometry/width cells across 2B, 0.8B and27B, 1360 alternatives,
728 exact. Linear/cyclic comparisons preserve actual stock order.
One common cached K128/4-wave/two-row-tile variant shortlisted for
seven smaller-model shapes, not the slower large27B wide prefill.
Small27B 48/1024×5120 and short cyclic large-K alternatives remain
potential future candidates, not selected. Catalogue inspection:
SU0/GSU1/SS1/DepthU32 at the shortlisted ranges. Production-body
boundary screen59 cases,16,908,288 exact BF16 words, poisoned padding
and sticky status unchanged.

| M×K / N | Stock µs | Two-tile candidate µs |
|---|---:|---:|
| 2048×2048 /47 | 41.772 | 24.293 |
| 2048×2048 /376 | 126.277 | 111.011 |
| 2048×6144 /47 | 115.077 | 72.638 |
| 2048×6144 /376 | 398.416 | 354.844 |
| 1024×2048 /47 | 41.319 | 15.133 |
| 1024×3584 /47 | 77.545 | 24.919 |

Some boundary points lose; exact isolated arithmetic is not a
serving qualification. Broad temporary selector on 2B/0.8B,
original BF16, context1024/24GiB, 47+1/16, one warm and five timed
waves/cell/load, ABBA per model. All720 timed requests exact,
eight clean server retirements. All offered windows retained.

| Workload | Pooled tok/s control→candidate | TTFT ms | Delivered ITL ms |
|---|---:|---:|---:|
| 2B C1 47+1 | 24.492→25.130 | 40.017→38.885 | — |
| 2B C1 47+16 | 41.531→43.269 | 40.277→38.898 | 23.043→22.383 |
| 2B C8 47+1 | 73.113→77.587 | 98.942→98.104 | — |
| 2B C8 47+16 | 242.523→224.153 | 98.005→99.135 | 29.362→30.307 |
| 0.8B C1 47+1 | 40.704→45.141 | 23.859→21.305 | — |
| 0.8B C1 47+16 | 61.036→61.773 | 23.862→21.710 | 16.920→16.222 |
| 0.8B C8 47+1 | 94.121→108.115 | 71.226→71.986 | — |
| 0.8B C8 47+16 | 311.519→279.693 | 70.843→72.014 | 22.969→37.398 |

Median wave-p95 TTFT/ITL. Short-prefill singleton benefit, but pooled
C8 sustained -7.57%/-10.22% and no consistent C8 TTFT gain. Median
C8 wave rates242.999→238.970 (2B),317.159→290.244 (0.8B).
Slow candidate waves806/598 ms; cause not established. Do not select
the broad policy, even with favorable isolated GEMM results.
All four selector/consumer wiring edits removed; generic two-tile
mechanism retained. No performance claim for the dormant variant.
All13 workspace gates passed on the broad candidate. After removing
selection wiring, focused source/GPU gates passed (other 11 phases
not rerun); release X2 2B/0.8B replay matches all ten prior
state/logit digests per model; normal and tight10769MiB SDK
retirement pass. GPU259776512 B, idle, no KFD owner. Full27B state
qualification remains the ca291428 evidence; no new dormant27B
physical replay.
Run-local screen, boundary, matched logs and rejected patch:
tmp/zg-large-prefill. Next test a narrow short-prefill policy
only where actual serving gain is reproduced, or target remaining
27B prefill and cold-preparation costs.

## 8 Dec — X2 ROCm: refreshed optimized 27B comparison

Selected ca291428 native → optimized vLLM 0.33.0+rocm72 → native.
Same verified original 27B BF16 source/tokenizer, context1024, eight
slots, native 75 GiB / vLLM 0.78125 memory target, 47 input tokens,
greedy raw completion, no prefix reuse. Cached pinned vLLM compilation
and graphs enabled. One warm and five timed waves/cell/load.
255/255 timed requests exact IDs/text/usage/length finish; all three
servers exit0, GPU returns to259776512 B, idle, no KFD owner.

| Workload | Native pooled tok/s | vLLM pooled tok/s | Native TTFT ms | vLLM TTFT ms |
|---|---:|---:|---:|---:|
| C8 47+1 | 5.034 | 6.469 | 1554.718 | 1233.819 |
| C1 47+3 | 3.326 | 3.799 | 380.974 | 298.817 |
| C8 47+3 | 11.164 | 13.316 | 1545.685 | 1245.834 |

C1/C8 87.56%/83.84% of optimized vLLM on this workload. Median
wave-p95 native delivered ITL C1/C8 260.309/305.150 ms, vLLM
245.112/922.485 ms. The vLLM C8 SSE delivery metric is irregular,
not a physical decode latency/commit comparison. Native commit
ITL260.306/304.479 ms. Native first-token gap ~82/300 ms.
Cold native preparation ~3min/load; vLLM cached load substantially
shorter, separate from timed serving. All offered windows retained.
Run-local X2 tmp/zg-large-prefill/compare27.log. No universal parity
or independent cross-provider state equivalence inferred.

## 8 Dec — X2 ROCm: cyclic full-K 27B decode

Control 4f94596f; original verified 27B BF16 snapshot
98cea13c169310196c4d8a113765f8fe58ab7a7961f0d1be69212c70dba8015e.
Run-local screen: nine original weight geometries, ten placements
(two vocabulary pitches), N1–8, 80 cells / 560 alternatives, 224 exact.
80 stock trace records: BBS TN MT128x128x32 MI16x16x16, GSU1/SS1.
Small 48/1024×5120 select original linear cached K128/4-wave.
Large selected shapes use SU32/SUM0/SUS256 cyclic order, starting
at (original output macro-tile &31)*128 with non-power-of-two K wrap.
Reuse vectorized packed/widened and independent paired projections;
only under verified stock closure, existing gfx1151 resident admission,
exact qualified pitch and N1–8 decode. No split-K, extra weight backing,
padding, scratch, prefill selector, or global arithmetic override.

| M×K | Physical K pitch | Stock median µs | Exact candidate median µs |
|---|---:|---:|---:|
| 48×5120 | 5184 | 97.885 | 16.300 |
| 1024×5120 | 5184 | 108.624 | 28.773 |
| 5120×6144 | 6208 | 308.626 | 264.353 |
| 5120×17408 | 17472 | 849.678 | 787.261 |
| 6144×5120 | 5184 | 400.430 | 259.173 |
| 10240×5120 | 5184 | 504.640 | 451.842 |
| 12288×5120 | 5184 | 658.766 | 557.046 |
| 17408×5120 | 5184 | 904.599 | 807.446 |
| 248320×5120 | 5120 | 12360.538 | 11927.363 |

Medians across widths1–8, all selected screen outputs exact with
poisoned padding/status checks. Linear order not exact on cyclic
large shapes. Padded vocabulary screen not selected.

Matched native control/candidate, context1024, 75GiB, cohort8,
prompt47+3, one warm and five timed waves per cell/load. All90
timed requests exact IDs/text/usage/finish; both servers retire.

| Workload | Pooled control tok/s | Pooled candidate tok/s | TTFT control/candidate ms | ITL control/candidate ms |
|---|---:|---:|---:|---:|
| C1 | 3.0986 | 3.3306 | 379.804/380.747 | 292.767/258.941 |
| C8 | 10.6325 | 11.1698 | 1558.735/1544.190 | 343.821/305.039 |

Pooled +7.49%/+5.05%; median wave-p95 latency. Candidate median-wave
rates 3.338/11.172 tok/s. One pair only, not ABBA: 27B cold load
~3min, prevent third launch before deadline by temporarily withholding
run-local executable path after candidate ready, restore after both
clean retirements. Runner consequently exits1 at third prelaunch.
Both 27B state qualification runs pass at context512/75GiB:
four cross-binary state/logit digests exact, singleton full and packet
with withheld work, width8 ragged prefixes31/47 and two decode steps,
aligned and split prefill. All112 state domains, fresh/recycled root
and inactive-tail checks retained. Temporary test adaptation removed
before execution; all13 L5 workspace quality gates pass.
Candidate small-model serving smoke: 2B/0.8B C1/C8 47+16,
one warm and one timed wave each,36 exact requests including warm,
both clean retirements; no small-model performance claim from smoke.
GPU returns to259776512 B, idle/empty KFD.
Chart uses 27B median-wave and latest 2B matched pooled rates.
No new matched 27B vLLM claim. Evidence X2
tmp/zg-bandwidth-next/{screen.log,stock-trace,bench27.log,qualification27.log}.

## 8 Dec — X2 ROCm: refreshed comparator after singleton lowering

Selected 4f94596f native → optimized vLLM 0.33.0+rocm72 → native.
Original verified Qwen3.5-2B BF16, context1024, eight slots, 24 GiB
native budget / 0.25 vLLM memory target, prompt47, greedy, no prefix
reuse. One warm and five timed waves per cell/load. All255 requests
exact IDs/text/usage/finish; three clean server retirements.

| Workload | Native tok/s | vLLM tok/s | Native TTFT/ITL ms | vLLM TTFT/ITL ms |
|---|---:|---:|---:|---:|
| C8 47+1 | 80.345 | 74.929 | 97.066/— | 101.816/— |
| C1 47+16 | 43.079 | 48.879 | 40.461/22.642 | 38.748/20.733 |
| C8 47+16 | 231.492 | 234.209 | 97.798/29.256 | 101.823/30.139 |

Pooled rates, median wave-p95 latency; all offered windows retained,
including native slow wave805 ms. C1/C8 88.13%/98.84% of the measured
vLLM throughput. C8 delivered TTFT/ITL lower on this workload only.
No new vLLM kernel trace, no universal parity assertion. GPU returns
to259776512 B, idle/empty KFD. X2 tmp/zg-bandwidth-next/compare.log.

## 8 Dec — X2 ROCm: shared packed singleton decode

Control 3a587d9b (68161faa implementation). Reuse the existing compact
FFN and packed RMS/GDN projection helpers for unobserved native HIP
decode in the singleton executor. Borrow the same slots and scratch;
carry a packed edge only to its adjacent validated consumer. Keep the
original full-observation and prefill execution paths, ownership,
rounding, cancellation/publication and memory admission. The cohort
executor calls the same helpers; no new kernel or backing allocation.

Original BF16 models, 24 GiB, context1024, eight slots, prompt47,
native ROCm7.2.4 and glibc2.44. Matched ABBA, one warm and five
timed waves/cell/load; 720 exact timed requests, all eight servers
retired. Pooled output rates, median per-wave p95 TTFT/ITL:

| Model / workload | Pooled tok/s control→packed | TTFT ms | Delivered ITL ms |
|---|---:|---:|---:|
| 2B C8 47+1 | 79.158→79.088 | 98.225→99.067 | — |
| 2B C8 47+16 | 235.275→242.721 | 96.954→97.567 | 29.703→29.685 |
| 2B C1 47+1 | 24.271→24.316 | 40.352→40.146 | — |
| 2B C1 47+16 | 42.533→43.120 | 39.998→40.125 | 23.113→22.381 |
| 0.8B C8 47+1 | 107.936→104.862 | 71.728→71.172 | — |
| 0.8B C8 47+16 | 313.849→300.205 | 69.936→71.480 | 22.775→23.191 |
| 0.8B C1 47+1 | 40.138→40.240 | 23.238→23.929 | — |
| 0.8B C1 47+16 | 59.922→56.519 | 24.111→23.862 | 16.461→16.064 |

2B singleton sustained improves in both neighboring pairs
(42.460→43.251; 42.605→42.989). C8 retains the same lowering;
a slow control wave makes its pooled gain unsuitable for causal
attribution. Repeat 0.8B sustained with reversed BAAB (180 exact
timed requests, four clean retirements): C1 57.010→61.420,
C8 303.543→306.776 tok/s. Include every wave from both runs,
20 waves/arm/cell for 0.8B:

| Sustained 47+16 | Pooled tok/s control→packed | Median wave tok/s | Delivered ITL ms |
|---|---:|---:|---:|
| 0.8B C1 | 58.429→58.867 | 59.950→61.464 | 16.568→16.116 |
| 0.8B C8 | 308.610→303.455 | 317.886→315.272 | 22.775→23.103 |
| 2B C1 | 42.533→43.120 | 42.602→43.224 | 23.113→22.381 |
| 2B C8 | 235.275→242.721 | 243.315→243.044 | 29.703→29.685 |

Select shared singleton lowering for exactness, reduced submission work
and sustained singleton improvement on both sizes (+0.75%/+1.38%
pooled; lower ITL). Timing guard remains variable: combined 0.8B C8
−1.67%, with opposite signs in the two separate runs. Retain the slow
waves, not a universal gain. No new matched vLLM comparison; the earlier
68161faa native/vLLM/native session remains a separate result.

Physical 2B SDK trace, four warmed singleton gather-to-argmax frames
per arm: 488→379 kernels (−109, −22.34%), 115→24 pack launches;
18 separate gated-row RMS launches removed. Control busy
20.416–20.516 ms, candidate20.267–20.342 ms; weight kernels remain
18.217–18.314 /18.180–18.283 ms. No bandwidth gain established.
Candidate C8 remains 362 gather-to-argmax kernels per warmed decode
frame (380 including copies). Different trace runs are diagnostic,
not a matched service-latency measurement. Initial control raw trace
was overwritten by the candidate trace; repeated the unchanged control
SDK executable in a separate directory to restore raw evidence and
confirm the counts. Both raw traces retained on X2.

Both original models' exact singleton/cohort/ragged/split state,
full-vocabulary/packet digests, zero/tail roots and withheld work match
the earlier ten-digest witnesses. Normal 2B C1/C8 SDK replay, pipeline,
retirement and tight10769 MiB C8 SDK pass. Removed the temporary
witness patch; no new fixture. All13 workspace gates pass on the
selected source (source/gpu then remaining11). 900 exact timed
requests across12 clean server retirements. GPU returns to
259776512 B, idle, empty KFD. L5 owns source; X2 executed exact
tested patch. Run-local evidence: tmp/zg-singleton-next/{bench.log,
recheck/bench.log,trace,control-trace}. SVG uses all-wave pooled
sustained rates; not selected fastest runs.

## 8 Dec — X2 ROCm: batched private-root device clear

Read-only trace attribution on the recovered 2B route: timed P8
kernel busy ~81 ms within ~84.5 ms first-to-last model execution;
138 stock BF16 products ~34 ms. The ~41 ms preceding interval
includes 384 physical root H2D copies (~9.7 ms summed DMA) and
request/actor work. Warm metadata was already cached; no repeated
metadata upload or stream-synchronize bottleneck established inside
those P8 frames. Prior unselected individual-clear/cohort result is
not a reason to introduce a scheduler wait.

Select batched whole-plane zeroing for native gfx1151 HIP V2: claim
all distinct original recurrent-state Writes, retain the same native
owner, submit once per root to the original scoped actor, reuse
checked hipMemsetAsync for each exact allocation. The existing
initialization barrier publishes only on completion; uncertainty
retains/fences the full set. Other routes retain original zeroing.
No new scratch, weight backing, rounding or admission relaxation;
conservative staging reservation unchanged.

Matched original BF16, 24 GiB, context1024, eight slots, fixed
47-token prompt; same 7.2.4 native runtime and 2.44 ELF loader in
both arms. ABBA for each model, one warm and five timed waves/cell
per load; 720 exact timed requests (IDs, text digest, usage, finish),
all eight servers retired. Rates are pooled across all timed waves,
TTFT/ITL are medians of per-wave p95:

| Model / workload | Pooled tok/s control→clear | TTFT ms | Delivered ITL ms |
|---|---:|---:|---:|
| 2B C8 47+1 | 61.320→78.477 | 126.006→99.345 | — |
| 2B C8 47+16 | 230.583→223.666 | 125.630→97.990 | 29.438→29.597 |
| 2B C1 47+1 | 21.953→24.273 | 44.483→40.357 | — |
| 2B C1 47+16 | 36.564→38.370 | 45.399→40.227 | 22.859→23.553 |
| 0.8B C8 47+1 | 74.878→102.218 | 101.394→71.318 | — |
| 0.8B C8 47+16 | 275.674→309.968 | 99.543→70.922 | 22.684→22.690 |
| 0.8B C1 47+1 | 35.344→39.606 | 27.471→24.223 | — |
| 0.8B C1 47+16 | 58.860→53.244 | 28.706→23.901 | 16.659→17.050 |

Median sustained wave tok/s 2B C1/C8 41.916→42.612/
230.860→243.033; 0.8B 59.123→59.740/298.169→319.503.
Retain all slow waves: 2B candidate C8 872 ms outlier vs ~522–530
ms ordinary; 0.8B candidate C1 440/395/295 ms vs ~267 ms ordinary,
also slow controls in other cells. Cause not independently established.
Select for consistent first-token benefit, with pooled sustained
2B C8 (−3.0%) and 0.8B C1 (−9.5%) timing guard open. No fresh
matched vLLM comparison in this unit; prior comparator is separate.
Initial 7.2.4 launch refused before execution (loader mismatch);
default-shell 7.2.3 2B ABBA exact but slow fallback, excluded.
Corrected both ELF loaders and explicit original 7.2.4 closure.

Both models' ten singleton/aligned/split/ragged state/full-vocabulary/
packet digests exactly match the prior witnesses; withheld work and
fresh/recycled positive-zero roots including inactive KV tails pass.
Initial standalone 2B test passed but runner expected run-local
diagnostic lines; reused earlier L5-authored witness for both models,
then removed it. Normal/tight 10769 MiB 2B SDK replay, pipeline and
retirement pass. Physical trace replaces 1344 H2D copies with 1344
additional fills across the finite run; first timed P8 preceding
window 384 fills (~1.8 ms busy), zero H2D. Both timed P8 model
frames 1066, four D8 frames 380; fill dispatches are preparation,
not fewer model executions. GPU returned to 259776512 B, idle,
empty KFD. Source and measured evidence retained; no new witness
fixture or comparator dependency.

Workspace: eight phases initially passed before a 700 s job deadline
in native-protocol; no reported failure. Resumed native-protocol,
native-ui, acquisition, portable-release and tooling on the same
implementation: all thirteen phases now complete.

## 8 Dec — X2 ROCm: refreshed optimized vLLM comparison

Selected 68161faa native → vLLM 0.33.0+rocm72 → native on the
original verified 2B BF16 checkpoint, context1024, eight slots, 24 GiB
native limit / 0.25 device-memory target, 47-token prompt, greedy,
no prefix reuse. One warm and five timed waves/cell/load. All255
timed requests match IDs, text, usage and length finish. All three
servers exit0, GPU returns to259776512 B/idle/empty KFD.

| Workload | Native tok/s | vLLM tok/s | Native TTFT/ITL ms | vLLM TTFT/ITL ms |
|---|---:|---:|---:|---:|
| C8 47+1 | 77.610 | 78.105 | 100.725/— | 99.400/— |
| C1 47+16 | 42.467 | 48.746 | 40.239/22.659 | 38.717/19.983 |
| C8 47+16 | 231.114 | 233.078 | 97.332/29.089 | 103.312/30.956 |

Pooled output rates, median wave-p95 latencies; includes every slow
wave (one native C8 812 ms in the first bracket). C8 throughput
99.16% of vLLM, C1 87.12%; not a general parity assertion. Candidate
first-token/ITL C8 is slightly lower than vLLM. Native A/B timing
guard is separate from this comparison.
Run-local X2 tmp/zg-root-clear-next/compare-refresh.log.


## 8 Dec — X2 ROCm: root-clear sustained timing recheck

Separate native ABBA, original pre-clear and selected clear binaries,
same qualified runtime, source/context1024/24 GiB, one warm and five
timed waves/load. Target the two previously negative pooled cells.
Retain all slow waves; do not combine with the fresh vLLM comparison.

| Model / workload | Pooled tok/s control→clear | TTFT ms | ITL ms |
|---|---:|---:|---:|
| 2B C8 47+16 | 206.087→213.178 | 135.525→105.816 | 31.875→32.041 |
| 0.8B C1 47+16 | 58.810→58.994 | 29.533→23.941 | 16.614→16.497 |

2B +3.44% pooled sustained, TTFT −21.92%; both order-pairs favor
clear (213.899→224.664 and198.826→202.808 tok/s), including
slow control804 and candidate856 ms waves. 0.8B near-flat sustained
(+0.31%), TTFT −18.93%; opposing pairs58.788→60.037 and
58.832→57.986, including candidate309 ms wave. Neither previous
pooled regression reproduced; retain the selected clear and all timing
variation, no claim of guaranteed throughput gains.
All180 timed requests exact; all eight servers exited0, GPU returned
to259776512 B, idle/empty KFD. X2 tmp/zg-root-clear-guard/bench.log.


## 8 Dec — X2 ROCm: large stock BF16 solution screen (not selected)

Same verified 7.2.4 rocBLAS closure and gfx1151 original BF16
weights, pitch K+64, poisoned padding, independent accumulators.
Screen 20 geometry/row cells across original2B and0.8B, 45
listed alternatives per cell: 900 configurations,316 exact.
Restrict follow-up to 2B M2048/K2048 or6144, two unstaggered
alternatives, N129/160/191/192/193/224/256/320/376/384/385/448/512:
all52 invocations bit-exact. Initial diagnostic interpreter had
incompatible glibc; no device execution until using the existing
2.44 interpreter. Six-launch trace confirmed original and
alternative BBS TN MT128x128x32, MI16x16x16, GSU1/SS1/SU0.
The alternatives change load/workgroup mapping, not K16 order.

| M×K / N | Stock µs | Alternative -1162084922 µs |
|---|---:|---:|
| 2048×2048 / 192 | 67.648 | 57.958 |
| 2048×2048 / 256 | 72.008 | 58.258 |
| 2048×2048 / 376 | 127.627 | 113.777 |
| 2048×6144 / 192 | 194.905 | 168.895 |
| 2048×6144 / 256 | 189.945 | 166.386 |
| 2048×6144 / 376 | 365.561 | 314.742 |

No gain at384. Temporary local opaque-ID selection in the existing
qualified BF16 adapter only for these two geometries, N192..383,
pitch K+64; no global override, new allocation or kernel. Matched
2B ABBA against selected root-clear binary, same runtime, source,
context1024/24 GiB, one warm and five timed waves per cell/load.
All360 timed requests exact; all four servers retired.

| Workload | Pooled tok/s control→candidate | TTFT ms | ITL ms |
|---|---:|---:|---:|
| C8 47+1 | 69.815→71.193 | 102.904→100.907 | — |
| C8 47+16 | 221.836→206.491 | 100.769→99.316 | 31.774→31.547 |
| C1 47+1 | 23.727→23.703 | 40.716→41.193 | — |
| C1 47+16 | 39.086→40.150 | 40.897→41.311 | 26.063→24.630 |

C8 sustained −6.92% pooled despite exact isolated operator gains
and slightly improved first-token median. Both order-pairs lose
sustained C8; retain slow waves (candidate859/929 ms, control804).
Singleton does not select this geometry; its timing differences
are not an improvement attributable to the selector. Do not select.
Source/GPU phases passed on temporary candidate; stopped the
remaining gate after rejection, no complete state or tight SDK
witness claimed. Removed all three candidate source changes;
selected implementation remains68161faa with all13 gates at that
checkpoint. Underlying shared alternative recovered 9 Dec.
Run-local screen/sweep/trace, serving log and tested patch retained
under tmp/zg-stock-prefill (L5 authoring, X2 execution).
GPU returned to259776512 B, idle/empty KFD.

Next: profile the accepted singleton decode path against the fresh
matched baseline; target actual bandwidth or latency, not kernel
count in isolation. Large prefill still open, but avoid another
opaque stock selector unless integrated throughput improves.

## 7 Dec — X2 ROCm: narrow and short-prefill BF16 projections

Reuse the existing full-K vectorized and cyclic sibling kernels,
with original authenticated BF16 weights, physical pitch, independent
accumulators, rounded outputs and original scratch. Same cold provider
closure and native FP mode. Select M16/K1024 or2048 for N1..512,
M512/K1024 for N1..384; existing K128/four-wave cached load.
For M512/K2048 the actual stock selection is cyclic at N1..191,
linear at192..512. Use the original cyclic sibling pair through191
and cached K64/two-wave linear at192..384. M6144/K2048 short
prefill through64 uses cached K64/two-wave (existing streaming
policy for N<=8). Larger/unsupported shapes and unqualified
providers stay stock. No extra model backing or arithmetic change.

Cooperative LDS tile screen:12 variants,5 original shapes,N47/376,
exact output, but slower than stock on most large products. Keep
experimental shared body in run-local scratch, no new production
adapter. Reuse existing vector kernels instead. Narrow screen:15
authenticated matrices,11 row sizes,9 alternatives plus stock,
1650 measured configurations. Representative three-matrix median
device times (microseconds), in mathematical weight shape:

| Shape / activation rows | Stock | Selected |
|---|---:|---:|
| 16×2048 / 376 | 41.732 | 9.733 |
| 16×1024 / 376 | 25.146 | 6.760 |
| 512×1024 / 47 | 26.186 | 6.853 |
| 6144×2048 / 47 | 132.863 | 58.385 |

Exhaustive original stock selection trace and exact differential:
2112 invocations,151461888 packed reference words; representative
original matrix for each of five geometries. MI16x16x16, DepthU32,
GSU1/SS1; M16/K2048 changes SU0→SU32 at384 but logical M tile0
keeps start0; M512/K2048 changes SU32→SU0 at192. Linear output
differs below192 for M512/K2048, cyclic above191. Select each
original arithmetic order, no approximation. K1024 narrow and
short M6144/K2048 ranges exact. Cyclic pair differential reuses
the original pair body; full model witness verifies actual distinct
weights. No new persistent screen runner.

Matched ABBA, original2B/0.8B, context1024,24 GiB, one warm and
five timed waves per cell/load. All680 timed requests exact IDs,
text, usage and finish; all eight servers retire. Pooled tok/s
and median-wave p95 TTFT/ITL (ms):

| Model / workload | Rate | TTFT | ITL |
|---|---:|---:|---:|
| 2B C8 47+1 | 60.997→61.122 | 126.204→125.858 | — |
| 2B C8 47+16 | 232.824→233.755 | 126.144→125.161 | 28.761→28.477 |
| 2B C1 47+16 | 42.581→42.545 | 43.923→44.190 | 22.514→22.259 |
| 0.8B C8 47+1 | 75.372→75.967 | 101.461→100.090 | — |
| 0.8B C8 47+16 | 284.851→301.031 | 99.216→99.521 | 23.795→22.274 |
| 0.8B C1 47+16 | 54.552→59.086 | 30.146→28.930 | 17.719→16.442 |

2B near-flat serving,0.8B sustained +5.68%/+8.31% C8/C1.
First-token rates slightly positive on both; no isolated
claim for the small differences. All timing windows retained.
2B C8 rate99.16% of prior separately refreshed vLLM235.737;
not a new cross-engine comparison.

Actual original2B finite SDK traces, both P8 frames1138→1066
executions (−72). Stock BF16186→138;24 independent widened pair
launches replace48 stock projections and48 widen-columns launches.
Stock BF16 time36.143/36.248→34.026/34.231 ms; new pairs
0.929/0.931 ms. P8 busy82.476/81.821→81.047/81.289 ms;
span139.935/140.742→125.488/125.027 ms. Separate traces, not
matched timing; do not attribute the entire span difference to
the selector. All four steady D8 frames remain380, busy
23.907/24.026/23.968/24.049→23.979/24.036/24.067/24.026 ms.
No fresh vLLM or 0.8B kernel trace. Both original models'
complete state/full-vocabulary/packet digests match prior
singleton/aligned/ragged C2/4/8, split and withheld continuations.
Normal/tight10769 MiB SDK each pass72 tokens, nine full-width
fused batches, replay/pipeline and clean retirement.

Prior4ea53319 remaining portable-release/tooling phases passed
before this change, completing its13-phase gate.
All13 workspace phases passed on the candidate. Original state
witness removed. GPU idle259776512 B, empty KFD. Select the
existing vectorized/cyclic kernels for the expanded ranges;
do not select the slower cooperative tiles. Initial temporary
comment-update script stopped after editing the three Rust files;
completed comment update and formatting before build.

Next: trace actor submission gaps, including repeated per-command
metadata transfers and ROCm solve synchronizations; exact stock
large BF16 prefill remains the major compute cost. Reuse existing
queue/flight/completion primitives, avoid count-only work. Refresh
matched optimized vLLM comparator after a substantive improvement.
Row merge, CUDA27B and desktop independent.

## 7 Dec — X2 ROCm: ordered paired FP32 prefill products

Retain the original padded GDN chunk matrices, private solve/epilogue
contracts and admitted scratch. Shared-memory FP32 tiles reuse the
right operand of the two Gram and two prior-state products without
merging their accumulators. Core/state products use the same tiled
body. Stock SGEMM DepthU8, SU32/SUS256/SUM0 on the inspected
gfx1151 closure: K64 starts at0; K128 starts at the original output
column macro-tile parity times64. Keep cyclic FMA order, canonical
zero output and original finite epilogues. Initial linear K128 screen
differed; corrected cyclic traversal exact. Separate installed FP32
table/image identity and existing native mode/stock closure guard;
unknown providers and unsupported batches retain ordinary GEMM.
Pairs selected at16..256 independent heads in multiples of16; singles
32..256. 384-head screen exact but state tile slower, not selected.
No additional persistent backing or altered state publication.

Screen six tile variants on four original product geometries at
128/256 batches, then selected variants at16/32/48/64/96/128/256/384.
Direct isolated HIP/rocBLAS differential, deterministic fractional
finite inputs, all output words exact after cyclic-order correction.
At128 batches, median device-event times (microseconds):

| Product | Stock | Selected |
|---|---:|---:|
| Paired Gram | 123.977 | 76.458 |
| Paired prior | 190.155 | 108.437 |
| Core | 47.379 | 32.599 |
| State | 78.678 | 50.719 |

Integrated corrected release, original2B/0.8B, context1024,24 GiB,
one control/candidate load per model, one warm and five timed waves
per cell. All340 timed requests exact IDs/text/usage/finish; all four
servers retire. Pooled rate and median-wave p95 TTFT/ITL:

| Model / workload | Rate tok/s | TTFT ms | Delivered ITL ms |
|---|---:|---:|---:|
| 2B C8 47+1 | 57.625→62.552 | 138.957→125.822 | — |
| 2B C8 47+16 | 230.890→232.647 | 127.860→126.752 | 28.518→28.796 |
| 2B C1 47+16 | 42.501→42.516 | 44.527→44.165 | 22.262→22.291 |
| 0.8B C8 47+1 | 66.800→71.371 | 104.384→111.642 | — |
| 0.8B C8 47+16 | 283.610→282.941 | 101.249→101.790 | 23.921→23.848 |
| 0.8B C1 47+16 | 54.485→54.506 | 30.044→30.080 | 17.964→17.629 |

All offered waves retained. 2B C8 +1 control windows141–147 ms
then129–132; candidate127–129. Smaller model control three106–107
ms and two137–142, candidate105–117. No causal wall-time claim from
one pair per model. 2B sustained candidate98.7% of previous separately
refreshed optimized vLLM235.737 tok/s, not a new cross-engine comparison.

Actual original2B finite SDK trace, two P8 frames1174→1138; all
four D8 frames remain380. FP32 products180→144 actual launches,
including72 unchanged solve-related stock calls. Combined stock FP32
busy10.577/10.505→8.770/8.746 ms; native paired Gram1.629/1.615,
prior2.913/2.911, core0.780/0.774, state1.417/1.416 ms,
remaining stock2.031/2.030. Whole P8 busy84.767/84.425→82.476/81.821
ms; span146.026/140.280→139.935/140.742. D8 busy
24.015/23.986/24.049/24.113→23.907/24.026/23.968/24.049 ms.
No fresh vLLM run or count. This confirms actual selected native
execution and modest device-time gain, not all serving TTFT gain.

Both models' singleton, aligned/ragged C2/4/8, split/withheld
state, full-vocabulary and compact feedback exact against prior
witnesses. Normal/tight10769 MiB SDK each pass72 tokens, nine
full-width fused batches, replay/pipeline and clean retirement.
Initial cold-plan borrow conflict corrected before integrated release.
Prior75827004 source/GPU phases separately passed before this change.
Corrected candidate workspace gate initially11/13; remaining
portable-release and tooling subsequently passed on4ea53319.
GPU idle259776512 B, empty KFD. No temporary screen/witness committed.

Next: stock prefill BF16 projection and host submission costs
remain the main first-token gap; also singleton bandwidth/latency.
Recheck smaller-model first-token guard and refresh optimized
comparator after a substantive improvement. Preserve exact provider
selection, original weight identities, private roots and admission.
CUDA27B and desktop separate.

## 7 Dec — X2 ROCm: matched optimized comparator and pitched tied head

Fresh native→optimized vLLM→native 2B comparison on a127cef6,
original BF16 source, context1024, eight active slots,24 GiB budget,
one warm and five timed waves per cell/load. vLLM0.33.0+rocm72,
optimized compilation/graphs, no prefix reuse. All255 requests match
expected IDs/text/usage/finish; all three servers retire.

| Workload | Native tok/s | vLLM tok/s | Native TTFT/ITL ms | vLLM TTFT/ITL ms |
|---|---:|---:|---:|---:|
| C8 47+1 | 58.169 | 79.353 | 130.576/— | 98.599/— |
| C1 47+16 | 38.377 | 49.451 | 46.643/25.020 | 37.429/19.584 |
| C8 47+16 | 214.679 | 235.737 | 131.059/31.598 | 99.153/30.161 |

Bracket native rates C1 38.333/38.422, C8 214.065/215.297
(see run-local compare.log). Initial temporary comparator refused
before inference because an inherited bitcode path was mistyped;
fixed from the previously successful state runner. No runtime pin change.
No new profiled vLLM execution-count measurement.

Screen original tied248320×2048 head: 7 pitch rounds (0/32/64/128/
256/512/0 bytes padding), eight ordered full-K variants, D1/D8,
seven alternating device-event samples. Every widened BF16 word
matches the original contiguous full-K reference, poisoned padding
unread, sticky status unchanged. Actual binding limit24 GiB,
alignment256 B. Representative original K128/four-wave head
6.931/7.112 ms; 128-byte pad with non-temporal loads4.756/4.812 ms;
256-byte pad4.521/4.536,512-byte pad4.534/4.557. Final contiguous
reference7.129/7.099. Choose128-byte pad (31,784,960 extra bytes;
total1,048,903,680 B), reusable existing padding and <1 GiB binding,
not the small extra gain at twice the padding cost.

Cold admission requires original qualified gfx1151 full-K closure,
terminal last-active head and only pitch-aware consumers, observed
binding limit/alignment and full memory headroom; otherwise original
placement. Same single immutable source backing, no duplicate
weights. Explicit placed row views preserve original source and
flight ownership and describe physical pitch extents; original
contiguous callers retain their contract. Host/committed embedding
gathers use the prepared pitch. Reuse shared K128 non-temporal body.

Initial integrated candidate loaded but first C8 wave failed on the
contiguous resident-row borrow guard; shutdown reported retained
session owners. Process exited2, physical allocation retired. Fix
the placed-row view boundary, not the guard or scheduler. Corrected
candidate completes one matched control/candidate pair per model,
five timed waves/cell,340 exact requests and four clean retirements:

| Model / workload | Rate tok/s | TTFT ms | Delivered ITL ms |
|---|---:|---:|---:|
| 2B C8 47+1 | 60.250→61.350 | 130.042→128.645 | — |
| 2B C8 47+16 | 214.915→226.096 | 129.356→127.470 | 31.569→28.745 |
| 2B C1 47+16 | 38.400→42.541 | 46.862→44.812 | 25.136→22.216 |
| 0.8B C8 47+1 | 75.365→70.571 | 103.487→116.422 | — |
| 0.8B C8 47+16 | 283.531→280.737 | 101.887→103.268 | 23.804→24.002 |
| 0.8B C1 47+16 | 54.285→54.466 | 31.166→29.915 | 17.655→17.860 |

2B sustained +10.8%/+5.2% C1/C8; candidate 86.0%/95.9% of fresh
separate optimized vLLM. 0.8B head layout unmodified; timing guard
remains open, especially −6.36% pooled first-token. No assertion
every workload improves. Shortened matched pair, not ABBA.

Both original models' singleton, aligned/ragged C2/4/8, full and
split-prefill, withheld state/full-vocabulary/packet digests match
previous accepted witnesses. Physical embedding gather differential
with poisoned pitch and committed mismatch passes; normal/tight
10769 MiB SDK each pass72 tokens, nine full-width fused batches,
replay/pipeline and clean retirement. Separate 2B physical traces
retain1174 P8 and380 D8 executions. Selected D8 head times
4.967/4.968/4.978/5.007 ms (previous separate noisy trace
8.283/7.988/8.150/8.582); total D8 busy24.015/23.986/24.049/24.113
ms, span29.206/30.284/29.320/29.386 ms. P8 busy84.767/84.425
ms. Do not attribute total difference between separate traces to
head alone. All13 workspace phases passed across the initial and
corrected candidate; source/GPU phases preceded the placed-view fix.
Final formatting and strict default-production CLI Clippy passed,
and final HIP release/state/SDK/serving qualification passed.
Exact final source/GPU feature-boundary phases subsequently passed
on 75827004 before the FP32 tile changes (all13 phases complete). Select the pitched
head for the qualified route. GPU idle259776512 B, empty KFD.
No persistent temporary screen or witness committed.

Next: remaining singleton/first-token gap, reduce actual GDN chunk
dense and stock prefill projection times, and actor submission
overhead. Recheck smaller-model timing guard and fresh matched
comparator after substantive improvements; keep exact private state
and original weight identity. CUDA27B/desktop independent.

## 7 Dec — X2 ROCm: non-temporal full-K projection operands

Screen one-use weight load hints, inactive-row replication and two
independent output tiles per wave on authenticated original 2B
matrices. Shared vector body retains exact ordered K16 WMMA, original
matrix pitch, independent accumulators and packed/widened BF16 stores.
No extra weight backing or runtime tuning. Initial 12 variants on 55
rotating matrices (including full tied head), D1/D8, seven alternating
device-event windows. All output words match the cached full-K reference;
the screen's default shared body loaded activations before weights,
unlike the original production source. Integrated candidate restores
weight-then-activation order and compares with the exact prior binary.

| Matrix | D1 cached→non-temporal µs | D8 cached→non-temporal µs |
|---|---:|---:|
| 16×2048 | 10.994→10.926 | 10.890→11.086 |
| 2048×2048 | 43.119→32.776 | 42.529→33.143 |
| 2048×6144 | 126.173→118.484 | 126.903→117.329 |
| 4096×2048 | 86.901→65.178 | 87.358→66.505 |
| 6144×2048 | 124.520→116.314 | 127.375→116.294 |
| 248320×2048 | 6762.265→6831.703 | 6921.552→6701.306 |

Neither inactive replication nor multi-output tiling improves the
selected route. Retain reusable compile-time variants, no additional
production consumer. Candidate uses non-temporal hints only on the
previous K64/two-wave medium geometries, including paired projections.
K128 vocabulary/tiny and staggered K/V remain at existing policy.
The hint is not a guarantee of cache bypass.

Integrated exact-binary ABBA, original 2B and0.8B, context1024,
24 GiB, 47+1/16, one warm and five timed waves per cell/load:
680 exact timed requests, all eight servers retire. Pooled tok/s;
median-wave p95 TTFT/ITL milliseconds:

| Model / workload | Rate | TTFT | Delivered ITL |
|---|---:|---:|---:|
| 2B C8 47+1 | 48.940→51.254 | 159.337→150.596 | — |
| 2B C8 47+16 | 190.573→210.130 | 150.208→133.623 | 35.380→32.310 |
| 2B C1 47+16 | 34.955→37.449 | 48.348→47.064 | 29.342→26.196 |
| 0.8B C8 47+1 | 52.508→58.271 | 144.605→119.930 | — |
| 0.8B C8 47+16 | 201.649→223.033 | 137.835→119.707 | 54.785→32.327 |
| 0.8B C1 47+16 | 34.665→47.048 | 34.427→32.596 | 36.442→21.704 |

Host timing conditions varied substantially across loads, including
unchanged prefill and 0.8B policy. Do not attribute pooled differences
to the cache hint. Initial 2B C8 +16 adjacent pair212.275→214.507,
C1 37.794→38.083; second pair172.897→205.928,32.512→36.835.
Retain all offered windows. Exact cause of drift not established.

Independent reverse-order 2B C1/C8 47+16, five timed waves per
load/cell, 180 exact timed requests. Pooled rates C1 31.026→34.908,
C8 158.761→180.566. All four neighboring pairs across the original
and repeat campaigns favor the candidate for both sustained cells.
Combined all 40 waves per width: C1 32.873→36.134, TTFT
51.769→47.138 ms, delivered ITL34.147→27.076 ms; C8
173.219→194.229, TTFT165.713→138.214 ms, ITL43.806→34.438 ms.
No excluded observations. All860 timed requests exact, all12
servers retire. The substantial host drift makes the pooled
percentage an observed result, not an isolated kernel gain.

Separate original 2B C8 finite SDK traces: P8 remains1174 and D8
380 actual executions,121 native weight calls, no stock decode weights.
For two representative D8 frames, 24 packed gate/up pairs combined
7.713/7.545→6.047/6.028 ms (~21% reduction); widened pairs
3.047/2.962→3.087/3.064 ms; medium singles with grid4096
4.285/4.226→4.233/4.218 ms. Unchanged head worsened
6.890/7.033→8.283/8.150 ms. Total weight busy
22.763/22.328/22.582/22.582→22.631/22.193/22.417/22.821 ms;
whole D8 busy27.177/26.801/27.092/27.052→29.013/28.446/28.722/29.190
ms, span32.128/31.110/31.327/31.067→47.337/42.077/35.386/35.661 ms.
P8 busy88.735/87.700→101.841/100.095 ms, span130.807/129.418→149.009/185.521
ms. Separate runs, not matched timing; no causal claim from total
time changes. The localized packed pair result is the clear device gain.

Both models' singleton, aligned/ragged C2/4/8, full and split-prefill,
withheld state/packet/full-vocabulary digests match previous witnesses.
Integrated physical packed/widened pitched/tail/guard/sticky-status
regression exercises non-temporal and two-tile alternatives.
Normal/tight10769 MiB SDK each pass72 tokens, nine full-width fused
batches, replay/pipeline and clean retirement. All 13 isolated workspace
phases pass on integrated candidate. No temporary witness committed.

Select the exact medium K64 non-temporal policy given positive
sustained paired comparisons and the localized packed-pair device
gain. Keep two-tile and inactive replication primitives available,
without selecting them. Total device busy time and stable-host
end-to-end gain remain unestablished. No fresh vLLM measurement:
shared host timing instability and turn boundary favor a clean
matched comparator in the next unit. GPU idle,259776512 B, empty KFD.
No new persistent runner or fixture; original screen runner removed.

Next: reduce actual head/weight bandwidth and host submission overhead;
attribute memory conditions and run fresh optimized vLLM comparison
on a stable admitted host. Further count-only fusion is not the goal.
Retain original exact numerical profiles and private ownership.
CUDA27B and desktop independent.

## 7 Dec — X2 ROCm: packed normalization and gated projection edges

Direct/residual RMS produces the original widened activation and the
compact BF16 input in the already-admitted packed scratch prefix.
Fuse GDN output RMS, separately rounded gamma, source SiLU table and
gate multiplication into the same pair of output stores. Share native
ordered row arithmetic; retain original nonfinite and pack-invalid
flags. Cold sealed-plan adjacency metadata and a one-use traversal
marker permit only the immediately following projection to reuse the
pack. Both ordinary and compact FFN sibling paths consume it. Original
widened values, residuals, weight matrices, source identities and
private state ownership stay intact. Select for cached cohorts only;
prefill and singleton remain on the original traversal. GDN without
the admitted lookup table keeps its original epilogue. No new backing.

Matched ABBA, original 2B/0.8B, context1024, 24 GiB, 47+1/16,
one warm and five timed waves per load/cell. All 680 timed requests
match exact IDs/text/usage/finish, all eight servers retire.
Pooled tokens/s and median-wave p95 TTFT/delivered ITL (ms):

| Model / workload | Tokens/s | TTFT | Delivered ITL |
|---|---:|---:|---:|
| 2B C8 47+1 | 59.774→59.151 (−1.04%) | 131.105→131.389 | — |
| 2B C8 47+16 | 212.868→213.120 (+0.12%) | 130.071→129.311 | 31.981→31.764 |
| 2B C1 47+16 | 37.679→37.911 (+0.62%) | 46.578→46.318 | 25.507→25.427 |
| 0.8B C8 47+1 | 73.052→70.399 (−3.63%) | 105.996→113.932 | — |
| 0.8B C8 47+16 | 282.561→283.839 (+0.45%) | 100.897→101.174 | 23.988→23.803 |
| 0.8B C1 47+16 | 54.534→54.358 (−0.32%) | 30.209→29.972 | 17.698→17.832 |

Prefill and C1 do not select the packed edges; retain observed
regressions rather than assume unchanged traversal means equal wall
time. Sustained C8 commit ITL 2B31.663→31.316 ms,
0.8B23.647→23.359 ms. These are modest delivered changes.

Independent reverse-order 0.8B C8 +1 comparison, ten timed waves
per load, 320 exact requests: 75.760→75.589 tok/s, TTFT
102.314→101.841 ms. Combined all 60 waves, 74.835→73.776
tok/s (−1.42%), median-wave p95 TTFT102.572→102.386 ms.
All 1000 timed requests exact and twelve servers retire. Retain
the observed first-token tradeoff. Select given exact state,
unchanged prefill route and the achieved dispatch reduction with
nonregressing sustained rates; do not claim a large throughput win.

Separate original 2B finite SDK traces, C8 47+3: both P8 frames
remain1174 executions; all four steady D8 frames465→380 (−85,
−18.28%). Separate projection pack73→6 (49 RMS edges and18 GDN);
18 RMS +18 gate launches become18 gated RMS launches. Weight calls
remain121, zero stock decode weights. P8 busy
113.654/86.891→88.735/87.700 ms, span176.258/130.189→130.807/129.418
ms. Prior first control P8 was anomalously slow; no matched timing
claim. D8 busy27.194/27.632/27.053/26.803→27.177/26.801/27.092/27.052
ms; span32.513/32.197/31.380/31.107→32.128/31.110/31.327/31.067 ms.
Prior vLLM optimized physical counts1334 first-token wave (two portions)
and389 steady D8: native1174/380 now below both. This completes the
execution-count milestone, not throughput or latency parity. No fresh
vLLM run. Native D8 count is61.54% below original988.

Existing physical RMS differential verifies exact packed/widened words,
source residual and sticky status. Existing cached GDN head differential
also compares fused gated RMS packed output against staged gate, both
gamma cast variants. Both models' singleton, aligned/ragged C2/4/8,
47 and7+40 prefill, withheld, state/full-vocabulary/packet digests match
prior accepted witnesses. Normal/tight10769 MiB finite SDK passes
72 tokens, nine width-eight fused batches, replay/pipeline and joined
retirement. Temporary test borrow error and equivalent Clippy slice
emptiness correction resolved. Temporary state witness removed.
All 13 isolated workspace phases pass on the final candidate.
GPU returns to259776512 B, idle, empty KFD. No extra persistent
qualification harness or fixture.

Next: actual throughput/latency parity is the priority. Attribute
native projection bandwidth (~22.7 ms of27 ms busy on D8), C1 head
and medium projection tiles, remaining actor submission gaps and
large prefill FP32 chunk products. The six residual attention packs
are available for an exact gate/multiply region when useful, but
avoid count-only work. Preserve the original numerical contracts;
recheck both models and the 0.8B first-token guard. CUDA27B and desktop
remain separate.

## 7 Dec — X2 ROCm: shared rotary and private member attention

The qualified V2 native ordered row primitive consumes the original
Q/gate/K/V projection, with one wave per head and independent source
RMS, gamma and rotary BF16 boundaries. Equal position spans share
trig; heterogeneous decode retains the actual private positions.
Reuse the member-indexed KV append and score/value bodies across
prefill spans: original candidate prefixes, causal visibility and
complete PV reductions, bounded query tiles in admitted score scratch.
Zero-length logical priors bind one unread word, without reading an
uninitialized history. No new backing, altered publication, reduction
or scheduler policy. Portable source path and independent member
fallback remain.

Matched ABBA, original 2B and 0.8B, context1024, 24 GiB, 47+1/16,
one warm and five timed waves per load/cell. All 680 requests
match exact IDs/text/usage/finish. Pooled tokens/s and median-wave
p95 TTFT/delivered ITL (ms):

| Model / workload | Tokens/s | TTFT | Delivered ITL |
|---|---:|---:|---:|
| 2B C8 47+1 | 58.117→59.550 (+2.47%) | 132.279→130.434 | — |
| 2B C8 47+16 | 212.324→213.430 (+0.52%) | 131.424→129.968 | 31.954→31.834 |
| 2B C1 47+16 | 37.580→37.871 (+0.78%) | 47.056→47.077 | 25.924→25.498 |
| 0.8B C8 47+1 | 73.477→71.422 (−2.80%) | 103.062→107.879 | — |
| 0.8B C8 47+16 | 278.241→278.481 (+0.09%) | 102.927→100.243 | 24.171→23.920 |
| 0.8B C1 47+16 | 53.030→53.844 (+1.53%) | 30.929→30.389 | 18.023→17.679 |

Independent reversed 0.8B C8 +1: ten timed waves per load, 320
exact requests; 74.946→74.208 tok/s, TTFT104.121→101.814 ms.
Combined both campaigns (all 60 waves, no excluded observations):
74.449→73.255 tok/s (−1.60%), median-wave p95 TTFT
103.997→102.318 ms (−1.61%); median wave throughput
75.078→76.020 tok/s. All twelve servers retire. Accept this small
pooled first-token tradeoff given the substantial physical launch
reduction, exact numerical state, lower combined median TTFT and
positive sustained/C1 results. No assertion that every workload
improves.

Separate original 2B C8 47+3 finite traces: two complete P8 frames
1564→1174 actual kernel executions (−390, −24.94%); four steady
D8 frames 507→465 (−42, −8.28%). QK/rotary 288→12 per P8;
KV append48→6, attention score/value96→24. Native decode weight
launches remain121, zero stock. P8 busy
87.908/87.004→113.654/86.891 ms; span
131.183/132.343→176.258/130.189 ms. First candidate P8 shows
unchanged stock weights35–37 ms ordinarily but58.571 ms in that
frame, plus slower sigmoid calls7.148 vs2.367 ms. Cause not
established; retain both frames, do not infer a speedup from counts.
D8 busy27.114/27.860/27.320/27.686→27.194/27.632/27.053/26.803 ms;
span31.840/32.251/31.830/32.317→32.513/32.197/31.380/31.107 ms.
Prior optimized vLLM full eight-request first-token wave (two
portions)1334 executions; steady D8 389. New native P8 is12.0%
below that execution count, not latency parity; D8 still19.5%
above. No fresh vLLM serving run.

Three physical attention differentials (private multirow history,
bounded score tiles, rotary head-local/staged) pass, including
zero-length priors and sticky status. Both models' full-state,
full-vocabulary and compact packet digests match prior singleton,
aligned/ragged C2/C4/C8 and split/withheld continuations. Normal
and tight10769 MiB finite SDK each pass72 output tokens, nine
width-eight fused batches, replay/pipeline and retirement. All
13 workspace phases pass on the candidate. Previous 3041e585
acquisition/portable-release/tooling also completed. All GPU
processes retired, VRAM259776512 B, idle, empty KFD. Temporary
state witness removed; no additional permanent fixture.

Next: close the remaining 76 D8 launches through larger packed
projection/RMS and GDN/attention regions, with actual device
and delivered performance selection. Prioritize projection
bandwidth (especially C1), actor submission cost and large
prefill chunk GEMMs rather than count-only wins. Recheck the
0.8B C8 first-token guard on subsequent changes. Keep original
native/portable paths and independent state contract.

## 7 Dec — X2 ROCm: shared gathers and independent projection grids

Reuse the existing exact prompt gather and temporal Conv4 member kernels.
Host prompt IDs occupy the already-admitted packed scratch prefix;
committed-device gathers still read and verify each original packet
against its own source invocation. Contiguous authenticated embedding
only, original streamed fallback unchanged. Adjacent native projection
groups with the same input and distinct output leases reuse the first
pack, with no intervening writer. Concatenate independent compatible
vectorized WMMA workgroup grids, not weights or K reductions. Each
matrix retains its own shape, pitch and rounded output; compact FFN
gate/up writes both independent packed planes. No new device backing,
extra pointer tables or changed numerical/admission contract.

Ordinary matched ABBA, X2, original 2B/0.8B, context 1024, 24 GiB,
one warmup and five timed waves per cell/load. All 680 requests
match IDs/text/usage/finish; all eight servers retire. Pooled
tokens/s and median-wave p95 TTFT/delivered ITL (ms):

| Model / workload | Tokens/s | TTFT | Delivered ITL |
|---|---:|---:|---:|
| 2B C8 47+1 | 57.221→59.423 (+3.85%) | 132.744→132.617 | — |
| 2B C8 47+16 | 208.580→211.521 (+1.41%) | 133.601→132.249 | 32.635→32.047 |
| 2B C1 47+16 | 37.014→37.636 (+1.68%) | 47.879→47.123 | 26.206→25.860 |
| 0.8B C8 47+1 | 74.383→74.035 (−0.47%) | 103.972→104.013 | — |
| 0.8B C8 47+16 | 266.881→277.989 (+4.16%) | 105.666→103.921 | 24.268→24.183 |
| 0.8B C1 47+16 | 53.990→53.623 (−0.68%) | 30.875→30.355 | 17.809→17.962 |

Retain all measured cells; the 0.8B first-token and singleton rates are
slightly lower. 2B C8 commit ITL 32.368→31.708 ms.

Separate finite physical traces of original 2B C8 47+3, two full
prefill frames 2082→1564 actual executions (−518, −24.9%);
busy 87.492/88.151→87.908/87.004 ms, span
135.557/133.703→131.183/132.343 ms. Do not infer speed proportional
to count. Embedding 376→1 gather plus small ID upload; prefill Conv4
144→18; packs 91→73. Four steady D8 frames 591→507 each (−84,
−14.2%); busy 27.533/27.822/27.761/27.863→27.114/27.860/27.320/27.686
ms, span 32.565/32.608/33.084/32.534→31.840/32.251/31.830/32.317 ms.
Weight launches 181→121, including 36 widened and 24 compact
vector pairs, zero stock decode weights. Committed gathers 8→1,
packs 91→73. These separate traces are not matched timing campaigns.
Prior optimized vLLM physical count 1334 for the full first-token
wave (two portions) and 389 for steady D8; no new vLLM run.

Actual 2B/0.8B singleton, aligned/ragged C2/C4/C8, prefill 47 and
7+40 nonzero-prior continuation, withheld and full-vocabulary/packet
digests match previous exact witnesses. Existing physical pitched
WMMA differential now exercises independent unequal matrices with
packed/widened guards and status; embedding covers host and actual
committed ID mismatch, and temporal Conv4 distinct histories passes.
Normal and tight 10769 MiB finite SDK each deliver 72 tokens, nine
width-eight fused batches, replay/pipeline and clean retirement.
GPU returns to 259776512 B, idle, empty KFD. Initial two compiler
integration errors corrected.

Workspace gate: source and GPU (including strict Clippy) passed.
The unchanged CPU mixed encoder/generation scheduler test initially
observed one active slot rather than two; passed unchanged on retry.
CPU, SDK, cache, references, CPU product, serving, native protocol and
native UI all passed on retry, for 10/13 phases on the same candidate.
The retry command reached its time limit during acquisition. The three
remaining acquisition, portable-release and tooling phases subsequently
passed on 3041e585 before the attention-region changes: all 13 phases
complete. No scheduler or assertion changes.

Next: grouped QK/rotary on the admitted activation scratch and
private prefill attention grids, then lower packed RMS/projection
edges and GDN/attention regions across cached decode. 230 excess
first-token kernels and 118 excess steady D8 kernels remain against
the earlier physical vLLM comparator. C1 projection bandwidth remains
a separate target; no count-only selection.

## 7 Dec — X2 ROCm: exact ordered QKV and direct RMS

Share the existing native ordered FP32 arithmetic with QKV and RMS.
QKV forms all seven planes with four independent wave-local ordered
reductions per workgroup; short RMS rows share the same fold, and wide
rows retain only ordered stripe subtotals. No extra arena, approximate
rsqrt, changed source rounding or state owners. Reuse the previously
qualified bounded Gram exponential only for grouped chunks. Retain the
CubeCL reference and the native residual RMS primitive; the latter is
not selected because the physical trace shows a substantial regression.

Initial all-native candidate, ordinary ABBA, original models, 24 GiB,
47-token prompt, C1/C8 +1/+16, five timed waves per load, 720 exact
requests. Pooled tokens/s; median-wave p95 TTFT (ms):

| Model / cell | Rate control→candidate | TTFT control→candidate |
|---|---:|---:|
| 2B C8 +1 | 56.429→55.642 | 139.636→136.593 |
| 2B C8 +16 | 206.426→207.797 | 138.848→135.576 |
| 2B C1 +1 | 20.456→20.725 | 47.551→46.855 |
| 2B C1 +16 | 37.009→37.146 | 47.799→46.872 |
| 0.8B C8 +1 | 69.295→69.507 | 112.888→112.569 |
| 0.8B C8 +16 | 271.562→272.829 | 111.524→105.669 |
| 0.8B C1 +1 | 31.394→32.037 | 30.926→30.046 |
| 0.8B C1 +16 | 53.619→53.844 | 31.577→31.238 |

Independent reversed 2B C8 +1 (10 timed waves/load, 320 requests):
55.542→56.292 tok/s. Combined all 60 waves, including the original
slow candidate waves: 55.834→56.074 (+0.43%), TTFT 140.562→136.745 ms.
All 1040 requests match exact IDs/text/usage/finish and all twelve
servers retire. These are measurements of the initial candidate, not
the refined selected route.

Separate P8 device traces (first timed frame, same 2082 actual
executions): QKV 4.436→3.754 ms, Gram/decay 3.866→1.177 ms, direct RMS
5.014→1.549 ms, residual RMS 3.416→6.690 ms. Total busy
94.023→90.829 ms. D8 remains 591. Native residual is kept as an exact
reusable alternative, but restore original residual region selection
and cold catalogue. Both models' singleton, ragged/aligned 2/4/8 and
7+40 continuation state/packet/full-vocabulary digests match all
previous accepted witnesses on the initial candidate, including
withheld and replay. Four physical differential tests, all 13 gate
phases, and normal/tight SDK lifecycle pass on that candidate.
Temporary lint and witness-syntax failures were corrected before the
successful runs. Source and GPU gates pass on the refined selector.

Refined selector: one matched 2B control/selected load, five timed
waves per cell, 170 exact requests and two clean server retirements.
C8 +1 54.579→55.355 tok/s (+1.42%), TTFT 140.667→134.860 ms;
C8 +16 206.730→209.034 (+1.11%), TTFT 138.681→132.397 ms;
C1 +16 37.087→36.954 (−0.36%), TTFT 47.483→47.310 ms.
This shorter comparison verifies the final selector; not a new full
ABBA or both-model full-state campaign. It reuses the original exact
residual implementation. Selected SDK 72 tokens, nine width-eight
batches, replay/pipeline and clean retirement pass. Separate physical
P8 frames remain 2082 executions: busy 94.023/93.837→87.492/88.151 ms,
span 156.654/155.763→135.557/133.703 ms. First frame QKV/Gram/direct
RMS/residual RMS now 3.703/1.173/1.576/3.401 ms. All four steady D8
frames remain 591 executions. GPU settles to 259776512 B, idle, empty
KFD list. No new full 13-phase run on the selector-only refinement;
the affected source/GPU phases passed.

Next: prioritize eliminating pack/row-intermediate launches and larger
GDN/attention regions; the remaining FP32 chunk products and actor
submission gaps dominate prefill outside weights. Avoid selecting a
slower fused primitive merely to reduce the count. C1 projection
bandwidth remains open. No new vLLM timing claim.

## 7 Dec — X2 ROCm: compact prefill regions and private GDN states

Extend the existing exclusive compact FFN region to prefill, retaining
stock prefill GEMM shapes and the original BF16 activation boundary.
Use the qualified full-K projection for the actual selected terminal
rows. Reuse the existing GDN prior gather and private-destination state
epilogue: one gather, no separate per-member scatter. Batch independent
sigmoid calls when the original scratch fits, preserving each call's
vector/scalar tail; retain the original fallback. All source weights,
flight leases, publication authority and resident scratch sizes remain
unchanged. No additional persistent fixture.

Ordinary matched ABBA on X2, original 2B and 0.8B, context 1024, 24 GiB,
one warm and five timed waves per width/output/load. All 680 timed
requests match IDs, output, usage and finish; all eight servers retire.
Pooled tokens/s and median-wave p95 TTFT/delivered ITL (ms):

| Model / workload | Tokens/s | TTFT | Delivered ITL |
|---|---:|---:|---:|
| 2B C8 47+1 | 52.842→54.951 (+3.99%) | 149.495→140.077 | — |
| 2B C8 47+16 | 203.223→206.470 (+1.60%) | 148.374→139.627 | 32.652→32.448 |
| 2B C1 47+16 | 36.872→37.038 (+0.45%) | 49.692→48.074 | 25.938→26.083 |
| 0.8B C8 47+1 | 64.833→70.066 (+8.07%) | 117.625→112.076 | — |
| 0.8B C8 47+16 | 270.278→272.960 (+0.99%) | 115.350→112.085 | 24.411→24.360 |
| 0.8B C1 47+16 | 53.707→53.688 (−0.04%) | 31.314→31.478 | 17.842→18.116 |

C8 2B first-token improvement holds in both load orders. Native commit
ITL p95 for 2B C1/C8 47+16: 25.930→25.887 / 32.241→32.182 ms.
The 0.8B C1 throughput is effectively unchanged, with modest delivered
ITL drift; do not claim universal latency gains.

Physical attribution, separate finite instrumented runs, original 2B:
optimized vLLM 0.33.0+rocm72 C8 47+1 executes two prefill portions, 1334
worker kernels total, 82.061 ms busy / 98.029 ms span. Fourteen steady
D8 steps each execute 389 kernels, about 28.21–28.67 ms busy. Worker
bursts were identified from sampler boundaries and gaps because the
window markers used MONOTONIC_RAW rather than the profiler's monotonic
clock; the parent overwrote the worker HIP API trace. The profiled
engine needed forced termination during profiler finalization, though
the finite run returned exact expected IDs, exit 0 and settled GPU
memory. Do not infer graceful profiled worker shutdown or fresh HTTP
latency from this trace.

Native SDK 47+3 C8 physical P8 frames: 2677→2082 actual executions in
each of two measured frames (−595 / −22.2%); busy
102.588/102.750→94.023/93.837 ms, span
148.816/148.868→156.654/155.763 ms. First-frame weight busy
47.287→42.808 ms (186 stock + one native terminal head). Steady D8
remains 591 actual executions. The instrumented span regressed despite
less GPU work; use ordinary matched serving for delivered gains, not
separate trace span as an A/B latency result. Remaining substantial
P8 work includes FP32 chunk dense (~10.4 ms), QKV preparation (~4.4 ms),
Gram/decay (~3.9 ms), and RMS regions. Optimize these larger regions
and measure actor submission gaps; C1 decode weight bandwidth remains
a separate gap. Fresh vLLM physical data confirms the 389 count; ordinary
vLLM rates below are the previous comparison.

Both actual models: singleton and aligned C2/C4/C8 prefill 47 and
7+40 continuation, withheld nonzero roots, all 42 state domains,
full-vocabulary decode and compact feedback digests match exactly
across control/candidate. 2B C8 prefill planner commands 2542→1947
(physical count above is authoritative). Physical private state
transport regression and all 13 isolated workspace gate phases pass.
Normal and tight 10769 MiB finite SDK runs each deliver 72 output tokens,
nine width-eight fused batches, zero failed GPU quanta, exact replay,
pipeline and retirement. GPU settles to 259776512 B, empty KFD list.

## 7 Dec — X2 ROCm: vectorized full-K projection tiles

Parameterize operand loads and waves at compile time, retaining the original
ordered K16 accumulation, packed/widened outputs, weight pitch and
admission. Select K64/two waves for medium matrices and K128/four waves
for 16-column projections and the existing vocabulary head. Keep the
generic alternatives and K16 reference. Staggered K/V is unchanged;
unsupported profiles and capacity fallback retain their original routes.
No additional weight backing, split-K, runtime tuning or persistent fixture.

Nine K32/64/128 × one/two/four-wave variants match packed BF16 exactly on
54 rotating authenticated original 2B matrices at D1/D8. Qualified event
times (µs), prior→selected:

| Geometry | D1 | D8 |
|---|---:|---:|
| 16 × 2048 | 17.592→10.736 | 16.655→8.641 |
| 2048 × 2048 | 47.049→42.172 | 47.719→42.766 |
| 2048 × 6144 | 140.660→127.087 | 141.712→127.350 |
| 4096 × 2048 | 90.025→86.171 | 90.078→86.764 |
| 6144 × 2048 | 129.183→126.193 | 130.020→126.020 |

Integrated packed/widened pitched, tail, guard and sticky-status regression
passes. Both original real-source models match the previous singleton
and unequal-frontier C2/C4/C8 full-state/logit/packet/withheld/replay
digests exactly. All 13 isolated workspace gate phases pass.

Ordinary matched native ABBA, context 1024, 24 GiB, 47+16 tokens, one
warmup and five timed waves per width/load. All 360 timed requests match
IDs/output/usage/finish; eight processes retire cleanly. Pooled rates
and median-wave p95 latencies:

| Model / width | Tokens/s | TTFT ms | Delivered ITL ms |
|---|---:|---:|---:|
| 2B C1 | 35.528→36.147 (+1.74%) | 50.154→49.799 | 27.079→26.058 |
| 2B C8 | 197.325→202.767 (+2.76%) | 148.870→148.438 | 33.934→32.818 |
| 0.8B C1 | 53.712→53.620 (−0.17%) | 31.187→31.635 | 18.092→18.004 |
| 0.8B C8 | 269.740→267.901 (−0.68%) | 115.072→116.264 | 24.319→24.645 |

0.8B selection is unchanged; retain the observed timing drift. Native
commit ITL p95 for 2B C1/C8 is 27.038→25.938 / 33.561→32.527 ms.
Fresh separate optimized vLLM 0.33.0+rocm72 load on the same original
2B weights and request workload, context/active limit and 24 GiB memory
budget: 49.180/235.951 tok/s (C1/C8), TTFT 39.111/98.845 ms, delivered
ITL 19.670/30.091 ms. All 45 timed requests match outputs and usage;
provider retires. The combined comparison's native arm refused before
inference due to a mistyped temporary HIPRTC device-library path; use
the successful separate native ABBA with the qualified installed runtime.
No pin or admission change. Native reaches 73.5%/85.9% of this fresh
vLLM rate. Fresh vLLM physical trace was not collected.

Finite native 2B SDK C8 47+3, normal budget: 72 output tokens, nine
actual width-eight fused batches, zero failed GPU quanta, pipeline/replay
complete and clean retirement. All four steady D8 frames still have 591
actual GPU executions (181 native weight launches, zero stock weight
GEMMs). Separate finite trace from the prior baseline vs candidate:
busy 28.869/28.712/28.512/28.371→27.387/27.328/28.318/27.629 ms;
weight busy 24.341/23.931/23.886/23.826→22.764/22.665/23.553/22.905 ms.
Candidate span 32.310/31.880/33.433/33.421 ms. Do not treat these
separate traces as a matched timing campaign. GPU returns to 259776512 B,
empty KFD process list. Tight fallback selection/ownership unchanged;
previous tight acceptance applies, no new tight run.

Next: attribute C8 prefill/TTFT and submission overhead against a fresh
physical vLLM trace; C1 still has the larger relative throughput gap.
Prioritize large regions and meaningful delivered gains, not further
small tile variants. The earlier 389 actual vLLM D8 executions remains
historical, not a new physical measurement.

## 7 Dec — X2 ROCm: native cached GDN recurrence

Retain the existing resident-flight owners, canonical key-major state,
separate FP32 rounding, eight ordered 16-key subtotals and final BF16
rounding. Native HIP selects each member's original private pointers once
per workgroup, uses explicit ordered FP32 instructions, and launches one
recurrence for actual D1/D2/D4/D8. No extra state storage or pointer-array
transfer. The existing V2 gfx1151 admission and cold catalogue govern this
route; other profiles retain their original implementation. Share the raw
launch extent/alignment/service check with WMMA. Keep the CubeCL reference
and reusable register/alternate tile variants without cold consumers.

Qualified 7.2.4 operator event times, previous tiled recurrence vs selected
32-column LDS tile (µs): D1 14.805→8.112, D2 27.044→14.942,
D4 32.259→18.511, D8 58.184→30.069. All eight physical GDN tests pass,
including exact private state and adversarial arithmetic guards. Register
retention was similar (D8 29.284 µs in this run; slower in first screen),
so keep the simpler consistent LDS choice. Real-source 2B and 0.8B
singleton and unequal-frontier C2/C4/C8 full-vocabulary, packet, all 42
state domains and withheld/replay controls match the previous selected
digests exactly. No additional persistent witness fixture.

Matched ordinary 47+16 C1/C8, context 1024, 24 GiB, two cold loads per
arm in ABBA order for each model, one warm and five timed waves per
width/load, exact IDs/output/usage/finish across all 360 timed requests.
Eight serving processes retire cleanly. All offered windows retained:

| Model / width | Pooled tokens/s | Median-wave TTFT p95 ms | Median-wave delivered ITL p95 ms |
|---|---:|---:|---:|
| 2B C1 | 35.181→35.517 (+0.95%) | 49.741→50.024 | 27.623→27.151 |
| 2B C8 | 192.519→196.617 (+2.13%) | 148.213→148.875 | 34.975→33.851 |
| 0.8B C1 | 52.592→53.119 (+1.00%) | 31.717→31.445 | 18.669→17.935 |
| 0.8B C8 | 262.772→270.553 (+2.96%) | 115.022→115.711 | 25.325→24.347 |

An initial benchmark accidentally inherited Nix's 7.2.3 runtime before
7.2.4 and ran the stock-weight fallback; discard its timings. Repeat
with the compatible installed runtime selected inside the development
shell, without changing pins or admission. All 13 isolated workspace
gate phases pass. The historical vLLM comparison is not a fresh timing.

Finite 2B SDK C8 47+3, normal 24 GiB: pipeline and replay complete,
native retired, tokenizer final reader retired, no fence. Four steady
D8 steps each remain at 591 actual GPU executions. Busy/span
28.869/33.980, 28.712/33.235, 28.512/33.317, 28.371/33.015 ms;
18 cached GDN launches consume 0.884, 0.915, 0.885, 0.867 ms,
respectively (previous selected ~2.1 ms GDN). D2 and D4 replace
per-member recurrence launches with one cohort launch (saving 18 and
54 launches per complete 18-layer decode step respectively).
X2 returns to 259776512 B and empty KFD process list.

Next: measure the remaining weight-projection and row-region cost against
a fresh optimized vLLM comparator; target substantial wall-time savings,
not just fewer launches. Keep CUDA and desktop lanes separate.

## 7 Dec — X2 ROCm: select qualified staggered K/V

The pending state and physical gates below are now complete. On the
same inspected rocBLAS 7.2.4 closure, real-source 2B and 0.8B singleton
and unequal-frontier C2/C4/C8 full-vocabulary, packet, all 42 state domains
and withheld/replay controls pass, with identical cross-binary digests.
No new fixture retained. The existing sibling primitive is selected by
the common cold provider/geometry/admission check; no runtime gate,
extra weight owner or traversal change.

Finite 2B SDK 47+3 C8, three waves each, 1024 context, normal 24 GiB
and tight 10769 MiB. All profiles deliver the same 72 tokens, nine fused
batches, zero failed GPU quanta, declared HF pipeline and replay, closed
lifecycle. X2 returned to its original 259776512 B GPU baseline and empty
KFD process list.

| Physical steady D8 | Control | Selected | Tight fallback |
|---|---:|---:|---:|
| Actual GPU executions (four steps each) | 609 | 591 | 736 |
| Logical weight projections | 187 | 187 | 187 |
| Physical weight launches | 187 | 181 | 187 |
| Stock weight GEMMs | 12 | 0 | 187 |
| Staggered pair launches | 0 | 6 | 0 |

First of the four steady D8 samples, busy/span 30.058/35.119→29.648/34.474 ms;
all four busy samples 30.058/30.336/31.672/43.868 vs
29.648/29.501/29.722/29.804 ms. These are finite trace measurements,
not ordinary serving throughput. Retain the previous matched 360-request
ABBA (+0.84% pooled 2B C8, +1.31% median C1, unchanged 0.8B within 0.3%);
no new vLLM timing claim. Default Nix shell ROCm 7.2.3 used stock
fallback; an initial 7.2.4 load on its older glibc was refused before
inference. The already-installed compatible 7.2.4 runtime/loader was used
for the matched test executables, without changing dependency pins.
Host fit passed with real available RAM; no admission override. All 13 isolated
workspace gate phases passed on selected source.

Next: GDN recurrence (18 cached updates, ~2.1 ms at steady D8), the
largest remaining non-weight family. Weight kernels still consume
~23.5 ms. Prefer state access/occupancy improvements over launch count
alone; preserve ordered recurrence and exact original numerical policy.
Measure ordinary service against matched control and optimized vLLM.

## 6 Dec — X2 ROCm: selected cached decode on original 2B

Matched Qwen3.5-2B (`88606494…`), gfx1151, 24 GiB, context 1,024, eight
slots, no prefix reuse. Ordinary aligned 47+16 and SDK traces are separate
loads. The comparator is pinned optimized vLLM `0.33.0+rocm72`. Native and
vLLM delivered identical text, all 16 IDs, usage and finish on signed control.

The timed middle pure eight-live step contained **988** control kernels vs
**389** for vLLM (including 362 graph children); at one live row it was
**839 vs 371** (344 graph children). Middle GPU span/busy was 41.317/38.630
vs 29.615/28.265 ms at C8 and 34.564/32.344 vs 21.431/18.424 ms at C1.
For serving comparisons use **all offered seconds** and actual delivered
inter-token intervals, not profiler times. The 2B 47+16 vLLM ordinary C8/C1
pooled rates were 229.18/47.28 tok/s and delivered ITLs 29.44/19.02 ms.

**Selected native path.** Gate and up retain their separate compact BF16 outputs;
SiLU×up preserves both BF16 roundings and feeds the original down GEMM. KV
append, scores and normalized values batch only independent rows with their
own roots and frontiers. GDN coefficient preparation goes from five passes
to two, preserving the stored F64 sigmoid shift and FP32 log-decay. All
187 weight GEMMs retain their original geometry and workspace. No new device
scratch or batching wait. On each original model (2B and 0.8B), 2,184 state
domains, 26 full-vocabulary logits and 52 greedy ID/max-bit observations
matched the native reference; 336 prior domains stayed unchanged on dropping
a nonzero 7+40 append. Real 31/47 unequal-frontier C2/C4/C8 matched aligned
peers with full and compact readout on both models. The full-logit and
compact B8 cached **planner** counts went 967→715 and 979→727; prefill did
not change.

| Timed 2B GPU executions | Control | Selected | Optimized vLLM |
|---|---:|---:|---:|
| Pure cached eight-live step | 988 | **736** | 389 |
| Pure cached singleton step | 839 | **785** | 371 |
| Whole eight-request 47+16 window | 17,497 | 13,717 | 7,225 |

At each of 15 native D8 steps, the 252 fewer kernels comprise 126 attention,
72 FFN conversions and 54 GDN coefficient kernels. Selected middle GPU
span/busy: 39.01/36.98 ms at C8, 34.54/32.49 ms at C1. vLLM's timed wave
was one prefill, seven prefill + one decode, 14 pure D8 and a final D7, not
15 pure D8 or a single eight-prompt prefill.

| Ordinary 47+16 cell / implementation | Pooled tok/s | Median wave tok/s | Median wave p95 TTFT ms | Delivered / commit ITL ms |
|---|---:|---:|---:|---:|
| 2B C8 control → selected | 150.45→162.49 | 157.98→163.05 | 161.54→158.90 | 43.01/43.02→41.39/41.40 |
| 2B C8 vLLM | 229.18 | 229.56 | 119.06 | 29.44 / unavailable |
| 2B C1 control → selected | 27.41→27.59 | 27.41→27.61 | 58.15→60.13 | 34.82/34.82→34.50/34.46 |
| 2B C1 vLLM | 47.28 | 47.33 | 50.61 | 19.02 / unavailable |
| 0.8B C8 control → selected | 233.21→258.28 | 243.84→258.24 | 128.48→126.23 | 25.94/25.95→24.26/24.28 |
| 0.8B C1 control → selected | 50.38→51.34 | 50.34→51.44 | 42.32→40.80 | 18.18/18.20→17.86/17.87 |

Fixed ABBA: 1 warm and 5 timed waves per load/cell; 2B native C8 delivered
1,280 tokens per arm in 8.5076→7.8772 s, vLLM 640 in 2.7925 s. A had one
split per model (12 mixed D8 publications after regrouping); B had none.
All were retained. Even the entirely full-width second 2B pair improved:
157.68→162.58 pooled, 43.00→41.39 ms delivered ITL. No claim of preventing
splits. The 2B C1 first token cost ~1.98 ms more despite improved ITL and
rate. At C8 the result is still **1.89×** vLLM's kernel count and **1.41×**
its delivered interval. Weights alone take 31.14 ms of native middle D8 GPU
time (25.92 ms in vLLM); remaining GDN interior is 3.62 vs 1.49 ms.

Normal 2B required 6,997,626,272 model bytes plus 4 GiB context, unchanged.
At 8,466 MiB the 0.8B private prefill fallback ran, then all 15 pure D8
steps still used 736 physical kernels. Four actor cycles retired all model
bytes. Final X2 postflight: closed sockets, idle adapter, empty KFD and
259,776,512 B settled VRAM. The earlier FFN test bound its guard as writable
output and failed before any benchmark; the corrected run bound the actual
production-sized view and verified all guard words, without replacing any
ordinary sample. All 13 isolated workspace phases passed on the selected bytes.

**Weight projection, separate diagnostic.** The earlier matched 47+3 pure
B8 step spent 31.07 ms in 187 native stock BF16 weight GEMMs vs 26.21 ms
in 115 vLLM weight GEMMs. At B1 the corresponding 28.96 vs 17.77 ms used
different kernel families: vLLM's skinny split-K is not the V2 numerical
contract. On the original 2B layer-0 gate/up weights, a full-K ordinary
rocBLAS GEMM over the two row blocks matched both separate GEMMs across
552,960 BF16 result words (one-hot anchors, fractional and cancellation
inputs, K=2,048, physical lda=2,112). Median GPU event time for the pair:
338.42→270.25 µs at B8, 336.96→268.49 µs at B1. This is a two-matrix
probe, **not** a verified grouped weight owner or a serving result. It does
not establish equal accumulation order for any other geometry or solution.

## 7 Dec — X2 ROCm: exact staggered K/V pair, selection pending

The remaining 2B native decode weight calls are six independent 512×2048
K/V pairs (pitch 2112). On the same inspected stock provider closure,
the actual nonbatched TN table selects the SU32/SUS256/SUM0, GSU1,
DepthU32, WGM8, wave32 MI16×16×16 kernel at widths 1–8. The recovered
declared Tensile source reduces staggerUIter from 32 to 16 (64 unroll
iterations, stride shift2), then masks logical WorkGroup0 with 15.
Thus K starts at (logical output tile128 & 15)*128 and wraps in the
original K16 sequence. Actual code object contains the mask/shift and
wrap selection, mode 0xf0 and no mode writes. The previous unstaggered
numerical mismatch was real; do not use ordinary K16 or row merge.

Screen 12 variants: one/two/four waves, K16/K128 loads, separate
or paired launch. Independent immutable inputs, actual pitch and
32-byte-offset bases. Each variant: 258,048 words (36,864 synthetic
and 221,184 from all 12 original language-model K/V tensors);
all widths 1–8. Exact finite BF16 words, nonfinite category/status,
signed zero/subnormal, cancellation, overflow, strided column/tail
guards. Invalid nonfinite payload bits not compared. Two preliminary
diagnostic attempts stopped before kernels (Python wrapper indentation,
inventory included unused MTP); corrected before completed screen.
Alternating events over six original pairs, nine samples per arm:

| Route | D1 µs/pair | D8 µs/pair |
|---|---:|---:|
| Two stock GEMMs | 83.098 | 82.918 |
| Two vectorized WMMA, 2 waves | 15.266 | 15.420 |
| Paired K128, 2 waves | 8.453 | 8.506 |
| Paired K128, 4 waves | 8.420 | 8.607 |

Event interval includes submission/stream effects; not isolated kernel
busy time. Integrated two-wave K128 pair, each member retains its own
logical tile coordinate. No merged weight layout, allocation, solver
override or per-token discovery. Existing sibling lowerer authenticates
both weight owners on original flight and places their separate
BF16-rounded results into original output columns. Only matching adjacent
qualified matrices pair; prefill, unmatched members and unknown/tight
provider routes retain stock. Existing kernel source bytes unchanged.
Final Rust physical pair regression passed vs independently rotated
K16 reference operands (8,192 exact values), column bounds and sticky
status; no extra persisted benchmark fixture.

Matched release CLI ABBA vs 5ce51324, original 2B/0.8B, 24 GiB,
1024 context, eight slots, 47+16, no prefix sharing. One warm/five
timed waves per load/width. All 360 timed requests exact IDs, text,
usage and finish; all eight servers joined, all timed C8 decode
publications retained real width8. Host performance this session
slower than prior baseline; use the matched control only.

| Model / width | Pooled tok/s A→B | TTFT p95 ms A→B | Delivery/commit ITL ms A→B |
|---|---:|---:|---:|
| 2B C1 | 29.3857→32.1653 | 51.478→51.947 | 29.889/29.899→29.413/29.335 |
| 2B C8 | 172.0766→173.5156 | 164.516→165.710 | 38.161/38.112→37.757/37.658 |
| 0.8B C1 | 50.4120→50.2900 | 32.621→32.596 | 18.751/18.752→18.838/18.746 |
| 0.8B C8 | 240.1211→239.4546 | 128.518→128.656 | 26.555/26.591→26.697/26.641 |

2B C1 160 tokens/5.444829→4.974307 s (+9.46% pooled, inflated
by a 17.818 tok/s control wave); median31.904→32.321 (+1.31%).
C8 1280/7.438550→7.376859 s (+0.84%); median172.965→173.591.
0.8B unchanged route, -0.24%/-0.28% pooled timing drift. No vLLM
remeasurement. All 13 assembled phases passed on enabled candidate.

Real-source singleton/cohort state and trace campaign stopped on
the 2B control cold host fit before inference: requested2,147,483,648
B, usable975,179,176 B after headroom/protected commitments.
Host MemTotal32,483,084 KiB, observed available declined to
3,225,288 KiB afterward; no override, eviction or repeat admission.
Both comparison binaries built; no full-state comparison or finite
SDK trace/tight acceptance this turn. If selected, six pairs would
replace 12 stock GEMMs +12 widening launches with six independent
paired executions: predicted 609→591, 187 logical /181 physical
weight projections and zero stock weight calls in qualified decode.
This is not an actual dispatch census. Retain integrated pair with
closed cold qualification constant; selected baseline remains609.
Final dormant source/GPU feature-boundary phases passed.
Resume actual state and finite control/candidate/tight trace on
adequate real host capacity before opening. Independent CUDA/desktop
lanes unchanged.

## 7 Dec — X2 ROCm: larger attention and GDN regions, not selected

Packed Q/gate/K/V decode region: one explicit-position trig launch and
one independent head-local ordered RMS/rotary/gate extraction launch.
Share original normalized-store, inverse and rotary arithmetic. No
new resident allocation or token-position upload. Mixed member positions
and BF16 signed-zero/subnormal, invalid source status and output canaries
match staged physical Rust operators. Prefill unchanged. The integrated
experiment used native V2 decode 256-wide heads/64 rotary dimensions.

Matched release CLI ABBA vs 88962411, original 2B and 0.8B, 24 GiB,
1024 context, eight slots, 47+16, one warm/five timed waves per cell/load.
All 360 timed requests exact IDs, text hashes, usage and finish, all
1200 cached C8 token publications per arm/model full-width; all eight
ordinary servers joined.

| Model / width | Pooled tok/s A→B | TTFT p95 ms A→B | Delivery/commit ITL ms A→B |
|---|---:|---:|---:|
| 2B C1 | 34.6580→34.8297 | 49.338→49.641 | 27.388/27.381→27.223/27.224 |
| 2B C8 | 190.4568→190.9740 | 148.765→148.495 | 34.492/34.460→34.395/34.364 |
| 0.8B C1 | 52.1686→52.7388 | 31.867→31.257 | 17.919/17.921→17.923/17.932 |
| 0.8B C8 | 263.0913→258.8820 | 114.574→115.756 | 24.459/24.429→24.668/24.689 |

2B C8 +0.27%, guard C8 -1.60%; retain every wave. Clean finite SDK
47+3 C8 trace each arm 72 tokens/nine fused batches, declared pipeline,
exact replay and retirement. Later aligned D8 609→567 actual executions,
187 weight calls unchanged. Six attention layers' 9-launch preparation
becomes 2 launches (42 saved); first frame 646→597, whole diagnostic
21,970→21,371. Later GPU busy 30.160/30.209→30.050/30.065 ms,
span 38.875/36.244→34.513/34.562 ms, weight busy 24.359/24.296→
24.362/24.468 ms. Fused preparation six trig and six packed-region
kernels together ~0.090/0.087 ms. No significant busy or serving win.
Remove consumer and cold catalogue, retain shared exact reusable kernels
and focused physical regression. No additional full-state campaign for
rejected consumer.

Separate complete-head GDN recurrence plus source RMS/SiLU gate:
512 threads per head, two original 16-key subtotals per lane, eight
subtotals folded in original order; independent original prior and next
views, exact BF16 core/epilogue. Compare selected 256-thread tiled
update + RMS + gate on 16 heads at D1/D8, synthetic finite dense state
with signed-zero/subnormal cases. All 2,359,296 next-state words and
18,432 output words exact for each variant, sticky flags retained.
Nine alternating device-event intervals, per operator:

| Screen | D1 staged→fused µs | D8 staged→fused µs |
|---|---:|---:|
| Keep 32 decayed values per lane | 37.569→51.399 | 91.317→303.382 |
| Reread immutable prior | 39.509→39.349 | 80.368→101.597 |

Actual trace of first variant: 248/256 VGPRs vs 24 tiled, no scratch
spill; D8 update median 54.079 µs vs fused 275.033 µs (profiler
scope, not unprofiled event time). Reread avoids huge live private array
and unrolled inner loop; simpler and much faster than first fusion,
still 26% slower than matched D8 staged route. Retain reread primitive
and exact differential only, no production consumer or cold catalogue.
The original 609 selected decode executions remain unchanged. Next
prioritize bandwidth, vectorized state access and exact stock staggered
K/V rather than fusing across all head columns at the cost of occupancy.
Independent CUDA/desktop lanes untouched. Final retained source/GPU/CPU
validation phases passed. Earlier candidate build imports and retained
range-check lint corrected; intermediate CPU run hit a Gemma tokenizer
temporary-directory AlreadyExists fixture failure (no Gemma change),
cleared on final rerun. Remaining workspace phases not rerun in this
slice; previous selected route passed all 13.

## 7 Dec — X2 ROCm: select vectorized full-K output head

The contiguous original tied 2B head (248320×2048, 1,017,118,720 B)
on the same inspected stock closure now selects four wave32 tiles
with K128 operand loads, eight original sequential K16 WMMA updates,
and direct BF16-rounded widened stores. No split-K, weight copy, shared
storage, extra allocation, or new provider identity. Retain earlier K16
tiles for their qualified shapes; unknown provider/prefill/tight-memory
routes remain stock. Cold selection is explicit Disabled/Tiled/Vectorized;
static kernel variant reuses the existing geometry checks and flight.
Logical K multiple of 128, pitch/base alignment 32 B.

Initial full-head operator screen, seven alternating samples, D1/D8:
stock 8.9041/9.0294 ms, earlier packed K16 WMMA 22.3079/21.7765,
four-wave K128 7.0157/6.9110. LDS variants and K64 loads slower;
K256 not beneficial. Two/four/eight-wave K128 close on second screen;
keep four waves for existing geometry. Eight initial variants and four
alignment/tuning variants each matched 2,234,880 BF16 words.
Final exact production-source packed and widened variants used actual
32-byte-offset operand bases, all widths 1–8, original head and repeated
adversarial finite patterns. 35,758,080 comparisons; finite words and
nonfinite category/status exact, signed zero/subnormal, cancellation,
overflow, untouched strided columns and tail guards. Invalid nonfinite
payload bits are not compared. Final alternating timing D1/D8 stock
10.5046/10.6444, packed 8.1694/8.0798, widened 8.0580/8.1537 ms
(different base alignment from first screen). Initial widened harness
shadowed an event handle and stopped after its first exact comparison;
corrected and reran entire screen, all resources retired.

Matched release CLI ABBA vs d87d9aee, original cached 2B and 0.8B,
context 1024, 24 GiB, eight slots, 47+16, no prefix reuse, same runtime.
One warm and five timed waves per cell/load. All 360 timed requests
exact IDs, text hashes, usage and finish; every timed C8 decode
publication full width. All eight servers joined.

| Model / width | Pooled tok/s A→B | TTFT p95 ms A→B | Delivered / commit ITL ms A→B |
|---|---:|---:|---:|
| 2B C1 | 32.5671→34.6740 | 49.556→49.773 | 29.324/29.363→27.326/27.354 |
| 2B C8 | 181.5364→190.6415 | 148.194→148.456 | 36.628/36.612→34.456/34.482 |
| 0.8B C1 | 52.6803→52.6060 | 30.760→31.430 | 17.993/17.996→17.935/17.935 |
| 0.8B C8 | 259.9616→263.0521 | 116.025→113.843 | 24.545/24.534→24.463/24.405 |

2B C1 160 tokens/4.912940→4.614402 s, C8 1280/7.050928→6.714173 s
(+6.47%/+5.02%). 0.8B unchanged route; timing drift, not head gain.
No new vLLM measurement. Both models' 42 full-vocabulary and state
digests plus singleton matched cross-binary; full/compact, withheld
and unequal-frontier C2/C4/C8 exact. Existing physical Rust packed/
widened test extended to K128, pitched rows, partial tiles, guard and
sticky status; passed. Temporary cross-binary witness removed.

Finite SDK 47+3 C8 physical traces, same source and closure, 72 tokens
and nine fused batches/arm, joined lifecycle, exact replay. Later aligned
D8 610→609 actual executions; 187 weight calls unchanged, stock 13→12,
126 tiled widened + 48 tiled packed + 1 vectorized widened. One
separate conversion removed. First frame 646 unchanged. Later head
busy 9.306/9.111→6.764/7.242 ms; weight busy 26.707/26.442→
24.039/24.531; all busy 32.674/32.402→29.817/30.176, span
41.350/37.147→35.793/34.751 ms. Whole SDK diagnostic 21,982→21,970
records (not a pure-step metric). Model required 6,997,626,272 B plus
4 GiB context unchanged. Tight 10769 MiB: 6,924,152,224 model bytes,
stock only, 736 later D8, 33,406 whole trace, exact replay/retirement.
All 13 assembled workspace phases passed on final candidate. X2
settled idle 259,776,512 B, empty KFD. Select for real serving gain.
Next target larger GDN/attention regions and exact staggered K/V,
not further tuning solely to reduce head launches. CUDA/desktop untouched.

## 7 Dec — X2 ROCm: extend qualified full-K projection coverage

Selected on the existing inspected rocBLAS closure (no identity or runtime
version change). Extend M=16/2048/4096/6144, K=2048 and M=2048, K=6144,
N=1–8, lda=K+64. The stock Euclidean TN/HPA table for the new shapes
selects nearest keys 64/64/2048, 4096/64/2048, and 1536/64/4096.
Actual traces match SU0/GSU1/SS1, DepthU32, WGM1/4/8, wave32 MI16×16×16;
WGM8 changes workgroup permutation, not the logical K16 accumulation.
The three actual code descriptors share FP mode 0xf0. Logical K is
aligned with no tail; M=16 uses its actual partial output edge. Existing
authenticated weight views, finite/status contract, cold catalogue and
full-K kernels reused. Compact FFN down writes independently BF16-rounded
values directly to the existing widened destination. No new allocation,
kernel family, solver override, weight copy or per-token discovery.

Operator screen: cancellation-sensitive synthetic operands at all widths
1–8 plus six rotating original matrices per shape at D1/D8 (one original
tied head), stock TN BF16/FP32 and existing WMMA, original pitch.
The three newly selected shapes matched 554,400 compared BF16 words
(221,760 synthetic and 332,640 original). Guard and sticky status exact.
The first probe used an incorrect device-library path and failed at HIPRTC
link; corrected bitcode directory and joined retirement on all completed
scopes. Operator event medians at D8 in µs (ten alternating rounds):

| M × K | Stock | Packed WMMA | Widened WMMA | Decision |
|---|---:|---:|---:|---|
| 2048×6144 | 155.096 | 139.260 | 139.680 | Select |
| 4096×2048 | 93.951 | 88.748 | 88.308 | Select |
| 16×2048 | 40.309 | 16.486 | 16.466 | Select |
| 512×2048 | 40.206 | 16.983 | 16.986 | Reject arithmetic |
| 248320×2048 | 8952.723 | 21995.875 | 22056.354 | Reject performance |

512×2048 stock uses SU32/SUS256: 2,136/18,432 synthetic and 28/27,648
original finite BF16 mismatches. Keep original K/V GEMMs. The output
head is exact in the sampled comparisons (8,939,520 synthetic and
2,234,880 original words) but far slower with these tiles. Keep stock.
Event timings include submission/stream effects; do not equate them with
isolated busy durations or extrapolate to service throughput.

Matched optimized CLI ABBA (control 8f5daa08), original snapshots,
24 GiB, context 1024, eight active slots, 47+16, no prefix reuse.
One warm + five timed waves per load/width. All 360 timed requests exact
IDs, text hashes, usage and finish. All eight servers joined. All
1,200 timed C8 decode publications per arm/model retained real width 8.

| Model / width | Pooled tok/s A→B | TTFT p95 ms A→B | Delivered / commit ITL ms A→B |
|---|---:|---:|---:|
| 2B C1 | 30.9094→32.0712 | 49.501→49.626 | 31.105/31.117→29.431/29.366 |
| 2B C8 | 175.0015→181.5144 | 148.304→150.101 | 38.548/38.514→36.654/36.612 |
| 0.8B C1 | 52.2750→51.8769 | 32.665→31.887 | 17.943/17.901→17.951/17.934 |
| 0.8B C8 | 262.0931→262.1171 | 116.194→115.758 | 24.532/24.519→24.516/24.533 |

2B C1 160 tokens/5.176425→4.988905s; C8 1280/7.314221→7.051784s
(+3.76%/+3.72% pooled); one slower singleton wave retained. 0.8B unchanged
route, small timing drift. No new vLLM measurement. All 42 aligned
complete-vocabulary/state-domain aggregate digests plus singleton exact
between arms per model; full/compact, withheld, foreign/reordered and
unequal-frontier C2/C4/C8 controls pass. No new persistent witness fixtures.

Separate finite SDK matched 47+3 C8 physical traces: each arm 72 tokens,
nine fused batches, exact replay, declared pipeline and clean retirement.
Later pure D8 676→610 executions: 187 logical/physical weight calls,
79→13 stock, 60→126 widened WMMA, 48 unchanged packed WMMA. All 66
additional conversions removed. First frame 712→646 separately.
Later weight busy 28.177/28.128→26.286/26.237ms; all busy
33.876/34.219→32.183/32.219ms; profiled spans 38.646/38.801→
40.519/40.198ms (trace span regressed despite ordinary service gain).
Whole SDK diagnostic 22,905→21,982 records, not a pure-step metric.
Unchanged model required 6,997,626,272 B plus 4 GiB context.
Tight 10,769 MiB omits padding and selects no WMMA, 6,924,152,224 B
model-required, 736 later D8, 33,406 whole trace, same token replay.
All state/profile scopes joined and device settled to 259,776,512 B
idle, empty KFD. All 13 assembled workspace phases passed on the final
candidate; physical evidence separate. Select for actual serving gain
and exact continuation. Next concentrate on the output-head bandwidth,
stock-exact staggered K/V, and larger GDN/attention regions; do not
sacrifice numerical contract for dispatch count. Independent CUDA 27B
correctness and desktop lanes unchanged.

## 6 Dec — X2 ROCm: fused full-K gate/up and activation, not selected

Original 2B, gfx1151 and the selected stock closure from 9ff56b97.
Two independent K16 WMMA accumulators share the input fragment, each
rounded to BF16 before the original table SiLU and FP32 multiply,
then the down projection's BF16 output boundary. No duplicate weights
or extra scratch: experimental consumer uses the existing two result
planes without aliasing its packed input. Focused physical differential
against staged WMMA+SiLU/pack passed for finite output, partial tiles,
subnormal/signed-zero inputs, finite overflow status and canaries.

Matched CLI ABBA, original cached snapshot, 47+16, context 1024,
24 GiB, width 8, one warm/five timed waves per load/width.
All 180 timed requests exact tokens, hashes, usage and finish;
all 1200 timed C8 token publications per arm full width. Four
ordinary servers joined normally.

| Width | Pooled tok/s A→B | TTFT p95 ms A→B | Delivery/commit ITL ms A→B |
|---|---:|---:|---:|
| C1 | 30.9317→30.8865 | 49.113→49.633 | 31.092/31.105→31.130/31.122 |
| C8 | 174.7864→175.6608 | 148.002→148.727 | 38.512/38.490→38.239/38.258 |

C1 160 tokens/5.172679→5.180250 s; C8 1280/7.323223→7.286770 s.
C8 +0.50%; no meaningful serving win. Separate physical timing screen
rotated six distinct synthetic gate/up pairs at 6144×2048, pitch 2112,
D8, ten alternating rounds, exact finite outputs; staged 266.494 µs,
two-wave 264.386 µs, four-wave 259.470 µs per pair/activation.
No wider tile campaign. Actual finite SDK C8 47+3 passed lifecycle,
declared pipeline and replay. Both later aligned D8 candidate frames
628 actual executions, 163 weight executions (79 stock, 60 direct
widened WMMA, 24 fused gate/up), representing 187 logical projections.
48 fewer than the selected 676: 48 packed projection + 24 activation
launches replaced by 24 fused launches. First frame 663; whole SDK
diagnostic 22,616 records. No full-state equivalence campaign for the
rejected consumer. Reject default selection for negligible service
gain; retain the exact four-wave generic primitive and differential,
without selector/catalogue. Its separate source is concatenated only
when explicitly used, leaving selected module source/hash unchanged.
Final retained physical differential passed. X2 retired to
259,776,512 B idle, empty KFD. Dependency recovery used normal declared
Nix vendor realization with a temporary output link after GC removed
the unrooted closure; no lock/trust changes.

## 6 Dec — X2 ROCm: qualified cold full-K selection

Remove the closed candidate gate. The original StockBbsProvider retains
the actual loaded GEMM entry; cold capability matches the length-delimited
SHA256 identity of the inspected rocBLAS ELF, lazy master catalogue,
gfx1151 nonbatched BF16 TN solution table, corresponding code object,
and helper image. No library pathname or solver-index override; other
builds, preloaded providers, architecture/selection/numeric/logging
overrides and ambiguous heterogeneous visible-device populations
conservatively retain stock. All visible HIP devices must be gfx1151
because the Tensile master is initialized process-wide. Configuration
and trusted native installation remain fixed during the prepared lifetime.
Existing locked libc/sha2 versions only; no dependency repin. Cold file
inspection is bounded, and there is no additional inference-loop query.

Inspected the declared ROCm 7.2.4 source from its Nix input and the actual
installed table/code. Default Euclidean search with the eligible
nonbatched TN/HPA predicates selects the 1536/64/2048 and 4096/64/2048
nearest table keys for the two admitted geometries at every width 1–8.
The observed BBS kernels use wave32 MI16×16×16, SS1 (swap stock weight A
and input B to match the custom input-first instruction), GSU1/SU0,
DepthU32, sequential K16 updates, no K tail and alpha1/beta0 RNE BF16.
Their actual descriptors and both HIPRTC custom descriptors have identical
FP mode 0xf0 (RNE and denormal preservation). The previous exact operator
and authentic state/logit screens apply to this closure, not every
provider with the same SONAME. This selection does not change V2.

Fresh isolated public SDK 47+3 C8 on the qualified runtime: 72 tokens,
nine fused batches, exact replay, declared pipeline, 4 GiB context
and exact host retirement. Clean trace reproduces 22,905 whole diagnostic
executions, 1,224 widened plus 288 packed WMMA across the trace; both
later aligned D8 frames 676 total, 79 stock + 48 packed + 60 widened.
Fresh same-binary exact 2B singleton full logits, all 42 state domains,
greedy ID/max bits at 47/48/49, withheld nonzero root and compact
feedback match the stock logging-enabled fallback (aggregate digest
8f86baae87c64d3ffa597fe48ee0d150e1db08e0f4d4dfe0e6da988662f911ca).
C2/C4/C8 unequal-frontier full/compact/withheld tests pass on both paths.

At 10,769 MiB total, the original cold fit omits padding and uses
6,924,152,224 model-required bytes rather than 6,997,626,272. Same
72 tokens/nine fused batches, full-width later D8=736, no WMMA; dense
prefill fallback accounts for the larger complete trace (33,406).
The other installed rocBLAS 7.2.4 ELF/table/image closure also takes
stock, with identical SDK token IDs/replay and lifecycle, later D8=736,
24,126 complete trace records and no WMMA. All runs joined and settled
259,776,512 B, idle, empty KFD. Reuse the integrated ABBA below; no new
ordinary throughput or vLLM comparator claimed.

Final HIP unit suite 182 passed, 22 ignored. Assembled source and GPU
feature-boundary phases passed; first gate stopped during CPU compilation.
On 9ff56b97 the resumed CPU, SDK, cache, references, CPU product, serving,
native protocol, native UI and acquisition phases all passed. The remaining
portable-release/tooling phases later passed on 8f5daa08. All 13 phases
subsequently passed together on the extended full-K selection above.
Main 9ff56b97 published and remote hash verified; no new release published.

## 6 Dec — X2 ROCm: integrated full-K decode candidate, selection pending

Candidate integrates the four-wave full-K WMMA primitive through the original
resident source and flight. Only native V2 decode, gfx1151, stock rocBLAS,
resident 2048×2048 and 6144×2048 matrices with pitch 2112, active width 1–8.
Shared-input projection results write BF16-rounded widened values directly
to their original activation columns; compact FFN gate/up keep independent
BF16 outputs. Unchanged weights, pitches, scratch and root allocations;
unsupported shapes and prefill retain stock descriptors. Both new kernels
join the original cold catalogue only for a qualified selection.

Matched release CLI ABBA, same cached sources, ROCm 7.2.4, 24 GiB total,
1024 context, eight active slots, 47+16 tokens, no prefix sharing, LTO off
and 16 codegen units. Each load has one warm and five timed waves per
width. All 360 timed requests matched IDs, text hashes, usage and finish;
all timed C8 publications retained eight real rows. Every ordinary server
joined normally. No new vLLM measurement.

| Model / width | Pooled tok/s A→B | TTFT p95 ms A→B | Delivered / commit median ITL ms A→B |
|---|---:|---:|---:|
| 2B C1 | 28.1056→30.8314 | 49.432→49.581 | 34.535/34.535→31.146/31.104 |
| 2B C8 | 164.3377→174.8721 | 148.301→148.896 | 41.638/41.599→38.490/38.465 |
| 0.8B C1 | 51.7567→53.0280 | 31.985→31.231 | 17.972/17.903→17.878/17.890 |
| 0.8B C8 | 258.6270→262.9399 | 116.709→115.171 | 24.549/24.537→24.465/24.493 |

2B all-offered C1 160 tokens/5.692817→5.189511 s; C8 1280 tokens/
7.788840→7.319634 s (+9.70%/+6.41% pooled). 0.8B has no selected
candidate geometry: control drift, not a speedup attributable to WMMA.

Actual stock operator differential on gfx1151, both geometries and all
widths 1–8, packed and widened outputs: 2,359,296 comparisons, no finite
BF16 mismatch or nonfinite status/category mismatch, signed zero,
subnormals, cancellation, overflow and canaries. Invalid nonfinite payload
bits are not compared (attempts cannot publish). Actual trace selected
the two unstaggered GSU1/SU0 MI16×16×16 kernels throughout. Separate
real-source 31/47 ragged C2/C4/C8, two decode steps, aligned/ragged,
full/compact and withheld controls passed on both arms of both models.
42 aligned complete-vocabulary and state-domain aggregate digests
(42 domains each), greedy ID/max bits per model matched cross-binary.
The actual Rust packed/direct-widened kernel regression passed, including
nonzero output offset, padded row stride, untouched columns/tails,
bounds refusal and sticky status.

Separate finite SDK C8 47+3 trace, same source and ordinary lifecycle,
72 output tokens/arm, joined retirement/profiler finalization. In both
later pure D8 frames, 736→676 actual executions: 187 weight projections
unchanged in count; 79 stock + 48 packed WMMA + 60 direct widened WMMA.
60 widening launches eliminated. Earlier frame 770→712, retained
separately. Two later frames GPU busy 37.152/36.606→34.226/33.992 ms,
weight 31.341/30.851→28.311/28.298 ms, span 41.800/41.330→38.905/38.715
ms. Whole SDK diagnostic including load/functional tail 24126→22905
records. No extrapolated vLLM parity.

Retain the integrated winning consumer, with compile-time closed
qualification gate and no added production catalogue or dispatch. Geometry
and rocBLAS SONAME alone are insufficient: finish actual admitted stock
selection/code-object and operand/epilogue proof before opening the gate.
No blanket provider/version claim or new numerical profile. Source and
architecture gate passed on final dormant integration; assembled gate,
tight admission and exact singleton state comparison remain open.

## 6 Dec — X2 ROCm: full-K small-tile BF16 projection screen

Original stock rocBLAS on gfx1151/ROCm 7.2.4, full-K WMMA (16×16×16)
with one or four independent waves, logical K=2048, pitch=2112 BF16 words,
compact output. No split-K or source layout change. Synthetic fractional
and cancellation-heavy inputs: both candidates bitwise match stock at
D1/D8 on 2048- and 6144-output shapes (294,912 comparisons). The first
diagnostic needed a HIPRTC flag correction and a double-destroy fix; the
first rotating-source run needed a host bytearray upload fix. Only the
complete corrected run, with normal retirement, establishes the result.

On the existing original 2B Safetensors snapshot, six GDN layers' z/out
matrices (12 × 2048×2048) and six layers' gate/up matrices
(12 × 6144×2048), padded only outside logical K, independently allocated.
The four-wave variant matched **3,538,944 BF16 result words**, all widths
1–8, against ordinary stock GEMMs with fractional inputs. No new source
acquisition. This reads original cached tensor windows for a diagnostic,
not a production authenticated-weight-owner acceptance.

| Geometry / active width | Stock µs | Four-wave full-K µs |
|---|---:|---:|
| 2048×2048 D1 | 54.987 | 46.330 |
| 2048×2048 D8 | 54.942 | 46.522 |
| 6144×2048 D1 | 169.159 | 128.215 |
| 6144×2048 D8 | 169.266 | 128.179 |

Each event interval covers 12 distinct resident operands (103,809,024 B
or 311,427,072 B), divided by 12; 12 alternating timed rounds after warmup.
Single-matrix repetition produced much larger savings (cache effects);
use the rotating-set result for planning. Diagnostic timings exclude the
Rust flight/finite-status integration and are not full-model throughput.
The four-wave packed primitive is retained in the shared WMMA module,
reusing accumulation, rounding and checked launch geometry. Existing
widened WMMA remains. Physical Rust differential verified pitched tails,
compact packing, nonfinite padding exclusion, finite overflow/sticky
status and output canaries. Original WMMA and paired widening physical
tests also passed. No production selector or native numerical profile
change. Next: prove the actual admitted stock traversal and epilogue for
compatible shapes; cold catalogue/selection and original authenticated
weight views on the existing actor; real source all-domain/logit,
withheld/ragged/tight-admission and C1/C8 service A/B. Explore direct
widened destination where it eliminates a conversion without changing
rounding. Keep unsupported/staggered geometries on stock.

SDK retirement correction: 11ae77f7 introduced the retained 8 GiB
compiler-context reservation in addition to the original 2 GiB context.
The older fresh-process SDK checks expected only 2 GiB. Corrected both
checks to require the exact 10 GiB Scratch delta, two additional
reservations, only the backend/hip owner addition, and no fence; still
require tokenizer/model readers to retire. No change to resource
policy. Fresh 2B profiled and 0.8B ordinary finite SDK 47+3 C8 each
delivered 72 tokens and nine fused batches each, complete declared
pipeline and exact retirement. The 2B trace joined and finalized
normally; two clean aligned steps had 736 executions and 187 weight
GEMMs each. Device settled at 259,776,512 B, idle, empty KFD.

The complete X2 HIP unit suite passed after updating the stale projection
status-tree source-extraction test to exercise both actual reduction
branches (182 passed, 22 ignored). The earlier outside-shell run lacked
the compiler path; rerun in the declared Nix environment. L5 assembled
gate: source passed; GPU phase timed out during dependency compilation
in the Nix shell. Full assembled qualification remains pending; no
production selection.

## 6 Dec — X2 ROCm: paired output placement, validated diagnostic

Candidate retains each original BF16 GEMM descriptor and uses two original
scratch prefixes, then places adjacent independently rounded results with
one widening grid. Exact physical unequal-width differential passed on
gfx1151/ROCm 7.2.4, including signed zero, subnormal, nonfinite, sticky
status and output canaries. Nix dev shell realized normally; direct Cargo
fetch failed certificate validation, so `nix build .#deps.cargoVendorDir`
realized the unchanged locked closure via configured trusted caches. No TLS
bypass or lock change. Isolated optimized CLI binaries (no LTO, 16 codegen
units), original 2B/0.8B, same 47+16 prompt, context 1024, 24 GiB,
eight active slots, native V2; ABBA, 1 warm + 5 timed waves per width/load.

| Model / width | Pooled tok/s A→B | TTFT p95 ms A→B | Delivered / commit median ITL ms A→B |
|---|---:|---:|---:|
| 2B C1 | 28.1545→28.2458 | 50.073→49.016 | 34.443/34.449→34.333/34.374 |
| 2B C8 | 163.7999→164.6750 | 148.605→148.117 | 41.606/41.591→41.594/41.582 |
| 0.8B C1 | 52.6282→52.9332 | 32.832→31.622 | 17.962/17.995→17.776/17.782 |
| 0.8B C8 | 262.3475→261.8552 | 116.148→114.772 | 24.484/24.442→24.338/24.333 |

All 360 timed requests match IDs, output hash, prompt/completion usage and
length finish; each arm/model delivered 160 C1 and 1280 C8 tokens. All
1200 cached C8 token publications per arm/model were full width. 2B C8
pooled gain +0.53%, 0.8B C8 -0.19%; no material speedup claim. All eight
ordinary servers stopped and joined normally.

Separate HTTP control trace captured 13,717 kernel records in the timed
C8 offered window, matching the selected baseline, but rocprofiler's
signal-15 handler prevented normal shutdown; forced owned-process stop,
not a qualified trace. Finite SDK 47+3 C8 diagnostic completed all three
waves and declared-pipeline check on both arms (72 output tokens per
arm, nine fused batches), then both failed the same existing host
reservation assertion in qwen_hip_population.rs:336:
10,820,471,254 vs 2,230,536,662 bytes. Preserve this control failure;
do not repin or relax the assertion. Across the entire SDK trace
(including cold load and functional tail), widen_columns executions
2610→1050 plus 780 widen_columns_pair; 1560 separate placements replaced
by 780. Total kernel trace records 24126→23339, not a matched pure-D8
census or proof of clean actor retirement. Both processes exited; idle,
empty KFD and 259,776,512 B settled VRAM restored. Subsequent SDK control
corrected the stale retained-compiler-context expectation (see above).
Reject the paired-placement consumer for negligible 2B C8 benefit and
slight 0.8B C8 loss. Retain the exact generic widening kernel and physical
differential, with no production consumer. No candidate all-state or
qualified pure-D8 claim. Current selected baseline stays 736 pure D8
executions.

## 6 Dec — X2 ROCm: row-merge arithmetic screen, no selection

Stock rocBLAS TN, BF16 input/output, FP32 accumulation, alpha=1/beta=0,
compact C=D, one stream and 64 MiB workspace. Synthetic cancellation-sensitive
finite weights and inputs (not another authentic-weight qualification), using
the original 2B and 0.8B gate/up geometries and pitches. Both installed
rocBLAS 7.2.4 builds, every live width 1–8. Six event samples per arm/width
in alternating order; separate traced loads. No model/service timing.

| Geometry (each member) | Pitch in BF16 words | Result per build, widths 1–8 |
|---|---:|---|
| 6144×2048 (2B) | 2112 | 0 / 442,368 mismatches |
| 3584×1024 (0.8B) | 1088 | 18,410 / 258,048 mismatches, all in second member |

2B pair GPU event medians (µs), separate → merged: first build D1
344.411→275.513, D8 344.472→273.713; second D1 338.851→273.953,
D8 343.392→275.054. All output canaries exact. Per build/geometry trace
contained 168 GEMM executions, one per call. The 2B pair uses the same
128×128×32 tile / MI16×16×16×1 / unstaggered SU0 / GSU1 / WGM4 kernel
for both descriptors. Its grid X doubles. The 0.8B pair also uses the same
symbol within its geometry, but SU32/SUS256/WGM1 stagger changes the second
member's reduction traversal after relocation. First mismatched BF16 word
0x4493→0x446c; width-by-width mismatch counts
1792/1946/2058/2338/2268/2632/2702/2674 on both builds.
The two installed provider binaries differ. A symbol match alone does not
prove arithmetic identity. No generic row-merge selection; even for 2B,
prove the actual selected traversal, tail and epilogue under the admitted
provider and build/override constraints before introducing a shared parent.
The prior authentic layer-0 probe remains separate evidence.

All diagnostic scopes joined and freed their allocations. X2 returned to
259,776,512 B settled VRAM, idle, empty KFD. The 736/785 selected native
execution counts and ordinary serving comparison above remain authoritative.

A separate descriptor-preserving paired BF16 widening candidate compiled on
L5, but X2 offline builds stopped before Rust tests (default cache missing
async-stream; existing p3a cache missing http-body-util). No physical
differential, service comparison or new production selection. See the owning
model-execution TODO for the next implementation boundary.

## 6 Dec — X2 ROCm: shared prefill on original 2B, not selected

**Retain the reusable kernels; keep the signed serving route.** The candidate
removed 1,274 physical kernels from a full C8 prefill, but missed the primary
2B all-offered throughput criterion. No wave was excluded or rerun.

Original Qwen3.5-2B BF16 snapshot `88606494…`, context 1,024, eight active
slots, 24 GiB on gfx1151. Fresh `216a04a8` native control and optimized vLLM
`0.33.0+rocm72`, same 47-token prompt, prefix reuse off. Count actual worker
kernel records inside the offered window, **including graph children**;
planner commands, graph submissions and HTTP throughput are separate metrics.

Native control C8 47+3: one full eight-prompt prefill (2,677 kernels), then
two full cached steps (988 each): **4,653**. vLLM scheduled two prefills
(665), then six prefills plus two decodes (778), then eight and six live
decodes (389 and 390): **2,222** for the same delivered work. Each pure
vLLM decode included 362 graph children. In the separate C8 47+1 trace,
vLLM admitted 1+7 prompts (664+670 kernels), not one native-shaped pass.
C1 47+3 was 1,275+839+839 native vs 664+371+371 vLLM. These are fresh 2B
measurements, not extrapolations from 0.8B or historical 2B executables.

The candidate gathers actual prompt IDs from the original resident embedding
in one grid. For packed GDN prefill, grid Y selects the original private
roots: one finite-checked gather supplies the prior GEMMs; the state epilogue
writes directly to distinct candidates. Conv4 and sigmoid run across members
without crossing prompt histories or changing vector/scalar tails. Aligned
Q/K preparation shares split, RMS and rotary launches, broadcasting only the
identical position span; normalized values remain distinct. Insufficient
scratch retains the per-prompt path. No added GPU buffer, GEMM/solve change,
new batching wait or relaxation of publication checks.

| 2B physical executions in timed windows | Control | Candidate | vLLM |
|---|---:|---:|---:|
| C8 47+1, all eight first tokens | 2,677 | 1,403 | 1,334 (1+7 prompts) |
| C8 47+3, one pure eight-live decode | 988 | 988 | 389 |
| C8 47+3, all 24 output tokens | 4,653 | 3,379 | 2,222 |
| C1 47+3, all three tokens | 2,953 | 2,908 | 1,406 |

On the C8 prefill, 648 dispatches came out of GDN, 252 out of attention,
374 net out of movement/conversion. All 187 native weight calls remained.
The candidate was 5.2% above vLLM for the **whole offered first-token wave**,
not for a matched single pass. Prefill GPU span/busy went from 112.25/103.04
to 104.69/100.66 ms; the 47.6% kernel-count reduction did not translate into
a 47.6% execution-time reduction. Decode still has 599 excess executions on
the comparable eight-live step (2.54× vLLM).

Ordinary native ABBA: one warm and five timed waves per load and cell. vLLM
had one ordinary load at each concurrency (five timed waves). Every timed
47+3 request returned `[248068,198,90700]` with exact text, usage and finish.
Pooled rate uses every offered window; TTFT is the median within-wave p95.

| Cell / implementation | Pooled tok/s | Median wave tok/s | TTFT ms | Delivered / commit ITL ms |
|---|---:|---:|---:|---:|
| 2B C8: native control → candidate | 95.00→87.59 | 95.91→98.38 | 162.35→157.36 | 42.64/43.28→42.36/43.05 |
| 2B C8: vLLM | 137.46 | 136.83 | 110.82 | 29.95 / unavailable |
| 2B C1: native control → candidate | 22.80→22.87 | 22.69→22.80 | 59.96→59.89 | 34.76/34.86→34.81/34.79 |
| 2B C1: vLLM | 33.14 | 32.93 | 50.72 | 19.09 / unavailable |
| 0.8B C8: native control → candidate | 130.98→135.41 | 131.04→135.42 | 129.25→122.69 | 25.34/25.96→25.38/26.11 |
| 0.8B C1: native control → candidate | 37.31→37.73 | 37.05→37.90 | 42.13→40.41 | 18.17/18.24→18.16/18.28 |

Both 2B C8 TTFT pairs improved (163.345→156.792 and 160.894→158.498 ms).
Each arm delivered 240 tokens, but total offered seconds rose **2.5264→2.7399**
(−7.79% pooled). One B2 wave delivered 24 tokens in 540.97 ms at 44.36 tok/s;
it published six singles, three pairs and three groups of four, never eight.
All other timed C8 waves in both models held full width. This is a real cost
to the user, not evidence that a particular kernel caused the split.

A fresh 2B control and the existing 0.8B same-surface reference matched the
candidate in each model: 2,184 state-domain digests, 26 full-vocabulary logits
digests and 52 greedy ID/max-bit observations; dropping a nonzero 7+40 append
left all 336 prior domains unchanged. vLLM is not the numerical oracle.
The candidate kept the 2B model requirement at 6,997,626,272 B (plus 4 GiB
context). At 8,466 MiB on 0.8B the trace showed the private fallback, 144
Conv4 and 144 state epilogues without a packed prior gather. Unequal-frontier
C2/4/8 still matched aligned peers; four actor cycles retired their charges.
All X2 runs returned to 259,776,512 B, idle, empty KFD, closed sockets.

The landing retains the grid kernels but removes their new serving callers
and catalogue entries. On the exact landing bytes, four X2 regressions passed:
selected embedding words/flags, Conv4 with distinct histories, bitwise prior
gather/direct candidate-state writes, and repeated-span rotary. All 13
isolated workspace phases passed on the landing. No staggered 2B 47+16
comparison was run; the split wave does not establish a cause or
split probability. Capture worker enqueue/drain times and actual per-round
eligibility or capacity refusal before changing batching policy.

## 6 Dec — X2 ROCm: bounded Gram exponential, not selected

**Retain the arithmetic primitive, not the serving change.** The candidate
passed the C8 prefill criterion on both load pairs, but failed the other-cell
guard on singleton 47+1. The `5b088337` serving route stays in place.

Original Qwen3.5-0.8B, gfx1151, context 1,024, 24 GiB. The candidate changed
only the exponential of the **separately rounded** cumulative difference in
the GDN Gram epilogue. The two Gram products, mask, final-row factors,
`dot × decay` on *both* padded planes and sticky finite checks remain. A
negative masked dot still produces −0; masking cannot hide infinity × 0.
There is no new workspace, kernel launch or scheduler policy.

On `[-64, 0]` the operation retains the original high-accuracy table,
index, polynomial and rounding order. For `|x| ≤ 2⁻²⁶`, the source selects
table entry `(1, +0)` and rounds the result to exactly +1, including for
subnormal inputs and both zeros. Above that magnitude, all nonzero
intermediates are normal: the reduced residual is on a 2⁻⁴⁹ grid, its
half-square on a 2⁻⁹⁹ grid and the final scale is at least 2⁻⁹³. The
original lane handles all other inputs, including rare, positive and
nonfinite values. The identity is the model's source exponential, **not**
correct rounding of mathematical `exp`.

An independent CPU audit checked all **1,115,684,866** binary32 encodings in
the guarded interval: exact results throughout; all 18 inspected intermediate
words matched for the 268,435,456 non-tiny inputs. On gfx1151 the compiled
bounded path retains seven separate product and seven separate add roundings,
using the immutable table's one and signed zero. No spill or private scratch
was reported. A physical differential checked both complete 64×64 padded
planes, masks, sticky flags and table transitions. The GPU comparisons use
the original lane; vLLM is not an arithmetic oracle. On the original model,
2,184 state-domain digests, 26 full-vocabulary logits digests and 52 greedy
ID/max-bit pairs matched the same-surface control. Dropping an uncommitted
7+40 append left all 336 nonzero-prior domains unchanged; retry matched.

Fresh signed-base A vs candidate B, ordinary ABBA: one separate warmup then
five timed waves per cell per load, **540 timed responses** with matching IDs,
usage and finish. Pooled = delivered output tokens / summed offered windows;
TTFT = median of within-wave p95; ITLs = median of within-wave medians (ms).

| 47-token input | Pooled tok/s A→B | Median wave tok/s | TTFT ms | Delivered / commit ITL ms |
|---|---:|---:|---:|---:|
| C8 +1 | 58.97→61.36 | 60.10→61.60 | 129.82→126.20 | — |
| C8 +3 | 131.75→133.57 | 131.40→133.87 | 128.24→124.20 | 25.16/25.87→25.37/25.95 |
| C8 +16 | 235.96→246.92 | 246.13→248.04 | 127.78→125.63 | 25.99/26.04→25.93/25.92 |
| C1 +1 | 23.54→17.44 | 23.74→23.37 | 39.88→40.35 | — |
| C1 +3 | 37.70→37.65 | 37.67→37.14 | 40.95→41.73 | 18.18/18.24→18.17/18.23 |
| C1 +16 | 50.26→50.41 | 50.27→50.36 | 42.42→42.00 | 18.18/18.19→18.19/18.22 |

Primary C8 +1: 80 output tokens per arm in 1.356690→1.303875 s (+4.05%
pooled); paired TTFT 129.820→125.315 and 129.163→126.358 ms. One control
C8 +16 wave split (176.39 tok/s); all others held width. Singleton +1 cost
0.424890→0.573539 s for ten tokens (−25.92% pooled), dominated by B1's
181.58 ms window / 179.21 ms TTFT. All ten had 1,147 planner commands per
arm. The capture does not establish why that wave was slow. It is neither
dropped nor rerun; the median alone cannot satisfy the no-harm criterion.

Separate full-C8 scoped trace: 18 Gram calls, **3.799→1.146 ms** (−69.8%);
2,677 total kernel records, span/busy 78.640/70.052→77.431/67.901 ms. This
is device work, not an ordinary latency estimate. Planner commands on full
C8 stayed 2,542 prefill / 979 cached. Ordinary model + context admission
stayed 9,005,120,928 B. Tight 8,466 MiB retained B8 with private GDN work;
four actor cycles retired their charges. Every load joined handlers/workers,
closed its socket and returned to 259,776,512 B with the adapter idle. On
the landing source, with the original serving call restored, the physical
primitive/Gram differential passed again (1.93 s, exact VRAM restoration).
All 13 workspace phases passed. No new matched vLLM run in this screen.

## 6 Dec — X2 ROCm: two-pass GDN prefill RMS, not selected

**Keep `592e7664` serving.** The candidate replaced one workgroup per RMS row
with a 32-thread inverse kernel and a separate normalization/gamma kernel.
Only packed, multi-token GDN prefill with at least 1,024 independent head
rows took the new route. C8 47-token prefill has 6,016 such rows and reused
24,064 bytes of already admitted inverse scratch. Cached, singleton, residual
and wider RMS were unchanged.

Original Qwen3.5-0.8B, context 1,024, 24 GiB. Four fresh loads A/B/B/A,
one warmup and five timed waves per load/cell. All **540 timed responses**
matched. Pooled rate divides output tokens by summed offered windows,
including every split. TTFT is median wave p95; delivered and commit token
intervals are separate clocks.

| Offered | Pooled tok/s | Median tok/s | TTFT ms | Delivered / commit interval ms |
| --- | ---: | ---: | ---: | ---: |
| C8 47+1 | 59.74 → 59.93 | 60.14 → 61.15 | 127.914 → 127.922 | — |
| C8 47+3 | 121.46 → 133.96 | 131.62 → 132.87 | 128.30 → 125.57 | 25.54/26.09 → 25.54/26.05 |
| C8 47+16 | 245.86 → 237.53 | 246.07 → 247.39 | 127.80 → 125.12 | 25.97/25.97 → 25.86/25.92 |
| C1 47+1 | 23.75 → 22.50 | 24.04 → 22.11 | 39.30 → 42.54 | — |
| C1 47+3 | 36.73 → 37.55 | 36.81 → 37.00 | 42.20 → 42.00 | 18.17/18.26 → 18.12/18.23 |
| C1 47+16 | 50.24 → 50.51 | 50.29 → 50.49 | 41.97 → 42.02 | 18.24/18.24 → 18.19/18.20 |

For the primary C8 47+1 cell the predeclared rule required higher pooled
throughput, lower aggregate TTFT, and lower TTFT in *both* paired load
comparisons. All 20 waves were full width. Pooled throughput rose 0.33%,
but TTFT was flat in aggregate: the first pair worsened, 127.761 → 128.913 ms;
the second improved, 128.447 → 127.431 ms. The control split once at C8 +3
(71.52 tok/s); the candidate split once at C8 +16 (175.68 tok/s). Neither
was retried or omitted. No new vLLM comparison.

A separate SDK trace confirmed that the operation itself got faster. In a
full, timed C8 47+1 frame, summed RMS spans across 18 GDN layers fell
**3.668 → 1.811 ms**, including the gaps between the inverse and tail.
Kernel busy within those spans fell **3.668 → 1.763 ms**, with 18 → 36
RMS dispatches. Whole-frame span/busy was 92.931/83.952 → 77.320/68.654 ms
(2,677 → 2,695 physical dispatches). These single instrumented frames neither
isolate CPU time nor establish an ordinary serving improvement.

The physical operator matched staged output bitwise at width 128 × 6,016
rows and preserved sticky status for invalid input and gamma. Original C1/C8,
cached and nonzero 7+40 continuation matched the prior aligned oracle: 2,184
state digests, 26 full-vocabulary logit digests, 52 greedy ID/max-bit pairs;
a withheld append preserved 336 prior domains. Compact C8 47-token planner
commands increased 2,542 → 2,560; cached stayed at 979. The candidate added
two modules to the diagnostic inventory (+56,954 code-object bytes); ordinary
model+context admission stayed at 9,005,120,928 B. Tight 8,466 MiB admission
kept the dense width-eight fallback and its original inventory. Four actor
cycles retired model charge to zero. All accepted physical runs returned to
259,776,512 B, idle with KFD empty. Retain the checked two-pass primitive
and its cold constructors for other consumers; no serving selector, extra
prepared IDs or allocation in the landed route. The retained implementation
passed the physical operator differential and all 13 isolated workspace phases.

## 6 Dec — X2 ROCm: decode requests at different committed positions

Original Qwen3.5-0.8B, HIP V2, context 1,024, 24 GiB. A one-token cohort of
2/4/8 keeps each row's original RoPE position, KV append offset, causal extent,
feedback packet and private state. The aligned path still broadcasts one
position. Mixed positions use disjoint slices of already admitted trig scratch;
no extra device allocation, scheduler wait or prefill relaxation.

**Causal arrival:** offer seven followers *after reading the leader's first
real token*. All eight have a 47-token prompt and generate 64 tokens. Against
`f25b2233`, four fresh loads A/B/B/A, one warm and five timed waves/load.
Every offered window counts; all 160 timed responses matched token IDs, hashes,
frontiers, usage and finish. Client delivery and provider commit are distinct
clocks. TTFT below is the median wave p95.

| Staggered C8 47+64 | Control | Mixed decode |
| --- | ---: | ---: |
| Output tokens / summed offered seconds | 5,120 / 50.841 | 5,120 / 20.480 |
| Pooled / median output tok/s | 100.71 / 100.75 | **250.01 / 250.08** |
| TTFT, ms | 206.67 | 207.68 |
| Delivered / provider-commit interval, ms | 77.59 / 77.58 | **26.30 / 26.25** |
| Publications by actual width (1/2/4/8) | 1,280 / 640 / 640 / 0 | 100 / 50 / 50 / **590** |
| Planner commands per offered wave (median) | 226,126 | 78,567 |

All ten candidate waves had **59 shared width-eight publications**, with eight
distinct roots and different positions in each. For example, publication 72
in the first timed wave joined the leader at 52 with seven followers at 48.
The control never formed a mixed cohort. Seven live rows alone do not form B8.
These were uninstrumented serving runs: planner counts are not GPU kernel
timings. No device-time or CPU-time speedup is inferred from them.

**Simultaneous arrivals**, separate six-cell A/B/B/A, 540 timed responses
matched. Rates include splits; +1 has no token interval.

| Offered | Median tok/s | Pooled tok/s | TTFT ms | Delivered / commit interval ms |
| --- | ---: | ---: | ---: | ---: |
| C8 47+1 | 60.14 → 59.90 | 58.41 → 59.10 | 129.17 → 129.49 | — |
| C8 47+3 | 131.47 → 132.16 | 131.48 → 131.77 | 128.02 → 126.28 | 25.25/25.91 → 25.45/25.97 |
| C8 47+16 | 245.84 → 246.10 | 245.09 → 236.63 | 128.55 → 129.10 | 25.99/25.99 → 25.90/25.87 |
| C1 47+1 | 23.45 → 22.40 | 23.21 → 22.72 | 40.32 → 42.26 | — |
| C1 47+3 | 37.75 → 36.61 | 37.72 → 37.10 | 40.85 → 42.93 | 18.15/18.25 → 18.10/18.21 |
| C1 47+16 | 50.17 → 50.22 | 50.12 → 50.30 | 43.24 → 43.05 | 18.20/18.23 → 18.18/18.19 |

One candidate C8 47+16 wave started split (176.75 tok/s); no control wave
split. The all-offered pooled rate **fell 3.45%** in that cell. Full-width
medians were 245.84 → 246.56; unchanged planner counts at C8 +1/+3/+16:
2,542/4,500/17,227; at C1: 1,147/2,821/13,702. Short C1 TTFT rose about
2 ms. Select for the **2.48× staggered pooled rate** and shorter intervals,
not an aligned speedup or a change in split probability. No staggered vLLM
comparison; its prior **405.02 tok/s** is for simultaneous 47+16 only.

Same-width aligned controls at the original nonzero 31/47 prefixes matched
two mixed decode steps at each of C2/4/8: full-vocabulary logit bits, greedy
ID/max bits, compact feedback and all 42 active state domains per row.
Foreign packets, withheld and reordered candidates left original roots intact.
Separately, disconnecting a follower after 16 real IDs left seven exact
64-token survivors; one cancellation, zero failed requests, empty queue and
exact replay. At tight 8,466 MiB the dense fallback preserved width eight,
including 59 mixed steps. Four actor cycles retired model charge to zero.
Ordinary model-required bytes stayed 4,710,153,632; sampled whole-device
peaks ~3.521 GB aligned / ~3.011 GB staggered in both arms. All accepted
processes retired to exactly 259,776,512 B, idle and KFD empty. All 13
isolated workspace phases passed on the landing code; the interrupted
portable-release phase and remaining tooling phase ran to completion on resume.

## 6 Dec — X2 ROCm: private GDN cohorts and ordered row normalization

Original Qwen3.5-0.8B, context 1,024, 24 GiB. The native prefill forms seven
padded GDN operands from the activated row and reuses ordered row decay in the
Gram epilogue. The two original rocBLAS solves and actual priors remain. One
C8 cached tile per layer selects a private prior and disjoint candidate per
grid row; no state packing. Direct and residual RMS preserve ordered FP32
subtotals, carry and BF16 boundaries in one workgroup per row. Eager evaluation
of the **bit classifications**, not the fallback arithmetic, reduced static
conditional branches in the packed recurrent kernel from 184 to 135. No
scheduler, model weights, K order, root initialization or readout change.

Four ordinary loads: F / candidate / candidate / F. One warm and five timed
waves per cell/load. All **540 timed responses** matched. The opening F load
also closed the separate root-fill comparison; do not double-count it. Rate
is output tokens/s; pooled divides all tokens by the sum of all offered
windows. TTFT is the median wave p95; client delivery and provider commit
intervals are separate medians.

| Offered | TTFT ms | Median tok/s | Pooled tok/s | Client ITL ms | Commit ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| C8 47+1 | 131.77 → 127.60 | 58.88 → 60.22 | 56.47 → 60.19 | — | — |
| C8 47+3 | 132.04 → 127.62 | 125.57 → 132.61 | 125.59 → 132.46 | 27.69 → 25.13 | 28.28 → 25.74 |
| C8 47+16 | 131.33 → 126.21 | **229.16 → 246.81** | **228.86 → 213.08** | 28.24 → 26.01 | 28.24 → 25.94 |
| C1 47+1 | 43.85 → 42.29 | 21.57 → 22.31 | 21.95 → 22.77 | — | — |
| C1 47+3 | 41.34 → 43.04 | 36.55 → 36.66 | 36.24 → 36.79 | 19.08 → 18.22 | 19.13 → 18.23 |
| C1 47+16 | 43.93 → 39.41 | 48.14 → 50.77 | 48.12 → 50.69 | 19.09 → 18.17 | 19.13 → 18.19 |

Every split counts. One candidate 47+16 wave split 4+2+1+1 (95.32 tok/s);
one control 47+1 wave also split. The first comparison alone does not show an
all-offered long-decode gain despite the 7.7% higher median. The prior matched
vLLM median was **405.02 tok/s**, 83.44 ms TTFT, 15.51 ms delivered ITL; it was
not rerun and is not a numerical oracle.

**Select the GDN/RMS arm without device-local root initialization.** To resolve
the primary-cell disagreement, freeze one independent reversed comparison:
candidate / F / F / candidate, one warmup and exactly 20 timed C8 47+16 waves
per load. Require ≥3% pooled gain both independently and including the original
10 waves/arm, plus faster median rate and shorter client/commit intervals.
All 640 new timed responses matched. No retries or exclusions.

| C8 47+16 | Pooled tok/s | Median tok/s | Split waves, F → selected |
| --- | ---: | ---: | ---: |
| Independent, 40 waves/arm | 212.86 → 236.77 (+11.23%) | 229.23 → 246.24 | 2 → 1 |
| Combined, 50 waves/arm | **215.88 → 231.62 (+7.29%)** | **229.21 → 246.28** | 2 → 2 |

Combined: 6,400 output tokens/arm over 29.646 → 27.631 summed offered seconds.
Median wave p95 TTFT **131.63 → 127.19 ms**; delivered/commit ITL
**28.16/28.17 → 25.92/25.95 ms**. The median is **60.8%** of the prior matched
vLLM median. This does not establish a change in split probability.

Separate SDK trace, full C8 frames. Timed 47-token prefill kernel span/busy
**83.45/73.68 → 78.80/70.09 ms**; GDN **35.53 → 33.54 ms**, attention
10.52 → 10.43 ms, weights 19.11 → 19.11 ms. Warm cached span/busy
**27.20/23.51 → 24.16/21.37 ms**; GDN **5.39 → 3.80 ms**, recurrent tile
**3.32 → 1.93 ms** (144 → 18 launches). The timed candidate +2 split and is
not substituted for a full cached frame. RMS outside GDN/attention improved
in both frames, but *all* prefill RMS busy rose 6.98 → 7.21 ms. Compact planner
counts **2,759 → 2,542** prefill, **1,184 → 979** cached; still 187 weight GEMMs.

Original C1, distinct C8, cached 47→48 and split 7+40 matched **2,184** state
digests, **26** full-vocabulary logits digests, **52** greedy IDs/max bits;
withholding preserved 336 prior domains. Packed-vs-private recurrence, operand
and ordered RMS differential tests passed. Model-required bytes
4,718,542,240 → 4,710,153,632, sampled ordinary peak ~3.521 GB in both arms.
Tight 8,466 MiB retained width eight on dense fallback. Four actor cycles
retired model charge to zero; every accepted process returned to exactly
259,776,512 B with KFD empty. All 13 isolated workspace phases passed.

## 6 Dec — X2 ROCm: device-local fresh-root clear, not selected

Eight fresh Qwen3.5-0.8B requests on F upload **349.5 MiB of zeros** before
prefill: 384 H2Ds, one real completion per root. The byte count comes from the
admitted layout; the SDK confirmed the copy count and direction. The two timed
diagnostic waves spent 33.60/51.94 ms from first submission to last root fence,
including staging; device DMA occupied 7.36/8.82 ms. No clear on cached steps.

A checked full-plane `hipMemsetAsync` on the original actor preserved exact
zeros, exclusive initialization and completion. On the experimental GDN/RMS
arm with this clear, each traced C8 wave had **8 × 48 device fills, no root
H2Ds**. In the two timed waves the separate root-group intervals summed to
5.06/5.36 ms, with 1.95/1.86 ms of fill-kernel busy time. Only five/six roots
completed before the first model kernel. The first-to-last root interval now
includes model execution and is not comparable to F's unsplit prelude.

**Keep the actor primitive dormant.** In an ordinary F/with-fill/with-fill/F
comparison, all 540 timed responses matched. All 30 timed C8 waves split in
the experimental arm; none did in its two controls. C8 47+16 median throughput
fell **229.07 → 122.84 tok/s**, pooled **228.61 → 111.33** across all windows;
TTFT **132.46 → 200.52 ms**, delivered ITL **28.22 → 60.43 ms**. The long waves
split 4+2+2 or 4+2+1+1. C1 47+16 improved **48.16 → 51.33 tok/s**. These are
whole-arm results, not standalone memset timings or a proof of split cause.
No serving selector, intentional queue delay or assumption that restored
frontier-zero priors contain positive zero.

## 6 Dec — X2 ROCm: paired BF16 projections, not selected

**Keep `de32a7fe` for serving.** On original Qwen3.5-0.8B/gfx1151, one
stock rocBLAS pointer-array GEMM can compute two equal-shape siblings exactly.
It did not produce a reliable gain over separate GEMMs on their shared input.

A separate vendor-log/GPU-trace comparison measured **187 → 139** BF16 dispatches
per full C8 prefill and cached forward: 91 ordinary plus 48 pairs (18 GDN B/A,
6 attention K/V, 24 gate/up). Both ordinary dispatches matched the batched
kernel's tile family and XY grid, with Z=2. The compact planner count fell
2,759 → 2,663 prefill and 1,184 → 1,088 cached. Neither count measures latency.

Four ordinary loads, control/pair/pair/control, same 47-token input, context
1,024 and 24 GiB. All **540 timed responses** matched; ten timed waves per arm
and cell, including every split. TTFT is median wave p95; client ITL and
provider commit intervals are separate within-wave medians. No new vLLM run.

| Offered | TTFT ms, control → pair | Median output tok/s | Client ITL ms | Provider commit ms |
| --- | ---: | ---: | ---: | ---: |
| C8 47+1 | 134.12 → 131.83 | 57.87 → 59.00 | — | — |
| C8 47+3 | 132.01 → 131.75 | 125.57 → 126.21 | 27.81 → 27.40 | 28.30 → 28.03 |
| C8 47+16 | 132.04 → 131.06 | **229.73 → 231.07** | 28.10 → 27.98 | 28.11 → 28.02 |
| C1 47+1 | 41.94 → 42.26 | 22.71 → 22.49 | — | — |
| C1 47+3 | 42.94 → 41.43 | 36.03 → 36.43 | 19.05 → 19.03 | 19.12 → 19.08 |
| C1 47+16 | 44.14 → 42.04 | 48.04 → 48.37 | 19.10 → 19.02 | 19.12 → 19.01 |

At C8 47+16 the median gained **0.58%**, but two paired waves split 4+2+1+1
(91.78 and 91.25 tok/s); all ten control waves stayed at width eight. The same
1,280 output tokens took 5.576 vs 7.227 s summed over offered windows:
**229.56 → 177.11 tok/s**. One control 47+1 wave also split. This measures the
cost of those splits, not their cause or long-run frequency.

Qualification: 30 TN geometries/pitches, both members and canaries exact over
19,293,504 BF16 words. At dense N=8 the warm primitive improved 47.64 → 24.11 µs
per M=16 pair but regressed 70.27 → 73.11 µs at M=3584; those times exclude
table setup and are not serving rates. The candidate's device pack preserved
sticky failures, signed zero and guard words. Four actor-acquired page guards
kept weight, input and output addresses stable through completion or quarantine.
Original state (2,184 digests), full logits (26), greedy ID/max bits (52) and
336 withheld prior domains matched. The 8,466 MiB case retained dense width
eight. Four actor cycles retired with model charge zero; each accepted process
returned to exactly 259,776,512 B with no KFD queues. Sampled ordinary peaks
were 3.521 GB control and 3.529 GB paired, not incremental payload sizes.

Keep the pair and address-lifetime primitives available without a serving
selector. Ordinary preparation does not load the batched symbol. The retained
pack adapter separately passed its exact/sticky X2 test after removing the
selector; the serving numbers above are for the integrated experiment. Next:
batch the private cached GDN update without copying state; check the generated
code and ordinary decode, not just its launch count.

## 6 Dec — X2 ROCm: shared projection input and pitched resident weights

Original BF16 Qwen3.5-0.8B on gfx1151, context 1,024, 24 GiB. The source still
issues 187 separate weight GEMMs. `ef3378af` packs a sibling group's input once
and widens each compact result directly into its own output columns. C8 compact
commands: **2,969 → 2,759** for prefill, **1,394 → 1,184** per cached step.
No BF16 reduction or state ownership change.

The vLLM gfx11 cache-aliasing idea applies to physical weight rows without
concatenating matrices. In the inspected stock rocBLAS 7.2.4 TN path the
solution and K stagger depend on unchanged geometry, not the eligible `lda`.
162 projection-only weights receive 128 extra bytes per row (**48,046,080 B**
total); logical weights, K, output stride and the tied embedding are unchanged.
Cold admission checks the actual loaded GEMM provider, complete bindings,
transfer bounds, roots, both greedy packets per session and cohort scratch.
An unqualified provider, an override or insufficient capacity keeps dense rows.

Separate five-wave C8 screens: at 47+16 the shared-input candidate delivered
**203.72 tok/s** (one split included); adding row pitch delivered **228.67**.
These screens isolate the candidates, not the final counterbalanced estimate.

Four matched ordinary loads: `d1c0f692` / selected / selected / `d1c0f692`.
One warmup, five timed waves per cell and load. All 540 timed responses matched.
TTFT is median within-wave p95; rates include **all** offered waves.

| Requests | Input + output | TTFT, before → selected (ms) | Output tok/s, before → selected | Prior vLLM tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 47+1 | 152.20 → 132.88 | 50.85 → 58.28 | — |
| 8 | 47+3 | 153.07 → 132.64 | 109.92 → 125.70 | 208.66 |
| 8 | 47+16 | **153.44 → 131.76** | **200.99 → 228.89** | **405.02** |
| 1 | 47+1 | 48.98 → 44.22 | 19.54 → 21.35 | — |
| 1 | 47+3 | 45.72 → 44.16 | 32.54 → 35.39 | 48.05 |
| 1 | 47+16 | 49.15 → 44.32 | 41.70 → 47.98 | 95.59 |

At C8 47+16, throughput improved **13.88%**; the delivered interval fell
**32.06 → 28.27 ms** (provider commits **32.09 → 28.17 ms**). C1 47+16 gained
**15.06%**. Both selected splits are included: 47+16 at 238.39 ms / 90.84 tok/s,
47+3 at 218.88 ms / 68.39 tok/s. No fresh vLLM run; C8 47+16 is **56.5%**
of the prior matched comparator.

Logical source/resident weights remained 1,503,789,056 B. Model admission
increased 4,670,496,160 → 4,718,542,240 B; host upper bound stayed unchanged.
**Observed device high water is not the payload delta:** sampled total VRAM
rose from 3.011 to 3.521 GB (~486 MiB). One extra allocator page is consistent
with this difference: the 485 MiB tied weight yields a 486 MiB growth size,
and the pitched arena weights no longer fit in three such pages. Page events
were not traced. Ready time was 16.46/16.62 s before, 16.78/16.86 s selected.
Each load returned to exactly 259,776,512 B, KFD empty, GPU idle, workers
joined and listener closed. At 8,466 MiB the selected binary
kept the dense layout, unchanged cold inventory and width eight through both
cached steps. Admission left only 2,417,760 B spare there.

Final original-model capture matched **2,184 state-domain digests, 26 full
248,320-word logit digests and 52 greedy ID/max-bit pairs**, including C1,
distinct C8, 47→48 and split 7+40. Withholding that append preserved all
336 prior domains. The original rocBLAS actor passed four lifecycle cycles.
The tight layout was physically exercised; no separate override-path serving
run or new larger-model qualification is claimed.

The [subsequent pair experiment](#6-dec--x2-rocm-paired-bf16-projections-not-selected)
kept this serving path. Unequal-M pairs and packed private recurrence remain open.

## 6 Dec — X2 ROCm: compact full attention and GDN prefill, original 0.8B

Original BF16 Qwen3.5-0.8B, context 1,024, 24 GiB. Four ordinary server loads:
`cbb905ac` / selected / selected / `cbb905ac`. One warmup and five timed waves
per cell per load. Prior vLLM `0.33.0+rocm72` timings were not rerun.

| Requests | Input + output | Median wave p95 TTFT, before → selected (ms) | Output tok/s, before → selected | Prior vLLM tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 47+1 | 176.25 → 154.36 | 44.39 → 50.56 | — |
| 8 | 47+3 | 176.03 → 152.56 | 98.81 → 109.20 | 208.66 |
| 8 | 47+16 | 175.93 → 153.18 | 189.24 → 200.54 | 405.02 |
| 1 | 47+1 | 50.83 → 48.56 | 18.79 → 19.63 | — |
| 1 | 47+3 | 51.02 → 48.67 | 30.72 → 31.31 | 48.05 |
| 1 | 47+16 | 50.96 → 48.77 | 41.39 → 41.72 | 95.59 |

At eight requests, 47+16 improved **5.97%**. Median delivered token interval
was **33.05 → 32.06 ms** (provider commits **33.08 → 32.09 ms**). At one request,
47+16 improved only **0.8%**. All 540 timed responses matched; the one split
C8 47+3 wave is included (254.79 ms TTFT / 59.40 tok/s).

The paired control trace located **47.20 vs 10.68 ms** in GDN and **20.74 vs
3.11 ms** in attention for eight 47-token prompts (native width eight; vLLM
split 1+7). These are kernel times, not TTFT. Native V2 now checks all QK dots,
then fuses ordered softmax and the full PV contraction with BF16 probabilities.
One reusable score plane replaces four planes and row temporaries. Conv4 reuses
weights and overlapping taps across adjacent frames. Private GDN producers write
two independent RHSs directly into their solve destinations; the prior products,
original rocBLAS copybacks and finite checks remain. Compact C8 planner commands:
**4,601 → 2,969** prefill, **1,682 → 1,394** cached.

Full-vocabulary logits, all state domains and greedy max bits matched the prior
path at C1 and distinct C8, including continuation, split 7+40 and withheld
append. Conv4 and compact-attention device differentials passed. An earlier
smoke ended 618,496 VRAM bytes below its initial idle reading and was excluded.
In the matched runs, control first, every load joined, closed its listener and
returned exactly to 259,776,512 bytes, with no KFD owner and the GPU idle.

**Next:** 187 weight projections vs vLLM’s 115; native still uses private
recurrent updates. vLLM’s 128-byte weight-row padding matched 4,128,768 BF16
output words in a two-shape screen. Warm prefill GEMM improved at M3584 N376
K1024; N8 was inconclusive. Neither padded weights nor a new GEMM is selected
without a qualified load and an ordinary serving win.

## 6 Dec — X2 ROCm: batched triangular factors and cached GDN, original 0.8B

Four unprofiled ordinary server loads on gfx1151, `d03afce1` / selected /
selected / `d03afce1`. Original BF16 source, context 1,024, 24 GiB. One warmup
and five timed waves per workload per load. Medians use every offered wave;
TTFT is the within-wave p95. The pinned vLLM 0.33.0+rocm72 results below are
from the previous matched inputs and settings, not rerun in this comparison.

| Requests | Input + output | TTFT, before → selected (ms) | Output tok/s, before → selected | vLLM output tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 47+1 | 194.85 → 175.65 | 40.12 → 44.29 | — |
| 8 | 47+3 | 193.67 → 175.78 | 85.92 → 98.35 | 208.66 |
| 8 | 47+16 | **192.82 → 175.58** | **154.86 → 189.53** | 405.02 |
| 1 | 47+1 | 53.16 → 51.34 | 17.97 → 18.69 | — |
| 1 | 47+3 | 49.92 → 51.18 | 31.07 → 30.66 | 48.05 |
| 1 | 47+16 | 53.29 → 50.11 | 41.10 → 41.40 | 95.59 |

C8 47+16 improved **22.4%**, with median delivered token interval **41.94 →
33.07 ms** (prior vLLM **15.51 ms**). All ten waves per arm ran at full width
for all sixteen forwards. Three shorter C8 waves split and are included. C1
47+3 was **1.3% slower** in this comparison; C1 47+16 delivered interval was
essentially unchanged (22.19 → 22.17 ms). IDs, text hashes, usage and finish
reasons matched on all 540 timed native responses.

A clean kernel trace on `d03afce1` separated two costs. In C8 47+1 prefill,
rocBLAS 7.2.4 finished the packed triangular factors by issuing two independent
32×32 SGEMMs per head: 4,608 launches in 18 regions, spanning 24.35 ms (10.79 ms
in kernels). The new provider uses the same diagonal inversions and batches the
two off-diagonal products; neither TRSM-EX solve changes. In 15 populated C8
steps the GDN region occupied a median 15.53 ms per step, of which the private
recurrent tiles used just 3.30 ms on average. The new path batches coefficients,
sigmoid, decay, Q/K normalization, RMS and gating around those unchanged tiles.
Sigmoid's scalar tail still starts at each request's own boundary. This uses
existing scratch; it does not gather, share or transpose recurrent roots.

In the factor-only serving screen, C8 47+1 TTFT went **193.94 → 177.37 ms**
and 47+3 throughput **85.17 → 91.29 output tok/s**. The physical operator
matched on **35,389,440 FP32 words**, including the full factor padding and
both original RHS results, at 16/32/48 heads and widths 1/2/4/8. Grouped
sigmoid and decay separately matched private calls at all nine combinations
of 16/32/48 heads and widths 2/4/8, including sticky failure status.

A fresh capture of the combined path matched the accepted reference on 26
full-vocabulary logit digests, 2,184 state-domain digests and 52 token/max-bit
pairs across C1 and distinct C8 lanes, cached continuation and split 7+40.
Withholding the append preserved 336 prior domains. C8 still has 187 projection
GEMMs per forward. Compact cached dispatches fell **2,816 → 1,682**; compact
prefill stayed at 4,601 planner commands (the factor change is inside rocBLAS).
All ordinary servers joined, sockets closed and X2 returned to idle with no KFD
owners and 260,395,008 bytes VRAM.

**Remaining cost:** the 187 BF16 projection GEMMs used **17.88 ms** per C8
cached step in the control trace (15.08 ms body, 2.80 ms vocabulary head).
Adjacent pack, widen and column placement together used 0.73 ms. A separate
physical screen of hipBLASLt's stock 128×48 tile (solution 4372) at M=3584,
N=8, K=1024 failed exact output: 47/28,672 words differed on finite fractional
inputs and 13,824/28,672 on K-order cancellation. It was also slower on warm
reused operands. No provider change selected. These are control localization
and one rejected operator, not a timing breakdown of the selected server.

## 5 Dec — X2 ROCm: prefill and cached decode, original Qwen3.5-0.8B

Original BF16 model on gfx1151, context 1,024, 24 GiB native budget. Four
fresh ordinary servers, `a8d12235` / selected / selected / `a8d12235`; one
warmup and five timed waves per cell per load. TTFT is the median wave p95.
Output tok/s is the median per-wave rate, including split waves.
Pinned vLLM `0.33.0+rocm72` ran separately with the same inputs and five timed
waves per cell, prefix caching off, eight sequences and 25% of 96 GiB.

| Offered requests | Input + output | TTFT, before → selected (ms) | Output tok/s, before → selected | vLLM TTFT (ms) / output tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 47+1 | 58.30 → 53.00 | 16.47 → 18.06 | — |
| 1 | 47+3 | 57.11 → 53.28 | 27.81 → 29.87 | 44.42 / 48.05 |
| 1 | 47+16 | 59.18 → 52.30 | 37.71 → 41.23 | 44.58 / 95.59 |
| 8 | 47+1 | 238.69 → 194.86 | 32.93 → 40.06 | — |
| 8 | 47+3 | **238.10 → 191.70** | **67.72 → 86.11** | 84.40 / 208.66 |
| 8 | 47+16 | **237.22 → 192.70** | **116.36 → 154.96** | 83.44 / 405.02 |

At C8 47+16 the median client token interval fell **57.10 → 42.01 ms**; vLLM
measured **15.51 ms**. All 540 timed native responses matched. Two control
47+16 waves and one selected 47+1 wave split; none were dropped. At actual
width eight the compact prefill and cached step still cost 4,601 and 2,816
planner commands respectively. The gain did not require fewer launches.

Three changes account for the result. First, resolve each physical range once
per alias check, then sort the ranges rather than looking up every pair.
Second, use native FP32 for normal cached GDN products and sums without contracting the two
operations; retain the exact fallback at numerical boundaries. Third, prepare
SiLU once for the finite BF16 input domain, keeping FP32 results so Conv4,
FFN and GDN each round at their original boundary. The 256 KiB lookup is
optional; weights, roots and cohort capacity take precedence. In separate
single-load C8 47+16 screens the successive throughputs were **116.64 →
134.17 → 143.21 → 155.01 tok/s**; do not pool them with the table.

The lookup matched the original HIP arithmetic on all **65,280 finite BF16
encodings**. The selected build matched the control on 26 full-vocabulary
logit digests, 2,184 state-domain digests and 52 token/max-bit pairs, including
distinct C8 lanes, cached continuation and split 7+40. Dropping the unpublished
append left all 336 prior domains unchanged. At 8,466 MiB the private route
kept width eight and the original 7,337 prefill dispatches. This is 0.8B native
equivalence, not cross-provider bit parity or a 2B/27B speed claim.

A final cold-only guard leaves headroom for the original host load after charging
the optional 768 KiB, including other models' live reservations. In a separate
24 GiB run, the guarded release retained the same table-enabled inventory and
measured **85.63 tok/s** at C8 47+3 and **154.32 tok/s**, **193.38 ms** TTFT,
**42.02 ms** delivered interval at C8 47+16. All five timed waves per C8 cell
ran at width eight. The counterbalanced table, state comparisons and tight run
above preceded that guard; the kernel and table bytes did not change. Servers
joined, listeners closed and X2 returned to idle with 260,395,008 bytes VRAM.

## 5 Dec — X2 ROCm: cross-request GDN prefill, original Qwen3.5-0.8B

`ff44be23` vs. one prefill chunk per GDN layer across independent requests.
Same 47-token prompt, context 1,024, 24 GiB and original BF16 source. Four
fresh ordinary servers, control/packed/packed/control; one warmup and five
timed waves per cell and load. Medians include every offered wave; TTFT is
the wave's p95. The final allocation check is measured separately below.

| Concurrency | Outputs/request | TTFT, control → packed (ms) | Output tok/s, control → packed |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 57.03 → 57.92 | 16.76 → 16.60 |
| 1 | 3 | 58.89 → 58.22 | 27.30 → 27.64 |
| 8 | 1 | 250.11 → 239.46 | 31.49 → 32.75 |
| 8 | 3 | **248.04 → 238.86** | **65.79 → 67.67** |

All 360 timed responses matched; two packed 47+3 waves split and are included.
Compact C8 prefill fell from 7,337 to 4,601 planner commands; cached decode
stayed at 2,816. The reduction bought about **9 ms**, not parity: pinned vLLM
`0.33.0+rocm72` previously served the same C8 47+3 at **82.15 ms / 208.83
output tok/s**. Both instrumented servers exited nonzero under rocprof; their
traces are localization only. Across 18 GDN regions the device work fell from
66.30 to 57.16 ms, and inter-kernel gaps inside those regions from 38.70 to
23.11 ms. In packed prefill, the 187 BF16 projections still took 35.56 ms and
the 144 private Conv4 kernels 24.01 ms.

C1 and distinct C8 requests matched all 26 full-vocabulary logit digests,
2,184 state-domain digests and 52 token/max-bit pairs at 47/48 and on split
7+40 prefill. Withholding the append left all 336 prior domains unchanged.
The four vendor GEMM shapes, factor panels and both FP32 solves matched
per-lane calls at widths 2/4/8 and 16/32/48 heads (82,575,360 FP32 words);
no larger-model speed claim.

The selected build also confirms the optional arena's allocation with the
HIP actor before submitting work. One separate fresh load, five waves per
cell: C8 47+1 **240.48 ms / 32.79 tok/s**, C8 47+3 **236.23 ms / 67.94
tok/s**, C1 47+3 **58.85 ms / 27.41 tok/s**. At an 8,466 MiB total budget
all five C8 47+1 waves retained width eight and used the 7,337-command private
route. No physical OOM was induced. The selected build matched 40/40 timed
simultaneous 46/47+3 requests. Before the allocation check, the same math
also passed 40/40 staggered requests and the full-state comparison. All
ordinary servers retired,
listeners closed, X2 idle with no KFD owners and 260,395,008 bytes VRAM.

## 5 Dec — X2 ROCm: GDN prefill, original Qwen3.5-0.8B

A = `8d363d3a`; B = factor each private triangular matrix once, solve its two
original RHSs separately. Same ROCm 7.2.4, gfx1151, original weights, 47 input
tokens, context 1,024 and 24 GiB budget. Four fresh ordinary servers (A/B/B/A),
one warmup and five timed waves per cell and load. Pooled medians; TTFT is the
wave's p95 time to first token. C8 is **offered concurrency**, not forced width.

| Concurrent requests | Output tokens/request | TTFT, A → B (ms) | Output tok/s, A → B |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 61.56 → 58.53 | 15.69 → 16.58 |
| 1 | 3 | 61.71 → 59.02 | 26.81 → 27.31 |
| 8 | 1 | 284.82 → 265.11 | 27.62 → 29.72 |
| 8 | 3 | **281.22 → 263.44** | **60.42 → 63.12** |

All 360 timed native responses matched IDs, text hash, usage and finish reason.
One A 47+1 wave and one B 47+3 wave split into smaller cohorts; both are
included. Earlier pilots that required width eight stopped on valid split
cohorts and are not pooled here. At actual C8, compact prefill counts one
extra *planner* command per private chunk (7,193 → 7,337); the subsequent
cached step remains 2,816. At the *device* level a two-RHS operator probe
needed 44 vs. 80 launches including fills. Identity-factor substitution changed
the result; the real factor matched ordinary TRSM on 7,864,320 FP32 words.

C adds one 32-lane workgroup per row/head for chunk Q/K normalization. A
separate **B/C/C/B** used the cold rocBLAS build check in both arms and the
same sampling policy. Select C: both changes improved C8 independently.

| Concurrent requests | Output tokens/request | TTFT, guarded B → C (ms) | Output tok/s, guarded B → C |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 61.45 → 57.49 | 15.57 → 16.71 |
| 1 | 3 | 60.88 → 59.18 | 26.85 → 27.25 |
| 8 | 1 | 264.19 → 252.02 | 29.78 → 31.21 |
| 8 | 3 | **263.08 → 250.86** | **63.09 → 65.18** |

All 360 timed responses matched in this comparison too. At C8 47+1, nine of
ten waves per arm ran entirely at width eight (subset TTFT 263.69 → 251.70
ms); all twenty 47+3 waves did. Do not pool the two experiments. A/B/C matched
2,184 per-domain state digests, 26 full-vocabulary logit digests (248,320 words
each) and 52 greedy ID/max-bit pairs across C1 and distinct C8 lanes at
frontiers 47/48 and split 7+40. The prepared but unpublished C8 append left
all 336 prior domains unchanged before retry. The focused normalization
comparison covered ordered folds, nonfinites, padding and sticky status at
16/32/48 heads. The actor lifecycle test also rejected a short RHS view without
losing either earlier result. No new scratch, decode change or 2B/27B
throughput claim.

Fresh 47+3, selected C then pinned vLLM (`0.33.0+rocm72`), same settings and
five timed waves each: native/vLLM **27.51/47.39** output tok/s at C1 and
**65.53/208.83** at C8. C8 TTFT was **249.49/82.15 ms**. This was sequential,
not provider ABBA; outputs matched. Servers exited zero, sockets closed and X2
returned to 0% busy, no KFD owners, 260,395,008 bytes VRAM.

## 5 Dec — X2 ROCm: first-token latency, original Qwen3.5-0.8B

Native gfx1151 V2, control `a1d50cf8` vs. batched rotary and time-parallel
Conv4 prefill. Same 47-token prompt, context 1,024, 24 GiB configured budget,
auto cohort width 8. Four fresh servers in control/candidate/candidate/control
order; one warmup and five timed waves per cell per server. Medians over ten
timed waves per arm; TTFT is the wave's p95 client time to first token.

| Concurrency | Output tokens/request | TTFT, control → selected (ms) | Output tok/s, control → selected |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 69.14 → 61.14 | 14.01 → 15.74 |
| 1 | 3 | 69.35 → 61.84 | 24.97 → 26.48 |
| 8 | 1 | 331.18 → 283.56 | 23.85 → 27.71 |
| 8 | 3 | **329.67 → 282.29** | **53.86 → 60.23** |

The C8 47+3 TTFT ranges were 326.81–331.05 ms vs. 280.42–285.22 ms. A
separate rotary-only run followed by the combined run measured 299.91 vs.
281.47 ms, at the same dispatch count. All 540 timed native requests across
six server loads matched IDs, output-text hash, usage and finish reason. One
actual eight-row prefill fell from 20,585 to 7,193 counted dispatches; all 187
shared matrix projections and the following cached step (2,816 dispatches)
were unchanged. Both paths matched all 248,320 logits, the compact greedy
result, and all 42 state domains per lane after prefill and one cached step
at C1/C8. Eight distinct lanes also matched on a split 7+40 prefill, so the
second chunk exercised populated histories and rotary positions starting at 7.
No change in admission or scratch size. No 2B/27B performance claim.

Fresh pinned vLLM comparison, same 47+3 workload, selected native then vLLM
(`0.33.0+rocm72`), five timed waves per cell: **27.28 vs. 46.40** output tok/s
at C1, **60.29 vs. 215.31** at C8. C8 p95 TTFT was **281.47 vs. 79.77 ms**.
Outputs matched; this was sequential, not a counterbalanced provider comparison.
All seven servers exited zero, listeners closed, no KFD owners, and VRAM
returned to the original 260,395,008 bytes.

## 5 Dec — X2 ROCm: cached recurrent update, original Qwen3.5-0.8B

Same gfx1151, original BF16 source, native V2, 47-token prompt, context 1,024,
24 GiB requested device budget and eight available sessions. Each server used
one warmup and three timed waves per cell. Control/tile/tile/control order;
pooled median output tokens/s over six timed waves per arm:

| Concurrent requests | Output tokens/request | Five-stage control | Closed tile | Change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 24.51 | 25.04 | +2.2% |
| 8 | 3 | 51.64 | 53.70 | +4.0% |
| 1 | 16 | 35.40 | 36.99 | +4.5% |
| 8 | 16 | 96.40 | 107.95 | +12.0% |

All 216 timed requests matched IDs, output-text hash, usage and length finish.
The C8 waves had actual eight-row execution. Each cached token used 72 fewer
dispatches per request (four per GDN layer); scratch admission was unchanged.
At C8 47+16 the measured ranges were 95.84–96.57 vs 107.78–108.22 tok/s.
This A/B isolates the native decode change; it does not time other models.

The selected path retains the scalar implementation outside native gfx1151 V2.
Against the control, all 248,320 logit words and 42 state domains per lane had
matching digests after cached decode at C1 and eight distinct C8 lanes. Restored
checkpoint continuation matched at frontier 8. The 48-value-head differential
qualified the operator, not the full 27B model.

Fresh comparison, final selector then pinned vLLM `0.33.0+rocm72`, same 47+3
workload, one warmup and three timed waves per cell: native/vLLM **24.94/46.79**
output tok/s at C1 and **54.07/206.57** at C8. Median time to first token for
the slowest request in each C8 wave was **327/84 ms**. Both served identical
output; vLLM remains faster. Not a counterbalanced provider comparison. All
accepted servers exited zero with listeners closed, no KFD owners, GPU idle
and VRAM back at the initial 260,395,008 bytes.

## 4 Dec — L5 CUDA, 1,022-token prefill at C1

On the original 0.8B populated CPU-reference prompt, built-in CUDA and vLLM
both returned `580, 324, 264`, identical text, 1,022+3 usage and length finish
on every request. The resident logits/state comparison is recorded at `558f399d`.

| Warmed client median (ms) | First token | Complete response |
| --- | ---: | ---: |
| ZeroGravity built-in (`d33ac407`) | 291.91 | 321.75 |
| vLLM 0.33.0 | 81.94 | 92.96 |

Same SM86, original BF16 snapshot, greedy HTTP completions, one active request,
context 2,048. Native/vLLM/vLLM/native order; two warmups then five timed
requests per process. Native reported zero cached input tokens; vLLM prefix
caching was disabled. About 210 ms of the 229 ms median response gap occurs
before the first token: profile long prefill before tuning decode for this case.
These are client latencies, not kernel times or a general throughput ratio.

Only the complete series contributes: an earlier vLLM process failed in
PyTorch clock initialization before readiness. All four final servers exited 0;
vLLM force-stopped its engine child and warned about a semaphore on each exit.
GPU returned to 41 MiB with no compute process.

### Warp loads for 32-row projection tiles

Two warmed 1,022+1 traces on the same built-in path each recorded 10,249
kernels in a 296–298 ms span (258 ms executing, no dropped records). Ordered,
segmented and interleaved wide BF16 GEMMs took 143 ms combined; causal
attention took 54 ms. The 64-token chunks use 32-row projection tiles, not
the 64-row tile previously optimized for packed cohorts.

Using warp matrix loads on those 32-row tiles kept the same reduction order.
On the 1,022+3 workload above, each uninstrumented pair favored the change:
299.91 → 296.41 ms and 300.76 → 296.65 ms (control → candidate, order reversed).
Pooled first-token latency fell **300.55 → 296.53 ms (1.3%)**; completion fell
331.79 → 327.57 ms. A fresh candidate/vLLM comparison measured **298.64 vs
82.10 ms** to first token and **330.07 vs 93.35 ms** to completion. Workspace
compilation ran on separate cores of the same host. All 56 responses across
both comparisons matched IDs, text, usage and finish. Every listener closed
and process exited 0; vLLM force-stopped its engine child and warned about a
semaphore on each exit. No general throughput or parity claim.

## 3 Dec — L5 CUDA, original Qwen3.5-0.8B, C1

Builtin ZeroGravity (`6dcc5462`) delivered **49.81 output tok/s** on the RTX
3060 versus **62.53** for vLLM 0.33.0 (79.7%). Median of three warmed
waves of eight sequential HTTP completions per provider, same BF16 snapshot,
greedy 47-token prompt and 3-token output, context 512. All 48 timed responses
matched IDs `[248068, 198, 90700]`, text, usage and finish reason; no prefix
hits. No optional ZeroGravity attention provider was selected.

One process per provider, vLLM first; no order balancing. Both allowed eight
active sequences; ZeroGravity's automatic provider cap was 4.50 GiB, vLLM's
80% target was 4.54 GiB. Both endpoints closed and the GPU returned to 41 MiB
with no compute process. ZeroGravity joined its workers; vLLM exited 0 after
force-stopping its engine child. This is short-request throughput, not kernel
timing, a concurrency sweep or a comparison with the musl Vulkan GGUF route.

### Longer decode: 47 prompt tokens + 16 output tokens

Same binaries, source, prompt and C1 settings as above. The built-in CUDA
server ran first this time. All 48 timed completions matched every token ID,
text, 47/16 usage and length finish; no prefix hits.

| Provider | Output tok/s | First token (ms) | Inter-token interval (ms) |
| --- | ---: | ---: | ---: |
| ZeroGravity built-in | 68.62 | 31.28 | 13.37 |
| vLLM 0.33.0 | 123.18 | 39.71 | 5.92 |

Throughput is the median of three warmed waves of eight sequential requests.
Client timing medians cover 24 first-token arrivals and 360 individual
token intervals per provider. Built-in delivered the first token sooner,
but reached **55.7% of vLLM throughput** over the longer completion. Profile
steady-state decode before changing kernels; these timings do not isolate
GPU work. One process per provider, not order-balanced. Both endpoints
retired and the GPU returned to 41 MiB with no compute process.

### Where built-in CUDA spends a decode step

CUPTI activity trace, same binary, model and C1 settings. Two warmed
47+16 requests shared the 631-kernel prefill prefix of the 47+1 controls.
Each of the 30 additional decode steps launched 427 kernels on one stream:
**7.87 ms of kernel execution** in a mean **12.40 ms** first-to-last kernel
span. No dropped records. Exact tokens, usage and finish; joined shutdown
and return to 41 MiB idle. This trace is not a new throughput comparison.

| Decode work | Launches/step | Mean GPU ms/step |
| --- | ---: | ---: |
| Lane-strided BF16 projections (including 1.55 ms vocabulary head) | 49 | 3.85 |
| Segmented narrow BF16 projections | 48 | 2.58 |
| Causal attention | 6 | 0.31 |
| Other kernels | 324 | 1.13 |

The two projection families account for **81.7% of kernel time**; host/device
copies account for just 0.003 ms per additional step. The driver also handled
427 `cuFuncSetAttribute` calls per additional step (0.74 ms of host API time).
Host and GPU intervals overlap: neither a speedup nor the cause of the
vLLM gap follows from these timings alone.

### Configure CUDA shared memory once per loaded function

The first successful launch setup now retains the function's dynamic shared
memory allowance. On the same GPU, CUPTI saw **427 → 0** attribute calls per
warmed decode step, with identical kernel names, grids and order and no
dropped records. The original 0.8B reference matched all 248,320 logits and
all 42 state domains at frontiers 47–50 with autoregressive feedback and
joined shutdown. The kernels themselves are unchanged.

After the workspace gate, two opposite-order pairs (C1, 47+16) delivered
**69.01 → 69.23 output tok/s** and **13.26 → 13.18 ms** median inter-token
interval, prior release → changed release. Six timed waves / 48 requests per
binary, exact IDs, text, usage and finish; all four processes retired. Both
ran on CPUs 0–7 with normal GPU clocks. A separate run during compilation
went the other way (60.84 → 59.74 tok/s). This removes redundant driver work,
not a demonstrated end-to-end speedup.

Fresh matched 47+16 run on those same cores, changed built-in first and
vLLM 0.33.0 second: **69.16 vs 126.67 output tok/s (54.6%)**. Across 24
warmed requests per server, median first token was 31.23 vs 37.34 ms and
median inter-token interval 13.20 vs 5.98 ms. All IDs, text, usage and
finish reasons matched; no prefix hits. Both endpoints closed, both parent
processes exited 0 and the GPU returned to 41 MiB. vLLM force-stopped its
engine child and its resource tracker warned about a semaphore at exit.

### Single-row segmented projections: keep K32

On the same 0.8B C1 workload, K64 cut traced time for the 48 segmented
projections from **2.62 to 1.74 ms per decode step**. Both inner lengths
(2,048 and 3,584) benefited; the other launches and the prefill were
unchanged. K64 matched all 248,320 logits and all 42 state domains at
frontiers 47–50.

That kernel improvement did not translate into a useful serving gain.
Two opposite-order 47+16 pairs delivered **68.17 → 68.36 output tok/s**
(K32 → K64), with median inter-token intervals of **13.39 → 13.38 ms**.
All 96 timed responses matched IDs, text, usage and finish; all four
servers exited and released the GPU. An earlier pair during compilation
favored K32 (64.55 vs 57.51 tok/s). No new vLLM run. Keep K32 for one
row and retain K64 for its existing eight-row use.

### Host submission: keep the 32-task queue

Five gaps in each traced K32 decode step accounted for 2.82 ms of GPU
idle time before the host entered the next kernel launch. All five fell
on boundaries of the 32-task device queue. Reducing the batch size to
eight in a diagnostic build made first-token delivery faster, but
**reduced throughput in both run orders** on the same C1 47+16 workload:

| Tasks per batch | Output tok/s | First token (ms) | Inter-token interval (ms) |
| --- | ---: | ---: | ---: |
| 32 (production) | 68.13 | 31.45 | 13.39 |
| 8 | 65.79 | 29.98 | 14.12 |

All 96 timed responses matched; all four servers retired. Separate
traces showed identical kernels, grids and order, with 7.97 vs 7.92 ms
of kernel execution per decode step. **Time between kernels increased
from 3.90 to 5.63 ms.** Keep the shared queue unchanged; this was not a
model batch-size change or a new vLLM comparison.

### Prepare the GDN schedule once per forward call

On the 0.8B single-request path, the 18 GDN layers used to build the
same workspace layout and schedule twice each: once for convolution,
once for recurrence. CUDA forward now uses the cold workspace layout
and prepares one schedule per invocation. Each layer still binds its own
parameters, buffers and prior/candidate state. No cross-request cache
or kernel change.

The built-in path matched all 248,320 logits and all 42 committed state
domains at frontiers 47–50, feeding each greedy token back into decode.
Streamed cancellation during a page upload preserved the root; retry and
shutdown succeeded. The full isolated workspace gate passed.

Two opposite-order C1 comparisons (47+16, after the workspace gate) improved in
both orders. Across six timed waves per binary:

| Built-in CUDA | Output tok/s | First token (ms) | Inter-token interval (ms) |
| --- | ---: | ---: | ---: |
| Rebuild per operator | 67.26 | 31.89 | 13.61 |
| Reuse per invocation | 93.81 | 24.43 | 9.71 |

That is **39.5% higher measured throughput** on this workload. An unrelated
Rust build overlapped part of the comparison, most heavily during the
second baseline. The baseline medians were 69.28 and 64.43 tok/s; both
changed runs exceeded 93. All 96 timed completions matched IDs, text,
usage and finish; all four servers retired. No change to the 32-task queue or K32 projection selector.

Fresh matched run: **94.90 vs 125.70 output tok/s** for built-in CUDA and
vLLM 0.33.0 (**75.5%**). Built-in still delivered the first token sooner
(24.42 vs 38.59 ms), but its median inter-token interval was longer
(9.58 vs 5.93 ms). Same outputs for all 48 timed requests, no prefix
hits. Both endpoints closed and released the GPU; vLLM force-stopped its
engine child on exit.

The warmed trace retained the same 427 kernels, grids and launch order
per decode step. Mean time **between** kernels fell from 3.90 to 0.44 ms;
kernels occupied 8.27 ms of the new 8.71 ms span.

### Single-row K64 after GDN schedule reuse

K64 now wins in serving. On the same RTX 3060, Qwen3.5-0.8B C1 47+16
workload, K32 → K64 improved median throughput **93.17 → 101.40 output
tok/s (+8.8%)** and inter-token interval **9.77 → 8.80 ms**. First token
was essentially unchanged (24.62 → 24.66 ms). K64 won in both run orders;
an unrelated Rust build was active. All 96 timed completions matched IDs,
text, usage and finish; all four servers retired.

Select the existing K64 kernel for one-row rounded-segment projections
with whole 64-term tiles (`inner >= 128`) and segment lengths divisible
by 64. Prepare its entry at load even without an eight-row cohort. K32
remains the fallback; eight-row selection and arithmetic are unchanged.
Full logits and all 42 state domains matched the original references at
frontiers 47–50 for 0.8B and across all 48 captured calls for 2B.

Fresh 0.8B matched run: **99.05 vs 124.65 output tok/s** for built-in
and vLLM 0.33.0 (**79.5%**). Median first token was 24.94 vs 39.09 ms;
inter-token interval was 9.02 vs 5.97 ms. All 48 timed completions matched
without prefix hits. Both endpoints closed and released the GPU; vLLM
force-stopped its engine child and reported a semaphore warning on exit.

### Qwen3.5-2B: matched C1; concurrent correctness takes priority

On `8e1f92c7`, the same RTX 3060 and 47+16 C1 workload delivered **53.77
vs 64.05 output tok/s** (built-in vs vLLM 0.33.0, **83.9%**). Median
client first token was 41.69 vs 40.65 ms; median token interval 16.95 vs
13.71 ms. All 48 timed completions matched IDs, text, usage and finish;
no prefix hits. vLLM ran first. Both servers exited 0 and released the GPU;
vLLM force-stopped its engine child and warned about a semaphore at exit.

All 3,762,552,832 text-weight bytes were resident. Built-in had a 5.00 GiB
physical limit (4.50 GiB for the model). At 80%, the first vLLM startup
reported −0.12 GiB available for KV and did not serve; the successful run
used 88% (4.99 GiB). A separate warmed CUPTI trace measured 427 kernels
and 15.54 ms of kernel execution per additional decode step. Lane-strided
projections accounted for 8.13 ms, segmented K64 for 2.63 ms and ordered
narrow for 2.55 ms. This is device time, not a throughput prediction.

**No matched C8 rate on `8e1f92c7`.** vLLM delivered 347.85 tok/s; the built-in server
failed all eight requests in the concurrent warmup. Authenticated errors
identified the cumulative CUDA compiler output limit; shutdown returned
an outstanding-owner error before process exit released the GPU. There
is also a separate numerical failure: with native width limited to four,
all eight finished, but two returned token 220 instead of 248068 first and
diverged thereafter. With native cohorts disabled, all eight matched the
single-request sequence.

### Qwen3.5-2B: matched C8 after the cohort fixes

Two independent fixes restored the 47+16 workload. Compiling just the
selected GEMM arithmetic family let 2B serve eight concurrent requests
and shut down within the original compiler budget; two responses were
still wrong. Counting GDN chunks per sequence rather than across the
packed tensor restored the skipped prefill lanes. The 0.8B four-lane
control also went from two wrong responses to eight exact responses.

| Eight concurrent requests | Output tok/s | First token (ms) | Inter-token interval (ms) |
| --- | ---: | ---: | ---: |
| ZeroGravity CUDA | 195.46 | 199.64 | 29.66 |
| vLLM 0.33.0 | 336.64 | 112.11 | 17.41 |

Built-in reached **58.1%** of vLLM throughput. Same source, prompt and
limits as C1; three warmed waves per server, vLLM first. All 48 timed
completions matched IDs, text, usage and finish with no prefix hits.
Built-in executed 48 eight-row batches during timing, with no failed GPU
quanta. Both endpoints closed, exited 0 and released the GPU; vLLM
force-stopped its engine child. The workspace build overlapped this run.
This establishes HTTP parity for this workload, not full-logit or state
parity for arbitrary concurrent decode.

### Qwen3.5-0.8B: matched C8

On `630ca71c`, the same RTX 3060 and 47+16 workload delivered **270.35 vs
635.75 output tok/s** (built-in vs vLLM 0.33.0, **42.5%**). Median first
token was 143.22 vs 81.57 ms; median inter-token interval 21.68 vs 7.73 ms.
All 48 timed completions matched IDs, text, usage and finish, with no prefix
hits. Built-in completed 48 eight-row batches during timing. One process per
provider, vLLM first; both exited 0 and released the GPU. vLLM force-stopped
its engine child and warned about a semaphore on exit. This is HTTP parity,
not a comparison of every logit or state word.

### C8 after preserving the one-token decode RMS reduction

| RTX 3060, 47+16 | Built-in tok/s | vLLM tok/s | Built-in / vLLM |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B | 266.95 | 624.52 | 42.7% |
| Qwen3.5-2B | 198.87 | 336.96 | 59.0% |

All 96 timed responses matched token IDs, text, usage and finish. Each
built-in run completed 48 eight-row batches during timing with no failed GPU
quanta. Both providers released the GPU after each model. Same settings as
above; vLLM first, three warmed waves per provider, concurrent compilation.
These runs check correctness and the remaining gap, not an RMS speedup.

A separate 2B CUPTI trace compared eight 47+1 requests with eight 47+16
requests in both orders. The short wave's 4,231 prefill kernels matched the
long wave's prefix. Each additional eight-row decode step launched **1,428
kernels**, averaging **24.35 ms of kernel time**. Lane-strided projections
accounted for 9.65 ms (including 3.46 ms for the vocabulary head); 288
recurrent-state import/export kernels accounted for 3.09 ms. No dropped
records; exact responses and joined shutdown. These are device times, not
end-to-end savings.

Fresh session initialization is a distinct first-token cost: each 47+1 wave
copied **202.1 MiB** H2D in 384 copies matching the eight sessions' conv,
recurrent and KV root sizes (32.5 ms on the device). The pooled initializer
uploads host zeroes. A device-side zero fill is worth comparing under the
same initialization event and ownership rules.

### CUDA session root initialization

On the RTX 3060, initializing eligible fresh root planes on the GPU cut
2B C8 median first-token latency by **25%** in both run orders. Eight
47+1 requests went from 194/201 ms to 148/150 ms. On 47+16, throughput
rose **200.60 → 215.56** and **195.98 → 212.42 output tok/s** (+7.5% and
+8.4%); inter-token timing stayed within 1.1%. Three warmed waves per
workload per arm, concurrent compilation. All 192 timed responses matched
IDs, text, usage and finish. All four servers released the GPU.

CUPTI confirmed the mechanism: each 2B 47+1 wave dropped from 646 H2D
copies (202.7 MiB) to 262 (0.57 MiB), with 384 additional device zero
launches. The remaining H2D copies took 0.32 ms; none of the activity
records were dropped. The saving is at session start, not during decode.

Matched 47+16, eight concurrent requests, built-in CUDA vs vLLM 0.33.0:

| Qwen3.5 | Output tok/s | Built-in / vLLM | First token (ms) | Inter-token interval (ms) |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | 323.58 / 643.61 | 50.3% | 81.68 / 79.64 | 20.62 / 7.79 |
| 2B | 209.98 / 332.51 | 63.2% | 155.76 / 116.75 | 29.69 / 17.52 |

2B overlapped compilation. The 0.8B pair was repeated after the workspace
gate: its first, heavily contended pair measured 102.70 / 398.86 tok/s;
built-in repeat waves were 123.23, 324.34 and 323.58. The table uses the
median, not the fastest wave. All 48 timed responses in each pair matched
IDs, text, usage and finish. Both providers exited 0 and released the GPU;
vLLM force-stopped its engine child during teardown.

### CUDA ordered prefill: 64-wide reduction tiles

On 2B, eight 47-token prompts pack to 376 physical rows. Staging 64
rather than 32 reduction terms at a time kept the same ordered K16 MMA
sequence. In the two warmed 47+1 traces, the same 66 projections took
**54.3/55.1 ms** instead of **62.8/66.8 ms** on the RTX 3060. All waves
had eight-row cohorts, no dropped activity records and clean retirement.
These are device times, not request latency.

In the initial unprofiled A/B, median 47+1 first-token latency fell from
**146.7 to 138.9 ms** and **149.5 to 141.0 ms** in opposite run orders.
47+16 throughput was mixed: **217.78 → 222.72** and **219.20 → 216.15**
output tok/s. All 192 timed responses matched IDs, text, usage and finish.
Two candidate waves split into smaller cohorts and took over 1.3 s to first
token; both are included. This supports a prefill gain, not a decode or
long-request throughput claim.

The final binary compiles the wide K64 entries separately, leaving the other
MMA images unchanged. A final candidate-first comparison during compilation
measured **153.9 → 147.7 ms** median first token on 47+1 (−4.0%) and
**211.27 → 212.33 tok/s** on 47+16 (+0.5%). All 96 timed responses matched;
every timed wave used full eight-row cohorts and both servers retired.

Matched 2B C8 47+16 during the workspace build: **150.76 / 329.34 tok/s**
(built-in / vLLM 0.33.0). The native scheduler mixed widths: 16 two-row,
8 four-row and 40 eight-row batches. All 48 timed completions matched IDs,
text, usage and finish. Both servers released the GPU; vLLM force-stopped
its engine child and warned about a semaphore on exit.

### CUDA ordered prefill: warp matrix loads

On 2B C8, loading the staged BF16 fragments with `ldmatrix` rather than
per-lane word loads reduced **47+1 median first-token latency from 142.6 to
140.7 ms and from 144.9 to 139.5 ms** in opposite run orders. An earlier
scalar-only run without compilation measured 137.9 ms. In a candidate
trace, the same 66 wide projections took 53.1/53.3 ms versus the previous
54.3/55.1 ms; both short waves used eight lanes, with no dropped records.
The MMA order, global reads and output rounding are unchanged.

47+16 throughput was 145.66 → 219.13 and 215.17 → 217.23 output tok/s.
Compilation overlapped the pairs, and one long control wave split into
smaller cohorts and took over 3 seconds to first token. All waves are
included. After the gate, a candidate-first repeat with other host work
active again lowered 47+1 latency (153.0 → 147.5 ms), but **47+16 fell
from 185.68 to 158.31 tok/s**. Only the candidate split cohorts in that
pair. Across the three pairs all 288 timed responses matched IDs, text,
usage and finish; all six servers retired. Select matrix loads for wide
ordered K64 prefill, not as a decode or long-request throughput win.

Matched 2B C8 47+16 during compilation: **213.05 vs 337.00 output tok/s**
(built-in vs vLLM 0.33.0, **63.2%**). Median first token was 139.69 vs
111.92 ms. All 48 timed responses matched; native used full eight-row
cohorts throughout timing. Both endpoints closed and the GPU returned to
41 MiB; vLLM force-stopped its engine child and warned about a semaphore.

### Mixed prompts: Qwen3.5-2B CUDA at C8

On `82dbd8b1`, the two servers ran the same eight distinct prompts (2–58
input tokens, eight output tokens each) on the RTX 3060, without prefix
reuse. Process order: native, vLLM 0.33.0, vLLM, native. Each process ran
two full warmup waves, then five timed waves. All timed waves are included.

| Provider | Output tok/s¹ | First token (ms)² | Token interval (ms)² | Exact timed responses³ |
| --- | ---: | ---: | ---: | ---: |
| Built-in CUDA | 205.63 | 113.22 | 28.11 | 78/80 |
| vLLM | 322.76 | 79.14 | 16.74 | 80/80 |

¹ Median of ten wave rates. ² Pooled client medians (80 requests, 560
intervals per provider). ³ IDs, text, usage and finish vs singleton CUDA.
First-wave native TTFT was 1.55 s in both processes, versus 90/93 ms on
vLLM. These are first-use times after readiness with disk caches retained,
not isolated compiler timings.

**Not a parity-qualified speed comparison.** All eight full-width native
timed waves matched. In both split waves the 14-token prompt diverged at
output six. Its per-token widths were `2,8,8,8,8,2,2,2`. A 21-token prompt
with the same width sequence diverged at output eight during warmup. Usage
and finish still matched. All four servers exited 0 and returned the GPU
to 41 MiB with no compute owner.

In a separate longer vLLM run, the 14-token prompt also varied once (at
output three, not six). That run stopped on the mismatch at timed wave 26
and retired cleanly. The reference variation does not explain the native
deviation from its own singleton. Fixed-width controls isolate the native
problem: each of two distinct pairs returned one wrong completion in eight
consecutive two-row steps. A four-row control returned all eight exact in
16 four-row steps. Changing widths is not required to reproduce it.

### After isolating two-row CUDA decode state

Same RTX 3060, 2B source, eight mixed prompts, greedy settings and
native/vLLM/vLLM/native order as above. Both previously failing pairs
now match singleton through eight two-row steps. Across the warmed C8
comparison, native matched singleton on **112/112** responses, including
all split waves. vLLM matched **110/112**: the 14-token prompt diverged
at output three twice, with unchanged usage and finish.

| Provider | Median wave output tok/s | Median first token (ms) | Median token interval (ms) | Exact timed responses |
| --- | ---: | ---: | ---: | ---: |
| Built-in CUDA | 131.23 | 177.24 | 28.69 | 80/80 |
| vLLM 0.33.0 | 320.77 | 80.13 | 16.87 | 78/80 |

All ten timed waves per provider included. This measures the remaining
gap, **not** equal-output throughput or a before/after speedup.
The five full-width native waves ran at 192–204 tok/s; the five split
waves ran at 31–70 tok/s. Client dispatch took under 4 ms in every wave.
First-token commit observation to server output receipt (per-wave median)
rose from 0.23–0.27 ms at full width to 91–601 ms in split waves;
receipt to completed HTTP write stayed below 0.04 ms on the same measure.
First commit itself was also later. In one split wave four rows committed
at ~480 ms and waited ~180 ms for output receipt; the following pair
committed at ~659 ms and waited under 1 ms. The shared worker installs
cohort receipts immediately but presents tokens on its next eligibility
pass. This can explain a post-commit wait, not the time before commit.
The measurements are host observations, not GPU timings.

All four listeners closed, processes exited 0 and the GPU returned to
41 MiB with no compute owner. As before, vLLM force-stopped its engine
child and warned about a semaphore.

### Split-wave delivery: eager presentation is not qualified

In a native-only trial, the worker presented committed tokens before advancing
unrelated cohorts. Same 2B workload and limits, with prompts 4 and 7 offered
first and the remaining six 60 ms later. The first old/new pair returned exact results on
all 40 timed requests per binary at that stagger. Median first-token commit
→ server receipt fell from **20.36 to 0.13 ms**; request start → commit did
not (139.86 vs 142.47 ms). Median client token TTFT was 180.20 vs 145.35 ms;
median wave throughput was 120.56 vs 121.84 output tok/s. These are host
observations, not kernel timings.

**The reverse pair did not complete.** In the second candidate process one
unstaggered wave accepted eight requests and finished none. Three streams
returned four tokens, four returned one and one returned none before
`inference_error`. Shutdown found a remaining resident owner and exited 2;
the listener closed and process exit returned the GPU to 41 MiB. No new vLLM
comparison or production scheduling change. The trial also retired terminal
rows before the existing worker diagnostic could inspect their final state.

The **unchanged `912e16ac` binary also failed** in one resident process:
seven staggered waves and one unstaggered wave matched singleton (64/64);
the next unstaggered wave accepted eight and finished none. Authenticated
error detail on p8 reported an unwritten buffer at physical readback;
`FinishArgmax` and `ArgmaxPartialsNumericZero` were skipped downstream.
The other seven requests reported a closed or fenced source. The bounded
message ends before the initiating error; compiler exhaustion is unproven.
Shutdown again exited 2; process exit returned the GPU to 41 MiB. This failure
does not require eager delivery and is not evidence of incorrect GDN math.

### Mixed 2B waves: compiler budget exhaustion

Putting the initiating error first exposed `admitted CUDA cumulative PTX
extent exceeded` on wave 38: 296 exact completions, then 0/8. The limit is
128 MiB of cumulative compiler output (native cubins here despite the PTX
label). A separate CUPTI replay failed on wave 27 with the same cause. It
observed 325 module loads, 127.96 MiB total, but only 66 distinct images
(4.20 MiB). These are loaded image bytes, not GPU allocation measurements.

The CUDA kernel cache keyed compiled code on each pointer's byte extent,
even for shapes passed as runtime scalar values. The executable now keys on
exact source, entry, thread geometry, ordered pointer access, alignment and
scalar ABI. Each launch still validates its own exact buffer extents. No
change to compiler limits, numerical kernels, scheduling or quarantine.

On the fixed binary, 42 waves repeating the original split/unstaggered
sequence plus 24 rotating arrival groups completed in one process:
528/528 exact singleton token sequences, usage and length finishes; no
failed GPU quanta. CUPTI observed 99 loads, 22.50 MiB total, with the
same 66 distinct images. Shutdown exited 0, closed the listener and
returned the GPU to 41 MiB with no compute owner. This is a correctness
and module-reuse result, not a timing comparison. Separate 2B eight-lane
and 0.8B two-lane continuations matched singleton state across all 42
domains and final logits. The 0.8B paged cancel/discard/restore check passed.

**Matched mixed-C8 feedback:** native → vLLM → vLLM → native, same workload
and limits as above, workspace compilation concurrent. Median wave output:
**188.83 vs 296.48 tok/s**. All 32 warmup requests per provider matched.
Native matched 80/80 timed responses; vLLM matched 78/80 (p4 diverged at
the third token twice). All waves included. All four servers exited 0 and
released the GPU; vLLM force-stopped its engine child. These rates are
exploratory, **not parity-qualified**.

### Mixed 2B prefill: where the first token waits

On the same built-in CUDA path, two warmed full-width waves took 143–146 ms
from request start to first commit (median per wave), then under 0.3 ms to
server receipt. CUPTI recorded 5,678 kernels (66.2 ms) and 1,738 H→D copies
(1.3 ms) per first-output span. For 50–54 ms the GPU was idle before the host
entered the next operation's driver call. Neither wave loaded a module. This
is not all scheduler wait: the trace and concurrent workspace build affect
host timing. The cold first wave spent 1,124 ms in gaps containing module
loads, only 4.35 ms inside the driver load calls.

With the second group offered 60 ms later, the early pair advanced three or
four decode steps before the next four rows first committed. Those four took
157–169 ms to commit and another 43–67 ms to reach server receipt. The final
pair took 197–234 ms to commit but under 0.4 ms to reach receipt. All 80
responses matched singleton and the server retired. No new vLLM run in this trace.

### Reuse the GDN schedule per private cohort lane

Ragged prefill and private two-row decode no longer rebuild the same host
schedule at each layer. Each lane still binds its own buffers, writes its
controls and transfers its own state. No change to kernel selection or launch
order. On the original 2B workload, prior → candidate → candidate → prior:

| C8 arrival pattern | Median wave output tok/s, prior → candidate | Median client TTFT per wave, ms |
| --- | ---: | ---: |
| Eight mixed prompts offered together | 192.99 → 213.23 (+10.5%) | 124.38 → 91.70 |
| Two prompts first, six 60 ms later | 120.10 → 123.34 (+2.7%) | 186.63 → 175.41 |

Both patterns improved in both orders. For simultaneous arrivals, median
request start → first commit fell from 120.08 to 88.47 ms. All waves included;
actual batch widths varied and workspace compilation was concurrent. All 448
warmup and timed responses matched singleton IDs, text, usage and finish;
all four native servers retired. Repeated GDN control uploads remain: their
count and sizes account for 1,728 of 1,738 H→D copies in the traced ragged
prefill. Writing only the controls read by each partition is the next A/B,
not an assumed speedup.

Fresh matched native → vLLM → vLLM → native run, simultaneous arrivals:
**213.85 vs 314.65 output tok/s (68.0%)**. Both providers matched all 80 timed
and 32 warmup responses. Median per-wave client TTFT was **92.01 vs 81.41 ms**;
median inter-token interval **29.13 vs 17.24 ms**. Includes the slower split
waves. Workspace compilation was concurrent. All four listeners closed and
foreground processes exited 0; both vLLM servers force-stopped their engine
child. The GPU returned to 41 MiB with no compute owner. This is equal-output
throughput for this workload, not general vLLM parity.

### Upload only the controls used by a private GDN prefill partition

Original Qwen3.5-2B, SM86, same mixed C8 workload. The convolution and
recurrence schedules still each receive their lane’s query starts. In two
warmed full-width traces per binary, copies before the first eight tokens
fell **1,738 → 1,018**, with **5,678 kernels** unchanged. Recurrence avoided
288 uploads of an 8 KiB convolution table per wave. This changes neither
decode nor the shared equal-row B4/B8 prefill route.

| C8 arrivals | Median wave output tok/s, prior → candidate | Median client TTFT per wave, ms |
| --- | ---: | ---: |
| Together | 207.59 → 215.42 (+3.8%) | 94.98 → 89.49 |
| Two first, six 60 ms later | 123.69 → 124.20 (+0.4%) | 174.08 → 171.64 |

All 448 warmup and timed responses matched singleton IDs, text, usage and
finish. In opposite run orders, simultaneous-arrival per-process medians
rose 214.64 → 216.85 and 202.30 → 215.18 tok/s; the staggered result did
not improve in both orders. All waves included; host compilation was
concurrent. All four servers exited 0 and retired their GPU owner. The
copy count is reproducible here; the throughput percentages are not an SLO.

Fresh matched native → vLLM → vLLM → native: **210.62 vs 253.35 output
tok/s**, 112/112 responses exact per provider. vLLM’s two process medians
were 217.45 and 295.02 tok/s under concurrent compilation; do not interpret
the 83.1% ratio as closing the gap to the previous 314.65 tok/s baseline.
All four processes exited 0, closed their listeners and released GPU memory;
vLLM’s Python resource tracker warned of one semaphore at each shutdown.
The first attempt exceeded the Unix socket path limit before vLLM readiness;
only the complete short-path rerun contributes to the comparison.

### Validate the immutable GDN schedule at preparation

Mixed 2B C8, same SM86 and partition-scoped uploads. Moving schedule
validation out of partition lookup and handle binding removed two full
schedule walks per partition; it did not change kernel selection or order.
Prior → candidate median output tok/s: **216.43 → 217.69** for simultaneous
arrivals, **125.71 → 125.33** for the 60 ms stagger. Neither pattern improved
consistently in both run orders. All 448 warmup and timed requests matched
singleton IDs, text, usage and finish; all four servers retired. Keep the
simpler validation boundary, not a claim of faster serving.

Fresh matched C8: **217.69 native vs 316.73 vLLM 0.33.0 output tok/s**
(68.7%). Median per-wave first-token latency was 88.50 vs 81.42 ms;
inter-token interval was 28.90 vs 17.00 ms. Both providers matched all
80 timed and 32 warmup responses. All four processes exited 0, closed
their listeners and returned the GPU to 41 MiB. vLLM force-stopped its
engine child and warned about a semaphore. Serving used CPUs 0–7;
compilation ran on other cores of the same host. This is the mixed 2B
workload only, not general CUDA parity.

The existing partition-scoped CUPTI trace narrows the next target: across
14 warmed B8 **decode** steps (two full-width waves, excluding prefill),
kernels occupied 24.16 ms of the 29.89 ms step. The shared B8 lane-strided
BF16 projection accounted for 8.67 ms: 4.64 ms across 24 MLP gate/up
projections, 3.49 ms in the vocabulary head and 0.54 ms in attention
projections. Separately, 4.07 ms elapsed before the next driver call.
These are native traced times, not a predicted gain.

## 28 Nov — source-exact native row regions (54b2c910)

X2 original 0.8B/2B, configured 24GiB, active8/cohort auto,
context1024/max-output16, raw47+3/16 greedy HTTP Completions.
Separate retained pre-region f79dce28 and current 54b2c910 processes,
one warmup and three timed waves per cell, exact source token
sequences and usage. The row region's physical operator differential
matches every output/residual bit and rejects invalid input.

| Model | Output tokens | Concurrency | Prior tok/s | Region tok/s | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B | 3 | 1 | 23.3372 | 26.2245 | +12.37% |
| 0.8B | 3 | 8 | 43.2131 | 51.8365 | +19.96% |
| 0.8B | 16 | 1 | 33.7680 | 36.1097 | +6.93% |
| 0.8B | 16 | 8 | 87.0618 | 95.5494 | +9.75% |
| 2B | 3 | 1 | 10.5284 | 11.0995 | +5.42% |
| 2B | 3 | 8 | 30.7837 | 35.3980 | +14.99% |
| 2B | 16 | 1 | 12.9543 | 13.1619 | +1.60% |
| 2B | 16 | 8 | 53.6712 | 56.9583 | +6.12% |

Actual dispatches for each model: 47+3 C1 9883->5542, C8
55923->27369; 47+16 C1 31086->19790, C8 116802->71465.
216 measured requests / 2052 generated tokens across four owned
processes, plus warmups. Exact old/new IDs, all usage, joined shutdown
and VRAM274452480 after each. This is a native A/B, not a new
paired vLLM comparison. Retain prior paired baseline separately.
Logs X2 target/p3c-ab.log and p3c-{base,new}-{08,2b}/summary.json.
Output16 median wave p95 TTFT / client-delivery ITL (ms):
0.8B C1 72.61->60.76 / 27.45->26.33, C8 410.51->323.00 /
71.41->69.01; 2B C1 134.38->122.00 / 74.30->73.85, C8
528.17->432.73 / 124.64->121.56. Larger prefill benefit than
cached decode; next re-localize actual recurrent/projection costs.

### Fresh pre-region paired 2B optimized baseline

Same pinned vLLM and f79dce28 native, authenticated original source,
configured 24GiB, raw47+3, context1024, eight fresh ABBA provider
processes (four per concurrency), 64 timed requests, exact response
IDs/text/usage/finish and accepted shutdown/idle GPU.

| Concurrency | Native median tok/s | vLLM median tok/s | Native/vLLM |
| --- | ---: | ---: | ---: |
| 1 | 10.53485 | 40.1755 | 26.222% |
| 8 | 30.67695 | 144.6099 | 21.214% |

X2 target/p3b-paired-2b/comparison.json. Throughput, not independent
numerical/state equivalence or SLO goodput.

### Fresh post-region paired 27B C8 optimized baseline

Current native 54b2c910 vs pinned vLLM, original verified BF16
snapshot/tokenizer, configured 75GiB, context1024, active8, raw47+3.
Fresh ABBA, four owned providers, 32 timed requests, identical
response-bound IDs, output text, usage and finish, all accepted
shutdowns. Actual native 5.8759/5.8545 and vLLM 13.5432/13.4853
output tok/s; median 5.8652/13.51425 (43.4%). Median wave p95
TTFT 3015.83/1223.20ms. Native/pinned source attestation matched,
not independent numerical/state equivalence or SLO goodput.
X2 target/p3c-paired-27b-c8/comparison.json; idle VRAM274452480,
GPU busy0, no KFD owner. This qualifies the new region on 27B,
not a controlled 27B before/after optimization measurement.
### Fresh post-region paired 27B C1 optimized baseline — takeover

Same retained 54b2c910 executable (X2 checkout 72de2442),
pinned vLLM and verified original BF16 checkpoint/tokenizer as C8.
Configured 75GiB, context1024, active8/cohort auto, raw47+3, C1,
fresh ABBA four owned providers, eight timed requests each.
Native 2.3080/2.2035 and vLLM 3.8144/3.8274 output tok/s:
median 2.25575/3.82090 (59.037%). Median wave p95 TTFT
649.82/302.23ms; median client-delivery p95 ITL 354.70/246.06ms.
32/32 timed requests, all response-bound IDs [248068,198,760],
output text hash, usage and length finish match. All four accepted
shutdowns, original VRAM274452480, busy0, no KFD owner. Initial
paired 27B C1/C8 coverage complete; not independent numeric/state
equivalence or SLO goodput. X2 target/p3c-paired-27b-c1/comparison.json,
target/p3d-paired-27b-c1-retry.log. First invocation lacked python3
in raw connector PATH and never loaded a model; retry used an
existing store interpreter under the mandatory private netns.

### P3D exploratory post-P3C device localization (not accepted A/B)

X2 retained 54b2c910 original 0.8B, 24GiB, active8/cohort auto,
context1024, raw47+1/16. Existing ROCm7.2.3 rocprofv3 with host
ROCm7.2.4; two warmup waves and one timed trace per C1/C8/output cell.
All 18 measured requests (153 output tokens) matched expected IDs,
usage and completion. Initial two profiler launches failed before
readiness because inherited LD_PRELOAD injected stderr into hipconfig;
scoped glibc --preload preserved the genuine child environment, then
all workloads completed. However, the instrumented provider failed
60s graceful shutdown and the owned lifecycle rejected SIGKILL (-9).
Group gone, endpoints closed, original VRAM274452480, busy0, no KFD
owner. No accepted profiling lifecycle or throughput comparison.
Do not turn this failure into a successful acceptance receipt.

Captured X2 target/p3d-profile-08-scoped/{windows.json,trace/pvl-x2/
16_kernel_trace.csv,receipts/} and target/p3d-profile-probe-scoped.log.
243269 contiguous unique dispatch IDs, one device queue, no negative
or overlapping durations in measured windows; CLOCK_MONOTONIC windows
align with sequential request dispatches (raw clock does not).
Actual physical dispatch counts exceed planner counts because they
include native library internals and auxiliary GPU work. These are
kernel-duration sums, not request latency. BF16 BBS and FP32 SB
Tensile kernels grouped by trace name; not whole provider regions.

| Wave | Kernel rows | Sum kernel ms | BF16 BBS ms | GDN key_reduce ms | convolution ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 47+1 | 4684 | 44.722 | 17.933 | 0 | 5.082 |
| C1 47+16 | 21154 | 385.891 | 263.555 | 24.944 | 9.282 |
| C8 47+1 | 31250 | 232.495 | 35.201 | 0 | 40.847 |
| C8 47+16 | 82265 | 978.231 | 311.707 | 192.843 | 42.110 |

Subtract short from long and divide by 15 to estimate cached decode
per step (C8 = eight independent outputs; instrumented single-cell
estimate only): total C1/C8 22.745/49.716ms, BF16 BBS16.375/18.434ms,
key_reduce1.663/12.856ms, coefficients0.612/3.056ms, Q/K plane32
0.314/1.964ms, state_update0.217/1.687ms, decayed0.156/1.228ms,
attention PV0.108/0.861ms. C8 key reductions alone ~25.9% of
incremental device sum, vs ~7.3% C1. C8 first output also has
40.847ms convolution, 31.391ms FP32 SB dense kernels and 16.599ms
normalize, supporting prefill temporal-region follow-up. Do not infer
causal throughput or change numerical policy from these observations.

Next P3D experiment: closed recurrent decode region for each private
head/value tile, avoiding state-sized temporary and repeated state
traffic; measure exact physical differential and ordinary C1/C8
A/B with successful retirement. Retain accepted scalar selection;
do not simply repeat rejected direct-private cohort or isolated
subtotals selector from gfx1150. See owning model-execution TODO.

## 28 Nov — native V2 compact feedback candidate f79dce28

X2 actual original BF16, exact configured 24/24/75GiB envelopes,
active8/cohort auto, context1024, raw47+3 greedy Completions.
Physical compact/full-readout differential passed (0.8B singleton
prefill and aligned decode, exact token/value bits, 12-byte packet,
foreign/stale root rejection). Public canary cells: one warm-up,
one timed request wave at each C1/C8. Standalone, not paired medians.

| Original model | C1 output tok/s | C8 output tok/s | C1/C8 TTFT p95 (ms) |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B | 23.2965 | 42.5450 | 72.55 / 417.11 |
| Qwen3.5-2B | 10.5066 | 30.4600 | 134.46 / 538.17 |
| Qwen3.8-27B | 2.2104 | 5.2262 | 677.30 / 3515.85 |

27 measured requests / 81 output tokens plus warmups (three models,
C1+C8 each), exact expected IDs and complete usage, actual width8
publications and 12 native sampler dispatches per C8 cell. No
failure/pending/active owners; joined provider shutdown, device
retired. Complete native feedback path removes the vocabulary
readback (993280 to 12 bytes per selected token); no large speedup
in this short workload. Optimize dominant native compute/dispatch
next, not a new host orchestration loop. Logs X2 p3b-public.log,
p3b-physical-differential.log and per-cell JSON directories.

### Fresh owned paired 0.8B optimized baseline

X2 native f79dce28, lifecycle c0440c15, restored pinned vLLM, exact
original manifest files and tokenizer authenticated. Eight fresh owned
provider processes (ABBA per concurrency), 64 measured requests,
47+3 raw greedy Completions, context1024, configured 24GiB each.

| Concurrency | Native median output tok/s | vLLM median output tok/s | Native/vLLM |
| --- | ---: | ---: | ---: |
| 1 | 24.1796 | 65.21545 | 37.076% |
| 8 | 42.62495 | 226.56605 | 18.813% |

Exact response-bound IDs, text hash, input/output/total usage and
finish; complete requests and accepted shutdowns, GPU returned to
idle. Throughput only, not SLO goodput or independent numeric/state
equivalence. Actual admission and provider policies are not asserted
identical beyond declared workload and configured envelope.
X2 target/p3b-paired-08/comparison.json; first rejected lifecycle
attempt retained. 2B/27B fresh paired campaigns and full gate pending.

## 28 Nov — pinned X2 optimized vLLM restored and qualified

X2 exact original Nix provider vLLM0.33.0+rocm72 restored with unchanged
lockfiles and actual GC root target/p3a-vllm-rocm. Distribution
Torch2.13.0+git733fca1/Triton3.8.0+git669b31ac, HIP7.2.53211/gfx1151.
Real BF16 GPU GEMM passed. Authenticated cached original snapshots:
all manifest file lengths and SHA256 digests independently checked.
Private network, ordinary vLLM HTTP Completions, BF16 text-only,
1024 context, max-num-seqs8, prefix caching disabled, generation-config
vllm, raw47+3 greedy prompt; default optimized compile/capture (no
enforce-eager). One warm-up and two timed waves per cell.

| Original model | Configured envelope | C1 output tok/s | C8 output tok/s | C1/C8 TTFT p95 median (ms) |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | 24GiB | 53.58705 | 214.7124 | 37.67 / 76.84 |
| Qwen3.5-2B | 24GiB | 36.32835 | 141.5806 | 42.24 / 107.92 |
| Qwen3.8-27B | 75GiB | 3.79715 | 13.48045 | 301.24 / 1230.11 |

81/81 requests expected IDs [248068,198,90700] (small) or
[248068,198,760] (27B), exact input/output/total 47/3/50,
243 generated tokens. Three real owned provider starts and exits0;
model loading memory 1.5/4.05/51.53GiB, vLLM KV budget
20.89/18.18/19.53GiB; before and after each 270815232 B VRAM,
0% busy/no KFD owner. X2 target/p3a-vllm-serving-validation/
per-wave JSON and server logs; runtime/import/build records in handoff.
These standalone medians supersede the missing-provider status and
give current optimization direction. They are not a fresh paired
ZeroGravity comparison: next use the existing owned comparator,
verify effective capacity and original-source equivalence, then
measure the dominant native costs. No new production source change.

## 27 Nov — ordinary serving benchmark (functional CPU acceptance)

Public tools/serve-bench.py over the ordinary canonical CPU listener
on existing Qwen0.8B GGUF: 2 workers x1 active, context128/output8,
pending8/host8192MiB, 4 distinct open-loop t0 prompts per cell.
Chat C1/C2, Responses C2 and exact preframed Completions C2: each
4/4, 58/32/90 input/output/total, all length-limited, exact per-item
output digest/usage/finish. Wall12.81240/9.78989/9.85002/9.86047s;
reported output tok/s2.4976/3.2687/3.2487/3.2453. Native peak1/2,
16 registration completions,128 scheduler output tokens and full
request/listener retirement. This is functional CPU interface evidence,
not optimized GPU/vLLM performance or independent numerical parity.
First harness corrected step-counter vs request-counter interpretation.
Source-free benchmark/comparison/lifecycle/matrix pass; final
2,603/0/112 (326 Rust suites, 235s), complete isolated gate passed.

## 27 Nov — OA-10 supported-capability compatibility closeout

Cold protocol family markers, CLI help and canonical endpoint matrix
corrected. Safe HTTP Content-Type message and Realtime operational
error observation; original runtime and inference math unchanged.
Focused63/0/0 strict lint, real refusal and lifecycle sockets.
SDK and changed consumers: passed (installed SDK2.33.0, cached CLI/native/attached-Web 125.30s, Realtime 20.05s).
Final assembled: 2,603/0/112 (326 Rust suites, 463s), complete isolated gate passed.
No new physical GPU performance or learned media qualification.

## 27 Nov — OA-9A native text Realtime

Original semantic Runtime/registration/receipt over existing WebSocket
listener, bounded text-only conversation state, native usage and
cancellation. Explicit CPU Qwen capability, no additional decoder or
scheduler. Actual installed SDK2.33.0/websockets16.0 on cached Qwen0.8B
GGUF, two turns exact native text and usage (19/8/27 and 27/8/35, both
length/incomplete); strict actual event schema, test22.59s with retirement.
Controlled real sockets qualify complete history, failure, stale
registration, cancellation and joined shutdown. AST invalid generated
terminal now inference-state failure. Focused62/0/0 strict lint;
final assembled 2,597/0/112 (326 Rust suites, 546s), complete isolated gate passed.
No media/voice, latency or physical GPU performance claim.

## 27 Nov — OA-7E native speech translation

One original speech job with task-bound public limits/receipt, separate
native/public AST capability and usage counters. Source-owned automatic
source language -> English AST prompt, strict target-line projection
and shared multipart WAV translation JSON/text route. Independent
original F32 reference Spanish "Hola mundo" -> "Hello world" (9558
samples,15 audio rows,56 prompt IDs,8 generated including stop).
Actual learned SDK: actual installed OpenAI SDK2.33.0 strict JSON {"text":"Hello world"}, exact independent English target and native input56/output8 usage; SDK completion378.481s, real learned test passed399.51s including retirement.
Focused314/0/6, strict lint. Assembled: 2,596/0/112 (324 Rust suites, 698s), complete isolated gate passed.
No built-in public grant, natural-speech quality, TTS or GPU claim.

## 27 Nov — OA-7D transcription protocol

Explicit public speech registration gate and exact effective admission
limits, bounded fixed/chunked multipart PCM16 WAV mono16k, JSON exact
token usage/text projection, strict control/length/byte-limit refusal.
Focused249/0/3, strict lint and real socket control tests pass.
Actual learned wire: actual installed OpenAI SDK2.33.0 strict JSON "Hello world", input41/output3/total44, exact independent reference; 264.264s SDK completion, real learned wire test passed292.73s including retirement.
Assembled: 2,595/0/112 (324 Rust suites, 904s), complete isolated gate passed. Built-in Gemma candidate remains native-only;
no general speech quality, streaming, translation/TTS or production speed.

## 27 Nov — OA-7C native transcription

Actual source-authenticated audio prompt, deterministic greedy native
transcription in original Runtime/registry/worker/receipt; same audio/
language source and actual model state. Independent local synthesized
speech reference "Hello world" (12186 mono16k samples,19 audio rows,
41 prompt IDs,3 output IDs including stop). Native prompt exact match.
Native learned consumer: actual native SDK "Hello world", input=41, output=3 including stop, finish=Stop; 263.484s completion, full real test passed 292.62s (including cancellation/retirement). Focused247/0/2, strict
Clippy. Assembled: 2,593/0/112 (324 Rust suites, 617s), complete isolated gate passed. No public speech, natural-speech
accuracy, production throughput, TTS/translation or GPU claim.

## 27 Nov — OA-7B shared original audio/language execution

One authenticated original window source for Gemma4 E2B audio+text;
retained reservations 74,392,844 bytes vs prior full audio source
10,254,953,566. Actual source-bound 4x1536 audio rows, nine-position
prefill and one cached continuation, full 262144 logits each: max abs
0.000320435/0.000189781, relL2 0.000004470/0.000009288, exact argmax.
Original StateRoot cancellation/retirement and both old actual audio
cases pass, two learned tests 113.84s. Focused 222/0/14, strict lint.
Assembled: 2,591/0/111 (322 Rust suites, 679s), complete isolated gate passed. F32 CPU reference only, no speech,
Runtime or public audio qualification; no physical GPU performance claim.

## 27 Nov — OA-7A original Gemma 4 audio encoder

Native waveform-to-language-token F32 CPU reference over original
cached E2B BF16 audio tower/projector. Full 10,246,621,918-byte source
authenticated/owned; 752 original audio tensors (614,368,768 bytes).
Independent installed Transformers/PyTorch reference, actual 2720/
10240 sample waveforms, 4/16 x1536 rows; log-mel max abs 4.77e-7,
projection max abs 2.5749e-5/4.3988e-5, relL2 1.039e-6/1.594e-6.
Actual cancellation and physical result retirement pass, 28.20s.
Focused 125/0/13 (6 suites), strict lint; assembled:
2,587/0/110 (322 Rust suites, 570s), complete isolated gate passed. No new model downloads, full ASR/TTS/streaming
or physical GPU/performance claim. OA-6 final trained acceptance open.

## 27 Nov — OA-6C embedding protocol integration

Explicit public encoder registration gate, original catalog and native
typed receipt, strict four-form input, fixed-width control, float/LE-F32
base64 output, actual usage, bounded response and cancellation. Actual
source-bound synthetic BERT socket and installed OpenAI SDK 2.33.0 pass;
246/0/1 focused (26 suites), strict lint. Assembled gate:
2,585/0/109 (322 Rust suites, 575s), complete isolated gate passed. Built-in candidate stays native-only. No trained
MiniLM weights acquired, numerical/semantic/performance qualification or
automatic public model eligibility. Authorization for pinned original
weights and independent trained-vector parity remain the OA-6 blocker.

## 27 Nov — OA-6B native embedding Runtime

Original registry/queue/worker/receipt admits bounded native encoder batches
with exact usage and separately retained output credit. Actual source-bound
synthetic BERT SDK and shared text/encoder scheduler tests passed, focused
246/0/1 (26 suites), strict Clippy. Assembled gate: 2,584/0/109 (321 Rust suites, 834s), complete isolated gate passed.
No trained source, public embedding capability or new performance claim.

## 27 Nov — OA-6A native embedding model candidate

Source-bound BERT WordPiece/F32 encoder with affine LayerNorm, noncausal
attention, exact GELU, mean pooling/L2 normalization, original cache
descriptor and shared resource admission. Synthetic verified sources and
independent scalar reference vectors qualified, focused 489/0/16 (47
suites); default CLI compile passed. Earlier interrupted gate 1,844/0/95
(255 completed suites, 946s) superseded by complete unchanged 6a5e3518
isolated retry: 2,581/0/109 (319 suites, 580s), acquisition/release/installer
checks passed. No trained-vector parity or performance qualification.

## 27 Nov — OA-5 Chat/Completions text compatibility

Typed Chat text parts and neutral controls lower into the original
semantic request; strict capability and route-specific refusals, exact
cached/total usage and shared terminal validation. Focused 184/0/0,
strict lint passed. Actual cached official SDK 2.33.0 and CLI/TUI/
Firefox (184.78s), Rust SDK (13.99s) passed. Full isolated gate
2,574/0/109 (318 suites, 306s), release TUI/Web, installer and scripts
passed. OA-5 accepted for current text capabilities; OA-6 next.
No new physical GPU or performance evidence.

## 27 Nov — OA-4E bounded background streaming/replay

Original joined receipt and shared typed SSE projection; immutable charged
append-only replay with exclusive cursor, once-only conversation append
and atomic terminal publication. Focused 182/0/0 and strict lint passed.
Actual cached Qwen3.5 official SDK 2.33.0 stream/disconnect/resume/full
replay/output/usage/cancellation and Rust SDK (19.96s) passed. Broader
real resident Firefox model-load timed out during observed shared host
memory pressure; cause not established. Full isolated gate 2,572/0/109
(318 suites, 548s), release TUI/Web, installer and scripts passed.
Final serial real resident consumer retry passed 83.29s on unchanged
37723346. OA-4 accepted.
No new physical GPU or performance evidence.

## 27 Nov — OA-4D exact input-token count

Native Runtime and Responses input_tokens over the selected model's
original tokenizer/charged prompt bound and shared semantic lowering.
Read-only committed conversation and previous-response replay; no
generation admission/session/output or counter changes. Focused 179/0/0
and strict lint passed. Actual Qwen3.5 official SDK 2.33.0 count/usage
parity, CLI/TUI/Firefox (162.61s) and Rust SDK (18.79s) passed.
Full isolated gate 2,569/0/109 (318 suites, 783s), release TUI/Web,
installer and scripts passed. OA-4D accepted. No new physical GPU or
performance evidence; bounded background streaming/replay remains OA-4.

## 27 Nov — OA-4C conversation resources and atomic context append

Conversation/item CRUD, exact-ID bounded pages, semantic text replay,
exclusive context mutation lease and terminal append/response publication
on the original shared quota and receipt. Foreground JSON/SSE and background
success/incomplete append; failed/cancelled/disconnected work does not
append. Focused 177/0/0 and strict lint passed. Actual cached Qwen3.5
official SDK 2.33.0, CLI/TUI/Web (124.91s) and Rust SDK (15.56s) passed
on serial retry. Full isolated gate 2,567/0/109 (318 suites, 342s),
release TUI/Web, installer and scripts passed. OA-4C accepted.
No new physical GPU or performance evidence. Exact input-token count and
bounded background stream/replay remain OA-4.

## 27 Nov — OA-4B background polling and cancellation

Listener-owned joined nonstream background jobs over original receipt,
shared charged protocol quota and immutable polling snapshots; actual
cancellation, terminal race/idempotence and safe failure fallback.
Focused 172/0/0 and strict lint passed; real installed SDK/CLI/TUI/Web
(130.88s), including actual cancelled, and Rust SDK (14.36s) passed.
Full isolated assembled gate 2,562/0/109 (318 suites, 377.3s), release
TUI/Web, installer and scripts passed. OA-4B accepted. Temporary store=false polling, no
continuation; background SSE/replay, conversations and input token
counting remain OA-4. No new physical GPU/performance claim.

## 27 Nov — OA-4A foreground response resources

Memory-only charged listener records, retrieval/deletion/input pages,
previous-response text replay excluding old instructions, stateless
default retained. Focused 170/0/0 and strict lint passed; real installed
SDK/CLI/TUI/Web (134.83s) and Rust SDK (15.18s) passed. Assembled
gate 2,560/0/109 across 318 Rust suites (690.5s), release TUI/Web,
installer and scripts passed. OA-4A accepted. Background/cancel,
conversations and input token counting remain OA-4. No new model or
physical GPU/performance claim.

## 27 Nov — OA-3 stateless Models and Responses text

Actual registry model retrieval and stateless Responses JSON/SSE over
original typed requests/events, bounded projection ownership, correlation
and exact restored-prefix usage. Focused 167/0/0 and strict lint passed;
installed OpenAI Python SDK 2.33.0 strict real cached-model canary passed
Models, Responses JSON/SSE, exact Chat parity, refusal and IDs. Real
native/browser/official SDK (80.88s) and Rust SDK (15.02s) passed.
Full isolated gate 2,557/0/109 (318 suites, 617.5s), release TUI/Web,
installer and scripts passed. OA-3 accepted; OA-4 next.
No storage/continuation, new model capability or physical GPU evidence.

## 27 Nov — OA-2 semantic text request/model template

Typed raw/user/conversation intent through original queue and worker,
model-owned Qwen template measurement/validation/tokenization; exact
previous tokenizer output preserved in cached approved-tokenizer test.
Focused engine/serving 163/0/0, strict lint, tokenizer suite 7/0/0
and approved-source 1/0/0 passed. Actual cached CLI/TUI/Web and SDK
passed (67.77s and 15.85s); full isolated gate 2,553/0/109 across 318
Rust suites (878.6s), release TUI/Web, installer and scripts passed.
No new physical GPU/performance evidence. OA-2 accepted; OA-3 next.

## 27 Nov — OA-1B multipart foundation

Pinned checksum-verified Multer 3.1.0, strict complete form termination
and duplicate part header policy. Shared bounded Reader/charged part
backing and metadata, actual private TCP validation and rollback; public
media remains unsupported. Focused 38/0/0, strict lint and architecture
passed; real cached CLI/TUI/Web (76.57s) and SDK (14.07s) passed.
Full isolated gate exited 0 (902.1s): 2,551/0/109 across 318 Rust
suites plus release TUI/Web, installer and scripts. OA-1 accepted;
OA-2 next. No new physical GPU/performance claim. Exact Nix source-integrity remains
separately blocked by unavailable locked inputs.

## 26 Nov — OA-1B public chunked text / strict framing

Cached Hyper 1.13.0 server-parser patch resolves mixed/repeated length
normalization; bounded public chunked JSON now reuses original auth,
charged staging, SSE and model scheduler. Actual public socket tests
and strict lint pass (focused 33/0/0); real cached CLI/TUI/Web and SDK
regressions pass (60.52s and 9.11s). Assembled GPU boundary tests
26/0/2, strict default/CPU lint and dependency isolation passed; initial
gate timed out during CPU workspace test compilation. Full isolated retry
on 08a9d30e exited 0: 2,546/0/109 across 318 Rust suites, release TUI/Web,
installer and scripts. Chunked text accepted. Nix vendor source derivation
remains blocked by unavailable exact locked flake inputs; syntax passed. No new physical GPU or performance evidence.
Multipart remains blocked on approved decoder acquisition (cached
form-data 0.6.0 not suitable). OA-2 follows complete OA-1.

## 26 Nov — OA-1B bounded ingress and owned WebSocket primitives

Shared charged decoded-body staging and owned WebSocket continuation
implemented; isolated focused serving 31/0/0 and strict lint passed.
Unknown-length and internal adapter transport qualified on actual TCP;
ordinary public text framing and unsupported Realtime refusal preserved.
No new physical GPU execution or performance evidence. Actual cached CPU
CLI/native/Firefox 1/0/0 (60.72s), SDK 1/0/0 (10.33s); full isolated
gate 2,544/0/109 (318 Rust suites, 466.3s), release TUI/Web, installer
and scripts passed. Remaining OA-1B strict
mixed-framing resolution and approved multipart decoder acquisition;
OA-2 follows complete OA-1.

## 26 Nov — OA-1A bounded async text transport

Tokio/Hyper persistent HTTP/1.1 and bounded connection tasks now use the
original charged event/admission owner. Focused serving 25/0/0, engine
110/0/0, strict lint; actual cached CPU CLI/native/Firefox lifecycle 1/0/0
(55.52s) with persistent model listing and exact alias completions, SDK
listener/owner lifecycle 1/0/0 (8.83s). Assembled private-network gate
passed (819.3s), 2,538/0/109 across 318 suites plus release TUI/Web,
installer and scripts.
No new numerical, GPU execution or performance comparison.
Remaining OA-1B: streaming uploads, multipart and WebSocket foundation,
then OA-2. Logs: target/oa1-final-focused.log,
target/oa1-real-consumers.log, target/oa1-assembled.log.

## 26 Nov — model-local execution selector accepted

Native/Web cached Models share a typed backend/device override, inheriting the
profile by default and preserving original fit/refusal authority. Explicit
backend without device selects automatic devices; exact physical choice pins
one device. Real cached CPU native/Firefox/HTTP lifecycle 1/0/0 (57.08s), focused
Rust 67/0/3, JS 5/0, strict lint; assembled offline private-network gate exited
0 (301.6s), 2,543/0/109 across 318 Rust suites plus release TUI/Web/installer and
scripts. No new GPU execution or performance qualification. OA-1 next.

## 26 Nov — UX-P4B accepted

Final offline private-network workspace gate on `ad7a4178e3b85ea9e8a0ddcf9f2be798b0416ca8`
exited 0 in 592.3s: 2,539 passed, zero failures, 109 explicit skips across 318 Rust suites.
Full-default and explicit-feature strict lint, architecture/source-only GPU
boundaries, portable CPU release, native PTY (including 20x7), Web control/
settings, installer and scripts pass. Prior final real CPU/native/Firefox/
HTTP, SDK listener and transfer qualification, full native link/launch and
physical CUDA 24-layer/counter evidence remain applicable. No new numerical
comparison, HIP/Vulkan execution or overhead benchmark. UX-P accepted;
public serving OA-1 next. Log: target/ux-p4b-assembled-ad7a4178.log.

## 26 Nov — UX-P-M2 dashboard refinement (prior checkpoint)

Reference-aligned adaptive metrics, recent chart, complete segmented
layer placement and actual admitted-reader activity. Native 20/0/0,
JS 5/0, strict combined CPU lint, actual cached native/Firefox/HTTP
1/0/0 (53.65s) with original admission, exact output and 24 reported CPU
layers. Existing two cold_server typed-refusal assertions repaired:
standalone serving 4/0/0. No additional hot-path observation or
performance comparison. Assembled retry passed GPU feature-boundary tests
(26/0/2) and full-default strict lint, then found an acquisition-disabled
TUI import. Import scope corrected; exact CPU workspace strict all-target
Clippy passes. CPU workspace test-stage retry timed out during compilation
(90s budget, no suites executed). Complete P4B gate pending.

## 26 Nov — UX-P4B acceptance progress

Full native default linked/launch and TUI/Web smoke pass. Original
approved cached CPU native/Firefox/HTTP 6/0/0 (74.24s), actual cached
SDK listener metadata/redaction 1/0/0 (11.49s), native/shared Firefox
transfer durable/cancel fixtures and JS 4/0 pass. Original CUDA SDK
admission refusal/retry 1/0/0 (20.85s); exact 24-layer compute placement
on admitted PCI 0000:01:00.0, one 3-token completion, one first-token
sample and two decode intervals. Observed TTFT 2.395s, 2/1.5588s decode;
short qualification only, not a performance baseline or comparison.
No new numerical/ownership/admission policy. L5 GPU idle restored.
HIP/Vulkan unavailable in full-default L5 launch environment; HIP map
and profiling overhead not requalified. Full production strict all-target
Clippy and preceding GPU source-only compile checks pass. Full assembled
isolated gate pending. M2 optional; preserve existing public serving order.

Assembled retry: GPU feature-boundary and CPU strict lint pass; 1191 passed, 2 failed, 56 ignored before cold_server stopped execution (exit 101). See CURRENT_HANDOFF for exact typed refusal assertions. P4B remains open.

## 26 Nov — UX-P-M1 live model performance

Registration-scoped TTFT, weighted decode intervals, exact output and
completed receipt counts; bounded client trend and selected read-only
layer/lease details. Engine 109/0/0, combined CPU CLI 64/0/3, Web 4/0,
strict focused lint and full default cargo check pass. Actual approved
cached CPU/browser/native/HTTP 1/0/0 (55.61s), exact shared counters and
reset, 24 CPU layers, original admission/output and owner checks retained.
GPU placement compile-only, no new performance or overhead comparison
claim. Optional M2 and full P4B gate pending.

## 26 Nov — full native CLI defaults and typed error diagnostics

Default Cargo CLI production all; explicit embedded/portable CPU profiles
unchanged. Typed failure chain and resource/I/O detail preserved; HTTP/SSE
safe public projection, explicit authenticated loopback diagnostic opt-in,
safe structured operational log metadata. Focused core/engine/serving,
SDK and CLI/config/pipeline suites passed; full default cargo check passed.
Linked default cargo run timed out during final CLI compilation; launch
not yet verified.
No new performance or physical GPU/model qualification claim. Full GPU
Clippy pre-existing debt and assembled P4B gate remain pending.

## 26 Nov — UX-P4A2 final ergonomics

Stable identity/byte scroll anchors, distinct response/detail viewport,
safe operational log details, compact scrollable dialogs/palette and
editor drag edges. Strict lint, 18 focused TUI tests, optimized 91/0/3,
actual rendered cells and real compact 20x7/native regressions, native
and simultaneous Firefox shared transfer durable/cancelled pass. Final
response heading fix (registration first, alias truncated), F9 reveal;
strict combined lint/18 focused tests rerun. Actual native/attached-Web
cached CPU/HTTP 1/0/0 (34.49s), original 8 GiB admission/exact output;
browser portion passed separately. No new dependency or runtime
authority/performance/GPU claim. Final
isolated workspace gate/assembled owner acceptance P4B next.

## 26 Nov — UX-P4A1 follow-up toolbar-free contextual UI

User-directed removal of permanent toolbar; selected-row contextual
menus, exact right-click release, inline live local search and separate
session menu. Strict feature lint, 15 focused native Rust tests,
optimized 88/0/3, actual rendered cells and native PTY context/search/
settings/mouse/theme/transfer regressions. Original execution/identity/
configuration ownership retained; no new dependency or GPU claim.
Actual approved cached CPU/browser/native/HTTP 1/0/0 (57.77s, five
filtered) with original admission/exact output; previous memory blocker
resolved. Shared native/Firefox transfer durable and cancelled pass.

## 26 Nov — UX-P4A1 screenshot-driven minimal presentation

Curated quick actions + More, one navigation rail, concise summaries
and explicit exact Details, smart IEC sizes without changing bytes or
machine-readable authority. Actual rendered cell inspection, focused
Rust 87/0/3, strict lint, native mouse/action/editor/settings/theme and
controlled transfer pass. No new dependency, model download, GPU or
performance claim. Real cached owner final rerun pending: host refused
original 8 GiB envelope (7188 MiB after headroom); browser load timeout
last combined rerun after earlier browser resident passes. Remaining
ergonomics P4A2, full gate P4B.

## 26 Nov — native UX-P polish (P1/P2/P3A/P3B)

P3B typed finite settings/log choices, local shelf search, grapheme
caret/selection and independent editor viewport. Focused Rust 86/0/3,
strict lint, actual native editor/choices and stale draft refusal,
original control/appearance/settings/mouse PTY and approved cached
CPU/browser/native/HTTP 1/0/0 (55.96s, five filtered) pass. Original
admitted scheduler/registration/generation and exact output unchanged.
Only existing locked Unicode dependency edges exposed to optional TUI;
no version changes/download, physical GPU or performance claim. P4A
remaining ergonomics and visual review, P4B full isolated acceptance.

### Earlier UX-P1/P2/P3A results

Presentation-only theme, scoped mouse, resizable panes/scroll and bound
action buttons/More/explicit modal controls. UX-P1 and P2 focused
acceptance, P3A optimized Rust 82/0/3, strict lint and actual native
PTY shell/config/theme/mouse regressions; controlled transfer mouse
pause/resume/durable/cancel and approved cached CPU/browser/native/HTTP
1/0/0 (52.81s, five filtered) pass on original owners. No measured
performance comparison or new GPU qualification. UX-P3B accepted above; overall
UX-P exit requires full isolated gate at P4 before public serving.

## 26 Nov — CLI/TUI/Web acceptance (UX-10)

Original CUDA/HIP/RTC/Vulkan loader observations and existing-only
nonblocking cooperative quota charge/reservations; no client, model,
cache bootstrap or second accounting owner. Focused 44/0/2 and strict
minimal/cache/combined lint pass. Complete isolated gate sequence passed 2,505/0/109 (318 Rust suites), release Web/TUI/installer/scripts. Original run stopped at two transient busy-observation fixture assertions in acquisition/cache transactions; test-only bounded busy retry, reran affected cache-only/diagnostic/acquisition suites and exact remaining gate commands. No production change after the initial run.
UX-1–10 accepted; additional UX-P polish precedes public serving. No physical GPU execution,
live model acquisition or performance qualification inferred.

## 26 Nov — direct CLI polish (UX-10 core)

Cold doctor, original planner device/model dry-run, typed pipeline
list/inspect/check, fresh explicit positional source precedence, help/
compatibility and CLI guide. Strict minimal/combined Clippy; final isolated
minimal CLI/pipeline 27/0/0, optimized combined CLI/pipeline/run 32/0/1.
Existing populated cache unchanged by doctor. General pipeline execution
refuses; unobserved runtime bindings and physical quota usage are not
claimed. Isolated formatting/architecture and HIP/Vulkan compile checks
pass; initial full gate stopped during CUDA native transport rebuild.
Full UX-10 acceptance completed above. No model download, new
dependency, physical GPU or performance claim.

## 26 Nov — simultaneous native/Web acceptance (UX-9E)

Combined release CLI 50/0/3; real native PTY/attached Firefox same-operation
safe pause -> resume/durable and cancellation/partial retention; original
child exact range reopen, terminal observations and joined host retirement.
Approved cached Qwen 0.8B GGUF optimized real browser/TUI/Web/HTTP
integration 1/0/0 (54.16s, five filtered): native active context edit,
stale Web draft refusal, Web restore, unchanged admitted scheduler/
registration/listener and exact HTTP output. Idle native log revision
redraw passed. Complete isolated workspace gate 2,491/0/109
(318 Rust suites), release Web/TUI/installer/scripts passed. UX-9D/E
accepted; UX-10 next. No model download, new dependency, performance or
physical GPU claim.

## 26 Nov — Web profile, configuration and logs (UX-9D)

Shared original ConfigFile/Selection/action slot, safe typed and normalized
YAML editing, protected profiles and one bounded operational ring; exact
stale refusal and cross-client invalidation. Strict feature/lint/dependency
isolation, JS 3/0, actual HTTP/native PTY attached-Web edit and Firefox
settings/log smoke pass. Initial gate interrupted intentionally during
Vulkan feature-boundary rebuild; complete UX-9E rerun above passed and
UX-9D accepted.
No performance, admission, model download or physical GPU claim.

## 26 Nov — Web model, download and device management (UX-9C)

Original cache and device observations shared by both frontends;
authenticated cold inventory, exact digest and physical device actions,
explicit pinned files/quant/approved recipe consent, exact original
transfer controls, shared status-at-emission invalidation. Strict
feature/lint and terminal dependency isolation, JS 3/0, cold HTTP/
Firefox, controlled HTTP transfer and native transfer PTY, real Firefox
pause/range-resume/publication pass. Original cache and admission
authority unchanged; no new dependency, live remote acquisition, GPU
qualification or performance claim. UX-9C optimized cached integration passed 1/0/0 (48.13s, five filtered); full isolated gate 2,489/0/109 (318 Rust suites), release Web/TUI/installer/scripts passed. UX-9C accepted.

## 26 Nov — Web resident model and listener actions (UX-9B)

One shared native/Web host action slot, original resident planner and
OutputStream, exact action/registration/generation IDs, authenticated
bounded typed POST and Web-only latest receipt, explicit cancellation
and confirmations, same-process selection and retirement. Browser Home/
Running/Serve actions, actual cold HTTP and Firefox typed refusal,
strict TUI/Web/Web-only CPU/combined lint, JS 3/0 and focused tests pass.
Other five combined release tests passed; final optimized isolated
cached browser/TUI/Web/HTTP regression 1/0/0 (46.14s, five filtered)
passed after PTY assertion corrections and host-memory recovery,
without reducing the 8 GiB envelope. Full isolated gate 2,489/0/109,
release Web/TUI/installer/scripts passed. UX-9B accepted.
No new dependencies, model downloads, physical GPU or measured
performance change.

## 26 Nov — embedded SolidJS Web shell (UX-9A)

Committed offline-built Vite assets, one shared foreground Runtime and
active Selection, loopback numeric Host/origin/bearer boundary separate
from inference, bounded read-only snapshot/SSE transport. Actual HTTP/
Firefox responsive smoke and strict minimal/combined lint pass, JS 2/0.
Serial optimized combined run_unified 6/0/0 (32.71s), actual cached Qwen
TUI-attached Web same registration/generation/selection/stop joins.
Final asset/license refinement passes HTTP/Firefox; complete isolated
rerun 2,485/0/109 and release Web/TUI/installer/scripts pass after TCP
status-line fixture correction. UX-9A accepted.
No new inference or acquisition grant, physical GPU run or performance
change. Cargo reuses two existing packages, no newly resolved versions.

## 26 Nov — native configuration/profile/log management (UX-8D)

Shared ConfigFile optimistic atomic owner, observed typed setting editor
and bounded raw YAML, explicit process-local profile activation, protected
and confirmed removal, coalesced cold reads, bounded operational action/
owner event log and filters. Focused reducer/ring 5/0, strict minimal and
combined lint, actual settings PTY and serial cached release lifecycle/
profile-switch pass (22.95s); other five release tests passed. Full isolated
gate 2,483/0/109, release PTY/installer/scripts pass. UX-8D accepted.
No new dependencies, model admission, remote acquisition, physical GPU
qualification or measured performance change.

## 26 Nov — native model / download / device management (UX-8C)

Exact model/digest/physical-device selections and shared resident/cache
actions, static catalog and partial checkpoint observations, coalesced
read worker, same-runtime original controlled transfer with explicit
pinned intent, original pause/resume/cancel and durability. TUI reducers
4/0, native intent 1/0, actual controlled-transfer PTY, strict minimal and
combined lint pass. Actual cached Qwen lifecycle and remaining release
tests pass; offline shell PTY passes. Final full isolated gate passes
(2,481 passed, zero failed, 109 ignored; release PTY/installer/scripts).
UX-8C accepted. No remote download, new physical GPU qualification or performance change.

## 26 Nov — native model and listener actions (UX-8B)

Shared canonical resident planner for CLI serve and native UI; original
source/device/budget/control ownership. Real load/run, exact registered
invoke/unload, listener generation start/stop, scoped action worker,
bounded output copy and cooperative cancellation/foreground retirement.
First serial optimized combined run_unified 6/0/0 (24.59s), actual cached
Qwen 0.8B GGUF TUI/HTTP lifecycle at unchanged 8 GiB envelope, strict lint
and CUDA/HIP combined compile pass. Final combined release other 5 tests
pass; serial real cached PTY/HTTP rerun passes (35.16s), with repeated
invoke/paste and original 60s HTTP read bound after shorter timeout under
host contention. Final full isolated gate passes (2,479 passed, zero
failed, 109 ignored; release PTY, installer and scripts pass). UX-8B
accepted. No physical GPU run, remote
acquisition or measured performance change.

## 26 Nov — native terminal shell (UX-8A)

Read-only Ratatui/Crossterm shell uses original Runtime/ControlPlane and
cold config/cache/device owners. Default capable TTY launch, nine views,
responsive rail/overlay, palette and scoped terminal/signal retirement.
Actual Linux PTY and fixed-cell navigation/render tests pass; terminal-only
and combined lint pass. Full isolated gate 2477/0/109, release PTY,
installer/scripts pass. No physical execution, source grant or measured
performance change. TUI dependencies stay in CLI; cross builds not run.

## 25 Nov — unified configuration and profiles (UX-7)

Existing typed v2 document extended with real UI/download-offer settings,
single selected default/named/explicit document and CLI precedence. Shared
cold validation/provenance and atomic ConfigFile editor, config/profile
commands and basic terminal managers. No settings DB, inheritance, new
source or execution qualification. Focused SDK/CLI atomic/refusal/copy
and PTY set/get/profile consent pass; combined strict acquisition/serve lint
and CUDA/HIP/acquisition/serve compile pass. Corrected final strict combined
Clippy and full isolated gate 2473/0/109 pass; release/installer/scripts pass.
Serial combined release run_unified 6/0/0 (14.43s) including real cached
0.8B GGUF serving with unchanged 8 GiB host envelope. Earlier pipeline
error-contract regression corrected; build-pressure admission refusal
resolved by serial validation. No change to measured performance.

## 25 Nov — canonical stable serve (UX-6)

Shared run/source/config/device resolver and typed serve policy, original
CPU GGUF and single approved original GPU snapshot aliases; legacy explicit
advanced serving retained. Same eligible acquisition consent and exact digest
guard. Original ControlPlane listener with observed startup/status and
listener-before-runtime retirement. Real approved Qwen 0.8B GGUF CPU release
cache alias equality/one owner/SIGTERM and cold route refusal pass (2/0/0,
8.39s); combined acquisition/serve lint and CUDA/HIP/acquisition/serve compile
pass. Full isolated gate 2466 pass/0 fail/109 skips; release/installer/scripts
pass. No protocol change, live remote transfer,
physical GPU, new numerical or throughput claim.

## 25 Nov — canonical one-line run (UX-5)

Exact shared cached model name/source selection and conflict refusal.
Positional/file/stdin/config prompts, retained prepared CPU/native Qwen owner
for independent TTY requests, actual source/backend/device summary.
Consent-only immutable 2B/27B catalog acquisition through existing shared
download operation, with required final digest checked before original
commit. 0.8B legacy manifest recreation and unqualified routes refuse.
Synthetic CPU output equality, exact recipe and publication-guard fixture
pass; combined strict acquisition/serve lint and CUDA/HIP/acquisition
compile pass. Full gate 2465 pass/0 fail/109 skips; release/installer/scripts
pass. Existing real Qwen 0.8B GGUF CPU PTY two independent outputs match
quiet one-shot, one startup, /model, /exit and no cache creation.
No new package, lockfile, remote transfer, physical GPU, numerical or
throughput claim.

## 25 Nov — shared download lifecycle (UX-4)

Canonical HF/GH/Xet single-plan operation through shared ControlPlane and
original executor/transaction. Strong-validator exact-prefix pause parks
the same admitted transaction, rehashes and reopens validated range; other
routes pause at safe boundaries. Typed progress, cancellation, cold partial
records, foreground PTY and JSONL/quiet receipts. Original cache/provider
authority retained. Full isolated gate 2459 pass/0 fail/109 skips; separate
two-client SDK acquisition integration and five explicit monitor fixture
runs pass (JSONL, quiet JSONL, PTY resume/C/Ctrl-C and restoration).
No new package, lockfile, physical GPU, real remote transfer, numerical or
throughput evidence. Advanced aggregate component presentation remains open.

## 25 Nov — shared native ControlPlane (UX-3)

Shared runtime-clone control state, original owner observations/actions,
bounded transient invalidation cursors with resync, exact model registration
and serving generation guards, original cancellable task streams and
cache lease/reclamation outcomes. Canonical model/device CLI routes use
the shared methods. Actual approved Qwen 0.8B GGUF release integration
passes (8.80s; direct/control output equality, shared aliases, loopback
listener restart and stale-action refusal). Full isolated workspace gate
2457 pass/0 fail/108 explicit skips; 2458 pass with separate integration.
No new source, numerical, physical GPU or throughput qualification. Previous measurements unchanged.

## 25 Nov — typed command tree and cold model/config selection (UX-2)

Canonical command/global/help/completion grammar with original compatibility
routes. One shared source selector and original cache metadata/verified lease,
exact digest and explicit by-name selection, one selected run document/profile
and original overrides. Read-only model list/inspect, verified model verify,
confirmed removal through original owner; no implicit network or new execution
grant. Full isolated gate: 2451 Rust test executions, zero failures, 106
explicit skips; architecture/feature isolation/release/installer/scripts pass.
Synthetic GGUF profile/digest/alias equality and cache invariants pass;
release Bash/Fish completion and cold JSON smoke pass. No new numerical,
physical GPU or throughput evidence; previous measurements remain unchanged.

## 25 Nov — shared CLI presentation (UX-1)

Presentation-only checkpoint: shared rich/plain reporter, typed errors/hints,
color/NO_COLOR, quiet/verbose/progress, original machine stdout and explicit
diagnostics retained. Full mandatory-private-network workspace gate:
2431 Rust test executions, zero failures, 106 explicit skips; architecture,
feature isolation, release/installer/scripts pass. Release PTY and device
JSON smoke plus existing equal-output CPU CLI inference cases pass.
No new numerical, physical GPU, model, source or performance claim;
the accepted foundation and earlier measurements below are unchanged.

## 25 Nov — exact coherent mapped resident backing

14bbbd48/5d952364/5a7535e7: original Vulkan managed coherent mapping,
exact fresh private view, existing backing/range/queue/Write and actual
prior barrier, synchronous borrowed host write and original Ready.
Actual RADV full/subrange GPU consumption including neighbours, one
backing charge and known host/device retirement; foreign/extent/duplicate
and HIP mapping refusal. Existing portable Vulkan healthy/unknown and
HIP healthy pass. No second allocation/staging fallback, no CPU read of
GPU-written bytes or aggregate UMA fit claim. Ordinary mapped uploads
reuse the checked copy, no new selector or numerical/performance claim.
Full isolated gate: 2396 Rust test executions, zero failures, 106 explicit skips; release/installer/scripts pass.
Final accounting-only revision revalidated on actual RADV and Vulkan-only/
combined qualification compile. Minimum Phase 1 exit accepted.

## 25 Nov — actual captured execution observations

ce83cc18: original captured profile/source/stream/receipt and accepted
replay count, actual cache/workspace pin/service facts and successful
cohort selected mode. No second graph owner, no new selector. Actual
original Qwen 0.8B GGUF CUDA B2 fullV/all42 CPU/B1/native equality,
cache selection/native fallback, explicit and replacement retirement,
actual unknown graph retention/fence; native HF HIP V2 C1/C8 replay and
retirement pass. Graph selection remains qualification-only. No new
numerical/performance claim.
Full assembled isolated gate: 2398 Rust test executions (2396 workspace gate + 2 focused graph tests), zero failures, 106 explicit skips; release/installer/scripts pass.

## 25 Nov — original named Vulkan service reuse

3b5a520d/fc38db03/e1decff5: original CubeCL registry non-creating
lookup and atomic fallible factory, exact registered Client adoption.
Ordinary/guarded Linux Vulkan uses existing PCI/local VRAM observation
and original preadmission; known reuse does not arm new bootstrap.
Actual RADV cold peer refusal, raced/warm reuse, three independent
envelopes over same service and extra retirement; portable two-source
healthy/unknown and HIP shared-owner healthy pass. Real HF HIP V2 C1/C8
exact replay and retirement pass. No new model/profile
or Vulkan parity claim. Locked CubeCL common/runtime source patches,
no dependency version changes. General foreign/UMA/non-Linux holds.
Full isolated gate: 2396 Rust test executions, zero failures, 106 explicit skips; release/installer/scripts pass.

## 25 Nov — prepared-plan and provider compatibility

8e3b8993/33118f16: original recorded/selected region descriptions,
typed ports/state/requirements, actual retained CUDA projection observation
and original task/model facts. Cold same-context CUDA queue/resource
preflight and explicit dense identical-layout copy; original completion/
quarantine retained. Actual CUDA resident/streamed B1/C4 exact all logits/
domains, ordinary GGUF chain, native HIP V2 C1/C8 and physical private
secondary-stream GEMM/interrupt pass. No new arithmetic/provider support.
Full isolated gate: 2396 Rust test executions, zero failures, 106 explicit skips; release/installer/scripts pass.

## 25 Nov — shared GGUF source selection

7987f70a: common local/immutable-cache location and held descriptor/
family/target/context checks through direct CPU and original SDK loading.
TextLoadPolicy, declared catalog and pipeline with explicit existing cache
root, canonical alias/snapshot ownership and verified raw-source lease,
exact cache digest observation. Actual approved cached 0.8B CPU/CUDA
SDK/reload/chain, ref retarget refusal and earlier exact direct selection;
local CPU 0.8B/2B and CUDA GGUF chains and native HIP HF V2 C1/C8
replay/retirement pass. No new arithmetic or acquisition claim.
2ec06026 preserves selector refusal diagnostics. Full isolated gate: 2396 Rust test executions, zero failures, 106 explicit skips; release/installer/scripts pass.

## 25 Nov — shared SDK text-task controls

b25b5c02: borrowed model/plan TextTask and explicit controls over original
router; original bounded receiver Event/Pending/Finished and cancel,
final-stage observations only, structured refusal, cold selected original
registration/owner/config facts, no new scheduler/catalog. Actual CPU
0.8B/2B and direct framed nonstream task, CUDA GGUF three-stage/two-owner,
native HIP V2 HF chain and C1/C8 replay/retirement pass. No new math or
performance claim.
Full isolated gate: 2396 Rust test executions, zero failures, 104 explicit skips; release/installer/scripts pass.

## 25 Nov — source-declared language preparation

ebda04c4: original Config serial graph selects explicit model declarations,
actual local target geometry or exact original HF snapshot, canonical
aliases and original loaders. Router/plan admitted and published together
through the existing Loading/Ready lifecycle; binding/pressure rollback.
Actual CPU 0.8B/2B mismatch/retry/chain, CUDA GGUF three-stage two-owner
chain/selective unload, native HIP HF 0.8B graph-declared alias chain and
C1/C8 replay/retirement pass. No new arithmetic or performance claim.
Full isolated gate: 2396 Rust test executions, zero failures, 104 explicit skips; release/installer/scripts pass.

## 25 Nov — committed native HIP resident persistence

804d4882/d9b25205: source-owned stable semantic revision, verified
bundle/exact HIP V2 F32 contiguous state compatibility; original committed
snapshot read, bounded SHA256/atomic IO, private decoded native planes
and original root pool/initialization/completion publication. Actual HF
Qwen 0.8B context512 same-process and fresh-process restore matches all
state domains and full vocabulary continuation bits; corrupt/stale refusal,
known retirement and actual unknown H2D retention/fence pass. Actual
HF HIP V2 C1/C8 replay and retirement with persistence enabled pass.
Full isolated gate: 2395 Rust test executions, zero failures, 102 explicit skips; release/installer/scripts pass.
No new
kernel/profile or performance claim. Other resident formats, generalized
session store and cross-provider restore remain open.

## 25 Nov — committed CPU checkpoint persistence

1d5c4ada: optional production state-checkpoint native CPU v2 file,
original immutable GGUF/geometry/numerical compatibility identity,
bounded streamed body and SHA256, atomic private staging, original host
import charge held through last reader and sole SessionAuthority publication.
Real 0.8B/2B fresh-model restore matches full vocabulary continuation bits;
wrong model, budget, corruption and stale-draft refusal and retirement pass.
Original diagnostic v1 bytes/domain bridge preserved; no kernel/performance
change or GPU persisted/cross-provider restore claim.
Full isolated gate: 2395 executions, zero failures, 102 skips; release/installer/scripts pass.

## 25 Nov — portable physical admission and same-domain placement

a6548863: ordinary Linux HIP and guarded native HIP share the original
pre-Client admission, selected PCI/driver/local memory fit and lease
adoption. Guarded Vulkan uses the same exact adapter preflight and real
local VRAM counters. Equal physical placement roles require no inter-domain
transfer; cross-domain/remote/storage remain unsupported, no backing or
stream proof. X2 actual portable HIP and Vulkan two-owner healthy/unknown
and cold peer refusal/retry pass. Real HF Qwen 0.8B HIP V2 C1/C8 replay
and retirement pass. Full isolated gate: 2394 Rust test executions, zero failures, 101 explicit skips; release/installer/scripts pass.
Generic repeated named Vulkan initialization
needs safe original service-registry reuse; non-Linux and full UMA
alias accounting remain open.

## 25 Nov — shared host backing and local VRAM observation

cbd2c119/197c2e26: one aggregate host constraint over original scoped leases;
visible cgroup-v2 hard limits, immutable first ceiling, current known hard
constraint and conservative live fit. Actual SDK source/control/context
checks and qualified HIP driver/local VRAM intersection. Initial lifetime
HOST upper-as-incremental check over-refused on X2; retain original logical
bound and check actual next context credit instead. Real CUDA HF refusal/
retry/C1 and GGUF pipeline/selective retirement; HIP V2 C1/C8 and original
32k capacity refusal pass. No kernel/performance or full UMA backing claim.
Fresh release real GGUF CPU direct run passes. Full isolated gate: 2394 Rust test executions, zero failures, 101 explicit skips; release/installer/scripts pass.

## 25 Nov — CUDA physical pre-admission

9ae6dd1e (physical identity accessor e06213a5): shared existing pre-Client
reservation/adoption on Linux ordinary and pinned CUDA. Preserve source-shaped
fit, actor cleanup/live clamp and compiler-context ownership; narrow unused
reserved credit without retire/re-admit. Real HF peer refusal/retry without
new compute owner/fence, actual pinned live-fit one-envelope retirement,
HF CUDA C1 and same-process contiguous/paged C8 exact token replay, GGUF
pipeline/selective unload, HIP V2 C1/C8 pass. Both GPUs
return to idle baseline. No new performance or cross-provider numerical claim;
generic non-Linux/portable HIP/Vulkan and OS/UMA admission remain open.
Full isolated gate: 2396 Rust test executions, zero failures, 101 explicit skips; release/installer/scripts pass.

## 25 Nov — authenticated source eligibility

8eb17bc2: backend-independent HF inventory and authenticated ForwardSource,
explicit task/numerical seal over the same owner, shared HF registration and
GGUF held-descriptor eligibility. Test-only 00f57e7a/9374e0ca correct the stale
capacity assertion and host fixture identity. L5 CPU Qwen 0.8B/2B original/cache
and HF-imported GGUF comparisons match full vocabulary/all42 at two positions,
with original source retirement. L5 actual CUDA HF C1 and GGUF SDK two-stage
pipeline/selective unload, X2 HIP V2 C1/C8 expected IDs/replay/retirement pass.
No new performance baseline or cross-provider numerical qualification.
Full isolated gate: 2396 Rust test executions, zero failures, 101 explicit skips; release/installer/scripts pass.

## 25 Nov — direct source-region provider binding

3ca16abd (SDK reexports a53a3446): borrowed encoded references and verified
window descriptors bind the same original semantic region; explicit compiled
implementation identity is distinct from native capture and backend.
Graph-only preparation, 9 engine preparation and 30 tensor-window tests,
strict core/engine Clippy, combined CUDA/HIP SDK check pass. Actual Qwen
0.8B CUDA C1 and HIP V2 C1/C8 expected IDs, replay and retirement pass.
No new captured/GGUF physical requalification or external SDK execution;
existing capture code unchanged. No new performance baseline.
Full isolated gate: 2394 Rust test executions, zero failures, 101 explicit skips; release/installer/scripts pass.

## 25 Nov — initialization-owned parameter materialization/retirement

687d9a24/06df027f (test-only 43928332/f4e09428): shared exact
parameter binding/materialization and admitted initialization backing.
Original, BF16 RNE and F32Exact, portable padded layouts and direct resident
access unchanged. Native complete-allocation parameter upload was refused
on a padded physical view; the final route uses the original logical Write
with shared Bytes, leaving the native matrix/page primitive intact.
30 artifact and 3 conversion tests pass. L5 actual resident/streamed Qwen
0.8B singleton full logits/all42 and native B4 token/score/all42, cancel/
discard/retry and transfer-staging-at-ready/shutdown checks pass. X2 native
HIP V2 C1/C8 expected tokens/replay and original retirement pass. X2 HIP
portable typed slice 1024/2048 matches existing CPU/PyTorch references
after the stale typed-Resource refusal assertion is corrected. Both
devices return to prior idle usage; no new performance measurement or
broader numerical/backend parity claim.
Full isolated gate: 2393 Rust test executions, zero failures, 101 explicit skips; release/installer/scripts pass.
Unknown cold-upload fault injection and broader interop/async IO remain open.

## 25 Nov — shared authenticated matrix transport

`7b36a879`, CUDA-only fix `0342e103`, fresh-context test `fdfb467f`:
resident cold packing reuses the owned-window actor upload; shared exact
window validation and CUDA singleton/cohort transport, unchanged arithmetic
and direct resident access. L5 actual Qwen 0.8B resident/streamed singleton
full logits/all42 and native B4 token/score/all42 match, streamed
cancel/discard/retry and ordinary CUDA C1 pass. X2 native HIP V2 C1/C8 and
alias chain pass with retirement. Same-process comparison exhausted existing
PTX budget; fresh-context comparison passes without raising it.
Full isolated gate: 2393 Rust test executions, zero failures, 101 explicit skips; release/installer/scripts pass.
No new performance baseline or cross-provider/async IO claim.

## 25 Nov — prepared resident state identity and scoped prefix compatibility

`2df8cbb3`: typed original resident owner key and explicit scope, exact
semantic units, shared complete-domain snapshot validation/publication,
admitted cache backing and variable snapshot metadata. State-only lookup
leaves the final token for feedback. L5 physical fork/restore, paged B1
frontiers3/4/5/9 full vocabulary/all state domains, scoped reuse65/1/65,
exact-length replay64, eviction/purge and scoped HTTP pass. X2 native HIP
V2 C1/C8 six replay waves and two-stage alias chain pass with retirement.
Full isolated gate: 2393 Rust test executions, zero failures, 101 explicit skips; release/installer/scripts pass.
No performance measurement or new backend prefix/persistence eligibility.

## 25 Nov — source-bound serial language execution

`4477f20c`: explicit loaded-owner registration binding and bounded serial
text chains over original requests/streams; intermediate terminal text is
moved with existing admission and final usage is unchanged. CPU fixture
SDK/HTTP, L5 physical CUDA GGUF distinct-owner chain/selective retirement
and native C1, X2 HIP V2 C1/C8 plus two-stage alias chain all pass.
No new kernel, numerical parity or performance measurement. Full isolated
gate: 2393 Rust test executions, zero failures, 101 explicit skips; release/installer/scripts pass.

## 25 Nov — typed runtime and model observations

`bffad06a`: actual loaded-owner lifecycle/alias groups, selected execution,
effective scheduler and model/physical resource descriptions through the
existing SDK. CPU fixture SDK/HTTP health, L5 two-owner CUDA GGUF retirement
and native contiguous/paged C8, X2 native HIP V2 C1/C8 pass with original
retirement. No new performance or numerical-parity baseline. Full isolated
gate: 2389 Rust test executions, zero failures, 101 explicit skips; release/installer/scripts pass.

## 25 Nov — selective catalog retirement

`2b6656b3`: exact prepared-owner aliases share a request-lifetime reader;
selective unload drains accepted target work while the existing workers
serve unrelated owners. CPU and ordinary GPU independent-retirement hooks,
original physical queue for GPU actor cleanup. Real CPU GGUF SDK/HTTP and
two-owner CUDA GGUF pass survivor execution and target retirement
(4 GiB -> 2 GiB -> 0 original device reservation); native CUDA C1 and
X2 native HIP V2 C1/C8 retain expected tokens, replay and original
retirement. Engine 102 tests, strict Clippy, combined all-target compile
and full isolated gate (2388/0/101) pass. No new performance or independent
numerical-parity claim; native HF/finite adapters retain whole-set
retirement, no hot insertion/replacement or backend context reinitialization.

## 24 Nov — catalog retirement and local source admission

`057683d1` (test-only correction `139bdbdf`): CPU/GPU shared held-descriptor
GGUF host admission, exact alias membership and sole-owner unload through
the original drain/join lifecycle. CPU fixture SDK/HTTP unload and reload,
X2 Qwen 0.8B native V2 C1/C8 and L5 CUDA native C1 / local GGUF two-alias
inference and unload pass. Physical CUDA GGUF releases original device
reservation and host weight credit while retained metadata/tokenizer
remain valid; HIP leaves its original process context only. Combined
CPU/CUDA/HIP all-target compile and full isolated gate (2388/0/101)
pass. No new performance measurement, numerical parity or broader
provider eligibility. Mixed-owner selective unload and arbitrary backend
context reinitialization remain unsupported.

## 24 Nov — cold native admission acceptance

`f4746c23` shares capacity/headroom fit and retains actual native loader
admission in SDK diagnostics. HIP pressure refusal/retry and Qwen 0.8B
producer observation, native V2 C1/C8 and exact C1 pass. CUDA C1 and
contiguous/paged C8 pass expected singleton tokens/matching cohort outputs
and report bounds. Both original owners retire; physical idle levels
unchanged. Full isolated gate passes (2384/0/101). No performance baseline change,
new numerical parity or general transactional pre-Client CUDA guarantee.

## 24 Nov — prepared text call/observation acceptance

`7e86aad7` binds the original source/plan/phase and explicit text
controls/producer sites to actual HIP/CUDA whole-program preparation.
Physical Qwen 0.8B HIP producer observation (653 values, exact final-logit
readback consistency) and CUDA early observation refusal with ordinary
same-session continuation pass. X2 native V2 C1/C8, exact C1, multichunk,
L5 native C1 and C8 contiguous/paged consistency pass expected tokens/replay
and retirement. No new independent reference or performance campaign.
Full isolated gate passes (2383 Rust executions, 0 failures, 101 skips).
Existing measured performance baseline and provider selections remain unchanged.

## 24 Nov — private provider transport acceptance

`6eae81c6` shares original CUDA copy/stream/event ownership with an internal
managed-private provider scope. Physical certified GEMM, explicit copies,
return event, post-enqueue quarantine and existing completion lifecycle
pass. L5 Qwen 0.8B CUDA C1 and X2 native V2 C1/C8 pass expected tokens/replay
with original retirement; full isolated gate passes. No production selection
or new performance baseline; general external interop remains unsupported.

## 24 Nov — source state-region acceptance

`262712f1` shares source-template state geometry and version/attempt
validation with existing native consumers. X2 Qwen 0.8B native V2 C1/C8,
exact C1 and distinct multichunk, L5 native C1 and C8 contiguous/paged
state consistency pass with expected tokens/replay and original resource
retirement. Full isolated gate passes. No new performance baseline,
independent CUDA fused-lane qualification or general stateful dispatch.

## 24 Nov — provider resource and completion acceptance

`77e8b4ae` preserves existing numerical paths and binds incremental
provider requirements to original physical flights. Full isolated gate,
X2 Qwen 0.8B native V2 C1/C8, exact C1 and distinct multichunk,
L5 CUDA C1 and original GGUF B2 captured graph lifecycle pass with
original retirement. Captured logits/all state domains and final zero
reservation verified; no new performance, driver-internal byte or wider
parity claim.

## 24 Nov — physical region binding acceptance

`0db60ede` preserves native numerical paths and adds prepared physical
port layouts, shape bands and original lease views. Full isolated gate,
X2 Qwen 0.8B native V2 C1/C8, exact C1, distinct multichunk continuation,
and L5 CUDA C1 pass expected tokens/replay and resource retirement.
No new performance baseline or wider parity claim.

## 24 Nov — closed-region foundation acceptance

`82f895da` preserves existing numerical paths while binding native CUDA
projection preparation and HIP admission to original source-owned stateless
regions. Full isolated gate, X2 native/exact/continuation and L5 CUDA C1
physical Qwen 0.8B canaries pass, with original token/replay and resource
retirement. No new performance baseline or wider backend-parity claim.

## 24 Nov — source-preparation acceptance

Whole-program source preparation at `8c34c472` retains the existing HIP/CUDA
numerical paths and original source owners. X2 physical native V2 C1/C8,
distinct multichunk, exact-reference C1 and final-reader retirement passed;
0.8B C8 warm mean 552.423 ms (43.44 tok/s), with unchanged dispatches and
expected tokens. This is retained physical evidence, not a new benchmark of
the acceptance fixes. The assembled full workspace `scripts/check.sh` gate
now passes under mandatory isolation, superseding the earlier CPU gate
blockers below. No new physical CUDA qualification or performance claim.

## 24 Nov — native projection opportunity (not model throughput)

Production exact HIP remains unchanged from 909cf1e6. The retained matched
C8 comparison is 0.8B 18.701 versus 219.612 tok/s and 2B 9.481 versus
140.847 tok/s (11.7x/14.9x). Current vLLM provider closure is unavailable,
so do not describe these as fresh paired measurements.

Physical X2 synthetic finite BF16 projection timing, ms per GEMM; scalar includes
its projection status reduction, custom WMMA fuses status/output, rocBLAS writes
packed BF16. No activation pack/widen or whole-model timing in this table.

| Weight rows x columns | Input rows | Scalar hoisted | Custom WMMA | Direct rocBLAS |
| --- | ---: | ---: | ---: | ---: |
| 3584x1024 | 1 | .044465 | .040280 | .040289 |
| 3584x1024 | 47 | .382650 | .235214 | .036096 |
| 3584x1024 | 128 | 1.060866 | .668301 | .062983 |
| 6144x1024 | 1 | .043819 | .063958 | .073326 |
| 6144x1024 | 47 | .658727 | .755345 | .072908 |
| 6144x1024 | 128 | 1.934770 | 1.205674 | .085698 |
| 1024x3584 | 1 | .039322 | .053106 | .075483 |
| 1024x3584 | 47 | .488879 | .072773 | .075573 |
| 1024x3584 | 128 | 1.445303 | .203698 | .072723 |
| 5120x2048 | 1 | .062353 | .079488 | .104410 |
| 5120x2048 | 47 | 1.222097 | .362536 | .106822 |
| 5120x2048 | 128 | 3.446642 | .851763 | .098360 |

Custom WMMA passes the non-symmetric 19x21x64 integer mapping and strided tail
test; normalized RMSE <= 1.56e-6 versus scalar in these random finite cells.
This is not bit parity, a quality grant, or a model permission. Direct rocBLAS
7.2.4 uses BF16 A/B/C/D and FP32 compute, all-one integer oracle, preallocated
64 MiB workspace. Its 128-row direct GEMM speedups are ~16.8–35.0x;
B1 is mixed. The separate owned-actor rocBLAS qualification at 9b9e4996
uses 6144x1024 by 128 rows with varied signed integer rows and checks every
output in four prepare/enqueue/complete/retire cycles. Device means per cycle:
.095802/.084230/.085970/.111742 ms, mean .094436 ms (~20.5x versus the
independent scalar measurement). All cycles retire per-model ownership;
only persistent context envelope remains, and the process returns VRAM to
259768320 B/no KFD owner. Separate direct handle/library lifecycle shows
~187 MB context-resident cache after destruction, stable across two cycles.
No extra stream/allocator or inferred memory reclamation.

The provider ceiling is not a whole-model speedup. The following native
execution measurement supersedes this standalone opportunity as the active
optimization baseline.

## 24 Nov — native HIP model execution

`312bbccd` wires owned rocBLAS BF16/FP32 GEMM through the original resident
source and cohort executor; `58a10d3c` uses whole aligned cohort GEMM instead
of the scalar 128-row tile cap. Explicit `HipRocBlasBf16MixedV1` numerical
identity, SDK `ModelLoadRequest::qwen_hip_native`, CLI
`zerogravity run-rocm MODEL --numerical native`. Native selection requires
qualified gfx1151 and admitted resident finite weights. Default exact
CPU-reference profile and all alternate primitives remain available. The
64 MiB vendor scratch is priced once in the same resident envelope; no
second scheduler, stream or state-root owner.

Actual X2 public SDK, resident source, 47+3 workload, one warmup/two timed
waves, 24 GiB small-model/68 GiB large-model envelopes. Projection-only
checkpoints (warm mean):

| Model / offered | Previous exact ms | Native projection ms | Native tok/s | Retained vLLM tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0.8B C1 | 191.113 | 149.064 | 20.126 | 51.966 |
| 0.8B C8 | 1283.333 | 774.749 | 30.978 | 219.612 |
| 2B C1 | 370.777 | 305.329 | 9.825 | 36.054 |
| 2B C8 | 2531.391 | 1011.093 | 23.737 | 140.847 |
| 27B C1 | 5301.120 | 1516.150 | 1.979 | 3.803 |

C1 small-model rows are from the first native projection commit; whole-cohort
recheck C1 was noisy (200.234/464.148 ms), no new C1 improvement inferred.
C8 is the whole-cohort projection selection. All three return expected greedy
IDs, repeat/lane invariant, no failed quanta, and return to 259768320 B idle
VRAM/no KFD owner. Distinct aligned multichunk prompts match native singleton
outputs. This establishes actual serving execution, not CPU bitwise parity or
unrestricted model-quality equivalence. No fresh matched vLLM run.

Transient C8 0.8B profiling after whole-cohort GEMM: 47+1 prefill summed
observed CubeCL device time 702.277 ms / 44774 launches; 47+3 814.568 ms /
53742 launches. Does not include external BLAS timing; observer inflates wall.
Four GDN chunk product stages (Gram, prior, core, state) sum 205.493 ms;
triangular solve 92.199 ms. Other leading costs: gated activation 62.165 ms,
RMS scalar 54.133 ms, convolution 42.196 ms. Prioritize replacing complete
dense products and solve with mature native primitives and amortizing large
dispatch sequences; no scalar-only tuning campaign.

`6c31363d` replaces the four GDN chunk dense product stages with six native
FP32 strided-batched GEMMs and the original pointwise math in four epilogues.
Same actor, source leases, 64 MiB workspace, independent head state and
publication. `HipRocBlasF32ChunkV1` explicitly identifies the changed GDN
arithmetic within the opt-in native mixed profile. Exact source kernels and
the reusable WMMA alternative remain intact. The physical owned-provider
qualifier checks non-square NN/NT/TN layouts across three independent batches.

| Model / offered | Native projection ms | Native projection + GDN ms | Native tok/s |
| --- | ---: | ---: | ---: |
| 0.8B C1 | 149.064 | 130.158 | 23.049 |
| 0.8B C8 | 774.749 | 603.350 | 39.778 |
| 2B C1 | 305.329 | 285.147 | 10.521 |
| 2B C8 | 1011.093 | 825.072 | 29.088 |
| 27B C1 | 1516.150 | 1362.961 | 2.201 |

Retained same-workload checkpoint comparisons, not fresh paired A/B.
Expected IDs, replay/lane invariance, zero failed quanta, and distinct
aligned multichunk native-vs-native singleton comparison all pass. All
three models retire native ownership; final physical observation returns to
259768320 B idle VRAM, zero busy and no KFD owner. GPU feature boundaries
and CPU Clippy pass; the full gate stops at the pre-existing CPU admission
assertion in cache_prepare.rs:142.
These are the V1 native performance cells; exact-reference performance
remains separate.

### Native dense composition and unit-lower solve (V2)

`e1901b16` puts compact row-major GEMM and unit-lower solve in
`zerogravity_core::accelerator::dense`, and uses borrowed commands through one
HIP dense adapter. BF16 projection and all six chunk GEMMs use the common
geometry. `79a9073a` moves the existing CUDA owned BLAS diagnostic adapter
to the same GEMM geometry; no ordinary CUDA selection or physical claim.
`9a571088` validates a previous input writer before claiming new writes,
including TRSM's in-place RHS. The physical owned provider qualifier passes
NN/NT/TN and 7x11 unit-lower solve with three independent batches, all
integer-reference outputs exact. GDN uses two strided batched FP32 TRSM calls
and existing copies/finite certificates over the original RHS/solution views.
No additional workspace, allocator, stream or root authority. Native
`HipRocBlasBf16MixedV2` / `HipRocBlasF32SolveV2` identifies the changed
arithmetic; V1 source seal/loader and exact reference remain available.

Actual 47+3 SDK benchmark, one warmup/two timed waves, 24GiB, active8/cohort8.
Retained V1 checkpoint comparison, not fresh paired A/B:

| Model / offered | V1 mean (ms) | V2 mean (ms) | V2 tok/s |
| --- | ---: | ---: | ---: |
| 0.8B C1 | 130.158 | 123.070 | 24.376 |
| 0.8B C8 | 603.350 | 549.986 | 43.638 |
| 2B C1 | 285.147 | 281.740 | 10.648 |
| 2B C8 | 825.072 | 775.460 | 30.949 |
| 27B C1 (68GiB) | 1362.961 | 1346.401 | 2.228 |

All expected token IDs/replay/lane invariance, zero failed quanta,
distinct multichunk state-only continuation and exact-source singleton
canary (189.790ms warm mean) pass. 27B returns exact expected IDs,
replays and retires under the original 68GiB envelope. Native C1/C8 dispatches 9,871/55,887 per wave versus
9,781/55,167 previously: faster execution despite more launches.
The C8 gaps versus retained vLLM are now about 5.0x/4.6x. No fresh
paired vLLM or physical CUDA/Vulkan performance inference. All processes
return to259768320B idle VRAM/no KFD owner. Combined workspace gate passes
GPU feature boundaries and CPU Clippy before the same cache_prepare.rs:142
CPU admission assertion; final HIP read/write fix compiles and passes physical
provider and model checks.
Next measure remaining whole-model costs; prioritize native row-wise
normalization/gating and actual batched attention/rotary execution, then
large dispatch regions. See the native operator composition boundary
in the model execution TODO.

## Workload

All rows use the same pre-framed 47-token integer-continuation prompt and greedy
3-token completion. Offered populations are 1/4/8/16/32/64. Each retained
matrix uses one warmup plus two timed waves unless explicitly noted. Exact token
IDs are required before a row is considered usable.

## L5 — RTX 3060 Laptop 6 GiB — CUDA

### vLLM 0.33.0, optimized text-only

| Offered | 0.8B tok/s | 2B tok/s |
| ---: | ---: | ---: |
| 1 | 55.062 | 42.264 |
| 4 | 125.637 | 100.917 |
| 8 | 227.948 | 157.678 |
| 16 | 257.028 | 170.158 |
| 32 | 277.783 | 178.899 |
| 64 | 292.064 | 182.560 |

Both models return exact [248068, 198, 90700] at every width.

### ZeroGravity current CUDA path

| Offered | 0.8B tok/s | 2B tok/s |
| ---: | ---: | ---: |
| 1 | 39.621 | 34.802 |
| 4 | 119.613 | 83.038 |
| 8 | 133.676 | 96.099 |
| 16 | 137.410 | 95.255 |
| 32 | 135.918 | 96.091 |
| 64 | 136.385 | 95.962 |

Only C1 is currently accepted for cross-provider performance comparison.
C4+ is deterministic but fails lane invariance for identical requests on the
fused CUDA path, so those rows are diagnostic until that correctness bug is
fixed.

### ZeroGravity 27B streamed from SSD

Current smart startup chooses weight_storage=Streamed under the normal L5
device envelope (fresh available 6,066,667,520 B, configured provider
4,831,838,208 B, 512 MiB device headroom), with total startup admission
3,542,415,185 B. Physical execution is singleton/no fused cohort.

- expected IDs: [248068, 198, 760]
- warmup: 311.557 s, exact
- timed wave 1: 305.902 s, exact
- timed wave 2: 306.003 s, exact
- timed median: 305.952 s for 3 output tokens (~0.009805 output tok/s)
- shutdown: clean; RTX 3060 returned to 37 MiB / 0% busy

## X2 — Radeon 8060S gfx1151 — ROCm

### Matched 24 GiB envelope — 0.8B / 2B

vLLM uses gpu-memory-utilization=0.25, max-model-len=1024,
max-num-seqs=8, BF16, text-only optimized execution.

| Offered | vLLM 0.8B | ZG HIP 0.8B | vLLM 2B | ZG HIP 2B |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 51.966 | 12.406 | 36.054 | 6.169 |
| 4 | 135.358 | 12.048 | 96.233 | 6.897 |
| 8 | 219.612 | 12.139 | 140.847 | 6.771 |
| 16 | 245.256 | 11.881 | 150.059 | 6.752 |
| 32 | 271.828 | 11.848 | 156.828 | 6.735 |
| 64 | 284.356 | 11.797 | 159.801 | 6.721 |

All outputs are exact [248068, 198, 90700]. These rows are the clean
pre-optimization baseline; that path was physical batch width 1.

### Current HIP decode cohort — 0.8B

Aligned cached-decode rows now share BF16 projections, row-wise
RMS/residual-RMS/sigmoid/multiply/SILU-multiply, aligned Q/K normalization and
rotary preparation, plus the 18 GDN layers' Conv4 state update. Conv4 binds each
lane's original private prior/candidate buffers directly in one bounded 2/4/8-row
kernel; no state staging or publication authority was added. Recurrent GDN, KV
append and attention state remain per-session. Prefill and full-logit host greedy
remain unchanged.

| Offered | Clean baseline tok/s | Current tok/s | Change |
| ---: | ---: | ---: | ---: |
| 4 | 12.048 | 13.297 | +10.37% |
| 8 | 12.139 | 13.351 | +9.98% |

Both cells are exact [248068, 198, 90700], replay-stable and lane-invariant.
The runtime reports real fused width-4/8 cohort publications, zero cohort
admission refusals, and clean retirement to 274,452,480 B VRAM / 0% busy /
no KFD owner. Current physical forward dispatches are 32,086 per C4 wave and
61,278 per C8 wave. The stateful Conv4 cut improves C4 about 1.87% over the prior
checkpoint and leaves C8 effectively flat; the much larger recurrent GDN state
path is the next useful batching target.

### Matched 75 GiB envelope — 27B

vLLM uses gpu-memory-utilization=0.78125 (80,530,636,800 configured bytes),
max-model-len=1024, max-num-seqs=8, BF16 and text-only optimized execution.
ZeroGravity uses the already-qualified explicit 75 GiB resident HIP path.

| Offered | vLLM tok/s | ZG HIP tok/s |
| ---: | ---: | ---: |
| 1 | 3.803 | 0.540921 |
| 4 | 9.917 | 0.536684 |
| 8 | 13.491 | 0.534072 |
| 16 | 13.533 | 0.530675 |
| 32 | 13.492 | 0.528366 |
| 64 | 13.461 | 0.529800 |

Every fresh vLLM request returns exact [248068, 198, 760]; the resident
ZeroGravity ladder is likewise exact/replay-stable/lane-invariant. X2 retires
to 274,452,480 B VRAM, 0% busy and no KFD owner after the vLLM run.

### X2 recovery and native admission — 24 Nov

All three resident models run again on the installed CLR7.2.4/glibc2.44
closure (runtime/driver70253211,RTC9.0); see CURRENT_HANDOFF for the temporary
process-local loader recipe. The locked development shell and pinned vLLM
provider are not currently available on X2. The following uses the original
SDK population benchmark, optimized non-LTO/codegen16, one warmup + two
timed waves. Native catalogue probe `11a44d60` measured the original envelopes;
selected policy `38f20ca3` removes the probe and rechecks smaller envelopes.

| Model | Pre-hoist C1, original envelope (GiB) | Output tok/s | Retained matched vLLM tok/s | Native modules | Native prepare delta (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B | 24 | 12.508 | 51.966 | 93 | 168.116 |
| 2B | 24 | 6.977 | 36.054 | 90 | 168.059 |
| 27B | 75 | 0.5392 | 3.803 | 95 | 168.153 |

The four-cycle native lifecycle observes a maximum ~194MB incremental VRAM;
complete native sets contain 2.37–2.49MB of load segments. Qualified integrated
gfx1151 now has a 1GiB opaque allowance instead of 8GiB, plus the unchanged
1GiB upper code bound. Actual reduced-envelope validation:

| Model | Total admitted GiB | Warm mean (ms) | Output tok/s | Native device charge (B) | Dispatches/request |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2B | 14 | 434.714 | 6.901 | 1,076,111,858 | 9,673 |
| 27B | 68 | 5,556.005 | 0.5400 | 1,076,230,179 | 36,741 |

Actual VRAM peaks remain ~4.54GB and ~56.43GB respectively, unchanged within
measurement variation: this is admission headroom, not a physical allocation
or throughput reduction. All cells return exact expected IDs, replay-stable,
lane-invariant, with zero failed quanta and original 259,768,320B idle VRAM/no
KFD owner after retirement.

Pre-hoist small-model cohort recheck at the original matched 24GiB envelope,
`38f20ca3`, configured width8, actual fused decode cohorts (two publications
per wave), no failed quanta:

| Offered | Pre-hoist ZG 0.8B | Retained vLLM 0.8B | Pre-hoist ZG 2B | Retained vLLM 2B |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 13.743 | 135.358 | 7.842 | 96.233 |
| 8 | 13.482 | 219.612 | 7.641 | 140.847 |

Both models pass all identical lanes, exact greedy IDs and replay, and
retire to original idle VRAM/KFD. Dispatches/wave31,794 at C4 and60,790 at
C8 for both.

### HIP hoisted projection — qualified gfx1151

Physical localization (`533c72c`, temporary observer removed) with 47+1
versus 47+16 for C1 and 47+1 versus 47+3 for C8: each side twice in ABBA
order, exact greedy prefix/replay. Summed serialized device events, not
end-to-end latency. Cached decode is mean difference divided by extra outputs.

| Model / offered | Prefill + first output (ms) | Projection GEMM (ms) | Cached decode step (ms) | Projection GEMM (ms) |
| --- | ---: | ---: | ---: | ---: |
| 0.8B C1 | 199.62 | 85.44 | 23.65 | 10.21 |
| 0.8B C8 | 1,589.56 | 680.35 | 87.68 | 31.04 |
| 2B C1 | 332.48 | 214.79 | 41.14 | 25.98 |

C8 prefill remains eight independent invocations (51,352 launches versus
6,419 at C1); cached decode cohorts cut the eight-client step to4,719
launches instead of8×1,627. GDN triangular prefill is the next individual
hotspot (32.83ms/C1,262.65ms/C8,33.01ms/2B C1). These are pre-selection
localization results.

Same-binary real-model ABBA `c1cd04f3`, two fresh loads per variant/model,
one warmup + two timed waves at each C1/C4/C8, same original47+3 prompt,
24GiB total, active8/configured width8. `99eb7990` selects the existing
hoisted traversal for both qualified integrated gfx1150/gfx1151 resident
policies (other paths unchanged).

| Model / offered | Canonical mean (ms) | Hoisted mean (ms) | Hoisted ZG tok/s | Retained matched vLLM tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0.8B C1 | 238.514 | 211.895 | 14.158 | 51.966 |
| 0.8B C4 | 872.431 | 765.040 | 15.685 | 135.358 |
| 0.8B C8 | 1,787.195 | 1,540.048 | 15.584 | 219.612 |
| 2B C1 | 420.655 | 388.041 | 7.731 | 36.054 |
| 2B C4 | 1,533.845 | 1,389.398 | 8.637 | 96.233 |
| 2B C8 | 3,153.334 | 2,848.838 | 8.424 | 140.847 |

All 48 timed waves plus warmups exact, lane-invariant and replay-stable;
unchanged dispatches9,673/31,794/60,790 per C1/4/8 wave, zero failed quanta,
clean original VRAM/KFD retirement. Every candidate timed wave beats the
fastest same-cell baseline. Warm mean latency falls7.75–13.83%.
Final source `99eb7990` (temporary switch/runner removed) physically passes
the unchanged original C1 benchmark:0.8B24GiB mean211.004ms,14.218tok/s,
and27B68GiB mean5,376.029ms,0.5580tok/s versus previous5,556.005ms.
The 27B single recheck is a correctness/residency canary, not a paired
performance claim. Exact expected IDs/replay, unchanged dispatches9,673/36,741,
zero failed quanta and original idle VRAM/no KFD owner.
No new vLLM execution or fresh paired comparison; at that checkpoint C8
gaps were~14.1x/~16.7x.

### Previous gfx1151 HIP checkpoint — guarded GDN triangular

`393d0f56` adds separately rounded guarded FP32 multiply-then-add with
the original widened fallback. Exact zero products preserve the stored
addend and IEEE zero sign. No change to the sequential 64-row solve,
four-way partial accumulation/reduction, status or scratch ownership.
Direct physical A/B (16 heads, six paired 16-launch windows per cell)
47 active rows padded to64:26.365→9.737ms (-63.1%);
64 active rows:17.217→9.162ms (-46.8%). Both complete output matrices match
finite bits and status, including padded zeros, signed zero/subnormal,
overflow/nonfinite cases and NaN classification. Existing scalar-body
regression passes both denormal-preserving and simulated flush modes.

Same-binary ABBA `cd86a965`, existing47+3 population benchmark,24GiB,
active8/configured cohort8, two fresh loads and four timed waves per
variant/cell. `4a5961da` selects guarded triangular only on qualified gfx1151;
other paths including the original reference qualifier retain canonical
arithmetic. Cold selection is immutable and shared by catalogue and launch.

| Model / offered | Previous mean (ms) | Guarded mean (ms) | Current ZG tok/s | Retained matched vLLM tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0.8B C1 | 211.801 | 191.113 | 15.697 | 51.966 |
| 0.8B C4 | 765.845 | 681.951 | 17.597 | 135.358 |
| 0.8B C8 | 1,545.560 | 1,378.619 | 17.409 | 219.612 |
| 2B C1 | 389.243 | 370.777 | 8.091 | 36.054 |
| 2B C4 | 1,386.046 | 1,302.572 | 9.213 | 96.233 |
| 2B C8 | 2,841.161 | 2,677.231 | 8.964 | 140.847 |

All six means improve4.74–10.95%, exact expected IDs, replay, lane
invariance, unchanged9,673/31,794/60,790 dispatches, zero failed quanta
and original retirement. Final `4a5961da` unchanged C1 benchmark passes
0.8B24GiB warm mean190.322ms,15.763tok/s, and27B68GiB warm mean5,301.120ms,
0.5659tok/s (correctness/residency canary, not paired performance evidence).
Expected IDs, replay, unchanged9,673/36,741 dispatches/request, zero failed
quanta, original idle VRAM259,768,320B and no KFD owners.
No new vLLM execution or fresh paired comparison.

### Current gfx1151 HIP path — aligned shared prefill

`2ed9c10f` extends the existing HIP cohort traversal and completion owner to
equal-frontier/equal-length 2..64-token prefill chunks with the same output
policy. Configured cohort cap 4/8 admits widths 2/4/8 with private state roots.
One-token prefill tails remain singleton. Projection input rows flatten
across sessions, terminal heads gather their last rows, and activation
slots/scratch grow only for the admitted cohort extent. Capacity refusal
keeps singleton fallback. `282a3437` / `2eee25fa` share stateless RMS,
sigmoid, multiply and SILU-multiply and write single-matrix projections
directly when lease roles permit; positional and stateful prefill work
remains per session.

The first untiled shared build produced exact outputs but mixed wall time:
C4/C8 mean0.8B659.131/1363.181ms,2B1227.278/2887.715ms.
`fd914f63` caps resident projection token tiles at128 (streamed operands
retain one whole-cohort traversal), reducing temporary projection extents
and recovering C8 locality. Existing full-row primitives remain reusable.

X2 actual public SDK, same canonical47+3 workload,24GiB,active8/cohort8,
one warmup plus two timed waves per cell. Previous means are the retained
guarded-triangular checkpoint, not fresh paired measurements:

| Model / offered | Previous mean (ms) | Current mean (ms) | Current ZG tok/s | Retained matched vLLM tok/s |
| --- | ---: | ---: | ---: | ---: |
| 0.8B C4 | 681.951 | 657.981 | 18.238 | 135.358 |
| 0.8B C8 | 1378.619 | 1283.333 | 18.701 | 219.612 |
| 2B C4 | 1302.572 | 1249.184 | 9.606 | 96.233 |
| 2B C8 | 2677.231 | 2531.391 | 9.481 | 140.847 |

All expected IDs/replay/lane invariance exact; three actual fused cohorts
per wave (prefill + two decode),29,564/55,695 dispatches versus
31,794/60,790 previously, zero failed quanta. Mean reductions3.5–6.9%.
C1 remains the previous checkpoint; no fresh vLLM or C1 run here.
`47b9f6f6` differential repeated on selected tiled build: distinct
0.8B prompts,64 state-only +17 terminal tokens, discarded terminal cohort
then exact replay,22,922,240 FP32 words bit-exact against singleton
state/logits. `74619a0b` public four-session 81-token distinct-prompt
regression observes actual state-only fusion and singleton-equivalent
output. All physical runs retire to259,768,320B idle VRAM, no KFD owners.
Final feature-boundary/CPU Clippy gates pass; full isolated check.sh
stops at the existing CPU cache-admission assertion.
Current C8 gaps versus retained vLLM remain~11.7x/~14.9x.
Next localize the selected shared-prefill path, especially remaining
per-session stateful work and projection throughput; do not infer a
speedup from fewer launches alone.

## A1 — Radeon 890M gfx1150 — local resident HIP comparison, 24 Nov

Separate local optimization cell, not a matched vLLM baseline: Qwen3.5-0.8B,
C1, 47-token prompt +16 output, context1024,14GiB admission. Same-binary ABBA
at `224085b1`, two fresh loads/variant, one warmup + four timed requests/load.

| Traversal | Warm mean | Timed range |
| --- | ---: | ---: |
| Canonical full-K64 | 924.5 ms | 885.3–997.5 ms |
| Hoisted packed indices | 830.2 ms | 806.5–849.6 ms |

10.2% lower mean request latency; exact greedy IDs/replay, 30,824 dispatches
unchanged, no failed quanta, clean source/session retirement and no added KFD
owners. Hoisted traversal selected for the qualified gfx1150 resident HIP path.
The retained matched vLLM tables above are unchanged.

## What this baseline says

1. HIP decode cohorts now share projections, row-wise activation/QK/rotary work
   and the 18 GDN layers' Conv4 private-state update while retaining independent
   StateRoot/publication authority. Conv4 is exact but only modestly moves wall time;
   X2 now also shares aligned prefill projections and stateless operators,
   using 128-token resident projection tiles. Stateful prefill work remains
   private per session. Measure remaining shared-path costs before expanding
   the stateful consumers.
2. Batching is not the whole HIP gap. C1 is already substantially behind
   vLLM on 0.8B, 2B and especially 27B, so singleton kernel/execution efficiency
   remains independently important.
3. CUDA fused correctness comes before CUDA scaling work. C4+ performance
   numbers cannot become accepted comparisons until identical lanes agree.
4. 27B L5 streaming is a distinct memory-constrained mode. It is expected
   to be orders slower than resident X2 execution; use it to optimize SSD/source
   streaming mechanics, not to judge resident GPU arithmetic.
5. Start new optimization work from these rows only. Do not resurrect historical
   eager-vLLM, Podman, old provider, or superseded microbenchmark numbers.
