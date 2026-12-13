# 10 Dec — fresh real-workload ROCm/vLLM baseline and physical attribution

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Runtime 4278f453 (selected R512 singleton, exact wider projection tails,
paged QK, scratch-bounded GDN lane tiles). This is a measurement checkpoint,
not a runtime selection. See [workload policy and historical retests](REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)
and [owning X2 queue](../TODO.md).
L5 authored run-local diagnostic scripts, X2 executed; original approved
cached sources, no new acquisition or host/budget policy changes.

## Primary matched HTTP refresh: original Qwen3.5-2B BF16

X2 gfx1151, native ROCm7.2.4, pinned vLLM0.33.0 ROCm7.2.
Both use independently verified original source/tokenizer and identical
frozen real prompts, raw completions, greedy natural EOS, no prefix reuse.
Context18432, native24GiB device/16GiB host, vLLM0.25 of 96GiB partition;
max sequences1 or8. Native actual C1 R512/page128, C8 R64/page128.
vLLM default optimized compilation and graph capture enabled,
chunked prefill max_num_batched_tokens8192; ROCm custom paged decode
falls back to Triton on this host as in provider log, not eager mode.
One fresh process per provider/active cell, one distinct warmup per profile
(up to8 output tokens); three successive distinct prompts per C1 cell,
eight concurrent distinct prompts per C8 cell. Caps8/128/128/256/64/64
in Micro/Short/Everyday/Standard/Extended/Long order. Extended/Long
explicitly bounded to64 for rapid real-context comparison, not full256.
One sample population per cell, not a repeated ABBA acceptance.
All132 requests complete, 66 pairs match actual prompt hashes, input
usage and output caps; native provider-bound complete IDs, zero native
cohort admission refusals; all4 processes retire.

|C|Profile|ZG p95 TTFT s|vLLM p95 TTFT s|ZG tok/s|vLLM tok/s|ZG/vLLM output tokens|ZG forward dispatches|
|---:|---|---:|---:|---:|---:|---|---:|
|1|Micro|.032144|.037624|42.5464|46.7783|24/24|10707|
|1|Short|.043061|.051958|44.4271|50.4040|156/162|64041|
|1|Everyday|.201883|.164919|41.3414|42.6842|260/275|119962|
|1|Standard|.433604|.401713|39.4419|36.2762|404/428|197068|
|1|Extended|2.238371|2.281953|16.9307|13.0919|192/192|237684|
|1|Long|6.422316|5.301059|7.9627|6.8951|192/192|418083|
|8|Micro|.078444|.101123|238.6283|206.4917|64/64|3522|
|8|Short|.475230|.168028|153.3942|209.1481|530/521|56377|
|8|Everyday|1.925094|1.802696|111.6122|133.0569|780/776|101780|
|8|Standard|3.916934|3.814299|105.4188|105.5543|1245/1298|153885|
|8|Extended|20.927591|22.951545|21.6432|18.8445|511/512|181071|
|8|Long|57.830603|45.446034|8.2611|9.8686|512/512|397642|

Rates are actual completion tokens divided by the offered window, including
prefill and delivery, not decode-only TPS. Different natural output lengths
are preserved. Existing per-request length guard (max(2,20% of maximum))
fails C1 Standard, C8 Everyday and Standard; their raw rates are descriptive,
not strict matched-work speed ratios. C1 Extended/Long and C8 Long have
equal output counts on every paired request, C8 Extended differs by one
token. No claim of cross-provider bitwise correctness or identical text.
C1 Extended native TTFT.981x, rate1.293x; Long TTFT1.212x, rate1.155x.
C8 Extended TTFT.912x, rate1.148x; Long TTFT1.273x, rate.837x.
C8 Short TTFT2.828x and rate.733x remain a separate small-request gap.
Actual native C1 individual token delivery p95 ITL for Extended/Long
26.94/28.14ms. vLLM did not expose comparable individual-ID wire events;
its SSE content-chunk p95 42.15/65.14ms is not true ITL and is not used as
a like-for-like token-commit speed claim.

Native actual model upper C1 7304397748B/C8 10662499488B;
host upper15026881308/15324855104B. Same configured context and device
budget, not a claim of identical physical reserved KV cache. Prior runtime
measurements with other caps or population sizes remain historical.

Raw X2 tmp/zg-refresh-20261210/{matrix.jsonl,primary.log,
singleton-2b-ctx18432-a1-*,cohort8-2b-ctx18432-a8-*}, including full per-request
samples and provider lifecycle/logs. L5-authored run.py/replay.sh and
source tokenizer recheck. No new permanent test fixture.

## Current native physical attribution

Rebuild only the run-local public SDK trace harness against 4278f453;
no production instrumentation or runtime mutation. CLI rocprof startup
previously failed, so use the known SDK route; actual native paged
capability (None observation support, page128/append512 or64) verified
in original SDK lifecycle. ROCm profiler7.2.3 records kernel/copy/HIP
runtime API on native7.2.4. Same warmed prompts, context18432, cap64;
one request at C1 (first HTTP prompt), eight at C8. Profile-specific
warmup excluded by CLOCK_MONOTONIC window. All four measured waves,
all18 requests and original model shutdowns pass. C1 first and C8
Extended outputs exactly match corresponding fresh HTTP IDs; C8 Long
4/8 match, same397642 dispatches, same output512. Existing shape/order
sensitivity not reclassified as a candidate fault or same-history proof.
No claim of profiled HTTP latency; trace instrumentation and SDK path
differ from uninstrumented HTTP.

|Metric (seconds except counts)|C1 Extended|C1 Long|C8 Extended|C8 Long|
|---|---:|---:|---:|---:|
|Window|3.810498|8.842898|23.579741|61.709376|
|Device active union (kernel+copy)|3.377155|7.294866|19.276715|50.977997|
|Device inactive/gap|.433343|1.548032|4.303026|10.731379|
|Physical kernel records|91770|163637|200460|433679|
|Forward dispatches|79515|139947|181071|397642|
|QK|.437846|1.755895|3.926774|14.694934|
|PV|.222908|1.090790|1.744386|8.486565|
|Normalization|.126501|.452754|.914729|3.397755|
|FFN projections + activation|.979117|1.430682|4.796178|9.293363|
|Other projections/packing|.894890|1.202782|3.111272|5.782686|
|GDN preparation/solve|.287077|.593195|1.409311|2.776725|
|GDN ordered carry/output|.148256|.247582|1.568769|2.998154|
|RMS/residual|.126232|.225293|.787377|1.533840|
|Shared sigmoid/multiply|.082297|.161164|.527641|1.047401|
|Convolution|.054920|.105262|.377488|.736583|
|Rotary/input-QK norm|.007745|.015684|.056889|.116554|
|Page append|.001991|.003330|.011593|.019055|
|Q packing|.000929|.001856|.015902|.039656|
|Shared device copy|.001714|.002278|.012393|.026809|
|Other/readout|.004731|.006363|.016040|.026991|

Stage classification uses actual kernel names and adjacent
projection/activation sequence, not identical provider fusion boundaries.
HIP API union 2.845/5.023/14.666/39.240s inclusive of overlap.
C8 Long kernel launch APIs12.256s, event synchronize26.239s,
HtoD enqueue.385s (includes table and other transfers), not additive
to GPU time. Gap10.731s is not proven scheduler or binding CPU time.
Largest C8 Long individual kernel is paged packed QK13.014s
(28728 dispatches); temporal PV7.529s, probability_rows3.113s.
Aggregate attention QK/PV/normalization26.579s (52.1% device work),
combined FFN/other projections15.076s (29.6%).
At8K C8 combined projection7.907s, attention6.586s.
C1 8K projection1.874s, attention.787s; C1 Long attention3.299s,
projection2.633s. Current data supports optimizing attention's
scaling and exact tiled QK/PV first, then projection/FFN.
Compared with earlier C8 Long diagnostic QK16.794s, current14.695s
is consistent with selected QK improvement, not a new strict
matched-history A/B. Both native SDK traces retire with full original
lifecycle checks; overlays reverted before actual GPU work.
Raw native-c1/native-c8 run.log, trace CSVs and summary.jsonl in
tmp/zg-refresh-20261210; trace.patch and trace-summary.py on L5/X2.

### Fresh vLLM physical comparison (diagnostic, not HTTP)

Pinned vLLM0.33.0 optimized offline LLM, graph/compilation enabled,
same original C8 Extended/Long input IDs, context18432, cap64,
same24GiB utilization target and no prefix caching.
Important: offline default max_num_batched_tokens16384, HTTP8192;
do not conflate the schedules or claim identical physical allocations.
Both waves complete all8x64 outputs and engine shuts down, physical idle.
Kernel/copy traces, same CLOCK_MONOTONIC windows, graph child records
counted as actual GPU events (not host submissions). Name-based groups,
fused provider boundaries differ.

|Metric|vLLM C8 Extended|vLLM C8 Long|
|---|---:|---:|
|Window s|25.045655|54.715065|
|Device active union s|24.914828|54.552200|
|Device gap s|.130826|.162864|
|Kernel records|28211|30446|
|Attention-name kernels s|7.802059|21.778148|
|Projection-name kernels s|7.726128|13.683284|
|GDN-name kernels s|4.960429|10.180103|
|Convolution + fused preparation s|3.496821|7.102143|
|Normalization-name kernels s|.437702|.849617|
|Other/fused s|.491756|.958964|

C8 Long native device-active50.978s vs offline vLLM54.552s,
but native wall61.709s vs54.715s. Native10.731s gap vs.163s.
Native QK/PV/normalization26.579s vs vLLM attention-name21.778s;
vLLM _fwd_kernel16.543s and paged_attention_2d5.208s.
Native aggregate GPU work competitive; dispatch/synchronization
and host gaps are now a major end-to-end priority, not merely a
kernel-count objective. This does NOT prove exact CPU attribution,
graph speedup, equivalent numerical arithmetic or a strict provider
stage comparison. Offline vLLM raw tmp/zg-refresh-20261210/vllm-c8/
run.log, trace CSVs, summary.jsonl; all physical owners retired.

## Additional actual singleton model coverage

0.8B context18432, same native24GiB device/16GiB host envelope,
native R128, vLLM .25 device utilization, three distinct prompts per
profile; same caps8/128/128/256/64/64 and no prefix reuse. Source IDs
and tokenizer inputs verified separately; both providers retire.
All36 measured requests complete,18 matching input/cap pairs.

|Profile|ZG p95 TTFT s|vLLM p95 TTFT s|ZG tok/s|vLLM tok/s|ZG/vLLM output tokens|ZG forward dispatches|
|---|---:|---:|---:|---:|---:|---:|
|Micro|.021888|.031806|60.2352|90.4016|24/24|12981|
|Short|.028661|.033901|62.2013|112.4177|172/169|87918|
|Everyday|.200423|.091360|51.4909|83.9854|262/262|158199|
|Standard|.436008|.262653|47.4060|64.5211|598/590|354303|
|Extended|2.344492|1.800859|15.4582|17.2224|192/192|339288|
|Long|6.635009|4.341722|6.3709|8.3967|192/192|601011|

Everyday fails per-request output length guard despite equal aggregate
tokens. Micro/Extended/Long equal per-request counts. No matched
0.8B physical attribution in this refresh; fixed-cost/region opportunity
is a hypothesis, not a proven stage bottleneck. R512 selection remains
scoped to the exact previously qualified 2B source/provider geometry.
0.8B R128 needs independent geometry/state qualification before widening.
Raw X2 singleton-08-ctx18432-a1-* in same refresh directory.

27B original BF16, context2560, C1 native R128, 75GiB device target
and existing native16GiB host limit. vLLM same 75/96 device utilization.
One distinct prompt per cell; own original tokenizer verified, same
actual input/cap between providers in complete pairs. Micro/Short
caps8/128, Everyday/Standard64. No 8K/16K admission attempted:
beyond current qualified context envelope (historical context4096
host refusal). Native four complete; vLLM first three complete;
Standard timed out under the remaining bounded campaign deadline
(0 completed), not an admission refusal or throughput measurement.
Both processes retire.

|Profile|ZG p95 TTFT s|vLLM p95 TTFT s|ZG tok/s|vLLM tok/s|ZG/vLLM output tokens|ZG forward dispatches|
|---|---:|---:|---:|---:|---:|---:|
|Micro|.309783|.320082|3.8495|3.8095|8/8|9281|
|Short|.402365|.379547|3.8642|3.7955|74/75|76489|
|Everyday|3.301635|2.106801|3.2507|3.3591|64/64|91174|
|Standard|6.764296|incomplete|2.6785|incomplete|64/—|121982|

All three completed pairs pass length guard. Single observations, not
repeatability claim. Raw X2 singleton-27b-ctx2560-a1-*, secondary.log.
Across complete HTTP campaign 175/176 requests complete,87 input/cap
pairs,43 complete provider cells of44 offered. Additional model/width
cross-product (including 0.8B/27B C8 and wider 2B) not refreshed.
Do not treat older cells as current. Raw pairs.txt retains exact
counts/guards.

## Trace-gap intersection: host-side localization

Compute union of device kernel/copy intervals and intersect complement
with recorded HIP API intervals; no double counting overlapped APIs.
Correlate immediately preceding rocCLR copy kernels and HtoD async
calls before Q packing/paged scores as table-transfer candidates.
Not exhaustive binding cost or proof of scheduler attribution.

|Cell|Device gap s|Inside recorded HIP s|Outside HIP s|Correlated copies|Device transfer s|Enqueue API s|
|---|---:|---:|---:|---:|---:|---:|
|C1 Extended|.433343|.194292|.239051|496|.000709|.012309|
|C1 Long|1.548032|.440602|1.107430|575|.000946|.009642|
|C8 Extended|4.303026|.616945|3.686082|4268|.007058|.122990|
|C8 Long|10.731379|1.427790|9.303589|10060|.019164|.348060|

C8 Long gap intersections include event synchronize .981s,
module launch .335s, extended module launch .053s. Outside recorded
HIP API is 86.7% of total gaps, not necessarily CPU busy time;
includes scheduler, queue/host work, non-HIP calls, waits, tracing
overhead. Prioritize measuring original worker/submission and prepared
cache lookup/launch, host page-address construction/alias validation
and guard lifetime separately. Small correlated transfer times alone
do not establish cheap table construction or justify bypassing guards.
Trace raw native-c{1,8}/gaps.jsonl, L5/X2 gaps.py.

Next X2-07/08/09: retain exact attention reduction and page ownership,
screen QK/PV scaling, instrument actual host stages against these
gaps, then qualify stable prepared-native HIP capture legality using
original ownership/retirement mechanisms (current vendor
graph_prepare/begin_capture explicitly refuse active native cache).
No guard removal, no claimed graph speedup. At 8K prioritize
projection/FFN geometry after host gap localization. 0.8B fixed cost
and wider region independent qualification remain open. No new
runtime changes this measurement checkpoint. All owned jobs retired
and acknowledged; X2 no KFD owners, GPU busy0, VRAM250830848B.

## Follow-up: actual host submission and page binding (10 Dec)

Runtime remains 4278f453. Run-local SDK counter overlays only, built and
reversed on X2 from L5-authored patches. Original Qwen3.5-2B C8,
R64/page128/context18432, 24GiB device/16GiB host, eight distinct inputs
per profile, cap64, original native cache and exact greedy path. One warmup
per profile; no rocprof in these timing runs. SDK windows, not HTTP TTFT.
Counters are elapsed inclusive host spans, not CPU utilization, and nested
spans overlap. Do not add them to each other or to device-active time.

### Ordered enqueue A/B: caller versus device actor

A original caller; B same diagnostic binary, resident operands and rocBLAS
workspace only, one ordered enqueue closure around the original cohort
body. Nested calls execute inline on the original device actor rather than
external blocking handoffs. No graph, no altered math/dispatch/retirement.
The diagnostic temporarily polls the resident body once, refusing
unexpected suspension; this is not a production async design.

|Profile|A window s|B window s|Forward dispatches each|Outputs each|Paired IDs|
|---|---:|---:|---:|---:|---:|
|Everyday|4.330717|4.333139|59746|497|8/8|
|Standard|5.776166|5.744596|62117|512|8/8|
|Extended|23.421680|23.508344|181071|511|8/8|
|Long|61.388159|61.374354|397642|512|8/8|

All 64 measured requests, 32/32 paired output sequences exact, both SDK
retirement tests pass. Single paired observation per profile; changes
+.056%/-.547%/+.370%/-.022%, neutral. Do not select actor-only placement
or generalize the temporary poll-once wrapper. Reuse existing ordered
enqueue infrastructure if a later candidate has a measured benefit.

|Profile|A external blocking calls|B external blocking calls|A external wall s|A task s|A bind calls|A bind wall s|A bind actor s|
|---|---:|---:|---:|---:|---:|---:|---:|
|Everyday|5351|1325|.513852|.044955|744|.328802|.010064|
|Standard|8294|1190|.938694|.128505|636|.295506|.033926|
|Extended|31738|1786|7.301925|3.436996|3942|4.469157|3.026844|
|Long|65771|2669|22.931373|13.467623|10290|17.797487|12.677686|

B Long external wall27.211804s/task25.663832s now include whole
cohort scopes; nested blocking63441/14.317866s/task14.299216s;
B bind14.598006s inclusive/13.536803s on actor. B Extended bind
3.539378s/3.223903s. These counters change scope as placement changes;
external wall minus task includes queue drain, scheduling and handoff,
not just channel cost. Eliminating 95.9% of Long external blocking calls
did not improve the end-to-end window.

### Page-binding substage localization

Separate original-placement diagnostic with subspans inside the actual
HIP actor's bind_read_addresses, no semantic changes. Extended23.318302s,
Long60.890046s, same dispatch/output counts as A and all16/16 ID
sequences match A. SDK test passes. Instrumentation and one observation
per profile, not an improvement claim.

|Stage|Extended s (3942 calls)|Long s (10290 calls)|
|---|---:|---:|
|Caller binding inclusive|4.337275|17.861410|
|Actor binding inclusive|2.854619|12.687849|
|Native/extent/written checks|.057344|.207710|
|Command/stream/target resolution|.003207|.008388|
|CPU staging reserve|.007259|.018871|
|Page resource/address/range construction|.081909|.255389|
|Sort and disjoint physical ranges|.015518|.065846|
|Touched pages and guards|.019476|.057861|
|write_to_gpu inclusive|2.652243|12.022429|

write_to_gpu accounts for 92.9%/94.8% of actor binding elapsed
time. Remaining Long actor binding .665420s; pairwise_disjoint_extension
1.324780s, require_accesses .935962s across the broader window, neither
a reason to weaken validation. Earlier rocprof correlated Long table
copies .019s device/.348s inclusive HtoD enqueue API in a separate run.
Do not subtract timings across runs or call all12.022s avoidable CPU work.

Read actual cubecl-server 0.11.0 Command::write_to_gpu and PendingDropQueue
implementation: after issuing the copy, retain Bytes in staging queue;
on threshold rotate batches, synchronously wait on previous fence, retain
unknown-completion bytes, record next fence. Thus copy-path time includes
real device completion waits, not merely transfer bytes/address work.
HIP stream.rs explicitly sets max_bytes_count16 for integrated GPUs and
64 otherwise, with documented intermittent hangs at32 for APUs. Keep that
stability policy unchanged; do not raise count/byte limits, bypass drops,
raw-address guards or prepared capture rejection to improve a timing.
This diagnostic did not measure fence wait exclusively.

Next: isolate staging-fence wait versus actual upload using scoped event
timing, then screen a bounded coalesced/flight-owned table staging path
only if it preserves the same completion and stability requirements.
Use original physical allocation/alias checks, exact per-layer views,
immutable staging until actual consumer completion, explicit pacing no
weaker than existing policy and original flight retention on errors.
Test whether fewer staging rotations actually reduce device gaps and
HTTP TTFT/throughput; no predicted12s win. Keep QK/PV work independent;
do not select graph replay while native-cache capture remains illegal.

Raw X2 tmp/zg-host-enqueue/{A,B,detail}/run.log, A.log,B.log,detail.log,
build.log,build-detail.log. L5 tmp/zg-host-enqueue/{prepare.py,
prepare-detail.py,actor-screen.patch,detail.patch,build.sh,build-detail.sh,
run.sh}; run-local only. Initial diagnostic compilation needed temporary
probe reexport and ordered-enqueue cfg fix; both failed build jobs
reversed/acknowledged, final builds pass. No tracked runtime mutation,
no runtime gate rerun for this documentation checkpoint. All owned jobs
retired and acknowledged; X2 clean, no KFD owners, busy0, VRAM250830848B.
## Follow-up: staging fences and coalesced serial tables (10 Dec)

Accepted runtime4278f453 / checkpoint6c5925b4. Real native2B C8
R64/page128/context18432, 24GiB device/16GiB host, original corpus
Standard/Extended/Long cap64, original greedy path. Same run-local SDK
binary, caller placement, A original binding and B coalesced table
when the full grouped score tile does not fit. Nested table-upload
scoped probe measures actual HIP event_wait and driver copy calls;
wall time includes overlapping GPU work and instrumentation.

|Profile|A SDK s|B SDK s|Forward dispatch A/B|Output tokens each|Paired IDs|
|---|---:|---:|---:|---:|---:|
|Standard|5.476587|5.478696|62117/62117|512|8/8|
|Extended|23.360508|23.478403|181071/178383|511|8/8|
|Long|61.015034|61.276536|397642/389632|512|8/8|

Both SDK lifecycle/retirement checks pass, all48 requests and24 matched
ID sequences exact. No same-history state claim from output alone.
One paired sample per profile; +.039/+.505/+.429% elapsed, essentially
flat. Standard full grouped fit remains unchanged.

|Table-upload attribution|Extended A|Extended B|Long A|Long B|
|---|---:|---:|---:|---:|
|Bindings|3942|1254|10290|2280|
|Actor binding s|3.017120|.213070|12.547778|.627151|
|write_to_gpu s|2.812125|.023287|11.882244|.047071|
|Scoped fence waits|260|100|646|176|
|Fence wait s|2.764592|.000437|11.725293|.001022|
|Driver copy s|.041856|.020523|.141357|.040846|

Thus fence waits account for98.3/98.7% of original8K/16K upload-path
wall time, not raw transfers. Coalescing almost eliminates those
blocking waits, but they mostly overlap real GPU work and are not
an equal-sized end-to-end optimization. It moves work into other
queue/completion intervals. Don't count the disappeared wait time
as saved request latency.

Implementation screen: same layer, after private append and original
flight access/host validation, existing prepared combined address table
fits all members even when score tile doesn't. Bind one original table
and retain all original page guards and transfer staging; serially
consume member-specific key/value slices and the original singleton
query, output, score and packed-Q scratch. No regrouped QK/PV,
new arithmetic, extra persistent allocation, capture, increased
staging count/byte limit, or removal of transfer-fence safety.
One coalesced copy covers at most the admitted eight-member table
(4096 address entries bound); grouped-fit path and table-refusal
fallback unchanged. Transfer count/interval between staging rotations
changes; don't equate unchanged configured16 limit with proof of
identical device occupancy or universal hardware stability.
Original actual flight completion, all physical buffer/alias/guard
checks, deferred drop queue and ordinary fault path retained.

Raw X2 tmp/zg-table-coalesce/{A,B}/run.log, A.log,B.log,
build-screen.log; L5-authored candidate.patch, screen.patch,
fence.patch. Temporary overlays reversed before execution.

Clean release BA: exact candidate two-file patch, no counters or runtime
knobs; original control retained from4278f453. Same real Standard/
Extended/Long cap64 C8, resource/actual width counts unchanged.
All48 requests complete and24/24 matched IDs/prompt/usage/finish exact;
both processes retire.

|Profile|A TTFT s|B TTFT s|A tok/s|B tok/s|Dispatch A/B|
|---|---:|---:|---:|---:|---:|
|Standard|3.632590|3.609924|92.9291|93.2154|62117/62117|
|Extended|20.869036|20.896361|21.7283|21.7052|181071/178383|
|Long|57.268438|57.005708|8.3375|8.3696|397642/389632|

Long TTFT-.459%, rate+.385%; Extended TTFT+.131%, rate-.106%;
Standard unaffected route (small noise). Neutral clean result; no
repeatable net win established. Raw X2 clean-serving/, clean-ba.log,
build-clean.log. Candidate remains local and unselected while checking
actual device gaps, not rejected for a small-context cost.

Matched physical SDK Long A/B, same diagnostic binary and rocprof
kernel/copy/HIP API windows, original cap64/8 inputs. Both complete,
8/8 output sequences exact and lifecycle retirement pass.

|Metric|A|B|
|---|---:|---:|
|Window s|61.887010|61.556092|
|Physical kernel records|434293|426283|
|Device active union s|50.653869|50.642674|
|Device gap s|11.233140|10.913418|
|Gap inside HIP API s|1.559754|1.437770|
|Gap outside HIP API s|9.673386|9.475648|
|QK s|14.637025|14.634008|
|PV s|8.281259|8.282992|
|Normalization s|3.388801|3.392583|
|Correlated table transfers device s|.019677|.004484|

Actual active time/stage math essentially unchanged. Reduced idle
.319723s in one traced pair, not repeatable uninstrumented gain.
Both arms maintain actual original fit and retirement. No new
persistent or flight-specific staging arena, no changed queue limit.
The tested approach coalesces within the existing staging owner, not
a replacement of the staging retirement protocol.

**Important new localization:** in A,318 gaps >=10ms total8.902218s;
in B,326 total8.692191s. Gaps >=1ms whose immediately adjacent
device records are rocCLR copyBuffer correlated to DtoH then HtoD:
379 intervals,9.122128s A /8.836202s B. Around81% of total idle time,
strong evidence for flight/readback-to-next-submit boundary costs,
not inter-kernel launch starvation. This is adjacent-device-event
classification, not causal CPU attribution or proof every such gap
is a full cohort boundary. Retain one-device-stream math/ownership
and investigate next flight materialization, private root/COW planning,
access construction, physical ledger, retirement/publication and
scheduler overhead. Do not remove the required readback or publish
before original completion.

Raw X2 trace-A/trace-B/{run.log,summary.jsonl,gaps.jsonl,bands.json,
long-gaps.json,trace*csv}; L5-authored gap-bands.py, long-gaps.py,
profile.sh reuse original trace-summary/gaps helpers.

Disposition: preserve the [coalesced serial-table candidate](rocm-long-attention-2026-12-10/coalesced-serial-tables.patch)
as exact tested source bytes for subsequent composable staging/capture
work. Not selected: no repeatable end-to-end speedup in the SDK, clean
HTTP and physical diagnostic scopes. No large small-context trade-off
or observed numerical failure. State-domain differential not run for
this unselected implementation; actual48+48+16 requests/56 pairs
exact and all six processes retire, no proof beyond tested scopes.
Do not blindly reapply it or raise integrated staging limits. Revisit
when a stable capture/table layout or materially reduced device
compute creates a new submission bottleneck; consider combining
actor-local enqueue only with an actual measured new residual.

### Actual flight-boundary attribution

Final run-local accepted-path SDK/rocprof Long trace (no table
candidate, no prior host counters) records every cohort's disjoint
elapsed host stages, immediately before first status write and after
original readback. All339 actual cohort calls have matching
BIND/PRE/BODY_PRE/READY/POST/COMMIT records; singleton tails excluded.
All8 output IDs sequences exact to trace-A,397642 dispatches,
window61.511538s/device-active50.374831s/gaps11.136708s.
Original retirement passes. No claim of strict exclusive idle
intersection from these host laps or that each duration is avoidable.

|Stage|Total s|
|---|---:|
|Bind/reader scope/materialize|.573001|
|Initial inner geometry/root validation|.002010|
|Validate domains/begin attempts|.090598|
|Allocation lock/private candidate planning|.888796|
|Clone bindings/cohort workspace/packets|1.613845|
|Queue ticket/workspace acquisition|.006610|
|Validate cohort states/collect and dedupe accesses|1.441455|
|Begin original submission/ledger/scopes|1.387693|
|Body-entry state/access/native checks|1.139294|
|Ready after physical readback|.350135|
|Finish slot and build prepared domains|.236170|
|Commit/publication|.448187|

Pre-body through first write7.143302s, post-readback/commit1.034492s,
combined8.177794s across measured cohort calls. Validation/access/
submission/body-entry group3.968442s; candidates and workspace
2.502641s. At base0..2047 mean inner pre stages (candidate/workspace/
access/submit) .793/.933/1.578/1.338ms; at8192..15999
4.424/7.467/6.501/5.855ms, body-entry1.940→3.804ms.
Binding ~2ms for prefill, not dominant. Queue wait only .006610s.
Actual source hip_cohort.rs validates state before submission,
then text_execution/cohort.rs reconstructs and validates states,
checks root disjointness and all exact flight accesses again.
Next target reuse a borrowed validated invocation/state/access plan
with original authority and rechecks at actual mutation boundaries;
price/measure candidate lease and workspace lifecycle, reuse immutable
page/access metadata and prevalidated plans, remove only demonstrated
duplicate construction, not validation/fencing. No early publication,
unchecked aliasing or relaxed generation/lease identity. Work across
X2-07/08/09: boundary path first, then exact QK/PV device work.
Do not expect further generic actor/transfer changes alone to close
the gap. Original staging policy unchanged and capture still refused.
Raw X2 boundary/{run.log,laps.txt,summary.jsonl,trace*csv},
L5/X2 boundary.patch and boundary-summary.py. This is a measurement
checkpoint, no new runtime selection, no full workspace gate.
All seven physical/serving processes retire, all owned jobs acknowledged,
X2 clean idle, VRAM250830848B, no KFD owners.
## Follow-up: borrowed cohort validation and one physical union proof (10 Dec)

Starting runtime4278f453, measurement checkpointc269dae7. Previous
interrupted job07ea2db0 completed: retained build.log/abba.log, all
four complete serving directories and retired process records, clean
X2 main and idle GPU; job spool expired by recovery. Recovered exact
L5/X2 candidate.patch (sha256 adccbec00fa788e67e2edbfeaa2f924a79f08551cbc03bf9ac53262e96af4a1b).
No rerun of completed benchmark.

Original source2B native C8 R64/page128/context18432, device24GiB/
host16GiB; actual same four real workloads and cap64, fresh ABBA
processes, no diagnostic runtime switch. One borrowed prepared
cohort owns its original Cold Arc, actual immutable invocation/state
bindings, validated state maps and exact transient buffer owners.
Validate source topology, phase/causal/geometry, expected domains,
physical layout/role/service/source/generation and initialization
once during preparation. Preserve aggregate direct host admission,
prove complete cold workspace/root/extra scratch disjointness once
before submission (supersedes redundant individual subset sorts).
Recheck exact original owner and actual armed-flight lease/access
coverage at launch; original ledger, scope retention, feedback,
completion/publication and fault quarantine unchanged. Borrowed
proof cannot swap input or state bindings across calls. No new
persistent cache, changed arithmetic, kernels, allocation sizes,
staging policy, graph legality, or source/model selector. Singleton
state validation retains original complete alias proof using the
shared state-collection helper.

|Profile|A TTFT s|B TTFT s|A tok/s|B tok/s|Forward dispatches each|Output each|
|---|---:|---:|---:|---:|---:|---:|
|Everyday|1.918168|1.923447|114.76310|115.52340|59746|497|
|Standard|3.773210|3.741667|90.14340|91.40450|62117|512|
|Extended|20.856747|20.591888|21.76130|22.08685|181071|511|
|Long|57.197995|56.603787|8.34530|8.44765|397642|512|

Means of two per-wave p95 TTFT/rates per arm. TTFT +.275/-.836/
-1.270/-1.039%, rate+.662/+1.399/+1.496/+1.226%. Both B rates
beat both A in all four cells; actual dispatches unchanged.
All128 measured requests complete; all four providers retire.
Paired Everyday/Standard/Extended 48/48 exact IDs/prompt/usage/
finish; Long5/8 and8/8 (61/64 paired overall). A/A8/8 Long,
B/B5/8. First Long B differs lanes3/4/7 from both controls; lane4
has matching visible producer frontier/cohort history, others
not. Prior baseline shape sensitivity is relevant but not sufficient
to infer correctness. Ordered actual-call replay and complete-state
witness pending; no production selection from output alone.
Raw X2 tmp/zg-flight-plan/{build.log,abba.log,serving/,candidate-cli,
cli-build.json}, L5 candidate.patch/prepare.py/build.sh/bench.py.
No new vLLM comparison, wider model/host claim, or new fit envelope.

### Actual physical qualification on the current runtime

Reused original fixed-shape C8 Long witness, eight distinct real
prompts truncated16017,250x64+17 and next decode, actual original
R64/page128/context18432/24GiB/16GiB. All48 complete state/readout
digests exact across both arms at frontiers1024/4096/8192/16000/
16017/16018; withheld terminal preserves prior bindings; following
full-logit decode exact. Both model lifecycles retire (94.04/92.81s
including cold/readback, not serving speed). Parsed all48 markers
including first test-line-prefixed record.

Actual SDK Long normal/reverse member-order traces, same eight
original ragged prompts/cap64. All760 ordered physical calls
(380 each matched wave), complete membership/frontiers/row counts/
readout and all16 matched output sequences exact. Same397642
dispatches per wave, all32 actual requests complete, both original
SDK retirement checks pass. Reversing arrival order changes the
same five output sequences in each arm, lanes0/1/2/4/6. Establishes
existing order sensitivity and exact same-history evidence for this
candidate; original untraced HTTP histories not retrospectively
recovered, no universal shape-invariance claim (X2-09 remains open).
Select tested borrowed plan, no new numerical selector or
workload-specific policy. L5 applied exact measured patch; residual
trace below and all13 assembled workspace phases pass
(L5 tmp/zg-flight-plan/full-gate.log).
Raw X2 tmp/zg-flight-plan/{qualify.log,state-{A,B}.log,A.log,B.log,
compare.txt}; temporary trace/witness patches and qualify.sh authored
on L5. No permanent diagnostics or new elaborate fixtures.

### Residual flight-boundary trace

Same accepted-path C8 Long SDK/rocprof boundary diagnostic adapted
to the selected source (proof moved into workspace/buffer preparation).
All339 actual cohort laps present, all8 output sequences exact to
previous boundary trace, same397642 dispatches and434293 physical
kernel records. Original lifecycle/retirement passes. Separate traced
observations, not counterbalanced timing or an HTTP comparison.
Window61.511538→60.533089s, device active50.374831→50.552933s,
gaps11.136708→9.980156s (-10.39%).

|Boundary stage|Old s|New s|
|---|---:|---:|
|Bind/materialize|.573001|.548413|
|Initial geometry/root validation|.002010|.001773|
|Domains/attempts|.090598|.089283|
|Private candidate planning|.888796|.811194|
|Bindings/workspace/packets (new includes full proof)|1.613845|2.210256|
|Queue/workspace acquisition|.006610|.005993|
|State/access construction (new only access construction)|1.441455|.563890|
|Original submission/ledger/scopes|1.387693|1.431650|
|Body entry|1.139294|.395184|
|Ready after readback|.350135|.331611|
|Finish slot/prepared domains|.236170|.229238|
|Commit/publication|.448187|.440242|

Comparable grouped workspace/access/body-entry4.194594→3.169330s.
Pre-body7.143302→6.057636s, post1.034492→1.001091s, total
8.177794→7.058727s. Actual device gap falls1.156552s, consistent
with saved host work, not proof of strict exclusive causal timing.
Raw X2 tmp/zg-flight-plan/boundary/{run.log,laps.txt,summary.jsonl,
trace*csv}, L5-authored boundary.patch/profile-trace.patch/
build-boundary.sh/profile.sh. All owned physical jobs complete,
X2 clean idle250830848B, no KFD owners. No new GPU allocations or
runtime instrumentation in selected source.

Remaining priorities: split residual2.210s workspace/proof and1.432s
submission/ledger costs. Borrow candidate binding slices rather than
clone full state vectors; inspect per-member HybridCandidateBundle
access map + global dedupe + ledger index construction, preserve
whole-lease exact read/write authority and backing conflict/fault
checks. Existing page pool has one backing per physical page, so
do not presume quadratic alias-view scanning without measurement.
Measure candidate/workspace allocation and admission; use existing
proof/owners, not a persistent request- or root-specific cache.
Continue exact attention/projection device work independently.

## Follow-up: reuse borrowed state accesses throughout HIP cohort preparation (10 Dec)

Control fa45f8cf (also verified pushed upstream before this work).
Original2B native C8 R64/page128/context18432,24GiB device/16GiB
host, same frozen Everyday/Standard/Extended/Long real prompts,
cap64, clean release ABBA with four independently retired processes.

Borrow candidate binding slices rather than clone each StateBinding
vector. During existing state/topology validation, collect original
borrowed lease/access pairs, including the canonical direct append
read/write set, retaining the original candidate and Cold owners.
Physical union proof uses borrowed lease iterators with the same
service/identity/ledger/range checks. Reuse the resulting state
access list to submit and verify exact original armed-flight access,
instead of reconstructing per-member maps from the candidate bundles.
Distinct contiguous state planes use original prior Read/candidate
Write; direct paged appends retain their original complete access
set, including inherited reads and changed-page writes. Original
aggregate host admission, root and scratch disjointness, actual
submission ledger, native capability, ownership, initialization,
zero-suffix invalidation, fault and physical completion checks remain.
Common access dedupe stable-sorts by original lease ID and merges
duplicates in-place with the original allocation generation, bytes,
role and service equality checks; first owner retained, Write
dominates only within the same validated identity. No changed
ledger conflict checking or submission index in this slice.
No new cache, arithmetic, dispatch, allocation size or selector.
CUDA/other callers retain existing candidate-access producers;
common alias iterator/dedupe are shared, no new physical CUDA claim.

|Profile|A TTFT s|B TTFT s|A tok/s|B tok/s|Dispatches each|Outputs each|
|---|---:|---:|---:|---:|---:|---:|
|Everyday|1.912638|1.896899|115.89505|116.38860|59746|497|
|Standard|3.720643|3.702364|92.23490|92.73120|62117|512|
|Extended|20.516244|20.435998|22.15420|22.22315|181071|511|
|Long|56.320380|56.183882|8.48655|8.51920|397642|512|

Means of two measured p95 TTFT/rates per arm. TTFT -.823/-.491/
-.391/-.242%, rate+.426/+.538/+.311/+.385%; small positive average
across all four, overlapping individual samples in some cells, no
statistical or general speedup claim. Long both B rates beat both
A; same actual widths/dispatches/tokens. All128 requests complete,
48/48 Everyday/Standard/Extended matched IDs/prompt/usage/finish
exact. Long A0/B1 6/8 (lanes6/7 differ), A3/B2 4/8 (1/2/3/6);
control A0/A3 3/8, B1/B2 6/8. Thus58/64 cross-arm output sequences
exact. Historical member-order sensitivity not proof of correctness;
same actual ordered-call and state witness required. All4 serving
processes retire, X2 clean. Candidate simpler shared ownership
mechanism with modest positive observed performance; qualification
and all13 final workspace phases pass on the exact assembled source.
No new vLLM, wider-cohort/context or other-model claim.
Raw X2 tmp/zg-borrow-access/{serving/,build.log,abba.log,candidate-cli};
L5-authored candidate.patch and run-local scripts. Previous accepted
state and ordered-call controls reused to avoid redundant campaigns.

### Actual physical qualification and residual attribution

Reuse accepted fa45f8cf fixed-shape C8 Long state oracle, eight
original prompts truncated16017, 250x64+17 and following decode.
All48 complete state/readout digests exact at frontiers1024/4096/
8192/16000/16017/16018, withheld terminal preserves prior binding,
full-logit next decode exact. Candidate lifecycle passes (93.23s
including cold/readback, not a serving measurement).
Reuse retained accepted normal/reverse SDK ordered-call histories.
All760 actual calls (380/wave) match phase, readout, ordered members,
frontiers and token extents; all16 output sequences exact, same
397642 forward dispatches/wave. Both orders reproduce the existing
five differing lanes0/1/2/4/6 when order is reversed. This proves
equivalence for tested histories, not forensic explanation of old
untraced HTTP differences or universal order invariance. X2-09
remains open. Original SDK retirement passes; native retired,
tokenizer final reader, no fence.

Candidate's same physical replay also records actual boundary laps
and substage counters, adding ordered-call logging and rocprof to
the same two normal/reverse windows. All339 cohort laps per wave;
singleton tails excluded from laps. Prior accepted normal-order
boundary trace for comparison, separate observation, not strict
counterbalanced timing (additional instrumentation and reverse
allocation reuse differ). No claimed physical kernel-count reduction.

|Metric|fa45f8cf prior normal|Candidate normal|Candidate reverse|
|---|---:|---:|---:|
|Profile window s|60.533089|59.862624|60.593784|
|Device active union s|50.552933|50.641687|51.221735|
|Device gaps s|9.980156|9.220937|9.372049|
|Physical kernel records|434293|435976|433434|
|Forward dispatches|397642|397642|397642|
|Binding/materialization s|.548413|.476246|.568458|
|Initial geometry/root check|.001773|.001629|.001860|
|Domains/attempts|.089283|.086267|.089911|
|Private candidate planning|.811194|.816104|.286114|
|Bindings/workspace/proof|2.210256|2.139616|1.880440|
|Queue/workspace acquisition|.005993|.005201|.006215|
|Access-list construction|.563890|.213838|.257912|
|Submission/ledger/scopes|1.431650|1.407762|1.892680|
|Body entry|.395184|.309069|.364404|
|Ready after readback|.331611|.309320|.336238|
|Finish/prepared domains|.229238|.217854|.231212|
|Commit/publication|.440242|.403995|.450607|
|Total measured boundary|7.058727|6.386901|6.366051|

Normal access construction .564→.214s, with all other original
checks intact. Whole boundary observed reduction .672s; device
gap .759s. These elapsed host laps and gaps are not exclusive
causal attribution. Real HTTP gains remain small as table above.

Residual workspace detail (normal/reverse), seconds: call/state/
direct host validation .306496/.305590, node geometry/sizing
.031596/.033746, transient allocation1.286262/.959166, physical
union proof .501339/.567946. Residual original submit detail:
ensure usable and index .217513/.269314, lease/workspace/read
validation .024336/.028264, ledger submit1.131591/1.554206,
zero-suffix invalidation .002696/.003703, physical work and retained
access assembly .022268/.025646. Inclusive subspans nested within
parent laps; not additive. Actual next work: inspect transient
workspace allocation/retirement and ledger admission separately.
Avoid constructing multiple canonical indices; keep backing conflict,
initialized-read, exact lease/generation, cancellation and physical
ownership. Consider reuse of immutable admitted workspace extents
with original completion proof (not a persistent root cache).
Continue exact attention and projection scaling alongside host work.

Raw X2 tmp/zg-borrow-access/{state-B.log,B.log,A.log,compare.txt,
qualify-profile.log,boundary/run.log,boundary/laps.txt,
boundary/summary.jsonl,boundary/trace*csv}; L5-authored detail.patch,
qualify-profile.sh/profile.sh/detail-summary.py. All actual physical
and serving jobs completed/acknowledged; X2 clean, busy0, VRAM
259768320B, no KFD owners. All13 final assembled workspace phases pass on L5
(tmp/zg-borrow-access/full-gate.log). Select this simpler shared path.

## Follow-up: compact canonical resident and device ledger indexing (10 Dec)

Control 0a08902a, upstream last authorized fa45f8cf. Original 2B
native C8 R64/page128/context18432, 24GiB device/16GiB host, same
frozen Everyday/Standard/Extended/Long prompts cap64. Clean release
ABBA, all four independent processes retire.

The resident submission retains its actual original access vector and
caller positions, but its index is now a sorted contiguous vector
(IDs, original positions), no temporary tree allocation. Already sorted
inputs require no sort; arbitrary order accepted, duplicate IDs refused.
The same index supplies an owned sorted device access list, transferred
through the original ResidentLedger source/model namespace check into
DeviceEventLedger. Public borrowed-submit remains a wrapper; core still
validates arbitrary input order, nonempty and unique IDs independently.
One resolved lease performs its own live reader/writer/fenced checks
and its backing check. A sole live view still checks the backing-wide
fence; other aliases preserve exact overlapping-range, selected write,
existing readers/writer and uncertain-completion checks. Selected
access lookup uses the sorted list. No pin or event mutation before
whole submission validated. Event still retains exact original
lease/access IDs until physical Ready/cancel retirement or unknown
quarantine. Original GPU exact Arc identity, generation, service,
initialized read, workspace/run, zero-suffix, namespace, budget,
fault and publication checks preserved. No math, dispatch or fit
selector changes. Device/core and resident live identity maps use
standard HashMap point lookups (no order-dependent iteration in
these maps); model/event ordering maps unchanged. No new dependency.
Cold model close compacts all four identity maps after original
zero-bytes/no-events model close proof, keeping live leases/pins
unchanged and avoiding capacity retention across retired models.
No persistent request cache or unpriced device allocation.
Measured serving binary predates cold close compaction only;
retained measured.patch and final candidate.patch distinguish them.
Physical final-source qualification exercises compaction on retirement.
No independent peak host allocation measurement or physical CUDA claim.

|Profile|A TTFT s|B TTFT s|A tok/s|B tok/s|Forward dispatch each|Output each|
|---|---:|---:|---:|---:|---:|---:|
|Everyday|1.889328|1.888886|117.09200|118.03000|59746|497|
|Standard|3.688885|3.662388|93.10985|94.02465|62117|512|
|Extended|20.412861|20.135892|22.30015|22.65255|181071|511|
|Long|56.127951|55.355899|8.52710|8.66720|397642|512|

Means of two per-wave p95 TTFT/rate samples per arm. TTFT
-.023/-.718/-1.357/-1.376%, rate+.801/+.982/+1.580/+1.643%.
Both B rates beat both A in all four cells. Exact same actual
cohort width/forward counts and delivered token counts. All128
measured requests complete. All48 paired outputs through 8K exact
(IDs, prompt hashes, usage, finish). Long A0/B1 4/8 (lanes1/3/6/7
differ), A3/B2 3/8 (0/3/4/6/7), A/A5/8, B/B4/8. 55/64 cross-arm
outputs exact overall, no same-history assertion from HTTP.
Known baseline order sensitivity remains relevant; original full
state/ordered histories reused for final physical qualification.
No new vLLM or model/capacity comparison. All four serving
processes retire. Raw X2 tmp/zg-ledger-index/{build.log,abba.log,
serving/,candidate-cli}, L5-authored measured.patch/candidate.patch,
prepare.py/build.sh/bench.py. Final-source physical qualification
and all13 assembled workspace phases pass as recorded below.

Workspace allocation follow-up: current cold headroom prices all
configured roots first; optional GDN/padding/Q and mandatory width
extensions interact with actual remaining capacity. Do not retain
arbitrary per-flight extras or outputs as a persistent cache, or
reuse multiple `empty_tensors` views as distinct physical allocations.
Existing ResidentWorkspace and backing geometry/run mechanism can
support properly admitted reusable scratch, but cold-fit and actual
scope must be reconciled. Current `Client::empty` is queued/lazy;
`reserve_gdn_scratch` checks allocation via original actor. Separate
allocator/check/retirement timing before changing the allocation
strategy. Preserve original root capacity, exact readout ownership,
optional tile selection, full host and device pricing, smaller width
fallback, cancellation and unknown completion. No workspace storage
policy change in this indexing slice.

### Final-source physical qualification and residual attribution

Candidate including cold model-close compaction: original2B C8
R64/page128/context18432/24GiB/16GiB, eight real prompts truncated
16017,250x64+17 and next decode. All48 complete state/readout
digests match retained0a08902a oracle at1024/4096/8192/16000/
16017/16018. Withheld terminal preserves prior binding, following
full-logit decode exact, original model shutdown passes (90.80s
includes cold/readback, not serving). No need to rerun unchanged oracle.

Actual normal/reverse SDK Long replay all760 ordered physical calls
(380 each), membership/order, phase/readout, frontiers/row counts and
all16 matched output sequences exact to retained0a08902a. Same
397642 forward dispatches and512 actual outputs/wave. Reversing
arrival order changes the same five lanes0/1/2/4/6 in both arms.
Existing SDK lifecycle passes (149.56s both waves incl cold/trace),
native retired, tokenizer final reader, no fence. This establishes
same-history evidence, not a forensic explanation of old untraced
HTTP differences or universal shape invariance (X2-09 remains open).

Same run-local boundary/substage probe on final source, with ordered
logging and rocprof. All339 actual cohort laps each wave; singleton
tails excluded from laps. Compared to previous retained0a08902a
trace, separate observations rather than counterbalanced timing.
Actual physical records/forward counts identical for corresponding
orders. No new device kernel performance claim.

|Metric|Prior normal|New normal|New reverse|
|---|---:|---:|---:|
|Window s|59.862624|59.295126|60.037741|
|Device active union s|50.641687|50.752053|51.648993|
|Device gaps s|9.220937|8.543073|8.388748|
|Physical kernel records|435976|435976|433434|
|Forward dispatches|397642|397642|397642|
|Binding/materialization|.476246|.559943|.741180|
|Initial geometry/root check|.001629|.001746|.002025|
|Domains/attempts|.086267|.088580|.092102|
|Private candidate planning|.816104|.894333|.296542|
|Bindings/workspace/proof|2.139616|2.150070|1.872760|
|Queue/workspace acquisition|.005201|.005708|.006827|
|Access-list construction|.213838|.226931|.273376|
|Submission/ledger/scopes|1.407762|.637507|.761375|
|Body entry|.309069|.220746|.261628|
|Ready after readback|.309320|.278131|.302254|
|Finish/prepared domains|.217854|.225031|.233707|
|Commit/publication|.403995|.426785|.464610|
|Total boundary|6.386901|5.715511|5.308386|

New normal/reverse submit substage seconds: index/ensure
.005949/.007020, lease/workspace/read validation.025623/.030555,
ledger submit .568628/.678062, zero-suffix .003304/.004831,
physical work/retained accesses .024130/.028731. Prior normal
index.217513 and ledger1.131591; both substantially reduced.
Normal combined index+ledger1.349104→.574577s; total host
boundary6.386901→5.715511s, device gap9.220937→8.543073s.
These nested inclusive spans are not additive to parent or
device-active measurements. Actual clean serving result above.

New workspace detail normal/reverse seconds: call/state/direct
host validation .319923/.317174, node geometry sizing
.034309/.037896, transient allocation1.387569/1.054729,
physical union proof .393201/.448873. Prior normal allocation
1.286262s. Allocation/retirement now strongest measured host
opportunity. Next localize mandatory scratch/activation
reservations versus optional GDN actor check, original allocator
and completion/release costs; use existing admitted workspace
geometry/run owner where valid, or an explicitly priced cold
cohort arena that does not displace configured root capacity
or optional GDN lane fit. Keep escaped logits/packets and root
outputs independent. No blind persistent high-water cache,
no reinterpreting physically aliased raw allocator views as
independent leases, no early reuse or changed staging pacing.
Retain exact QK/PV/projection scaling work alongside host work.

Raw X2 tmp/zg-ledger-index/{state-B.log,B.log,A.log,compare.txt,
qualify-profile.log,boundary/run.log,boundary/laps.txt,
boundary/summary.jsonl,boundary/trace*csv}. L5-authored final
candidate.patch, measured.patch, detail.patch, qualify-profile.sh.
All owned X2 jobs terminal/acknowledged, clean checkout, idle
VRAM259768320B, no KFD owners. Final assembled workspace
all13 phases passed: initial900s gate reached deadline after9
passed due broader core recompilation; unchanged source recovery
passed native-ui/acquisition/portable-release/tooling. Both jobs
terminal/acknowledged, logs L5 tmp/zg-ledger-index/{full-gate,
remaining-gate}.log. No failed source checks. Selected.

## Follow-up: retain the already-priced packed GDN arena (10 Dec)

Control426cf95f (L5 two commits ahead of last authorized upstream
fa45f8cf). Original2B native C8 R64/page128/context18432,24GiB
device/16GiB host. Original frozen real corpus, cap64.

Actual allocation localization on the accepted runtime: original
SDK finite real-profile probe with rocprof and two run-local elapsed
spans, no production changes. Mandatory extends/selected/logits
allocations versus optional GDN reserve+actor check, same original
allocator and typed refusal handling. Original model shutdown passes.

|Profile|Actual cohort calls|Mandatory allocation s|Optional GDN reserve s|
|---|---:|---:|---:|
|Standard|98|.001563876|.014202375|
|Extended|194|.154942098|.426694328|
|Long|339|.246102301|1.057416920|

Long optional reservation/check is 81.1% of measured allocation
spans. Full R64 C8 tiles used251 times (81986048B), R64 C4 five
times (40993024B), R64 C2 four times (20496640B), R2 C2 once
(18441216B); 78 decode calls without GDN arena. These spans include
actor waits, not guaranteed recoverable device idle time.
Raw X2 tmp/zg-workspace-reuse/allocation/{run.log,trace*csv},
L5 alloc.patch/probe.sh/profile.sh; all actual processes retired.

Candidate: retain one original, already-priced full GDN scratch lease
lazily, only after original actual allocator reservation/check passes.
No independent cold allocation or change to the allocator refusal path.
Use the existing immutable-extra conservative cohort bound (full
configured root reserve first, then max mandatory width extensions,
full GDN arena and two feedback packets per configured session, after
other optional immutable storage). Only a cold configuration where
that entire bound fits may retain. Tight configurations retain actual
flight allocation and smaller admitted tile/serial fallback.
Existing cold/model workspace serializes consumption; original
candidate/root and transient scratch accesses prove exact disjointness
and each original flight pins the whole retained scratch lease with
Write access. No extra cold initialization owners or change to
inventory device upper, root reserve, host bound or arithmetic.
For the existing tile-selection rule add the currently charged
retained arena extent back to available capacity (the original
reservation would otherwise be counted twice); actual subview exactly
the original requested extent. Full arena retained only after successful
full allocation, not after an allocation refusal or speculative cold
allocation. All partial/fault/unknown completion paths continue to
use original flight/lease retention, service fencing, no stale Read
authority or early reuse. No escaped output/root uses this arena.
No new generalized geometry cache, backing alias contract or API.
Retirement drops the original cold owner and its single retained arena.
Raw candidate.patch/prepare.py L5, exact source overlay built and
removed on X2 before physical execution. Pending clean serving,
full-state/ordered-call and tight-fit qualification.

### Clean serving comparison

ABBA fresh processes, original2B C8 R64/page128/context18432,
24GiB/16GiB, real Everyday/Standard/Extended/Long cap64. Same
original fit and actual work counts. All128 requests complete,
all4 process retirements pass. Control retained measured426cf95f
inference path (its binary predates cold model-close map compaction,
which is only teardown); candidate exact final source.

|Profile|A TTFT s|B TTFT s|A tok/s|B tok/s|Dispatches each|Output each|
|---|---:|---:|---:|---:|---:|---:|
|Everyday|1.891136|1.887362|117.74525|117.84990|59746|497|
|Standard|3.657576|3.674952|94.06635|93.88830|62117|512|
|Extended|20.081893|19.882791|22.72170|22.95980|181071|511|
|Long|55.202108|54.413696|8.68960|8.81735|397642|512|

Means of two per-wave p95 TTFT and rates per arm. TTFT
-.200/+.475/-.991/-1.428%, rate+.089/-.189/+1.048/+1.470%.
Both B beat both A at8K/16K; Everyday/Standard effectively
flat with sample overlap, modest Standard cost. Real longer
context positive justifies qualification, not arbitrary per-cell
no-regression requirement. All48 matched sequences through8K exact
(prompt, usage, finish, IDs). Long A0/B1 6/8 (lanes6/7 differ),
A3/B2 3/8 (1/2/4/6/7); A/A4/8, B/B5/8. Total57/64 matched
cross-arm outputs exact. Prior member-order sensitivity relevant;
no same-history claim from untraced HTTP. Final-source state/
ordered-call and tight fit pending. No new vLLM comparison.
Raw X2 tmp/zg-workspace-reuse/{build.log,abba.log,serving/,candidate-cli},
L5-authored build.sh/bench.py/candidate.patch. All4 serving jobs retire,
X2 clean idle259768320B before final physical qualification.

### Final physical qualification and allocation residual

Reused the accepted426cf95f fixed-shape real Long oracle:
eight original prompts truncated16017,250x64+17 and following
decode, all48 complete state/readout digests exact at1024/4096/
8192/16000/16017/16018. Withheld terminal preserves original
binding, next full-logit decode exact, original retirement passes
(90.42s includes cold/readback, not serving).
Actual normal/reverse real Long SDK replay all760 ordered calls
(380/wave) and16/16 output sequences exact to retained accepted
histories, same397642 forward dispatches and512 outputs per wave.
Reversal changes the same lanes0/1/2/4/6 in both arms; no forensic
explanation of earlier untraced HTTP or universal shape claim.
X2-09 stays open. Original model/tokenizer retirement passes.

Final run-local physical trace normal/reverse, same339 cohort
laps/wave and active GDN shapes. One retained81986048B arena:
normal260/261 GDN requests reuse (one original reserve); reverse
261/261 reuse. Each wave251 R64 C8,5 R64 C4,4 R64 C2,1 R2 C2
GDN requests use original81986048/40993024/20496640/18441216B
active views respectively. No extra allocation to retain, same
full configured root reserve and inventory upper. 78 decode calls
each wave do not use GDN. Retention consumes the already-priced
full scratch only within its conservative admitted envelope.

|Metric|Prior normal|New normal|New reverse|
|---|---:|---:|---:|
|Profile window s|59.295126|58.499988|58.210169|
|Device active union s|50.752053|50.515625|50.142680|
|Device gaps s|8.543073|7.984364|8.067489|
|Physical kernels|435976|435976|433434|
|Forward dispatches|397642|397642|397642|
|Workspace allocation incl optional check|1.387569|.392041|.022589|
|Binding/materialization|.559943|.547545|.709280|
|Private candidate planning|.894333|.863323|.295081|
|Bindings/workspace/proof|2.150070|1.123829|.797369|
|Submission/ledger/scopes|.637507|.636740|.731645|
|Body entry|.220746|.703474|1.245903|
|Total measured boundary|5.715511|5.137736|5.125773|

Same actual kernel records for corresponding order. Split original
normal Long allocation probe mandatory.246102301s/optional1.057416920s;
new normal.378224726s/.000660526s; reverse.008031821s/.000573938s.
Separate diagnostic observations; body-entry includes some shifted
actor work, not all removed reservation wait is saved wall time.
Clean ABBA serving above is the matched performance result.

Tight actual14256MiB device/16GiB host/context18432 original2B C8
Standard, cap64 SDK smoke: all8 complete,512 outputs,91501 dispatches,
98 actual cohort laps. All retention allowed=false, retained0B;
31 C8 R64 calls use original four-member tile40993024B and one
C4 R64 uses same extent; 66 decode calls use no arena. Original
SDK shutdown passes, no fence. Confirms actual smaller-tile route
and retention disabled under tight fit; not a new matched tight
performance comparison. X2 raw tight.log, qualify-profile.log,
state-B.log, B.log, compare.txt, boundary/{run.log,laps.txt,
summary.jsonl,trace*csv}. All owned jobs terminal/acknowledged;
X2 clean idle259768320B, no KFD owners.
All13 final assembled workspace phases passed (L5
tmp/zg-workspace-reuse/full-gate.log). Select tested lazy retention.

Next: private candidate preparation and remaining flight boundary
cost, plus exact attention device work. Separate mandatory scratch
reservation from deferred actor processing/retirement before any
further reuse. Do not retain a general shape cache for .246s probe
allocation alone or weaken original fit. Keep original private
candidate/feedback publication and physical completion contracts.

## Follow-up: aligned packed-paged QK score stores (11 Dec)

Accepted418f49f7 comparison. Actual retained control attribution:
Extended (normal/reverse) window22.106/22.064s, QK3.797/3.762s,
PV1.725/1.752s, normalization.891/.912s, FFN+other projections/
packing7.876/7.940s, device gaps3.107/2.927s. Long respectively
58.500/58.210s,14.425/13.514s,8.280/8.627s,3.408/3.457s,
15.048/15.115s,7.984/8.067s. Separate instrumented SDK
observations, not disjoint wall time or matched clean HTTP.
Long compact packed QK28728 calls,12.808/12.220s, 56VGPR/zero
scratch; normal grid.y=2 accounts for22524 calls/9.572s.
Actual launcher geometry checked independently of grid alone:
four query heads share each KV head, long row tile16.

Screen on X2 gfx1151 using actual ROCm7.2.4 HIPRTC, original
arithmetic, shuffled page pointers, finite BF16 incl signed zero/
subnormals and score guards. Eight counterbalanced device-event
measurements, four calls each. Static 8Q/2KV geometry mostly
1-2% faster, terminal single-row tail10.3%; fixed16 marginal,
head unroll and2/8 keys slower. Aligned four-score vector stores
with one fully-visible causal check gave static16K451.213->392.355us;
exponent-bit scale alternative slower in combination, omit.
Generic implementation exact for8Q/2KV and24Q/4KV, including
misaligned subviews. Prefer shared generic writer rather than new
geometry-specific selector. Original two ordered FMA chains,
DPP reduction, BF16 add/round/scale and masked-dot status preserved.
Vector store guarded by Paged/Packed/KT4, pitch multiple4 and
actual16B pointer alignment; scalar writes elsewhere, exact same
output extent/owners. No new allocation or dispatch.
Integrated actual body screen20 cases, all bit-exact with guard
bytes and masked-overflow/nonfinite status preserved. Aligned
2K/4K/8K/12K/16K device us:222.459/438.514/442.173/333.811/
450.383 ->205.234/398.405/400.095/307.397/405.344.
No new full-model24Q/4KV qualification or fresh vLLM comparison.

### Clean serving and real-state qualification

Original2B BF16 C8 R64/page128/context18432/24GiB device,
raw original prompts, greedy natural EOS, no prefix reuse. ABBA,
one measured wave/profile/load,8 requests/wave, cap64 except
Micro8; Short is capped64 here, not the canonical128 output cap.
Median of two per-wave p95 TTFTs and throughput samples per arm.

|Profile|A TTFT s|B TTFT s|A tok/s|B tok/s|Dispatches each|Output each|
|---|---:|---:|---:|---:|---:|---:|
|Micro|.076661|.077141|242.43615|241.09770|3522|64|
|Short|.466821|.469483|184.34745|182.10445|41626|463|
|Everyday|1.877666|1.876261|118.23920|118.10015|59746|497|
|Standard|3.698086|3.717228|93.57720|93.28740|62117|512|
|Extended|19.845023|19.576584|22.95770|23.26725|181071|511|
|Long|54.256616|52.942069|8.84570|9.04905|397642|512|

TTFT +.626/+.570/-.075/+.518/-1.353/-2.423%, rate
-.552/-1.217/-.118/-.310/+1.348/+2.299%. Extended A rates
23.1317/22.7837, B23.2978/23.2367; Long A8.8749/8.8165,
B9.0700/9.0281. Both B beat both A in each long cell, with
unchanged work. Short trade-off and middle-profile sample overlap
retained. This satisfies real-workload priority, not universal
speedup. All192 complete, actual prompt identity, usage, finish,
dispatches and cohort widths match. All four owned processes
gracefully exit0, joined, endpoints closed. Cross-arm94/96 exact
output IDs/text, all80 through8K. Long A0/B1 6/8 (lanes0,6 differ),
A3/B2 8/8; A/A6/8 (3,4), B/B4/8 (0,3,4,6).
Existing shape sensitivity remains X2-09; untraced output
differences not attributed to specific cause.

Reused actual full-state witness on candidate exact final source:
48/48 full-state/readout digests through frontier16018, including
withheld terminal and next decode, match retained accepted runtime.
Both real Long SDK lane orders match all760 ordered calls and
16/16 output sequences,397642 dispatches/wave unchanged. Same
five lanes0/1/2/4/6 change on reversal in both arms. SDK retirement
and original physical checks pass. X2 clean idle274448384B,
busy0 and no KFD owners. All operator/qualification/serving jobs
terminal and acknowledged. All13 final assembled workspace phases passed;
select tested generic writer under the real-workload priority.

Run-local L5 authored inputs and X2 results:
tmp/zg-qk-{static,writer,writer-generic,writer-integration}-20261211;
actual candidate.patch, prepare.py, screen logs, state-B.log,
B.log/compare.txt, serving.log/serving/; L5 integration gate.log.
Original comparison trace in tmp/zg-workspace-reuse/boundary and
takeover-extended-20261211. No repeated benchmark, new fixture
infrastructure, new hardware/model grant or capture qualification.
Next reprofile the selected real8K/16K path; exact PV and broader
projection reuse, private candidate/flight gaps and shape-stable
refill remain open. Do not repeat rejected R4/R2/grouped paths.
