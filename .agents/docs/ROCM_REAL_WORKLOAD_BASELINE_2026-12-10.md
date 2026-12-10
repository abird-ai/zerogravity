# 10 Dec — fresh real-workload ROCm/vLLM baseline and physical attribution

Runtime 4278f453 (selected R512 singleton, exact wider projection tails,
paged QK, scratch-bounded GDN lane tiles). This is a measurement checkpoint,
not a runtime selection. See [workload policy and historical retests](REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)
and [owning X2 queue](../plans/model-execution/TODO.md).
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
