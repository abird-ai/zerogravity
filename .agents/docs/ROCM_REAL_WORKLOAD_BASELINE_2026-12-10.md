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
