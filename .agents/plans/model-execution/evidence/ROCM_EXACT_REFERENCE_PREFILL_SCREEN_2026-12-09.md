# X2-07 — exact-reference larger-prefill screen, 9 Dec 2026

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Diagnostic continuation from signed 5b1decc6 / runtime ed7d4854.
At the initial diagnostic checkpoint, the selected implementation and health correction remained unchanged:
Qwen2B singleton R128 with retained cold admission and original R64
fallback, ordered64 recurrent chunks. That initial screen did not select
0.8B/27B or widen any cohort. The selected tail extension below supersedes it. X2-07 remains open.

## Reusable projection result

Actual X2 gfx1151, ROCm7.2.4, original authenticated 0.8B and 27B
snapshots, actual BF16 weights (first original layer matrix per
distinct stock-backed geometry). Enumerated 45 provider solutions
per aligned128/256 geometry. Reference is consecutive stock64
GEMMs on the same activation and output buffers (not a different
numerical contract). Two independent finite BF16 activation sets
including signed zeros; all output BF16 words compared. Narrow
existing native projection geometries and last-active head not
included. Original pitches, no new weights. HIP event timing,
three repetitions of four calls, candidate order alternated.
All 24 shape/region cells have an exact full-region alternative.
Some stock larger choices do not match reference; do not use
default solution as an arithmetic guarantee.

Two common exact R128 solution families (local ROCm catalogue IDs,
not portable general identifiers):

| Model | Weight rows × K | Pitch | Solution index | Tiled R64 us | Exact R128 us |
|---|---:|---:|---:|---:|---:|
|0.8B|1024 × 2048|2112|-1162084922|83.848|41.369|
|0.8B|1024 × 3584|3584|-1162084922|150.566|73.798|
|0.8B|2048 × 1024|1088|-1162084922|50.289|24.410|
|0.8B|3584 × 1024|1088|-1162084925|73.628|31.319|
|0.8B|4096 × 1024|1088|-1162084925|74.768|32.259|
|0.8B|6144 × 1024|1088|-1162084925|146.546|58.419|
|27B|5120 × 6144|6208|-1162084925|649.693|320.451|
|27B|5120 × 17408|17472|-1162084925|1752.504|955.085|
|27B|6144 × 5120|5184|-1162084925|821.119|401.269|
|27B|10240 × 5120|5184|-1162084925|1033.524|526.707|
|27B|12288 × 5120|5184|-1162084925|1336.586|680.183|
|27B|17408 × 5120|5184|-1162084925|1833.863|928.896|

This is isolated GEMM device elapsed time, not model speed or
evidence of all activation distributions. R256 has exact alternatives
but no end-to-end R256 test in this turn. 0.8B 1024×2048 R256
timing was unstable (stock/tiled millisecond outliers vs some
solutions ~43us); do not select from those timings.

## Candidate composition and real state result

L5-authored run-local overlay, X2 execution only. Existing
qualified cold stock provider identity, explicit per-operation
solution selection, no global override. Original packed leases
and workspace reused; full128 stock-backed projections use
the two solutions above, partial/other stock-backed geometries
use original64 tiles, original narrow native paths remain.
Ordinary and sibling projections and compact FFN share the
same operation, actual dispatch count includes any tiled calls.
Region128 remains singleton, original ordered64 recurrence and
private intermediate state. 2B and R64 behavior unchanged.
Experiment-only serving env switch; must not ship as a
production selector. Finite shape mapping is a screen, not
proof of a reusable reduction contract on other provider
identities or source geometries.

Release test executable compiled successfully in mandatory
private-network X2 harness. Direct actual real prompt comparison,
context2304, physical budget76GiB, active1/cohort0. Three actual
prompts from retained selected-workloads corpus, 122/1016/2042
input tokens. Candidate state digest compares all terminal
logits + greedy ID/max + every committed state domain + one
subsequent decode's logits and domains to the retained R64
witness of the same inputs. Both physical tests exit0.

| Model | Input | Retained R64 prefill s | Candidate R128 prefill s | State/logits/next decode |
|---|---:|---:|---:|---|
|0.8B|122|0.074655|0.074653|exact|
|0.8B|1016|0.536635|0.371360|exact|
|0.8B|2042|1.098272|1.178511|exact|
|27B|122|0.859214|1.707836|exact|
|27B|1016|7.004247|5.554808|exact|
|27B|2042|16.188075|12.475252|exact|

Direct comparisons are not matched warmed HTTP medians;
short includes first-use effects. 27B longer prompt prefill
20.7–22.9% faster than retained controls, short slower;
0.8B mixed. Additional required model bytes vs corresponding
retained R64 inventories: 23,547,904B (0.8B), 81,981,440B
(27B); root, state reserve and resident weights unchanged in
reported inventories. Host estimate +8B; budget capacity differs
from retained R64 run but same root extents. Do not interpret
budget capacity as resident allocation or new provider workspace.

Prior exact R64/R128 projection64 control was approximately
neutral for 27B; this new route is an actual exact-order
alternative worth further performance qualification.

## Warmed ordinary serving screen

Separate original control and candidate CLI processes, context2304,
24GiB (0.8B), active1/cohort0, same original authenticated tokenizer
and real corpus, warmup per profile, one measured request per
profile per arm, normal Micro8/Short128 output caps. First candidate
startup was refused by live host fit: requested2GiB, available
1,877,339,469B. After memory recovered, retried same envelope.
Both successful processes exit0 and physically retire.

| 0.8B | R64 TTFT s | R128 TTFT s | R64→R128 effective tok/s | Dispatches | Output tokens |
|---|---:|---:|---:|---:|---:|
|Micro32|.024458|.024109|51.5296→56.3951|4553→4553|8|
|Short122|.062847|.044577|44.6720→48.0093|30091→29627|55|

All four requests completed; provider-bound complete token IDs,
output SHA, input/output usage and finish reasons exact between
arms. Health reports actual prepared64/128; zero request errors
and cohort admission refusals. Readiness17.556→17.325s.
Single warmed pair, not ABBA or a new selected baseline.
Short TTFT -29.1%; direct state short timing is not a
matched warmed serving measurement.

The attempted 27B R64 ordinary serving control (75GiB
configured physical, context2304) refused actual live cold host
fit before inference: requested2GiB, available162,381,682B.
Candidate HTTP arm did not run. Actual host MemAvailable was
~2GiB afterwards, despite recovered GPU baseline. Do not increase
the physical limit or weaken the live host check for this condition.
This is a capacity refusal, not a 27B performance result.
Direct state tests above had already completed on the fixed
16GiB test arbiter when actual host headroom was higher.
Run-local paired.out/retry.out, successful per-request JSON
and failure logs retained. No new vLLM comparison.

## 9 Dec retry — actual 27B HTTP pair

Recovered OS host availability (~15GiB before each load); same
75GiB device envelope, context2304, active1/cohort0, original
BF16/tokenizer and same raw prompts, no admission or host policy
change. One warmed measured request per profile/arm, normal
Micro/Short/Everyday/Standard caps. Medium prompt bytes reused from
the independent state witness, actual input usage checked. Micro
and Short have distinct warmups; subsequent medium requests use
the already warmed model. Actual readiness39.117/39.104s and
prepared max_rows64/128. All eight measured requests complete,
exact IDs/text/input/output/total usage/finish between arms, no
request errors or cohort refusals; both exit0 and retire.

| Profile (input/output) | R64 TTFT s | R128 TTFT s | Effective tok/s R64→R128 | Dispatches R64→R128 |
|---|---:|---:|---:|---:|
|Micro32/8|.356886|.356847|3.6948→3.6603|10425→10425|
|Short122/74|.805819|.850100|3.7202→3.4174|86544→85246|
|Everyday1016/84|7.106742|5.405142|2.8791→3.0559|136274→123474|
|Standard2042/208|16.232381|12.449209|2.8796→3.0412|317270→291238|

TTFT -23.9%/-23.3% for medium inputs; Short +5.5% and effective
rate lower. Single paired screen, not ABBA or automatic selection.
Transient host refusal superseded for this actual fit; no claim
that the conservative admission economics are optimal. The
15GiB live CPU-visible availability is distinct from 96GiB
GPU-addressable memory. Retain host reservation/liveness review
for X2-11 rather than weaken live accounting based on free VRAM.
Run-local recovered27.out/JSON in tmp/zg-prefill-costs.

## Retained shared execution primitive

User reconfirmed: preserve reusable correct code even without a
selected production consumer. Retain the two explicit aligned
reference64 solution families in the existing rocBLAS arithmetic
capability, qualified by the same cold provider identity. Ordinary
stock remains default. A nonstock op cannot be silently lowered
through the independent stock batched-pair ABI. The shared HIP Dense
alternate uses aligned128 when the actual geometry/pitch matches;
otherwise original stock64 over exact borrowed contiguous views,
on the same workspace and flight. Returns actual projection launch
count through native compact, siblings and FFN. No new backing,
copies, model-specific projection field, extra owner, env knob or
post-enqueue retry. Prepared provider capability and explicit
reference row contract are required before a future selector.
No automatic consumer of this alternate is enabled. R256 aligned
solutions still diagnostic, as are larger-region source permission
and selector for 0.8B/27B. The shared lowering was exercised with
the existing real-state witness on X2: both original models at
R128/context2304, all six 122/1016/2042 terminal logits and
all-domain/next-decode digests match the retained R64 references
and prior diagnostic candidate. Both tests exit0 and retire;
no new permanent model fixture or selection knob. All13 assembled
workspace phases pass on retained implementation; temporary X2
wiring removed. Run-local physical replay in
tmp/zg-prefill-retain/state08.log and state27.log, L5 final-gate.log.

## Selected partial-region extension

On the same authenticated stock closure, test all 65..128 activation
widths for each of the twelve original stock-backed matrix geometries
(0.8B and 27B), against consecutive original64 + tail GEMMs. Two
independent BF16 input sets: all768 geometry/width cells bit-exact.
Wide stock is exact for linear order, but switches cyclic arithmetic
at width96; the explicit retained solution preserves that order.
At width122 isolated GEMM elapsed ratios span approximately 0.42..0.54
of the original two-product route. The existing R256 aligned primitive
remains available; no whole-model R256 qualification implied.

SourcePlanGeometry now independently declares the original projection
reference partition for these wider source plans. Include it in the
recipe fingerprint, admit the matching provider at cold preparation,
and carry the selected order through the common Dense lowering,
including sibling/compact-FFN products. Unknown geometry retains
borrowed stock64 tiling. No global solver override, environment switch,
new owner, weight copy or runtime retry. Existing 2B whole-stock R128
and ordered64 recurrent subchunks are unchanged.

Real122/1016/2042 prompt state, terminal logits and subsequent decode
all six exact against retained R64. Direct execution seconds:
0.8B .0747/.537/1.098 -> .0675/.311/.874;
27B .859/7.004/16.188 -> .655/4.987/11.986.
These direct references are historical, not newly matched HTTP.
Additional model bytes 23,547,904 / 81,981,440 respectively;
roots, weights and context device budget unchanged.

Warm Micro/Short singleton ABBA, actual context2304, total device
budget24GiB/75GiB respectively. Control is retained selected R64
binary; candidate is assembled source. Two timed requests per arm
per workload, all16 exact prompt/output/token IDs, usage and finish,
zero request errors/refusals, eight clean exits and retirements.
Short actual122 input, natural EOS55/74 output. Effective tok/s
includes prefill and generation.

| Model/workload | TTFT ms R64 -> R128 | Effective tok/s R64 -> R128 | Forward dispatches |
|---|---:|---:|---:|
|0.8B Micro|24.167 -> 23.561|58.167 -> 58.710|4553 -> 4553|
|0.8B Short|45.686 -> 33.924|59.732 -> 60.366|30091 -> 29489|
|27B Micro|367.055 -> 357.625|3.686 -> 3.703|10425 -> 10425|
|27B Short|806.738 -> 551.939|3.715 -> 3.766|86544 -> 84878|

Select R128 for the three authenticated original singleton geometries
under HIP V2, with existing pre-physical R64 fallback. Actual0.8B
8019MiB tight control/candidate both admit R64, identical model
requirement, output/dispatches on Micro and Short; four exact timed
requests and both retire. No wider cohort selection.
Run-local evidence tmp/zg-prefill-tails (screen.log, state08/27.log,
abba.log, tight.log and per-request JSON). Source and shared primitives
are retained in main; temporary X2 witness overlay removed.

## Stage attribution and next decisions

Attempted ROCm kernel trace against accepted serving executable
using existing rocprofv3 (SDK7.2.3) and private harness. It exits
SIGSEGV before serving readiness and even for --version with
profiler; plain version succeeds. A Python-only version command
under the profiler succeeded. Explicit glibc loader attempt
also failed; root cause not established. No valid serving
stage trace or new long-context measurement from this attempt.
Do not classify as device-performance failure. Prefer resolving
profiler/runtime compatibility or a bounded device-event
stage observer around actual operator groups, without
changing production synchronization. Compare uninstrumented
TTFT separately. Inspect attention/GDN/projection/scratch at
1K/2K/16K, including actual provider workspace use.

Continue: larger outer prefill/cohort eligibility and actual long-context
stage/scratch costs. Singleton partial-region arithmetic and matched
Micro/Short qualification are selected above; no fresh long-context
or matched vLLM results. For 27B context
above2304, previous host-policy refusal at4096 is unmeasured
and must not be treated as slower; authorized bounded fit
investigation still open. R256 and wider shared cohorts remain
open; retain existing packed primitives and ordered64 GDN.
X2-08 through13 remain in recorded order. CUDA27B qualification
and desktop/hardware/input deferrals remain independent.

Run-local evidence on L5/X2 under tmp/zg-prefill-costs:
order.py / X2 order.log, profile.py / X2 profile.log and
version logs, candidate.patch (including focused real state
witness), X2 state08.log / state27.log and build output. The shared
primitive now lives in main; this historical overlay is not a
pending patch or a separate runtime.
These are diagnostic scratch, not source authority or recovery
patches. Selected baseline and live owning plan are authoritative.
