# 11 Dec — numeric workload baseline and crossed Medium grid

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Selected inference runtime `9de02c4e3cb7d890d54ec8299cdaeb36bb8e624f`.
No inference source changes. Benchmark tooling checkpoints `7bccce41`
(equal-output normalization and bounded long-output client) and
`1997e925` (numeric labels and crossed Medium family).
Earlier [11 Dec baseline](ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md)
remains the record of the original six-profile campaign and first
actual30,714-input/512-cap pair. This continuation reuses only actual
verified identical cells; original prompt families stay distinct.

## Current workload family

Numeric display labels are input target:output cap, with no nominal
K ambiguity. Portable file stems/IDs use hyphens, old aliases accepted.
Short diagnoses fixed costs; Medium is the primary input/output
separation regime; Long tracks scaling; both64K variants are Extended.
No extra32K/2K-output tier. Natural EOS, no repeated padding/filler,
source-bound tokenizer, frozen original raw completion prompts.

|Group|Label|Prepared max input+cap|Conservative context bound|
|---|---|---:|---:|
|Short|32:8|40|1024|
|Short|128:128|261|1024|
|Medium|1024:128|1172|2048|
|Medium|1024:256|1300|2048|
|Medium|2048:128|2191|3072|
|Medium|2048:256|2319|3072|
|Medium|8192:128|8379|9216|
|Medium|8192:256|8507|9216|
|Long|16384:256|16661|18432|
|Long|30720:512|31320|32768|
|Long|30720:1024|31832|33792|
|Extended|61440:1024|62507|65536|
|Extended|61440:16384|77839|80896|

Actual original tokenizer validation all13,8 distinct measured requests
and1 warmup each. New `medium-shared-256-v1` generates the three input
sizes together using the same150-word task and source start, nested
natural excerpts. At each input size the128/256 cap variants have
byte-identical prompts/warmup. All9 input triples (including warmup)
verified nested. Actual 1024 inputs1033,1044,1029,1026,1005,1022,1028,1029;
2048 inputs2063,2046,2046,2040,2053,2049,2017,2053;
8192 inputs8197,8180,8213,8251,8190,8177,8184,8188.
Both original small models share tokenizer files; independently
rendered27B Medium also has identical prompt bytes, counts and warmup
but its tokenizer identity is separately verified. New1024/2048
prompt populations differ from old engineering-v1. Retained8192:256
matches its actual prior prompt and warmup bytes; non-medium existing
populations unchanged. Do not rename historical1K/2K as new family.
Actual caps are part of labels, including historical27B1024:64/2048:64.
Long30720:1024 answer instruction differs from30720:512; this is
not a fixed-prompt cap-only A/B.

## Method and normalized comparison

Same cached BF16 sources, X2 gfx1151, native ROCm7.2.4, retained
optimized vLLM0.33.0 ROCm7.2; serial owned providers in the mandatory
private-network harness, verified original sources, original tokenizer,
no prefix reuse, greedy raw completions. Small-model context18432,
24GiB budget, C1 three distinct requests, C8 one eight-request wave;
larger cells context32768 and indicated populations. Warmups are
distinct capped8. Actual27B context2560/75GiB (or explicit separately
admitted alternatives). Canonical Medium cap128/256.
The new small-model Medium runs cover five fresh cells each; the
8192:256 cell is reused only after actual per-request prompt hash,
input count, cap and family verification. This is a baseline
checkpoint, not a repeated controlled runtime-optimization A/B.

For an actual matched pair of completed populations, common output
S=min(actual totals). Preserve shorter measured arm entirely, including
offered window and rate. For longer L, scale only each post-first-text
service duration by (S-n)/(L-n), n=request count; preserve TTFT, client
backlog and dispatch offsets. C1 subtract summed saved service time
from original offered window. Single-wave C8 subtract changed last
completion, not summed overlapping savings. Both arms remain measured
when totals equal. This estimates equal-total work, not identical
per-request truncation, exact token generation or true token ITL;
content, contention, scheduling, EOS and delivery may differ. Require
complete actual input/usage and source/tokenizer match. Withhold on
incomplete cells, missing timing or unmodeled refill/open-loop
schedules. Retain raw per-request length guard and actual measurements
even when the guard fails. No normalization of timeout cells.
Post-first ms/token is median of (service elapsed - service TTFT) /
(actual output -1) for each actual request, not provider physical ITL.
For fixed-input/variable-output studies inspect actual delivered
length and post-first time; fixed-output/variable-input inspect
TTFT and generation cost versus context at the same cap. Do not
pretend cap equals actual output. Short may be dominated by TTFT.

Source-free bench, comparator, owned lifecycle and matrix tests pass
for normalization/client-cap checkpoint. Actual tokenizer tests
qualify final numeric grouping and prompt family. No new inference
runtime gate needed for tooling-only changes; the selected runtime's
prior all13 gate remains applicable to its unchanged source.

## Actual baseline results

Provider columns are ZG/vLLM. Asterisk = estimated equal-total-output arm;
unmarked values measured. A missing/incomplete provider has no valid
rate or TTFT comparison. Partial delivered output is retained only as
an incomplete request count. Window is the normalized offered window
including measured client overhead, not p95 service latency.

### 0.8B C1

|Context|Profile|Prompt family|Actual output|TTFT s|Raw tok/s|Normalized window s|Normalized tok/s|Post-first ms/token|
|---:|---|---|---|---|---|---|---|---|
|18432|32:8|Prior|24/24|0.023/0.033|61.607/91.510|0.390/0.262|61.607/91.510|15.28/8.17|
|18432|128:128|Prior|172/169|0.030/0.037|62.838/111.505|2.690*/1.516|62.821*/111.505|15.68/8.43|
|18432|1024:128|Prior|262/262|0.200/0.091|51.888/83.937|5.049/3.121|51.888/83.937|17.18/10.97|
|18432|1024:128|Medium shared|384/366|0.217/0.095|53.651/84.844|6.850*/4.314|53.430*/84.844|17.05/11.09|
|18432|1024:256|Medium shared|590/524|0.218/0.098|54.882/85.510|9.615*/6.128|54.498*/85.510|17.20/11.22|
|18432|2048:128|Medium shared|349/350|0.432/0.257|44.965/62.170|7.762/5.616*|44.965/62.147*|18.78/14.00|
|18432|2048:256|Prior|598/590|0.433/0.263|47.684/64.817|12.389*/9.102|47.622*/64.817|18.94/14.18|
|18432|2048:256|Medium shared|471/502|0.428/0.257|46.606/64.191|10.106/7.382*|46.606/63.803*|18.90/14.09|
|18432|8192:128|Medium shared|384/384|2.252/1.802|21.627/22.467|17.756/17.092|21.627/22.467|29.10/30.80|
|18432|8192:256|Medium shared (reused)|633/639|2.263/1.805|25.245/25.441|25.074/24.930*|25.245/25.391*|29.27/31.02|
|18432|16384:256|Prior|594/625|6.549/4.379|11.449/13.506|51.884/44.618*|11.449/13.313*|55.30/53.41|
|32768|30720:512|Prior|512/512|18.903/10.797|7.779/8.798|65.815/58.197|7.779/8.798|91.80/92.76|

### 0.8B C8

|Context|Profile|Prompt family|Actual output|TTFT s|Raw tok/s|Normalized window s|Normalized tok/s|Post-first ms/token|
|---:|---|---|---|---|---|---|---|---|
|18432|32:8|Prior|64/64|0.081/0.066|285.985/356.270|0.224/0.180|285.985/356.270|20.18/15.69|
|18432|128:128|Prior|557/522|0.329/0.107|180.991/368.650|2.894*/1.416|180.377*/368.650|27.48/15.61|
|18432|1024:128|Prior|828/762|2.068/1.331|141.133/211.419|5.561*/3.604|137.018*/211.419|32.03/19.82|
|18432|1024:128|Medium shared|1005/1006|2.102/1.347|180.173/255.615|5.578/3.933*|180.173/255.529*|27.33/20.36|
|18432|1024:256|Medium shared|1704/1685|2.117/1.342|154.261/269.962|10.944*/6.242|153.962*/269.962|36.51/20.37|
|18432|2048:128|Medium shared|1024/986|6.291/2.894|102.482/162.017|9.854*/6.086|100.065*/162.017|29.43/29.51|
|18432|2048:256|Prior|1699/1792|6.300/2.880|114.377/195.399|14.854/8.843*|114.377/192.126*|34.01/27.19|
|18432|2048:256|Medium shared|1906/1758|6.304/2.831|109.615/191.756|16.524*/9.168|106.391*/191.756|43.46/29.01|
|18432|8192:128|Medium shared|1024/1024|82.187/19.037|11.378/39.541|90.001/25.897|11.378/39.541|62.79/104.56|
|18432|8192:256|Medium shared (reused)|1895/1870|81.141/16.974|18.677/61.104|101.192*/30.604|18.480*/61.104|80.74/88.30|
|18432|16384:256|Prior (incomplete)|0/1940|—/37.466|—/31.928|—|—|—|

### 2B C1

|Context|Profile|Prompt family|Actual output|TTFT s|Raw tok/s|Normalized window s|Normalized tok/s|Post-first ms/token|
|---:|---|---|---|---|---|---|---|---|
|18432|32:8|Prior|24/24|0.033/0.038|43.455/46.234|0.552/0.519|43.455/46.234|21.43/19.34|
|18432|128:128|Prior|156/162|0.043/0.052|44.953/49.635|3.470/3.146*|44.953/49.584*|21.89/19.61|
|18432|1024:128|Prior|260/275|0.201/0.167|41.766/42.111|6.225/6.197*|41.766/41.955*|21.86/22.22|
|18432|1024:128|Medium shared|326/330|0.222/0.176|42.290/42.808|7.709/7.621*|42.290/42.778*|21.88/22.00|
|18432|1024:256|Medium shared|358/351|0.221/0.175|42.502/42.983|8.270*/8.166|42.442*/42.983|21.87/21.98|
|18432|2048:128|Medium shared|360/358|0.429/0.389|39.492/35.742|9.072*/10.016|39.463*/35.742|21.99/25.00|
|18432|2048:256|Prior|404/428|0.430/0.403|39.801/35.867|10.150/11.325*|39.801/35.672*|22.17/25.36|
|18432|2048:256|Medium shared|421/408|0.426/0.434|40.066/36.072|10.219*/11.311|39.924*/36.072|22.21/24.94|
|18432|8192:128|Medium shared|325/320|2.195/2.288|22.654/15.947|14.225*/20.066|22.496*/15.947|24.22/41.87|
|18432|8192:256|Medium shared (reused)|466/405|2.178/2.325|26.319/16.996|16.220*/23.829|24.970*/16.996|24.46/42.17|
|18432|16384:256|Prior|408/478|6.047/5.341|14.096/10.286|28.945/41.967*|14.096/9.722*|26.90/64.35|
|32768|30720:512|Prior|507/512|16.887/12.542|15.411/7.845|32.898/64.751*|15.411/7.830*|31.63/103.18|

### 2B C8

|Context|Profile|Prompt family|Actual output|TTFT s|Raw tok/s|Normalized window s|Normalized tok/s|Post-first ms/token|
|---:|---|---|---|---|---|---|---|---|
|18432|32:8|Prior|64/64|0.077/0.094|246.063/210.581|0.260/0.304|246.063/210.581|25.76/29.51|
|18432|128:128|Prior|530/522|0.469/0.168|156.989/209.642|3.332*/2.490|156.685*/209.642|33.65/29.49|
|18432|1024:128|Prior|780/776|1.880/1.815|115.131/132.708|6.748*/5.847|114.990*/132.708|44.26/33.86|
|18432|1024:128|Medium shared|940/940|1.806/1.839|151.134/151.854|6.220/6.190|151.134/151.854|34.73/34.24|
|18432|1024:256|Medium shared|1234/1210|1.876/1.835|129.406/144.239|9.382*/8.389|128.975*/144.239|35.03/34.15|
|18432|2048:128|Medium shared|1016/1021|3.752/3.828|134.303/115.711|7.565/8.799*|134.303/115.467*|30.14/45.09|
|18432|2048:256|Prior|1245/1309|3.753/3.810|109.576/106.103|11.362/11.918*|109.576/104.467*|34.83/43.50|
|18432|2048:256|Medium shared|1545/1463|3.713/3.783|127.245/117.431|11.692*/12.458|125.124*/117.431|34.85/44.14|
|18432|8192:128|Medium shared|959/966|19.470/23.894|35.691/29.749|26.869/32.409*|35.691/29.590*|59.99/127.98|
|18432|8192:256|Medium shared (reused)|1506/1443|19.633/23.365|45.283/37.620|32.684*/38.357|44.149*/37.620|54.79/113.02|
|18432|16384:256|Prior|1679/1758|52.755/46.769|25.428/24.150|66.031/71.620*|25.428/23.443*|52.65/180.78|
|32768|30720:512|Prior (incomplete)|309/3763|—/117.849|—/18.273|—|—|—|

### 27B C1

|Context|Profile|Prompt family|Actual output|TTFT s|Raw tok/s|Normalized window s|Normalized tok/s|Post-first ms/token|
|---:|---|---|---|---|---|---|---|---|
|2560|32:8|Prior|8/8|0.308/0.306|3.849/3.975|2.078/2.013|3.849/3.975|252.82/243.18|
|2560|128:128|Prior|74/75|0.403/0.359|3.872/4.054|19.113/18.257*|3.872/4.053*|256.30/245.15|
|2560|1024:64|Prior|64/64|3.288/1.992|3.277/3.543|19.530/18.063|3.277/3.543|257.79/255.08|
|2560|2048:64|Prior|64/64|6.744/4.244|2.738/3.036|23.374/21.081|2.738/3.036|263.95/266.97|

### 27B C8

|Context|Profile|Prompt family|Actual output|TTFT s|Raw tok/s|Normalized window s|Normalized tok/s|Post-first ms/token|
|---:|---|---|---|---|---|---|---|---|
|2560|32:8|Prior|64/64|0.894/0.959|22.622/22.218|2.829/2.881|22.622/22.218|275.53/273.32|
|2560|128:128|Prior|650/676|5.233/2.257|17.197/22.419|37.798/29.067*|17.197/22.362*|370.80/280.75|
|2560|1024:64|Prior (incomplete)|512/—|29.774/—|10.283/—|—|—|—|
|2560|2048:64|Prior (incomplete)|512/—|79.150/—|5.078/—|—|—|—|

## Read the crossed axes

All24 small-model Medium paired cells complete: 132 matched request
pairs, 220 fresh completed requests across40 provider cells, and four
verified reused8192:256 pairs (44 prior completions). Both providers
use the same rendered prompt population at each cap. Actual EOS can
end before the cap; this is not a forced-output benchmark.

- 2B C1: cap128/256 TTFT near-identical at each input size. At cap128,
  median post-first time per additional reported token (ms)
  21.88/22.00,21.99/25.00,24.22/41.87 (ZG/vLLM). Native
  1K prefill gap remains, while singleton generation is relatively
  stable over the input curve. Separate 2B R512 from 0.8B R128.
- 2B C8: normalized native/vLLM rate at1024:128
  151.134/151.854,1024:256 128.975/144.239,2048:128
  134.303/115.467,2048:256 125.124/117.431,8192:128
  35.691/29.590,8192:256 44.149/37.620. The 1K larger-output
  scheduling/generation gap is visible despite near-parity at128.
  Both cap variants at2K/8K favor native in this measurement scope.
- 0.8B C1: native slower in both1K/2K cap variants, near
  parity in generation at8K, still slower TTFT. Do not hide its
  costs with the 2B aggregate.
- 0.8B C8: 8192:128 both actually generated1024 tokens;
  TTFT82.187/19.037s, rate11.378/39.541, no normalization.
  8192:256 TTFT81.141/16.974s; native input-side costs dominate
  both caps, while post-first timing also varies with actual
  cohort/scheduling. This identifies a regime, not a physical
  mechanism; reprofile actual prefill path before changing kernels.

## Actual recovered larger cells and blockers

0.8B C1 30720:512 both completed512 tokens, TTFT18.903/10.797s,
tok/s7.7793/8.7977. 27B C1 prior2048:64 comparator retry
completed with64/64 output, TTFT6.744/4.244s, rate2.7381/3.0358.
Prior0.8B C8 8192:256 recovered; earlier client deadline failure
retained in journal/lifecycle, successful sample replaces its raw
sample file. 27B C1 comparator original timeout JSON separately
retained. 0.8B C8 16384:256 all8 native requests hit provider:timeout
even with sufficient client allowance. 2B C8 30720:512 native
admitted at24GiB/context32768/R64/page128; required model upper
13840747680B, host upper16618535744B, root reserve7619346432B.
Only1/8 completed (309 tokens),7 provider:timeout; vLLM8/8,
3763 output,TTFT117.849s,18.2731tok/s. Do not use incomplete
native throughput or infer hardware refusal from timeout. Both
successful model and HTTP owners retire normally.

Native HTTP fixed180s deadline blocks these longer C8 tests.
30720:1024 and both61440 profiles exceed the native512 output cap;
the two61440 input cases also exceed native32768 context.
Client text-only tooling now supports16K outputs, but does not
extend serving or numerical eligibility. X2-11 owns finite
configured response lifetime, longer output retention/observation
pricing, ingress/wire/replay bounds and source-valid context
geometry. Recover blocked native arms, use retained matching
vLLM arms, qualify30720:1024 and61440:1024 before61440:16384.
No forced truncation, guard bypass, new model acquisition, trust
or host configuration change.

Raw evidence on X2:
`tmp/zg-refresh-20261211/{matrix.jsonl,primary.log,large-and-27b.log,
resume-08.log,resume-large.log,medium-2b.log,medium-08.log,
resume-27b.log,numeric-normalized.json,numeric-report.txt,
numeric-tables.md}`, per-provider directories and lifecycle receipts.
L5 authored numeric-grid manifest, original27B tokenizer manifest,
run-medium/report-numeric/render-numeric-tables scripts and exact
runner inputs. No new inference source optimization.

## 27B C8 continuation and remaining scope

Actual context2560/75GiB, native R64, admitted model upper62752090272B,
host upper15830057792B, root reserve5879365632B. All32 native
requests complete. vLLM cold readiness119.811s; two Short cells
complete (16 requests), remaining1024:64/2048:64 vLLM arms not
started before the bounded campaign ended. Native completed
those cells, TTFT29.774/79.150s, rates10.283/5.078tok/s.
Keep them as unpaired measurements, not comparative results.
27B new shared full-cap Medium family is tokenizer-verified but
unmeasured; 27B larger contexts/widths require actual fit.
The two actual native deadline failures above, 0.8B C8 30720:512
(unrun), 30720:1024 and both61440 profiles remain outstanding.
Do not repeat completed arms merely because a campaign ended.

## Coverage and retirement
Actual campaign attempts: 569 offered, 545 completed, 106 fully measured provider cells; 51 complete paired cells / 256 matched request pairs (historical and new prompt families retained separately).
Verified 28/28 lifecycle receipts clean, exit0, endpoints closed and owned groups gone. Non-ready/admission failures and any different terminal outcome are explicit below, not speed data.
- full-08-c8 / zerogravity / extended: incomplete, {'TimeoutError': 8}
- full-27b-c1 / vllm / standard: incomplete, {'TimeoutError': 1}
- full-08-c8 / zerogravity / long: incomplete, {'provider:timeout': 8}
- large-2b-c8 / zerogravity / long32: incomplete, {'provider:timeout': 7}

All owned benchmark jobs terminal and acknowledged. X2 final
VRAM274448384B, busy0, no KFD owners; unchanged runtime source.
No upstream push.

## All-model target and response lifetime recovery

11 Dec user direction: beat optimized vLLM across every one of the
13 numeric workloads on each original BF16 model0.8B/2B/27B,
C1/C8 and then qualified wider/refill regimes. Lower TTFT and
post-first generation cost; higher equal-output throughput.
No averaging away losses or final Short exemption. Temporary
scoped trade-offs may land as progress; incomplete/losing cells
remain explicit work. See owning model-execution TODO.

X2-11 first slice: finite configurable server response lifetime
(default180s, positive up to3600s) through ServerBuilder, control
ServeOptions, client ServeBuilder, typed ServeDoc
response_timeout_secs, CLI --response-timeout-secs and settings.
One absolute deadline computed before actual semantic/embedding
admission, carried through foreground stream/nonstream,
Responses background terminal/replay and realtime response
owner. Original socket read/write progress and speech limits,
bounded resource ownership, cancellation and inference math
unchanged. No context or generation-cap increase. Cold-invalid
bounds and configured short-deadline foreground/background
original receipt cancellation and retirement tests pass.
Isolated serving phase and all13 assembled workspace phases passed.

Physical X2 release candidate uses same runtime9de02c4e
inference source plus deadline patch, explicit540s server
lifetime and existing bounded client, original verified model
and prompts/caps/active/device budgets. Previously incomplete
native0.8B C8 16384:256 now all8 complete; zero admission
refusals, all native provider-bound complete IDs. Retained vLLM
arm has same prompt identities/inputs/cap and budget.
Native R64 contiguous, 509600 forward dispatches, no new
numerical or performance change; old fixed180s was a blocker.

|Cell|ZG/vLLM actual output|TTFT s ZG/vLLM|Raw tok/s|Normalized tok/s|Post-first ms/token|
|---|---|---|---|---|---|
|0.8B C8 16384:256|1897/1940|340.056945/37.466447|5.0863/31.9283|5.0863/31.4892*|129.0204/156.9308|

Native measured window372.964238s; vLLM estimated60.242875s
at the smaller output total1897 (raw retained). 0.8B TTFT
9.076x vLLM; native generation-cost proxy lower at this
point. This exposes actual prefill gap, not speedup from
deadline change.

Recovered2B C8 30720:512 at context32768/24GiB, R64 paged
page128, unchanged admitted model upper13840747680B, host upper
16618535744B. All8 complete, same original actual prompt/input/cap
and no admission refusals. Provider-bound complete native IDs,
1004151 forward dispatches. Retained vLLM same original measured cell.

|Cell|ZG/vLLM actual output|TTFT s ZG/vLLM|Raw tok/s|Normalized tok/s|Post-first ms/token|
|---|---|---|---|---|---|
|2B C8 30720:512|3844/3763|143.730493/117.849429|20.3024/18.2731|19.9762*/18.2731|89.8771/269.9133|

Native equal-output window estimated188.374117s, vLLM real
205.930748s at3763 output. Native rate+9.32%, TTFT+21.96%.
Post-first cost remains much lower, not physical token ITL.
Both native runs used540s explicit lifetime and same cached original
source/tokenizer/fit, no runtime GPU math/selection change. Both
retirement receipts clean, X2 idle274448384B/busy0/no KFD owners.
All16 recovered complete. Original timeout attempts remain recorded.
Historical campaign545/569 completed +16 recovered completions:
561/585 attempts,53 complete paired cells/272 matched request pairs
and30 clean server retirements, including original prompt families.
Further full baseline remains missing: 27B two reduced-cap C8 vLLM
arms/new full-cap Medium,0.8B C8 30720:512 unrun,30720:1024
and both61440 cases require source-valid capacity work.

Run-local evidence tmp/zg-all-model-parity-20261211 on L5/X2.
No new source-geometry support or model acquisition.

## Independent text generation capacity and 30K/1K qualification

11 Dec X2-11 continuation from0a3fc927. Shared CLI/router
serving output cap1024, detailed observations remain512; reject
oversized observation requests before admission. Existing one-shot,
captured adapter-specific and context limits unchanged. Original
conservative presentation and decoder charges use the actual
requested cap, not server-wide max; no extra small-request charge.
Background replay slots max_tokens+8 rather than global cap, retain
old metadata allowance and price additional event owners at256B.
Finite original wire/store byte limits and failure projection
preserved. No new numerical or execution policy. Text-only above512;
no partially observed output or silent trace truncation. Separate
future >1024 wire/retention, replay pricing and context qualification.

X2 exact L5-authored release patch, original cached source/tokenizer
attested, original prepared engineering-v1 30720:1024 prompt and
warmup hashes verified on each model. Same context32768/24GiB,
active1, original configured source numerical profile, explicit900s
response lifetime. Each provider one measured request and distinct
warmup cap8. Native actual HTTP max_tokens1024 with return_token_ids
refused400 token_metrics_capacity before inference, then ordinary
text-only measurement. Both small models produce >512 real tokens,
natural EOS, no admission refusals. 2B R512 paged page128, same
model upper8016382644B host16272392988B. 0.8B R128 contiguous,
model upper5537057460B host16243438364B.

|Model|C|Profile|Input|Actual output ZG/vLLM|TTFT s|Raw tok/s|Normalized window s|Normalized tok/s|Post-first ms/token|
|---|---:|---|---:|---|---|---|---|---|---|
|2B|1|30720:1024|30714|948/881|16.845929/12.517627|20.2518/8.4569|44.691077*/104.175667|19.713107*/8.4569|31.635171/104.154687|
|0.8B|1|30720:1024|30714|825/848|18.509196/10.772748|8.7125/9.4438|94.691841/87.648577*|8.7125/9.412589*|92.451076/93.293677|

Asterisk only the longer provider estimated at smaller actual output;
TTFT measured. Both original cap512 C1 cases remain distinct.
2B forward581844 dispatches,0.8B721438. 2B normalized rate2.331x
vLLM, TTFT+34.58%;0.8B rate0.9256x, TTFT+71.82%.
One actual pair per model; not repeatability or a new numerical
state oracle. Generation proxy includes client delivery/terminal
overhead. All4 measured requests complete, four owned servers
retired. Source-free presenter streams/nonstreams actual1024
terminal, HTTP binding and serving suite pass. All13 workspace
phases pass (original9 plus recovered native-ui/acquisition/portable-
release/tooling); no runtime bytes changed. The optional HIP
profile test's stale513-output refusal was updated to1025 and
passed on X2. Candidate accepted; all owned jobs retired.
No inference speedup from cap extension, and no proof of1024
output at C8,27B or64K context eligibility. Prior two-model
deadline recovery remains unchanged. Raw evidence on X2
`tmp/zg-output-capacity-20261211/{matrix.jsonl,2b-c1.log,08-c1.log,
output-*,compare.py}`; L5 source patch and exact workload tar.

### Recovered historical 27B C8 peers

No new native arithmetic or 27B fit experiment. Retain the original
0a3fc927-predecessor native completed R64/context2560/75GiB C8 cells
with actual identical historical prompts and cap64, compare fresh
pinned optimized vLLM arms. All16 vLLM requests complete and both
populations have equal512 total output. No normalization needed.

|Profile|Actual output ZG/vLLM|TTFT s|Raw and equal-output tok/s|Post-first ms/token|
|---|---|---|---|---|
|1024:64|512/512|29.773656/17.774142|10.2825/14.0526|332.852719/296.112864|
|2048:64|512/512|79.150497/36.887230|5.0782/8.9994|354.471051/427.352357|

vLLM actual cold readiness84.744s; both provider arms retain the
same original model, tokenizer, prompt hashes, input/cap/context/
active/device settings. Native rates0.7317/0.5643x. Both are genuine
remaining performance losses. New full-cap 27B crossed Medium and
larger contexts/widths remain unmeasured; do not relabel these
reduced-cap populations as new family.

Current combined numeric campaign:561/585 previous attempts and
20 new completions (4 long-output C1 +16 recovered vLLM C8), total
581/605 completed,57 complete paired cells /290 matched request
pairs (includes historical populations),35 clean server retirements.
All5 new lifecycle receipts accepted, cleanup complete, endpoints
closed, owned groups gone, returncode0. X2 idle274448384B,busy0,
no KFD owners. Original timeout attempts remain in historical data.
No new weights, host config, inference math or upstream push.

### First actual Extended 61440:1024 pair

64K candidate from accepted e346b2de, runtime HIP V2 capacity
65536 only; shared transport cap distinct from actual source and
physical admission. Ordinary source-serving default16GiB host
envelope unchanged. Correct paged cold root initialization bound
(3x vector planes, unchanged4x full snapshot) enables actual
2B R512 paged page128. Same original cached BF16 source/tokenizer,
engineering-v1 numeric-grid61440:1024 frozen prompt/warmup hashes,
actual context65536/24GiB/C1,900s native response lifetime. Both
provider requests complete at cap1024, exactly61433 input and
1024 output. Both measured; no output length normalization.

|Metric|ZG|vLLM|
|---|---:|---:|
|TTFT s|56.284126|37.112138|
|Request latency s|98.450706|229.309185|
|Offered window s|98.457601|229.311252|
|Actual tok/s|10.4004|4.4655|
|Post-first ms/token|41.218553|187.875901|

Native dispatches826650, zero refusals, model upper9643776692B,
host upper16703357724B, root825950208B/state reserve3303800832B.
TTFT+51.66%, throughput2.329x, observed post-first cost4.558x
lower. One matched request, not repeatability or physical ITL.
Native finish length, actual output1024, both observed work equal.
Both providers retired, owner cleanup verified; X2 idle.
Runtime patch context64-final.patch and full actual sample/lifecycle
evidence under tmp/zg-context64-20261211 on X2. Production bytes
identical in context64-storage.patch; additional physical test
extends contiguous/paged storage comparison using20GiB host
admission authorized by user, no host default change.
All13 assembled workspace phases pass on unchanged production
bytes. Accepted64K checkpoint retains original physically passed
32K/64K paged state/continuation test; larger20GiB storage
comparison is separate host-envelope work. First attempt at20GiB
found fixed native compiler HOST domain equality to16GiB;
no numerical failure. Other model/cohort fits and independent
high-position source reference remain open.
Combined campaign583/607 completions,58 complete paired cells/
291 matched request pairs,37 clean server retirements (historical
populations retained).

### User-authorized larger-host storage qualification

The accepted64K runtime is325ebe0b. The separate larger HOST policy
candidate carries the existing caller-owned finite allowance through
the reusable HIP compiler context. The first20GiB test refused the
fixed16GiB context policy before physical work; retain that failure.
Corrected candidate actual20GiB process-local allowance, same
original2B/R64/context65536/24GiB device, contiguous and page128
paged state. Actual real61445 input (frozen warmup prompt),
32768/61445/61446 frontiers, all42 domain digests exact, terminal
and following full logits exact, withheld state unchanged.
Contiguous host upper19062612764B, paged16703357724B. Both
models admitted and shut down, actual217.76s differential pass.
This is same native arithmetic across storage policies, not an
independent Torch oracle. No new serving speed result. Source/gpu
checks pass; all13 assembled workspace phases passed for host policy.
Both new server receipts for the accepted61440:1024 pair clean.

### 0.8B Extended with explicit native host allowance

Caller-owned HIP host policy accepted8cc88102, all13 phases pass.
Canonical --host-mib20480 and typed serve.host_mib carried through
HipSourceBudget; original16GiB default, native-only override,
observed OS/cgroup ceiling and original arbiter/backing/lease checks.
Actual original0.8B C1 61440:1024 at context65536,24GiB device,
20GiB host, R128 contiguous. No source math/selection change.
Same exact61433 input and1024/1024 output, both finish length.

|Metric|ZG|vLLM|
|---|---:|---:|
|TTFT s|63.471362|33.147306|
|Request latency s|244.275236|214.173833|
|Offered window s|244.282755|214.176200|
|Actual tok/s|4.1919|4.7811|
|Post-first ms/token|176.738880|176.956527|

Both measured; no normalization. Native TTFT+91.48%, throughput
0.87676x, post-first near parity. One actual pair, not repeatability
or physical ITL. Host upper19062010652B, model7164447412B,
native1136266 dispatches, zero refusals. Both owned server receipts
clean. Combined585/609 attempts,59 paired cells/292 pairs,
39 clean retirements. Exact host config patch and raw samples
tmp/zg-host-config-20261211. All13 assembled phases pass.

### 2B first sustained-output native measurement

80K/16K candidate exact selected-candidate.patch
SHA2564c8fdc3ce3b0792fed62f4f750995ee1bf7573b86a472326e76fd36a582948c6,
runtime basefa84793c. Original BF16 source/tokenizer, frozen
engineering-v1 61440:16384 prepared workload, actual61441 input.
Context81920/24GiB device/20GiB native host, C1/R512/page128,
response lifetime1400s and emitted wire allowance16MiB.
Ordinary text-only HTTP stream, greedy natural EOS, distinct cap8
warmup. Live detailed-observation request at16384 refuses400
token_metrics_capacity before inference. Actual admitted model
upper10457473716B, host17522819868B, root1027276800B.

|Metric|ZG|
|---|---:|
|Actual input|61441|
|Actual output|5446|
|Output cap|16384|
|Finish|stop|
|TTFT s|55.618992|
|Request latency s|285.577083|
|Actual tok/s|19.0697|
|Post-first ms/token|42.232891|
|Forward dispatches|2527810|

One measured request, no admission refusals or errors, clean
lifecycle receipt. Actual61441+5446 extent; earlier real state
comparison through77825 independently covers its full-cap positional
extent, source-free presenter exercises16384 output. Do not claim
actual16384 generated tokens. Chunk count5446; actual mean intervals
by generation quarters41.277672/41.874480/42.626503/43.120359ms
(median41.199900/41.804263/42.396587/42.996572ms).
No physical ITL or causal tokenizer attribution.
Run-local original-tokenizer Python binding diagnostic on natural
corpus prefix IDs, 51 calls per length, median0.020604/0.075359/
0.174743/0.368484/0.731171/0.954874/1.404095/2.941587ms at
128/512/1024/2048/4096/5446/8192/16384. Existing streaming presenter
decodes complete accumulated output; screen is not native binary
or actual model-generated token timing. Future incremental text
presentation must preserve exact replacement/flush semantics.

Native run complete; all13 assembled phases passed (first11 plus
recovered portable-release/tooling after outer build timeout, unchanged
crate source). vLLM matched full-cap arm completed. Retained
background replay still has independent per-record byte and total
store quotas; no full-length retained replay guarantee. Evidence
tmp/zg-extended-output-20261211/{2b-extended-native.log,2b-extended-vllm.log,
matrix.jsonl,extended-output-*,decode-screen.log,assembled.log}.

### Recovered sustained-output comparison

Both providers complete original2B C1 61440:16384,
actual61441 input/prompt hash identical, context81920/24GiB,
natural EOS. Native explicit20GiB host/16MiB wire/1400s lifetime.
Original native5446 and vLLM5687 outputs, both stop.

|Metric|ZG|vLLM|
|---|---:|---:|
|Actual output|5446|5687|
|TTFT s|55.618992|36.985218|
|Request latency s|285.577083|1139.934985|
|Raw tok/s|19.0697|4.9889|
|Equal-output offered window s|285.583498|1093.190702*|
|Equal-output tok/s|19.0697|4.981747*|
|Observed post-first ms/token|42.232891|193.976392|

*Only vLLM estimated at native's actual5446 output; TTFT remains
measured. Native equal-output rate3.827914x; TTFT+50.38%.
No actual full16384-token generation or independent numerical
oracle claim. One measured request/provider; both original
prompt identities and terminal usage verified. Both owned
server receipts clean. Combined587/611 attempts,60 paired
cells/293 matched pairs,41 clean lifetimes.
Accepted a4f311393f8f707d07c80f35ac0ffc7821b1d63e synchronized.
No new inference kernel or numerical policy improvement.
