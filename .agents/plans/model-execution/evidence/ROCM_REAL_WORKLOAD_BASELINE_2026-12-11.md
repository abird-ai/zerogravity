# 11 Dec — fresh real-workload ROCm/vLLM baseline

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Runtime `9de02c4e3cb7d890d54ec8299cdaeb36bb8e624f` (aligned
packed-paged QK writer). No inference source change in this comparison.
Tooling checkpoint `ce71676d` adds Long32 and Long64, without changing
the earlier six workload prompt hashes. Previous matched baseline:
[10 Dec](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md).
This is a measurement checkpoint; uncompleted cells remain explicit.

## Workload extension

Regular Long32: target30720 + max512 output, actual context32768.
Periodic Long64: target61440 + max1024 output, actual context65536.
The +5% input tolerance plus output cap fits each total capacity.
Natural text from the original frozen engineering packet plus eleven
additional local design documents at db3106d6; no repeated filler or
forced EOS. Actual offline original tokenizer rendering on L5
verified all48 unchanged existing prompt hashes against X2. New
Long32 inputs30714,30728,30720,30688,30808,30725,30721,30721,
warm30722. Long64 inputs61433,61433,61483,61440,61439,61451,
61437,61457, warm61445. Distinct requests and all extents fit named
budgets. Original0.8B/2B tokenizer/template file hashes identical;
Long32 archived prompts and tokenizer identities verified on X2.
All three source configs advertise max_position_embeddings262144;
runtime limits remain forward/source context32768, router
MAX_CONTEXT_TOKENS32768, MAX_TOKEN_OBSERVATIONS/MAX_OUTPUT_TOKENS512,
attention rows/members and resident layout bounds. Long64 is a
prepared profile, **not** a native execution qualification. X2-11
owns source-valid larger plans, bounded observations and real
state/ownership/admission qualification before timing.

## Method

Original cached BF16 weights, X2 gfx1151, native ROCm7.2.4, pinned
optimized vLLM0.33.0 ROCm7.2. Native and vLLM served serially, same
device target and configured context/active limits, original verified
source/tokenizer, frozen pre-rendered raw completions, greedy,
natural EOS and no prefix reuse. Original runtime binary retained
from the accepted exact candidate. Small models context18432,
24GiB, native2B R512/R64 and0.8B R128/R64 at C1/C8. C1 three
distinct requests, C8 eight distinct requests, one unmeasured
distinct warmup/profile up to8 generated tokens. Canonical caps
8/128/128/256/256/256; previous 10 Dec Extended/Long capped64,
so do not combine the old and new rates as a matched A/B.
C1 closed-loop successive prompts, C8 actual bounded population.
P95 TTFT and completion tokens per offered second are end-to-end
serving measurements, not decode-only device rate. For each complete
pair verify actual prompt hashes, input counts and cap. Guard passes
when every paired output length differs by at most max(2,20% of max).
A passing guard is reported-work comparability, not mathematical
equivalence. Guard failures retain raw measurements, no strict
throughput speed ratio. No independent oracle or new numerical
qualification implied.

## Complete paired cells (primary campaign)

|Model|C|Profile|Cap|Pairs|TTFT ZG/vLLM s|tok/s ZG/vLLM|Actual output ZG/vLLM|ZG forward dispatches|Length guard|
|---|---:|---|---:|---:|---|---|---|---:|---|
|2b|1|micro|8|3|0.033015/0.037718|43.4545/46.2345|24/24|10707|pass|
|2b|1|short|128|3|0.043339/0.052176|44.9535/49.6351|156/162|64041|pass|
|2b|1|everyday|128|3|0.200508/0.167009|41.7664/42.1107|260/275|119962|pass|
|2b|1|standard|256|3|0.430467/0.403202|39.8014/35.8671|404/428|197068|fail|
|2b|1|extended|256|3|2.178198/2.325134|26.3187/16.9960|466/405|344606|pass|
|2b|1|long|256|3|6.046790/5.340999|14.0957/10.2860|408/478|502617|fail|
|2b|8|micro|8|8|0.076858/0.094277|246.0630/210.5813|64/64|3522|pass|
|2b|8|short|128|8|0.469274/0.167924|156.9890/209.6416|530/522|56377|pass|
|2b|8|everyday|128|8|1.880221/1.815166|115.1314/132.7084|780/776|101780|fail|
|2b|8|standard|256|8|3.752953/3.810089|109.5759/106.1035|1245/1309|153885|fail|
|2b|8|extended|256|8|19.633498/23.365219|45.2833/37.6204|1506/1443|333675|fail|
|2b|8|long|256|8|52.755188/46.769264|25.4276/24.1501|1679/1758|493101|fail|
|08|1|micro|8|3|0.022632/0.032531|61.6066/91.5100|24/24|12981|pass|
|08|1|short|128|3|0.029555/0.037100|62.8376/111.5052|172/169|87918|pass|
|08|1|everyday|128|3|0.199790/0.091495|51.8883/83.9368|262/262|158199|fail|
|08|1|standard|256|3|0.432706/0.262746|47.6844/64.8174|598/590|354303|pass|
|08|1|extended|256|3|2.263494/1.805378|25.2454/25.4414|633/639|555915|pass|
|08|1|long|256|3|6.549012/4.379492|11.4486/13.5058|594/625|798567|fail|

Primary 84 paired requests, 168 completions in complete pairs.
All seven primary server shutdown receipts verified graceful exit0,
cleanup and owned group gone. Additional native0.8B C8 Micro,
Short, Everyday, Standard all32 complete (vLLM arm initially unrun);
Extended0/8 timeout under remaining bounded campaign deadline,
125910 completed forward dispatches, no TTFT/rate result;
Long not started. Native0.8B C8 retires. No admission refusal.
Retain this incomplete scope even after later comparison.
Primary parent exit0; actual physical GPU idle274448384B, no KFD
owners. No hidden overlap or reset.

The second bounded campaign completed Long32 and three paired 27B
cells; the 27B Standard comparator timed out. The remaining 0.8B C8
comparator did not start. All owners retired. Raw X2 `tmp/zg-refresh-20261211/{matrix.jsonl,primary.log,
large-and-27b.log,full-*,large-*}`, including actual per-request
JSON and existing lifecycle receipts. L5-authored run.py/run-large.py,
shell wrappers and pairs.py, no new permanent qualification fixtures.

## First genuine Long32 matched result

Original2B BF16 C1/context32768,24GiB target, one measured request
per provider (distinct original long32 warmup, cap8). Actual
30714 input, cap512. Both complete and retire, exact input/prompt/cap,
507/512 generated tokens, length guard passes. Native actual R512,
paged append512/page128, model_required_bytes8016382644, host upper
16272392988, original device context4294967296B; native full root
423297024B, four roots/reserve1693188096B. These are admitted bounds,
not measured device-memory peak or proof of C8 fit.

|Metric|ZG|vLLM|
|---|---:|---:|
|TTFT s|16.886612|12.541946|
|End-to-end tok/s|15.4113|7.8447|
|Total latency s|32.892317|65.264653|
|Actual output|507|512|
|Post-first-text time/additional reported token ms|31.63|103.18|
|Readiness s|11.863|71.734|

Native forward dispatches411618, zero cohort admission refusals.
Native TTFT+34.64%, raw rate+96.46%, near-equal output lengths.
Only one actual pair; not repeatability or decode-only throughput.
Post-first-text estimate includes delivery/terminal overhead, no
direct comparable vLLM per-token event stream. This shows the
larger context/generation regime is worth measuring, without
attributing the difference to any untraced mechanism. Long32 C8
and Long32 0.8B still require actual matched fit/serving; Long64
has no native execution until X2-11 qualification.


## 27B C1 and outstanding cells

Original27B BF16 C1/context2560,75GiB device budget, native R128,
contiguous state. One request per cell. Existing 27B Everyday and
Standard cap64, not the small-model full-output caps. Same input,
prompt and cap verified in every complete pair; all three length
guards pass.

|Profile|Cap|TTFT ZG/vLLM s|tok/s ZG/vLLM|Actual output ZG/vLLM|ZG dispatches|
|---|---:|---|---|---|---:|
|Micro|8|0.307736/0.305957|3.8494/3.9749|8/8|9281|
|Short|128|0.403080/0.359396|3.8716/4.0537|74/75|76489|
|Everyday|64|3.288204/1.991844|3.2770/3.5432|64/64|91174|
|Standard|64|6.743982/timeout|2.7381/—|64/—|121982|

Native readiness40.747s, vLLM76.060s. Standard vLLM0/1 under
remaining campaign deadline, not a measured speed or fit refusal.
27B C8 and longer contexts not refreshed.

Native-only 0.8B C8 completed measurements (8 requests each):

|Profile|TTFT s|tok/s|Output|Dispatches|
|---|---:|---:|---:|---:|
|Micro|0.080788|285.9852|64|4232|
|Short|0.328811|180.9906|557|89138|
|Everyday|2.067595|141.1327|828|116598|
|Standard|6.300182|114.3770|1699|206192|

Extended0/8 timed out; Long unrun; all six vLLM C8 cells unrun.
Do not repeat the completed native cells solely because the bounded
campaign ended. Resume missing pairs with sufficient individual and
campaign deadlines before selecting more optimizations.

## Closeout

Actual matrix:218 offered,209 completed,9 timeout;49 completed
provider cells,22 complete paired cells (88 matched request pairs,
176 completions),33 unpaired completed requests. No admission
refusal. All11 shutdown receipts accepted, cleanup complete, endpoints
closed, owned process group gone, returncode0. Both owned jobs
completed exit0 and acknowledged. X2 VRAM274448384B, busy0,
no KFD owners. Remaining baseline scope is explicit: 0.8B C8
missing arms; 27B Standard vLLM, C8 and longer contexts; Long32
C8 and0.8B subject to actual fit; Long64 after X2-11. No new
runtime optimization, model download, host setting or upstream push.

## Subsequent numeric continuation

See [numeric workload baseline and crossed Medium grid](ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md)
for the recovered comparator arms, new prompt family, equal-total-output
estimates and actual native deadline limitations. The above remains the
original measurement checkpoint, not the current incomplete-cell list.
