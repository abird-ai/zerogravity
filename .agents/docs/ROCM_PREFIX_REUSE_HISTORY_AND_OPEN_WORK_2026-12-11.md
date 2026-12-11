# ROCm — complete post-80K kernel and prefix reuse history, decisions and open work

11 December 2026. Companion to the
[new comprehensive master](FULL_COMPREHENSIVE_HANDOFF_2026-12-11_PREFIX_REUSE_AND_RETENTION.md).
Historical interval a4f31139..4a5c7c66, reachable ordinals1303–1322.
Latest runtime56d0bf23; latest recorded recovery4a5c7c66. This is a
historical/evidence concordance, not a second delivery checklist.
Current source, executed evidence and owning TODOs govern continuation.

## A. Every intervening checkpoint

The previous [history companion](ROCM_EXTENDED_AND_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-11.md)
covers through ordinal1302, including capacity, actual output and the
original contiguous0.8B C8 profile. The preceding comprehensive
master §3 links the entire ledger1–1302. The following accounts for
all20 subsequent commits, including non-runtime planning changes.
The linked sections of CURRENT_BASELINE preserve complete operator,
serving, state, failure, admission and normalization details, rather
than repeating or rounding all their tables. Read their actual bodies.
For stable historical source/doc bytes, use git show on the listed commit
without changing checkouts.

### 1303 — b3b6e196, qualified original 0.8B C8 direct paging

Recovered only portable-release and tooling after the prior outer
timeout; eleven already-passed phases reused on identical source.
Accepted scoped exact original0.8B C8 R64/page128 at context18432,
24GiB/16GiB host with same arithmetic and cold fallback. Independent
state domains, full logits, withheld and continuation exact. All128
ordinary requests and8 wire probe requests complete, all13 phases pass.
8192:128 TTFT81.114→14.985s, rate11.411→54.573; 8192:256 rate
18.609→73.911. Equal-output gains distinct from raw because concurrent
output totals/text sometimes differ; do not infer schedule-invariance.
Wire native IDs complete, producer observations unavailable on paged
route. Not a fresh vLLM run. Old a4f31139 capacity not repeated.

[Actual record](CURRENT_BASELINE.md#11-dec--08b-c8-direct-paged-cohort-candidate).
Scratch tmp/zg-08-prefill-attribution-20261211, including original11
and recovered2 phase evidence.

### 1304 — 963def6c, scoped provider launch preflight and actual reprofiles

Fix launch preflight on original lifecycle owner, do not add a new
orchestrator. Selected0.8B ordinary SDK C8 8K:128 wave18.651s vs
87.867s, last first text14.754 vs80.180. Original27B contiguous C8
Standard wave99.584s/last first text77.916; generic attention families
39.049s and largest BF16 family21.772s. Next measured target direct
27B paging, not another 0.8B contiguous attribution. Trace device
active union, complement and inclusive host waits separately.

[Actual reprofiles](CURRENT_BASELINE.md#11-dec--selected-08b-and-27b-c8-physical-reprofiling).
Scratch tmp/zg-08-paged-profile-20261211 and
tmp/zg-27b-prefill-profile-20261211.

### 1305 — bd015841, retain capacity and prefill handoff

Documentation checkpoint preserving previous master/history, actual
attribution and harness recovery. Historical pending snapshots in
those files superseded by later accepted commits. No runtime change.

### 1306 — 0f78fd93, qualified original27B C8 direct-paged cohort

Select narrow authenticated 27B C8 R64/page128/context2560,
75GiB device/16GiB host. Prior six-query-head multiquery route not
qualified; existing member direct-page route. All112-domain eight-lane
comparison through2002, full logits/withheld exact. Corrected invalid
single-row cached prefill diagnostic to multi-token tail; not math
change. Balanced64 HTTP requests, exact native IDs/text, Everyday and
Standard throughput +21.0/+66.3%, retained vLLM89.0/94.2%. All13
workspace gates and actual retirement pass. Other fits not inferred.

[Actual record](CURRENT_BASELINE.md#11-dec--27b-c8-direct-paged-cohort).
Scratch tmp/zg-27b-paging-20261211.

### 1307 — cbfd4f3b, standardize planning rules

Planning-only interleaving commit. Preserve it and follow current
AGENTS/live queue/owning TODO conventions; no new runtime claim.

### 1308 — 8ec49cd3, exact wider stock27B projections

Selected paged actual Standard trace: device active57.432s over
60.265s wave; prefill22.012s in leading stock BF16 family (52.4%
through last first text). Screen actual original matrices/512 activation
rows; choose common -1162084922 WGM4 solution for five shapes,
stock FFN down retained (alternates lose). Exact32 fixed state/readout
checks, same arithmetic/layout, no dispatch/admission change.
48/48 native requests,3072 outputs, exact IDs/text; Standard ABBA
42.052→41.097s TTFT,8.4969→8.6305tok/s,95.9% retained vLLM rate;
Everyday pair22.283→21.896s and12.5698→12.668. All13 gates.

[Actual attribution/screen](CURRENT_BASELINE.md#11-dec--selected-27b-paged-prefill-attribution-and-stock-equivalent-projection-screen).
Scratch tmp/zg-27b-paged-profile-20261211 and
tmp/zg-27b-stock-prefill-20261211.

### 1309 — 7dff739d, exact native small-model decode projections

Five actual selected SDK traces locate ~61% 0.8B 1K:256 time
in stock BF16 projections;2B mostly native already. Shared WMMA
cached/streaming K128 over seven original0.8B shapes at widths1–8,
same exact stock K16/cyclic traversal; bounded offset mask for K1024.
Keep dense head without additional resident padding. Wrong-order
and slower alternatives not selected. All56 shape/width cells exact,
singleton/ragged2/4/8 and32 paged checkpoints exact,13 gates.
Native120/120,22810 output,8 lifetimes clean. C1 1K/2K +28.5/+23.5%
rate; C8 normalized 1K/2K/8K +25.2/+21.8/+2.3%.
C8 2K and8K beat retained vLLM observed axes. One C1 1K TTFT
slower repetition and concurrent differences explicitly retained.
Same-population SDK device union C1 4.210→3.187s and C8
8.148→6.318s, dispatch reductions18.2/18.0%. No universal exact
text across different schedules.

[Actual record](CURRENT_BASELINE.md#11-dec--small-model-medium-attribution-and-exact-native-decode-projections).
Scratch tmp/zg-small-medium-profile-20261211 and
tmp/zg-08-decode-projections-20261211.

### 1310 — 8c6f7763, shared design and validation rules

AGENTS-only interleaving; preserve simple composable performance,
scoped meaningful validation and no overengineered ceremony.
No runtime change.

### 1311 — e972c700, ordered compact singleton attention

Existing compact four-query shared head tile, one row, history>=128:
reuse ordered score/probability/PV instead of generic normalized-values.
No new layout, scratch or arithmetic. Two→three launches/layer, less
device work. All32 actual0.8B/2B contiguous R128 state checkpoints
exact and operator/status boundaries pass, all13 gates. Native52/52
identical matched text;0.8B C1 1K/2K/8K throughput+14.5/+21.9/+34.5%,
observed generation cost−13.0/−21.4/−45.3%;8K TTFT +3.7% retained;
C8 guard neutral. Fresh vLLM17/17: C1 normalized95.7/111.5/143.4%,
C8 2K103.0%; C1 TTFT behind. Eight clean lifetimes. 1K same-pop
device union3.187→2.757s; next cached GDN and TTFT.

[Actual record](CURRENT_BASELINE.md#11-dec--native-compact-singleton-attention).
Scratch tmp/zg-singleton-attention-20261211.

### 1312 — 6fe0009f, shared exact native cached GDN coefficients

Reuse existing finite native IEEE softplus/add/multiply lowering for
cached log-decay. Original exceptional software path, standalone exp,
FP32/F64 and two-stage boundary/status retained. Physical16/32/48
heads suite,128 actual state/readouts across all three models,
13 gates. Native132/132,21415 output,16 clean lifetimes including
two untimed27B starts (corrected corpus assertion, retained original
model-specific tokenization). 0.8B C1 +4.9% repeated, C8 +3.0%;
2B singleton +1.7/+1.5%, C8 Standard+0.8%,1K mixed/neutral
and singleton1K TTFT increase;27B Standard8.6644→8.6519 neutral.
No fresh peer. Recovery independently rechecked exact committed
source, all receipts and tests. Selected actual residual profiles:
0.8B cached log-shift181.192→22.859ms C1 and341.983→43.226ms C8,
2B C8 22.285ms; C1 1K GPU union2.757→2.598s, first text0.247s.
No rerun of accepted HTTP campaign.

[Actual record](CURRENT_BASELINE.md#11-dec--shared-exact-cached-gdn-coefficient-arithmetic).
Scratch tmp/zg-cached-gdn-ieee-20261211.

### 1313 — 3c15b267, exact original0.8B R256 singleton prefill

Separate region eligibility from independently qualified singleton
paging. Extend original0.8B contiguous R256, reference64/ordered64,
retain existing cold fallback and state format. All32 exact physical
checks through8197,13 gates; additional43.4MiB workspace, unchanged
weights/host/roots. Ordinary42/42 requests,6968 output,6 clean
lifetimes, exact text/counts. ABBA1K/2K/8K TTFT−19.3/−18.4/−12.3%,
16K one pair−10.2%; rates+1.3/+3.2/+7.2/+6.7%. Four measured
throughput cells beat retained vLLM, TTFT behind. 1K reprofile
first text0.191s vs0.247;8K packed QK/PV/probability0.665s.
No broad tight-fit or other-context claim.

[Actual record](CURRENT_BASELINE.md#11-dec--original-08b-exact-r256-singleton-prefill).
Scratch tmp/zg-08-r256-prefill-20261211.

### 1314 — 586a04e2, adopt quarter archives

User-directed shared archive migration: canonical .agents/archive/
2026-q4/{docs,notes,plans}; update links, preserve actual prior
documents and history. No runtime change. Current origin/main
tracking ref at handoff. Do not recreate old archive roots.

### 1315 — 65dc05a2, shared packed compact QK score writer

Reuse existing packed-paged four-score reduction/store branch for
canonical compact contiguous packed-Q. Preserve scalar fallback for
misaligned/ragged pitch, mask certification and all arithmetic.
36 operator geometry/view cells exact (four-/six-query and misaligned);
larger K/query tiles no consistent win. Run-local witness budget
argument type mismatch corrected without production change. 60 real
state/readout checkpoints exact,13 gates;52 native requests/8412
outputs,6 lifetimes exact paired text/count. 0.8B R256 C1 ABBA TTFT
−1.66/−2.00/−5.71/−7.52% (1K/2K/8K/16K), rates+0.28/+0.57/
+3.25/+5.07%;27B C1 guard near-neutral. Actual8K QK408→308ms,
unchanged dispatches. Bundle enlarged by archive migration; verified
chunked transfer, not runtime work.

[Actual record](CURRENT_BASELINE.md#11-dec--shared-exact-contiguous-packed-qk-score-writer).
Scratch tmp/zg-contiguous-qk-20261211.

### 1316 — 513d50ec, wider temporal PV and shared ordered probability

Reuse BF16 value dimensions D4 for full contiguous temporal
batch>=16, D2 tails; unpack hoist, original four stripes and RN
separate multiply/add, no changed representation. Shared native
probability ordered complete256 Vec8 sums unrolled and wave-local
4x4 transpose (no workgroup barrier); portable/partial fallbacks
preserved. 18 PV cells exact including status; wider D8/R2/R4 mixed,
not selected.156 actual contiguous/paged state/readouts exact,
all13 gates. Native82/82,12670 outputs,8 lifetimes, exact matched
text/count. 0.8B ABBA TTFT +0.49/−0.83/−4.68/−4.99%, rates
+0.42/+0.21/+2.70/+3.51%;2B C8 1K neutral/8K +0.71%,27B
C1 Standard neutral. 8K actual PV157→116ms and probability100→69ms.
Traced elapsed slightly worse with higher idle gap; uninstrumented
ABBA proves net benefit, combined attribution not isolated.
8K C1 wins retained vLLM all three observed axes.

[Actual record](CURRENT_BASELINE.md#11-dec--wider-contiguous-temporal-pv-and-exact-probability-preparation).
Scratch tmp/zg-temporal-pv-20261211.

### 1317 — 66768f3a, exact original0.8B R512 singleton prefill

Screen original six BF16 shapes at256/512/1024. Common exact IDs
-1162084922/-1162084925 at512, four shape wins/two losses; no new
per-shape tuning table. R1024 diagnostic only. R512 contiguous
original0.8B,2B R512 still independently paged. Reference64/ordered64
and fallback, unchanged page/cohort selection.44 physical exact checks;
invalid one-token tail513 corrected to529, no runtime math change.
Additional86.9MiB workspace, same host/weights/roots. Native48/48,
8156 output,4 lifetimes,13 gates. TTFT−5.82/+2.00/−3.54/−2.75%
1K/2K/8K/16K; rate+0.58/+0.20/+1.77/+1.19%. 2K terminal loss
and Long post-first proxy loss retained. Same8197/128 SDK: stock
BF16 time359→288ms,1536 narrow512x1024 fallback calls36ms,
first text1.837→1.683s, dispatch113117→106931.

[Actual record](CURRENT_BASELINE.md#11-dec--original-08b-exact-r512-contiguous-prefill).
Scratch tmp/zg-08-wide-projection-20261211.

### 1318 — 2c0f53ad, staged prefix reuse/retention roadmap

User chose order: practical resident prefix reuse first; practical
reference-aware eviction that supports several sessions; better
prefix reuse; better retention/eviction including independent
GPU/RAM/SSD tiers and eventually exotic policies. Design initially
held until explicit switch. [Authoritative design](../plans/serving-and-speculation/PREFIX_REUSE_AND_RETENTION.md)
and [single serving checklist](../plans/serving-and-speculation/TODO.md#deferred-prefix-reuse-and-cache-retention).
No runtime change; preserve other kernel work.

### 1319 — 6a0bf4eb, exact R512 terminal and narrow projection recovery

Common reference64 IDs through65..512 only original six small-model
shapes; original larger-model bounds retained. Existing cached linear
K128 narrow512x1024 through512 only Reference64.120 stock and12
native operator width cells exact,44 real checkpoints,13 gates.
No allocation/selector/state change. Native48/48,8156 output,4
lifetimes, exact matched/repeated text. ABBA TTFT−2.84/−9.92/
−2.08/−1.26%, rate+0.36/+1.93/+1.10/+1.04%; 2K prior loss
recovered. Fresh optimized peer12/12,2035 output,5 total lifetimes
clean. Equal-output ratios1.017/1.221/1.749/1.816. 8K all three
axes win, other C1 TTFT gaps remain. Actual8K stock BBS0.288→
0.252s,3882→2346 calls, eliminated1536 narrow fallback; dispatch
106931→105395, first text1.683→1.636s. Kernel baseline parked by
explicit next user instruction, not all-grid parity.

[Actual record](CURRENT_BASELINE.md#11-dec--exact-r512-terminal-and-narrow-projection-recovery).
Scratch tmp/zg-08-tail-projections-20261211, including
compare-fresh.log, raw JSON/receipts, reprofile and assembled gate.

### 1320 — 9e9a3424, first practical scoped native HIP prefix reuse

User explicitly authorized pushing committed kernel history then
switching workstream. Push failed after CA/credential investigation;
see master §0. Activated staged design. Reuse existing complete-domain
snapshot/fork/COW; HIP V2 direct paged within two extra roots and
bounded FIFO. Keep CUDA prompt-only cadence. Trusted fresh listener
scope (disjoint from caller IDs), API-key opt-in default off, typed
configuration and CLI toggles. Retain last useful state-only prompt
and consumed continuation only. Last prompt token always recomputed
for terminal feedback; re-render/re-tokenize exact history. No new
device budget/allocator.

Initial CLI parser switch binding and X2 idle baseline +12KiB precheck
corrected; physical0.8B/2B fork127+17 exact, sibling unchanged.
Ordinary real raw-repeat, history extension and chat-next cold/warm
comparison passed; initial rendered chat fixture included reserved
markers and was corrected to raw user content. Natural zero-output EOS
in 0.8B extension is valid, not failed latency sample. Original CPU
gate stopped on mixed encoder/generation scheduler counter assertion,
isolated rerun pass, full recovery needed; commit provisional at time.
See B and live checklist for complete actual numbers and superseding
qualification. Source/GPU passed, other phases recovered later.
Scratch tmp/zg-prefix-reuse-20261211.

### 1321 — 56d0bf23, exact repeated shared reads in native cohorts

Physical concurrent pressure first refused alias proof, then actor
indirect-address overlap refusal. Permit only repeated initialized
Read of exact same original retained lease/range, same managed read
claim/stream at actor table with disjoint writable table and original
slot guards. Other overlap/Write remain rejected, no new alias proof
weakening or math. Actual0.8B/2B C8 pressure: seven successful siblings
each2048 reused, one independently cancelled; occupied pages300→288
during invalidation, zero after retirement; rotated scope misses.
Alternating FIFO histories reuse zero. Full CPU recovery and remaining/
affected gates assembled; all13 covered, nine unchanged phases reused.
Initial physical wrapper ended +2MiB vs earlier baseline, no KFD owners
or busy; preserve unresolved difference. Source committed; actual
recheck follows. See B and live checklist.

Scratch tmp/zg-prefix-pressure-20261211 (first refusal diagnostics,
shared-read.patch, witness-r2.patch, assembled patch, actual pressure
logs and gate recovery).

### 1322 — 4a5c7c66, record recovered prefix retirement qualification

Latest inspected HEAD both L5/X2. Same runtime56d0bf23. Recover original
pressure witnesses without new source. Both return exactly to newly
sampled276557824B, KFD0, busy0; previous274460672B discrepancy still
unexplained. Actual tests 18.69/30.64s, no further incremental
accumulation. All13 recorded workspace phases verified. Initial FIFO
qualified at measured HIP scope. Broader listener retirement/reload,
other providers/contexts remain. No LRU source change yet. Next
practical LRU/capacity, not redoing kernel or stage-one accepted cases.

[Live qualification/checklist](../plans/serving-and-speculation/TODO.md#deferred-prefix-reuse-and-cache-retention).
Raw X2 retirement-recheck.log and per-model logs in prefix-pressure
scratch. Recovery commit is documentation only.

## B. Actual prefix results and failure/recovery evidence

The final sequential raw markers and pressure recovery log were
independently read on X2 while assembling this handoff. Table below
preserves actual six matched requests per model, including cold
controls omitted from the quick summary. 0.8B eight-slot configuration
is sequential, not concurrent C8 serving benchmark. Original inputs,
natural EOS and same generated text/counts matched for these requests.
Context18432, device24GiB, host16GiB.

|Model|Request|Input|Output|Reused|Model steps off/on|TTFT off/on ms|Elapsed off/on ms|
|---|---|---:|---:|---:|---|---|---|
|2B|raw-first|2063|16|0|2078/2078|421.76/423.26|745.89/747.18|
|2B|raw-repeat|2063|16|2048|2078/30|424.43/34.66|749.09/358.55|
|2B|raw-extend|2084|16|2078|2099/21|430.32/33.40|754.27/357.86|
|2B|chat-first|2042|16|0|2057/2057|405.96/406.97|730.12/731.75|
|2B|chat-next|2077|16|2057|2092/35|433.90/36.19|758.13/361.65|
|2B|edited|21|8|0|28/28|30.96/31.00|178.39/179.85|
|0.8B|raw-first|2063|16|0|2078/2078|613.59/617.93|777.93/782.58|
|0.8B|raw-repeat|2063|16|2048|2078/30|614.46/24.61|778.36/188.75|
|0.8B|raw-extend|2084|0|2078|2084/6|no text/no text|616.26/23.64|
|0.8B|chat-first|2042|16|0|2057/2057|598.27/599.82|762.95/763.66|
|0.8B|chat-next|2077|16|2057|2092/35|614.99/25.55|779.23/191.81|
|0.8B|edited|21|8|0|28/28|22.31/22.42|95.05/95.27|

These are single matched observations, not medians or broad provider
performance. Finish reason length except0.8B raw-extend natural stop.
All four measured listeners retired; invalid auth refused. Raw
`serving-2b-and-eos.log` contains final2B and interrupted first0.8B
control; use final `serving.log` for complete0.8B. Original rendered
chat fixture and zero-EOS assertion failed before corrected full
campaign, not production correctness failures. Physical partial-page
fork both models all-domain/readout exact and independent ownership.

Pressure at active8/cohort8 and same source geometry, warm prompt2063,
each reused2048. Both actual test repetitions have:
- eight readers first text, invalidate two cache entries while in use;
  seven siblings complete; one independent cancellation;
- 0.8B seven (2048 reused,93 output),2B seven (2048,104);
- occupied pages300 before,288 after invalidation,0 after final clear;
  rotate scope misses, alternating reuse0, model shutdown succeeds;
- original test durations18.08/30.81s, wrapper +2MiB relative to
  274460672B. Recovered test durations18.69/30.64s, actual start and
  after both276557824B, KFD0/busy0. No additional accumulation.
  Neither prove leak nor erase prior discrepancy.

Recovery gate distinction: nine unchanged phases from previous prefix
candidate retained (CPU, SDK, cache, references, CPU product, serving,
native protocol, UI and acquisition), source/GPU and portable-release/
tooling rerun for the shared-read correction. All13 recorded pass.
Do not run another full recovery solely from stale provisional note.
Recheck actual logs if identity changed. Original CPU counter test
isolated rerun and complete CPU recovery pass; don't assert every
scheduler race impossible. No new CUDA physical/27B or cache peer.

## C. Rejected, superseded, untested and open are distinct

- Original 0.8B/27B contiguous C8 generic attention and broad old
  prefill hypotheses superseded by accepted scoped direct pages;
  retain cold fallback. Do not extrapolate page/region eligibility.
- Earlier packed/temporal PV R2/R4, cross-query tiling, alternative
  K2/K8/wider QK, wrong-order/native vocabulary or padded layout and
  stock FFN-down variants retained/rejected at their measured scope.
  Previous master, exact screen/history and CURRENT_BASELINE record
  precise variants; preserve reusable correct primitives. R1024 only
  isolated screen. Do not restart already-losing variants unless
  meaningful changed physical regime or actual measured target.
- Wider-region 511/2K tail loss is recovered at6a0bf4eb. One-off
  diagnostic invalid tail/compile/corpus failures are documented,
  not production numerical evidence. Concurrent differences at
  earlier paged campaigns and higher instrumented idle time are
  retained separately. No claim of global deterministic text.
- Kernel remaining: original0.8B C1 1K/2K/16K TTFT, residual QK,
  stock projection, host submission; 2B C8 1K and27B C8 Standard/
  FFN-down; larger context/cohort fit and all thirteen workload
  cells, independent GDN/refill/graph and other X2-08–13. CUDA27B
  correctness separate. Preserve original extended output and host
  envelope, no need redo completed80K/16K.
- Prefix remaining: practical LRU/FIFO same physical budget,
  additional retained checkpoint capacity, actual reference-aware
  physical ownership and retirement, rotate/retire scope and reload,
  hot older history under churn. Current invalidation is cache
  eviction not irrevocable authorization revocation; may be late
  insert by already admitted producer. Stage1 remains marked [~]
  for broader missing cases; current measured HIP scope works.
  No new LRU/radix/tier code asserted. Then better reuse and
  better retention/tiering as explicit design. Do not steal active/
  private reserve or use raw Arc count as physical reclaim proof.
- Other plan owners remain live: platform/release, CLI/routing/UX,
  model acquisition, programmable service, pipeline/fabric,
  distributed, multimodal, numerics/context, CPU/GPU backend parity.
  Read original design and actual pending checklists rather than
  collapsing them into this lane.

## D. Evidence navigation and reproducibility

The most important exact tables and acceptance decisions are already
durable in CURRENT_BASELINE and serving/model-execution TODO. Prior
actual recipes, scripts and candidate patches are tracked under
[model-execution/evidence](../plans/model-execution/evidence/).
At handoff the X2 directories below all existed (directory existence
is not proof every historical file remains intact):
- `tmp/zg-08-prefill-attribution-20261211`
- `tmp/zg-08-paged-profile-20261211`
- `tmp/zg-27b-prefill-profile-20261211`
- `tmp/zg-27b-paging-20261211`
- `tmp/zg-27b-paged-profile-20261211`
- `tmp/zg-27b-stock-prefill-20261211`
- `tmp/zg-small-medium-profile-20261211`
- `tmp/zg-08-decode-projections-20261211`
- `tmp/zg-singleton-attention-20261211`
- `tmp/zg-cached-gdn-ieee-20261211`
- `tmp/zg-08-r256-prefill-20261211`
- `tmp/zg-contiguous-qk-20261211`
- `tmp/zg-temporal-pv-20261211`
- `tmp/zg-08-wide-projection-20261211`
- `tmp/zg-08-tail-projections-20261211`
- `tmp/zg-prefix-reuse-20261211`
- `tmp/zg-prefix-pressure-20261211`

Relevant files per phase are named in the corresponding baseline section
and serving TODO; original per-arm JSON/receipts, A/B summaries, SDK
trace summaries and gate logs retained in their actual scratch owner.
Do not require copying huge CSV/GPU traces into Git. Re-read retained
actual evidence for precise reproduction; if scratch is later unavailable,
durable conclusions and exact source history survive but not necessarily
every raw measurement. Use the actual current approved original model
and workload identities, private harness and existing source/ownership
tests. See previous master §9 and new master §9.

## E. Exact Git ledger for this interval

Generated from the actual reachable commits, not recollected hashes.
The full older ledger is integral via previous master §3 and older
companions. All20 entries accounted for above.

|Ordinal|Exact commit|Subject|
|---:|---|---|
|1303|`b3b6e1964db68175ef077b169de952ef3c0bfe7f`|perf(hip): select qualified 0.8B direct-paged R64 cohorts|
|1304|`963def6c31e3b2de00678505120d8fb138669b88`|fix(bench): preflight owned provider launches and record C8 attribution|
|1305|`bd0158410a21b7c8564504b1a3b90e12ebc19131`|docs(agents): retain December 11 capacity and prefill handoff|
|1306|`0f78fd938656350d6884e365946a196903bd0e99`|perf(hip): select qualified 27B paged cohorts|
|1307|`cbfd4f3b8411e18f2778df61a2930175b59d95b0`|docs(agents): standardize planning rules|
|1308|`8ec49cd3c071baa2dbebc6291a355ef0b7355bff`|perf(hip): select exact wide stock projections|
|1309|`7dff739d3e3008deef8166a0933890dbb2560f9c`|perf(hip): select exact native small-model decode projections|
|1310|`8c6f77632b9a54292dc54ff354e06dfaffd7bee6`|docs(agents): share design and validation rules|
|1311|`e972c7004b7cf66bfd829fb1b46ba9d1bc1972db`|perf(hip): select ordered compact singleton attention|
|1312|`6fe0009f766b71effe1332655cbc59b0e381ff24`|perf(hip): share exact native cached GDN coefficients|
|1313|`3c15b2676f89f18716d9b4e45e62cb29eb1d88ef`|perf(hip): select exact R256 small-model singleton prefill|
|1314|`586a04e20bd4f66c728ffb362b0589d1849e89c8`|docs(agents): adopt quarter archives|
|1315|`65dc05a21e2133e5d1b1eb8f2f4526e5389f9e83`|perf(hip): share packed compact QK score writer|
|1316|`513d50ecf04c1b8557688abfe2ad94fcd1b99483`|perf(hip): widen temporal value loads and share ordered probability lowering|
|1317|`66768f3aa0c24c65b19603e61ba2270108642b52`|perf(hip): select exact R512 small-model singleton prefill|
|1318|`2c0f53ad296fd5d80b475b8571566a1def9a5c19`|docs(plan): defer staged prefix reuse and cache retention roadmap|
|1319|`6a0bf4eb4c5073f0ead9cfd75a6462f7bbab1f7a`|perf(hip): recover exact wide projection tails|
|1320|`9e9a3424cb341c477f8d740f9470b91be62544c8`|feat(serving): reuse scoped native HIP prefix continuations|
|1321|`56d0bf237bca8c694e99650ca29dd92f77a54ce3`|fix(hip): permit exact shared prefix reads in native cohorts|
|1322|`4a5c7c66a9f04b863b9e3c7d4158caf53c279a69`|docs(serving): record recovered prefix retirement qualification|

All source changes can be retrieved from the original Git object; no branch or checkout switch needed.
