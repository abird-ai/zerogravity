# Resident prefix stage3 — final guards and measured index

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

12 Dec continuation of [partial-hit adaptation](ROCM_PARTIAL_HIT_ADAPTATION_2026-12-12.md)
and [canonical compatibility fallback](ROCM_DECODE_PREFILL_COMPATIBILITY_2026-12-12.md).
Runtime731d1b31. Kernel work remains parked at6a0bf4eb. Prior
comprehensive handoff, original design and historical evidence remain
authoritative for their scopes; this record closes only the measured
native HIP Reference64 resident increment.

## Revalidation

L5 clean signed731d1b31, ahead4 before docs checkpoint. X2 was
clean9bca78e2. Initial parallel inspection timed out, X2 branch
status then log inspection timed out. Verified L5-authored bundle
SHA256 5a27c9550e4b79d2dbae331e5596826e4d66a7fcf77b52bd48fc725386b4fdff
required parent9bca78e2 and contained exact731d1b31.
X2 fast-forward succeeded; trailing status command timed out.
Independent exact HEAD, empty tracked diff/index and idle inspection
then build's full clean checkout guard passed. No trust or remote
configuration changes, no pushes.

Fresh X2 release binaries built from formatted committed source,
not the earlier whitespace-different overlay:
CLI d806cfc5716c3c6931c03a40681a452df10366c5841ec4a83ce07bd4e04217b2;
lib d146329348ee69f62295c78e57e4f2414e4fda37d23c5e15638a163a945ed25b.
Mandatory private network, same pinned offline closure/model sources.
Both one-entry physical lifetime tests pass (20.63/31.62s):
follower/producer cancellation, separate scope, four waits/two hits,
exact continuation, occupied0. Original272351232B idle restored,
KFD0/busy0. Existing all13 formatted workspace gate remains green
(no production source changed this turn).

## Unrelated-history and tight-capacity guards

Actual 8K cap128, both models, admitted R64/page128 geometry,
24GiB device/16GiB host, active/cohort8, LRU. Frozen same histories,
original tokenizer/model hashes, same natural generation. Compare
new production candidate against retained completed disabled and
9bca78e2 matched fallback churn controls. All44/44 candidate
responses exact vs both controls; no timing claims from paired
noncontemporaneous controls. Actual model-step totals, cached
frontiers and cache reports identical. All four physical lifetimes
retired sampled272351232B.

| Model | Steps (4 or8 entries) | Six warm-hit median TTFT (4/8) ms |
|---|---:|---:|
|0.8B|42575|38.91/38.60|
|2B|42343|48.28/48.31|

Max post-drain occupied pages3072/4608. Exact repeated/touched
old history survives insertion. No unnecessary optional roots.

Tight4 generated history: matched fresh production candidate vs
9bca78e2 tight control, and retained disabled fresh outputs.
Both models all5/5 candidate responses exact against both.
Also tight controls exact vs disabled. Both policies execute9428
steps, restore0/8128/8128/8128/8320 and retain2/3/4/4/4 entries.
No new intermediate learned root under capacity. Later sibling
candidate/control TTFT0.8B119.00/117.00ms,2B181.51/182.03ms,
single observations, no performance regression distribution claim.
20 measured requests across four graceful lifetimes (excluding
warmup); all return original physical idle.

## Measured index decision: retain bounded scan

L5 actual optimized zerogravity-engine generic PrefixCache<u32,
usize,[u64;16]> instantiation; actual lookup, common_prefix_len,
record_reuse, fits_without_eviction; not a simulated index.
Key/payload deliberately stand-ins, not fabricated device identity.
Synthetic u32 histories with early/late mismatch, partial/full hit,
foreign scope, 2/5/8 entries at2K/8K/16K/64K. Gated path mirrors
existing 3-entry/two-context spare check and last-frontier guard.
Seven sample means of2000 operations after128 warmup, median
and max sample mean. Ryzen7 5800H L5; hot in-process arrays,
no scheduler mutex contention, GPU restore, tokenizer or network.
No actual 64K inference acceptance implied.

| Context | Partial gated 2 entries us | Partial gated 5 entries us | Exact gated 8 entries us |
|---|---:|---:|---:|
|2048|1.00|3.09|1.32|
|8192|5.77|14.54|8.59|
|16384|12.14|30.15|16.99|
|65536|49.59|120.79|76.50|

Late miss gated5 entries:3.34/14.12/30.81/115.30us.
Full8-entry late lookup:0.80/4.20/8.61/39.33us.
No learning scan under full capacity; 8-entry ungated standalone
common hint max-scale149.74us is not the production learning path.
All assertions pass;156 result rows.
These timings bound the intentionally stressful tested scenarios,
not a universal wall-clock or contention bound. On current small
resident cache they are tiny relative to measured warm inference
tens of ms and cold seconds. Do not add a radix/hash/tree or change
token/history owner just to optimize this. Revisit measured lookup,
metadata and contention when larger lower-tier populations justify
it. No production index change.

Raw L5 tmp/zg-prefix-index-20261212/{measure.rs,run.sh,build.json,
run.log,results.csv}; private offline release build. X2/L5
tmp/zg-partial-hit-20261212 qualification.bundle/scripts archive,
qualification-{build,lifetime,churn,tight}.log, original results
and qualification-results/{churn,generated}/... lifecycle receipts.
CPU job and first two X2 campaign jobs completed and acknowledged.

## Next phase

[Local prefix tiers](../../memory-and-streaming/LOCAL_PREFIX_TIERS.md)
defines H1 typed paged native snapshot transfer/restore witness,
H2 bounded optional RAM placement, H3 opt-in SSD then measured
advanced policies. Existing contiguous F32 checkpoint cannot
rehydrate hybrid paged state; native exact plane/page construction
and original ready/root publication must be qualified first.
No tier implemented/enabled here, no default or numerical change,
no SSD or external provider authorization. Earlier archival
reading cursor remains incomplete; current tiering contracts and
source ownership seams reviewed, not a new complete orientation
claim.

## Additional committed-source generated and Long coverage

Rebuilt731d1b31 enabled8 generated sibling both models, 10/10 exact
vs earlier disabled and previous overlay, identical actual model-step
accounting (9300), cached0/8128/8128/8256/8320 and entries2/3/5/6/6.
Third sibling TTFT63.58/90.56ms, two graceful HTTP lifetimes.
0.8B additional Long16384:256 hierarchical edit, same model/source
profile and original frozen prompt family as earlier2B Long:
all10 candidate/control-vs-disabled comparisons exact including IDs,
text, prompt hashes, usage/finish/wire. Earlier frontier7808, later
target14016. Candidate cached0/0/7808/14016/16384, previous
0/0/7808/7808/16384. Actual steps fresh82986/previous50986/
candidate44778. Third sibling TTFT fresh7715.51/previous5023.29/
candidate1592.14ms, 6208 steps avoided vs previous, 68.3% lower
single-observation TTFT. All three arms completed, no recovery
needed. Actual natural EOS retained (cap256). Earlier2B Long
exact comparisons and 6208 avoided steps remain separate evidence.

Combined this turn:89 completed measured HTTP requests/13 graceful
lifetimes (warmups excluded);69 candidate-vs-fresh comparisons
(44 churn,10 tight,10 enabled,5 Long) exact, matched controls exact
where run. All physical lifetimes retire sampled272351232B.
Logs qualification-enabled.log, qualification-long08.log and
qualification-results/{generated,layered}. No new universal
cross-partition, stock, CUDA, 27B, Extended or full-grid claim.

Final public-listener retirement tests on rebuilt exact731d1b31
SDK executable e899aa6dda79b3df52eef619d046db0a41e79bb8d725c83cc9fce5758bedcecc
both pass (11.83/16.31s), three waits, independent peer warm2048,
replacement cold0, occupied0. Exact baseline272351232B, KFD0/busy0.
All owned jobs terminated/acknowledged. X2 clean731d1b31. This turn
is documentation-only after runtime731d1b31; no new production or
test source changes. A1 untouched. Stage3 accepted only in measured
scope. Next H1 physical native paged host-image witness; no tier
enabled. Prior historical archival reading cursor remains incomplete.
