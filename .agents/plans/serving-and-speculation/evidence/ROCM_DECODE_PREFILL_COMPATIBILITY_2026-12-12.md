# Reference64 generated-history numerical compatibility — 12 Dec

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Parent 9e66029d; implementation 2824a615 and evidence bc1a38b6 preserved.
Native HIP V2 original BF16 0.8B/2B, R64/paged128, context18432,
active/cohort8, 24GiB device/16GiB host. Kernel optimization remains
parked at6a0bf4eb. This is scoped correctness evidence, not a new
acceptance contract.

## Physical witness

Use actual original 8177-token prompt and 128 emitted IDs, verified
against retained HTTP prompt/answer/followup hashes and teacher IDs.
127 consumed ->8304; followup8330. Compare all 42 domain digests and
248320 logits. At8128 and same-split8177 all42 exact on both models.
At8179, two decoded tokens vs two-row prefill: 5/42 exact on both;
earliest differing model-layer state is recurrent0. At8192 vs
fresh: 3/42 and2/42 exact; at8256 1/42 each; at8304 2/42 each.
Same-split prefill vs canonical prefill can also differ; aligned
position alone does not legitimize an arbitrary previously computed root.
Compact vs full final decode, independent fork at8304 and direct vs
forked followup8330: all42 exact on both, followup logits all exact.
Decode-origin continuation vs fresh8330: 1/42 exact each;
228924/225985 differing logits, maximum absolute differences
0.28125/0.25. The discrepancy predates restoration/COW.
0.8B actual layer-zero GatedDelta operand trace (qualification
feature enabled, no observer/lowering switch): all three per-row
inputs (6144/2048/32 words) match for both generated tokens and the
262144-word prior state digest matches at8177. Two cached updates
produce next SHA256
046e422d83c102a4fcad1f751227b271a9cf6f70d61527870b08a28939be7e5e;
two-row chunk produces
394905012050045cc9af2af881833b920399017f66b2a91d2af21dc1719c1139.
Thus first observed state-producing arithmetic divergence is GatedDelta
layer0, with equal operands and prior. Exact internal primitive/rounding
remains unisolated; do not infer the same operand result for2B.
Initial aligned trace build omitted qualification feature; no operand
trace in those logs, but both aligned replay checks passed. Corrected
feature build traces0.8B and repeats aligned exactness; retired exactly.

Separate aligned-fork physical witness (same seed): snapshot at8128,
canonical full64 replay to8320 then terminal10, vs independent fresh
8330. All42 domains and all248320 logits bit-exact on both models.
Original and aligned witness processes retired exactly to
272351232B, KFD0/busy0. Diagnostic overlays are not production code.

## Conservative compatibility candidate

One source surface, qwen_source/execute.rs. Actual admitted native
Reference64 R64/paged128 identity only: retain aligned state-only prompt
roots, no completed private-tail/decode roots. Starting pristine or
from an aligned state-only root, the original worker advances full64
nonterminal chunks; terminal readout does not publish a prompt root.
Do not infer compatibility from matching token IDs or a divisible
decode frontier. No change to arithmetic, ownership, index, admission,
scheduler, live continuation, other arithmetic/provider modes or the
existing conservative three-entry historical-learning headroom.
No persistent prefix cache migration required (resident model-local).
Stock/default arithmetic is unchanged, not newly qualified by this
Reference64 witness. This is a fallback, not a decode arithmetic fix.

Exact patch SHA256 1a2b117db6cf6afa7fddb552d91671d4de340baae5d3b1e6033bc26db21b7b65.
X2 release CLI ee5922b053554192e65bf1d44482d7c99a244b520135766ea2e7686b5f066ef2;
test 4d6edc754ecc8b494140a4e74e920134521e2ec32a9f9ca06e3feddd05a2606c.
Actual generated-history HTTP: all10/10 vs existing disabled controls
exact prompt hash, token IDs, text hash, token counts, finish and wire
status; before 7/10. Same actual original generated answer. Fresh and
prior enabled are the previous retained matched controls, not new
timing distributions. All measured work matches predicted executed
tokens; two graceful lifetimes each retire exactly to sampled baseline.
Both followups restore8128 instead of8304, additional176 replay tokens.
Edited repeat still restores8320. Single observations:

| Model | Request | Fresh TTFT ms | Prior enabled | Fallback | Restored |
|---|---|---:|---:|---:|---:|
|0.8B|first|2820.86|2843.99|2828.88|0|
|0.8B|next|2924.21|43.16|126.88|8128|
|0.8B|sibling|2961.56|40.56|116.13|8128|
|0.8B|edit|2966.39|118.12|115.75|8128|
|0.8B|repeat edit|3006.24|36.42|36.03|8320|
|2B|first|5278.27|5318.13|5286.25|0|
|2B|next|5363.01|54.60|182.41|8128|
|2B|sibling|5496.49|51.89|178.59|8128|
|2B|edit|5411.58|179.83|178.71|8128|
|2B|repeat edit|5418.59|46.67|46.47|8320|

Candidate first/next/sibling/edit/repeat entry count 2/3/4/5/5
including warmup on each model. Previous learning capacity comparisons
remain historical evidence; fewer completion entries can change churn
and adaptive headroom. Measure this on the new policy before assuming
unchanged hit counts or broad acceptance. No new CUDA, stock, 27B,
Long/Extended or vLLM claims.

## Evidence and continuation

L5/X2 tmp/zg-decode-prefill-20261212: probe.patch, run.sh, trace.patch,
trace-run.sh, trace-feature-run.sh, fallback.patch, fallback-run.sh,
fallback-measure.py, fallback-private.sh, lifetime-run.sh.
X2 run.log, 08.log/2b.log, trace-run.log, trace-08.log/trace-2b.log,
trace-feature-run.log, lifetime-run.log, fallback-run.log,
turn-results/8192-128-{08,2b}-reference64/results.json and lifecycle receipts.
Probe SHA 35249f11821cb82f1062adc27f1d06039e9b6defe6e172c1b4819546f427e487;
aligned witness overlay 95483a2403d88f5eee801a5c22e8b394e35f571b5d6eb0ccc563cfebb513f459.
L5 full-gate.log. Preserve actual failure/success scopes below.
Before widening generated-history/partial-hit reuse, recover any
incomplete gate/lifetime evidence and isolate the first arithmetic
edge if not yet established. Do not redo the accepted physical
witnesses or reopen the parked kernel optimization campaign.
Then improve canonical generated-history reuse, partial-hit adaptation
and measured indexing; advanced retention/tiering follows.

## Reading recovery cursor

Retained earlier orientation cursor L5 tmp/zg-prefix-retention-reading-5ccdb7b1.md
(not an assertion of all archival reading). At parent9e66029d read actual
AGENTS 1–434; plans README 1–102, TODO 1–768, FULL_IMPLEMENTATION_PLAN
1–1257; latest NEXT_AGENT 1–126, comprehensive master 1–776,
interval history 1–759, reading map 1–764; previous Dec11 prefix master
1–578 and interval 1–487; PREFIX_REUSE_AND_RETENTION 1–435;
INVARIANTS_AND_FAILURE_SEMANTICS 1–158; historical prefix reuse report
1–167 (bounded overlapping reads). Current serving TODO and memory
TODO active sections inspected, not claimed whole current documents.
STATE_CACHE_AND_TRANSACTIONS 1–149, 201–238; resume at150–200 if
truncated combined read. Earlier cursor CURRENT_BASELINE 1–830,
next831. Follow original master §1 order, read original decision
register and architecture/specifications, prior masters, baseline
and owning plans actual bodies; many archival records remain unread.
This turn prioritized the current numerical witness and safe
compatibility change after current master, operating rules and
relevant active contracts; not complete archival orientation.

## Checkpoint qualification

Production candidate existing one-entry Reference64 lifetime checks
both pass: cancellation of follower and producer, independent scope,
four pressure waits/two hits, exact output, zero occupied pages.
X2 all owned jobs retired and acknowledged, clean parent checkout,
272351232B baseline restored. A1 untouched. Full assembled L5 gate
completed source, gpu and cpu phases; SDK started but bounded 320s
window expired before full gate completion. No whole-gate acceptance.
Recover SDK and subsequent phases on exact candidate before declaring
this unit accepted; additionally rerun historical capacity/churn and
listener retirement as appropriate. Signed local checkpoint only.

## Recovered qualification — 12 Dec continuation

Exact 9bca78e2 runtime and retained X2 release binary/patch digests
revalidated; X2 fast-forwarded by checked L5-authored local bundle.
Original source/GPU/CPU plus ten recovered L5 phases SDK/cache/references/
CPU-product/serving/native-protocol/native-UI/acquisition/portable-release/
tooling: all13 pass (recovery-gate.log, exit0). The initial bundle
transport reported leftover cleanup despite fast-forward; independent
subsequent inspection confirmed exact clean HEAD, empty index, no live
git/compute processes. No new trust/network/upstream configuration.

Measured original 8K cap128 at both4/8-entry LRU and disabled,
both models, 24GiB device/16GiB host, active/cohort8, same exact frozen
corpus/Reference64. Fresh controls run on current fallback binary.
44/44 churn and28/28 edited responses exact including prompt hash,
complete IDs, text, token usage/finish and actual model-step accounting.
108 measured requests, 12 graceful HTTP lifetimes, excluding warmups.
All retire272351232B, KFD0/busy0.

| Model | Churn steps disabled/on (4 or8) | Warm TTFT median disabled/4/8 ms |
|---|---|---|
|0.8B|91663/42575|2905.19/38.83/37.45|
|2B|91431/42343|5324.29/50.11/47.99|

Four independent histories and LRU-touched oldest all hit (six hits,
49088 input tokens saved). Four slots retain four canonical roots;
warmup evicted as needed. Peak observed post-drain occupied pages
3072 vs4608 with eight entries, not peak memory or free VRAM.
Edited sequence both models: disabled58086, tight4 25574, LRU8 18534
executed steps; only8 learns7040. Later edit TTFT fresh/on0.8B
2888.9/479.8ms,2B5296.4/807.9ms. Tight4 later edit cold but all
ordinary repeats/revisit hit. Existing headroom unchanged.

Existing Reference64 cold-listener retirement test expected the former
two entries per peer history; corrected only its Reference64 assertion
to one. Both real X2 tests pass (11.96/16.33s): three waits, stopped
listener fully removed, peer warm2048, replacement miss0, final
occupied0 and sampled VRAM exactly restored. Stock fixture unchanged.
Previous one-entry producer/follower tests remain green. No new broad
CUDA/stock/27B/Long/Extended parity claim.

Raw evidence in tmp/zg-decode-prefill-20261212/recovery-results/{churn,edits},
recovery-{churn,edits,listener,gate}.log, listener.patch and original
per-model receipts. L5 reading cursor remains as above; no new archival
completion claim. Next bounded partial-hit adaptation may learn a full64
frontier strictly beyond the actual restored cursor and before the last
ordinary checkpoint, using the existing spare three-entry headroom.
Compare actual generated-history siblings and hierarchical edits; no
new decode-root reuse, index or eviction policy.
