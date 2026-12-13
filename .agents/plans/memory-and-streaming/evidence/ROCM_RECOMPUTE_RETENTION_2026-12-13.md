# H5 — bounded recompute-value replacement

13 Dec 2026. Source parent `5369f57e` (H4). Kernel optimization
remains parked at `6a0bf4eb`. Original BF16 Qwen3.5 0.8B/2B on X2.
This is a measured opt-in resident policy, not a universal default,
latency estimator, new physical owner or general tier replacement.

## Candidate

Use the existing `PrefixCachePolicy` as the cold control: `recompute`.
Auto/LRU/FIFO remain unchanged. The ordinary source route requires
explicit resident-only Reference64 (existing original native small-model
ROCm active/cohort8 and qualified aligned context); positive RAM quota
or SSD configuration is refused. Maximum8 retained checkpoints.
Successful reuse maintains LRU order, lazy idle expiry remains
unchanged, scope/identity/actual publication authority is unchanged.
The existing CLI, document serde, SDK and native settings surfaces
carry the new value. No additional policy knob.

Only when logical capacity or actual physical pressure requires
eviction, derive bounded predecessor masks from the existing cache's
exact typed compatibility keys and actual token sequences. For each
victim group, sum one prospective revisit of each removed frontier
less its longest surviving compatible predecessor. Logical insertion
can include the already available incoming checkpoint as a surviving
compatible predecessor. Select the minimum lost-unit sufficient group;
numeric mask/cold order breaks equal costs. No persistent index,
scores, payload pins or per-token processing. At most8 entries and
256 candidate masks. One-revisit assumption, token work rather than
estimated latency/frequency; no claim that long-prefix time per token
is uniform. Only resident predecessors count in the selected route.

At physical pressure the backend's original actual complete-plane
unique lease coverage and vector/page/fresh-byte fit determine
sufficiency before this advisory cost is considered. Exclude pinned
or unavailable original payloads; a failed fit retains the cache.
Reobserve original pool retirement and permit at most the existing
single prelaunch Capacity retry. Logical weight/capacity and physical
fit remain distinct. No active authoritative eviction, speculative
credit, changed admission, restore policy, transfer, kernel or default.
The existing cold-order physical API is the zero-cost control.

## Exact semantic and physical qualification

Focused engine coverage: compatible predecessor vs foreign scope,
victim groups, already computed incoming predecessor, weight bound
and cold recency tie. Existing configuration and source validation
cover explicit policy and resident-only restrictions; reuse original
load/serve authority and existing quality gates.

H4 heterogeneous real physical page-pressure test extended to use the
actual candidate, retaining both cold-order and diagnostic singleton
controls. Three arms per geometry/model, actual288-page bounded
original 512-token diagnostic pool; no claim ordinary HTTP exhausts
this pool. Actual pinned root, two127-token independent roots,
128-token independent or shared ancestor, 320-token long root.
Incoming127→144 needs24 page sets. Both models:

| Geometry | Cold-order lost work | Forced singleton | Recompute selection | Actual reclaimed sets (vectors/pages) |
|---|---:|---:|---:|---:|
|Independent|254|320|254|2 / 24|
|Shared ancestor|254|192|192|1 / 24|

The selected independent group releases44433408B pool backing;
shared singleton23789568B, enough for its actual demanded pages.
A real lookup pin of the longer root forces the original short group.
Every arm executes actual later revisit work and preserves complete
state/full logits. Twelve arms across both models,36 real replay
comparisons and original active suffix/control checks. Replay-only
ms for cold/recompute: 0.8B independent70.765/72.837, shared70.725/52.733;
2B independent143.256/143.782, shared143.189/107.596. Measured resident
fork intervals summed per arm are <0.2ms, not device transfer timing.

Separate actual canonical Reference64 vector-pressure qualification
uses the original admitted context18432 active/cohort8 model,
independent128 and shared256/320 canonical roots. Hold all original
remaining vector sets with original empty immutable snapshots; no huge
artificial page pool. Actual prelaunch Capacity. LRU evicts independent
128; recompute evicts320 with surviving256. Both release exactly one
actual vector set and retry the same incoming append. Pinned longer
root forces cold independent choice. Later replay128→64 tokens, exact
both original full-vocabulary/all-domain continuations and identical
incoming committed state. Four arms/eight replay comparisons across
two models; replay-only ms LRU/recompute0.8B34.764/18.174,
2B171.275/36.427 (single samples, no statistical time claim).
Resident fork interval sums0.029/0.046 and0.030/0.065ms.
Original 512-token shared-prefix/pressure guards pass both models.
All four physical lifetimes return to283406336B idle VRAM.

Exact L5-authored tested overlay SHA256
`5886b99abbf54bd34fbe2695084b42189cb78f601103baf290a05543697480e8`.
Native test executable
`a1c521f45a2a015cbceb0d63f8a0873ca660a41848100061b4cfbdbbd843b069`,
CLI
`6f06bd2e49bcad8afea1ac365ac79af84f1a6061eeb4bbca201b2d78c02514da`.
X2 build overlay exactly reverted on H4 parent.

## Equal-capacity resident serving comparison

Same final candidate binary for all policies. Original authenticated
raw frozen corpus/tokenizers; natural EOS cap128, distinct122-token
warmup cap8, Reference64 paged128, context18432, active/cohort8,
device24GiB/host16GiB, 6 retained entries, idle expiry disabled,
no RAM/SSD tiers. Same admitted geometry (38016 page sets,22 vector
sets,5436997632B state reserve). One serialized21-request trace
per model/policy, counterbalanced LRU/FIFO/Recompute and
Recompute/FIFO/LRU. Same per-request input, complete output IDs/text,
usage/finish and actual model-token step accounting; independently
audit lifecycle receipts. No new weights or forced generation.

First13 requests are the H4 mixed-length trace but resident-only:
A16386/B122/C2063/D8145/E8197, touch A, F1044/G8180, revisit A/B/C/D/E.
C/D/E and F/G have actual nested canonical frontiers (2048,8128,1024).
Then cold X8213, hot F, cold Y8251, hot F, cold Z8190, hot F,
final A/G. Three distinct long scans interleaved with shorter reused
history expose scan and recency limitations. All rows remain in
the result, not just wins.


| Model | Policy | Executed tokens | Cached tokens | Total wall s | TTFT sum ms |
|---|---|---:|---:|---:|---:|
|0.8B|FIFO|109253|40832|73.888334|44412.294|
|0.8B|LRU|92869|57216|65.256702|35975.455|
|0.8B|Recompute|69381|80704|55.180680|25835.136|
|2B|FIFO|109007|40832|123.956068|75880.129|
|2B|LRU|92623|57216|110.833076|62819.662|
|2B|Recompute|69135|80704|94.052201|45989.292|

Both models: 23488 fewer executed steps vs LRU,39872 vs FIFO;
84/84 matched comparisons exact (126 requests,6 lifetimes).
Output counts2312/2056 identical across policies within model.
Mixed13 steps LRU/FIFO/recompute 42573/58957/34445 for0.8B,
42342/58726/34214 for2B. Scan8 steps 50296/50296/34936,
50281/50281/34921 respectively. Final A TTFT LRU/recompute
8029.073/51.103ms and12513.327/57.547ms. Same admitted limits:
peak occupied4704→5376 pages (588→672MiB), peak allocated
5376→5484, final occupied4608→5376; six retained vector sets.
No freed VRAM, net UMA saving or statistical throughput claim.

Negative result: scan-hot F2/F3 lose their LRU1024-token hits;
TTFT22.859/22.814→312.794/316.358ms and
35.188/34.531→615.667/615.104ms. F1 gains a hit. Recompute's
one-revisit estimate does not capture repeated short-history demand.
Keep opt-in resident policy and original defaults. Next measure
bounded frequency/admission/scan resistance on this actual trace,
including short-hot regressions and long retained value. No claim
that RAM/SSD or broader models/contexts are qualified by H5.

## Validation and evidence boundary

Initial resident HTTP runner assumed a tier placement field that is
absent for resident-only policy. Preserved the interrupted warmup and
first request and retired that lifetime cleanly. Corrected only the
scratch reader; reran the full matrix, no runtime patch change.
Independent audit verifies all outputs, steps, geometry and lifecycle
receipts; cold eligibility/refusal test passes before source IO.
Final X2 idle283406336B, busy0, empty KFD; owned jobs retired.

Exact patch unchanged across workspace gates. Original gate completed
source/gpu/cpu/sdk/cache/references/cpu-product/serving; connector
deadline during native-protocol. Resume ran remaining phases against
the same source; all13 final-source phases passed across logs.
No A1 execution or kernel change.

Local reproducibility evidence:
`tmp/zg-recompute-retention-20261213/` on L5 has candidate.patch,
record-draft.md, gate.log and gate-resume*.log; X2 has run.log,
http-08.log, http-2b.log, audit.log, refusal.log, results/baseline
and interrupted-resident-report, actual candidate binaries and
L5-authored runners. Corrected reader SHA256
`8662bf4739d81b975a144bc7372fa59698df455b976b1cfd46a49514ff259ba2`;
audit SHA256
`e1ce2f5c8e7edf699c92989af68845a365553a337dac04fd65e64b7341542863`.
These are measured evidence, not a second continuation guide.
