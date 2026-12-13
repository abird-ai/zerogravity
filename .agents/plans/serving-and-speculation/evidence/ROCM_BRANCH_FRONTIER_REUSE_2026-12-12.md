# Native HIP bounded common-frontier reuse — 12 Dec 2026

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

## Selected implementation

Parent86188e1d / runtime b57bf8fc, prior production sharing and full13
gate. Exact selected overlay SHA256
12e6317edc6d26899a77eab9f32e09b5376ea224d9899657521aebcf487459ef,
X2 release CLI bdb8f894febf6f3b3446ef4b45c6b7a97354952cccf61ed89c10fa58570cf3be.
Previous same-Reference64 production control CLI
a4b97243121d70cbc067eb69bc79c3052e73f095c52f8c02955a68dcd8e5d7d2.
Original approved BF16 0.8B/2B, gfx1151 native HIP V2, R64/paged128,
context18432, active/cohort8,24GiB device/16GiB host, retention LRU8.

Existing inline ColdPrefix relation now carries the exact largest useful
full-chunk target (>=1024, below both prompt ends and ahead of producer).
Same original owner, trusted scope and actually admitted Reference64
required. Compare exact tokens once at nomination. No additional ingress
delay. Prior nominated producers only; one wait, no chained dependency.
Previously admitted duplicate groups keep their own identical-prompt
producer, rather than duplicate divergent suffix work. This is a
conservative rule for the current active population, not clairvoyant
grouping of future arrivals. Singletons may follow an existing producer
to an earlier common frontier. Next-round demand is recomputed from
live waiting rows; multiple peers at one target request one publication.
The original committed state-only cache hook receives a demanded bool;
normal HIP last-prompt/consumed-continuation cadence is unchanged when
no demand. Optional publication uses original admitted cache/host
metadata/snapshot/physical owners; cache capacity and eviction unchanged.
Release at the target, original lookup/fork or independent fallback.
No second registry/queue, new cache key or physical allocator.
Already-restored rows remain off for cold production; no repeated wait.
Demand disappears on cancellation; a past frontier is not nominated.
Auto/disabled/unscoped/short routes not opted in; no silent arithmetic
change. Executor::cache_prefix gains a demanded bool, existing default
adapter remains no-op.

Initial overlay56d22c67 qualified before design review. Refined
duplicate-group protection to prevent a large branch's duplicates from
all following an earlier divergent checkpoint and redundantly computing
suffixes. Stopped the initial gate before revising source; final exact
overlay is the only selected candidate. All13 final workspace phases
pass. Engine146/146. Real physical branch fork at7040, original8177
and edited8167, all42 domains and248320 logits exact against independent
edited replay; original producer's state unchanged. Both models,
six final physical lifetimes (branch replay, original cold cancellation/
one-entry eviction, actual listener stop) pass and retire to272351232B.
Branch-demand cancellation/past-target and duplicate preservation
covered by control tests. Branch-specific cancellation with actual
device execution not separately qualified; original actual cancellation
and retirement tests rerun. No fresh physical Auto/disabled arms in
this slice; prior exact guards remain recorded, full final build/test
gate passes. No general arbitrary mixed-shape/context promise.

## Real workload comparison

Same typed arithmetic, fresh provider per arm, frozen original raw
engineering prompts and controlled line edits, approved tokenizer.
Original 8K history5/edited/alternate input8177/8167/8166,
exact common7054, aligned7040; original previous last8128. New
later edit reuses the demanded earlier checkpoint; no claim that
the original serial edit baseline with no active demand is now warm.
Second family uses two distinct histories sharing4800 full64 tokens,
four identical requests each; both retain separate suffix producers.
Third family staggered original then two singleton branches; aligned
4544/6464, actual progress before arrivals. Long guard original history0
inputs16386/16402/16401, common14029, aligned14016, cap256 (not
full16384:1024). Greedy natural EOS, actual output tokens, no forced
generation. Compare input/output/finish/IDs/text hash/prompt hash/cap;
cached usage intentionally changes. Duplicate leader positions can
change with arrival order, compare actual aggregate work. Median TTFT
and actual output tokens/group wall; single pass.

|Model|Profile|Group|Actual steps before -> after|TTFT ms before -> after|Output tok/s before -> after|Waits/hits after|
|0.8B|8192:128|branch-pair|16598 -> 9558|4209.79 -> 3104.91|42.04 -> 52.78|1/1|
|0.8B|8192:128|later-edit|8293 -> 1253|2885.42 -> 478.94|28.07 -> 60.52|0/0|
|0.8B|8192:128|original-repeat|176 -> 176|43.31 -> 44.09|76.19 -> 75.98|0/0|
|0.8B|8192:128|edited-repeat|166 -> 166|41.36 -> 41.11|76.20 -> 76.25|0/0|
|0.8B|8192:128|duplicate-groups|17608 -> 17608|4572.52 -> 4502.36|140.16 -> 143.05|6/6|
|0.8B|8192:128|multi-frontier|24951 -> 13943|7787.10 -> 4538.92|33.90 -> 48.01|2/2|
|2B|8192:128|branch-pair|16598 -> 9558|5841.54 -> 5528.49|28.29 -> 29.62|1/1|
|2B|8192:128|later-edit|8293 -> 1253|5329.68 -> 802.70|15.30 -> 33.71|0/0|
|2B|8192:128|original-repeat|176 -> 176|63.19 -> 64.33|41.72 -> 41.76|0/0|
|2B|8192:128|edited-repeat|166 -> 166|58.27 -> 58.19|40.37 -> 41.95|0/0|
|2B|8192:128|duplicate-groups|17608 -> 17608|6197.91 -> 6207.20|99.57 -> 99.71|6/6|
|2B|8192:128|multi-frontier|24951 -> 13943|11705.97 -> 7110.68|21.48 -> 28.91|2/2|
|0.8B|16384:256|branch-pair|33201 -> 19185|12589.94 -> 9014.57|25.06 -> 32.55|1/1|
|0.8B|16384:256|later-edit|16602 -> 2586|7889.30 -> 1566.47|18.21 -> 43.19|0/0|
|0.8B|16384:256|original-repeat|216 -> 216|50.41 -> 49.98|64.51 -> 63.81|0/0|
|0.8B|16384:256|edited-repeat|217 -> 217|57.34 -> 57.51|64.22 -> 63.84|0/0|
|2B|16384:256|branch-pair|32989 -> 18973|15586.22 -> 13500.79|10.60 -> 11.92|1/1|
|2B|16384:256|later-edit|16527 -> 2511|12656.84 -> 2305.79|7.91 -> 22.58|0/0|
|2B|16384:256|original-repeat|123 -> 123|56.86 -> 57.00|37.84 -> 37.89|0/0|
|2B|16384:256|edited-repeat|98 -> 98|69.99 -> 68.53|37.40 -> 37.22|0/0|

All42/42 paired outputs exact,84 measured requests/eight clean
provider lifetimes (distinct unmeasured warmups). Every work counter
matches actual uncached input + consumed generated work. Both 8K
pairs save7040 steps, later edit7040, multi-frontier11008. Duplicate
groups17608 unchanged, six waits/hits each. Long pair/later each save
14016 steps. Long original/edited/alternate output214/199/201
and121/80/126 respectively. No broad latency guarantee.

## Retained physical observations

Measured after each group drains, not peak during execution or freed
VRAM. More logical checkpoints can retain fewer unique physical
pages because original COW backing is shared. Same admitted cache
and pool bounds in both arms, idle allocations remain owned.

|Model|Profile|Group|Entries before -> after|Occupied pages before -> after|
|---|---|---|---:|---:|
|0.8B|8192:128|branch-pair|6 -> 7|2364 -> 1704|
|0.8B|8192:128|later-edit|8 -> 8|3156 -> 1824|
|0.8B|8192:128|multi-frontier|8 -> 8|3948 -> 1380|
|2B|8192:128|branch-pair|6 -> 7|2364 -> 1704|
|2B|8192:128|later-edit|8 -> 8|3156 -> 1824|
|2B|8192:128|multi-frontier|8 -> 8|3948 -> 1380|
|0.8B|16384:256|branch-pair|6 -> 7|4668 -> 3372|
|0.8B|16384:256|later-edit|8 -> 8|6228 -> 3624|
|2B|16384:256|branch-pair|6 -> 7|4644 -> 3348|
|2B|16384:256|later-edit|8 -> 8|6204 -> 3600|

All eight HTTP arms and six final physical arms retire sampled
272351232B, KFD0/busy0. Accepted graceful HTTP receipts; no SIGKILL.

## Reproduction and next boundary

L5 authored and X2 executed under private-network harness, scratch
tmp/zg-branch-frontier-20261212: candidate.patch, initial.patch,
build.sh/http.sh, corpus.py/measure.py/measure.sh/private.sh, report.py;
X2 build.log and six final physical logs, medium08.log/medium2b.log/
long08.log/long2b.log, corpus-{8192-128,16384-256}.json, results/.
Prior initial-build.log and initial physical logs retained. L5
final-gate.log all13 phases; summary.json SHA256
2dc4ff07c24509bf4ff1b1dbf1f0e39b6c23d96aa80af39c80687f6814acbf46.

|Model/profile|Arm|Result SHA256|Lifecycle receipt SHA256|
|---|---|---|---|
|08/8192-128|control|`e48528c07705fd5844816403a0ad4fcea0b8353b658a3bc3f0edccf657803e5a`|`4750b6e82858df1475982bf22ebe58e2b4474ab0c436e8552e4037ef611e2a78`|
|08/8192-128|reference64|`2fd48a235867118e3b5c3d005fc756c57fd77e5d28ffdfafe416de843d1709f7`|`69853a29c996fa4fdebbf78e3f4c0c15847706cbfdcececf768bd17fa6b6eb37`|
|2b/8192-128|control|`a75746409525d3a834387a26f9e32e8d8f705d21aca1c53a8bcc46c618f39e7d`|`6091022037c20472ccaad4de6ae4736306b241a8a9939541a3fbfb4e21450ad1`|
|2b/8192-128|reference64|`5211532603a2aaa8fcf87be1d7ea7b2d5e4d84b5007340dea95d32ace756e331`|`60de0aa8b8a27b4efed9c61179d4a2da61122e93d9c045a3f62d802aec2e0115`|
|08/16384-256|control|`9e110b82e0fdd922b835b8dcc9c58e290e5f7f3d0bd8a49b9beecce194e8a1ca`|`9d929946a867e7a39ffb4101eea19aa0c2dff3ed33b5a732c4f63039fd22e9f6`|
|08/16384-256|reference64|`05c3290071bc6dbc591a8fd862d98b85dc698b9ed8a8f26135108549572c96a2`|`2c66e1d023795d2ce53a38159e4956c419d34bee8d8461651b7a07a891df237f`|
|2b/16384-256|control|`a9e8b32af2047ed0270f7e8065853fd0394797a3255b3c82a5f0b5e1d8ffd72e`|`8a21f78fc76625e1773ac3ccbe0460c7218aa371489ac402ad8154c206855731`|
|2b/16384-256|reference64|`471e9afcd1b529472bf5c67c174e06c47ee10c5e571dbfb5582789ecb315fed0`|`9eff20a73c842f39f5601f5c67e220fb390884a986ab41409424243fe4faa923`|

Next: historical branch/edit miss adaptation. Measure an actual
compatible retained later checkpoint with a long common prefix but
no restorable earlier root. Consider learning one earlier aligned
demand on the existing request during lookup and publishing it when
that request genuinely computes the frontier. Do not pretend the
first historical miss can restore a past state; this improves future
edits after a witnessed miss. Compare with sparse fixed checkpoint
cadence and its session-capacity cost; no per-token snapshots.
Measure actual generated-history multi-turn continuations and edits
separately before choosing cadence. Reuse original bounded cache and
state owners; no new index merely to match missing state. Full Long
16384:1024, Extended,27B,physical CUDA and cross-provider work open.
Kernel parked. No new push or host authorization.
