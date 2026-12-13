# Native HIP prefix arithmetic attribution — 12 Dec 2026

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

## Decision and scope

Selected runtime remains `88a9eafd3e6675ddfee78270f456faf235078055`.
Stages 1/2 practical cache accepted in their measured scope; stage 3
first-prefill refresh selected, concurrent cold reuse still experimental.
This checkpoint records numerical evidence and a candidate, not a runtime
selection, general cross-shape exactness promise, or new provider grant.
All authoring L5; X2 only execution. Original BF16 0.8B and 2B source,
native HIP V2/gfx1151, R64/page128, context18432, active8/cohort8,
24GiB device/16GiB host. Approved snapshots:
- 0.8B `d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c`
- 2B `88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52`

## First divergence

Uninstrumented same-owner physical screen uses frozen history5 (2049
tokens, corpus tmp/zg-refresh-20261211/numeric-medium/2048-128.json).
Widths 1,2,4,8,1,8; independent sessions, identical tokens; state-only
R64 prefill through2048; every lane's complete-domain digests at
64/128/512/2048; singleton Decode full-logits readouts at2049 (token271)
and2050 (teacher token760), all lanes. Repeated C1/C8 internally exact;
all pages/vector sets idle on retirement.

| Model | C2 differing domains at64 | C4 | C8 |
|---|---:|---:|---:|
| 0.8B | 42/42 | 42/42 | 42/42 |
| 2B | 0/42 | 36/42 | 42/42 |

0.8B earliest layer Conv0 word586, singleton ba700000 vs cohort
ba710000, 41/24576 differing Conv0 words, max absolute .00390625;
Recurrent0 129551/262144 differing words, max .00020286813.
2B C2 remains exact through2K and following readouts. C4 first
KvDomain3; C8 Conv0 first1588, 03fd0000 vs03f90000,
46/24576 differing words, max .00390625. C8 vs singleton full logits
at2049 differ226339/248320 (0.8B),225795/248320 (2B).
No cache/COW required to reproduce.

Bounded actual producer readbacks (not timing evidence), first R64
invocation through node41, original ResidentFrameCheckpoint compare
in <=1MiB portions on the actual flight, lane0 materialized outputs.
No observer-driven arithmetic selection; omit unmaterialized compact
FFN intermediates. Embedding and RMS exact. Node2 QKV/Z first
observed differing output on 0.8B C2/C4/C8 and 2B C8;
node3 BA and node4 port1 Z exact in those observations; conv and GDN
states subsequently differ. 2B C4 first observed node32 layer3
attention projections; earlier observed outputs exact. This localizes
the observed divergence to projection selection/order, not a claim
that every omitted intermediate edge was traced. Trace reproduces
the uninstrumented state differences.

## Existing Reference64 mechanism

The existing ProjectionOrder::Reference64 path already selects an
authenticated reference64_region when available, or actual borrowed
64-row tiles; no padding. It is bound to source plan geometry for
qualified wider prefill plans. Diagnostic-only R64 selection requires
the existing authenticated full_k capability and temporary
ZG_PREFIX_SHAPE_CANONICAL64 flag. No public or permanent env policy.
Same owner/state/teacher readouts repeated stock vs Reference64.

Both original models: all tested widths/all lanes match singleton
at every sampled complete-state frontier and both full-logits readouts.
Repeated same-shape checks exact. Original singleton digests 16/16
each model preserved (two repeats, six root + two logits digests each).
2B C2 stock vs reference 8/8; 0.8B C2/C4 0/8 each, 2B C4 0/8,
C8 stock vs reference 0/16 each model. Thus canonical order makes
this measured prefix shape-invariant but is NOT bit-identical to
existing stock C8 arithmetic. Preserve stock default.

## Canonical control versus canonical coalescing

Same diagnostic binary and canonical arithmetic in both arms, native
LRU8, fresh authenticated listener and source per arm. Only the
temporary coalescing toggle differs. Prior bounded producer decision
uses exact scoped prompts, existing active rows, inline waiting state
with progress/stall safeguard, original checkpoint and independent
fresh fork. No extra producer table or permanent policy selected.
Frozen raw greedy nonthinking completions, natural EOS; cap128.
2K includes two cold/then warm serial pairs, C8 cold/warm identical
history5, mixed C8 four distinct duplicate pairs (histories2/3/4/6).
8K uses serial pairs and C8 cold/warm. Exclude warmup. Exact comparison
is emitted IDs/text hash, input/output counts, finish, prompt hash
and cap; cached usage intentionally changes. Every measured group
has completed steps equal predicted actual uncached input plus
executed output/termination work. Wall from original request window,
median TTFT, actual output rate; single pass, not general latency/SLO
or performance guarantee.

| Profile | Model | Wave | Cached input coalesced | Actual steps control -> coalesced | TTFT ms control -> coalesced | Output tok/s control -> coalesced |
|---|---|---|---:|---:|---:|---:|
| 2048-128 | 0.8B | cold-wave | 14336 | 17408 -> 3072 | 2320.94 -> 705.78 | 227.26 -> 370.22 |
| 2048-128 | 0.8B | mixed-wave | 8000 | 17328 -> 9328 | 2286.20 -> 1282.63 | 215.19 -> 298.60 |
| 2048-128 | 0.8B | warm-wave | 16384 | 1024 -> 1024 | 116.30 -> 114.46 | 475.97 -> 475.24 |
| 2048-128 | 2B | cold-wave | 14336 | 17408 -> 3072 | 3470.44 -> 1381.08 | 145.16 -> 214.95 |
| 2048-128 | 2B | mixed-wave | 8000 | 17328 -> 9328 | 3355.46 -> 1903.34 | 142.90 -> 187.53 |
| 2048-128 | 2B | warm-wave | 16384 | 1024 -> 1024 | 200.62 -> 201.06 | 284.97 -> 275.49 |
| 8192-128 | 0.8B | cold-wave | 56896 | 66432 -> 9536 | 14493.20 -> 3039.24 | 58.15 -> 183.85 |
| 8192-128 | 0.8B | warm-wave | 65024 | 1408 -> 1408 | 226.16 -> 219.88 | 372.84 -> 374.56 |
| 8192-128 | 2B | cold-wave | 56896 | 66432 -> 9536 | 18525.09 -> 5627.55 | 44.25 -> 106.84 |
| 8192-128 | 2B | warm-wave | 65024 | 1408 -> 1408 | 257.23 -> 250.44 | 243.65 -> 244.08 |

All C8 waves output exactly1024 tokens per arm. Cold identical input
2049/request or8177/request. Mixed 2K aggregate input16312.
96/96 paired responses exact across192 requests/eight retired arms
(2K 28/model,8K20/model); no failed or incomplete arm. 2K canonical
vs stock prior common subset4/20 exact per model (four serial match,
16 cold/warm wave responses differ); 8K common subset4/4 serial exact,
no historical stock C8 wave pair in this comparison. Canonical
coalescing is exact against canonical independent execution only.
2B 2K warm output rate284.97->275.49 (-3.3% single pass), no
claim of unchanged warm or cold singleton overhead generally.
All physical runs and HTTP lifetimes returned272363520B, GPU busy0,
KFD0; accepted graceful terminal receipt, no SIGKILL on HTTP arms.

## Next implementation boundary

1. Integrate an explicit cold typed arithmetic selection into existing
   SourcePlanGeometry/plan construction and admission. Reuse the
   authenticated Reference64 capability and original reduction order,
   not a permanent diagnostic environment flag. Existing
   with_projection_reference_rows requires reference < max_rows;
   R64 physical rows with flattened cohort rows >64 need deliberate
   semantics. Stock C8 default unchanged. Do not silently reinterpret
   native V2 or select a new default based on cache policy.
2. Keep complete source/geometry/state/layout/numerical compatibility
   authoritative (ResidentTextStateIdentity already includes plan
   geometry, numerical profile, storage and service generation).
   Explicitly reject or fall back without coalescing if stable arithmetic
   was not actually admitted; prevent any cross-contract snapshot use.
   No duplicate state authority, allocator, producer registry, queue,
   or artificial padded work.
3. Establish complete-domain/feedback equality under typed admitted
   contract, including partial tails, mixed shapes, decode, 2K/8K/16K
   and actual natural EOS. Qualify leader/follower cancellation,
   failures, missed/evicted publications, listener retirement, bounded
   deferral, fairness and pressure; compare coalesced vs independent
   under same policy and evaluate cold/disabled/warm regressions.
   Separate numerical/behavioral comparison with stock/other providers;
   no universal cross-shape or model/provider exactness claim.
4. Only then select production coalescing on qualified plan. Branching,
   generated-history reuse, longer-context/provider coverage and
   measured indexing improvement follow. Kernel optimization otherwise
   parked; no advanced tier/eviction work in this slice.

## Evidence inventory

Scratch on L5/X2: `tmp/zg-prefix-shape-20261212`. All four overlays
authored on L5, exact applied/built/reversed on X2; no tracked runtime
patch selected. run.sh, trace.sh, reference.sh, coalescing-build.sh,
measure.sh, private.sh, measure.py, report.py preserve bounded
reproduction; run-local diagnostic env only. Hashes follow.

| Overlay | SHA256 |
|---|---|
| witness.patch | `f3f066c5636c5e13c7c3cc907457249b8951e167dcf31a460b615126806f38ec` |
| trace.patch | `bdb164e59f70cb02f2260d6e3130fe53b7e19a5147055822420553a225eb48bf` |
| reference.patch | `8f52ca861835796a928a3663e6b314304902ee4f0f19640ae0cf1773a282cbe2` |
| coalescing.patch | `729d351fe01c35935703bc95458758bc917fb54e1ce9416149cd8329c3d68e15` |
| canonical-summary.json | `863b50b15925a9765a85ff86c64e225b78dd325b5e26c4f7bc7ce3e26fbc8325` |

```text
9b1e4aadf8574953951ef28c953829f153fe62707d971a2130713771bbb64705  tmp/zg-prefix-shape-20261212/shape-test
796bd9105da853742f5e61a0fa14d6ffedce71c5a1f08a5fdee8110f04a550c0  tmp/zg-prefix-shape-20261212/trace-test
7ebea759a228d64d074914c3938ca9c8cb07120e5aef6585a73b72e03e32ebbb  tmp/zg-prefix-shape-20261212/reference-test
f066e211f1e63abbea60f523f373eb10b9e43017b4088c4a548481cdf9349a72  tmp/zg-prefix-shape-20261212/coalescing-cli
56398ddac77abbf6de80d57a194ae7c50be5ee85d72f3433a34be83719930382  tmp/zg-prefix-shape-20261212/08-shape.log
73d072f8ed9216d8c9765a19612067d862cf5e332d8ffb8a7a7484a8997438df  tmp/zg-prefix-shape-20261212/2b-shape.log
4a3a3b6035123b7b44a6c6a4a85a0d05f550f2921f95fda31dc442df6e5121d4  tmp/zg-prefix-shape-20261212/08-trace.log
c3ca7a9840f0a60e8751c8a281ab01d498ca7d542b536a6c561a8bd462e1a2a8  tmp/zg-prefix-shape-20261212/2b-trace.log
351d858c95b5003a9b07e53db60b4e5dccfe13efb5291be13debe23d07d8b3e7  tmp/zg-prefix-shape-20261212/08-stock.log
83711797452442f9710434494bf70f356137e2ee1e4237899cf0f850d0794807  tmp/zg-prefix-shape-20261212/2b-stock.log
f94d5f2549309cfde71a686adf70152a7f4b8c9ad2d646bafde8ac460dd40007  tmp/zg-prefix-shape-20261212/08-reference64.log
9eb3ec4f3ca8f30c3882a2fed20328610c1b4679ccbe2c28580c128416ac4215  tmp/zg-prefix-shape-20261212/2b-reference64.log
cc2c83410443534556586611a3d8f2a9c6c3abe94f4ed1559eabe5673e790b26  tmp/zg-prefix-shape-20261212/medium2k.log
3874a5067745db2d269bb032ca5ec2aa8cc5d2e693b8fb97575a024ecde363ef  tmp/zg-prefix-shape-20261212/medium8k.log
```

HTTP arm result/receipt SHA256 (under canonical-results/<arm>/, results.json and recorded lifecycle_receipt):

| Arm | Result | Receipt |
|---|---|---|
| 2048-128-08-canonical | `cd9f6531ff42f65f11aebf0c561c94f57d581b08c04e45a76e3042a253742abe` | `6383e6464568410825764c7f87fd4e05e423ca11b834af562de0d5ad516eacf5` |
| 2048-128-08-coalesced | `9d4b65625cb50c69de12d97c6ad1798ff6ef0813d531fa43e7cc40b2e4220fb6` | `c8431fac3176b3cc59877db77e20d81f5564aa7b0feac733e63f6364973b1f17` |
| 2048-128-2b-canonical | `e13fe2410bd188417a5cbffcd8cb157656b33dfabdad854cb147c224f196344d` | `ed4a0b6601cf67aa00825234d9338d69ad696398a0fbc530d1552895f95e86c5` |
| 2048-128-2b-coalesced | `3ee3f8cc56efbb048828564f3c6d4a10c75d2862b5fa6694c71f989d0c61618c` | `61d0f4cf45facba882e3953086b5e3992530e49e8f4596fa2ef439415ef3dec0` |
| 8192-128-08-canonical | `eb78fbefbf271cd5fd4d544213c9ef2a92985b7a8e696a3024c7dae68697e988` | `d3f863efaca007e7abc9f2f5b9da37dfe987c50bdaa85af0aa2d2d2b506b6cbc` |
| 8192-128-08-coalesced | `02a96421cece96992d79effe056def9d2014cc97f58ebaa13cc22fdaaaaa67e8` | `c4b997c85ff420fcb7c5ba92306f404944ccabdb461d6eeb8e09f62af955cedb` |
| 8192-128-2b-canonical | `b15009cb8269051af0c85e1bc731e9b4d0f660b8175aca2c77b2f07cb334fdc7` | `12e8998c46726a8153d56dee4cf8180dda48a49518805a47a4d8653896eb18dd` |
| 8192-128-2b-coalesced | `765d07924cea342863142ab60bcc96c36916aac5af88651b6c8df922baa600d6` | `a6c7475e88155a3e4c8b09cad7deeeeb5e556145fc4b00850435fbd83ef57ac2` |

## Selected runtime gate recovery

See the final owning serving checkpoint for completed phase coverage and outstanding phases. Raw L5 prior-gate.log and recovery-gate.log. No diagnostic overlay is included in those gates.

Selected 88a9eafd: 10/13 phase coverage (source from prior final
source/strict Clippy, gpu/cpu/sdk/cache/references/cpu-product/serving
from this turn, native-protocol/tooling recovered after timeout).
First run timed out during native-protocol, not a demonstrated test
failure; retry passed. Outstanding native-ui, acquisition,
portable-release. No need to rerun passed physical evidence merely
for gate recovery. Five unrelated L5 files preserved. Archival
orientation remains partial; no push or A1 changes.
