# Native HIP bounded production cold-prefix sharing — 12 Dec 2026

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

## Selected runtime and contract

Runtime `b57bf8fcd1ed61bbcf5fe039207caeec7bf6b09e`, recovered
from the interrupted conversation and signed on L5. All ten Rust files
match original physical overlay SHA256
`e44c88482e9e3db6b1d1e4e82a2560bc95d9e10065ecf52c6109e6130ef4ef5c`.
X2 release CLI SHA256
`a4b97243121d70cbc067eb69bc79c3052e73f095c52f8c02955a68dcd8e5d7d2`.
Original typed independent control CLI SHA256
`56a453c5a3308d0f19bc95b39769d8715eb7fff7d37c04bfacb1315e7bdcf895`
(59324371 with its lint-only expression correction after physical build).
No additional runtime patch in recovery.

Same original BF16 small Qwen sources and original tokenizer, approved
X2 gfx1151 native HIP V2, context18432, active/cohort8, R64/paged128,
24GiB device/16GiB host. Snapshots:
- 0.8B d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c
- 2B 88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52

Explicit admitted Reference64 only for the selected cold sharing.
Original prepared owner, exact scoped prompt >=1024 tokens and pristine
row, existing full nonterminal chunk progression. Inline producer ID
and bounded wait in original charged Active row. No second queue,
registry, allocator, additional ingress delay or durable per-token
snapshot. Follow only a progressing original producer; on release,
ordinary committed cache lookup/fork, or independent fallback.
Waits/hits counters observe actual decisions/restores; do not grant
authority. Same model/scope authorization and physical state identity
remain mandatory. Auto arithmetic, disabled retention, unscoped or
short requests retain the original path. Not a stock-equivalence or
universal shape-determinism claim.

## Physical lifecycle and engine

Original engine143/143 pass. Physical 0.8B/2B one-entry cache witness
at2049 input: actual leader/follower cancellation, independent scope,
four duplicate pairs with waits4/hits2 (two actual publication
losses); every surviving output exact. Actual listener stop during
three waiting followers, unrelated peer reuse2048, replacement miss0.
Four physically retired model lifetimes, occupied pages0 and original
vector backing idle. Source/strict engine/CLI Clippy pass on identical
candidate. Prior59324371 all13 workspace phases recovered.

## HTTP qualification

Prior independent control and new shared run use identical raw
frozen prompt families, greedy natural EOS and wire token IDs.
2K/8K cap128; Long guard original engineering-v1 history0 input16386,
cap256 (not the full16384:1024 target). Fresh Long controls and
coalesced arms measured in this recovery. Other same-contract
controls from original typed arithmetic qualification. 2K mixed
four distinct duplicate pairs, cold/warm C8. 8K cold/warm C8.
Every group reports actual uncached input plus consumed output work
(including natural EOS). TTFT median across offered group; throughput
actual delivered tokens / group wall. Single pass, not a universal
latency or parity claim. The response exactness comparison checks
raw prompt identity, input and output counts, token IDs, text hash,
finish and cap. Auto/disabled also preserve cached usage. Reference64
sharing intentionally changes cached input count.

| Model | Profile | Policy | Group | TTFT ms before -> after | Output tok/s before -> after | Actual steps before -> after | Waits / hits |
|---|---|---|---|---:|---:|---:|---:|
| 0.8B | 16384:256 | reference64 | cold-wave | 42160.42 -> 8021.12 | 34.29 -> 129.06 | 132800 -> 18112 | 7 / 7 |
| 0.8B | 16384:256 | reference64 | warm-wave | 238.85 -> 222.97 | 304.29 -> 313.22 | 1728 -> 1728 | 0 / 0 |
| 2B | 16384:256 | reference64 | cold-wave | 50368.25 -> 12762.05 | 17.27 -> 56.36 | 132056 -> 17368 | 7 / 7 |
| 2B | 16384:256 | reference64 | warm-wave | 247.11 -> 236.51 | 210.51 -> 214.23 | 984 -> 984 | 0 / 0 |
| 0.8B | 2048:128 | auto | cold-wave | 2322.32 -> 2317.73 | 227.36 -> 227.80 | 17408 -> 17408 | 0 / 0 |
| 0.8B | 2048:128 | auto | warm-wave | 115.85 -> 117.73 | 477.70 -> 478.23 | 1024 -> 1024 | 0 / 0 |
| 0.8B | 2048:128 | auto | mixed-wave | 2344.56 -> 2310.24 | 223.14 -> 220.92 | 17328 -> 17328 | 0 / 0 |
| 0.8B | 2048:128 | reference64 | cold-wave | 2324.26 -> 709.86 | 226.14 -> 373.89 | 17408 -> 3072 | 7 / 7 |
| 0.8B | 2048:128 | reference64 | warm-wave | 115.71 -> 116.21 | 472.48 -> 477.07 | 1024 -> 1024 | 0 / 0 |
| 0.8B | 2048:128 | reference64 | mixed-wave | 2363.52 -> 1276.77 | 221.31 -> 297.18 | 17328 -> 9328 | 4 / 4 |
| 2B | 2048:128 | auto | cold-wave | 3612.91 -> 3558.13 | 142.44 -> 143.87 | 17408 -> 17408 | 0 / 0 |
| 2B | 2048:128 | auto | warm-wave | 200.61 -> 198.75 | 284.81 -> 285.34 | 1024 -> 1024 | 0 / 0 |
| 2B | 2048:128 | auto | mixed-wave | 3578.48 -> 3484.51 | 140.79 -> 142.65 | 17328 -> 17328 | 0 / 0 |
| 2B | 2048:128 | reference64 | cold-wave | 3499.56 -> 1368.79 | 144.78 -> 216.15 | 17408 -> 3072 | 7 / 7 |
| 2B | 2048:128 | reference64 | warm-wave | 201.74 -> 202.22 | 284.82 -> 286.14 | 1024 -> 1024 | 0 / 0 |
| 2B | 2048:128 | reference64 | mixed-wave | 3377.83 -> 1780.61 | 144.58 -> 191.22 | 17328 -> 9328 | 4 / 4 |
| 0.8B | 8192:128 | disabled | cold-wave | 14289.87 -> 14297.68 | 58.97 -> 58.97 | 66432 -> 66432 | 0 / 0 |
| 0.8B | 8192:128 | disabled | warm-wave | 14277.58 -> 14188.97 | 59.13 -> 59.60 | 66432 -> 66432 | 0 / 0 |
| 0.8B | 8192:128 | reference64 | cold-wave | 14515.74 -> 3030.65 | 58.15 -> 185.33 | 66432 -> 9536 | 7 / 7 |
| 0.8B | 8192:128 | reference64 | warm-wave | 224.80 -> 218.02 | 366.58 -> 377.57 | 1408 -> 1408 | 0 / 0 |
| 2B | 8192:128 | disabled | cold-wave | 18376.34 -> 18365.01 | 44.47 -> 44.48 | 66432 -> 66432 | 0 / 0 |
| 2B | 8192:128 | disabled | warm-wave | 18134.24 -> 18135.20 | 45.24 -> 45.30 | 66432 -> 66432 | 0 / 0 |
| 2B | 8192:128 | reference64 | cold-wave | 18611.91 -> 5501.50 | 44.17 -> 108.11 | 66432 -> 9536 | 7 / 7 |
| 2B | 8192:128 | reference64 | warm-wave | 257.07 -> 248.47 | 234.17 -> 246.83 | 1408 -> 1408 | 0 / 0 |

Long actual per-request outputs214/121 for 0.8B/2B; cold prefix
16384 shared by seven followers,114688 model steps avoided per wave,
all32 responses exact. Warm no additional deferral. 2K/8K initial
Reference6496 exact; Long32, fresh Auto56, disabled40. Disabled
every request cached0 and waits/hits0. Auto zero waits/hits, exact
original cached and work counters. Cold Auto throughput near prior
single pass, no general regression claim.

Staggered live-decode witness (8K cap128) warms distinct history1,
starts its actual decode, admits cold history5, observes at least
one64-token quantum of progress after admission, then offers later
identical history5 and unrelated history0. All four active at
observed deferral. The original peer finishes while follower still
waiting and before any shared restore. Both models waits1/hits1,
restore8128, actual group model steps16983/16925. Exact all five
responses per model, including prime-peer, against original typed
control. No timing-based claim of global fairness or arbitrary
mixed-shape equivalence.

Total234/234 exact comparisons;266 requests across14 retired
provider lifetimes (including32 freshly measured independent Long
control requests). Every receipt accepted graceful shutdown, no
SIGKILL. All14 HTTP arms and four physical lifecycle arms restore
their sampled idle272351232B, KFD0/busy0 (12KiB below previous
turn sample272363520B; not a claimed code saving).

## Evidence and reproduction

L5 authored original and recovery scripts under
`tmp/zg-cold-prefix-20261212`: candidate.patch, build.sh, http.sh,
measure.py/measure.sh/private.sh, guard.py/guard.sh/guard-private.sh,
stagger.py/stagger.sh/stagger-private.sh, report.py. Same copied
scripts executed on X2 under mandatory private-network harness,
original approved snapshots and original provider. Raw X2 logs
build.log,08-lifetime.log,2b-lifetime.log,08-listener.log,2b-listener.log,
medium2k.log,medium8k.log,long08.log,long2b.log,auto2k.log,
disabled8k.log,stagger.log; results/ and staggered-results/. The
recovered comparison includes prior typed controls in
tmp/zg-prefix-arithmetic-20261212/results/. Summary aggregate
qualification-summary.json SHA256
f678c39c4b7c27c707a040e72cee9517008cb51fefc88801ce5bac7b8143f794
transferred and verified on L5.

| Arm | Requests | Result SHA256 | Lifecycle receipt SHA256 |
|---|---:|---|---|
| results/16384-256-08-control | 16 | `fe36b60a792f0dcf68a5cff059397be5ec51e9a89fa2f59bfd9061477e438ed9` | `d910bafbafe58798860b16a139f6cd1fbc940fce2e2b7e508d7777752530ab81` |
| results/16384-256-08-reference64 | 16 | `62c66ec8580e3667c17bd1da941c5000b804f64183731759e556501729a7940c` | `b8ebfe693fd845e4faef7bab4861f69e2b1e805a57a66249c7884e8c42cb677f` |
| results/16384-256-2b-control | 16 | `bccd4d9d564fd81ec6081f7648c0e49b6b9e2a54ade2a54254f64f290752590a` | `af785d1e483d4d5f2c5eb493761a9e38fb0b2186c4c43e23f139b00caaa36f6f` |
| results/16384-256-2b-reference64 | 16 | `23d8b5d9e49bef55f9631b643c652c4a560689a05f0d19b5d03d5d4c87fd219f` | `d539a3e87cd681ae1a14c42a895dca995c9b4e9e2af38ed468cc4f878052ebfd` |
| results/2048-128-08-auto | 28 | `7a2677a86216f4b00ae865dce0b5cfcce8b09096abceae10aca9e88536324457` | `484b1282e456a43f20330415c6ed23872c48e7b28a9608f88e233c388835889e` |
| results/2048-128-08-reference64 | 28 | `29ddeedcdc176df774412805eab97ce42a3e7111230d2c5a2e1fe1ee91b751b1` | `5bdb6cad118c17c5cd93056335ccc11b501a1c5c49d764ec0c2b21a77401d9a8` |
| results/2048-128-2b-auto | 28 | `16613b5467d15a31c01ed231143d10433aa49236bcfbbfbadd850ce3545031ad` | `b09cf2bc288fbbba95198753ed47ff401e8a0ed6148b49aca36e99cde1523f0b` |
| results/2048-128-2b-reference64 | 28 | `8a9f2f76c64dfe07f7a47f03b04599de9cd7c30d06aff399c1223ba70a1571c3` | `ea05e3451ca17729a481f5e1b50d166429558a2430048583d6f95751fa337426` |
| results/8192-128-08-disabled | 20 | `6f77be5d4577c5abb9c4c033790cffec6ea9cd5991fb12d3a8aa9eaa5fab465b` | `63772110437c62a3de66dd10391d9565bbd73458013d70833f59d15b535d865a` |
| results/8192-128-08-reference64 | 20 | `6c03bcba4e4487665de394c9e43fc39d5f7e1f5588460145aa9a358a93f8da99` | `4f51ae2a57385d324440b496dd72368162cd5904139b04851071e52ae3111973` |
| results/8192-128-2b-disabled | 20 | `df719a6d8e62ae440cb39cd0fb2bc8cc98970bded7e6465c345a912c683953e6` | `b54e6d2d30feb30c4baeb386a29e684f5888b7a501471cc7c46726fadae7f687` |
| results/8192-128-2b-reference64 | 20 | `fc073a270887bdd835bc28d326437c48ec9e451895eae92df9b7c423e60214e2` | `3861baf0c4642ecb445b89ef8be1c621cb93f91b2a75b4a2352f7e7bd6843bce` |
| staggered-results/8192-128-08-reference64 | 5 | `86bcf9902a1d112e58b0efe2cf81edcd2a669120c189033a02dfb1872d8e7f37` | `c77595824af560c5199096ac1385ee1c63052afa47c095417be63f51adf3dfe6` |
| staggered-results/8192-128-2b-reference64 | 5 | `363a4f2d793b30a021e7db5f75a9d21bdd820ce3ed8af802cb5176e52b621336` | `f543d4b36052f5602a68f50b5b3ce2d6f15015892046ad789d9f5582f7a2e22c` |

## Remaining boundary

Final selected b57bf8fc workspace gate:13/13 phases covered,
source and strict Clippy from the exact recovered overlay; all12
remaining phases pass in L5 assembled-gate.log on committed runtime. Next measure actual branch/edited/generated-history
missed frontiers and improve bounded complete-domain checkpoint
cadence/coordination, not premature radix indexing. Retain independent
physical CUDA, 27B, Extended, full Long target, arbitrary mixed shape
and cross-provider qualification as open. Kernel optimization and
advanced eviction/tier work parked. No new push or provider grant.

## Edited-history opportunity, baseline only

Using the approved original tokenizer and raw frozen 8K history5,
replace one line near the final portion of its technical input.
Original8177 tokens, edited8167, exact common7054, full64 legal
target7040, prior last state-only checkpoint8128. Original prompt
SHA256 4d0092a20ee5c65d77c4fbe058344fea5607a2fedc68dc4f776fbcca64b2ae0b;
edited 230ecdf3d3186cb83905cb4b3692dfd91a1bbd7eb615b7cf78c57f10fbe282f9.
No forced output, original greedy cap128. Per model five serial
requests: original cold, warm, edit cold, edit warm, original revisit.
Same explicit Reference64 with retention enabled vs disabled.
No concurrent sharing for these serial requests. Actual edit misses
all7054 common tokens because no retained complete-domain state
exists at or before divergence (ordinary last checkpoint8128).

| Model | Original cold TTFT ms | Original warm ms | Edited cold ms | Edited repeat ms | Original revisit ms |
|---|---:|---:|---:|---:|---:|
| 0.8B | 2855.68 | 45.02 | 2856.77 | 46.05 | 43.85 |
| 2B | 5289.90 | 62.37 | 5276.84 | 58.83 | 131.24 |

Every edited cold request cached0, actual input8167/output128;
original warm, edited warm, original revisit cached8128.
10/10 enabled vs disabled responses exact;20 requests/four
additional retired arms, original idle272351232B restored. This
is a separate next-stage branch baseline, not an accepted branch
optimization. Potential full64 reusable work7040 only if a
compatible complete-domain checkpoint exists. Do not infer saved
latency or physical memory from this theoretical work bound.
Original branch-corpus.py/branch.py/branch.sh/branch-private.sh
authored L5, executed X2 private harness; branch.log,
branch-corpus.json, branch-results/ and branch-summary.json.
Aggregate branch-summary SHA256
cf71ac41db59666dc91f9e6617e6c8e1c6b159d12a86fb4b279a5bafacd66644.

- 08 reference64 results.json: `c90df6a9b23d0666b42ace74b70dfc4b50ce1d1def7df89adb90d10e10bb7161`
- 08 disabled results.json: `fe95db49b38eaa93fcac92064e864a6339ac2a57ef3c41d0a386bd68148fc9f1`
- 2b reference64 results.json: `a7805328d2aa2fa94e8b69c09227f96caf3283f0ae3ac7723af4331be760b6bb`
- 2b disabled results.json: `4da91df23efb129531aec247935a19f08c4866c48ed3dd3e7c538173648fb862`
