# ROCm parity: physical attribution and architecture priorities — 9 Dec 2026

Accepted runtime 5c24b894; matrix record 87acc0c9. User directed stopping the
remaining exhaustive matrix cells: use discriminating experiments, not matrix
completion as a condition of further work. Separate TTFT, populated decode,
initial ingress/refill, and actual memory-fit constraints.

**Follow-up user decision:** accept the bounded idle-fill trade-off and
reassess previously rejected small positive optimizations. The historical
rejection in the scheduler section remains the original decision; current
selection and same-history audit are in
[performance compounding review](../model-execution/evidence/PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md).
Retain shape-invariant numerical work as independent, not an automatic
blocker for a scheduling-only gain with no demonstrated same-history fault.

## Physical attribution

Pinned optimized vLLM 0.33.0, graphs enabled, prefix caching disabled;
original cached BF16 Qwen3.5-2B and identical real-profile input IDs.
ROCm rocprof kernel/copy traces, warmup excluded; bounded diagnostic caps
1 and 8 (not the natural-EOS serving benchmark). Native public SDK versus
vLLM offline generation. Count all physical kernel records wholly inside
CLOCK_MONOTONIC windows; sum kernel durations (not critical path or union
busy time). Independent process loads, not an HTTP or exact-output speed
acceptance. Kernel categories are name-based, fused stage boundaries differ.

| Prompt | C | Output cap | Native window ms | vLLM window ms | Native kernel ms | vLLM kernel ms | Native kernels | vLLM kernels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Micro | 1 | 1 | 37.474 | 34.190 | 32.965 | 25.321 | 1001 | 664 |
| Micro | 1 | 8 | 212.656 | 184.620 | 191.957 | 154.402 | 3721 | 3261 |
| Everyday | 1 | 1 | 333.113 | 145.458 | 302.928 | 136.345 | 9032 | 664 |
| Standard | 1 | 1 | 541.875 | 361.087 | 478.743 | 348.771 | 18178 | 664 |
| Long | 1 | 1 | 7750.179 | 5215.110 | 6944.336 | 5184.716 | 155771 | 1317 |
| Micro | 8 | 1 | 86.992 | 73.616 | 60.815 | 61.086 | 1461 | 1334 |
| Micro | 8 | 8 | 261.697 | 288.814 | 223.390 | 268.974 | 4122 | 4113 |
| Micro | 16 | 1 | 144.825 | 119.201 | 121.553 | 106.383 | 1940 | 1342 |
| Micro | 16 | 8 | 405.542 | 344.775 | 340.901 | 322.691 | 5342 | 4175 |
| Micro | 32 | 1 | 365.394 | 214.189 | 268.825 | 198.403 | 2960 | 1358 |
| Micro | 32 | 8 | 681.762 | 466.294 | 566.155 | 441.223 | 6566 | 4191 |
| Short | 8 | 1 | 364.187 | 141.645 | 325.122 | 129.997 | 8555 | 1334 |
| Short | 32 | 1 | 1012.107 | 795.106 | 927.923 | 776.373 | 10972 | 1358 |

Context18432: native active1, vLLM max active8, only offered C1 for paired
cells. Wide context512 active32 both. vLLM additional cap1 Everyday C4
756.928ms window /739.504ms kernel /1330 dispatches; C8
1756.130/1732.693/1334. Long C2 13677.061/13628.481/1328.
Native Micro wide SDK all eight full-width publications for cap8; Short
heterogeneous input lengths split. Native wide trace completed every
window but its final harness retained-host assertion failed by1820 bytes.
Process exited and physical GPU/KFD retired. Diagnostic forgot to drop its
retained plan, corrected in local patch; corrected singleton trace and
original retirement assertions passed. Initial SDK diagnostic optional libc
feature error corrected via platform-specific clock FFI; no permanent fixture
or host policy change. Keep wide traces as diagnostic, not qualification.

Native Everyday1016 score/value old kernels alone 63.028+58.100ms
vs vLLM attention-name group7.667ms. Native Long score packed1945.732,
temporal PV1131.116, probability400.182, V pack259.002, score pack63.603,
old value69.948, old score47.026, attention QK13.699ms: subtotal3930.308ms
(excludes KV append170.880ms). vLLM _fwd_kernel1274.939ms and attention
cache kernels ~3.3ms. Projection-name groups comparable in order of
magnitude (native main BF16 BBS1453.294ms plus smaller projection kernels,
vLLM GEMM-name sum1529.095ms). Native conv rows65.844ms vs vLLM causal
conv340.826 and fused post-conv546.819ms (the latter includes other
preparation; do not claim equivalent fused boundaries). Long native
TRTRI diagonal119.638ms, FP32 paired nn90.430/nt82.502, GDN QKV70.653,
panel pair55.354ms; vLLM named GDN group1158.893 + inverse117.603ms.
The approximately2.65s attention-kernel difference exceeds the observed
2.535s diagnostic wall gap. This is a localization, not a predicted
end-to-end speedup. Native residual/widen/pack/readout can still improve.
C32 Micro native batch_argmax_logits40.263ms in eight calls, important
candidate for producer-local vocabulary reduction.

## Concurrency collapse and scheduler screening

Actual matrix token publications, not offered concurrency: 2B C16 and
0.8B C32 each8 full groups; 2B C32 has28, 0.8B C64 has32. Early work
advances four tokens before late ingress rejoins; then four full-width
steps and a fragmented tail. Client dispatch spread14.6/21.4ms.
No cohort refusals. Full C32 later step~54ms, C64~94ms.
27B C64 Micro has eight full64 groups (first8.227s, later~.805s);
81898 dispatches vs C32 14522. Separate actual GDN/preparation economics.
Worker drains queue until momentary empty; decode priority defers unaged
prefill two rounds; power-of-two execution widths multiply fragmented
tails. Tokenization and state preparation currently on worker too.

Screened typed InitialFill quiet2ms, total24ms only initially idle HIP
wave worker; no waits in dedicated sequential singleton, live decode,
finite task or restored-prefix work. A/B/B/A across two models, 112 waves,
2488 completed requests, complete provider-bound wire IDs. No cell errors.
Micro 6 waves per arm, Short2. Pooled rate = tokens / summed offered windows.

| Cell | A tok/s | B tok/s | Median p95 TTFT A/B ms | Full-width steps A/B |
|---|---:|---:|---:|---|
| 2B C1 on wide server |42.89|42.37|32.78/36.48|n/a|
| 2B C8 |237.41|235.85|72.62/74.48|all8/all8|
| 2B C16 |312.02|309.82|139.56/142.23|all8/all8|
| 2B C32 |338.98|370.12|302.19/299.52|5/6 vs6/6 waves full8|
| 0.8B C1 on wide server |60.92|59.53|21.47/24.24|n/a|
| 0.8B C16 |361.78|401.78|114.94/110.18|5/6 vs6/6|
| 0.8B C32 |411.93|473.39|236.21/228.41|4/6 vs6/6|
| 0.8B C64 |404.91|413.93|533.81/530.14|3/6 vs4/6|

Short pooled 2B C8 148.63/148.49, C32 334.19/334.86;
0.8B C8 181.32/171.83, C64 408.99/411.17. Natural output can vary:
2B Micro C32 2/32 prompt positions differ in fragmented A3-0 only;
0.8B Micro C16 2/16 and C32 6/32 differ in fragmented baseline waves;
0.8B C64 and Short C8 exhibit multiple output identities in A/B;
2B Short C32 also varies. This is existing shape/scheduling-associated
numerical variability, not proof of a new arithmetic fault caused by fill.
Exact outputs/finish/usage across all waves not established. Reject default
fixed wait, especially given singleton and Short regressions. Source/GPU
feature gates passed; candidate source reverted, patch retained. All owned
servers retired. Runtime unchanged.

## Prioritized architecture (work in focused, falsifiable slices)

1. X2-07 attention, highest absolute TTFT opportunity. First screen actual
   1K/2K and 16K QK/PV on real model geometry, independently price native
   packed scratch for R128 and smaller capacities. Current grouped prefill
   requires rows>=16 and frontier>=1024, packed native 8Q/2KV and capacity
   >=8192, scratch region>=256. Everyday1016 misses the fast path entirely.
   Generalize exact reusable primitive, not unconditional threshold removal.
   Move packing to KV producers and use admitted BF16 resident pages:
   retain immutable committed prefixes, private append/COW tails, original
   cancel/fault/publication and full original-state witness. Avoid repeated
   widened root copies and repacking history. Tile QK/softmax/PV to minimize
   global materialization and preserve source BF16 boundaries and reduction
   order. Do not silently substitute online softmax, tensor-core reassociation
   or different recurrence arithmetic. A separately identified optimized
   numerical contract would need explicit approval and independent quality/
   stability/long-context validation. Native exact mode remains available.
2. X2-09 make scheduling work-conserving and shape-stable. Locate first
   divergence in same-input forced aligned vs split/mixed frontier state,
   not token-output only. Prefer arbitrary actual row widths with bounded
   computational tile masks (no fabricated sessions), priced prefill token/
   time budget, interleave prefill with protected decode; refill by cost/
   deadline not blanket two-round deferral. Separate ingress/tokenizer and
   owner preparation from single GPU execution actor. Reuse ready/lease
   machinery; no fixed extra latency for isolated request. Verify mixed
   arrival, ragged lengths, cancellation/backpressure and actual publication
   widths. Retain the accepted bounded idle-fill mitigation; validate new
   arithmetic and end-to-end guards.
3. X2-07 GDN wider prefill: separate independent chunk preparation
   (QKV, coefficients, Gram, factor/solves) from sequential exact64 recurrent
   carry. Batch independent transformations across chunks and sessions,
   share projections, avoid per-member stock calls/initialization. Precompute
   immutable A_log exp once, like SiLU table. Revisit R512/1024 only after
   changed stage economics. On 27B C64 measure actual activation/mandatory
   scratch/provider-stage economics, not count-only change or forced fit.
4. X2-07/08 shape-general decode kernels and greedy head: retain efficient C8
   path at larger width, packed producer-local argmax/top-k (full logits on
   demand), no repeated full vocabulary buffers. Graph replay of typed
   prepared stable plans and fixed admitted storage/ownership, original
   streams and fences; compare actual physical graph children and host gaps.
   Static Rust dispatch/compact BF16/native model specialization can reduce
   general framework/temporary tensor work, not merely reproduce vLLM.
5. X2-11 memory: paged/COW state, independent actual phase liveness and
   capacities; sharing only when compatible with tenant/source/position.
   Prefix reuse and trained target-authoritative speculation X2-13 separately
   benchmarked as changed workload/algorithm, never claimed in uncached
   comparison. Preserve original source, admitted memory and precision policy.

Use C1 Everyday+Long for attention, C8/16/32 Micro+ragged Short for scheduling
and wide execution, 0.8B C64 and actual admitted 27B targeted cells. Reprofile
changed stage and compare matched A/B after each material gain. No requirement
to finish the remainder of the broad matrix before proceeding.

Artifacts: L5-authored temporary runners/patches and X2 raw CSV/JSON/logs in
tmp/zg-parity-localize (vllm-2b-wide, vllm-2b-context, native-2b-wide,
native-2b-context, fill-*). No production probe/fixture committed.
