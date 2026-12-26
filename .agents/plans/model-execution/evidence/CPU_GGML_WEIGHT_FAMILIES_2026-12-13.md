# GGML packed CPU weight families — 13 Dec 2026

L5, Ryzen 7 5800H. All 24 GGML CPU quantized weight dots without
external scales in llama.cpp v1.1.1 now have portable Rust and
AVX2/FMA/F16C paths. [Format matrix](../../pipeline-composition/FORMATS.md).
No expanded weight cache or runtime dependency on GGML.

## Scope

Disposable execution diagnostics, **not** published checkpoints or
quality recommendations. Source, sidecars and CPU reference setup:
[Unsloth Qwen3.5 0.8B Q8_0](CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md).
Verified original unchanged. Used `llama-quantize --allow-requantize`
with four threads on separate copies; no BF16 conversion or acquisition.

- Q1_0, Q2_0, TQ1_0 and TQ2_0: 186 of the named type plus Q6_K.
- Q2_K: 132 Q2_K, 30 Q3_K, 24 Q4_K and one Q6_K.
- IQ4_NL/XS: 159 of the named type, 27 Q5_K and one Q6_K.
- Mixed grid probe: Q8_0 with `blk.3` through `blk.12` `ffn_up.weight`
  overridden in order to Q5_0, Q5_1, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S,
  IQ3_S, IQ2_S, IQ1_M and MXFP4. Calibration: `llama-imatrix` on one
  128-token chunk of the existing first 1024:128 engineering prompt,
  186 entries. No claim of representative calibration.

## Matched GGML arithmetic

The remaining GGUF drift on this trace was GDN softplus, not the
packed rows. GGML v1.1.1 CPU `unary-ops.cpp::op_softplus` uses
`log1pf(expf(x))` up to 20, then x. The existing reference rounds
1 + exp(x) before log, with a separate branch below −20. Changing
only softplus in a diagnostic coefficient override recovered every
logit across the eight files.

The Rust API now fixes that choice at session creation:

```rust
use zerogravity_model_qwen35::GgufSoftplus;
let session = model.new_session_with_softplus(GgufSoftplus::Log1p)?;
```

Replayed all eight plus the **published Q8_0 and Q4_K_M** through
that API: **39,731,200/39,731,200** F32 logits bit-exact to llama.cpp
and **120/120** free greedy IDs identical. Same-input GGML rows exact
across all ten. Rust replay/rollback/restore passed, including all 42
final domains. No cross-engine state or longer-context claim.

This initial experiment left defaults unchanged. See the later
[CPU default](#ggml-cpu-default). Vector Log1p computes coefficients
on CPU and refuses reference-only checkpoints. The original 0.8B/2B
release checkpoint test passed, including rejection across schedules.

## CPU GGUF input reuse

15 Dec, L5. `GgufInput` borrows one immutable row and issuer. Prepare
once across authenticated tiles and consecutive siblings with the same
activation encoding. Drop the previous pack before changing encoding.
Write each tile into the final output, preserving its original reduction,
post-dot scales, finite checks and cancellation. No tile result allocation
or copy. The caller still admits the output and pack. The source admits
both staging leases.

- [Qwen4](QWEN4_TEXT_SOURCES_2026-12-14.md#transactional-text-traversal):
  attention, GDN, indexer, stream mixing, PLE and routed/shared gate-up
  siblings. Each expert down gets its own SwiGLU input. Synthetic replay
  retained all 272 logit words. One input exercised Q8_0 (60 + 60 + 8
  rows), scaled NVFP4 and direct F32. No Qwen4 checkpoint or timing.
- Private focused checks: 10 Qwen4 and 29 CPU source tests passed,
  including packed and scaled GGML, rollback and release. Strict Clippy
  and targeted rustfmt passed.

**Direct Qwen3.5 0.8B**, not the split path. Same two original files,
four threads per engine, release, raw `The capital of France is` (5 IDs,
no BOS), 12 free greedy decisions. Median ms over 16 one-token forwards
including the first, load and sampling excluded. llama.cpp 1.1.1 Haswell
CPU only, 512 context, F32 KV, no repack or flash attention.

| Original | llama.cpp | ReferenceV1 | Log1p | Exact vectors: ReferenceV1 | Exact vectors: Log1p |
|---|---:|---:|---:|---:|---:|
| Q4_K_M | 19.620 | 89.654 | 89.897 | 1/16 | 16/16 |
| Q8_0 | 28.595 | 103.045 | 105.971 | 12/16 | 16/16 |

Both Rust schedules matched 32/32 top-1 and 24/24 generated IDs.
Only diagnostic Log1p matched all 7,946,240 logits. No default or
checkpoint change. Short feedback, not throughput or quality parity.

- Direct ReferenceV1 was slower in both orders. Before → after:
  Q4_K_M 85.828 → 89.654 ms, Q8_0 98.953 → 103.045 ms. Reverse
  (after first, shown before → after): 96.959 → 98.969 and
  102.261 → 109.632 ms. All 7,946,240 before/after logit words exact.
  The initial llama.cpp medians were 21.720 and 26.683 ms. The direct
  comparison does not measure split packing or explain the slowdown.

## CPU source GDN

15 Dec, L5. Same [direct four-thread comparison](#cpu-gguf-input-reuse),
fresh sessions. ReferenceV1 before → after in both execution orders;
median ms per one-token forward. Baseline includes split input reuse.

| Original | Before first | After first | llama.cpp | After, Log1p |
|---|---:|---:|---:|---:|
| Q4_K_M | 92.902 → 45.067 | 92.640 → 45.098 | 18.736 | 46.191 |
| Q8_0 | 97.950 → 55.205 | 98.409 → 54.740 | 26.921 | 58.850 |

- Shared GGML-order FP32 dot for GDN, QK and sparse selection. Runtime
  x86-64 AVX2/FMA under source FP controls, portable otherwise. Four
  eight-lane accumulators, same reduction and FP64 sum of FP32 tail
  products. Separate decay, subtract then beta, one FMA per state update,
  scale after readout. Dense finite checks now vectorize too.
- Each schedule preserved all 3,973,120 logits and 42 final domains
  per file bit for bit. Both matched llama.cpp on 32/32 top-1
  and 24/24 generated IDs. Only diagnostic Log1p matched every logit;
  ReferenceV1 matched 1/16 and 12/16 full vectors. No cross-engine state
  claim. The combined change more than recovered the earlier direct loss,
  not an isolated GDN timing or a split Qwen4 performance result.
- Focused checks passed: fused rounding, tail, invalid inputs, 32,768-step
  recurrence, synthetic Qwen4 replay, BF16 controls, checkpoint bytes,
  import and rewind. Strict Clippy and targeted rustfmt passed.
  At this point the attention value loop still called scalar `fmaf`.

## CPU attention values

15 Dec, L5. [Source PV](../../../../crates/zerogravity-cpu/src/ops/attention.rs)
applies the GGML Haswell F32 tree to 16 adjacent channels at once.
The release loop uses two packed FMAs per tile per slab. Dense and
selected KV stay in token order; no transpose. Each tile uses 2 KiB of
sums. Both 32- and 256-token padding retain the +0 × +0
updates that turn a negative zero positive. Scalar tails and fallback
share the tree. CPU-only dispatch avoids one redundant validation pass.

- Active-data check: 2,048 synthetic slabs without padding, 16 query /
  2 KV heads × 256. All 4,096 words matched the prior scalar loop.
  24.28–25.06 → 1.48–1.56 ms with the same region checks. Two samples
  each, one operator only, not a Qwen4 request.
- [Same four-thread comparison](#cpu-gguf-input-reuse) vs the
  [vectorized GDN baseline](#cpu-source-gdn). Each schedule preserved
  3,973,120 logit words and all 42 final state domains per original.
  Both matched llama.cpp on 32/32 top-1 and 24/24 generated IDs.
  Default ReferenceV1 matched 1/16 and 12/16 full vectors; diagnostic
  Log1p matched all 32. No change to checkpoint arithmetic.
- Heavy CPU contention inflated the first run (even the prior Q8_0
  build took 119–145 ms). Repeated with the same binaries once the
  competing load ended. Median ms per one-token forward, ReferenceV1
  before → after in both execution orders:

  | Original | Before first | After first | llama.cpp | After, Log1p |
  |---|---:|---:|---:|---:|
  | Q4_K_M | 48.116 → 36.873 | 45.387 → 36.992 | 19.251 | 37.851 |
  | Q8_0 | 54.608 → 45.632 | 55.207 → 45.791 | 26.662 | 46.610 |

- Private checks: grouped tails and signed zeros, Qwen4 synthetic replay,
  BF16, private KV and real 0.8B/2B provider fault rollback passed,
  as did strict Clippy and targeted rustfmt.

## CPU foundation sweep

15 Dec, L5, `fcef7103`. The isolated release sweep passed 328 tests:
Qwen and owned sources (239 + 3), CPU source fixtures (27), real
0.8B/2B GGUF state, fault and checkpoint controls (18), and CPU
operators and sources (41). Includes managed Surogate dynamic FP8
and synthetic Qwen4, not genuine Qwen4 or physical GPU execution.
The subsequent unfiltered `scripts/check.sh` passed all 13 phases
under mandatory user/network isolation. Ignored hardware and local
asset tests are not covered by that gate.

Original Unsloth Qwen3.5 0.8B, four threads per engine. One request per
[Medium](../../../../tools/serve-workloads/README.md)
profile (`1024:128`, `2048:128`), original template without thinking.
ZeroGravity and llama.cpp tokenized the same rendered prompts to identical
IDs. Five-token warmup, then fresh state. Greedy, natural stop or 128
decisions. ZeroGravity processed the prompt one token at a time in
one transaction, projecting logits only at the end. llama.cpp 1.1.1
Haswell CPU: F32 KV, no repack or flash, 3,072 context, microbatch
limit 512.

**ZeroGravity (ReferenceV1) / llama.cpp (batched prefill).**
Single samples; unrelated compilation overlapped parts of the run.
Direct model calls only; excludes loading, tokenization, sampling
and HTTP. Prefill includes first logits; decode averages subsequent
calls, including any terminal decision. Output counts exclude stops.
Different continuations can require different amounts of work.

| Input tokens | GGUF | Prefill s | Decode ms | Output tokens | First mismatch | KL at mismatch |
|---:|---|---:|---:|---:|---:|---:|
| 1,029 | Q4_K_M | 35.67 / 3.19 | 64.0 / 21.0 | 128 / 128 | 1 | 0.061985 |
| 1,029 | Q8_0 | 41.84 / 4.04 | 67.7 / 27.2 | 128 / 79 | 19 | 0.001403 |
| 2,053 | Q4_K_M | 84.07 / 6.36 | 92.0 / 20.7 | 94 / 95 | 76 | 0.115730 |
| 2,053 | Q8_0 | 105.36 / 8.57 | 83.6 / 31.7 | 128 / 128 | 28 | 0.005904 |

- Prefill accounts for most of the gap. No full logit vector matched
  through the first differing decision. At that decision each engine
  ranked the other's winner second, or third for Q4_K_M at 2,053 tokens.
  [KL](../../../../tools/model-correctness/accuracy.py) is llama.cpp → Rust
  over all 248,320 logits at that last shared history, not a threshold.
- **Serial control, 1,029 IDs only.** Feeding llama.cpp one token at a
  time raised prefill to 13.52 / 20.15 s (Q4_K_M / Q8_0) and changed
  its own greedy sequence at decisions 5 / 70.
  Diagnostic Log1p matched serial on all 96 / 80 decisions,
  including both stops, and **43,704,320/43,704,320 F32 logit words**.
  ReferenceV1 still diverged at 1 / 19. No default or checkpoint change,
  cross-engine state comparison or batch-invariance claim.

## CPU prompt batches

15 Dec, L5. The [Qwen schedule](../../../../crates/zerogravity-model-qwen35/src/forward.rs)
runs up to 32 positions layer by layer. Independent projections share
a [CPU batch](../../../../crates/zerogravity-cpu/src/source/batch.rs).
The first comparison below uses hot weight rows with per-token dots;
the second shares unpacking across tokens. Each live F32 plane is
bounded to 2 MiB within the existing session scratch allowance.
Convolution, recurrence, RoPE and private KV still advance in token
order. One publication per caller transaction; read out only its last
row when requested. Traced calls, injected providers and one-token
inputs keep the single-row schedule.

- Original Qwen3.5 0.8B, four threads, five-token warmup then a fresh
  session. First 131 raw token IDs from the [engineering text](../../../../tools/serve-workloads/engineering.md),
  ReferenceV1, prefill through first logits, no HTTP. Serial → batch in
  both orders: Q4_K_M 3.622 → 2.275 / 3.596 → 2.259 s; Q8_0
  4.552 → 3.410 / 4.550 → 3.420 s. Both files matched all 248,320
  logits and 42 final state domains bitwise. Short scheduling check,
  not an update to the [1K/2K comparison](#cpu-foundation-sweep).
- [Windowed batches](../../../../crates/zerogravity-cpu/src/source/gguf.rs)
  stage each paired weight/scale window once across input rows. Synthetic
  split Q8_0 (60 + 60 + 8 rows), scaled NVFP4 and F32 matched individual
  projections bitwise. [Qwen4 prompt traversal](QWEN4_TEXT_SOURCES_2026-12-14.md#split-prompt-batches)
  now uses the same authenticated batches.
  The shared complete-parameter reader serves Qwen4, reference text and
  Gemma audio without assigning numerical policy to the reader.
- Isolated checks: strict Clippy, parameter/CPU tests, synthetic Qwen4
  and real 0.8B/2B SDK pipeline, state-only, multi-tile replay, trace,
  symbolic schedule and provider rollback passed. Gemma audio compiled;
  no new Gemma model or GPU run. Full workspace sweep after CPU tuning.

### Native CPU matrix prefill

[AVX2/FMA/F16C tiles](../../../../crates/zerogravity-cpu/src/source/quantization/avx2.rs)
share each packed block across four positions for Q4_0, Q4_1, Q5_0,
Q5_1, Q8_0, Q4_K, Q5_K and Q6_K. Same kernel family for one column.
Use llama.cpp 1.1.1 GGML x86 products with the original reduction per
column, not a repacked matrix layout. Q4_0 still selects block vs
lane accumulation by the weight window's row count. Q8_0 signs the
activation like GGML unless a code is −128; use the full signed dot
then. Short tails, other formats and unsupported CPUs keep row dots.
Scale only after reduction. No expanded weights or higher scratch limit.

Same direct 131-token protocol as above, comparing **already batched**
row dots to four-column math, in both orders. Each file matched all
131 IDs, 248,320 final logit words and 42 state domains bit for bit.

| Original | Dots → tile (s) | Tile → dots (s) | Less prefill time |
|---|---:|---:|---:|
| Q4_K_M | 2.323 → 2.117 | 2.157 → 2.556 | 9–16% |
| Q8_0 | 3.508 → 2.432 | 2.589 → 3.526 | 27–31% |

Tried pairs to reduce AVX2 register pressure on K blocks; Q4_K_M
improved in only one order. Keep four. Short samples only; the matched
llama.cpp comparison above predates both changes.

Isolated formatting, strict Clippy and 40 focused tests passed:
CPU source and pool ownership, synthetic split scales with a four-input
tile plus tail, real 0.8B/2B prefill, trace, symbolic and rollback
controls. No GPU, real Qwen4 or new full-workspace claim.

## CPU matrix-vector decode

15 Dec, L5. Profiling the two original Qwen3.5 0.8B files found 187
projections per step, including 36 small 16×1,024 Q8_0 matrices.
With an instrumented provider after five inputs, projections averaged
24.65 of 40.68 ms on Q4_K_M and 32.66 of 47.82 ms on Q8_0 before
tuning. A Q4_K_M cycle sample also exposed scalar SiLU and FMA calls.

- [Shared packed dots](../../../../crates/zerogravity-cpu/src/source/quantization/avx2.rs):
  GGML x86 nearest-even Q8 byte packing, K-block scale shuffles, signed
  Q8_0 products with the −128 fallback above. Keep the original signed
  maximum, half scales, subgroup sums and reduction order. Packed matrices
  up to 32 KiB skip Rayon; larger ones split by weight bytes.
- [SiLU and softmax](../../../../crates/zerogravity-cpu/src/ops/source_f32.rs):
  eight independent lanes of the existing GGML polynomial. Release
  disassembly showed scalar calls with array mapping; the direct loop
  emits packed FMAs. Scalar extremes, padding and tail rules unchanged.
  Immediate Qwen3.5 forward validates state at publication, not twice;
  separately returned proposals still validate before return.

[Short direct protocol](#cpu-gguf-input-reuse), four threads, 16 one-token
forwards. Median ms, ReferenceV1 vs `7b7c53a3`, both orders. Earlier
experiments saw competing host load. These are combined changes, not
isolated kernel gains, endpoint timings or an updated 1K/2K comparison.

| Original | Before → after | After → before | Less time | llama.cpp |
|---|---:|---:|---:|---:|
| Q4_K_M | 40.116 → 29.793 | 30.648 → 37.469 | 18–26% | 20.009 |
| Q8_0 | 45.979 → 36.393 | 35.550 → 46.013 | 21–23% | 26.657 |

Per original and schedule, all 3,973,120 Rust logit words and 42 final
state domains matched before/after. Both schedules matched llama.cpp
on 32/32 top-1 and 24/24 generated IDs. ReferenceV1 matched 1/16 and
12/16 complete logit vectors; only diagnostic Log1p matched all 32.
No checkpoint arithmetic change or independent state comparison.

Isolated formatting, strict Clippy and 62 focused tests passed: 43 CPU
operator, source and pool controls, ten synthetic Qwen4 tests and nine
real Qwen3.5 GEMV, prefill, trace, replay and rollback controls.
No GPU, genuine Qwen4 or full-workspace qualification in this run.

## Tuned CPU comparison

15 Dec, L5, `64cb899d`. Same original files, prompt bytes and
[four-thread direct protocol](#cpu-foundation-sweep). ZeroGravity now
processes up to 32 positions per layer with four-input packed dots.
One sample per cell. **Earlier → tuned ZeroGravity (ReferenceV1) /
batched llama.cpp 1.1.1**. Not endpoint times. Decode is the mean
per subsequent call, including any stop decision. Output counts are
visible IDs, tuned / llama.cpp.

| Input IDs | Original | Prefill incl. first logits (s) | Decode (ms) | Output IDs |
|---:|---|---:|---:|---:|
| 1,029 | Q4_K_M | 35.67 → 12.29 / 3.00 | 64.0 → 44.4 / 22.7 | 128 / 128 |
| 1,029 | Q8_0 | 41.84 → 14.97 / 3.98 | 67.7 → 55.6 / 27.9 | 128 / 79 |
| 2,053 | Q4_K_M | 84.07 → 35.98 / 7.05 | 92.0 → 60.0 / 21.7 | 94 / 95 |
| 2,053 | Q8_0 | 105.36 → 40.75 / 8.65 | 83.6 → 73.6 / 29.2 | 128 / 128 |

- Prefill took 57–66% less time and decode 12–35% less than the
  earlier Rust samples. Different host load, not an interleaved A/B.
  Tuned prefill still took 3.76–5.11× as long as llama.cpp, decode
  1.96–2.76×. Prefill consumed 81–86% of Rust forward time at 2K.
- Identical prompt IDs across engines. Default greedy continuations
  differed in all four cells. First mismatch, mutual ranks and KL at
  that last shared history reproduced the earlier table (decisions
  1, 19, 76, 28; KL to six decimals). No exact complete logit vectors
  through divergence. No distribution comparison after it.
- At 1,029 IDs, **batched Rust with diagnostic Log1p** matched serial
  llama.cpp on 96 + 80 decisions including stops and all 43,704,320
  logit words. Prefill 12.57 / 16.49 s vs serial 13.92 / 25.36 s.
  Serial and batched llama.cpp still differed at 5 / 70. No new
  default, cross-engine state or general batch-invariance claim.
- The isolated extended release sweep passed the same 328 selected
  checks, including real replay and rollback, synthetic Qwen4, FP8
  and independent operator controls. A tokenizer-only retry on one
  CPU resolved a PyTorch clock assertion. Neither engine was pinned.
- After an interruption during CPU compilation, the complete isolated
  `scripts/check.sh` rerun passed all 13 phases. No new physical GPU
  or hosted CI qualification.

## CPU grouped attention

15 Dec, L5. Same [engineering prompts](#tuned-cpu-comparison), original
Qwen3.5 0.8B GGUFs and four CPU threads. ReferenceV1 vs `2b09ef42`,
fresh sessions after a separate five-token warmup. Seconds for one
prefill transaction through first logits; load, tokenization, snapshot
and serialization outside the timer. Two runs per build and cell.

| Input IDs | Original | Before → after | After → before | Less time |
|---:|---|---:|---:|---:|
| 1,029 | Q4_K_M | 14.664 → 9.948 | 10.047 → 13.653 | 26–32% |
| 1,029 | Q8_0 | 16.139 → 12.308 | 12.459 → 16.086 | 23–24% |
| 2,053 | Q4_K_M | 43.950 → 24.705 | 24.959 → 38.975 | 36–44% |
| 2,053 | Q8_0 | 44.814 → 28.793 | 29.492 → 43.707 | 33–36% |

- All prompt IDs, 248,320 final F32 logits and all 42 state domains
  (11,372,544 / 17,664,000 words) matched bitwise per cell in both
  orders. Combined change, not individual kernel timings. No new
  llama.cpp, decode, serving or GPU run; prior default divergence stands.
- Separate process-wide `cycles:u` samples: QK validation alone was
  8.83% on 1K Q8_0 and 20.15% on 2K Q4_K_M. The default path checked
  immutable keys three times and values twice. Local QK and PV now
  validate each input once and check outputs separately. External
  completions still check both. Finite checks use vectorizable folds.
- [Shared CPU attention](../../../../crates/zerogravity-cpu/src/ops/attention.rs)
  reuses blocks of 16 keys across grouped queries with one SIMD dispatch
  per QK region. PV processes up to 64 adjacent channels per slab
  (8 KiB of sums). Same Haswell dot tree, separate scale, ordered
  softmax, 32-lane PV reduction and caller padding. No KV transpose.
- Afterward on 2K Q4_K_M, packed K projections accounted for 54.11%
  of sampled cycles, PV 8.21%, GDN step 7.11% and QK dots 4.71%.
  CPU cycle shares across threads are not wall-time fractions.
- Isolated rustfmt, strict Clippy and 124 focused release tests passed,
  including scalar tails and signed zeros, synthetic Qwen4, real
  prefill chunking, provider fault rollback and replay. The last full
  workspace sweep predates this change.

## Packed CPU projections

15 Dec, L5. Same [prefill protocol](#cpu-grouped-attention) against
`434d5da5`. The first baseline preceded the experiments; the reverse
run paired each candidate with the original binary. Seconds to first
logits, not serving latency.

| Input IDs | Original | Before → after | After → before |
|---:|---|---:|---:|
| 1,029 | Q4_K_M | 9.921 → 9.829 | 10.443 → 10.411 |
| 1,029 | Q8_0 | 12.466 → 12.357 | 12.320 → 12.359 |
| 2,053 | Q4_K_M | 24.700 → 24.648 | 28.737 → 25.868 |
| 2,053 | Q8_0 | 30.136 → 29.090 | 31.203 → 36.454 |

- All prompt IDs, 248,320 final logits and 42 state domains matched
  bitwise. Differences at 1K were under 1%. Desktop load changed
  during the reverse 2K run. Q4_K_M regressed there; do not attribute
  the large Q8_0 difference to the kernel.
- Repeated just the 2K pairs after that load subsided, candidate first:
  Q4_K_M 23.797 vs 24.082 s, Q8_0 28.460 vs 29.675 s, again bitwise
  exact. Against the initial and repeated controls, Q8_0 took 3.5–4.1%
  less time. Q4_K_M was close (0.2–1.2% less). Keep the shared path
  for the Q8_0 gain; no general speedup claim.
- [Batch projection](../../../../crates/zerogravity-cpu/src/source/batch.rs)
  splits disjoint output rows among workers. Within a partition, reuse
  roughly 32 KiB of packed weights (8–128 rows, clipped to the window)
  across the prompt. Keep the full output stride, window-local Q4_0
  rule, ordered row dots for tails and post-dot scales. No weight cache.
- AVX2 activation preparation uses GGML's Q8_0 maximum reduction.
  For Q8_K, scan matching lanes in source order to recover the sign of
  the first maximum. Keep separate scale formulas, scalar casts when
  the inverse overflows and the signed-dot fallback for −128.
- Hoisting block bounds and finer prompt-side splits did not improve
  the 1K screen. Neither change was selected.
- Isolated rustfmt, strict Clippy and 47 focused release tests passed:
  CPU source and Rayon ownership, synthetic Qwen4 including two tiles
  plus a tail, and real 0.8B/2B projection, prefill, rollback and
  checkpoint controls. No fresh llama.cpp, decode timing, serving,
  GPU or full workspace run.

## CPU GDN heads

15 Dec, L5. Same [four-thread prefill](#cpu-grouped-attention)
against `e90331f0` on both original Qwen3.5 0.8B GGUFs. At
`c271ae43`, all four comparisons matched prompt IDs, 248,320 final
logits and all 42 state domains bitwise. The 1K scheduling variants
also matched. Competing builds changed load sharply. Seconds before
→ after: Q4_K_M 78.80 → 69.55 (1K), 36.80 → 28.57 (2K); Q8_0
63.63 → 13.42 (1K), **57.85 → 134.70 (2K)**. Treat the apparent
gains and the 2K regression as inconclusive.

- [CPU GDN](../../../../crates/zerogravity-cpu/src/ops/gdn.rs) borrows
  the private state exclusively. Validate all heads before the first
  write, not again inside each head. Keep finite checks on the proposed
  state and readout. Provider regions still require one Q/K pair per
  value head and complete, finite returns for both output and state.
- Preserve GGML's tiled Q/K order for Qwen4; the original HF path still
  expands adjacent heads before recurrence. Four-tap convolution uses
  fixed history and weight slices with vectorizable finite checks.
  Shared CPU RMS uses one output allocation and independent, ordered
  FP64 sums of rounded FP32 squares. No new state or admission.
- Keep `par_step` opt-in. Dispatching heads through Rayon on every token
  did not show a reliable advantage under competing builds. At 1K,
  serial vs parallel was 22.06 vs 47.38 s on Q4_K_M and 13.53 vs
  17.97 s on Q8_0. Load varied sharply; these are not isolated
  scheduling costs. The model paths then used serial head order; see
  the later [decode comparison](#cpu-decode-head-scheduling--21-dec).
- Isolated rustfmt, strict Clippy and 53 focused release tests passed:
  invalid last-head input, provider refusals and malformed completions,
  the 32,768-step FP64 oracle, synthetic Qwen4, original BF16 controls,
  real 0.8B/2B prefill, rollback, traces and checkpoints. No new decode
  timing, llama.cpp comparison, serving, GPU or workspace sweep here.

## Assembled CPU correctness

15 Dec, L5, `c271ae43`. Repeated the [four-thread comparison](#tuned-cpu-comparison)
after grouped attention, packed projections and checked GDN heads.
Both engines produced identical prompt IDs. **Default greedy parity
failed in all four cases.** Each reproduced the earlier first difference,
mutual ranks and [KL](#cpu-foundation-sweep) at the last shared history.
No complete logit vector matched through divergence. No comparison of
distributions after histories split.

| Input IDs | Original | Decision | llama.cpp → ReferenceV1 ID | Visible IDs (llama.cpp / Rust) |
|---:|---|---:|---:|---:|
| 1,029 | Q4_K_M | 1 | 760 → 332 | 128 / 128 |
| 1,029 | Q8_0 | 19 | 5028 → 15756 | 79 / 128 |
| 2,053 | Q4_K_M | 76 | 58901 → 1349 | 95 / 94 |
| 2,053 | Q8_0 | 28 | 13185 → 264 | 128 / 128 |

- At 1,029 IDs, ReferenceV1 also diverged from **serial** llama.cpp
  at 1 / 19. Changing only GDN softplus to Log1p matched serial on
  96 + 80 decisions including stops and all **43,704,320** logit words.
  That did **not** fix the batched comparison: llama.cpp itself changed
  winners at 5 (7077 → 421) / 70 (31265 → 23185) with batched prefill.
- Host load varied sharply (one-minute averages 6.7–28.5 at launch).
  Direct prefill seconds and mean subsequent ms, Rust / batched llama.cpp:
  Q4_K_M 10.43 / 4.80 and 39.2 / 25.1 at 1K; 52.53 / 30.49 and
  48.6 / 430.3 at 2K. Q8_0 11.94 / 4.63 and 48.5 / 30.1 at 1K;
  30.11 / 9.70 and 61.4 / 29.7 at 2K. No speedup inference.
- Isolated release controls: 330 passed (239 Qwen, three owned,
  27 original CPU, 18 real-model, 43 CPU operators and sources).
  Includes actual 0.8B/2B replay, checkpoint and rollback tests,
  the independent FP64 recurrence control and synthetic split Qwen4.
  All 13 isolated `scripts/check.sh` phases passed. No cross-engine
  state, physical device or endpoint qualification.

### Isolating batched prefill

One CPU thread, same 1,029 IDs, first six decisions. A diagnostic
llama.cpp callback recomputed attention probabilities × values (PV)
from the actual operands. On both originals, all 12,644,352 batched PV
words per run matched the Haswell eight-lane `llamafile_sgemm` tree;
over seven million differed from the 32-lane `ggml_vec_dot_f32` tree.
Substitute only the latter before downstream operations; leave decode
alone. Compare to Rust Log1p:

- Q8_0: exact complete logit vectors rose from 0/6 to 6/6. The first
  six IDs matched either way; this does not test decision 70.
- Q4_K_M: changing PV alone or disabling GGML's tiled K matmul alone
  still diverged at decision 5 (421 vs 7077), with 0/5 exact vectors
  through that point. Doing both recovered 6/6 vectors and IDs.
  GGML 1.1.1 `ggml-cpu/tiled/{tiled,tiled-kernel}.cpp` selects the
  tiled K path from eight input rows. It sums integer products within
  each 256-element block before applying the weight scales, minimum
  correction and activation factor. This is not the vector dot order.
- These interventions isolate arithmetic, **not** a parity pass.
  Validate the Rust path against **unmodified** batched llama.cpp.
  Select by logical microbatch, not a physical tile or test length.
  Preserve serial math, including single-token decode, and never
  import a ReferenceV1 checkpoint under a different schedule.

## GGML CPU default

15 Dec, L5. Same [four-thread direct protocol](#cpu-foundation-sweep),
original Unsloth Qwen3.5 0.8B files and prompt bytes. Fresh
`LoadedQwenModel::new_session()` vs unmodified llama.cpp 1.1.1 Haswell:
F32 KV, no flash attention or weight repacking, default tiled dispatch,
512-token microbatches. No callback, forced IDs or post-divergence
comparison. Exact prompt IDs, greedy decisions and every FP32 logit.

| Input IDs | Original | Exact vectors / decisions | Visible IDs | Stop |
|---:|---|---:|---:|---|
| 1,029 | Q4_K_M | 128/128 | 128 | length |
| 1,029 | Q8_0 | 80/80 | 79 | 248046 |
| 2,053 | Q4_K_M | 96/96 | 95 | 248046 |
| 2,053 | Q8_0 | 128/128 | 128 | length |

- **432/432 decisions, 107,274,240/107,274,240 logit words**.
  This supersedes the [four failures](#assembled-cpu-correctness)
  for these inputs only. No cross-engine state, serving, device,
  other-format, quality or performance parity claim.
- `GgufArithmetic::Ggml`: Log1p GDN. `GgmlBatch` selects eight FMA
  lanes for multi-row PV (32 for vector), and from eight rows,
  integer sums per 256 weights for Q4_K/Q5_K/Q6_K. Round weight
  scaling, fuse minimum correction where present, then FMA the
  activation scale in block order. Last-layer FFN follows the
  single output crop. Readout and single-token decode stay vector.
- Scheduler slices carry prompt offset and total through
  `prefill_prompt_chunk`. Physical slabs (at most 32 rows), four-input
  groups, single-row tails and traces retain the logical reduction.
  Independent submissions can differ, as in GGML.
- After scheduler integration (`7f606cd2`), repeated the four comparisons
  through the model API in 31-token slices crossing 512-token boundaries.
  Same exact result as whole prompts, not additional independent cases.
  A 36-token Q4_K_M prefix (31 + 5) also matched all 248,320 logits and
  stopped immediately at 248046. No subsequent decode on that prefix.
- `new_reference_session()` / `open_reference()` retain ReferenceV1
  vector math, external provider controls and checkpoint identity.
  The GGML default and explicit vector Log1p support local snapshots,
  not reference checkpoint I/O. No persisted state migration.
- Strict CPU/model Clippy and 332 selected release tests passed.
  Includes both real 0.8B/2B models: whole vs split and traced 33-token
  prompts, invalid suffix rollback and replay, provider fault handling,
  portable and committed checkpoint continuation and profile refusal.
- All 13 isolated `scripts/check.sh` phases passed on `7f606cd2`,
  including CPU product, serving and portable release. Local workspace
  checks only; no hosted CI or physical GPU qualification.

## CPU final FFN crop — 18 Dec

- Match GGML's final FFN output crop in untraced CPU prefill. Earlier
  state-only tiles skip that FFN; the terminal tile uses the original
  single-row projection. All attention, recurrent and convolution updates
  still run. Trace, ReferenceV1, decode and publication are unchanged.
- Isolated release replay on the existing 0.8B and 2B files: full logits,
  all state domains and next decode matched the traced path. Existing
  whole/sliced, invalid-ID, stale and rewind checks passed.
- L5, cached Unsloth 0.8B Q4_K_M, four threads, natural raw engineering
  excerpts, eight greedy decisions, 31-token Rust slices. Prefill seconds,
  `16cc98dd` → crop in each run order: **8.034 → 8.021 / 8.067 → 8.098**
  at 989 IDs; **21.945 → 21.556 / 21.698 → 21.494** at 2,047 IDs.
  Top ranks, chosen IDs, state fingerprints and output bytes matched
  across Rust runs. Neutral near 1K; 0.9–1.8% less prefill time near 2K.
- Same-file llama.cpp 1.1.1 CPU: **5.016 / 11.017 s**, same prompt counts
  and output text, F32 KV, no flash/repack, 512-token microbatches. One
  external run per length; internal timing, not endpoint TTFT. No matching
  L5 vLLM GGUF route. No numerical parity claim beyond checked controls.
- All 13 private-network `scripts/check.sh` phases passed on L5.
  GPU checks were compile-only.

## CPU recurrent state passes — 18 Dec

- L5, cached Unsloth Qwen3.5 0.8B Q4_K_M, same raw excerpts as the
  [final FFN crop](#cpu-final-ffn-crop--18-dec), pinned to four physical
  cores. Rust used 31-ID slices; llama.cpp 1.1.1 used logical microbatches
  of 512, F32 KV, no flash attention or persistent weight repack.
- At 2,047 IDs, process-wide `cycles:u` samples for `b5be66be`:
  K-block projections **55.5%** (45.0% tiled, 10.5% row dots), PV 9.7%,
  GDN step 7.4%, QK 4.6%, GDN input validation 2.6%. Projections used
  four workers; attention and recurrence ran on the caller. These are
  shares of sampled cycles, not wall time.
- The profiled installed llama.cpp CLI took 8.67 s vs Rust 21.92 s and
  returned the same eight-decision text. OpenBLAS SGEMM dominated that
  CLI profile. Loading only the same Haswell DSO was faster still:
  **6.31 s**, all **248,320** terminal logits exact to Rust. The two
  integer tiled K kernels accounted for 53.5% of its samples. Inspect
  GGML's transient 16×16 microtiles and head-major GDN scheduling, not
  OpenBLAS or persistent repacking, for a source-exact follow-up.
- Shared CPU AVX2/FMA recurrence consumes each rounded update directly
  in its original four-register dot, reducing four column traversals to
  two on multiples of 32. State validation, portable and scalar-tail
  paths, scheduling and ownership are unchanged.
- At 2,047 IDs, the before/after payloads matched all 496,640 logits and
  all 42 domains at both the terminal prefill and next decode frontiers.
  Restoring the pre-terminal root and replaying both steps reproduced
  the same bits. Existing release GDN and real 0.8B/2B chunking, trace,
  rollback and symbolic-plan checks passed.
- Paired prefill seconds, baseline → fused in both run orders:
  **7.989 → 7.451 / 7.987 → 7.595** at 989 IDs (5–7% lower;
  capacity 1,152 after a host-fit refusal at 2,176). At 2,047 IDs
  (capacity 2,176), **26.488 → 24.281 / 25.183 → 27.014** under
  varying desktop load. Quieter profiled repeat, fused first:
  **21.780 → 21.280 s**, and GDN step share **7.48% → 5.24%**.
  Rust audits and eight-decision output bytes matched in both orders.
  Installed BLAS CLI took 3.97 / 10.76 s in the paired runs, with the
  same text. Internal prefill timings, not end-to-end TTFT; no general
  2K gain or cross-engine state equivalence claim.
- All 13 `scripts/check.sh` phases passed under `native-gpu.py
  --require-private-network` on L5. No physical GPU execution.

## CPU eight-column K prefill — 18 Dec

- Ported the GGML AVX2 Q4_K/Q5_K/Q6_K eight-column contraction and
  vector epilogue over original blocks, reusing the shared weight decode.
  The screened selector kept bounded 32-row projection tiles, four-column
  and row tails, and logical batch arithmetic. No persistent weight repack.
- At 2,047 IDs, the selector matched `81df3c3e` on all 496,640 logit words
  and all 42 state domains at terminal prefill and first decode. Both
  restored/replayed the decode exactly. Eight-decision audits and delivered
  text matched in both orders at 989 and 2,047 IDs. The portable contraction
  check covers distinct Q4_K, Q5_K and Q6_K columns.
- L5, four physical cores, cached 0.8B Q4_K_M, existing excerpts and
  128-ID publication slices. Paired internal prefill seconds, baseline →
  candidate: **7.426 → 7.228 / 7.149 → 7.913** at 989 IDs;
  **22.265 → 21.755 / 23.086 → 25.413** at 2,047 IDs. A Standard
  counter pair was **26.184 → 26.974 s**: process-wide user instructions
  fell **403.59 → 354.82 billion** (12.1%), but user cycles were flat
  (**156.24 → 156.36 billion**). Earlier same-file controls remain faster:
  6.31 s Haswell-only, 8.67 s in the profiled installed OpenBLAS CLI run.
- Retain the reusable exact kernel; do not select it from production.
  Fewer instructions did not buy a repeatable wall-time or cycle gain.
  Profile execution/loads before adding scratch; if justified, try
  GGML's slab-local contiguous activation metadata in the bounded tile.
- Final tree: real 0.8B/2B prefill, replay and plan checks and all 13
  isolated `scripts/check.sh` phases passed. No physical GPU run.

## CPU affine K slab metadata — 18 Dec

- The symbolized Standard profile attributed 51.3% of sampled user cycles
  to packed K tiles. The affine kernel now collects eight scales and paired
  subgroup sums per slab. A vector `madd` computes each column's integer
  offset without per-output gathers or horizontal sums. Only metadata is
  staged (at most 56 KiB per projection tile); original weight and Q8_K
  code bytes, FP32 block order and logical GGML batch rules stay unchanged.
- L5, four physical cores, same cached Q4_K_M, excerpts and 128-ID slices.
  Opposed-order prefill seconds vs `b58bf382`: **7.396 → 6.796 /
  7.331 → 6.686** at 989 IDs; **19.761 → 18.946 / 22.205 → 19.028**
  at 2,047. Process-wide user cycles fell 10–16% at Standard;
  instructions fell 16.1% despite higher reported L1D misses. This does not
  close the Haswell-only gap. All four paired eight-decision audits and
  delivered text matched exactly. At 2,047 IDs, 496,640 full logit words
  and all 42 domains matched at terminal prefill and after first decode;
  restore/replay reproduced the decode logit and state bits.
- Q4_K/Q5_K use the staged eight-column path where the logical arithmetic
  is tiled. Q6_K, four-column and single-row fallbacks are unchanged. No
  product route, scratch tile size or persistent repack change.
- Real 0.8B/2B prefill/replay and symbolic-plan checks and all 13 isolated
  `scripts/check.sh` phases passed, including the Qwen4 expert-tail test.
  No physical GPU run.

## CPU paired affine K bands — 19 Dec

- Unpack each Q4_K/Q5_K weight block once for two eight-column AVX2
  bands. Reuse the existing affine correction and per-column FP32 FMA
  order; no persistent repack or state/layout change. Keep the exact
  primitive without a production selector: throughput did not repeat.
- L5, cached Unsloth Qwen3.5 0.8B Q4_K_M, four cores and Rayon threads,
  128-ID publication slices, same raw engineering IDs. Two opposite-order
  A/Bs against `ab639623`: **14.44 → 12.94 / 18.41 → 24.35 s** at 1,024 IDs;
  **33.47 → 31.44 / 41.94 → 52.11 s** at 2,053. Process-wide user
  instructions fell 5.2–5.3%, but cycles were flat/+11% on the busy host.
  All runs stayed below the 165 s cap. The Rust arms matched every
  terminal and first-decode logit and all 42 post-decode state domains.
  The final tree with the selector removed repeated the exact 2,053-ID
  replay against the original control.
- Same-file llama.cpp 1.1.1 Haswell-only (no BLAS, repack or flash,
  F32 KV and 512-ID microbatches): **6.57 / 13.24 s**, all 248,320 terminal
  logits exact at each context. These are raw-prefill times, not serving
  TTFT or an internal state comparison with llama.cpp.

## CPU cache-blocked affine K — 19 Dec

- Compare the signed row-streaming control (`77f49215`) with two
  AVX2 Q4_K/Q5_K schedules: K slabs within 16 output rows, then the
  same schedule interleaving four activation bytes per token lane.
  Interleaving removes the horizontal integer reduction. Q4_K sums
  16 products per signed i16 lane; Q5_K widens after eight. Reuse the
  affine FP32 epilogue and source K-block order. No weight expansion;
  the interleaved codes use at most 8 KiB of per-worker slab scratch.
- L5, cached Unsloth Qwen3.5 0.8B Q4_K_M, the same four physical cores,
  four Rayon threads, 128-ID publication slices and raw 1,024/2,053-ID
  engineering prefixes. All compared Rust arms preserve terminal and
  first-decode logits and all 42 post-decode state domains bit-for-bit.
  Haswell-only llama.cpp 1.1.1 used F32 KV, 512-ID microbatches, no
  BLAS/repack/flash; **8.221 / 17.524 s** with all 248,320 terminal
  logits exact at each context. Internal prefill only, not service TTFT.

| Layout and order | 1,024 IDs, control → variant (s) | 2,053 IDs, control → variant (s) | User instructions | User cycles | L1D load misses |
|---|---:|---:|---:|---:|---:|
| Slabs, control first | 17.273 → 14.947 | 40.295 → 47.710 | −7.0% | +3.6% | −1.2% |
| Interleaved, variant first | 20.542 → 17.889 | 56.281 → 38.968 | −5.9% | +0.4% | −1.2% |
| Interleaved, control first | 23.623 → 23.628 | 48.460 → 51.595 | −6.1% | +8.3% | −3.1% |
| Slabs, after both arms of previous pair | 23.623 → 20.984 | 48.460 → 21.787 | −6.8% | −14.8% | −15.6% |
| Slabs, quieter A/B/A: variant before control | 7.692 → 7.500 | 19.444 → 17.280 | −6.9% | −3.4% | −6.8% |
| Slabs, quieter A/B/A: variant after control | 7.692 → 7.438 | 19.444 → 19.725 | −6.9% | +1.1% | −0.5% |

Counters cover the entire two-context Rust process; the wall columns
exclude model setup, first decode and the state comparison. The large
busy-host gain coincided with falling host load; the quieter bracket did
not reproduce the Standard gain. Keep both reusable layouts without a
production selector. After correcting a development-shell libc mismatch,
Haswell repeated both exact vectors in **5.758 / 12.314 s** in the
quieter window. Performance parity remains open.

Final tree: 147 CPU tests (12 ignored), seven synthetic Qwen4 tests,
strict CPU/model-library Clippy and `scripts/check.sh --phase source`
passed under private-network isolation. No full gate or GPU run.

## CPU immutable key pages — 22 Dec

**Diagnostic only.** L5, cached Unsloth Qwen3.5 0.8B Q4_K_M.
[Same inputs, four physical cores, clocks and 165 s limit](#cpu-qk-final-line-hint--22-dec).
A = rows, B = pages. Scratch experiments against `7b161eb1`.
No production change.

- GGML `llama-kv-cache.cpp` views K with a token stride of one
  concatenated KV row. vLLM CPU `35e920d` (`cpu_attn_vec.hpp`)
  transposes keys within blocks. B keeps token order, both QK
  planes, paired dots, eight-key lookahead and the final T0.
- In [host prefill](../../../../crates/zerogravity-model-qwen35/src/host_math.rs),
  append and validate in source order. Before reading a tiled
  batch, group **only that new suffix** into pages of ≤32 keys
  (≤64 KiB here). Also group the final layer's state-only
  prefix before its optional terminal query. Never join across
  batches. Leave singletons, feedback appends and V ungrouped.
- Prototype [row owner](../../../../crates/zerogravity-core/src/accelerator.rs):
  replace each slab handle with an immutable `Arc<[f32]>` and
  a `Range<usize>`. Concatenate a group into a temporary vector,
  convert it to one Arc and replace each new row with its range.
  Same exact-prefix pointer check. Clones and selections share
  the backing but own distinct row lists. No decode-time repack.

**Live comparison.** Separate instrumented build mirrors the
original K allocations on append. Both views use the same wider
handles. Rotate the first call by step and layer; compare every
dot and score bit. First = mean of 192 first visits per arm ×
six layers, ms/token. Wins over 32 balanced two-step blocks.
For whole calls restore prefill four times, alternating ABBA and
BAAB in blocks of four. No layer timing or replay inside a call.
Quiet pairs: both adjacent forwards have ≤2 ms summed runnable
delay each. CPU includes spinning. Δ = paged − original, ms.

| IDs | First wall A / B | First CPU A / B | First wins wall / CPU | Call wall wins | Quiet wins wall / CPU | Quiet median Δ wall / CPU |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.793 / 0.654 | 3.059 / 2.503 | 32/32 / 32/32 | 76/128 | 70/117 / 77/117 | −0.044 / −0.160 |
| 2,053 | 1.431 / 1.099 | 5.302 / 4.089 | 32/32 / 32/32 | 94/128 | 83/109 / 89/109 | −0.208 / −0.839 |
| 8,192 | 5.091 / 3.909 | 19.554 / 14.744 | 32/32 / 32/32 | 100/128 | 62/72 / 63/72 | −1.207 / −4.413 |
| 16,389 | 10.310 / 7.880 | 39.314 / 29.696 | 32/32 / 32/32 | 113/128 | 88/93 / 89/93 | −2.327 / −9.430 |

- Pages won all 128 balanced first-visit blocks on wall and CPU.
  First-visit wall fell 18% at 1K and 23–24% at 2K through Long.
  Counting each layer separately, pages won 191/192 wall pairs
  at 8K and 192/192 at Long.
  Quiet whole-call medians improved with either side going first.
  Quiet means fell 1.642 / 2.364 ms at 8K / Long. Pairing the
  same positions across passes instead gave 51/73 and 79/88
  quiet wall wins, median −1.861 / −2.269 ms. Same calls.
- This isolates K placement. Both paths pay for the wider views,
  and the mirror keeps original rows alive. Use the unmirrored
  runs below for the actual prefill and end-to-end trade-offs.

**Construction and storage.** Seal = a new suffix of ≥2 keys.
Time inside the instrumented packer excludes mirror maintenance
and freeing the mirrored originals. The separate B release below
includes temporary copies and drops during prefill. Count K
blocks including singletons across six layers. +64 includes
384 new singleton keys. Value payload stays separate.

| IDs | Seals | Build ms | Prefill K blocks | Extra MiB prefill / +64 | KV MiB +64 A / B | Sparse K KiB B |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 168 | 1.81 | 193 | 0.097 / 0.284 | 26.074 / 26.358 | 1498 |
| 2,053 | 337 | 3.75 | 411 | 0.568 / 0.568 | 50.755 / 51.323 | 1188 |
| 8,192 | 1384 | 16.00 | 1577 | 0.774 / 2.274 | 198.012 / 200.286 | 1418 |
| 16,389 | 3904 | 34.72 | 4314 | 4.565 / 4.565 | 394.630 / 399.195 | 1148 |

- Single-root estimates, not RSS. Count FP32 K/V payload, 16 B
  per distinct Arc header and 16 / 32 B per reserved row slot
  at the diagnostic capacities. Exclude allocator rounding, list
  descriptors, mirrors, snapshots and temporary scratch. Both
  K and V handles grew even though only K was paged. At 1K
  and 8K the next append doubled slot capacity. For the two
  snapshots held during Long (+0 and +1), the live handles
  alone add another 6.00 MiB vs A (12 lists × 32,779 slots
  × 16 B extra), even with all payloads shared.
- At +64 select last, 0, 1, 31, 32, last prompt, first feedback,
  midpoint, 0 per layer, in that order. Nine views of eight
  distinct keys. A pins 96 KiB across layers. B pins whole
  pages (last column), not just the logical 108 KiB. Every
  selected dot and score matched its dense position. Foreign
  and unselected owners were refused.

**Release.** A = Cargo release at `7b161eb1`. B = uninstrumented
scratch build of core, artifacts, CPU and Qwen3.5 with the
same dependencies, features, thin LTO and one codegen unit.
H = llama.cpp 1.1.1 Haswell-only, F32 KV, no BLAS, repacking
or flash. No overlapping timings or builds of ours.
F = A → B → H, R = H → B → A; raw prompts together,
then formatted Long. Each cell A / B / H. Decode = mean of
64 greedy forwards. Delay = summed runnable thread-seconds
during feedback, not additive wall time. Total = prefill
through terminal logits + forwards, excluding token choice.
Direct CPU, not serving.

| IDs | Order | Prefill s | Decode ms | CPU ms/forward | Delay s | Total s |
|---:|:---:|---:|---:|---:|---:|---:|
| 1,024 | F | 2.313 / 2.486 / 4.007 | 23.426 / 23.190 / 23.006 | 78.683 / 78.785 / 91.819 | 0.618 / 0.532 / 0.001 | 3.812 / 3.971 / 5.479 |
| 1,024 | R | 2.496 / 2.863 / 3.916 | 21.133 / 27.193 / 22.590 | 78.293 / 92.243 / 90.512 | 0.042 / 0.565 / 0.001 | 3.848 / 4.603 / 5.362 |
| 2,053 | F | 5.830 / 6.089 / 8.547 | 29.971 / 27.678 / 25.438 | 86.945 / 82.830 / 101.982 | 1.670 / 1.350 / 0.001 | 7.748 / 7.860 / 10.175 |
| 2,053 | R | 5.312 / 5.371 / 7.605 | 27.272 / 25.146 / 25.568 | 95.931 / 88.323 / 102.068 | 0.303 / 0.242 / 0.001 | 7.058 / 6.981 / 9.242 |
| 8,192 | F | 25.922 / 33.117 / 38.153 | 30.043 / 36.267 / 30.559 | 111.134 / 126.830 / 122.571 | 0.109 / 0.544 / 0.001 | 27.845 / 35.438 / 40.108 |
| 8,192 | R | 28.572 / 27.547 / 38.844 | 30.120 / 29.179 / 33.941 | 109.907 / 107.508 / 135.608 | 0.199 / 0.120 / 0.001 | 30.499 / 29.415 / 41.017 |
| 16,389 | F | 74.041 / 72.146 / 93.963 | 39.894 / 38.414 / 36.560 | 149.176 / 141.357 / 145.917 | 0.059 / 0.148 / 0.001 | 76.594 / 74.604 / 96.303 |
| 16,389 | R | 74.526 / 73.575 / 94.503 | 43.975 / 39.111 / 38.696 | 155.930 / 143.722 / 154.943 | 0.558 / 0.132 / 0.001 | 77.340 / 76.078 / 96.980 |

- Across the raw prompts B won 4/6 decode means but only 2/6
  medians. Less feedback delay coincided with each mean win
  for either arm. At 1K B lost both total spans. At 2K it
  saved 2.29 / 2.13 ms per forward but lost both prefills.
  Forward 2K median rose 26.84 → 27.40 ms.
- At 8K, B lost the forward span by 7.59 s. Prefill delay A / B
  was 1.64 / 17.06 thread-s. B also used 11.50 s more CPU in
  prefill, so delay alone doesn't explain the loss. Other host
  work was active. In reverse at closer prefill delay (2.55 /
  2.39), B saved 1.03 s in prefill and 0.94 ms per forward.
  H's 8K decode also shifted 30.56 → 33.94 ms between orders.
- Long forward: B saved 1.895 s in prefill and 1.480 ms per
  forward (7.82 ms CPU) despite more runnable delay in both.
  Prefill delay A / B was 2.61 / 5.10 thread-s.
  In reverse B saved 0.951 s in prefill (delay 3.76 / 4.85)
  and 4.864 ms per forward (12.21 ms CPU). A had 0.426 s
  more feedback delay in reverse. Don't attribute the entire
  gap to pages. Across all lengths B beat A on 6/8 decode
  means, 4/8 medians and 4/8 total spans.
- Against H, B won all eight prefills and total spans but only
  2/8 decode means (reverse 2K and 8K). On Long, B used less
  CPU per forward in both orders, but averaged 3.68 CPU seconds
  per wall second vs H's ~4.00. H still won by 1.85 / 0.42 ms.
  Counting-only perf reported no throttling.

**Exactness.** Each of 24 release comparisons matched the live
reference bit for bit: all 64 greedy IDs and 65 × 248,320 FP32
logits. All 42 Rust domains matched after prefill, +1 and +64.
All 1,024 interleaved forwards matched on IDs and logits; +1
and +64 state matched on every pass.

- B cancelled in slices 1 / 1 / 63 / 127 (zero-based), keeping
  position, root, fingerprint and every domain unchanged. With
  cancellation requested around 30 ms, the interrupted calls
  took 33.96 / 31.63 / 32.36 / 30.66 ms including thread join,
  not isolated rollback timings. Restore invalidated pending
  proposals. Retry matched the full trajectories and domains.
- A 47-token prefill and one append also passed snapshot isolation,
  independent proposal, 1 GiB logical admission and position-overflow
  refusal, restore and exact retry. The masked-lane fixture with
  32 + 13 backing rows passed sparse vector and matrix PV after
  dropping the parent: retained vs raw outputs and both endpoint
  bit patterns. No production V packing.
- No workspace, provider or device qualification of the prototype.

**Decision.** Keep page locality as an integration target, not
the experimental representation. No decode-time history copy.

- B changed the default row types of both attention regions.
  That widens V metadata without packing V, changes provider
  inputs and invalidates assumptions outside the CPU build.
  [Qwen4 scratch](../../../../crates/zerogravity-model-qwen35/src/qwen4/forward/attention.rs)
  and [state](../../../../crates/zerogravity-model-qwen35/src/qwen4/state.rs)
  explicitly price Arc-sized handles. Don't enable this globally.
- Next: a compact, key-only owner in the shared retained path.
  Keep the raw/provider contract, including attaching a kernel
  **after** prefill and restoring snapshots. Keep exact prefix
  identity, finite admission and wire order. Account for list
  growth, snapshots, page scratch and sparse retention. Don't
  expose arbitrary regrouping of published rows. Unlike
  [`PagedBlockTable::fork_for_append`](../../../../crates/zerogravity-core/src/paged_state.rs),
  appending a token must not copy a committed partial page.
  Recheck release costs and real transaction/checkpoint paths.

## CPU QK final-line hint — 22 Dec

L5, cached Unsloth Qwen3.5 0.8B Q4_K_M, [same four physical
cores, prompts and boundaries](#cpu-qk-lookahead--22-dec).
A = `b3e26dab`. In [attention.rs](../../../../crates/zerogravity-cpu/src/ops/attention.rs),
B adds one T0 hint at the last FP32 word of
the upcoming span after the existing 64-byte strides. Both
look eight keys ahead. The last hint duplicates a line only
when the span starts on a cache line. No change to PV, key
storage or dots. The release `qk_avx2` gained one `prefetcht0`
per loop copy. GGML’s F32 dot and vLLM CPU `35e920d`’s
column-major keys don't implement this scattered-row schedule.

**Live QK.** Alternate first visit by step and layer. Compare
every dot and scaled score bit before returning the first result.
First = mean of 192 first visits per arm × six layers, ms/token.
Count B wins over 32 balanced two-step blocks.

**Interleaved calls.** Restore the prefill snapshot four times.
Alternate ABBA and BAAB, balancing orders at each position.
No in-call replay or layer clocks. Compare adjacent forwards
(128 pairs). Quiet = ≤2 ms summed runnable delay per call on
both sides. CPU includes spinning. Δ = B − A, ms.

| IDs | First wall A / B | First CPU A / B | First wins wall / CPU | Call wall wins | Quiet wins wall / CPU | Quiet median Δ wall / CPU |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.898 / 0.867 | 3.361 / 3.258 | 28/32 / 26/32 | 68/128 | 42/86 / 40/86 | +0.018 / +0.166 |
| 2,053 | 1.439 / 1.419 | 5.508 / 5.411 | 20/32 / 23/32 | 62/128 | 48/96 / 55/96 | +0.003 / −0.094 |
| 8,192 | 6.321 / 6.258 | 21.465 / 21.213 | 20/32 / 20/32 | 72/128 | 44/72 / 44/72 | −0.129 / −0.426 |
| 16,389 | 12.125 / 11.925 | 42.388 / 41.467 | 19/32 / 23/32 | 67/128 | 32/54 / 32/54 | −0.079 / −0.454 |

- First visits improved at every length. Quiet whole calls
  nearly split at 1K and 2K. At 8K and Long the median wall
  and CPU gains held with either arm going first. Quiet mean
  wall moved −0.070 / +0.080 ms, so Long was mixed.
- Pairing the same steps across consecutive passes instead
  gave quiet wall wins of 34/58 and 28/48, median −0.223 and
  −0.217 ms at 8K and Long. Without the delay filter, Long
  split 63/128 (median +0.087 ms). Same calls, not a rerun.

**Layout control.** [Same six-layer replay](#cpu-qk-lookahead--22-dec)
on the last feedback query. Alternate A/B order, rotate all six
layout orders twice after warmup. Wall medians and wins over 12
sweeps. Time only `qk_rows`; compare every dot. Slabs: 75% started
off a cache line. Dense+0 and +16 are byte offsets modulo 64.

| Keys | Slabs ms A / B | B wins | Dense+0 ms A / B | B wins | Dense+16 ms A / B | B wins |
|---:|---:|---:|---:|---:|---:|---:|
| 8,256 | 5.166 / 4.976 | 8 | 3.457 / 3.498 | 3 | 3.450 / 3.295 | 11 |
| 16,453 | 11.490 / 11.232 | 6 | 7.949 / 8.148 | 5 | 7.897 / 7.639 | 9 |

- B won 12/12 and 5/12 on slab CPU. Both dense controls
  beat slabs on wall and CPU in every sweep, with either loop.
  Building the two copies took 115 / 243 ms. Don't copy history
  on the hot path.

**Release.** H = Haswell-only llama.cpp 1.1.1, F32 KV, no BLAS,
repacking or flash. F = A → B → H, R = H → B → A. No overlapping
timings or builds of ours. Each cell A / B / H. Decode = mean
over 64 greedy forwards, delay = summed runnable thread-seconds
over feedback. Total = prefill + forwards, not serving.

| IDs | Order | Prefill s | Decode ms | CPU ms/forward | Delay s | Total s |
|---:|:---:|---:|---:|---:|---:|---:|
| 1,024 | F | 2.335 / 3.246 / 3.164 | 21.530 / 27.182 / 19.712 | 78.568 / 89.490 / 79.009 | 0.122 / 0.770 / 0.001 | 3.713 / 4.985 / 4.425 |
| 1,024 | R | 3.148 / 4.065 / 3.464 | 23.906 / 31.031 / 24.406 | 84.244 / 97.945 / 97.664 | 0.314 / 1.153 / 0.001 | 4.678 / 6.051 / 5.026 |
| 2,053 | F | 4.921 / 5.057 / 7.194 | 22.910 / 24.945 / 21.553 | 81.685 / 83.207 / 86.174 | 0.240 / 0.616 / 0.000 | 6.387 / 6.653 / 8.573 |
| 2,053 | R | 7.313 / 7.099 / 7.689 | 28.564 / 33.335 / 25.750 | 93.234 / 103.039 / 103.048 | 0.868 / 1.374 / 0.001 | 9.141 / 9.232 / 9.337 |
| 8,192 | F | 26.289 / 30.034 / 35.850 | 41.929 / 38.029 / 29.238 | 135.021 / 129.775 / 116.941 | 1.285 / 0.743 / 0.001 | 28.972 / 32.468 / 37.722 |
| 8,192 | R | 37.147 / 37.378 / 46.983 | 38.799 / 40.553 / 41.047 | 133.964 / 129.546 / 164.304 | 0.626 / 1.351 / 0.003 | 39.630 / 39.974 / 49.610 |
| 16,389 | F | 79.193 / 75.982 / 93.783 | 40.863 / 46.773 / 36.870 | 152.013 / 167.550 / 147.339 | 0.084 / 0.386 / 0.001 | 81.808 / 78.975 / 96.143 |
| 16,389 | R | 74.075 / 76.387 / 93.763 | 41.556 / 40.051 / 38.912 | 154.029 / 149.240 / 155.578 | 0.115 / 0.099 / 0.001 | 76.734 / 78.950 / 96.253 |

- At 1K and 2K, B lost all four release decode comparisons
  on wall and CPU. B had 0.38–0.84 more thread-seconds of
  runnable delay in each. At 8K, B saved 5.25 / 4.42 CPU ms
  per call, but wall split (−3.90 / +1.75 ms). The side with
  less delay won in all six cases.
- Unrelated compilers and browsers were active during the raw
  runs. H's 8K prefill rose 35.85 → 46.98 s; its decode CPU
  rose 116.94 → 164.30 ms with little queueing. Don't subtract
  thread delay from wall time or credit this hint for prefill
  swings: [very few prefill dots](#cpu-qk-lookahead--22-dec)
  use the one-reader loop.
- Long forward: B decoded 5.91 ms slower and used 15.54 ms
  more CPU. Feedback delay rose 0.084 → 0.386 thread-s. At
  closer delay in reverse, B saved 1.505 ms wall and 4.79 ms
  CPU. B won prefill forward but lost in reverse. Prefill
  delay A / B was 13.39 / 5.11 s then 3.53 / 6.70 s.
- Against A, B won 2/8 decode means and 1/8 total spans. The
  lower-delay arm won every A/B mean wall comparison. Against H,
  B won 6/8 prefills and totals but only 8K reverse on decode.
  A beat H on all prefills and totals and 2/8 decodes.
  Counting-only perf reported no throttling.

**Short recheck.** Same binaries, 1K then 2K each, A → B → B → A.
B lost both first comparisons and won both reverse. Again the
lower-delay arm won on wall and CPU. The 1K reverse A had
1.98 thread-s delay and 50.76 ms p95. No stable short gain.

| IDs | Mean decode ms in run order | CPU ms | Delay s |
|---:|---:|---:|---:|
| 1,024 | 20.87 / 22.06 / 21.95 / 31.04 | 77.29 / 78.99 / 78.93 / 84.63 | 0.033 / 0.215 / 0.193 / 1.979 |
| 2,053 | 22.25 / 22.81 / 23.97 / 27.11 | 82.13 / 82.63 / 83.92 / 87.75 | 0.034 / 0.150 / 0.374 / 0.868 |

**Keep B** for the small first-visit gains and the lower
interleaved medians at 8K and Long, not for the much larger
release swings. No general decode or prefill speedup established.
Next measure whether page-local keys built once during batched
prefill can recover the dense advantage including construction.

**Exactness.** All release orders, short repeats and interleaved
calls matched on all 64 feedback IDs and every bit of 65 × 248,320
FP32 logits per prompt. All 42 Rust domains matched at prefill,
+1 and +64. B cancelled inside prefill slices 1 / 1 / 63 / 127
(zero-based). Position, root, fingerprint and every domain
held. After restore, stale commits failed. Retrying through
+64 matched uninterrupted A. No timing claim for recovery.

Under private-network isolation: strict scoped Clippy and 16
release core/CPU attention tests passed (two ignored). The
CPU-only unit build warned about unused `BatchInputs::row_count`.
Eight cached 0.8B/2B real-model tests passed, including chunking,
replay, trace and QK, softmax, PV and RoPE/KV rollback. CPU only.
All 13 isolated `scripts/check.sh` phases passed on `7b161eb1`,
including a warm `cpu` retry after the 165 s cap. GPU feature
boundaries only; no device run.

## CPU QK lookahead — 22 Dec

L5, cached Unsloth Qwen3.5 0.8B Q4_K_M, [same four cores,
prompts and timing boundaries](#cpu-silu-and-long-recheck--22-dec).
No overlapping builds or runs of ours during timing.
A = `b3ebe69c` (four keys ahead), B = eight. Only the one-reader loop
in [attention.rs](../../../../crates/zerogravity-cpu/src/ops/attention.rs)
differs. Same T0 hint per 64 bytes. H = Haswell-only llama.cpp
1.1.1, F32 KV, no BLAS, repack or flash.

**Release.** F = A → B → H, R = H → B → A, first the three raw
prompts together, then formatted Long. Each cell A / B / H.
Prefill through terminal logits. Decode = 64 greedy forwards
without token selection. Total = prefill + sum of forwards,
not serving. Delay is summed runnable thread time during feedback,
not additive wall time.

| IDs | Order | Prefill s | Decode ms | CPU ms/forward | Delay s | Total s |
|---:|:---:|---:|---:|---:|---:|---:|
| 1,024 | F | 2.284 / 2.419 / 2.953 | 21.015 / 21.067 / 19.752 | 77.571 / 77.709 / 79.146 | 0.046 / 0.067 / 0.000 | 3.629 / 3.768 / 4.217 |
| 1,024 | R | 2.329 / 2.706 / 3.356 | 21.187 / 23.730 / 20.835 | 78.432 / 81.320 / 83.129 | 0.050 / 0.486 / 0.001 | 3.685 / 4.224 / 4.689 |
| 2,053 | F | 4.696 / 4.778 / 6.125 | 22.228 / 22.382 / 20.548 | 82.232 / 82.882 / 82.235 | 0.031 / 0.039 / 0.001 | 6.119 / 6.211 / 7.440 |
| 2,053 | R | 4.748 / 5.086 / 7.268 | 23.225 / 24.552 / 21.904 | 83.565 / 87.432 / 87.859 | 0.196 / 0.253 / 0.001 | 6.234 / 6.657 / 8.670 |
| 8,192 | F | 25.140 / 25.321 / 31.801 | 31.058 / 29.773 / 27.134 | 111.975 / 110.970 / 108.552 | 0.276 / 0.058 / 0.001 | 27.128 / 27.226 / 33.538 |
| 8,192 | R | 26.755 / 25.351 / 36.469 | 40.898 / 30.257 / 29.326 | 125.414 / 112.603 / 117.261 | 1.748 / 0.045 / 0.001 | 29.372 / 27.288 / 38.345 |
| 16,389 | F | 88.086 / 104.738 / 97.327 | 51.915 / 41.608 / 43.413 | 181.476 / 154.693 / 173.488 | 0.689 / 0.101 / 0.001 | 91.409 / 107.401 / 100.105 |
| 16,389 | R | 80.169 / 78.875 / 111.602 | 46.364 / 44.823 / 41.975 | 165.657 / 161.733 / 168.111 | 0.432 / 0.375 / 0.001 | 83.137 / 81.744 / 114.288 |

- At 1K/2K, B lost all four mean wall and CPU comparisons.
  Forward median wall improved by 0.06 / 0.05 ms. Reverse
  1K feedback accumulated 0.49 thread-s of delay vs A's 0.05.
- At 8K B decoded faster in both orders. A had more delay
  in both, especially in reverse (1.75 vs 0.05 thread-s).
  Forward median fell 29.60 → 29.28 ms. Prefill and total split.
- At Long B used less decode CPU in both orders and won wall
  by 10.31 / 1.54 ms. It also had less runnable delay. Other
  builds overlapped forward prefill: A / B incurred 36.58 /
  59.20 thread-s of delay vs 7.81 / 6.11 in reverse. B lost
  forward prefill by 16.65 s but won reverse by 1.29 s.
  Even H's prefill varied by 14.28 s. No stable prefill gain.
- B beat H on 7/8 prefills and totals, but only Long forward
  on decode. A beat H on all prefills and totals, no decodes.
  Counting-only perf reported no throttling.
- A prefill-only counter in the diagnostic found just 8,192 /
  426,624 / 65,536 / 3,408,512 dots in this loop. These match
  the final layer's terminal query plus five earlier layers on
  the five-token tails at 2K and Long. Under 0.07% of all
  prefill dots at Long. Don't attribute the large swings to
  this hint.

**Inside the stripe.** GGML `vec.cpp` reduces one F32 dot at
a time; vLLM CPU `35e920d` (`cpu_attn_vec.hpp`) writes transposed
keys. Keep our paired source-order dot and immutable rows.
In both release builds the single-reader loop still divides by
the sibling count inside the key loop (`chunks_exact_mut`) and
checks the causal tail for every pair, even for a one-key block.
Test direct stores: take one 256-word key slice per KV head,
iterate sibling pairs and write both results at the stripe index.
C = direct with four-key lookahead, D = direct with eight.

- Diagnostic only. On each of six live layers rotate offsets
  0, 1, 3, 2 from (step + 3 × layer ordinal) modulo four.
  Check every dot and scaled score by bits before returning
  the first output. First visits = 96 distinct calls per
  variant, mean × six. Compare 16 balanced four-step blocks.
- Restore the prefill snapshot eight times for fresh 64-step
  trajectories. No layer timers or in-call replays. Change the
  loop once per token, all four in each four-step block, twice
  per step index. Reverse the order for the second four passes.
  Pair different steps within each block. Quiet pairs require
  ≤2 ms summed runnable delay on each call. These timings include
  diagnostic selection; use separate releases for speed claims.

| IDs | First QK ms A / B / C / D | B wins vs A, first wall / CPU (of 16) | Mixed calls B − A mean wall / CPU ms | Wall wins (of 128) | Quiet wall wins | Quiet median B − A wall / CPU ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.945 / 0.924 / 0.971 / 0.928 | 9 / 9 | −0.148 / +1.127 | 75 | 35/63 | −0.071 / −0.117 |
| 2,053 | 1.695 / 1.702 / 1.715 / 1.660 | 9 / 8 | +0.033 / +0.510 | 65 | 42/75 | −0.112 / −0.360 |
| 8,192 | 5.648 / 5.570 / 5.632 / 5.517 | 13 / 15 | −0.137 / −1.286 | 70 | 45/88 | −0.021 / −0.057 |
| 16,389 | 13.053 / 12.946 / 13.171 / 13.099 | 9 / 10 | −0.449 / −0.469 | 75 | 51/85 | −0.236 / −0.690 |

- Keep B. The [earlier first-visit trend](#cpu-decode-gap--22-dec)
  repeated at 8K and Long. At 8K the quiet pairs nearly split;
  at Long B won on CPU in 54/85 quiet pairs. Shorter contexts
  were mixed with higher mean CPU. This supports a small
  long-context gain, not the full observed release deltas.
- Don't select direct stores. At 8K and Long D beat B on
  64/128 and 54/128 complete calls. C beat A on 62/128 and
  61/128. No repeatable gain from removing that loop overhead.

**Key layout control.** On the last feedback step at 8K and Long,
use all six layers' queries and key rows. Time `qk_rows` with the
same borrowed row views, stripe plan, scratch and A loop. Change
only the backing: original slabs vs two dense copies, first word
at 0 or 16 bytes modulo 64. Compare every dot to the live output.
Exclude a warm-up, packing, scaling and validation. Rotate all six
orders twice. Medians over 12 sweeps, ms for six layers.

| Keys | Wall ms slabs / dense+0 / dense+16 | CPU ms, same order | Build both copies, ms |
|---:|---:|---:|---:|
| 8,256 | 5.049 / 3.434 / 3.435 | 19.556 / 13.360 / 13.360 | 110 |
| 16,453 | 11.363 / 7.321 / 7.337 | 38.144 / 24.357 / 27.042 | 262 |

- Both dense views beat the original rows on wall and CPU in
  all 12 sweeps at each length. Aligned beat +16 on wall in
  8/12 and 4/12. Placement matters more than row alignment here.
  This excludes packing and does **not** justify copying the cache.
- About three quarters of the slabs start 16, 32 or 48 bytes
  into a cache line. One T0 per 64 bytes from the first word
  misses the last partial line of those spans. Test a hint at
  the last word of the whole span before changing storage.

**Exactness.** All release comparisons, rotations and mixed
trajectories matched A's 64 feedback IDs and every bit of
65 × 248,320 FP32 logits per prompt. All 42 Rust state domains
matched at prefill, +1 and +64. B cancelled inside prefill
slices 1 / 1 / 63 / 127 (zero-based). Positions, roots and
domains stayed unchanged. After restore, stale commits failed
and retry matched uninterrupted A. Recovery was untimed for
speed, on separate cores from functional checks.

Strict scoped Clippy, release core/CPU/model libraries, two
real checkpoint/root checks and 12 real Qwen tests passed,
including QK, softmax, PV and RoPE/KV rollback. CPU only.
All 13 isolated `scripts/check.sh` phases passed across
the initial run and unchanged-source resumes on `b3e26dab`.

## CPU decode gap — 22 Dec

L5, cached Unsloth 0.8B Q4_K_M on four physical cores.
[Same prompts and release baseline](#cpu-silu-and-long-recheck--22-dec).
Rust = `c82610c8`, H = Haswell-only llama.cpp 1.1.1, F32 KV,
no flash or repacking. Real first visits, 64 greedy steps per
prompt. No overlapping builds or model runs of ours; 165 s per run.
Temporary diagnostics only.

- First profile: HPET wall and per-region process CPU, with
  thread CPU inside worker tasks on alternate pairs of steps.
  Perf recorded as many throttles as samples. Use these to
  locate hot code (packed dots, QK, PV, H's OpenMP barriers),
  not to estimate time shares. At Long the instrumented Rust mean
  reached 43.82 / 43.69 ms vs 40.20 without probes.
- Repeat with fenced RDTSCP for local intervals, calibrated
  against monotonic forward times. A scratch run stopped when
  worker timestamps fell outside a parent interval. Discard it.
  Use monotonic time for pool entry and return, not differences
  between cores' TSCs. Keep process CPU and monotonic wall
  around every complete forward, including publication.
  The first H raw run preceded the probe fix. No throttling
  reported by the lighter runs' counting-only perf stat.
- H: scheduler callback requests no graph splits. Use the
  non-aborting callback on thread zero after each compute node.
  Checked all 839 intervals in each 1,570-node graph after
  skips and RMS/multiply fusion. A node's interval can include
  the previous barrier. Compare groups, not isolated kernel latency.

**Lighter probes.** F = H then Rust, B = Rust then H.
All cells Rust / H. Prefill through terminal logits. Decode
ms per call, excluding greedy selection and diagnostic work
between calls. Total = prefill + sum of forwards, not serving.
Delay = summed thread-seconds runnable but not running in
the feedback loop; not additive latency.

| IDs | Order | Prefill s | Decode ms | Total s | CPU ms | Delay s |
|---:|:---:|---:|---:|---:|---:|---:|
| 1,024 | F | 2.38 / 2.96 | 21.35 / 19.14 | 3.75 / 4.19 | 78.41 / 76.46 | 0.051 / 0.000 |
| 1,024 | B | 2.30 / 3.00 | 21.06 / 19.18 | 3.65 / 4.23 | 77.81 / 76.81 | 0.025 / 0.001 |
| 2,053 | F | 4.79 / 6.37 | 22.38 / 19.85 | 6.22 / 7.64 | 82.24 / 79.26 | 0.051 / 0.000 |
| 2,053 | B | 4.98 / 6.55 | 22.91 / 19.99 | 6.44 / 7.83 | 83.40 / 79.82 | 0.059 / 0.001 |
| 8,192 | F | 25.40 / 33.06 | 30.34 / 30.60 | 27.34 / 35.02 | 112.71 / 122.34 | 0.072 / 0.001 |
| 8,192 | B | 25.25 / 32.90 | 33.41 / 26.68 | 27.39 / 34.60 | 101.53 / 106.61 | 1.586 / 0.001 |
| 16,389 | F | 75.81 / 89.34 | 41.65 / 35.93 | 78.47 / 91.64 | 154.14 / 143.78 | 0.133 / 0.001 |
| 16,389 | B | 85.31 / 95.36 | 63.74 / 36.77 | 89.39 / 97.71 | 193.56 / 147.06 | 2.608 / 0.001 |

- The separate **unprobed Rust** mean was 20.97 / 22.29 /
  30.54 / 40.20 ms. Use the [unmodified release comparison](#cpu-silu-and-long-recheck--22-dec)
  for speed claims; these are diagnostics, not a new selector.
- 8K split. H forward used 122.34 vs 106.61 CPU ms in reverse
  with <1 ms total delay in each feedback loop. Its forward
  median beat Rust 29.44 vs 30.00 ms despite losing the mean.
  Reverse Rust fell to 3.04 cores with 1.586 s of queue delay.
  Neither order alone represents a steady 8K gap.
- Long reverse: unrelated compiler and filesystem activity
  overlapped the end of Rust and start of H. Rust prefill
  accumulated 23.76 thread-seconds of runnable delay, then
  2.61 in feedback. Its 63.74 ms mean also used 193.56 CPU ms
  vs 154.14 forward. Don't attribute the loss just to queueing
  or rank optimizations from that reverse run.

**Breakdown.** Mean Rust − H wall ms/token on the same step
indices. Require ≤2 ms summed runnable delay per forward in
each engine. For local timings also require stable TSC calibration
(3.190–3.197 GHz) and no observed migration inside a measured
interval. N = retained pairs of 64; all calls remain above.
Positive means Rust slower. Probe overhead, cache and CPU
variation remain.

| IDs | Order | N | Total | Siblings | Down | Out | Readout | State | Conv | QK | Softmax | PV | Other |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | F | 20 | +2.06 | +0.35 | +0.12 | 0.00 | -0.02 | +1.51 | 0.00 | +0.19 | +0.03 | -0.10 | -0.02 |
| 1,024 | B | 23 | +1.83 | +0.35 | +0.10 | +0.01 | -0.04 | +1.37 | -0.04 | +0.17 | +0.01 | -0.08 | -0.02 |
| 2,053 | F | 27 | +2.50 | +0.41 | +0.14 | 0.00 | +0.01 | +1.41 | -0.02 | +0.50 | +0.03 | +0.07 | -0.06 |
| 2,053 | B | 21 | +3.03 | +0.33 | +0.09 | +0.10 | +0.21 | +1.75 | -0.02 | +0.36 | +0.04 | +0.20 | -0.03 |
| 8,192 | F | 24 | -1.15 | -1.27 | -0.06 | +0.02 | -0.52 | +1.23 | -0.09 | +1.04 | -0.04 | -0.80 | -0.67 |
| 8,192 | B | 11 | +2.85 | +0.45 | +0.09 | +0.15 | +0.09 | +1.19 | -0.03 | +1.43 | -0.03 | -0.25 | -0.24 |
| 16,389 | F | 12 | +5.55 | +0.59 | +0.09 | +0.32 | +0.61 | +1.46 | -0.04 | +2.55 | -0.08 | -0.22 | +0.28 |
| 16,389 | B | 9 | +17.66 | +1.77 | +0.70 | +0.67 | +2.00 | +2.55 | +0.07 | +6.11 | +0.23 | +3.08 | +0.49 |

- Siblings = gate/up, Q/K/V and GDN inputs. Out = recurrent
  and attention outputs. Readout includes return from the pool
  and logits check, or H's tail after the tied projection.
  State = recurrent step plus Rust publication vs H's gated
  delta plus recurrent cache operations. Conv includes H's
  history movement and concat. Everything else in Other.
- **Short-context cost: serial checks.** At 1K/2K prior scans
  plus draft validation took 1.52–1.57 ms. State trailed by
  1.37–1.75 ms. Entry plus return cost 0.04 ms, not the gap.
  Wall − process CPU/4 was 1.55–1.93 ms for Rust; that includes
  serial execution, not just waiting. The heavier profile
  independently saw the two checks consume 1.52–1.58 ms wall
  and 1.57–1.63 ms CPU over all lengths. Keep both ordered scans.
- **Worker split.** On steps 0 and 3 modulo four, sum the
  elapsed times inside Rayon work items and divide by four.
  This includes memory stalls, not just arithmetic. The gap
  to region wall includes setup, checks, imbalance, scheduling
  and joins. Not pure wait. At 1K/2K, sibling work took
  6.31–6.33 of 6.85–6.88 ms. Of the 0.53–0.55 ms difference,
  ~0.20 was the busiest lane above the mean, summed by group.
  Down took 1.72–1.75 of 1.88–1.92 ms in worker items;
  readout 5.83–5.85 of 5.91–6.36 ms. No case here for
  changing FFN down or moving publication off the caller.
- **Context cost: QK.** Long forward, 10.55 vs 8.01 ms.
  On the five retained steps with worker timing, 9.61 of
  10.51 ms was inside the key stripes, just 0.07 ms of lane
  imbalance. Look there before adding worker splits. The
  earlier HPET runs corroborate this on steps without worker
  clocks and ≤2 ms delay (28 / 30 pairs): QK trailed by
  2.66 / 2.32 ms, while value attention led by 0.58 / 0.62 ms.

**Single-reader key hints.** GGML `ggml-cpu.c` normally
distributes 64 output rows per GEMV task. vLLM CPU `35e920d`
`cpu_wna16.cpp` partitions by L2 capacity and worker count;
neither its WNA16 arithmetic nor its transposed 32-token
`cpu_attn_vec.hpp` keys are drop-in controls. No matched vLLM
GGUF path. Keep [paired QK](#cpu-streaming-paired-qk--21-dec)
and retained rows. Vary only key-row lookahead.

On each of the six live layers rotate eight schedules, starting
at (step + 3 × attention layer ordinal) modulo eight. Time the
full validated QK operation. Compare all dots and scores by
bits before returning the first result. First-visit means,
48 distinct layer calls per schedule × six to express ms/token.
T0/4 = current hint for every 64-byte line four keys ahead.
Half = every other line at that distance. No replay in the
whole-model comparison above.

| IDs | T0/4 | T0/2 | T0/8 | T0/12 | T1/4 | T1/8 | Half | None |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 1.051 | 1.014 | 1.021 | 1.019 | 1.011 | 1.012 | 1.127 | 1.319 |
| 2,053 | 1.665 | 1.659 | 1.656 | 1.616 | 1.632 | 1.629 | 1.975 | 1.979 |
| 8,192 | 5.570 | 5.674 | 5.529 | 5.636 | 5.620 | 5.614 | 6.476 | 6.778 |
| 16,389 | 10.833 | 10.981 | 10.669 | 10.914 | 10.853 | 10.684 | 12.894 | 13.205 |

At 8K T0/8 beat T0/4 in six of eight balanced eight-step
blocks on first visits. CPU fell from 21.24 to 21.00 ms.
Summing all six layers on the same token, including warmer
visits, T0/8 won 36/64 by wall and 37/64 by CPU, median wall
change −0.063 ms. At 1K/2K paired medians were −0.003 / −0.006 ms.

At Long T0/8 again won six first-visit blocks. CPU fell
40.92 → 40.23 ms. Paired median −0.194 ms, 43/64 wall and
49/64 CPU wins. T1/8 was close at Long but lost the paired
median at 8K. Half and no hints lost all 128 paired wall
comparisons each at 8K and Long. Feedback delay across the
eight-way runs: 1.106 / 0.222 / 0.067 / 0.180 thread-s.
**Test T0/8 next**, not a whole-call gain yet.

**Exactness.** Every completed arm matched unprobed Rust on
all 64 feedback IDs and 65 × 248,320 FP32 logits per prompt.
All Rust arms matched all 42 state domains at prefill, +1 and
+64. Reuse the [same-source cancellation, retry and workspace checks](#cpu-silu-and-long-recheck--22-dec).
No production change, serving benchmark or physical GPU run.

## CPU SiLU and Long recheck — 22 Dec

L5, cached Unsloth Qwen3.5 0.8B Q4_K_M. [Same inputs and
settings](#cpu-grouped-rms--22-dec): CPUs 0/2/4/6, F32 KV,
128-ID Rust publication slices, 64 greedy feedback calls, 165 s
per run. Private network. No overlapping timing runs or builds
of ours. Other host work varied. CPU includes spinning; occupancy
= process CPU / wall. Delay = summed thread-seconds runnable but
not running over prefill or the feedback loop, not additive wall time.

**Long RMS recheck.** O = `686d32f8`, A = `a33849ff` (same source
as `da2cca5d`). Rebuilt O with the two differing Rust files and
the same release dependencies. Adjacent A–O–O–A, 16,389 IDs.
Both A runs lost, with higher CPU and more delay. An unrelated
build started late in the last prefill.

| Run | Prefill wall / CPU s | Cores | Delay | Decode wall / CPU ms | Cores | Delay |
|---|---:|---:|---:|---:|---:|---:|
| A | 102.51 / 338.72 | 3.30 | 40.05 | 59.69 / 180.79 | 3.03 | 2.280 |
| O | 98.28 / 336.05 | 3.42 | 30.32 | 41.22 / 152.88 | 3.71 | 0.084 |
| O | 76.97 / 284.40 | 3.69 | 4.67 | 42.49 / 155.05 | 3.65 | 0.243 |
| A | 81.37 / 288.78 | 3.55 | 14.54 | 48.48 / 170.34 | 3.51 | 0.677 |

To reduce load drift, alternate O–A–A–O inside one diagnostic
Long session, changing **only grouped RMS** between adjacent
128-ID chunks and then between successive decode calls.
Same trajectory, not repeated inputs. Exclude the final five
prompt IDs from pairs. For the matched subset require the
difference in summed delay to be ≤10% of the shorter wall time.

- Across all 64 pairs, mean chunk wall / CPU changed by
  +2.68 / −13.01 ms. Across 32 decode pairs, +0.09 / −0.24 ms.
- Matched prefill (42 pairs): O → A wall 738.44 → 732.34 ms,
  CPU 2,524 → 2,508 ms, occupancy 3.42 → 3.42, mean delay
  251 → 244 ms. A won 26 pairs. Order matters: +4.32 ms
  O first, −16.50 ms A first. Later chunks have more keys.
- Matched decode (26 pairs): wall 40.53 → 40.75 ms, CPU
  152.66 → 152.89 ms, occupancy 3.77 → 3.75, delay
  0.68 → 0.89 ms. Mean losses of 0.37 / 0.10 ms in the
  two orders, but A won 14 pairs with median Δ −0.09 ms.
  The large losses did not reproduce at matched load. Retain
  the operator win; no whole-token win or isolation of the
  separate-binary effect. All five runs matched A exactly.

**SiLU.** GGML 1.1.1 `ggml-cpu/vec.cpp` writes eight FP32
results directly for SiLU and SwiGLU. vLLM CPU `35e920d`
`activation.cpp` also multiplies before storing, but assumes
paired rows and a full vector. Keep our separate slices,
GGML exponential and scalar tail. No matched vLLM GGUF loader.

Live 64-step decode on raw prefixes. Rotate four visits by
step and layer: A, in-place with inline lanes (I), direct output
with inline lanes (D), and separately timed A stages. Compare
every result bit before returning the first output. Fenced
RDTSCP calibrated on whole calls; omit cross-core intervals.
Times include validation and allocation, not comparison or
disposal. Stage times include internal fences and needn't add
to the unsplit timing. The diagnostic inlined A's vector exp;
the A release binary called it once per block.

First visits, µs/token. 18 convolutions × 6,144, 18 output
gates × 2,048 and 24 FFNs × 3,584. Each method ran first on
288 / 288 / 384 calls per prompt before migration exclusions.

| IDs | A check / copy / vector / multiply | Conv A → D | Gate A → D | FFN A → D | Total A / I / D | Paired D − A median (wins) |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 24.86 / 40.95 / 120.78 / 12.94 | 82.40 → 65.23 | 32.23 → 26.07 | 78.10 → 64.17 | 192.73 / 178.36 / 155.48 | −34.30 (63/63) |
| 2,053 | 25.92 / 66.61 / 124.38 / 13.59 | 93.51 → 70.57 | 40.06 → 30.12 | 95.51 → 72.47 | 229.08 / 211.27 / 173.15 | −41.77 (60/60) |
| 8,192 | 29.81 / 61.18 / 128.95 / 14.55 | 94.45 → 70.15 | 40.15 → 30.09 | 99.59 → 76.24 | 234.18 / 215.73 / 176.49 | −40.91 (60/60) |

- Paired totals include warm visits, requiring all 60 calls
  for A/I/D. D beat I on 181/183, I beat A on 168/183.
  All 11,520 live rows matched including calls omitted from timing.
- **Selected D** in [shared CPU ops](../../../../crates/zerogravity-cpu/src/ops/source_f32.rs).
  Validate the region before allocation. Write the result once
  without cloning the input. Share the eight-lane polynomial and
  divide with in-place callers. Keep worker-local FP checks, 0 − x,
  the mixed-block extreme path, scalar tail, and FP32 division
  before the optional multiplier. No provider or route change.
  Release disassembly shows packed `vdivps`, then `vmulps` for
  the gated rows, without a common-path exp call. Both softmax
  loops also inlined the shared polynomial where A called it.
  The [previous isolated inline trial](#cpu-whole-head-softmax--21-dec)
  was neutral; don't assign whole-call differences to SiLU alone.

**Release.** F: A → H → D. R: D → H → A. H = Haswell-only
llama.cpp 1.1.1, no repacking or flash attention. Reuse the last
A above as the forward Long baseline. Raw prefixes in one
process per arm, Long separately. Fresh sessions. Prefill
through terminal logits; decode wall / CPU per forward including
publication, excluding selection and capture. Span = measured
prefill start to the last forward return, including intervening
selection and diagnostic capture, not CLI or HTTP latency.
Occupancy and delay here cover feedback. All triples A / D / H.

| IDs | Order | Prefill s | Decode ms | Span s | CPU ms | Cores | Delay s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,024 | F | 2.70 / 2.43 / 3.27 | 22.89 / 21.27 / 19.95 | 4.19 / 3.81 / 4.64 | 82.91 / 78.40 / 79.67 | 3.62 / 3.69 / 3.99 | 0.114 / 0.060 / 0.000 |
| 1,024 | R | 2.74 / 2.99 / 3.71 | 23.20 / 25.49 / 22.61 | 4.24 / 4.65 / 5.25 | 82.02 / 84.14 / 90.32 | 3.54 / 3.30 / 3.99 | 0.264 / 0.781 / 0.002 |
| 2,053 | F | 5.28 / 5.00 / 6.91 | 22.94 / 23.63 / 20.46 | 6.78 / 6.54 / 8.31 | 83.67 / 80.04 / 81.87 | 3.65 / 3.39 / 4.00 | 0.070 / 0.476 / 0.001 |
| 2,053 | R | 5.51 / 5.77 / 7.57 | 25.37 / 25.40 / 22.03 | 7.16 / 7.42 / 9.07 | 84.94 / 91.48 / 87.99 | 3.35 / 3.60 / 3.99 | 0.568 / 0.196 / 0.001 |
| 8,192 | F | 27.19 / 26.85 / 35.63 | 30.64 / 30.43 / 27.20 | 29.17 / 28.82 / 37.46 | 113.89 / 113.17 / 108.62 | 3.72 / 3.72 / 3.99 | 0.037 / 0.074 / 0.001 |
| 8,192 | R | 34.15 / 29.85 / 37.34 | 33.37 / 30.27 / 27.80 | 36.31 / 31.81 / 39.22 | 122.13 / 112.79 / 111.23 | 3.66 / 3.73 / 4.00 | 0.155 / 0.051 / 0.001 |
| 16,389 | F | 81.37 / 75.57 / 94.97 | 48.48 / 43.20 / 41.23 | 84.51 / 78.37 / 97.70 | 170.34 / 159.49 / 164.96 | 3.51 / 3.69 / 4.00 | 0.677 / 0.083 / 0.001 |
| 16,389 | R | 75.60 / 79.06 / 110.24 | 41.62 / 49.12 / 36.71 | 78.30 / 82.23 / 112.68 | 153.59 / 177.56 / 146.96 | 3.69 / 3.61 / 4.00 | 0.152 / 0.448 / 0.001 |

- D beat A on 5/8 prefills and spans, 4/8 decode means,
  medians and p95s, 5/8 CPU means. At 2K decode lost twice;
  reverse lost 0.03 ms with **less** delay and 6.54 ms more CPU.
  1K split. Only 8K won both orders on prefill and decode.
  Forward 8K prefill CPU fell 101.77 → 99.47 s despite delay
  0.70 → 1.57 s. Reverse saw much less delay (11.92 → 4.68 s).
- Long split. Forward prefill CPU 288.78 → 276.67 s, delay
  14.54 → 5.18 s. Reverse CPU 280.77 → 283.69 s, delay
  2.77 → 11.49 s. The faster decode also had less delay
  in each order; CPU changed by −10.85 / +23.97 ms per call.
  The later, quieter A also beats the earlier quiet O in both
  phases, but these aren't adjacent. No general speedup claim.
- User instructions fell ~0.7% (raw) and ~0.8% (Long) vs A
  in both orders, including setup and capture. No perf throttling
  reported. User cycles per task-clock ns: 3.22–3.42.
- D beat H on all eight prefills and spans, **none** of the
  decode means. The forward gaps were 1.31 / 3.16 / 3.23 /
  1.97 ms per step despite less CPU in three cases. Occupancy
  and queueing matter. H had ≤0.002 s of feedback delay.

**Exactness.** Per prompt, all Rust and Haswell runs matched
A on the 64 feedback IDs and 65 × 248,320 FP32 logits.
Rust matched all 42 domains after prefill, +1 and +64.
Cancelled D during prefill after 128 / 128 / 8,064 / 16,256 IDs.
Position, root, fingerprint and every prior domain bit held;
restore refused stale publication. Retry through +64 matched A.
Recovery overlapped checks; excluded from timing.

**Private-network checks.** Strict all-target Clippy for core,
CPU and Qwen3.5; 83 focused debug tests, 598 release library
tests and the two ignored root/checkpoint tests passed.
Nine real-model tests passed, including GDN and FFN SiLU
provider failures. The first exact filter selected eight;
ran the corrected FFN test name against the same binary.
All 13 isolated `scripts/check.sh` phases passed on the same
source (`c82610c8`). The full command passed `source` and hit
165 s compiling GPU boundaries. Resumed with the phase selector.
`gpu`, `cpu`, `sdk`, `native-protocol` and `native-ui` needed
warm retries at the same cap. Verified `portable-release` in
its phase log and ran `tooling` separately after the earlier
job stopped. No physical GPU run or hosted CI.

## CPU grouped RMS — 22 Dec

L5, cached Unsloth Qwen3.5 0.8B Q4_K_M. [Same four
physical cores, prompts and FP32 KV](#cpu-single-reader-attention--21-dec).
A = `686d32f8`, O = [before convolution proposals](#cpu-convolution-proposals--22-dec)
(`351af3ce`), H = Haswell-only llama.cpp 1.1.1. Rebuilt
CPU and Qwen for O from the three differing files with the
same release dependencies.

**Arithmetic.** GGML CPU `ops.cpp` distributes whole rows.
It rounds each square to FP32, sums in order in FP64,
divides before casting the mean to FP32 and applies
`(x * scale) * weight`. Keep that order. vLLM CPU `35e920d`
`layernorm.cpp` reduces eight FP32 lanes within each row.
That changes the sum. Compare interleaving independent heads
instead, including validation, allocation and both products.

**Live decode.** On each input compare A and seven variants,
retain the first output only after comparing every bit.
Rotate 0, 1, 7, 2, 6, 3, 5, 4 modulo eight by token and
layer within each role. Each method ran first 144 times
per prompt on each GDN role, 48 times on each attention
role. Use fenced RDTSCP calibrated on whole calls (~3.19 GHz);
omit zero or mismatched CPU endpoint intervals. Timings
exclude comparison and disposal.

First-visit means in µs/token, A → four-head transpose.
18 GDN pairs of calls (32 × 128 Q/K, 16 × 128 output),
six attention pairs (8 × 256 Q, 2 × 256 K). Last column:
median difference and wins for summed paired times with
all eight methods valid on all 48 calls. Includes later,
warmer visits. Two-head K has no complete tile.

| IDs | GDN Q/K | GDN output | Attention Q | Attention K | Total | Paired Δ (wins) |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 91.58 → 34.66 | 52.63 → 24.23 | 16.28 → 7.73 | 9.08 → 9.18 | 169.57 → 75.80 | −87.26 (55/55) |
| 2,053 | 89.80 → 37.82 | 51.98 → 25.32 | 16.15 → 7.34 | 9.35 → 10.95 | 167.28 → 81.44 | −87.29 (59/59) |
| 8,192 | 91.69 → 36.52 | 52.27 → 25.54 | 15.44 → 6.96 | 10.42 → 11.05 | 169.82 → 80.07 | −83.43 (62/62) |
| 16,389 | 90.23 → 38.67 | 53.78 → 25.29 | 15.50 → 7.74 | 10.15 → 10.83 | 169.66 → 82.53 | −82.66 (58/58) |

- Checking the entire input once with serial arithmetic took
  160–163 µs/token on first visits. Portable interleaving
  with dynamic widths took 96–98, vs 103–107 / 103–113 with
  fixed widths at four / eight heads. With AVX2 enabled,
  dynamic four took 89–94, fixed eight 100–103. Explicit
  transpose beat portable dynamic four on 229/234 tokens.
- **C: [shared grouped RMS](../../../../crates/zerogravity-cpu/src/ops/source_f32.rs).**
  Validate geometry, epsilon and input before the first
  reduction. For widths ≥128 divisible by four with AVX2 and
  source FP controls, square 4 × 4 blocks and transpose in
  registers. Four ordered `vcvtps2pd` / `vaddpd` pairs in
  the release loop, one head per FP64 lane. Same scalar
  mean, epsilon, sqrt, reciprocal and separately rounded
  inverse and weight products. No FMA or horizontal sum.
  Use scalar reductions for remaining heads and other
  widths or workers. Check the completed output as before.

**Release.** Run A–O–H then C, with the diagnostic between H
and C. Raw prefixes together in one process per build, formatted
Long separately. No overlapping timing runs or builds of ours.
128-token Rust prefill slices. Decode = mean over 64 greedy
forward calls including publication, excluding token selection
and capture. CPU includes spinning. Delay = summed runnable
thread-seconds over prefill or the 64-call loop, not time
to subtract from wall. Measure occupancy as CPU / wall.

**Convolution recheck.** O / A, adjacent in both raw orders
and forward only at Long. O differs in the convolution code,
not grouped RMS.

- Decode means split at each raw length. In forward order
  A used less CPU at 1K and 2K but lost both with more delay.
  At 8K A lost despite less delay (37.66 vs 35.34 ms, CPU
  129.83 vs 99.95). In reverse with similar delay (0.46 vs
  0.53 s), 8K was close: 35.35 vs 35.40 ms, CPU 123.84
  vs 123.21. A lost both 8K prefills with more delay.
- At Long A won prefill (84.06 vs 101.57 s, delay 17.49
  vs 36.83) and decode (53.99 vs 56.59 ms despite delay
  2.28 vs 1.57 s). Across all seven pairs, A won three
  prefills, four decode means and four CPU means. Earlier
  CPU losses didn't consistently repeat. Load still differed.

**Grouped RMS recheck.** C–H–O–A in reverse on the raw
prompts, C–H–A at Long. Delay columns cover feedback.

| IDs | Order | Prefill s A / C / H | Decode ms A / C / H | CPU ms A / C | Delay A / C |
|---:|---|---:|---:|---:|---:|
| 1,024 | Forward | 2.96 / 3.13 / 3.33 | 24.95 / 27.66 / 20.58 | 71.40 / 87.96 | 1.53 / 0.99 |
| 1,024 | Reverse | 2.93 / 2.94 / 3.53 | 24.70 / 23.16 / 20.83 | 84.42 / 83.16 | 0.47 / 0.18 |
| 2,053 | Forward | 6.60 / 6.19 / 8.39 | 25.53 / 26.04 / 21.82 | 80.92 / 87.05 | 0.97 / 0.66 |
| 2,053 | Reverse | 6.11 / 6.14 / 8.06 | 25.67 / 25.14 / 25.76 | 87.63 / 86.35 | 0.48 / 0.45 |
| 8,192 | Forward | 29.41 / 48.41 / 38.69 | 37.66 / 52.09 / 30.43 | 129.83 / 143.69 | 0.65 / 2.89 |
| 8,192 | Reverse | 33.47 / 31.38 / 42.09 | 35.35 / 33.19 / 32.45 | 123.84 / 113.75 | 0.46 / 0.67 |
| 16,389 | Forward | 84.06 / 151.34 / 147.56 | 53.99 / 64.75 / 57.81 | 163.55 / 200.92 | 2.28 / 2.39 |
| 16,389 | Reverse | 78.74 / 95.40 / 106.22 | 41.12 / 45.08 / 43.47 | 153.00 / 161.48 | 0.09 / 0.45 |

- C vs A: 2/8 prefills, 3/8 combined times, 3/8 decode
  means and CPU means, 4/8 medians and 1/8 p95s faster.
  At every raw length C lost on wall and CPU per call
  forward and won in reverse. Forward 1K and 2K lost despite
  less delay. Reverse 8K won despite more.
- **Long lost both ways.** C used 37.36 / 8.47 more CPU
  ms/call. Prefill delay rose 17.49 → 150.21 s forward and
  6.85 → 25.15 s in reverse. Prefill CPU rose by 115.83 /
  41.34 s. Even H varied from 147.56 to 106.22 s. Retain
  the paired operator win, not a whole-call speed claim.
  Recheck Long under comparable load.
- Whole-process user instructions fell 0.66–0.72% on raw
  runs and 0.55–0.56% at Long, including prefill and capture.
  No perf throttling reported. User cycles per task-clock
  ns ranged from 2.97 to 3.32 across release runs.
- C beat H on 6/8 prefills and 5/8 combined times but
  only reverse 2K on mean decode. C used less CPU per
  decode in 6/8. Feedback averaged 2.76–3.59 busy cores
  vs 3.80–4.00 for H. No serving measurements.

**Parity and rollback.** Every run, including the live
comparison, matched A bit for bit on all 65 × 248,320 FP32
logits and all 64 greedy IDs per prompt. Rust matched all
42 domains after prefill, +1 and +64. Cancelled C during
the slice after 128 / 128 / 8,064 / 16,256 IDs. Position,
root, fingerprint and domain bits stayed intact. Restore
rejected the stale draft. Retry through +64 matched A.
Recovery overlapped checks; exclude it from timings.

**Private-network checks.** Strict all-target Clippy, 102
focused debug tests (6 ignored) and 597 release library tests
(14 ignored) passed in core, CPU and Qwen3.5. Includes a
mean at an FP32 tie where pooling small terms changes the
answer, signed zero, a nonfinite final input, odd width
and tail heads. Both ignored root and portable checkpoint
tests passed separately. Seven real-model tests and
`scripts/check.sh --phase source` passed. No full workspace,
serving or GPU qualification.

## CPU convolution proposals — 22 Dec

L5, cached Unsloth Qwen3.5 0.8B Q4_K_M. [Same four
physical cores, FP32 KV](#cpu-single-reader-attention--21-dec).
A = `351af3ce`. The 18 GDN layers share the prior histories
with the committed state. A copied 18 × 6,144 × 3 FP32
values (1.27 MiB/token) before shifting them in place.

**Live rows.** Compare six methods on each shared prior and
activation during 64 greedy feedback calls. Rotate 0, 1, 5,
2, 4, 3 modulo six by token and GDN layer. Keep all results
until the raw and history bits match, then use the first.
Each method ran first 192 times per prompt. Include allocation
and validation, not comparison or disposal. Time with fenced
RDTSCP calibrated against monotonic time over whole calls
(~3.19 GHz); omit zero or mismatched CPU endpoint intervals.

First-visit means in µs/token, scaled to 18 layers. A's
four-tap column includes the shift and checks. SiLU and Q/K
grouped RMS ran once after the comparison, not once per
method. Last column: median paired difference in µs and
wins on tokens with all six totals valid for all 18 layers.
These pairs include later visits with warmer inputs and
different allocator reuse.

| IDs | A raw allocation | A history copy | A four taps | A total → portable unzip | SiLU | Q/K RMS | Paired Δ (wins) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 14.14 | 102.96 | 242.59 | 359.69 → 337.10 | 113.28 | 87.59 | −61.10 (54/54) |
| 2,053 | 18.64 | 96.02 | 235.87 | 350.53 → 331.45 | 116.21 | 86.64 | −57.28 (56/57) |
| 8,192 | 21.47 | 116.71 | 239.62 | 377.73 → 336.00 | 119.30 | 88.12 | −72.48 (52/52) |
| 16,389 | 22.08 | 105.23 | 234.17 | 361.47 → 314.40 | 119.42 | 87.96 | −65.93 (61/61) |

- Coefficients took 40–45 µs/token. Avoiding the copy
  doesn't save its entire cost: validating the original,
  colder inputs took 148–169 µs on first visits with unzip.
- Separate history and raw collects took 378 / 380 / 388 /
  354 µs on first visits, losing at all three raw lengths.
  With AVX2: 333 / 350 / 363 / 328. Joint writes into
  spare capacity took 328 / 330 / 344 / 312, or 314 / 313 /
  324 / 304 with AVX2.
- Second raw rotation: replace separate AVX2 collects with
  safe unzip in an AVX2 function. It beat A on 159/160
  complete tokens, joint AVX2 writes on 110/160 and portable
  unzip on 154/160. Portable unzip itself won 159/160 vs A
  (median −70 / −58 / −81 µs), **382/384** across both runs.

**Selection.** The AVX2-only diagnostic used YMM multiplies
and adds. But release B, with guarded and portable callers,
shared one outlined XMM unzip loop between them. Remove the
redundant dispatch. Release C uses [portable unzip](../../../../crates/zerogravity-cpu/src/ops/gdn.rs)
with packed XMM products and adds, no FMA or unsafe writes.
[Untraced native GGML](../../../../crates/zerogravity-model-qwen35/src/host_math.rs)
replaces shared draft history only after validating the inputs
and raw output. The shifted words are copies of checked inputs.
Unique histories, external providers, traces, reference sessions
and widened F16 keep their previous paths.

GGML CPU `ops.cpp` SSM convolution splits channels and sums
taps from +0. vLLM CPU `35e920d`, `sgl-kernels/conv.cpp`,
uses reduced-precision channel blocks and moves sequence-major
history separately. Keep our channel-major triples and the
existing four rounded FP32 products with three ordered adds:
no extra +0 that could change signed zero.

**Release comparison.** H = Haswell-only llama.cpp 1.1.1,
O = [before attention validation](#cpu-attention-validation--22-dec)
(`831032b2`, rebuilt the two changed core files and dependents
with the same release dependencies). Run A–O–H, then the
diagnostics, B and C. Reverse C–H–O–A. Raw prefixes together
in one process per build, formatted Long separately. No
overlap between our timings or with our builds. Rust prefill
in 128-token slices. Decode means include publication, not
greedy selection or row capture. CPU includes spinning; delay
is summed runnable thread-seconds over prefill or 64 feedback
calls, not wall time to subtract.

B's single pass took 3.03 / 6.15 / 26.72 / 73.24 s to prefill
and 26.84 / 26.39 / 30.67 / 43.21 ms per decode call. Don't
pool B with C. At Long even H went from 37.51 to 63.35 ms
despite using ~4 cores both times. C's prefill delay went
from 6.15 to 91.57 s. Full 128-ID tiles still call
`gdn_conv_sequence`, not the proposal. Only the five-ID
tails at 2K and Long take the single-step path in prefill.

**Attention recheck**, O / A.

| IDs | Order | Prefill s | Prefill CPU s | Prefill delay | Decode ms | Decode CPU ms | Decode delay |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8,192 | Forward | 26.53 / 26.88 | 96.57 / 97.58 | 3.10 / 2.98 | 39.01 / 35.24 | 130.87 / 121.22 | 0.87 / 0.65 |
| 8,192 | Reverse | 41.01 / 45.22 | 132.78 / 143.59 | 21.16 / 25.88 | 73.37 / 48.54 | 167.91 / 124.64 | 6.94 / 3.75 |
| 16,389 | Forward | 72.81 / 70.16 | 266.97 / 261.40 | 4.97 / 2.38 | 41.42 / 43.29 | 153.61 / 159.81 | 0.07 / 0.15 |
| 16,389 | Reverse | 129.39 / 122.32 | 380.06 / 355.43 | 97.87 / 102.30 | 64.93 / 72.77 | 220.38 / 204.18 | 1.06 / 3.95 |

The earlier losses didn't repeat. A won 8K decode wall and
CPU twice, both with less delay, and Long prefill twice,
even with more delay in reverse. But A lost both 8K prefills
and both Long decode means. No clean isolation of the scans.

**Whole calls.**

| IDs | Order | Prefill s A / C / H | Decode ms A / C / H | CPU ms A / C | Delay A / C |
|---:|---|---:|---:|---:|---:|
| 1,024 | Forward | 2.42 / 2.80 / 3.13 | 22.99 / 27.41 / 19.67 | 78.73 / 86.39 | 0.41 / 1.05 |
| 1,024 | Reverse | 4.89 / 4.25 / 5.16 | 29.28 / 35.31 / 25.44 | 97.67 / 99.09 | 0.68 / 2.12 |
| 2,053 | Forward | 4.89 / 6.00 / 6.39 | 22.61 / 24.66 / 20.96 | 82.78 / 86.67 | 0.03 / 0.31 |
| 2,053 | Reverse | 7.68 / 9.32 / 10.26 | 29.93 / 36.47 / 28.82 | 92.98 / 109.05 | 1.27 / 1.75 |
| 8,192 | Forward | 26.88 / 28.33 / 32.56 | 35.24 / 42.29 / 26.88 | 121.22 / 130.94 | 0.65 / 1.33 |
| 8,192 | Reverse | 45.22 / 45.25 / 52.27 | 48.54 / 38.15 / 38.22 | 124.64 / 132.02 | 3.75 / 0.65 |
| 16,389 | Forward | 70.16 / 74.97 / 91.97 | 43.29 / 71.15 / 37.51 | 159.81 / 205.10 | 0.15 / 3.22 |
| 16,389 | Reverse | 122.32 / 124.49 / 121.40 | 72.77 / 53.71 / 63.35 | 204.18 / 174.33 | 3.95 / 1.54 |

- C vs A: only one prefill win and two wins each for combined
  time, decode mean, median and p95. The faster build had less
  runnable delay for all eight decodes and seven prefills. C used
  more CPU per decode in 7/8, even +7.38 ms at reverse 8K.
  At reverse Long, prefill lost 2.17 s despite 10.72 s less
  runnable delay. No consistent whole-call gain. Retain the
  simpler, measured copy removal; recheck under similar load.
- Whole-process user instruction counts differed by <0.02%
  between A and C, including prefill and capture. No perf
  throttling reported. User cycles per task-clock ns ranged
  from 2.95 to 3.70 across release runs.
- Against H, C won 7/8 prefills and 6/8 combined times.
  Decode won only reverse 8K (0.07 ms) and reverse Long.
  Reverse Long was the only p95 win. Feedback averaged
  2.81–3.51 busy cores for C vs ~4 for H. No serving claim.

**Parity and recovery.** All builds, orders and diagnostics
matched A on every bit of all 65 × 248,320 FP32 logits per
prompt and on all 64 greedy IDs. Rust also matched all 42
state domains after prefill, +1 and +64. Cancelled C
during the slice after 128 / 128 / 8,064 / 16,256 IDs.
Position, root, fingerprint and domain bits stayed intact.
Restore rejected the stale draft. Retry through +64 matched A.
Recovery overlapped checks and isn't used for timings.

**Private-network checks.** Core, CPU and Qwen3.5: strict
all-target Clippy, 72 focused debug tests (seven ignored)
and 597 release library tests (14 ignored) passed. Includes
an odd channel count, signed zero, bad geometry and overflow.
Both ignored root and portable checkpoint tests passed
separately. Seven real-model tests (including direct vs traced
state and logits on the original 0.8B and 2B) and
`scripts/check.sh --phase source` passed. No full workspace,
serving or GPU qualification.

## CPU attention validation — 22 Dec

L5, cached Unsloth Qwen3.5 0.8B Q4_K_M. [Same four
physical cores, FP32 KV](#cpu-single-reader-attention--21-dec).
A = `831032b2`, H = Haswell-only llama.cpp 1.1.1.

**Live checks.** At each validation boundary during 64 greedy
calls, time four full scans on the same inputs, then run the
original validation. Rotate 0, 1, 3, 2 modulo four by layer
and head. Six QK pairs of planes, 48 softmax head pairs and
six PV input planes per token. No change to scale placement:
GGML CPU `ops.cpp` scales after the FP64 softmax sum. vLLM
CPU `35e920d` `cpu_attn_impl.hpp` rescales partials across
tiles, not the same reduction.

- QK and softmax: compare A, portable predicates, the same
  predicates with AVX2, and a maximum plus bitwise product
  mismatch reduction. Check both operands and every FP32
  product bit. QK uses an exponent mask instead of `is_finite`;
  softmax retains the unsigned range check. The fourth variant
  called an out-of-line scalar zip fold and lost every token.
- PV: compare A, portable unsigned maximum, AVX2 comparisons
  and AVX2 maximum. Portable max lost at every length. AVX2
  max beat AVX2 comparisons on 236/256 tokens.

First visits only, mean µs/token, A → selected (AVX2
comparisons on pairs, AVX2 max on PV). Each arm went first
96 times per prompt per plane check and 768 times per prompt
for softmax. Includes timer overhead (HPET clocksource),
especially significant on short heads. Last column: paired
wins over A, summing each method's visits on the same token,
including later, warmer visits.

| IDs | QK | Softmax | PV | Wins out of 64, QK / softmax / PV |
|---:|---:|---:|---:|---:|
| 1,024 | 24.85 → 17.59 | 87.35 → 82.80 | 13.69 → 12.69 | 64 / 57 / 63 |
| 2,053 | 35.49 → 23.11 | 102.75 → 96.26 | 19.41 → 15.91 | 63 / 61 / 62 |
| 8,192 | 118.44 → 84.78 | 182.15 → 162.02 | 49.56 → 36.83 | 64 / 64 / 63 |
| 16,389 | 209.40 → 113.84 | 236.82 → 178.52 | 66.41 → 49.19 | 64 / 64 / 64 |

**B: [shared validation](../../../../crates/zerogravity-core/src/accelerator.rs).**
Keep shape and source checks, per-head FP64 sum/reciprocal
and FP32 inverse checks, retained slab identity and error order.
Use AVX2 for at least 1,024 elements, requiring source FP
controls for the products. Portable folds otherwise. In B's
release binary both pair checks use YMM `vmulps` and
`vpcmpeqd`; LLVM lowers some QK predicates to floating
comparisons. PV shares the finite scan's `vpmaxud` reduction
but keeps sign bits, rejecting even −0. Batched private prefill
also checks PV inputs; it doesn't materialize both pairs of
output planes. No change to numerical kernels or publication.

**Adjacent GDN recheck.** O = rebuild with
[`5bbae14a` GDN](#cpu-private-gdn-columns--22-dec), the only
source difference in the crates. Same release dependencies;
rebuilt CPU and Qwen with rustc for O. Run A–O–O–A on raw
prompts. First and last pairs compare whole processes, not
the same input in cache. Means in ms per call, CPU includes
spinning, delay in runnable thread-seconds per 64 calls.

| IDs | Order | Decode O / A | CPU O / A | Delay O / A |
|---:|---|---:|---:|---:|
| 1,024 | A–O | 26.40 / 26.50 | 77.81 / 88.36 | 1.39 / 0.68 |
| 1,024 | O–A | 26.50 / 23.35 | 86.29 / 82.73 | 0.80 / 0.23 |
| 2,053 | A–O | 29.93 / 25.58 | 96.31 / 89.89 | 0.93 / 0.25 |
| 2,053 | O–A | 26.03 / 28.50 | 88.03 / 92.28 | 0.52 / 0.87 |
| 8,192 | A–O | 34.22 / 30.50 | 110.97 / 112.75 | 1.12 / 0.06 |
| 8,192 | O–A | 30.55 / 30.83 | 113.29 / 113.42 | 0.03 / 0.09 |

- A won 5/6 medians, 3/6 means and 2/6 CPU comparisons.
  At 8K with little delay, busy cores averaged 3.71 / 3.68.
  Raw prefill won only once; the winner always had less delay.
  At 8K A took 28.08 / 30.94 s vs 27.65 / 27.47 for O.
  The in-place loop still has 135 vs 134 instructions per
  128-wide column, 16 packed multiplies and 48 packed FMAs
  each. This isn't the private proposal measured in decode.
- At Long A won both prefills and both decode means. O took
  98.10 and 67.49 ms/call vs 42.52 and 43.14 for A. But O's
  decode delays were 6.83 and 5.98 s vs 0.50 and 0.41.
  Neither these wins nor the earlier losses isolate GDN.

**Release.** Raw IDs in one process per arm, formatted Long
separately. A → H → B then B → H → A per length, with the
extra GDN controls above (Long A–O and O–A) and diagnostic
runs between timings. No overlapping builds or timings of ours.
128-token Rust prefill slices. Decode = mean wall per forward
including publication, excluding greedy selection and capture.
Same CPU and delay units as above.

| IDs | Order | Prefill s A / B / H | Decode ms A / B / H | CPU ms A / B | Delay A / B |
|---:|---|---:|---:|---:|---:|
| 1,024 | Forward | 3.39 / 2.53 / 3.26 | 26.50 / 23.86 / 20.26 | 88.36 / 79.50 | 0.68 / 0.61 |
| 1,024 | Reverse | 2.72 / 3.06 / 3.41 | 21.27 / 25.62 / 20.45 | 78.00 / 84.95 | 0.04 / 0.70 |
| 2,053 | Forward | 5.86 / 5.18 / 6.80 | 25.58 / 23.08 / 20.70 | 89.89 / 84.28 | 0.25 / 0.07 |
| 2,053 | Reverse | 5.20 / 6.12 / 6.89 | 22.65 / 24.40 / 20.58 | 82.74 / 85.20 | 0.05 / 0.35 |
| 8,192 | Forward | 28.08 / 27.04 / 37.92 | 30.50 / 31.35 / 27.91 | 112.75 / 116.22 | 0.06 / 0.05 |
| 8,192 | Reverse | 28.29 / 27.98 / 35.21 | 31.27 / 33.06 / 27.14 | 114.97 / 117.77 | 0.09 / 0.36 |
| 16,389 | Forward | 74.86 / 84.95 / 110.64 | 42.52 / 57.44 / 37.01 | 151.04 / 182.52 | 0.50 / 1.82 |
| 16,389 | Reverse | 85.93 / 106.42 / 99.76 | 43.14 / 41.26 / 46.41 | 154.29 / 153.60 | 0.41 / 0.05 |

- B vs A: 4/8 prefills and combined times, 3/8 decode means,
  first calls, p95s and CPU means, 4/8 medians. Delay favored
  the faster build for all prefills and seven decode means.
  At Long B's prefill delay rose from 5.52 to 20.43 s and
  16.81 to 63.63 s. B also spent 18.39 and 28.16 more CPU s.
  Don't subtract summed delay from wall time.
- At 8K B lost both decode means and used 3.47 / 2.80 more
  CPU ms/call, even with slightly less delay forward. Medians
  changed by −0.10 / +1.18 ms. Keep the measured scan wins;
  recheck 8K decode and Long prefill under comparable load.
  No consistent whole-call gain. Including prefill and capture,
  B retired ~0.2% fewer user instructions on raw runs and
  ~0.36% fewer at Long. No perf throttling reported; user
  cycles per task-clock ns ranged from 3.23 to 3.44.
- Against H, B won prefill and combined time in 7/8 but only
  reverse Long on decode. B averaged 3.18–3.72 busy cores in
  feedback vs H's ~4. H also varied (37.01 → 46.41 ms at
  Long despite negligible delay). Not serving measurements.

**Parity and recovery.** Every release order, GDN control
and diagnostic matched A bit for bit on all 65 × 248,320
FP32 logits per prompt and all 64 greedy IDs. Rust also
matched all 42 domains after prefill, +1 and +64. Cancelled
B during the chunk after 128 / 128 / 8,064 / 16,256 IDs.
Position, root, fingerprint and domain bits stayed intact;
restore rejected stale commits. Retry through +64 matched A.
Recovery overlapped checks and isn't used for timing.

**Private-network checks.** Core, CPU and Qwen3.5: strict
all-target Clippy, 76 focused debug tests (three ignored)
and 597 release library tests (14 ignored) passed. Includes
signed-zero tails, overflow despite matching product bits,
invalid exponentials with in-range probabilities and retained
slab identity. Both ignored Qwen root and portable checkpoint
tests passed separately on the original 0.8B and 2B. Seven
real-model tests and `scripts/check.sh --phase source` passed.
No full workspace, serving or GPU qualification.

## CPU private GDN columns — 22 Dec

L5, cached Unsloth Qwen3.5 0.8B Q4_K_M. [Four physical
cores, FP32 KV](#cpu-single-reader-attention--21-dec).
A = `5bbae14a`. H = Haswell-only llama.cpp 1.1.1.

**Work per feedback call.** GGML `ops.cpp` copies a head
before decay. vLLM CPU `35e920d` `sgl-kernels/fla.cpp`
reads the prior for prediction and again for the update;
different layout and reduction order. A already avoids a serial
copy or clear. Its workers decay 18 × 16 complete 64 KiB
matrices into proposal storage. The release AVX2 code then
calls a variable-width closure for each of 36,864 columns.

**Matched proposals.** Each live prior and input row goes
through four schedules. Rotate 0, 1, 3, 2 modulo four by
layer and step. Compare all returned state and output bits,
retain the first result. First visits: 288 banks per arm per
prompt, scaled to 18 banks/token. Paired comparisons: sum each
arm's 18 visits on the same token, 64 pairs per prompt. Later
visits see a warmer prior and different allocator reuse.
Comparisons and result disposal outside timers.

- W: decay the full head, then update at fixed width.
- F: take one 128-word local column, combine decay and K dot,
  then rank-one update and Q dot. Store the final column.
- I: decay straight into each destination column before the dots.
  All three specialize 128 on AVX2/FMA.

First-visit means, ms/token. Parallel wall includes head
scheduling, computation, output and completed-state checks.
Full adds serial checks and allocation. Last columns: paired
median full change vs A and wins.

| IDs | Parallel A / W / F / I | Full A → F | CPU A → F | Δ W | Δ F | Δ I |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 1.42 / 1.29 / 1.17 / 1.19 | 2.26 → 2.01 | 6.17 → 5.15 | −0.148 (53) | −0.255 (64) | −0.221 (63) |
| 2,053 | 1.31 / 1.18 / 1.05 / 1.07 | 2.21 → 1.95 | 5.86 → 4.81 | −0.122 (52) | −0.254 (64) | −0.224 (63) |
| 8,192 | 1.26 / 1.15 / 0.98 / 1.02 | 2.09 → 1.81 | 5.61 → 4.47 | −0.097 (51) | −0.245 (62) | −0.204 (63) |
| 16,389 | 1.35 / 1.22 / 1.10 / 1.12 | 2.19 → 1.94 | 5.98 → 4.95 | −0.085 (48) | −0.238 (64) | −0.210 (62) |

- Serial row + prior validation 0.79–0.84 ms, allocation
  0.04–0.07. Summed head time for initialization, arithmetic
  and output checks fell from 2.59–3.03 to 1.52–2.07 ms.
  A includes an extra clock read per head to isolate decay
  (1.39–1.79 ms). Completed-state checks 0.56–0.58 ms summed.
  Parallel wall minus one quarter of summed work stayed near
  0.45–0.52 ms: includes waits, instrumentation and imbalance,
  not a scheduler measurement.

**Register pressure.** The instrumented fixed loops eliminated
the variable-width call but spilled vectors. In a second rotation
retain A and F. Replace W and I with out-of-line fixed-width
columns. One copies the input to the proposal first (a `memcpy`
per column in this build); the other works on a local copy.
Despite fewer stack references, both lost to F in first-visit
means at every length. F won 223/256 and 198/256 paired full
proposal times respectively. Against A, F won 254/256 in the
first rotation and 255/256 in the second. This isolates the
operator; it doesn't measure end-to-end decode.

**B: [shared CPU GDN](../../../../crates/zerogravity-cpu/src/ops/gdn.rs).**
Use F on 128-wide private proposals after the worker's AVX2,
FMA and FP environment checks. Reuse the in-place column
arithmetic: rounded gain, four-register ordered dots with
empty-tail +0 and one rank-one FMA per element. The release
loop has 16 packed multiplies and 48 packed FMAs per column,
with spills but no inner calls. Retain the whole-head path for
other proposals, the prior check before allocation and the
output and completed-matrix checks before publication. No
provider, trace, unique-bank or prefill policy change.

**Release.** A → H → B, B → H → A per prompt. Raw
1,024 / 2,053 / 8,192 IDs, formatted 16,389-ID Long, 64
greedy feedback calls. Same cached source and four physical
cores. No overlapping builds or benchmarks of ours. In the
instrumented runs every prompt made 18 × 64 private proposals
during decode and none during prefill. The shared in-place
128-wide loop still executes during prefill (134 → 135
instructions per column in the two release binaries).

Decode includes publication, not greedy selection or output
capture. CPU ms/call includes spinning. Delay = summed runnable
thread-seconds over 64 steps. First A and H ran before the
diagnostics and B build. Host contention changed materially.

| IDs | Order | Prefill s A / B / H | Decode ms A / B / H | CPU ms A / B | Delay A / B |
|---:|---|---:|---:|---:|---:|
| 1,024 | Forward | 2.39 / 2.50 / 3.03 | 22.52 / 23.47 / 19.79 | 81.20 / 82.21 | 0.14 / 0.31 |
| 1,024 | Reverse | 2.99 / 3.69 / 3.39 | 23.49 / 36.60 / 20.92 | 83.61 / 101.57 | 0.20 / 2.17 |
| 2,053 | Forward | 4.94 / 5.16 / 6.38 | 23.17 / 22.82 / 20.57 | 84.57 / 83.65 | 0.05 / 0.04 |
| 2,053 | Reverse | 5.85 / 11.00 / 7.74 | 25.74 / 28.99 / 24.42 | 90.05 / 90.46 | 0.32 / 1.16 |
| 8,192 | Forward | 25.28 / 26.39 / 33.34 | 30.53 / 31.24 / 27.25 | 112.93 / 114.16 | 0.06 / 0.14 |
| 8,192 | Reverse | 33.12 / 45.44 / 39.72 | 36.34 / 40.18 / 37.68 | 127.47 / 107.25 | 0.43 / 2.77 |
| 16,389 | Forward | 70.57 / 73.08 / 92.00 | 40.91 / 41.48 / 37.46 | 151.97 / 153.70 | 0.05 / 0.10 |
| 16,389 | Reverse | 105.17 / 74.47 / 94.49 | 52.06 / 45.14 / 36.97 | 160.88 / 162.20 | 2.04 / 0.39 |

- B won only 2/8 decode means vs A and 1/8 prefill and combined
  runs. The two decode wins and the single prefill win coincide
  with lower runnable delay; the losses coincide with higher
  delay. At Long in reverse, A had 43.72 vs B 6.31 thread-s of
  prefill delay. At 8K in reverse, A had 6.38 vs B 37.40.
  CPU time also varied. Do not subtract summed delay from wall
  or attribute these changes entirely to contention.
- H won all eight decode means. B beat H on prefill and combined
  time in all forward runs and only Long in reverse. Forward,
  B's decode gap to H was 3.68 / 2.24 / 3.99 / 4.02 ms.
  The CPU difference divided by four was 0.77 / 0.25 / 1.30 /
  1.05 ms. The remainder includes serial work and waits; this
  is occupancy accounting, not attribution.

**Adjacent raw runs.** Continue from the last A above, then
run B, B, A. First pair reuses reverse A, not independent.

| IDs | Order | Prefill s A / B | Decode ms A / B | CPU ms A / B | Delay A / B |
|---:|---|---:|---:|---:|---:|
| 1,024 | A–B | 2.99 / 3.44 | 23.49 / 27.64 | 83.61 / 90.84 | 0.20 / 0.74 |
| 1,024 | B–A | 2.78 / 2.66 | 25.02 / 23.37 | 86.48 / 82.51 | 0.38 / 0.26 |
| 2,053 | A–B | 5.85 / 6.19 | 25.74 / 25.04 | 90.05 / 87.52 | 0.32 / 0.31 |
| 2,053 | B–A | 6.01 / 5.57 | 24.15 / 25.76 | 86.84 / 88.60 | 0.15 / 0.44 |
| 8,192 | A–B | 33.12 / 28.54 | 36.34 / 30.94 | 127.47 / 114.02 | 0.43 / 0.08 |
| 8,192 | B–A | 37.91 / 30.01 | 59.18 / 43.88 | 168.86 / 133.93 | 2.80 / 1.87 |

- B won four adjacent decode means and four prefills, again
  matching the direction of runnable delay. Even consecutive
  B runs varied from 30.94 to 43.88 ms at 8K. Across release
  processes user cycles per task-clock ns ranged 3.10–3.62.
  No perf throttling reported.
- Keep the measured private-column improvement. No consistent
  whole-token gain. Recheck the losses under comparable load
  before attributing them to the change.
- Next: the release QK output check still uses XMM `cmpneqps`
  and `cmpordps` for dots and scores. The softmax scaled-pair
  check uses XMM integer comparisons. Measure these and the PV
  probability check before changing them. Keep all output planes.

**Parity.** Both release orders, adjacent repeats and both
diagnostics matched A: 65 × 248,320 FP32 logits bit for bit,
64 greedy IDs and, for Rust, all 42 domains after prefill,
+1 and +64. B cancelled during the chunk following 128 /
128 / 8,064 / 16,256 IDs respectively. Position, root,
fingerprint and domain bits stayed intact. After restore,
commit rejected the stale draft. Retry through +64 matched A.
Recovery ran alongside checks, not for timing.

**Private-network checks.** Core, CPU and Qwen3.5: strict
all-target Clippy, 64 focused debug tests (six ignored) and
596 release library tests (14 ignored) passed. Includes
grouped heads with distinct decays against in-place updates,
nonfinite prior precedence and overflow under a zero query.
Both ignored Qwen tests passed separately on original 0.8B
and 2B (root rollback and portable checkpoint import).
Seven real-model tests and `scripts/check.sh --phase source`
passed. No full workspace, GPU or serving qualification.

## CPU serial finite checks — 22 Dec

L5, cached Unsloth Qwen3.5 0.8B Q4_K_M,
[four physical cores, FP32 KV](#cpu-single-reader-attention--21-dec).
A = `0bf48290`. H = Haswell-only llama.cpp 1.1.1.

**Recheck the [prefill losses](#cpu-exclusive-kv-append--22-dec).**
Instrument one Rust binary. C uses the `d0304580` byte walk and
cloned draft, T counts uniform rows and transfers KV lists.
Both use A's math and publication. Run every raw chunk both ways
in independent sessions. First visits C T T C T C C T; invert
in a second run. Compare final logits, root counts and all
domains. At Long, replay 32 full chunks in the second half
from snapshots, 16 per order. Check every replay's state;
snapshot, restore and comparisons outside timing.

Paired median T − C, ms per chunk. Outside = admission, draft
setup and publication including validation/drop. Math includes
worker handoff and any readout. CPU = process time. Last column
restricts to ≤5 ms absolute difference in summed runnable delay.

| IDs | Outside | Math | Full | CPU | Full wins | Wins at ≤5 ms delay difference |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | −0.099 | −4.092 | −4.320 | −2.952 | 11/16 | 5/7 |
| 2,053 | −0.251 | +0.522 | +0.245 | +0.661 | 14/34 | 11/25 |
| 8,192 | −0.975 | +0.054 | −0.799 | −0.658 | 86/128 | 57/76 |
| 16,389 subset | −3.677 | −1.425 | −5.363 | −4.080 | 21/32 | 9/12 |

- T won outside time on 207/210 pairs. Full 8K medians fell
  0.799 / 0.788 ms when T ran second / first. At 2K total
  time rose 14 / 5 ms on ~5 s. No consistent math win.
- Across the 32 Long pairs T saved 309 ms. At offset 16,128
  alone, C had 1.192 vs T 0.002 thread-s of runnable delay.
  Excluding that pair leaves 25 ms saved, **81 ms more** for
  math. Don't infer a 16K throughput gain from these replays.

**Serial state scans.** GGML `ops.cpp` assigns gated-delta work
by sequence × value head, as does vLLM CPU `35e920d`
`sgl-kernels/fla.cpp`. Neither replaces the ordered
[prior and publication checks](#cpu-recurrent-validation--21-dec).
Keep every boundary and the first failing layer.

On each live feedback draft scan the 18 convolution and recurrent
pairs before normal publication validation. Rotate the order
0, 1, 3, 2 modulo four each step: A's floating-point fold, portable
exponent mask, AVX2 mask, AVX2 unsigned max. First-visit means
in ms for distinct steps (32 per method at 1K–8K, 16 at Long).
Last columns compare max with A on the same drafts, all visits.

| IDs | A | Mask | AVX2 mask | AVX2 max | Median Δ ms | Wins |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.973 | 0.919 | 0.903 | 0.785 | −0.217 | 128/128 |
| 2,053 | 0.974 | 0.925 | 0.892 | 0.774 | −0.224 | 128/128 |
| 8,192 | 0.958 | 0.913 | 0.891 | 0.778 | −0.215 | 128/128 |
| 16,389 | 0.972 | 0.917 | 0.892 | 0.793 | −0.217 | 63/64 |

- Max also beat the portable mask 434/448 and AVX2 mask 429/448.
  First visits averaged 0.969 → 0.781 ms vs A. These are scan
  times, not estimates of full-call improvement.
- B = [shared finite check](../../../../crates/zerogravity-core/src/numerics.rs).
  Use the portable mask, or AVX2 max for ≥4 KiB on x86-64
  to amortize dispatch. Shift out the sign; all nonfinite
  encodings compare at or above shifted infinity. Release
  `validate_state` switched from XMM `cmpneqps` + `cmpordps`
  to `pand` + `pcmpeqd` or a guarded call with four YMM
  `vpaddd` + `vpmaxud` accumulators. No manual tail reads.

**Release.** A → H → B, then B → H → A per prompt. First
A and H before the diagnostic and B builds. Fresh sessions; no
overlapping timings or builds of ours. Include publication,
exclude token choice and output capture. CPU ms per call;
delay = summed runnable thread-seconds over 64 steps.

Bracket the reverse raw A with O: the uninstrumented Qwen
sources from `d0304580` built separately with A's Cargo
dependencies and the same driver. The extra slab byte helper in
core is unused by O. This checks the prior implementation, not
a rebuild of the entire historical tree.

| IDs | Order | Prefill s A / B / H | Decode ms A / B / H | CPU ms A / B | Delay A / B |
|---:|---|---:|---:|---:|---:|
| 1,024 | Forward | 2.35 / 2.32 / 3.01 | 22.08 / 21.69 / 20.13 | 79.56 / 79.04 | 0.06 / 0.08 |
| 1,024 | Reverse | 2.49 / 2.47 / 3.14 | 22.01 / 22.50 / 19.91 | 79.04 / 79.73 | 0.08 / 0.26 |
| 2,053 | Forward | 4.89 / 4.81 / 6.50 | 23.66 / 23.56 / 20.98 | 84.98 / 85.93 | 0.07 / 0.08 |
| 2,053 | Reverse | 5.19 / 5.08 / 6.64 | 24.37 / 22.82 / 21.08 | 80.75 / 83.69 | 0.59 / 0.05 |
| 8,192 | Forward | 25.49 / 25.64 / 33.19 | 30.83 / 30.86 / 27.62 | 112.78 / 114.20 | 0.06 / 0.05 |
| 8,192 | Reverse | 27.35 / 26.44 / 34.62 | 31.26 / 30.52 / 27.22 | 113.78 / 113.29 | 0.10 / 0.03 |
| 16,389 | Forward | 71.46 / 70.61 / 91.68 | 41.21 / 41.35 / 36.82 | 151.99 / 153.03 | 0.06 / 0.05 |
| 16,389 | Reverse | 73.55 / 71.51 / 91.95 | 42.30 / 41.94 / 36.71 | 154.22 / 154.44 | 0.11 / 0.12 |

- O / A / O prefill seconds: 2.507 / 2.491 / 2.481 at 1K,
  5.063 / 5.188 / 5.011 at 2K, 26.907 / 27.353 / 26.562 at 8K.
  A also used more prefill CPU at 2K and 8K. At 8K A decoded
  faster (33.21 / 31.26 / 33.06 ms) but lost prefill + 64.
  The separate-build losses are real; matched chunks did not
  reproduce a penalty of that size from moving the lists.
  Both B runs beat both O runs on 8K prefill; 2K split.
  Keep one append policy. The remaining difference is unexplained.
- B beat A on prefill 7/8 and prefill + 64 calls 6/8. Forward
  8K lost both; reverse 1K lost the combined comparison by 9 ms.
  First decode improved in all eight comparisons but mean decode
  won only five. CPU per call rose in six. Only 2K won both
  means, with far less runnable delay in reverse.
- At 8K p95 rose 32.34 → 34.67 ms then fell 34.32 → 32.81.
  Long prefill won both with **more** runnable delay
  (2.35 → 2.61 and 3.38 → 4.22 thread-s). Whole-process
  instructions including audits fell 3.5% raw and 2.9% Long.
  User cycles/task-clock ns 3.41–3.59 for A/B. No perf
  throttling reported. No uniform decode gain.
- B beat H on prefill and prefill + 64 every time. H won
  every decode comparison. Long averaged 41.64 vs 36.77 ms.
  Direct CPU only, not serving.

**Parity.** Both release orders including H, the O runs and
diagnostics matched A bit for bit: 65 × 248,320 FP32 logits
and 64 greedy IDs. Rust matched all 42 domains after prefill,
+1 and +64. We cancelled B during the chunk following 128 /
128 / 8,064 / 16,256 IDs respectively. Position, root,
fingerprint and domain bits stayed intact. After restore,
commit rejected the stale draft. Retry through +64 matched A.
Recovery ran alongside checks, not for timing.

**Private-network checks.** Core, CPU and Qwen3.5: strict
all-target Clippy, 43 focused debug tests and 595 release
library tests passed (14 ignored). Both ignored Qwen tests
passed separately on the original 0.8B and 2B: root rollback
and portable checkpoint import. Seven real-model tests and
`scripts/check.sh --phase source` passed. No full workspace
gate, GPU or serving qualification.

## CPU exclusive KV append — 22 Dec

L5, cached Unsloth Qwen3.5 0.8B Q4_K_M.
[Four physical cores, FP32 KV](#cpu-single-reader-attention--21-dec).
A = `d0304580`; H = Haswell-only llama.cpp 1.1.1.

**State costs.** Instrument A's full `forward` on the four live
prompts. Mean wall ms per call, 64 greedy steps, no replays.
Clone includes KV and recurrent handle copies. Handoff combines
entry and return. Publish includes validation, root replacement
and release of the previous payload. Outside = total less
`forward_token`, including the logits finite check.

| IDs | Admit | Clone | Of which KV | Handoff | Validate state | Replace/drop | Publish | Outside |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.014 | 0.143 | 0.077 | 0.046 | 1.054 | 0.140 | 1.202 | 1.467 |
| 2,053 | 0.023 | 0.215 | 0.148 | 0.044 | 1.061 | 0.251 | 1.320 | 1.663 |
| 8,192 | 0.101 | 1.381 | 1.311 | 0.054 | 1.135 | 1.254 | 2.397 | 4.009 |
| 16,389 | 0.290 | 3.943 | 3.868 | 0.085 | 1.489 | 3.378 | 4.876 | 9.282 |

- At Long, the first call spent 4.26 ms copying KV handles
  and 5.76 ms replacing the old root. Medians: 3.59 and 3.37.
  Recurrent handle copies averaged 0.027–0.032 ms across lengths.
  Timers add overhead. Long saw 2.145 runnable thread-seconds
  in the decode loop and averaged 74.21 ms vs 49.90 uninstrumented.
  Do not subtract the measured components from release latency.
- llama.cpp `llama-kv-cache.cpp` prepares slots with a recovery
  stack for the affected cells. vLLM `35e920d` counts blocks
  before allocation; CPU attention uses slot mappings and
  block tables. Neither requires Rust to change the row layout
  or replace independent proposals with a mutable shared cache.

**B.** Six full attention layers hold 196,668 immutable K/V
row handles at 16,389 IDs. Stop visiting each handle to count
bytes, clone the draft and release the old list on every step.

- [Uniform slabs](../../../../crates/zerogravity-core/src/accelerator.rs)
  charge logical rows × validated width, even for shared rows.
  Saturating byte counts cannot wrap under the 1 GiB admission
  limit. Growth and context checks still precede preparation.
- [Exclusive append](../../../../crates/zerogravity-model-qwen35/src/lib.rs)
  lends the lists to one private draft for immediate forward
  or transactional prefill. Only append; truncate both suffixes
  to the original position on error, cancellation or unwind.
  Keep recurrent copy-on-write and the imported lease. Validate
  before swapping and committing through the session authority.
  Snapshots, traces returning drafts and `next_logits` still
  own separate lists. No arithmetic or provider change.

**Release.** Per prompt, A → H → B then B → H → A. First
A and H before instrumentation and B's build. Fresh sessions;
no overlapping builds or timings of ours. Mean wall and process
CPU ms per full feedback call, including publication. Delay =
summed runnable thread-seconds over the 64-step loop. Greedy
selection, snapshots and output capture outside timed calls.

| IDs | Order | Prefill s A / B / H | Decode ms A / B / H | CPU ms A / B | Delay A / B |
|---:|---|---:|---:|---:|---:|
| 1,024 | Forward | 2.43 / 2.63 / 3.15 | 22.59 / 22.38 / 21.12 | 80.84 / 80.07 | 0.03 / 0.10 |
| 1,024 | Reverse | 2.48 / 2.60 / 3.18 | 22.54 / 24.28 / 20.41 | 80.83 / 85.38 | 0.05 / 0.20 |
| 2,053 | Forward | 5.06 / 5.20 / 6.89 | 25.52 / 23.44 / 22.43 | 83.76 / 84.75 | 0.59 / 0.05 |
| 2,053 | Reverse | 5.17 / 5.68 / 6.78 | 24.24 / 25.65 / 20.99 | 86.17 / 90.23 | 0.05 / 0.13 |
| 8,192 | Forward | 27.18 / 28.43 / 37.24 | 38.31 / 39.77 / 31.54 | 124.20 / 134.61 | 0.72 / 0.77 |
| 8,192 | Reverse | 27.41 / 28.34 / 34.72 | 33.01 / 31.57 / 28.59 | 116.98 / 115.24 | 0.05 / 0.08 |
| 16,389 | Forward | 70.19 / 79.06 / 90.57 | 49.90 / 45.81 / 37.39 | 161.73 / 160.76 | 0.67 / 0.53 |
| 16,389 | Reverse | 74.75 / 74.33 / 95.21 | 47.18 / 49.05 / 37.43 | 160.61 / 180.35 | 0.08 / 0.12 |

- Decode means split at **every** length. Long first tokens
  improved 52.78 → 43.50 / 47.99 → 40.73 ms. In reverse B
  went from 42.2–42.3 ms per call in the first two eight-step
  blocks to 53.7–54.8 in blocks 4–6 (199–203 CPU ms), then
  44.2 in the last block. Little runnable delay in that order.
  At 8K p95 improved both ways but mean CPU across orders rose
  3.6%. At 2K CPU rose both times.
- B lost prefill and prefill + 64 calls to A **seven of eight**
  times. Prefill also used more CPU and had more runnable delay
  on all seven losses. At Long, delay rose 2.85 → 7.08 thread-s
  then fell 4.80 → 4.46. No perf throttling reported. Whole
  process user cycles/task-clock ns: A 3.39–3.66, B 3.37–3.48.
  Neither delay nor these counters isolate the cause.
- B beat H on prefill and prefill + 64 calls all eight times.
  H won every decode comparison. Long means B 47.43 vs H
  37.41 ms. Direct CPU only; no serving speed claim.

**Within one Long run.** Instrument B. C clones the lists;
T transfers them. Both count uniform rows and run identical
math. Compare adjacent inputs, not replays of the same input.

- Prefill: repeat C T T C T C C T, balancing mean position and
  slot in each 512-ID batch across the 128 full 128-ID chunks.
  Both use the same publication guard. Include the last five
  IDs in parity, not timing pairs.
- Decode: repeat C T T C on 64 greedy steps. C uses public
  commit, T uses private publication. Setup includes admission
  for decode only. Run includes worker entry/return and logits
  checks. Publish includes validation and old-root release.

| Mean ms, C → T | Setup | Run | Publish | Complete | Paired median Δ | T wins |
|---|---:|---:|---:|---:|---:|---:|
| Prefill chunk | 1.409 → 0.003 | 603.52 → 612.05 | 2.486 → 1.218 | 607.41 → 613.27 | +1.47 | 30/64 |
| Feedback call | 2.827 → 0.005 | 43.43 → 41.78 | 3.654 → 1.052 | 49.92 → 42.84 | −6.71 | 32/32 |

- Feedback setup + publication fell 6.48 → 1.06 ms, winning
  all pairs. Whole-call median deltas −6.76 ms when T ran
  first, −6.61 when second. CPU 164.13 → 157.24 ms, 30/32
  wins. Keep exclusive reuse for this measured reduction;
  don't apply that delta to uninstrumented release timings.
- Prefill setup + publication fell 3.89 → 1.22 ms (63/64),
  but run time rose more. Including both, T won only 6/16
  balanced eight-chunk blocks. Summed runnable delay 5.92
  thread-s for the prefill. **Prefill loss unresolved.** Check
  matching chunks at comparable load before attributing the
  difference or selecting a separate prefill policy.

**Parity.** All four lengths, both orders and diagnostics:
every FP32 logit bit (65 × 248,320) and all 64 choices matched
A, including H. Rust matched all 42 state domains after prefill,
+1 and +64. Cancel B during the slice after 128 / 128 / 8,064 /
16,256 IDs. Root, position, fingerprint and domain bits intact;
after restore, stale draft refused. Retry and feedback exact.
Cancellation ran alongside qualification, not for timing.

**Private-network checks.** Strict all-target Clippy and 594
release library tests passed across core, CPU and Qwen3.5
(14 ignored). Ran both ignored Qwen tests separately: original
0.8B/2B partial append rollback, late cancellation, root and
snapshot authority, portable checkpoint import. Seven real-model
tests passed, including chunk equivalence, traces, replay,
recurrent proposal rejection and provider failures.
`scripts/check.sh --phase source` passed. Not the full gate;
no GPU run.

## CPU mid-width K rows — 22 Dec

L5, cached Unsloth Qwen3.5 0.8B Q4_K_M.
[Same four-core protocol](#cpu-single-reader-attention--21-dec).
A = `78e9dbbd`, H = Haswell-only llama.cpp 1.1.1. GGML
`ggml-cpu.c` and vLLM `35e920d` CPU WNA16 still use the
[output partitions reviewed here](#cpu-packed-sibling-rows--22-dec).
WNA16 is not a Q8_K arithmetic control.

**Recheck the three Long losses.** In one diagnostic binary,
run eight complete `next_logits` drafts per token on the same
unchanged root. Check every logit and all 42 state domains
(shared immutable rows or equal bits). Commit only the first.
Visit offsets 0, 1, 7, 2, 6, 3, 5, 4 modulo eight. Rotate
the first schedule one place per step. Reverse that rotation
at Long. Time through validation, not commit, comparison or
drop. Process CPU includes spinning.
Delay = runnable thread-seconds summed over calls, not wall time.

- O = old narrow schedule (32 KiB minimum, no hints, check
  after join). A = local 128 KiB ranges, T1 four rows ahead.
  Two controls: A without hints, or with 32 KiB ranges.
  Four other arms keep A and vary the wider rows below.
- Mean ms over 64 matched 16,389-ID feedback steps.
  Siblings include packing and joins. Attention and recurrent
  work exclude their output projections. Host includes draft
  creation, worker entry/exit and validation. Draft totals
  include 0.66–0.69 ms of other forward work.

| Rotation | Arm | Siblings | Recurrent | Attention | Outputs | Readout | Host | Draft | CPU | Delay |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Forward | O | 8.89 | 5.37 | 28.36 | 4.08 | 6.56 | 4.70 | 58.64 | 178.02 | 1.47 |
| Forward | A | 8.69 | 5.68 | 29.35 | 4.31 | 6.71 | 4.74 | 60.17 | 177.27 | 1.90 |
| Reverse | O | 8.40 | 5.76 | 27.41 | 3.77 | 6.54 | 4.33 | 56.88 | 182.74 | 0.62 |
| Reverse | A | 7.95 | 5.63 | 26.56 | 3.67 | 6.53 | 4.23 | 55.23 | 180.57 | 0.35 |

- A won sibling time on 50 and 55 of 64 tokens. Paired
  median changes −0.285 / −0.169 ms; first-visit means
  9.19 → 8.31 / 8.56 → 8.23 ms. A beat no hints on 54/64
  in both rotations. Against 32 KiB with hints the advantage
  was smaller (34 / 41 wins).
- Whole draft: 34 / 39 wins, paired medians −0.162 / −0.169 ms.
  The forward mean loss concentrated in steps 25–32: +13.50 ms
  per draft, including +6.48 attention (+2.21 QK, +3.99 PV),
  +2.06 siblings and +2.02 recurrence, with +35.45 ms summed
  runnable delay. The same block reversed to −1.53 ms.
  With absolute delay differences ≤2 ms, median draft deltas
  were −0.492 / −0.145 ms (19 / 30 pairs). No repeatable
  downstream penalty isolated. Keep A; this does not explain
  away the earlier uninstrumented losses.

**Wider rows.** Change all 48 output projections together
(93.93 MB/token). Compare local 128 KiB ranges without hints
and T1 two rows ahead at 32 / 64 / 128 KiB. M = six Q4_K
attention and 18 Q5_K GDN outputs (1,152 / 1,408 B per row).
D = 24 FFN down (2,016 / 2,940 B). Paired median deltas vs A, ms.
First visits are means of eight distinct tokens per schedule,
not matched pairs.

| IDs | M no hint | M T1 32 / 64 / 128 | M wins at 128 | M first A → T1 128 | D T1 128 |
|---:|---:|---:|---:|---:|---:|
| 1,024 | −0.021 | −0.136 / −0.247 / −0.231 | 44 | 2.519 → 2.256 | −0.281 |
| 2,053 | −0.023 | +0.034 / −0.092 / −0.168 | 44 | 1.812 → 1.817 | −0.152 |
| 8,192 | −0.017 | −0.052 / −0.051 / −0.059 | 49 | 1.577 → 1.557 | −0.032 |
| 16,389 | −0.036 | −0.029 / −0.048 / −0.108 | 49 | 1.746 → 1.474 | −0.082 |
| 16,389 reverse | +0.020 | −0.007 / −0.023 / −0.019 | 40 | 1.433 → 1.443 | +0.032 |

- M at 128 KiB won 226/320 pairs and 34/40 eight-step blocks.
  Median improved whether visited earlier or later than A.
  M still won 64/90 pairs with ≤2 ms difference in summed
  runnable delay. Only six and seven such pairs at 1K and 2K.
  D won only 18/64 on the quieter Long repeat. All 48 together
  lost 0.021 ms there (paired median). Do not extend to D.
- B = [shared x86-64 selector](../../../../crates/zerogravity-cpu/src/source.rs).
  Extend A to unscaled Q4_K/Q5_K/Q6_K rows over 1 KiB through
  1.5 KiB with two-row T1 (≤3 KiB). On this model that adds
  only M, 33,030,144 B per token. No changes to arithmetic,
  activation packing, scale binding or large-matrix readout.

**Release.** A → H → B, then B → H → A, per prompt.
First A and H before diagnostics and B's build, not adjacent
to B. No overlapping timings or builds of ours. Fresh sessions.
Mean wall and process CPU ms per full feedback call including
publication, delay over the 64-step loop. Greedy selection
and diagnostic output capture outside the timed calls.

| IDs | Order | Prefill s A / B / H | Decode ms A / B / H | CPU ms A / B | Delay A / B |
|---:|---|---:|---:|---:|---:|
| 1,024 | Forward | 2.45 / 2.49 / 3.22 | 22.70 / 23.42 / 19.87 | 80.81 / 81.95 | 0.09 / 0.17 |
| 1,024 | Reverse | 2.54 / 2.47 / 3.16 | 22.64 / 22.52 / 19.82 | 80.87 / 80.65 | 0.07 / 0.04 |
| 2,053 | Forward | 5.12 / 5.70 / 6.65 | 24.77 / 34.90 / 21.19 | 85.85 / 104.69 | 0.20 / 1.46 |
| 2,053 | Reverse | 5.47 / 5.13 / 6.71 | 24.21 / 24.04 / 20.49 | 85.83 / 85.47 | 0.07 / 0.06 |
| 8,192 | Forward | 26.96 / 28.05 / 34.86 | 33.50 / 35.42 / 27.20 | 117.67 / 121.78 | 0.11 / 0.27 |
| 8,192 | Reverse | 27.17 / 27.72 / 34.45 | 35.02 / 33.32 / 27.98 | 113.26 / 116.36 | 0.80 / 0.15 |
| 16,389 | Forward | 74.44 / 73.59 / 92.87 | 51.65 / 47.54 / 37.58 | 168.70 / 160.22 | 0.56 / 0.15 |
| 16,389 | Reverse | 80.07 / 72.66 / 95.29 | 56.80 / 46.93 / 39.75 | 184.47 / 160.33 | 0.60 / 0.10 |

- At Long, B beat A on mean, median, p95 and process CPU in
  both orders. P95 fell 71.82 → 50.57 / 66.59 → 49.42 ms.
  B also had less runnable delay both times. The 12.9% lower
  two-run mean is **not** an isolated selector gain.
- At 1K–8K, B lost the forward order on mean, median and p95
  and won the reverse. The 2K loss included 1.46 vs 0.20
  thread-seconds of delay. At 8K B used more CPU both times
  and prefill plus 64 calls took longer than A both times.
  No perf throttling reported; A/B user cycles per task-clock
  ns ranged from 3.39 to 3.59 over whole processes.
- B beat H on prefill and prefill plus 64 calls in all eight
  comparisons. H won every decode comparison. At Long B averaged
  47.23 vs H 38.67 ms per token. No serving speed claim.

**Isolate B after the split orders.** Same draft protocol,
only A and B, alternating first visit every token. Leave FFN
down on A. Paired medians for M fell even when B went second.
First-visit means cover 32 steps per arm. Times in ms.

| IDs | M first A / B | M paired Δ | M wins / 64 | Draft mean A / B | CPU mean A / B |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 1.581 / 1.447 | −0.109 | 48 | 29.30 / 28.93 | 93.41 / 95.43 |
| 2,053 | 1.561 / 1.489 | −0.058 | 44 | 29.50 / 29.35 | 97.35 / 96.42 |
| 8,192 | 1.714 / 1.613 | −0.058 | 41 | 39.02 / 38.98 | 130.45 / 130.89 |

- M won 53/77 pairs within 2 ms of summed runnable delay.
  Paired median draft deltas were +0.218 / −0.368 / +0.016 ms;
  the first draft won 159/192 pairs across schedules. Retain
  the small projection gain, not a general decode speedup.
  Next separate admission, draft copying, validation and old
  root release. The Long draft excluded that last cost.

**Verification.** All four prompts in both orders: A, B and H
matched bitwise on 65 × 248,320 F32 logits and all 64 feedback
IDs per prompt. Diagnostics also matched. All 42 Rust domains
agreed after prefill, +1 and +64. Cancellation after 128 /
128 / 8,064 / 16,256 IDs preserved position, root, fingerprint
and domain bits. Restore rejected stale commits; retry replayed
the reference exactly.

Private network: strict all-target Clippy, 101 focused debug
and 592 release library tests (13 ignored in release) across
core, CPU and Qwen3.5, the separate original 0.8B/2B root test,
seven real-model cases and `scripts/check.sh --phase source`
passed. A nonfinite final Q6_K row in a partial range was
rejected under all three schedules. Not the full workspace gate
or a GPU run.

## CPU packed sibling rows — 22 Dec

L5 Ryzen 7 5800H, cached Unsloth Qwen3.5 0.8B Q4_K_M.
[Same four-core protocol](#cpu-single-reader-attention--21-dec).
A = `875d2a98`, H = Haswell-only llama.cpp 1.1.1.

**Question.** A already shares activation packs. Its 48 Q8_K
groups read 216,416,256 logical bytes per token: GDN QKV/gate
(Q5_K/Q4_K), Q/K/V (Q4_K or Q6_K) and gate/up (Q4_K).
Exclude Q8_0 alpha/beta and the tied readout.

- GGML `ggml-cpu.c` normally hands out 64 rows per GEMV task,
  switching to thread partitions for low task counts or NUMA.
  vLLM `35e920d` CPU WNA16 partitions output channels by
  L2 capacity and worker count. Its 16-bit activations and
  four-bit weights do not implement these reductions. Reuse
  Rust's row dots, pool and [readout lookahead](#cpu-streaming-packed-readout--21-dec).
- Rotate eight schedules on each live input. Time allocation
  through worker joins and output checks after packing. Compare
  full results bitwise. Two controls: XOR all weight bytes with
  AVX2 instead of dots; or do all dots cycling through the
  first 64 rows of each matrix. These times are **not additive**.
- First visit: 48 steps per prompt. Six groups per schedule
  per step, balanced over eight steps so each schedule sees
  all 48 groups once. Mean wall ms per token, not
  a sum of repeated passes through warm weights. L = local
  finite checks on 32 KiB whole-row ranges, T = L plus T1
  two rows ahead. C = 128 KiB without hints. D = L with
  Rayon max length two ranges, E = D plus T1.

| IDs | A | L | T | C | D | E | Read | Hot |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 8.248 | 8.364 | 8.091 | 8.354 | 8.249 | 8.146 | 7.972 | 4.155 |
| 2,053 | 14.222 | 14.065 | 15.279 | 13.286 | 13.925 | 13.329 | 12.486 | 11.080 |
| 8,192 | 8.350 | 8.380 | 8.231 | 8.297 | 8.452 | 8.198 | 8.054 | 4.262 |
| 16,389 | 7.633 | 7.657 | 7.515 | 7.632 | 7.669 | 7.562 | 7.441 | 3.886 |

- At 8K the checksum alone cost 96% of A. Hot dots took 51%.
  Across all replay positions C beat A on 55/64 tokens at 8K,
  but only two of six matched first-visit rotations. T won
  five of six on first use. No DRAM counter or cache-hit claim.
- Last 16 steps: measure A's worker leaves first. At 8K, of
  10.22 ms per token, 6.81 ms were inside leaves, 0.92 before
  the first, 0.54 after the last and 1.96 between, averaged
  over four workers. Busiest worker bytes / mean: 1.27 GDN,
  1.45 Q/K/V, 1.30 FFN. Gaps include timer cost, preemption,
  allocation, validation and joins, not just idle time.
- The 2K loop had 21.66 thread-seconds of runnable delay vs
  1.57 / 1.62 / 0.37 at 1K / 8K / Long. Repeating 1K and 2K
  gave 1.12 / 0.82 seconds of delay. A → T fell 8.223 → 8.034
  and 8.153 → 7.713 ms; the 2K read and hot controls fell to
  7.778 and 4.110 ms. Do not treat the first 2K run as scaling.

**One visit per matrix.** Separate diagnostic, no hot replays
or leaf timers. Rotate eight schedules over 64 feedback steps
per length, timing the same region. Every eight-step block
covers all 48 groups exactly once per schedule: same matrices,
different tokens. Mean ms per token. Hints every 64 bytes.
B = T1 four rows ahead with 128 KiB ranges. Process CPU
includes time spent spinning.

| IDs | A | No hint, 128 KiB | T1 two ahead, 32 / 64 / 128 KiB | T0 two / four ahead, 128 KiB | B | CPU A / B |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 7.232 | 7.238 | 7.116 / 7.101 / 7.053 | 7.074 / 7.074 | 7.052 | 29.061 / 28.327 |
| 2,053 | 7.330 | 7.292 | 7.187 / 7.157 / 7.144 | 7.153 / 7.111 | 7.131 | 29.400 / 28.744 |
| 8,192 | 7.475 | 7.451 | 7.360 / 7.324 / 7.301 | 7.299 / 7.316 | 7.268 | 30.375 / 29.600 |
| 16,389 | 7.855 | 7.885 | 7.704 / 7.623 / 7.625 | 7.631 / 7.571 | 7.533 | 30.041 / 28.702 |

- B beat A on wall and process CPU in all 32 blocks. Without
  hints, 128 KiB won only 15 on wall. T0 four ahead won at
  2K but did not justify a separate implementation. Runnable
  delay over 64 calls: 0.16 / 0.16 / 0.07 / 0.78 thread-seconds.
- [Selection](../../../../crates/zerogravity-cpu/src/source.rs):
  unscaled x86-64 GEMV, Q4_K / Q5_K / Q6_K, 512–1,024 B per
  row and 256 KiB to <16 MiB per matrix or source window.
  128–256 whole rows per full range, up to 4 KiB lookahead,
  local finite check. Keep 32 KiB ranges and two-row lookahead
  for ≥16 MiB with rows ≤4 KiB. No change to dots, scales,
  packing, weight layout, provider calls or publication.

**Whole calls.** Uninstrumented release at each length: A → H → B,
then B → H → A, not all adjacent. No overlapping builds or timings
of ours. Mean wall and process CPU ms per decode call. Delay =
runnable thread-seconds summed over 64 calls.

| IDs | Order | Prefill s A / B / H | Decode ms A / B / H | CPU ms A / B | Delay A / B |
|---:|---|---:|---:|---:|---:|
| 1,024 | Forward | 2.87 / 2.76 / 2.97 | 26.60 / 24.95 / 19.60 | 90.53 / 83.20 | 0.40 / 0.51 |
| 1,024 | Reverse | 3.56 / 2.50 / 3.20 | 30.35 / 22.40 / 21.22 | 91.36 / 79.93 | 1.35 / 0.08 |
| 2,053 | Forward | 5.40 / 5.69 / 6.19 | 36.34 / 23.93 / 20.66 | 93.52 / 85.26 | 2.69 / 0.05 |
| 2,053 | Reverse | 7.10 / 5.28 / 7.26 | 31.82 / 25.25 / 21.14 | 103.76 / 87.19 | 0.72 / 0.25 |
| 8,192 | Forward | 25.95 / 28.23 / 33.43 | 35.07 / 33.97 / 28.57 | 119.05 / 117.87 | 0.37 / 0.18 |
| 8,192 | Reverse | 33.63 / 28.85 / 36.39 | 45.26 / 41.71 / 30.26 | 139.21 / 132.87 | 1.29 / 0.91 |
| 16,389 | Forward | 75.49 / 83.44 / 93.12 | 48.37 / 79.20 / 37.11 | 163.38 / 225.23 | 0.21 / 2.28 |
| 16,389 | Reverse | 88.96 / 100.27 / 108.44 | 53.50 / 56.53 / 45.31 | 172.21 / 179.01 | 0.72 / 0.72 |

- Against A, B lowered mean, median and process CPU at 1K,
  2K and 8K in both orders. At 8K p95 rose 40.34 → 41.78 ms
  then fell 72.27 → 52.01. The first 2K baseline saw 2.69
  thread-seconds of runnable delay. Do not attribute the full
  differences to the selector.
- At Long, B lost both orders on mean, median, CPU and p95.
  P95 rose 51.50 → 106.51 and 58.50 → 67.78 ms. The first
  comparison had 0.21 → 2.28 thread-seconds of delay, but
  the reverse lost 3.03 ms per call with similar delay.
  No perf throttling reported. A/B user cycles per task-clock
  ns ranged from 3.26 to 3.63 over whole processes.
- B beat H on prefill in all eight comparisons and on prefill
  plus 64 calls in seven (lost the first 1K). H won all eight
  on decode. No change targeted prefill. No serving claim.
- Adjacent Long repeat, A → B: prefill 81.70 → 78.11 s,
  decode 49.77 → 53.86 ms, CPU 166.22 → 168.10 ms, median
  48.45 → 50.59 ms, p95 57.03 → 65.98 ms. Runnable delay
  0.31 → 1.07 thread-seconds. All three Long comparisons
  lost. Contention varied but does not explain away the loss.
- Retain the bounded selector for the repeated first-visit
  savings and both orders through 8K. Resolve Long before
  widening. GGUF directory check: exactly the 102 sibling
  matrices selected. The 48 remaining output projections
  read 93,929,472 B per token: 1,152 B attention rows, 1,408 B
  GDN rows, and 2,016 / 2,940 B FFN down rows.

**Verification.** B, A and H matched bit for bit at all four
lengths in both orders: 65 × 248,320 F32 logits per prompt
and all 64 feedback IDs. The diagnostic runs and adjacent pair
also matched. All 42 Rust domains agreed at prefill, +1 and
+64. Cancelling B after 128 / 128 / 8,064 / 16,256 IDs left
the root, position, fingerprint and domain bits unchanged.
Restore rejected stale commits and retry matched A.

Private network: strict all-target Clippy, 101 focused debug
and 592 release library tests (13 ignored in release) across
core, CPU and Qwen3.5, the separate original 0.8B/2B root test,
seven real-model cases and `scripts/check.sh --phase source`
passed. Both streaming ranges rejected a nonfinite final row.
Not the full workspace gate. No GPU run.

## CPU sibling GEMV — 21 Dec

L5 Ryzen 7 5800H, cached Unsloth Qwen3.5 0.8B Q4_K_M.
[Same four-core protocol](#cpu-single-reader-attention--21-dec).
A = `844ba441`, H = Haswell-only llama.cpp 1.1.1,
B = shared packs and concurrent sibling projections.

**Schedule.** GGML `ggml-cpu.c` converts the input by block for
each mul_mat and normally partitions GEMV into 64-row chunks.
vLLM `35e920d` groups QKV and gate/up outputs. Its CPU WNA16
partitions output channels for L2 and thread count, but requires
four-bit weights and a different activation contract. Reuse the
existing Rust row kernels without merging or repacking weights.

- [Shared CPU](../../../../crates/zerogravity-cpu/src/source/batch.rs):
  `GgmlBatch::matvec_siblings` binds one input and one direct
  source. Prepare a pack per consecutive encoding run; drop it
  before switching. Within an existing multi-worker pool, let
  siblings split their own output ranges concurrently. Preserve
  each matrix's reduction, scales, finite checks and first
  execution error in input order. No intermediate output copies.
- [Qwen3.5](../../../../crates/zerogravity-model-qwen35/src/host_math.rs):
  a single-row adapter in the same layer traversal. Native
  untraced GGML on unscaled weights only. Keep signed Q8_K
  codes, sums and minimum corrections. No change to providers,
  symbolic recording, traces, scaled model dispatch, reference
  sessions or state publication.
- Per token: 24 FFN gate/up pairs, six Q/K/V triples and 18 GDN
  groups (QKV/gate then alpha/beta). 217,042,944 packed weight
  bytes across 138 matrices. Q4_K/Q5_K/Q6_K use 48 instead of
  102 Q8_K packs, alpha/beta 18 instead of 36 Q8_0 packs.
  Weight traffic here means logical source bytes, not DRAM counters.

**Live inputs.** Separate diagnostic. Compare three schedules
inside each projection group: independent preparations (I),
shared pack only (P), and shared pack with sibling joins (J).
Rotate the order by group and token. Time from matrix binding
through checked outputs, including worker waits, not the outer
role lookup. Compare each result bitwise before proceeding.
First-execution estimates use 16 groups per schedule per token
(8 FFN, 6 GDN, 2 Q/K/V), scaled by three. Different layers,
not repeated measurements of a cold matrix. Means in ms/token:

| IDs | First wall I / P / J | First CPU I / P / J | All positions wall I / P / J |
|---:|---:|---:|---:|
| 1,024 | 9.376 / 9.119 / 8.579 | 33.26 / 32.62 / 30.86 | 7.421 / 7.141 / 6.567 |
| 2,053 | 8.743 / 8.487 / 8.077 | 34.15 / 33.25 / 31.89 | 6.726 / 6.445 / 6.019 |
| 8,192 | 9.027 / 8.754 / 8.380 | 35.17 / 34.24 / 32.87 | 6.868 / 6.609 / 6.165 |
| 16,389 | 9.427 / 9.157 / 8.719 | 35.58 / 34.69 / 33.23 | 7.123 / 6.843 / 6.389 |

- At 8K, I → P first preparations took 0.326 → 0.173 ms;
  dots including splits and joins 7.844 → 7.822 ms;
  output checks 0.246 → 0.245 ms. The larger gain came
  from joining independent projections, not just packing.
- Separate fourth replay of I, timing each worker leaf.
  At 8K, summed leaf wall divided by four was 4.76 ms vs
  7.65 ms in the row kernels. The gap includes dispatch,
  imbalance, join waits and timer overhead; not idle CPU.
- J beat I on wall in 255/256 first-execution estimates and
  on process CPU in all 256. Across all positions J also beat
  P on both measures for every token. The 64-step loops had
  1.59 / 0.14 / 0.11 / 0.77 thread-seconds of runnable delay.
- The first Long diagnostic reached 14,336 IDs before the
  165 s limit interrupted prefill. Rebuilt the same diagnostic
  with one codegen unit as in release. The full Long replay
  above completed under the same limit. Compare schedules
  within a build, not compiler settings across lengths.

**Whole calls.** Uninstrumented release. Per length A → H → B,
then B → H → A, not all adjacent. No overlapping builds or
benchmarks of ours. Mean decode ms for each 64-step loop.
Runnable delay sums thread-seconds over the loop.

| IDs | Order | Prefill s A / B / H | Decode ms A / B / H | Decode CPU ms A / B | Delay A / B |
|---:|---|---:|---:|---:|---:|
| 1,024 | Forward | 2.70 / 2.86 / 3.89 | 28.71 / 24.94 / 22.06 | 82.45 / 85.95 | 1.61 / 0.30 |
| 1,024 | Reverse | 6.37 / 2.65 / 4.81 | 46.54 / 25.25 / 24.85 | 104.13 / 84.60 | 4.41 / 0.46 |
| 2,053 | Forward | 6.27 / 5.61 / 6.98 | 29.93 / 27.07 / 21.65 | 94.38 / 91.33 | 0.95 / 0.43 |
| 2,053 | Reverse | 12.60 / 5.82 / 10.10 | 39.46 / 25.42 / 30.53 | 110.59 / 88.67 | 2.13 / 0.19 |
| 8,192 | Forward | 35.15 / 29.43 / 33.39 | 57.76 / 39.64 / 27.43 | 131.48 / 125.52 | 5.26 / 0.91 |
| 8,192 | Reverse | 44.33 / 46.07 / 51.99 | 48.39 / 50.89 / 34.12 | 138.26 / 143.97 | 1.86 / 2.05 |
| 16,389 | Forward | 77.32 / 76.61 / 92.34 | 48.33 / 51.15 / 38.84 | 161.93 / 163.43 | 0.13 / 0.75 |
| 16,389 | Reverse | 101.79 / 117.08 / 109.33 | 54.99 / 55.54 / 45.16 | 169.67 / 164.11 | 1.06 / 1.68 |

- B beat A at 1K and 2K in both orders. Runnable delay was
  lower in all four wins; process CPU rose on the first 1K.
  At 8K wall, CPU and p95 split (p95 65.76 → 45.89 and
  55.08 → 58.20 ms). At Long the first median fell 47.92 →
  47.54 ms and the reverse median fell 53.14 → 51.72.
  Means rose in both orders with more runnable delay. Long
  p95 rose 52.54 → 65.04 and fell 66.08 → 65.55.
- B beat H for prefill and prefill + 64 calls seven times
  and lost seven on decode. Exceptions: reverse Long prefill
  (50.50 vs 2.13 thread-seconds of runnable delay) and reverse 2K
  decode. Neither establishes parity. No prefill change is
  targeted by the sibling schedule.
- Keep B for repeated first-execution savings on real sibling
  groups and the lower packing count. Independent host load
  varied sharply. Do not assign the full elapsed deltas to
  this change. No perf throttling reported. Whole-process
  A/B user instructions differed by <0.05% in both orders
  (raw prompts together, Long separately). User cycles per
  task-clock ns varied from 2.96 to 3.57 for A/B.
  Recheck 8K and Long with less contention.
  No serving or throughput claim.

**Verification.** B and Haswell-only llama.cpp matched A in both
orders at all four lengths: 65 × 248,320 bit-exact F32 logits
per prompt and all 64 feedback IDs. Completed diagnostics also
matched. All 42 Rust state domains matched A at prefill, +1 and
+64. No cross-engine state comparison. Cancelling B during
prefill after 128 / 128 / 8,064 / 16,256 IDs preserved root,
position, fingerprint and every domain bit. After restore,
stale commits failed and retry matched A.

Private-network checks passed: strict all-target Clippy, 101 focused
debug and 592 release library tests (13 ignored in release) across
core, CPU and Qwen3.5, the separate original 0.8B/2B root test,
seven real-model cases and `scripts/check.sh --phase source`.
The mixed-scale fixture placed each of scaled NVFP4, E4M3 and
Q8_0 between plain Q8_0 projections. All outputs matched with
matrix-local scales. Not the full workspace gate. No GPU run.

## CPU recurrent validation — 21 Dec

L5 Ryzen 7 5800H, cached Unsloth Qwen3.5 0.8B Q4_K_M,
[same four-core protocol](#cpu-single-reader-attention--21-dec).
A = `b4539210`, H = Haswell-only llama.cpp 1.1.1. B splits
recurrent prior and draft checks. C splits only draft checks.

**Where the scans run.** GGML `ops.cpp` and vLLM CPU `35e920d`
`sgl-kernels/fla.cpp` distribute recurrence by sequence and
value head. Neither supplies our ordered draft validation.
One token reads 18 × 1 MiB of recurrent matrices for input
validation, then the same volume of new matrices at publication.
Keep both passes as well as the arithmetic kernel's own checks.

**Prior.** Separate instrumented build. Rotate serial and
64 / 128 / 256 KiB parallel chunks over 64 live calls, 16
different steps per schedule. Sum over 18 layers, ms per
token. Time the scan and then the private decay, head updates
and output checks, including worker waits. Row and coefficient
checks (0.04–0.05 ms) and allocation (0.04–0.07) timed separately.
CPU is process time, including spinning.

| IDs | Prior wall serial / 64 / 128 / 256 KiB | Update serial → 128 | Both wall | Both CPU |
|---:|---:|---:|---:|---:|
| 1,024 | 1.040 / 0.813 / 0.807 / 0.834 | 1.163 → 1.362 | 2.203 → 2.169 | 5.39 → 8.05 |
| 2,053 | 1.013 / 0.812 / 0.987 / 0.819 | 1.536 → 1.329 | 2.549 → 2.316 | 6.78 → 7.63 |
| 8,192 | 1.146 / 0.888 / 0.873 / 0.918 | 1.568 → 1.511 | 2.714 → 2.384 | 6.84 → 8.50 |
| 16,389 | 1.236 / 0.913 / 0.905 / 0.961 | 1.735 → 1.169 | 2.972 → 2.073 | 7.63 → 7.73 |

The last three columns compare serial prior checks with
128 KiB. Head updates stay parallel in all schedules. B uses
128 KiB: lowest mean scan in three of four cases, with lower
median scan + update at all four lengths. At 2K and 8K, 256 KiB
won on combined mean (1.84 and 2.17 ms) but lost at 1K (2.28)
and trailed 128 KiB at Long (2.23). Queue delay across the
instrumented 64-step loops was 0.44 / 0.52 / 0.93 / 0.95
thread-seconds. Don't infer a context threshold.

Within complete four-step rotations aligned to absolute position,
128 KiB beat serial wall in 61/62 prior scans and 50/62 scans
plus updates, but won just 7/62 on combined CPU. Median combined
wall deltas: −0.28 / −0.37 / −0.63 / −0.70 ms. Different
tokens; compare uninstrumented trajectories separately.

**Draft.** Same diagnostic. Each layer check includes geometry
and either both finite scans or KV coverage. Run both schedules
on the same draft, alternating which goes first in balanced
groups (32 first each). Include pool entry, checks and join.
Parallel won all 256 paired calls. Mean ms per validation:

| IDs | Wall serial → parallel | CPU | Wall, first only | CPU, first only |
|---:|---:|---:|---:|---:|
| 1,024 | 1.009 → 0.622 | 1.07 → 2.12 | 1.037 → 0.701 | 1.07 → 2.35 |
| 2,053 | 0.980 → 0.576 | 1.04 → 2.03 | 1.009 → 0.657 | 1.06 → 2.34 |
| 8,192 | 1.092 → 0.688 | 1.13 → 2.41 | 1.123 → 0.719 | 1.14 → 2.54 |
| 16,389 | 1.188 → 0.729 | 1.23 → 2.53 | 1.202 → 0.751 | 1.22 → 2.62 |

- At Long the parallel mean was lower when run second:
  1.202 → 0.708 ms with serial first vs 1.174 → 0.751 with
  parallel first.
  First-only compares different tokens.
- [Prior](../../../../crates/zerogravity-cpu/src/ops/gdn.rs):
  split banks ≥256 KiB inside an existing multi-worker pool.
  Check the row, then the entire bank before proposal allocation
  or writes. Same error for every nonfinite chunk. The diagnostic
  reduced boolean checks; B propagates the shared input error.
- [Native token commit](../../../../crates/zerogravity-model-qwen35/src/lib.rs):
  B and C checked layers on the pool, reporting the first error
  in model order. Binding checks, cancellation fence and root
  swap stay on the caller. No change to provider, reference,
  trace generation, checkpoint, restore or prompt dispatch.

**Whole calls.** Release without internal timers. A → H → C → B
then B → H → A per length, not all adjacent. No overlapping
builds or timings of ours. Means across orders; 64 greedy
calls per run.

| IDs | Prefill s A / B / H | Decode ms A / B / H | Decode CPU ms A / B / H |
|---:|---:|---:|---:|
| 1,024 | 2.43 / 2.67 / 4.06 | 23.01 / 24.77 / 21.67 | 80.89 / 87.81 / 86.54 |
| 2,053 | 5.14 / 5.20 / 6.87 | 24.75 / 25.33 / 20.91 | 85.94 / 87.51 / 83.74 |
| 8,192 | 26.65 / 28.80 / 33.26 | 34.76 / 43.77 / 27.79 | 117.44 / 120.33 / 111.23 |
| 16,389 | 73.69 / 82.52 / 92.68 | 49.05 / 50.43 / 39.94 | 164.87 / 171.68 / 159.94 |

- B beat H for prefill and prefill + 64 calls in all eight
  comparisons. H won every decode comparison against A and B.
  Neither validation candidate targets prompt processing.
- Against A, B won mean decode only at 2K in the first order
  (25.11 → 24.24 ms) and Long in reverse (51.07 → 51.01).
  Long medians rose in both orders (46.43 → 48.73 and
  47.50 → 49.24). Decode CPU rose in seven of eight comparisons.
- At 8K, A → B mean 32.96 → 36.17 and 36.55 → 51.36 ms.
  P95 rose 35.26 → 46.88 and 43.81 → 56.10. Summed runnable
  delay over the 64-step loops rose 0.08 → 0.98 and 0.81 →
  4.59 thread-seconds. First-order medians differed by only
  0.30 ms. Reverse Long prefill alone saw 2.79 → 40.46 s of
  runnable delay. Do not attribute all the losses to B.
- No perf counter throttling reported. Whole-process A/B
  instructions differed by <0.03% (raw prompts together and
  Long separately). User cycles per task-clock ns across
  those runs varied from 3.35 to 3.64.

**Publication only.** C, one run between H and B. Mean decode
22.59 → 24.49 ms at 1K vs first A, 25.11 → 24.61 at 2K,
32.96 → 33.44 at 8K and 47.03 → 47.11 at Long. Process CPU
increased in all four cases. At 1K runnable delay rose 0.07 →
0.46 s; at 8K the median was nearly flat (32.78 → 32.79 ms).
The first-execution savings did not translate uniformly.

**Decision.** Keep both scans serial for Qwen3.5. Neither
candidate demonstrated a repeatable whole-token gain at these
CPU costs. Retain the shared opt-in `par_propose_with_prior_scan`
and [ordered row checks](../../../../crates/zerogravity-cpu/src/runtime.rs)
without a production selector. Recheck at lower runnable delay
if worker handoffs change. No serving or throughput claim.

**Verification.** Across all four contexts, B, C, the diagnostic
and both A/H orders agreed bitwise on all 65 × 248,320 logits
per prompt and chose the same 64 feedback IDs. All 42 Rust domains
matched A after prefill, +1 and +64. No cross-engine state claim.

Rebuilt with the final serial selection. Cancellation after 128 /
128 / 8,064 / 16,256 IDs preserved position, root, fingerprint
and all domain bits. Restore rejected stale drafts on commit;
retry matched the same full logits, IDs and state. Untimed for
comparison. In the original 0.8B and 2B root tests, damaged
banks at layers 0 and 22 reported layer 0 without publishing.
The partial final chunk and ordered row regressions passed in
debug and release.

Private-network checks passed: strict all-target Clippy and
592 release library tests (13 ignored) across core, CPU and
Qwen3.5, focused debug tests, CPU-disabled diagnostic checkpoint
build check, the separate root test, seven real-model cases and
`scripts/check.sh --phase source`. Not the full workspace gate.
No GPU run.

## CPU whole-head softmax — 21 Dec

L5 Ryzen 7 5800H, cached Unsloth Qwen3.5 0.8B Q4_K_M.
[Same four-core protocol](#cpu-single-reader-attention--21-dec).
A = `c4633efe`, B = [whole-head dispatch](../../../../crates/zerogravity-cpu/src/ops/attention.rs),
H = Haswell-only llama.cpp 1.1.1. Eight query heads, six dense
layers per token. Compare 64 greedy steps after each prefill.

**Profile.** Rotate 11 schedules on the live score rows. Mean
wall ms per layer × six, first execution only (34–35 layer
calls per cell). All five intermediate arrays matched bitwise.
A includes per-row timing overhead. Allocation here reserves
capacity; first writes are in the kernel. Final checks include
rechecking scores and all normalizers and probabilities.

| IDs | Input checks | Allocate | Max + exp + sum | Normalize + scale | Final checks | Total A |
|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 0.051 | 0.026 | 0.604 | 0.233 | 0.152 | 1.167 |
| 16,389 | 0.086 | 0.038 | 1.045 | 0.357 | 0.245 | 1.873 |

- To time the fused work separately, write all exponentials
  before reading them back in the original eight-lane groups.
  Max / exp and write / ordered sum: 0.095 / 0.540 / 0.118 ms
  at 8K and 0.115 / 0.981 / 0.161 at Long. Extra pass and timers;
  not additive costs of A.
- GGML `ops.cpp` distributes rows within each head. Keep its
  `vec.cpp` Haswell tree, FP64 sum and reciprocal, then F32 inverse
  and scaling. vLLM CPU `35e920d` `cpu_attn_impl.hpp` keeps tile
  maxima and rescales partials; not the same reduction.

**Scheduling.** Same first-execution protocol. No per-row timers
in these prototypes. One head per task vs serial, same direct
slice writes. Reserve both output planes without clearing them.

| IDs | Wall serial → parallel | Process CPU serial → parallel |
|---:|---:|---:|
| 1,024 | 0.168 → 0.158 | 0.447 → 0.654 |
| 2,053 | 0.257 → 0.227 | 0.435 → 0.825 |
| 8,192 | 0.936 → 0.548 | 1.010 → 1.690 |
| 16,389 | 1.809 → 0.935 | 1.828 → 2.750 |

- Zero-initializing both planes first took allocation to 0.225 /
  0.629 ms at 8K / Long. Total parallel time rose to 0.718 /
  1.408 ms, or 0.773 / 1.402 with two heads per task.
  Forcing the exp polynomial inline without clearing took
  0.551 / 0.933 ms. Leave the shared exp implementation alone.
- The small short-input wall gains cost 46–90% more process
  CPU. Keep those serial. B starts at 32,768 scores and two
  heads inside an existing multi-worker pool on x86-64 AVX2/FMA.
  Check FP controls on the caller and each worker. Fill disjoint
  rows, publish lengths only after all succeed; otherwise retry
  serially. No extra plane or change to sparse positions, padded
  tails, scalar router tails, provider checks or trace outputs.

**Paired A/B.** Separate diagnostic. Alternate the first arm by
token; 32 first per arm. All five arrays identical on all 1,536
layer inputs. Wall and process CPU ms per token over six calls
including allocation and validation. CPU includes spinning.

| IDs | Wall A → B | CPU A → B | First only, wall A → B | B faster |
|---:|---:|---:|---:|---:|
| 1,024 | 0.106 → 0.122 | 0.243 → 0.276 | 0.104 → 0.130 | 9/64 |
| 2,053 | 0.184 → 0.221 | 0.273 → 0.311 | 0.182 → 0.221 | 4/64 |
| 8,192 | 0.616 → 0.434 | 0.678 → 1.446 | 0.579 → 0.429 | 64/64 |
| 16,389 | 1.497 → 0.877 | 1.526 → 2.665 | 1.257 → 0.769 | 63/64 |

- At 8K and Long B won both order means and 32/32 adjacent
  first-only comparisons each (different steps). First-only means fell
  for every layer at both lengths. At Long:
  1.257 → 0.985 ms with A first, 1.737 → 0.769 with B first.
  First-only CPU rose 0.629 → 1.420 and 1.298 → 2.314 ms.
- Both short cases stayed serial. Disassembly shows the compiler
  inlined the vector exp polynomial in this diagnostic's copy of
  A but not B. In the actual release binaries both A and B call
  `exp8` in the vector loop. The paired losses at 1K/2K and gains
  at 8K/Long are not isolated measurements of the dispatch change.
  Check whole calls separately.

**Whole calls.** Release builds without operator timers. A → H → B
and B → H → A per length, not all adjacent. No overlapping builds
or timings of ours. Mean across the two orders.

| IDs | Prefill s A / B / H | Decode ms A / B / H | Decode CPU ms A / B / H |
|---:|---:|---:|---:|
| 1,024 | 2.51 / 2.46 / 3.26 | 22.84 / 22.55 / 26.10 | 80.74 / 80.87 / 103.22 |
| 2,053 | 5.02 / 5.13 / 7.40 | 24.70 / 24.46 / 21.68 | 86.50 / 86.71 / 87.02 |
| 8,192 | 26.85 / 27.32 / 35.06 | 39.44 / 34.52 / 27.16 | 121.72 / 118.30 / 108.63 |
| 16,389 | 78.89 / 72.44 / 101.78 | 54.17 / 47.30 / 40.30 | 161.53 / 160.96 / 161.42 |

- 1K decode mean wall fell slightly in both orders; CPU split.
  2K split 24.45 → 25.06 and 24.94 → 23.85 ms. Neither uses
  parallel softmax. At 1K, H ran at 32.34 then 19.85 ms with
  127.15 then 79.29 ms CPU. Only the slower H lost to B.
- 8K decode split: 45.56 → 33.73 and 33.32 → 35.31 ms.
  Runnable delay across threads went 2.22 → 0.12 and 0.06 →
  0.41 s per feedback loop. In reverse, the median still rose
  33.05 → 33.38 ms and p95 rose 36.24 → 45.59. Both 8K
  prefills lost to A; CPU rose by <0.4 s each. Delay went
  2.669 → 5.715 and 0.649 → 1.201 s. Delay can overlap work.
- Long decode improved in both orders. With similar runnable
  delay (0.26 → 0.24 s), wall fell 51.36 → 47.96 ms, p95
  58.42 → 53.67 and CPU 169.02 → 162.20. In reverse, wall
  fell 56.97 → 46.65 ms but delay fell 2.46 → 0.16 s and
  CPU rose 154.04 → 159.73 ms. Even prefill delay fell
  18.94 → 3.01 s. Do not attribute the whole gain to softmax.
- B beat H on prefill and prefill + 64 in all eight comparisons.
  H won seven of eight on decode. At Long, similar mean CPU,
  but 3.40 occupied cores for B vs 4.00 for H (CPU / wall,
  includes spinning). B incurred ~137 voluntary switches per
  step in the feedback loop. Profile serial work and waits.
- Whole-process user cycles per task ns ranged 3.37–3.57.
  A and B differed by <0.02% in retired user instructions per
  order on both raw and Long, including prefill and audits. No
  perf throttling reported. No prefill speedup claim.

**Adjacent A → B repeat.** At 8K, comparable decode delay
(0.217 → 0.270 s) but a loss: 34.33 → 34.97 ms, median
33.345 → 33.389, p95 37.44 → 42.39 and CPU 117.76 → 120.34.
Prefill took 31.17 → 27.97 s with delay 9.22 → 3.55 s.
At 1K and 2K, decode fell 34.36 → 22.79 and 40.42 → 32.58 ms
with much less delay (2.51 → 0.09 and 3.95 → 0.95 s).
Whole-process user cycles per task ns rose 3.23 → 3.37.
All logits, IDs and Rust state matched. Keep the split for
repeatable operator savings and lower Long latency. Track
8K CPU and tail latency; no general decode speedup claim.

**Verification.** Both orders at all four lengths: A, B and H
matched all 65 × 248,320 FP32 logits bitwise and all 64 greedy
IDs. Rust matched 42 state domains after prefill, +1 and +64.
Cancelled the next 128-ID transaction after 128 / 128 / 8,064 /
16,256 IDs. Prior root, position, fingerprint and domain bits
held. Restore rejected stale drafts. All retries matched.

Private network: strict all-target Clippy for core, CPU and
Qwen3.5, 29 debug attention tests (2 ignored), 590 release
library tests (13 ignored), seven real 0.8B/2B cases and
`scripts/check.sh --phase source` passed. Includes uneven
heads, padded and scalar tails, extreme scores, serial fallback
and sparse masks. No full workspace, serving or device gate.

## CPU paired PV lane updates — 21 Dec

L5 Ryzen 7 5800H, cached Unsloth Qwen3.5 0.8B Q4_K_M.
[Same four-core protocol](#cpu-single-reader-attention--21-dec).
A = `fa0699f2`, B = [paired lane updates](../../../../crates/zerogravity-cpu/src/ops/attention.rs),
H = llama.cpp 1.1.1 Haswell-only. Six dense layers per token,
eight queries, two KV heads, width 256. Four 128-channel tasks.

**Cost of dense vector PV.** Rotate nine schedules on each live
input over 64 decode calls. First execution only (42–43 layer
calls per cell, not necessarily the same layers). Mean wall ms
per layer × six. Time inside the four tasks is averaged, not
summed. Finish skew = last task end minus mean task end, relative
to dispatch. Total includes dispatch and return. Excludes region
validation. All full schedules matched every output bit.

| IDs | Total A | Start delay | Zero sums | Stream and update | Pad and reduce | Finish skew | Return |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 4.551 | 0.103 | 0.030 | 4.353 | 0.044 | <0.001 | 0.022 |
| 16,389 | 13.973 | 0.878 | 0.040 | 11.351 | 0.045 | 1.589 | 0.072 |

- Isolate the stream loop: scan the same strips with four vector
  XOR chains and the same lookahead, **3.29 / 7.95 ms** at 8K /
  Long. Run full FMA updates with real weights but cycle eight hot
  rows without hints, **2.40 / 5.21 ms**. These controls overlap
  costs; neither produces model outputs. Keep the real value reads.
- Many task timestamps tied at 8K. Including replays, A's finish
  skew was 0.14 / 1.53 ms. Runnable delay over the instrumented
  feedback loops was 0.24 / 3.41 thread-seconds. Do not attribute
  Long's larger tail to unequal work alone.

**Locality.** GGML `llama-graph.cpp` uses transposed V for non-flash
PV and `vec.cpp` defines the dot tree. vLLM CPU `35e920d`
`cpu_attn_vec.hpp` reuses value vectors across queries and keeps
sums in registers, but accumulates successive tokens into one
sum. Use our existing shared AVX2/FMA update with two value rows
32 apart. One load and store per accumulator instead of two,
both FMAs in the original lane order. Align the same 64 KiB of
sums. Prefetch both streams four pairs ahead inside each 64-row
span. No V packing, new allocation, wider panel, lane blocking
or change to absolute sparse positions. Share the single-row tail
with prompt PV. Same padding, signed zero and final reduction.

First execution as above, 8K / Long: aligning A alone took
4.46 / 12.98 ms; pairing with separate updates 4.84 / 14.37;
combined updates 4.32 / 11.78. With two-pair hints instead,
4.54 / 14.15; without hints, 6.11 / 17.98. Long skew varied;
check the actual implementation separately below.

**Paired A/B.** Separate build. Alternate which implementation goes
first every token. Identical live inputs and output bits on all
1,536 layer calls. Mean ms per token across its six calls; 64
tokens per arm, 32 first per arm. CPU includes spinning. These
timers cover the dense task group, not region validation or
logit generation.

| IDs | Wall A → B | CPU A → B | First only A → B | B faster |
|---:|---:|---:|---:|---:|
| 1,024 | 0.875 → 0.677 | 2.596 → 2.081 | 0.971 → 0.837 | 38/64 |
| 2,053 | 1.620 → 1.224 | 4.330 → 3.303 | 1.810 → 1.461 | 46/64 |
| 8,192 | 5.477 → 4.941 | 17.544 → 15.846 | 5.975 → 5.331 | 40/64 |
| 16,389 | 12.678 → 12.069 | 44.174 → 41.308 | 12.775 → 12.165 | 53/64 |

- Through 8K the second arm won on mean wall time in either
  order. At 8K, 5.98 → 4.55 ms with A first but 4.98 → 5.33
  with B first. First-only compares different steps. Taking adjacent
  pairs of steps and counting only first executions, B won
  28 / 28 / 29 / 21 of 32 pairs respectively. The first-execution
  mean fell at every layer for all four lengths.
- At Long, B won both order means (12.775 → 11.972 and
  12.581 → 12.165) and 309/384 layer calls. Release assembly
  for eight channels: two value loads, four accumulator reads,
  eight vector FMAs
  and four aligned stores. No intermediate sum spills.

**Whole calls.** Uninstrumented A → H → B, then B → H → A per
length, not all adjacent. No overlapping builds or timings of
ours. Raw prefixes plus [formatted Long](#16k-cpu-q4_k_m--18-dec).
Mean over the two orders, 64 greedy feedback calls per order.

| IDs | Prefill s A / B / H | Decode ms A / B / H | Decode CPU ms A / B / H |
|---:|---:|---:|---:|
| 1,024 | 2.47 / 4.50 / 3.50 | 23.10 / 31.58 / 20.86 | 82.20 / 85.24 / 83.45 |
| 2,053 | 5.61 / 6.95 / 7.18 | 26.12 / 29.10 / 22.14 | 89.74 / 91.43 / 88.54 |
| 8,192 | 27.79 / 34.54 / 35.85 | 35.30 / 39.07 / 28.67 | 122.01 / 126.66 / 114.68 |
| 16,389 | 77.30 / 88.39 / 110.23 | 59.09 / 58.90 / 43.52 | 182.45 / 183.39 / 174.18 |

- B lost all eight prefill comparisons to A. At 8K, prefill
  runnable delay across threads went 2.20 → 19.54 and 2.97 →
  15.27 s. CPU rose 97.29 → 112.15 and 104.66 → 111.71 s.
  Delay can overlap work. Whole-process retired user instructions,
  including audits, rose 0.2% for raw and 0.4% for Long. User
  cycles per task ns ranged 3.17–3.68. No perf throttling reported.
- Decode lost both orders to A at 1K and 8K. At 1K runnable
  delay rose 0.05 → 0.93 and 0.16 → 3.49 thread-seconds over
  64 steps. 2K split: 25.60 → 25.42 and 26.65 → 32.78 ms.
- Long decode split: 69.23 → 69.77 ms and 48.96 → 48.03 ms.
  In the quieter reverse order (delay 0.12 → 0.14 s), CPU fell
  163.73 → 159.13 ms and p95 fell 52.86 → 49.05 ms. CPU rose
  in the other order, 201.16 → 207.66 ms.
- B beat H on prefill and prefill + 64 in four of eight orders:
  neither at 1K, first at 2K, reverse at 8K and both at Long.
  H won every decode comparison. No whole-call speedup claim.

**Quieter repeat.** Adjacent A → B, user cycles per task ns
3.42 → 3.41. Mean decode at 1K / 2K / 8K still rose slightly:
22.52 → 22.76, 23.84 → 23.99 and 33.74 → 33.91 ms. At 8K,
CPU fell 117.48 → 117.07 ms and delay was 0.098 → 0.099 s.
Prefill took 26.77 → 27.24 s with CPU 99.23 → 99.88 s and
delay 1.04 → 2.07 s. The large losses did not repeat. Keep
the paired kernel for lower PV cost and the quieter Long gain;
do not dismiss the smaller losses through 8K.

**Earlier 8K prefill loss.** Separate matched optimized rebuilds,
`b93cf120` → `fa0699f2`, same 8K trajectory. One adjacent pair,
3.44 user cycles per task ns on both. Prefill still rose, but by
0.9% (27.33 → 27.57 s), CPU 101.22 → 101.95 s with 1.23 →
1.09 s of delay. Decode CPU fell 121.70 → 117.41 ms, median wall
34.90 → 34.81 ms. Mean wall rose 35.13 → 37.72 ms as runnable
delay rose 0.07 → 0.95 s. Not a clean decode comparison.

**Verification.** Both orders at all four lengths: A, B and H
matched bitwise on every logit (65 × 248,320) and all 64 greedy
IDs. All 42 Rust state domains matched at prefill, +1 and +64.
Cancelled after 128 / 128 / 8,064 / 16,256 IDs. Position, root,
fingerprint and domain contents unchanged. Restore refused the
stale proposal. Retry matched through +64.

Isolated strict all-target Clippy on core, CPU and Qwen3.5,
28 debug attention tests (two ignored), 589 release library
tests (13 ignored), seven real Qwen cases and
`scripts/check.sh --phase source` passed. The retained versus
scalar test covers complete pairs, 1/62/63-row tails and negative
underflow. No full workspace, serving or GPU qualification.

## CPU streaming paired QK — 21 Dec

L5, Ryzen 7 5800H, cached Unsloth Qwen3.5 0.8B Q4_K_M,
[same four-core protocol](#cpu-single-reader-attention--21-dec).
A = `b93cf120`, B = [streaming QK](../../../../crates/zerogravity-cpu/src/ops/attention.rs),
H = Haswell-only llama.cpp 1.1.1. Six dense layers per token,
eight query heads, two KV heads, width 256, F32 slabs.

**Where time goes.** Diagnostic build: rotate 12 schedules within
each retained QK call during 64 greedy steps. Same live query and
keys, compare both dot and score bits. Below, only the first
schedule to see each input, before replay warms the keys:
31–33 samples per cell, mean wall ms per layer × six. A includes
per-phase timers; stripes include lookahead, dots, stores and waits.

| IDs | Input checks | Allocate / set up | Stripes | Scale and write scores | Output checks | A total |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.011 | 0.031 | 0.888 | 0.031 | 0.022 | 0.983 |
| 2,053 | 0.013 | 0.058 | 1.832 | 0.034 | 0.033 | 1.971 |
| 8,192 | 0.012 | 0.178 | 6.037 | 0.117 | 0.112 | 6.456 |
| 16,389 | 0.012 | 0.403 | 11.719 | 0.279 | 0.229 | 12.641 |

The parallel work accounted for 93–94% at 8K and Long. Do not
specialize the untraced output contract to remove the score plane.
The backend returns both dots and separately rounded scores;
the core checks finiteness and the exact scale, even without traces.

**Key locality.** GGML `ggml-cpu.c` uses 16-row tiles and
`vec.cpp` preserves the FP32 dot tree. vLLM CPU `35e920d`
`cpu_attn_vec.hpp` uses groups of 32 in a transposed key layout.
Here, keep token-major immutable slabs and the same paired dots.

| Schedule, first execution as above | 1K | 2K | 8K | Long |
|---|---:|---:|---:|---:|
| A: hint 16 keys, then visit 16 keys per pair | 0.983 | 1.971 | 6.456 | 12.641 |
| All sibling pairs per key, hint four keys ahead | 0.953 | 1.580 | 5.503 | 10.941 |
| Same, both KV heads per stripe | 0.895 | 1.598 | 5.469 | 10.260 |

- Including warmed replays, A / per-key / both-heads took
  4.95 / 3.72 / 3.79 ms at 8K and 11.03 / 9.19 / 8.61 at Long.
  With both heads, four- and eight-key blocks took 9.54 and
  9.76 at Long. Four keys without hints took 10.46.
- Revisit the [earlier per-key loss](#cpu-q8_k-correction-reuse--21-dec)
  with four-key lookahead. Spread hints across the stripe instead
  of A's 16 KiB bursts per head. B's release single-reader loop had
  64 vector FMAs per pair and no YMM stack traffic.
- B pairs adjacent KV heads for a single reader on x86-64 when
  the 256-wide tile has an even KV count, even sibling count
  below 16 and at least two 256-key stripes per worker. Hence
  separate heads at 1K, paired from 2K here. Same column count,
  half as many stripe vectors. Worker-local AVX2/FMA checks,
  scalar fallback, causal tails and score budget unchanged.

**A/B within each token.** Separate instrumented build. Alternate
which implementation goes first every token, same order for all
six layers. Wall and process CPU ms summed across the six retained
QK calls, through output checks. Every dot and score bit matched.
First-only means compare different steps (32 per arm); the paired
means include both orders (64 per arm).

| IDs | Wall A → B | CPU A → B | First only A → B | Faster tokens |
|---:|---:|---:|---:|---:|
| 1,024 | 0.664 → 0.607 | 2.432 → 2.218 | 0.943 → 0.851 | 32/64 |
| 2,053 | 1.225 → 1.080 | 4.570 → 3.988 | 1.728 → 1.576 | 32/64 |
| 8,192 | 7.866 → 6.608 | 26.267 → 21.562 | 8.289 → 6.802 | 62/64 |
| 16,389 | 12.727 → 10.508 | 47.361 → 38.499 | 12.571 → 10.549 | 63/64 |

- At 1K/2K the second call **always** won on total QK time
  per token. Do not extrapolate the warm numbers to ordinary decode.
- At 8K/Long, B won 125/128 tokens, 716/768 layer calls and both
  order means at each length. At Long, 12.57 → 10.47 ms with A
  first and 12.88 → 10.55 with B first. At 8K the loop incurred
  1.37 thread-seconds of runnable delay, vs 0.17 at Long.
- Use only uninstrumented paths for full-token decisions.

**Full calls.** A → H → B, then B → H → A by length, not all
runs adjacent. Release builds without internal timers. Raw
1,024 / 2,053 / 8,192 IDs and [formatted Long](#16k-cpu-q4_k_m--18-dec).
64 greedy calls each, mean across orders. No overlapping builds
or timing runs of ours. CPU includes spinning; summed runnable
delay across threads can overlap work.

| IDs | Prefill s A / B / H | Decode ms A / B / H | Decode CPU ms A / B / H |
|---:|---:|---:|---:|
| 1,024 | 2.42 / 2.53 / 3.29 | 23.27 / 25.16 / 21.75 | 80.72 / 83.75 / 86.88 |
| 2,053 | 5.51 / 5.69 / 6.56 | 24.50 / 26.85 / 20.54 | 86.42 / 90.88 / 82.32 |
| 8,192 | 26.38 / 29.08 / 33.96 | 35.04 / 34.42 / 27.14 | 121.39 / 119.42 / 108.56 |
| 16,389 | 73.50 / 77.74 / 94.52 | 50.67 / 55.95 / 36.96 | 169.46 / 162.37 / 147.72 |

- Against A, 1K decode lost both orders. 2K went 24.47 → 24.20
  and 24.53 → 29.50 ms. Reverse-order runnable delay over 64
  steps rose 0.43 → 0.93 thread-seconds at 1K and 0.08 → 0.70
  at 2K. The second B at 2K also used more CPU.
- 8K decode split, 34.18 → 34.69 and 35.91 → 34.15 ms. Both
  prefills lost to A. Delay during prefill rose 0.68 → 2.42 and
  2.52 → 7.36 thread-seconds; process CPU rose in both as well.
- At Long, first order: 50.24 → 63.76 ms despite CPU falling
  168.71 → 162.79 ms. Delay rose 0.12 → 3.11 thread-seconds.
  Reverse order: 51.10 → 48.15 ms, CPU 170.20 → 161.95,
  delay 0.24 → 0.10. Long used 4.2% less mean decode CPU, not
  consistently less wall time. Prefill split 70.80 → 82.59 and
  76.19 → 72.89 s.
- B beat H on prefill in all eight comparisons, and on prefill
  plus 64 calls in seven (lost reverse 2K). H won all eight
  decode comparisons. Whole-process user cycles per task ns
  varied from 3.35 to 3.63; perf reported no counter throttling.
  Retired user instructions rose <0.1% vs A over both orders
  for raw and Long separately, including prefill and audits.

**Adjacent short repeats.** A → B → B → A, separate from the
sweeps. 1K decode split 26.68 → 22.95 and 22.74 → 23.09 ms.
2K improved 28.62 → 24.10 and 25.77 → 25.15 ms; mean CPU
89.89 → 87.12 ms. Delay also fell in both 2K pairs, from 0.92
to 0.06 and 0.30 to 0.19 thread-seconds. Do not infer a repeatable
short-input gain or clear the earlier losses. Keep B for the
isolated QK win and lower Long decode CPU. Recheck whole calls,
especially 8K prefill, at comparable load.

**Verification.** B matched A and H at each length in both orders:
65 × 248,320 F32 logits bit for bit, all 64 greedy IDs. Rust
matched on all 42 state domains after prefill, +1 and +64.
Cancelled the next transaction after 128 / 128 / 8,064 / 16,256
IDs. Prior position, root, fingerprint and every domain unchanged;
restore rejected the stale draft. Exact replay through +64.

Private network: strict all-target Clippy for core, CPU and Qwen3.5,
28 debug attention tests (two ignored), 589 release library
tests (13 ignored), seven real Qwen 0.8B/2B cases and
`scripts/check.sh --phase source` passed. The 513-key scalar comparison
checks both KV heads across a stripe tail. No full workspace gate,
serving or GPU qualification.

## CPU streaming packed readout — 21 Dec

L5, Ryzen 7 5800H, 16 MiB L3. Unsloth Qwen3.5 0.8B Q4_K_M,
[same four-core protocol](#cpu-single-reader-attention--21-dec).
A = `9b59c6fa`, B = [streaming GEMV](../../../../crates/zerogravity-cpu/src/source.rs),
H = Haswell-only llama.cpp 1.1.1. All logits required; no repacking,
selection shortcut or additional weight storage.

**What limits the tied head?** 248,320 rows × 840 B = 208.59 MB
per token. Same live Q8_K activation, rotating replay order within
each of 64 greedy calls. Median wall ms, including output checks.
The controls isolate costs; they do **not** add up.

| Replay, 1,024 rows per timed range | 1K | 2K |
|---|---:|---:|
| Stream all weight bytes, SIMD checksum per row | 5.849 | 5.849 |
| Full dot count, cycle over 128 real rows (105 KiB) | 2.496 | 2.509 |
| Full matrix, normal dots | 5.999 | 5.990 |
| Full dots, T1 hint every 64 bytes two rows ahead | 5.897 | 5.864 |
| Full dots, T0 every 256 bytes two rows ahead | 7.948 | 7.954 |

- Weight traffic dominates: full dots reached ~34.8 GB/s of useful
  source bytes vs ~35.7 for the checksum. Not DRAM counters.
  T1 beat normal dots 52/64 and 56/64 times. T0 every 64 bytes
  also helped at one, two and four rows ahead. Sparse hints lost.
- At 2K the normal 6.272 ms **mean** contained 5.543 ms of range
  thread CPU divided by four, 0.343 off CPU inside ranges, 0.237
  before first / after last range per worker, 0.098 between ranges
  and 0.051 serial validation. Per-range timers included. Gaps
  include scheduling overhead and preemption, not just pool waits.
- Raising Rayon's 32 KiB minimum to 256/1,024/4,096 KiB took
  5.955/5.969/6.000 ms median vs 5.946 at 2K. No win at 1K either.
  GGML `ggml-cpu.c` typically hands out 64 rows for one reader;
  vLLM CPU `35e920d` WNA16 sizes partitions by L2 and workers,
  but uses different four-bit arithmetic and weight packing.

**Choice.** For unscaled x86-64 packed GEMV ≥16 MiB with rows
≤4 KiB, split into whole-row ranges of at most 32 KiB. Hint every
64 bytes two rows ahead within the range; check finite results while
local. Reuse the selected dot. Scaled outputs, small or wide
matrices and matrix batches retain their paths.

**Paired head timings.** Separate instrumented build. Both paths
used the same activation and weights, alternating order every token.
Dot selection through output checks, excluding allocation and packing.
Mean ms per call, 64 per cell. Process CPU includes spinning.
All paired output bits matched.

| IDs | Wall A → B | CPU A → B | B faster |
|---:|---:|---:|---:|
| 1,024 | 6.346 → 6.159 | 24.575 → 24.118 | 50/64 |
| 2,053 | 6.323 → 6.142 | 24.563 → 23.833 | 60/64 |
| 8,192 | 6.287 → 6.041 | 24.591 → 23.669 | 62/64 |
| 16,389 | 6.004 → 5.881 | 23.669 → 23.370 | 56/64 |

B won 228/256 calls and improved mean wall in both orders at each length.
Not all of the gain survives changing order: at Long, 0.015 ms
with B first vs 0.231 ms with A first. Keep the bounded path.

**Decode attention in those same drafts.** Six retained layers per
token, including validation and scheduling. 8,192 → 16,389 prefix,
mean wall ms per token: QK 6.64 → 12.59, softmax 0.74 → 1.87,
PV 5.09 → 9.61. Process CPU: 24.58 → 47.43, 0.79 → 1.88,
18.38 → 37.38. These are region costs, not the gap to H.
Do not use the double-readout runs for full-token comparisons.

**Full calls without internal timers.** A → H → B, then B → H → A by
context, not all adjacent. Means over orders. Raw 1K/2K/8K and
[formatted Long](#16k-cpu-q4_k_m--18-dec), 64 greedy calls.
No concurrent builds or timed runs of ours. CPU includes spinning;
runnable delay sums across threads and can overlap work. No perf
throttling reported. Whole-process user cycles per task ns varied
from 3.43 to 3.56, not a per-step measurement.

| IDs | Prefill s A / B / H | Decode ms A / B / H | Decode CPU ms A / B / H |
|---:|---:|---:|---:|
| 1,024 | 2.46 / 2.52 / 3.18 | 22.66 / 25.96 / 19.91 | 81.13 / 85.36 / 79.72 |
| 2,053 | 5.11 / 5.59 / 6.56 | 24.45 / 29.77 / 20.76 | 87.09 / 94.14 / 83.19 |
| 8,192 | 27.59 / 26.82 / 34.12 | 39.96 / 37.25 / 27.68 | 130.87 / 125.81 / 110.69 |
| 16,389 | 72.57 / 73.02 / 92.80 | 50.21 / 50.81 / 38.84 | 169.02 / 167.32 / 155.36 |

- B lost both 1K and 2K decode orders. First 2K run:
  0.04 → 1.72 thread-seconds of runnable delay; reverse
  0.01 → 0.05, wall 24.17 → 24.32 ms. At 8K, means split,
  medians improved in both orders. Long decode lost both orders:
  1.2% more mean wall, 1.0% less mean CPU; runnable delay rose
  from 0.01 to 0.26 thread-seconds per loop.
- B beat H on prefill but trailed on decode in both orders at
  all four lengths. Do not attribute the prefill lead to GEMV.
- Additional A → B → B → A: 1K decode 27.25 → 23.10 ms,
  this time with more delay on A (0.58 → 0.08 thread-seconds).
  At 2K, 24.33 → 24.36 and 27.11 → 25.96 ms. Retired user
  instructions across both prompts and audits rose 1.3%.
  Select for the paired head gain, not a whole-token speed claim.

**Earlier controls.** Rebuilt `6b66930f` and A with matching
release options and dependencies. Previous → A → A → previous,
1,024 / 2,053 IDs and 64 calls each. No repeat of the prior
[18% / 28% 2K decode losses](#cpu-shared-small-block-projections--21-dec)
in the quieter comparisons:

- Q4_K_M decode still lost both orders. At 2K the mean rose
  24.56 → 25.23 ms, median 24.35 → 24.40 ms (mean of run medians);
  runnable delay 0.04 → 0.13 thread-seconds per loop. Both builds
  averaged 3.45 user cycles per task ns over both prompts and audits.
- Derived IQ4_XS split at 2K. Quieter pair 23.80 → 23.91 ms,
  reverse 29.29 → 23.72 with higher delay for the old build.
  Do not attribute the large swing to either implementation.

**Verification.** Both orders, each length: B matched A and H on
65 × 248,320 F32 logits bit for bit and all 64 greedy IDs. Rust
matched all 42 state domains after prefill, +1 and +64. Cancelled
the next 128-ID transaction after 128 / 128 / 8,064 / 16,256 IDs,
plus both short IQ4_XS controls after 128 IDs. Root, position,
fingerprint and domains unchanged; restore rejected the stale draft.
All six retries reproduced logits, decisions and state.

Private network: strict all-target Clippy for core, CPU and Qwen3.5,
78 debug source tests, 589 release library tests (13 ignored),
seven real Qwen 0.8B/2B cases and `scripts/check.sh --phase source`
passed. Includes nonfinite rejection in a partial final range.
No full workspace gate, serving or device qualification.

## CPU shared small-block projections — 21 Dec

[Four-input AVX2 kernels](../../../../crates/zerogravity-cpu/src/source/quantization/avx2.rs)
now cover all 24 unscaled GGML weight formats plus externally scaled
NVFP4. Same validated packs and dispatch for one or four inputs.
No additional weight storage. Direct and windowed callers retain
wider tiles where selected.

- Share Q1_0 signs across inputs, not the Q8_0 scales. Center Q2_0
  once and use the same signed products as the lookup formats.
  Q2_0, MXFP4 and vector IQ4_NL share even/odd FMA chains. Only
  the latter two apply a single odd block after the horizontal sum.
  NVFP4 keeps two 16-code scales per activation group and the
  external multiplier after reduction. In release code, moving from
  one to four inputs kept four sign shuffles per Q1_0 block and
  one table shuffle per dense IQ4_NL block.
- GGML 1.1.1 `arch/x86/quants.c` supplies the vector schedules.
  Dense IQ4_NL uses `llamafile/sgemm.cpp::tinyBLAS_Q0_AVX` instead:
  one chain from two logical inputs, regardless of output width.
  The [batch selector](../../../../crates/zerogravity-cpu/src/source/batch.rs)
  preserves this across windows and short tails. Single-input,
  reference and routed projections keep the vector schedule.
  vLLM CPU WNA16 shares decoded weights too but changes precision
  and packing; [not a compatible dot](#cpu-packed-affine-k-scales--21-dec).
- **Pre-existing IQ4_NL error.** Haswell graph, 11-block test row:
  dense 2/4/8 inputs → `443fe8e0`; dense 1 and routed 1/2/4/8
  → `443fe8e3`, at both 1 and 16 outputs. Prior Rust used
  the latter for dense prompts. The 2K run differed on all terminal
  logits and first diverged at step 31 (2107 instead of 866).
  Corrected both portable and SIMD paths. The old IQ4_NL timings
  are not equivalent work.

**L5, Qwen3.5 0.8B**, [same four-core protocol](#cpu-single-reader-attention--21-dec).
[Derived Q1_0, Q2_0, IQ4_NL, IQ4_XS](#scope), plus Q8_0 with all
186 quantized transformer matrices overridden to MXFP4. Diagnostic
copies only. Original Unsloth Q4_K_M control. No quality claim.
Per file, A → H → B then B → H → A, not all runs adjacent.
A = `6b66930f`, H = Haswell-only llama.cpp 1.1.1, B = shared path.
Wall means over both orders; 64 greedy calls after each prefix.

| Mix | IDs | Prefill s A / B / H | Decode ms/call A / B / H |
|---|---:|---:|---:|
| Q1_0 | 1,024 | 5.80 / 4.26 / 5.45 | 18.39 / 19.00 / 14.88 |
| Q1_0 | 2,053 | 11.84 / 8.54 / 11.51 | 19.93 / 20.72 / 16.45 |
| Q2_0 | 1,024 | 7.76 / 5.52 / 7.24 | 21.87 / 21.76 / 17.85 |
| Q2_0 | 2,053 | 16.47 / 11.18 / 14.22 | 22.26 / 23.35 / 17.64 |
| IQ4_NL | 1,024 | 8.93 / 5.28 / 4.57 | 25.79 / 26.88 / 19.36 |
| IQ4_NL | 2,053 | 18.55 / 10.70 / 9.92 | 26.20 / 25.08 / 20.62 |
| MXFP4 | 1,024 | 13.70 / 5.21 / 7.47 | 28.46 / 23.43 / 22.17 |
| MXFP4 | 2,053 | 26.04 / 10.58 / 15.50 | 33.09 / 27.77 / 21.07 |
| IQ4_XS | 1,024 | 4.19 / 4.19 / 3.78 | 25.48 / 25.38 / 22.60 |
| IQ4_XS | 2,053 | 8.12 / 8.91 / 7.57 | 25.13 / 32.08 / 24.74 |
| Q4_K_M | 1,024 | 2.96 / 3.21 / 3.20 | 27.87 / 28.09 / 21.48 |
| Q4_K_M | 2,053 | 5.67 / 6.37 / 7.37 | 28.09 / 33.22 / 25.10 |

- Q1_0, Q2_0 and MXFP4 beat A and H in **both** orders at both
  lengths for prefill and prefill + 64. At 2K, prefill fell 28% /
  32% / 59% against A and 26% / 21% / 32% against H. Retired user
  instructions across both prompts, decode and audits fell 30% /
  34% / 66% against A. At 2K, IQ4_NL prefill trailed H by 8%.
- H won every decode comparison against B. MXFP4 beat A in both
  orders at both lengths. Q1_0 lost all four (3–4% on average).
  Q2_0 split at each length; process CPU per call rose 6–7%.
  Keep the shared kernels for the net gains at 64 steps, not
  as a decode win for long generations.
- Neither control contains the five new formats. IQ4_XS and
  Q4_K_M lost both 2K orders against A. Retired instructions
  rose ~0.1% overall but decode CPU rose 13% / 11%. Summed
  runnable delay over 64 calls rose 0.21 → 1.16 / 0.26 → 0.83
  thread-seconds. Host conditions varied: H itself ranged from
  21.36 to 28.84 ms/call on Q4_K_M. Cannot isolate the cause.

**Recheck of the preceding Q8_K change.** Separate 2,053-ID runs
of `30a3c6b4` → `6b66930f` → `6b66930f` → `30a3c6b4`.
Rebuilt both with the same rustc options (opt-level 3, one codegen
unit for libraries) and dependencies. Do not pool with the table.
All eight matched A on logits, IDs and state.

- IQ4_XS prefill 11.83 → 7.91 s; decode 24.42 → 23.72 ms.
- Q4_K_M prefill 5.17 → 5.09 s; decode 24.98 → 24.54 ms.
- Neither prior decode regression repeated in either order. Runnable
  delay ≤0.22 thread-seconds per 64 calls. This does not clear B.

**Verification.** For each file and length B matched H bit for
bit on 65 × 248,320 F32 logits and all 64 greedy IDs. Rust repeated
all 42 state domains after prefill, +1 and +64. B also matched A
except for IQ4_NL. In all 12 cancellation runs the first 128 IDs,
root and domains survived interruption of the next transaction.
Restore rejected a stale draft; retry matched uninterrupted B.

Private network: strict three-crate Clippy, ten debug quantization tests,
588 release library tests (13 ignored), seven selected original
0.8B/2B cases and `scripts/check.sh --phase source` passed. Scaled
NVFP4: synthetic nine-input and single-row checks, not checkpoint
timing. No full workspace, serving or GPU qualification.

## CPU shared Q8_K projections — 21 Dec

[Shared AVX2 dots](../../../../crates/zerogravity-cpu/src/source/quantization/avx2.rs)
decode a weight block once per four inputs for **all 15** Q8_K-backed
formats, up from Q4_K/Q5_K/Q6_K. Direct and windowed batches use the
same selector. Wider tiles still take priority. Single inputs use the
same kernels with one column. No new pack, repack or model switch.

- Q2_K and Q3_K share Q6_K’s word shuffles for 16-code scales.
  Q2_K needs 16-code minimum corrections; Q3_K subtracts four for
  clear high bits before scaling. Both share unpacking with TQ2_0.
  Release loops: eight scale shuffles for either one or four
  columns, no out-of-line block decoder.
- IQ4_XS expands eight signed six-bit scales together. IQ2/IQ3
  reuse Q1_0 sign expansion, with inverse masks. IQ1_M keeps
  per-lane shifts. IQ1_S, both TQ types and affine K reuse the
  32-code sums. Keep distinct vector and block reductions.

**L5 direct Qwen3.5 0.8B**, [four physical cores](#cpu-single-reader-attention--21-dec).
Q2_K and IQ4_XS mixes as [above](#scope). Grid = Q8_0 with
`blk.3`–`blk.20` FFN up projections replaced by two passes of
IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ1_M, TQ1_0,
TQ2_0. One 128-token engineering chunk for calibration. All three
are disposable requantizations, not quality comparisons. Control =
unmodified Unsloth Q4_K_M, already using wider tiles.

Mean wall time in H → A → C and C → A → H order. A = `30a3c6b4`,
C = shared path, H = Haswell-only llama.cpp 1.1.1. Raw engineering
prefixes, 64 greedy forwards each. No concurrent builds or timings
of ours. Shared-host contention varied.

| Mix | IDs | Prefill s A / C / H | Decode ms/call A / C / H |
|---|---:|---:|---:|
| Q2_K | 1,024 | 8.22 / 4.26 / 3.34 | 25.91 / 27.95 / 17.22 |
| Q2_K | 2,053 | 18.10 / 9.78 / 7.20 | 32.97 / 23.72 / 18.29 |
| IQ4_XS | 1,024 | 6.13 / 4.81 / 3.35 | 23.12 / 28.67 / 19.48 |
| IQ4_XS | 2,053 | 12.48 / 9.72 / 7.16 | 23.71 / 28.06 / 20.15 |
| Grid | 1,024 | 11.79 / 5.02 / 4.46 | 41.36 / 31.85 / 29.08 |
| Grid | 2,053 | 26.07 / 10.23 / 9.65 | 47.70 / 33.32 / 31.19 |
| Control | 1,024 | 2.83 / 3.60 / 3.21 | 24.32 / 31.55 / 19.63 |
| Control | 2,053 | 5.84 / 6.95 / 6.78 | 26.55 / 34.54 / 21.84 |

- All three derived mixes improved prefill and prefill + 64 calls
  in both orders at each length. Grid decode also improved in both.
  Q2_K decode split at 1K. At 2K one A run hit 103 ms p95;
  do not attribute the full difference to the kernel.
- Retired user instructions across both prompts, decode and audits
  fell 57% / 46% / 64% respectively. Control +0.2%. Before inlining
  low-bit decoders and vectorizing IQ signs and scales, the same
  four-input design took 552 / 608 / 998 billion instructions vs
  507 / 565 / 718 billion after.
- IQ4_XS and control lost both decode orders. Repeated A → C → C → A:
  IQ4_XS 2K prefill 13.74 → 8.41 s, control 6.97 → 6.24 s. Decode
  split for both at both lengths. Across all four pairs, 2K decode
  rose 26.28 → 27.68 and 28.98 → 32.32 ms respectively. Summed
  runnable delay over 64 calls rose 0.30 → 0.57 and 0.55 → 1.33
  thread-seconds. Recheck both on a quieter host. No decode parity.

**Verification.** All four files at both lengths matched H and A
bit for bit on 65 × 248,320 logits and 64 IDs per prompt. Rust
matched all 42 state domains after prefill, +1 and +64. Cancellation
in the second transaction preserved the first 128 IDs, root and
domains. Restore rejected the stale draft; retry matched throughout.
Original 0.8B and 2B also matched A at 2,053 IDs through +64.

Private network: strict four-crate Clippy, ten debug quantization
tests, 659 release library tests (13 ignored), seven selected real
model cases and `scripts/check.sh --phase source` passed. No full
workspace, serving, Qwen4 timing or GPU qualification.

## CPU packed affine K scales — 21 Dec

L5 (Ryzen 7 5800H), cached Unsloth Qwen3.5 0.8B Q4_K_M,
[same four-core protocol](#cpu-single-reader-attention--21-dec).
A = `7f06dc8e`, H = Haswell-only llama.cpp 1.1.1, B = packed
scales, C = B + lookahead. Fresh sessions. No concurrent builds
or timings of ours. Process CPU includes spinning. Runnable
delay is summed over threads and can overlap other work.

**Packed scales.** GGML x86 `get_scale_shuffle_k4` selects
already widened words. [Broadcast one packed word](../../../../crates/zerogravity-cpu/src/source/quantization/avx2.rs)
containing all eight scale bytes instead. Each `vpshufb` selects a
byte and clears the high byte in every word. Same vector dots,
four-, eight- and sixteen-token kernels, prepacked Q8_K sums and
distinct Q4_K (four lanes) / Q5_K (scalar) minimum reductions.

- Release `dot_k`, per vector block: eight scale transfers and
  `vpbroadcastw` replaced by one scale `vpbroadcastq` and eight
  `vpshufb`. Q4_K 109 → 89 instructions, Q5_K 136 → 127 on the
  high-plane path, including a new presence check. No stack
  accesses in those loops. B and C had the same counts.
- Standalone 1K+2K processes retired 335.06–335.18 → 328.41–328.44
  billion user instructions (−2.0%). Includes prefill, 64 calls
  per prompt and audits. Not a decode speed measurement.

**Precision.** vLLM CPU `35e920d` `cpu_wna16.cpp` accepts
four-bit weights and FP16/BF16 inputs. It expands weights into
per-worker 16-bit tiles for reuse across input rows. Its vector
microkernel widens to FP32; AMX uses BF16 products with FP32 sums.
L5 has F16C conversion, not native FP16 arithmetic or AMX.
Our GGML K dots quantize activations to Q8_K, use packed integer
products and FP32 scaling and accumulation. Replacing that with
W4A16 would change the numerical contract. No matched vLLM
timing or quality comparison.

**Lookahead.** [Prefetch](../../../../crates/zerogravity-cpu/src/ops/attention.rs)
the next block of 16 keys for one reader on the paired 256-wide
path below eight pairs. Fetch the same 128-channel strip four rows
ahead for dense four-sibling vector PV. AVX2 T0 hints only.
No KV layout, panel, reduction or scheduling changes.

**Adjacent pairs, scales only.** B–A, A–B, A–B, B–A. Mean ms
per decode call, A → B, pooled over 256 calls per arm and length.
Pair 2's B continues through 8K in the first sweep below.

| IDs | Pair 1 | Pair 2 | Pair 3 | Pair 4 | Mean | Median | p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 30.66 → 30.18 | 37.57 → 43.41 | 23.34 → 24.36 | 26.31 → 26.16 | 29.47 → 31.03 | 28.65 → 28.40 | 43.13 → 54.06 |
| 2,053 | 27.39 → 38.53 | 27.46 → 28.98 | 25.97 → 25.54 | 29.33 → 25.79 | 27.54 → 29.71 | 26.82 → 26.93 | 33.22 → 44.04 |

- Split both lengths. Means rose 5.3% / 7.9%, with worse tails.
  Process CPU ms/call 85.24 → 94.25 / 92.58 → 97.45. Runnable
  delay per loop 1.546 → 1.258 / 0.443 → 0.619 thread-seconds.
  Mean prefill seconds 3.18 → 3.08 / 5.91 → 6.32.

**Full sweeps.** A → H → B → C then C → B → H → A at
each length. Mean ms per call over 64 greedy steps. First /
second measurement, including computation through all logits
but not selection or audits.

| IDs | A wall | B wall | C wall | H wall | A CPU | B CPU | C CPU | H CPU |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 23.01 / 28.61 | 43.41 / 47.60 | 25.32 / 25.80 | 21.53 / 19.86 | 81.7 / 96.6 | 117.2 / 100.4 | 81.9 / 83.3 | 85.8 / 79.7 |
| 2,053 | 24.71 / 25.30 | 28.98 / 29.93 | 25.46 / 27.11 | 21.55 / 20.39 | 88.0 / 89.4 | 93.6 / 85.6 | 90.5 / 92.6 | 86.5 / 81.4 |
| 8,192 | 40.79 / 41.32 | 39.90 / 45.12 | 40.17 / 40.54 | 28.63 / 39.93 | 139.3 / 139.6 | 136.6 / 134.4 | 132.1 / 132.9 | 114.6 / 160.0 |
| 16,389 | 60.89 / 66.53 | 59.80 / 63.58 | 60.76 / 66.27 | 39.22 / 45.66 | 205.2 / 210.8 | 201.8 / 203.7 | 178.9 / 195.0 | 156.5 / 182.1 |

Seconds for prefill and prefill + 64 calls. Not endpoint latency.

| IDs | A prefill | B prefill | C prefill | H prefill | A sum | B sum | C sum | H sum |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 2.33 / 3.45 | 3.18 / 6.23 | 2.95 / 3.16 | 3.32 / 3.28 | 3.81 / 5.28 | 5.96 / 9.27 | 4.57 / 4.81 | 4.69 / 4.55 |
| 2,053 | 4.86 / 6.23 | 7.80 / 9.42 | 6.33 / 7.33 | 6.43 / 6.92 | 6.44 / 7.85 | 9.66 / 11.34 | 7.96 / 9.07 | 7.81 / 8.23 |
| 8,192 | 24.92 / 28.58 | 31.66 / 31.26 | 36.19 / 38.07 | 33.89 / 36.99 | 27.53 / 31.22 | 34.21 / 34.15 | 38.76 / 40.67 | 35.72 / 39.55 |
| 16,389 | 76.89 / 92.09 | 76.32 / 81.99 | 92.49 / 90.72 | 96.38 / 112.39 | 80.79 / 96.35 | 80.14 / 86.06 | 96.38 / 94.96 | 98.89 / 115.31 |

Runnable delay over the 64-call loop, thread-seconds:

| IDs | A | B | C | H |
|---:|---:|---:|---:|---:|
| 1,024 | 0.087 / 0.417 | 2.720 / 5.157 | 0.713 / 0.715 | 0.001 / 0.001 |
| 2,053 | 0.042 / 0.090 | 0.752 / 1.617 | 0.042 / 0.327 | 0.001 / 0.000 |
| 8,192 | 0.297 / 0.325 | 0.270 / 1.540 | 0.549 / 0.575 | 0.001 / 0.001 |
| 16,389 | 0.246 / 1.008 | 0.244 / 0.817 | 1.645 / 1.739 | 0.001 / 0.006 |

**Decision.** Keep C for the lower instruction count and repeated
8K and Long decode CPU savings. No consistent latency gain.

- A → C: 1K wall split. Both 2K means rose (+5.1% pooled).
  Both 8K means fell (−1.7% pooled), as did both Long means
  (−0.3%, effectively flat). Process CPU per call fell 5.0% at
  8K and 10.1% at Long despite greater runnable delay.
- B → C: 8K and Long CPU fell in both orders. Wall at 8K split;
  Long **lost** both orders (+0.96 / +2.69 ms). B had much more
  runnable delay during both 1K and 2K loops. Do not credit the
  short wall differences to the hints.
- C lost six of eight prefills to A. At 8K, prefill runnable
  delay was 1.34 / 3.57 → 15.15 / 19.81 thread-seconds and CPU
  time rose 91.30 / 102.66 → 119.00 / 121.55 s. The new hints
  target single readers, not the multi-reader prefill kernels.
  Recheck this loss under comparable load. No counter throttling
  reported.
- H won all eight decode comparisons against C. C beat H on
  five prefills and three prefill + 64 totals, including both
  Long totals. Direct CPU only; no serving claim.

**Parity.** All 46 prompt runs matched A on 64 greedy IDs and
all 65 × 248,320 FP32 logits bit-for-bit per run. All 38 Rust runs matched
the bytes of all 42 domains after prefill, step 1 and step 64.
No cross-engine state comparison.

- On C, requested cancellation 30 ms into prefill with 128 / 128 /
  8,064 / 16,256 committed IDs. Returned after 31.3 / 31.0 / 36.0 / 34.8
  ms. Exact root, position, fingerprint and domain bytes. Restore
  rejected the stale draft. Retry matched A at all four lengths.
- Original mixed 0.8B and 2B GGUFs at 2,053 IDs matched A on
  every token, vector and state comparison. These and recovery
  overlapped checks, not timings.
- Private network: strict all-target core/CPU/Qwen3.5 Clippy,
  10 debug quantization tests, 588 release library tests (13
  ignored), 7 real Qwen transaction, source and fault tests and
  `scripts/check.sh --phase source` passed. No new full workspace,
  serving or GPU gate.

## CPU Q6_K scale reuse — 21 Dec

L5, cached Unsloth Qwen3.5 0.8B Q4_K_M, [same four-core
protocol](#cpu-single-reader-attention--21-dec). A = `112b07fc`,
B = shared AVX2 scale expansion, H = Haswell-only llama.cpp 1.1.1.
64 greedy calls per fresh prompt. No overlapping builds or other
timings of ours. Process CPU includes spinning. Runnable delay can
overlap work.

**Code.** GGML x86 `ggml_vec_dot_q6_K_q8_K` widens the signed
subscales for the Q8_K correction, then widens eight shuffled pairs
again for products. vLLM CPU `35e920d` WNA16 supports four-bit
weights, not this layout. [Use the correction vector directly](../../../../crates/zerogravity-cpu/src/source/quantization/avx2.rs):
duplicate each half, then select one signed word per 128-bit lane
for eight product pairs. Same weight bytes, 16-code sums, integer
lanes, zero-point subtraction and FP32 reductions.

- Release `dot_k` vector loop: 9 → 1 `vpmovsxbw`, 107 → 97
  instructions per iteration, 0 → 3 stack accesses. Both versions
  have eight `vpmaddubsw` and nine `vpmaddwd`.
- The compiler also unrolled both halves of `striped_q6_dot` for
  eight-token prefill. More stack traffic, fewer instructions.
  Standalone 1K+2K processes **including prefill and audits** retired
  342.49–342.64 → 335.11–335.22 billion user instructions.
  Not a measure of readout speed.

**Tied readout.** Separate builds timed the 208.59 MB vocabulary
projection from dot selection through output checks, including
worker waits but not packing. A–B, B–A, then B–A, A–B. Mean ms
per call, A → B; pooled over 256 calls per arm and length.

| IDs | Pair 1 | Pair 2 | Pair 3 | Pair 4 | Mean | Median |
|---|---:|---:|---:|---:|---:|---:|
| 1,024 | 6.34 → 8.10 | 7.28 → 8.43 | 6.05 → 6.81 | 6.61 → 9.32 | 6.57 → 8.16 | 6.22 → 7.89 |
| 2,053 | 7.36 → 7.36 | 7.16 → 6.99 | 6.07 → 6.10 | 7.04 → 7.95 | 6.91 → 7.10 | 6.75 → 6.86 |

No demonstrated readout speedup. B lost all four 1K means and
split 2K (first pair within 0.002 ms). Mean process CPU at 1K / 2K:
25.45 → 29.42 / 25.58 → 25.62 ms.
Runnable delay across the **whole** 64-call loops
averaged 0.271 → 1.236 / 0.566 → 0.769 thread-seconds. Instrumented
full-token means also rose, 25.71 → 35.47 / 29.38 → 30.64 ms.
The 1K delay imbalance reversed in the runs without head timers.

**Full-token pairs without timers.** B–A, A–B, A–B, B–A.
Mean ms per decode call, A → B. Pooled mean, median and p95 over
256 calls per arm and length. Pair 2's B continues through 8K
and also appears in the first sweep.

| IDs | Pair 1 | Pair 2 | Pair 3 | Pair 4 | Mean | Median | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 27.24 → 26.26 | 28.46 → 25.45 | 27.78 → 23.17 | 27.77 → 23.38 | 27.81 → 24.57 | 26.43 → 23.42 | 35.80 → 29.24 |
| 2,053 | 27.32 → 32.12 | 30.57 → 27.40 | 25.42 → 25.72 | 30.78 → 27.48 | 28.52 → 28.18 | 27.52 → 26.52 | 34.17 → 34.95 |

- Four wins at 1K (mean −11.7%); 2K split (−1.2%) with higher p95.
  Mean process CPU 89.30 → 84.12 / 93.54 → 92.81 ms per call.
  Mean runnable delay per loop 0.769 → 0.315 / 0.621 → 0.596
  thread-seconds. B saw less delay in all four 1K pairs; do not
  attribute the full differences to the kernel.
- Mean prefill wall seconds 2.912 → 2.810 / 6.057 → 5.707;
  process CPU 9.730 → 9.512 / 20.293 → 19.535 s.

**Full sweeps.** A → H → B then B → H → A at each length. No
internal timers. Mean ms per decode call:

| IDs | A wall | B wall | H wall | A CPU | B CPU | H CPU |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 37.65 / 24.11 | 25.45 / 31.99 | 31.46 / 20.87 | 103.0 / 84.1 | 80.8 / 101.1 | 125.8 / 83.3 |
| 2,053 | 38.12 / 25.57 | 27.40 / 32.09 | 30.62 / 23.82 | 117.4 / 89.4 | 90.8 / 105.1 | 122.3 / 95.5 |
| 8,192 | 75.22 / 39.11 | 40.38 / 43.57 | 35.91 / 29.30 | 206.4 / 136.4 | 140.0 / 147.8 | 143.6 / 117.3 |
| 16,389 | 59.24 / 80.88 | 68.84 / 62.05 | 40.33 / 38.77 | 202.1 / 234.9 | 201.7 / 207.0 | 161.1 / 154.9 |

Seconds for prefill and prefill + 64 calls. Excludes selection
and audits. Not endpoint latency.

| IDs | A prefill | B prefill | H prefill | A sum | B sum | H sum |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 3.78 / 2.62 | 3.00 / 3.04 | 4.94 / 3.30 | 6.19 / 4.16 | 4.63 / 5.09 | 6.95 / 4.64 |
| 2,053 | 7.66 / 5.17 | 5.81 / 7.00 | 11.81 / 7.31 | 10.10 / 6.80 | 7.56 / 9.05 | 13.77 / 8.83 |
| 8,192 | 34.21 / 28.18 | 30.62 / 29.26 | 51.52 / 44.46 | 39.03 / 30.68 | 33.20 / 32.05 | 53.82 / 46.33 |
| 16,389 | 101.31 / 86.37 | 85.76 / 84.49 | 108.61 / 101.63 | 105.10 / 91.55 | 90.16 / 88.46 | 111.19 / 104.12 |

- Decode split against A at every length. In all eight comparisons
  the faster arm had less runnable delay. At 8K, A saw 3.16 / 0.14
  thread-seconds vs B's 0.13 / 0.32. At Long, A saw 0.17 / 2.49
  vs B's 2.00 / 0.32. No perf counter throttling reported.
- Prefill and prefill + 64 split against A through 8K. At Long both
  improved in both orders. Prefill CPU 319.79 / 297.13 → 293.94 /
  284.33 s, runnable delay 55.81 / 19.86 → 22.71 / 26.35 s. Whole
  Long process user cycles fell 4.9% / 2.4%. Prefill time beyond
  linear growth from 8K fell from 32.86 / 30.00 to 24.50 / 25.95 s, still
  above H's 5.54 / 12.69 s. Host load varied throughout.
- B beat H on all eight prefills and six of eight prefill + 64
  totals. The reverse 1K/2K totals lost by 0.45 / 0.22 s. H won
  six decode means, including both orders at 8K and Long.
- Keep one expansion for the lower instruction count, adjacent
  1K results and Long prefill. No consistent decode or isolated
  readout speedup established.

**Correctness.** All 54 Q4_K_M prompt runs above matched A on
64 greedy IDs and all 65 × 248,320 FP32 logits. Every Rust run
matched all 42 domains byte-for-byte after prefill, step 1 and
step 64. No cross-engine state comparison.

- On B, requested cancellation 30 ms into prefill after 128 / 128 /
  8,064 / 16,256 committed IDs. Returned after 32.8 / 31.0 / 31.8 / 35.1
  ms. Same root, position, fingerprint and domain bytes; stale
  commit refused after restore. Retry matched A at all four lengths.
- The original mixed 0.8B and 2B GGUFs at 2,053 IDs also matched
  between A and B on every token, vector and state comparison.
  Recovery and other-file checks could overlap builds and tests.
  No speed comparisons there.
- Private network: strict all-target Clippy on core, CPU and Qwen3.5,
  10 debug quantization tests, 588 release library tests (13 ignored),
  7 real Qwen transaction, source and fault tests and
  `scripts/check.sh --phase source` passed. No new full workspace,
  serving or GPU gate.

Follow-up: [packed Q4_K/Q5_K scales](#cpu-packed-affine-k-scales--21-dec).

## CPU private recurrent proposals — 21 Dec

L5, cached Unsloth Qwen3.5 0.8B Q4_K_M, [same four-core
protocol](#cpu-single-reader-attention--21-dec). A = `d15f2468`,
H = Haswell-only llama.cpp 1.1.1. Fresh sessions, 64 greedy
calls after each prompt. No overlapping builds or benchmarks
of our own during timing. No counter throttling reported.

**Shared banks.** GGML `ops.cpp` copies each prior head into
its working slot, then decays it. vLLM CPU `35e920d`
`sgl-kernels/fla.cpp` reads the prior during prediction and
again for the update, with a different layout and dot order.
Keep our rounded decay, four-register dot tree and rank-one FMA.

- A: `Arc::make_mut` copies 18 × 1 MiB before the parallel heads.
- B experiment: read the prior inside the fused decay/K dot, with
  a zeroed destination. Separate timers at 2K: validate 1.02,
  allocate/clear 1.07, parallel step 0.86 ms/token. The compiler
  also moved the column closure out of line on the in-place path.
- C selected: [validate the prior](../../../../crates/zerogravity-cpu/src/ops/gdn.rs)
  before allocation. Each worker initializes a whole disjoint head
  by decay, then reads that matrix for the K dot. No serial bank
  copy or clear. Expose the initialized vector only after all heads
  and output/state checks succeed. In-place steps keep their fused
  decay/K dot. [Native Qwen3.5](../../../../crates/zerogravity-model-qwen35/src/host_math.rs)
  uses C only for shared banks in untraced multi-worker GGML token
  drafts. Same proposal extent, admission and publication fence.
  No provider, trace or multi-row prefill selector change.

**Adjacent pairs.** Separate B and C series, each candidate–A,
A–candidate, A–candidate, candidate–A. Mean ms per call A → candidate;
pooled statistics over 256 calls per arm. Pair 2 continues through
8K; its C also appears below.

| Arm | IDs | Pair 1 | Pair 2 | Pair 3 | Pair 4 | Mean | Median | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 1,024 | 24.30 → 23.54 | 24.24 → 25.65 | 24.18 → 23.76 | 25.36 → 23.74 | 24.52 → 24.17 | 23.81 → 23.54 | 30.13 → 28.07 |
| B | 2,053 | 26.14 → 26.02 | 26.49 → 25.82 | 27.65 → 25.74 | 26.91 → 26.49 | 26.80 → 26.02 | 26.02 → 25.50 | 31.36 → 29.74 |
| C | 1,024 | 25.66 → 26.66 | 24.12 → 24.68 | 25.93 → 22.95 | 30.33 → 25.76 | 26.51 → 25.01 | 25.23 → 23.68 | 33.06 → 31.80 |
| C | 2,053 | 26.29 → 24.74 | 27.57 → 26.02 | 27.14 → 25.75 | 29.80 → 29.90 | 27.70 → 26.60 | 26.42 → 25.23 | 34.00 → 33.63 |

- C won three 2K means (pooled −4.0%). At 1K the order split;
  a slow final A contributed to the −5.6% pooled result. Mean
  process CPU fell 87.57 → 85.82 / 92.00 → 91.36 ms at 1K / 2K.
  Mean runnable delay rose 0.223 → 0.321 / 0.242 → 0.296
  thread-seconds per 64 calls. Do not attribute the full
  differences to the change.
- B won three 1K and all four 2K means, with less runnable delay
  at 2K. Not a direct B/C comparison. Prefer C: no serial clear
  and fewer instructions than B. Standalone 1K+2K runs,
  **including prefill**, retired 341.61–341.77 / 353.02–353.05 /
  342.49–342.52 billion user instructions for A / B / C.

**Q6_K.** Separate instrumented B run, 64 calls at 2,053 IDs.
Mean wall ms/token including worker waits. Preparation includes pack
and output allocation. Timers removed; no kernel change.

| Projection | Calls | Packed MB | Prepare | Dot through output checks |
|---|---:|---:|---:|---:|
| Tied vocabulary | 1 | 208.59 | 0.035 | 6.206 |
| FFN down | 12 | 36.13 | 0.042 | 1.199 |
| Attention V | 4 | 1.72 | 0.009 | 0.070 |

The tied head took 6.21 ms in the dot region at 2K and 6.17 ms
at 1K. This is not a memory-bandwidth measurement. Like GGML x86
`quants.c`, [the AVX2 kernel](../../../../crates/zerogravity-cpu/src/source/quantization/avx2.rs)
expands signed subscales per 32 codes. C's release `dot_k` vector
loop had eight `vpmovsxbw` for those pairs and one for the same
block's correction. Reusing the widened scales is unmeasured.

**Full sweeps.** A → H → C and C → H → A by length. The builds,
other comparisons and diagnostics ran between timings, not during
them. Mean ms per feedback call. Process CPU includes spinning.

| IDs | A wall | C wall | H wall | A CPU | C CPU | H CPU |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 24.03 / 31.24 | 24.68 / 27.57 | 19.76 / 20.24 | 82.2 / 91.9 | 86.8 / 87.0 | 78.9 / 80.9 |
| 2,053 | 31.98 / 32.56 | 26.02 / 30.51 | 19.92 / 24.01 | 104.7 / 88.2 | 90.0 / 94.5 | 79.5 / 96.0 |
| 8,192 | 39.16 / 53.00 | 39.62 / 40.72 | 26.57 / 43.70 | 134.3 / 157.7 | 138.2 / 141.0 | 106.3 / 174.9 |
| 16,389 | 60.09 / 60.35 | 61.68 / 63.30 | 36.16 / 45.56 | 196.5 / 201.7 | 203.1 / 212.8 | 144.6 / 182.2 |

- C beat A at 2K in both orders; 1K and 8K split. At 2K, A saw
  0.471 / 1.952 thread-seconds of runnable delay vs C's
  0.242 / 1.071. At 8K in reverse, A saw 1.451 vs C's 0.073.
  These are not controlled estimates of the gain.
- At Long, C lost both wall means (+1.59 / +2.95 ms per call)
  and used more CPU. Runnable delay in the loops was 0.420 / 0.086 s
  for A vs 0.417 / 0.321 s for C. Keep the repeated 2K win with
  this trade-off. No context threshold: the recurrent bank and
  work per head are independent of retained KV length.
- H won seven of eight decode means. C's reverse win at 8K
  (40.72 vs 43.70) came with substantial variation:
  H used 106.3 / 174.9 ms of CPU per token across orders despite
  little runnable delay. No decode parity claim.

Seconds for prefill and prefill + 64 calls, excluding selection
and audits. C beat H on both in both orders at every length.
No prefill speedup claimed over A. Not endpoint latency.

| IDs | A prefill | C prefill | H prefill | A sum | C sum | H sum |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 2.38 / 3.26 | 2.36 / 2.60 | 3.09 / 3.38 | 3.92 / 5.26 | 3.94 / 4.36 | 4.35 / 4.68 |
| 2,053 | 5.12 / 7.45 | 4.85 / 5.61 | 6.58 / 7.16 | 7.17 / 9.53 | 6.52 / 7.56 | 7.86 / 8.69 |
| 8,192 | 26.93 / 31.38 | 26.04 / 30.15 | 33.90 / 47.41 | 29.43 / 34.77 | 28.58 / 32.76 | 35.61 / 50.21 |
| 16,389 | 70.34 / 91.42 | 76.61 / 81.30 | 91.84 / 115.27 | 74.19 / 95.28 | 80.56 / 85.35 | 94.16 / 118.18 |

**Correctness.** All 57 Q4_K_M prompt runs above, including H,
matched A on 64 greedy IDs and all 65 × 248,320 FP32 logits.
Every Rust arm matched all 42 state domains after prefill, step 1
and step 64. No cross-engine state comparison.

- Requested cancellation 30 ms into C prefill after
  128 / 128 / 8,064 / 16,256 committed IDs. Returned after
  32.1 / 31.1 / 34.1 / 35.5 ms. Root, position, fingerprint
  and domain bytes held.
- Also cancelled a one-ID logical batch on the pool after each full
  prompt (8 ms requested, 34.5 / 26.1 / 45.8 / 100.5 ms to return).
  Same root, position and fingerprint with a snapshot and a sibling
  draft held. After each restore, commit rejected the stale draft.
  Retry matched A on all IDs, vectors and three sets of state.
- Same A/C parity for 0.8B Q8_0 at 8,192 and original mixed GGUFs
  (0.8B, 2B) at 2,053. Recovery and other-file checks could overlap
  builds and tests. No speed comparisons there.

Private network: strict all-target Clippy on core, CPU and Qwen3.5,
eight debug GDN and attention tests, 588 release library tests
(13 ignored), 14 real Qwen transaction, trace and fault tests and
`scripts/check.sh --phase source` passed. No new full workspace,
serving or GPU gate.

## CPU Q8_K correction reuse — 21 Dec

L5, cached Qwen3.5 0.8B Q4_K_M, [same four-core protocol](#cpu-single-reader-attention--21-dec).
64 greedy feedback calls per prompt. A = `d861ca71`, H = llama.cpp
1.1.1 Haswell-only. No overlapping builds or other benchmarks of
ours during timing. Process CPU includes spinning. Runnable delay
can overlap work. No perf counter throttling reported.

**B: pair once per activation.** GGML x86 `quants.c` pairs the
16-code Q8_K sums inside each Q4_K/Q5_K dot. vLLM CPU `35e920d`
`sgl-kernels/gemm.cpp` prepares compensation during packing, but
for a different AVX-512 weight layout. Keep the GGUF bytes and GGML arithmetic:
[pack eight signed sums](../../../../crates/zerogravity-cpu/src/source/quantization.rs)
of 32 codes in existing x86-64 padding (320 bytes per block,
unchanged). The original 16-code sums remain available to Q6_K
and other consumers. [AVX2](../../../../crates/zerogravity-cpu/src/source/quantization/avx2.rs)
reuses the pairs for affine dots, tiled metadata and per-block
grid corrections. No change to integer lanes, FP32 corrections
or FMA order.

- Release `dot_k`: four static `vphaddw` sites → zero. Across
  standalone 1K+2K runs, 342.14–342.19 → 341.61–341.70 billion
  retired user instructions **including prefill**. Not a decode
  speed estimate.
- Adjacent B–A, A–B, then A–B, B–A. Mean ms per call A → B;
  pooled 256 calls per arm. Pair 2's B continues through 8K and
  also appears in the first sweep below.

| IDs | Pair 1 | Pair 2 | Pair 3 | Pair 4 | Pooled mean | Pooled p95 |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 24.13 → 25.62 | 29.87 → 24.05 | 26.26 → 25.61 | 25.92 → 25.90 | 26.54 → 25.29 | 34.14 → 31.06 |
| 2,053 | 28.03 → 31.65 | 30.39 → 26.66 | 28.67 → 28.46 | 32.57 → 29.79 | 29.91 → 29.14 | 38.06 → 37.54 |

Keep B. Mean latency fell in three pairs per length (pooled
−4.7% / −2.6%). One slow A drives the 1K mean; pooled medians
25.09 → 24.89 and 28.60 → 27.57 ms. Mean runnable delay per
loop 0.245 → 0.119 and 0.355 → 0.413 thread-seconds. Neither
percentage isolates the effect of pairing.

**Where time goes.** Separate instrumented B run, same 64
calls. Mean wall ms per token, including waits within each region.
These are not CPU-cycle shares. Timers removed before qualification.

| IDs | Q4_K/Q5_K | Q6_K | Copy | Prepare | GDN | Validate | QK | Softmax | PV | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 11.94 | 9.37 | 2.19 | 0.67 | 0.81 | 1.16 | 1.16 | 0.12 | 1.25 | 31.30 |
| 2,053 | 11.45 | 8.98 | 2.02 | 0.56 | 0.75 | 1.18 | 2.25 | 0.22 | 2.29 | 32.56 |
| 8,192 | 9.97 | 7.99 | 2.11 | 0.67 | 0.71 | 1.09 | 7.70 | 0.86 | 9.26 | 44.91 |

- Projection calls include packing and scheduling. Just 17 Q6_K
  calls took ~80% as long as the 134 affine K projections together.
  Total includes other work. Runnable delay over the loops was
  1.12 / 0.79 / 0.40 thread-seconds. No scaling inference for GEMV.
- Copy = 18 recurrent `Arc::make_mut` calls. Prepare = input and
  bank validation plus output allocation. GDN = parallel update
  and checks. Validate = full state check at publication. At 2K,
  copy and publication validation alone cost ~3.2 ms.

**QK.** GGML `vec.cpp` preserves four-register FP32 reductions.
vLLM `cpu_attn_impl.hpp` groups queries sharing a KV head when
the tile fits. For one reader with four siblings of width 256,
try one four-dot call per key (C) or two pair calls back-to-back
per key (D), both on B. Original B traverses a 16-key block per
pair. B → C → D, then D → C → B. Mean ms per call at 8K:

| Schedule | Wall | CPU | Runnable delay per loop (s) |
|---|---:|---:|---:|
| B | 47.32 / 39.99 | 147.5 / 136.8 | 0.967 / 0.056 |
| C | 54.75 / 41.87 | 164.6 / 137.1 | 1.416 / 0.312 |
| D | 49.08 / 41.08 | 152.6 / 138.0 | 1.019 / 0.179 |

Keep the existing selector and generic dot. Both alternatives
lost both 8K means. Release `qk_avx2` had 0 / 10 / 44 static YMM
stack accesses in B / C / D. Runnable delay also rose. At Long,
B → D → B gave 68.49 → 91.61 → 71.46 ms per call. External
load rose during D: even its unchanged prefill saw 91.2 s
runnable delay vs 17.4 / 28.0 s. Not an isolated Long loss.

**Full sweeps.** A → H → B, then B → H → A by length, with
the other comparisons and builds between runs. Mean ms per
feedback call, first / reverse.

| IDs | A wall | B wall | H wall | A CPU | B CPU | H CPU |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 24.40 / 32.30 | 24.05 / 24.19 | 20.57 / 20.53 | 82.2 / 88.9 | 82.2 / 82.2 | 81.9 / 81.8 |
| 2,053 | 25.81 / 34.74 | 26.66 / 25.58 | 21.02 / 25.77 | 87.9 / 103.6 | 90.0 / 87.9 | 84.2 / 100.7 |
| 8,192 | 46.17 / 46.53 | 47.32 / 39.99 | 32.19 / 49.91 | 144.1 / 147.4 | 147.5 / 136.8 | 128.6 / 171.0 |
| 16,389 | 64.58 / 120.55 | 68.49 / 71.46 | 36.41 / 43.20 | 213.5 / 294.9 | 217.5 / 213.4 | 145.9 / 172.8 |

- Against A, B won both 1K means but lost the first 2K, 8K
  and Long comparisons. A's reverse runs saw much more runnable
  delay, especially at Long (7.055 vs B's 1.761 thread-seconds).
  No reliable long-context speedup.
- H won six of eight decode means and **all eight medians**.
  In reverse order at 8K, H had 1.797 s of runnable delay vs
  B's 0.056 s. Its median was still lower (36.15 vs 39.15 ms).
  At 2K in reverse, B won the mean by only 0.20 ms. No decode
  parity claim.

Seconds for prefill and prefill + 64 calls, excluding selection
and audits. B beat H on both measures in all eight comparisons.
Against A, B lost every first-order prefill and won every reverse
prefill. Not endpoint latency.

| IDs | A prefill | B prefill | H prefill | A sum | B sum | H sum |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 2.35 / 3.63 | 2.48 / 2.49 | 4.05 / 3.57 | 3.91 / 5.70 | 4.02 / 4.04 | 5.37 / 4.89 |
| 2,053 | 4.83 / 6.84 | 5.19 / 5.09 | 7.79 / 8.90 | 6.48 / 9.06 | 6.90 / 6.73 | 9.14 / 10.55 |
| 8,192 | 25.62 / 33.69 | 28.15 / 27.67 | 42.02 / 46.58 | 28.57 / 36.67 | 31.18 / 30.23 | 44.08 / 49.77 |
| 16,389 | 79.63 / 107.34 | 81.82 / 91.08 | 100.94 / 120.76 | 83.77 / 115.05 | 86.21 / 95.65 | 103.27 / 123.53 |

**Correctness.** All 54 Q4_K_M prompt runs above, including H,
matched A on all 64 greedy IDs and all 65 × 248,320 FP32 logits.
Every Rust run also matched all 42 state domains after prefill,
step 1 and step 64. No cross-engine state comparison.

Requested cancellation after 30 ms during B prefill with
128 / 128 / 8,064 / 16,256 committed IDs. Returned after
36.4 / 33.0 / 35.3 / 35.4 ms. Position, root, fingerprint and
domains held. Restore rejected stale proposals; retry matched A
on all IDs, logits and three sets of domains. Same A/B parity
on 0.8B Q8_0 at 8,192 IDs and both original mixed GGUFs
(0.8B and 2B) at 2,053. Some controls overlapped checks;
none used for speed comparisons.

Passed in private-network isolation: strict all-target Clippy
for core, CPU and Qwen3.5; 14 debug quantization and attention
tests; 588 release library tests (13 ignored); 14 real Qwen
transaction, trace and fault tests; `scripts/check.sh --phase source`.
No new full workspace, serving or GPU gate.

## CPU decode head scheduling — 21 Dec

L5, [same four-core Q4_K_M protocol](#cpu-single-reader-attention--21-dec).
A = `2f9fed42` (serial GDN heads); B = parallel heads; H = Haswell-only
llama.cpp 1.1.1. Fresh sessions, 64 greedy calls per prompt. No
overlapping builds or other benchmarks of ours during timings.

**Profile.** Separate A run. Period-weighted `cycles:u` inside the
individual forward calls only (433 Hz requested). Linux throttled
sampling. Use these as leads, not wall fractions. At 8K the profiled
loop had 1.735 thread-seconds of runnable delay vs 0.036 without
sampling. Do not use the profiled run for timings.

| IDs | Samples | K-block dots | QK | PV | GDN step AVX2 |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 2,293 | 79.4% | 3.6% | 4.1% | 1.1% |
| 2,053 | 2,391 | 75.3% | 6.8% | 5.5% | 1.1% |
| 8,192 | 3,539 | 44.5% | 21.7% | 23.5% | 0.5% |

**GDN.** A serial step can idle other cores. Its symbol excludes
copy-on-write, bank validation and waits. GGML `ops.cpp` splits value
heads × sequences; vLLM CPU `35e920d` `sgl-kernels/fla.cpp` also
splits heads × batch, with different state and arithmetic. Reuse
[our own head split](../../../../crates/zerogravity-cpu/src/ops/gdn.rs)
only in untraced native Qwen3.5 GGML single-token work already on a
multi-worker pool. No new pool or change to multi-row prefill.
Validate the bank before mutation; workers own disjoint proposal
matrices and outputs. No change to reductions, provider calls,
finite checks or publication.

Adjacent B–A, A–B, then A–B, B–A pairs. Mean ms per call, A → B.
The second B also opens the strip comparison below.

| IDs | Pair 1 | Pair 2 | Pair 3 | Pair 4 |
|---:|---:|---:|---:|---:|
| 1,024 | 26.36 → 23.85 | 24.78 → 25.77 | 27.11 → 25.91 | 24.95 → 27.09 |
| 2,053 | 26.63 → 26.10 | 27.28 → 26.48 | 29.10 → 26.44 | 27.19 → 25.63 |

- Keep B for the repeated 2K latency win. Pooled 256 calls per
  arm: mean 27.55 → 26.16 ms (−5.0%), median 26.37 → 25.60,
  p95 34.54 → 28.81. Process CPU 88.62 → 89.03 ms. Mean runnable
  delay per loop fell 0.203 → 0.071 thread-seconds, though it
  rose in pair 1. Don't attribute the full gain to the change.
- 1K split. Mean 25.80 → 25.66 ms, median 24.84 → 24.05,
  p95 **31.24 → 33.26**. CPU 82.59 → 83.90 ms. Mean runnable
  delay rose 0.162 → 0.288 s. No CPU or tail-latency win at 1K.

**PV locality.** Hold parallel GDN fixed. Test 128 → 32 → 64,
then 64 → 32 → 128 channels. Separately visit eight lanes at a
time with 128 channels. Same 32-lane FMA tree and four siblings.
Mean ms per call at 8,192 IDs:

| Strip | Wall | CPU | Voluntary switches per loop |
|---|---:|---:|---:|
| 128 | 40.26 / 39.52 | 136.1 / 134.4 | 7,516 / 7,451 |
| 32 | 40.92 / 41.69 | 139.3 / 140.7 | 9,116 / 9,123 |
| 64 | 40.26 / 39.52 | 138.0 / 134.7 | 8,156 / 8,092 |
| 128, blocked lanes | 40.85 / 42.46 | 136.9 / 140.2 | 7,657 / 7,643 |

Keep the original 128. At 1K, 32 beat 128 on both means
(24.29 / 24.26 vs 25.77 / 24.89), with less runnable delay;
at 2K it lost both (28.97 / 28.04 vs 26.48 / 26.57). At 8K,
64 tied on wall time but used more CPU. Blocking lost both
8K means, also with more runnable delay. No new selector.

**Full sweeps.** A → H → B, then B → H → A by length, with the
profile, strip trials, builds and short pairs between runs, not
overlapping them. The first B at 1K/2K is also in pair 2 above.
Mean ms per feedback call. CPU includes any spinning.

| IDs | A wall | B wall | H wall | A CPU | B CPU | H CPU |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 24.68 / 26.15 | 25.77 / 24.89 | 19.67 / 20.10 | 80.0 / 83.4 | 84.2 / 83.4 | 78.5 / 80.1 |
| 2,053 | 26.53 / 26.60 | 26.48 / 26.57 | 20.37 / 20.50 | 86.4 / 87.3 | 89.9 / 90.3 | 81.5 / 82.0 |
| 8,192 | 39.92 / 45.16 | 40.26 / 39.52 | 27.76 / 27.13 | 132.6 / 143.5 | 136.1 / 134.4 | 111.1 / 108.4 |
| 16,389 | 58.75 / 62.81 | 58.86 / 58.89 | 36.89 / 38.99 | 195.3 / 200.9 | 198.1 / 198.0 | 147.5 / 156.1 |

The wider comparison shows much less separation at 2K (under
0.2% in both orders). Wall minus CPU/4 fell from 4.93 / 4.79 to
4.00 / 3.98 ms, but CPU/4 rose by 0.88 / 0.77 ms. More of the
cores were busy, not necessarily doing useful work.

1K and 8K split. At 8K, A had 0.036 / 0.502 s of runnable delay
over 64 steps vs B 0.128 / 0.057 s.
Long also split. A's reverse prefill alone saw 28.32 s of
runnable delay vs 4.38 in the first run. Its decode loop saw
0.457 vs 0.047 s; B saw 0.033 / 0.080 s. Don't read the reverse
8K and Long wins as isolated gains.

Seconds for prefill and prefill + 64 timed calls, excluding token
selection and audits. Not endpoint latency.

| IDs | A prefill | B prefill | H prefill | A sum | B sum | H sum |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 2.29 / 2.88 | 2.40 / 2.47 | 3.17 / 3.22 | 3.87 / 4.55 | 4.05 / 4.07 | 4.43 / 4.51 |
| 2,053 | 4.73 / 5.54 | 5.05 / 5.23 | 6.62 / 6.70 | 6.43 / 7.24 | 6.75 / 6.93 | 7.92 / 8.01 |
| 8,192 | 24.84 / 26.95 | 26.40 / 26.95 | 34.10 / 34.98 | 27.40 / 29.84 | 28.97 / 29.48 | 35.88 / 36.72 |
| 16,389 | 71.97 / 85.43 | 72.81 / 73.30 | 92.21 / 94.08 | 75.73 / 89.45 | 76.57 / 77.07 | 94.57 / 96.58 |

B lost every decode comparison with H but still finished prefill
plus 64 calls sooner at all four lengths. No prefill improvement
claimed over A. At 2K, B used 3.40 cores vs H ~4; at Long,
3.36–3.37 vs ~4. B − H at Long averaged 20.93 ms per call:
11.58 ms in process CPU time ÷ 4, the rest including serial work
and waits. No throttling reported on counter-only runs.

**Correctness.** Q4_K_M: every greedy ID and every FP32 logit
matched, including H (65 × 248,320 words per prompt). All Rust
arms matched A on all 42 state domains at prefill, step 1 and
step 64. No cross-engine state comparison.

Requested cancellation after 30 ms during B prefill with
128 / 128 / 8,064 / 16,256 committed IDs. Returned after
31.4 / 31.4 / 32.2 / 36.1 ms. Position, root, fingerprint
and domains held. Restore rejected stale proposals; retry
matched A on all IDs, vectors and three sets of domains.
Same A/B parity on 0.8B Q8_0 at 8,192 and the original mixed
0.8B and 2B GGUFs at 2,053. These runs could overlap checks;
no timing comparisons.

Passed under private-network isolation: strict all-target Clippy
for core, CPU and Qwen3.5; nine debug worker, attention and GDN
tests; 588 release library tests (13 ignored); 14 real Qwen
transaction, trace and fault tests; `scripts/check.sh --phase source`.
No new full workspace, serving or GPU gate.

## CPU single-reader attention — 21 Dec

L5, cached Unsloth Qwen3.5 0.8B Q4_K_M. [Same four-core
protocol and prompts](#cpu-q4_k_m-prefill-and-feedback--21-dec).
Fresh sessions, 128-ID Rust transactions, 512-ID logical batches,
FP32 KV. Wall time per call through all logits; selection, output
collection and state audits excluded. Each Rust session kept snapshots
at prefill and after the first of 64 greedy steps. Private network,
165 s per process. Counters only, no overlapping benchmarks or
builds of our own during timings.

- A = `71b71bf8`; H = llama.cpp 1.1.1 Haswell-only, no BLAS,
  repacking, flash attention or offload.
- B = [shared attention](../../../../crates/zerogravity-cpu/src/ops/attention.rs).
  From 512 keys at width ≥64, schedule a single retained reader
  across the existing KV-head × 256-key stripes. For dense vector
  PV from 512 values, use four siblings × 128 channels when both
  dimensions divide evenly. Each AVX2/FMA task owns all 32 lanes
  (64 KiB of sums). Same FMA and padding order, unchanged sparse
  mask lanes. No transposition, new pool or eight-lane substitution.
- C = B plus [one pool entry](../../../../crates/zerogravity-model-qwen35/src/lib.rs)
  around the dependent operators in a native GGML token draft.
  No change to provider invocation, traces, reference-session
  dispatch, root validation or publication.

**Attention.** A → H → B, then B → H → A. Mean ms per decode;
process CPU includes any spinning. Paired values follow run order.

| IDs | A wall | B wall | H wall | A CPU | B CPU | H CPU |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 30.46 / 35.12 | 33.14 / 29.04 | 20.15 / 20.14 | 85.7 / 95.7 | 97.2 / 88.9 | 80.6 / 80.7 |
| 2,053 | 39.69 / 39.11 | 31.77 / 30.12 | 20.52 / 20.58 | 95.6 / 96.9 | 96.9 / 93.9 | 82.4 / 82.7 |
| 8,192 | 75.64 / 88.21 | 45.41 / 56.71 | 27.20 / 27.25 | 130.3 / 147.2 | 141.0 / 144.1 | 108.6 / 109.0 |
| 16,389 | 168.34 / 190.75 | 66.58 / 65.80 | 37.27 / 39.24 | 224.5 / 249.3 | 207.3 / 205.9 | 149.2 / 156.8 |

B split 1K (+8.8% / −17.3%) and cut wall time in both orders
from 2K up: 20–23%, 36–40%, then 60–66%. Not all of that is
less CPU work. At Long, B averaged 3.11 / 3.13 occupied cores
vs A 1.33 / 1.31. At 8K, B's second run spent 4.04 aggregate
thread-seconds runnable but not running vs 1.11 in the first.
H's queue delay stayed below 0.002 s per feedback loop. Delay can
overlap work. B still incurred 20,554–24,481 voluntary switches
per 64 calls. H had none.

**Worker entry.** C → B → C, a separate comparison. Mean,
median, nearest-rank p95 and process CPU in ms per step. Cores =
CPU / wall. Queue and voluntary switches cover the whole loop.

| IDs | Mean | Median | p95 | CPU | Cores | Queue (s) | Voluntary |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 26.51 / 29.23 / 27.24 | 25.5 / 28.5 / 26.1 | 31.7 / 36.2 / 32.0 | 82.8 / 87.4 / 83.0 | 3.12 / 2.99 / 3.05 | 0.38 / 1.15 / 0.57 | 5932 / 22285 / 5859 |
| 2,053 | 27.32 / 31.46 / 27.95 | 26.4 / 31.0 / 26.6 | 31.5 / 36.3 / 34.8 | 88.3 / 93.6 / 89.8 | 3.23 / 2.98 / 3.21 | 0.13 / 1.36 / 0.22 | 6628 / 21683 / 6436 |
| 8,192 | 40.09 / 46.76 / 40.83 | 39.7 / 45.6 / 40.0 | 42.6 / 52.7 / 43.8 | 132.8 / 144.1 / 135.2 | 3.31 / 3.08 / 3.31 | 0.02 / 1.27 / 0.08 | 7576 / 24201 / 7669 |
| 16,389 | 59.12 / 66.47 / 74.48 | 58.9 / 64.8 / 71.2 | 59.9 / 78.6 / 93.9 | 197.0 / 207.2 / 229.8 | 3.33 / 3.12 / 3.09 | 0.01 / 1.39 / 1.14 | 8214 / 24240 / 8426 |

Keep the single entry. Versus B, C cut voluntary switches by
65–74% overall. Mean latency fell by 6.8–14.3% in all six 1K–8K comparisons.
Long split (−11.1% / +12.0%). The second C run also used more CPU
time; even its prefill, outside the change, saw 22.03 s of queue
delay vs 3.82 in the first. Do not attribute the Long difference
to handoffs alone. Counters reported no throttling.

**Comparison with the original engines.** A and H above precede
both C runs; these are not interleaved C/H timings. Seconds per
session. Sum = prefill + 64 timed calls. Not endpoint latency.

| IDs | A prefill | H prefill | C prefill | A sum | H sum | C sum |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 2.35 / 2.82 | 3.21 / 3.33 | 2.55 / 2.59 | 4.30 / 5.07 | 4.50 / 4.62 | 4.24 / 4.33 |
| 2,053 | 4.89 / 5.49 | 6.62 / 6.91 | 5.18 / 5.16 | 7.43 / 7.99 | 7.93 / 8.23 | 6.93 / 6.95 |
| 8,192 | 26.10 / 28.98 | 34.97 / 36.58 | 27.01 / 28.29 | 30.94 / 34.63 | 36.71 / 38.32 | 29.57 / 30.90 |
| 16,389 | 74.48 / 86.10 | 96.32 / 104.74 | 74.13 / 86.84 | 85.25 / 98.30 | 98.70 / 107.25 | 77.92 / 91.60 |

- C beat A on decode at every length. H still won decode,
  but C finished prefill plus 64 calls sooner on all four prompts.
  Prefill vs A varied; no prefill gain claimed.
- Mean C − H decode gap at 1K: 6.73 ms, only 0.55 ms of it
  process CPU time ÷ 4. At 8K: 13.23 ms, of which 6.29 ms
  was CPU/4. The remainder includes serial work and waits.
  Revisit [GDN head scheduling](#cpu-gdn-heads) inside the worker
  scope. For the growing CPU cost, profile attention again before
  trying narrower strips. Release disassembly confirms one value
  vector feeds four FMAs, but 64 KiB of sums exceed L5's 32 KiB
  L1D per core.

**Correctness.** All four prompts ran 64 steps without EOG.
Every greedy ID and every FP32 logit matched H: 65 vectors ×
248,320 words × four prompts = 64,563,200 words per sweep.
All Rust arms matched A on all 42 state domains at prefill,
after one step and after 64. No cross-engine state comparison.

Cancellation requested at 30 ms during C prefill with 128 / 128 /
8,064 / 16,256 IDs committed returned after 31.4 / 30.3 / 32.3 /
35.1 ms. Position, root, fingerprint and domain bits held. Restore
rejected stale proposals; retry matched A on all 65 vectors and
three sets of domains. Recovery and other correctness runs could
overlap builds or checks; not timing comparisons.

On cached 0.8B Q8_0 at 8,192 IDs and the original mixed 0.8B
and 2B GGUFs at 2,053, A and C matched on 64 greedy IDs, all
65 logit vectors and the same three sets of 42 domains.

Passed: strict all-target Clippy for core, CPU and Qwen3.5, four
debug attention tests, 588 release library tests (13 ignored),
ten real Qwen transaction, trace and fault tests, and
`scripts/check.sh --phase source`. No new full workspace,
serving or GPU qualification.

## CPU Q4_K_M prefill and feedback — 21 Dec

L5, Rust `c6177579` (R) vs llama.cpp 1.1.1 Haswell-only (H).
Same cached Unsloth Qwen3.5 0.8B Q4_K_M file, F32 KV, four
physical cores, 512-token logical batches, no BLAS, repacking,
flash attention or offload. Rust commits 128 IDs at a time.
[Same inputs](#cpu-value-channel-waves--21-dec): raw prefixes
without BOS through 8K (identical to Q8_0), formatted Long
(16,389 IDs agreed by both tokenizers). Private network, 165 s
per process. No overlapping builds or concurrent benchmarks of our own.

**Prefill.** Fresh session through all terminal logits, excluding
load, feedback and state audit. Paired columns are R / H.
Queue = runnable thread-seconds across the process, not extra
wall time. First decode consumes the greedy token.

| IDs | Order | R (s) | H (s) | R vs H | CPU (s) | Queue (s) | First decode (ms) |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 1,024 | RH | 2.476 | 3.391 | −27.0% | 8.78 / 13.52 | 0.142 / 0.001 | 40.5 / 21.5 |
| 1,024 | HR | 2.987 | 3.402 | −12.2% | 9.74 / 13.50 | 1.552 / 0.096 | 41.1 / 23.4 |
| 2,053 | RH | 5.829 | 7.468 | −21.9% | 18.69 / 29.83 | 2.856 / 0.027 | 48.5 / 21.9 |
| 2,053 | HR | 5.708 | 6.920 | −17.5% | 19.87 / 27.66 | 0.978 / 0.003 | 47.9 / 21.1 |
| 8,192 | RH | 26.866 | 37.035 | −27.5% | 95.90 / 147.97 | 3.681 / 0.087 | 94.9 / 31.9 |
| 8,192 | HR | 32.015 | 35.818 | −10.6% | 109.73 / 143.13 | 8.576 / 0.104 | 123.0 / 30.6 |
| 16,389 | RH | 83.708 | 97.785 | −14.4% | 295.11 / 390.68 | 13.531 / 0.301 | 190.7 / 38.2 |
| 16,389 | HR | 76.505 | 97.598 | −21.6% | 277.65 / 390.24 | 5.520 / 0.067 | 183.4 / 37.6 |

**Growth.** Subtract 8K × 16,389/8,192 from Long (different
prompts). Residual = wall − CPU/4; includes waiting and serial
work. CPU time includes any spinning.

| Order | Wall (s) | CPU/4 (s) | Residual (s) |
|:---|---:|---:|---:|
| RH | 29.96 / 23.69 | 25.81 / 23.66 | 4.15 / 0.03 |
| HR | 12.45 / 25.94 | 14.53 / 25.97 | −2.07 / −0.03 |

- R won all eight prefill-only comparisons, including Long by
  14.4% / 21.6%. This compares current engines, not individual
  optimizations. Above-linear growth split. In RH the Rust Long
  prefix through 8,192 took 32.69 s vs 26.87 s on the separate
  8K control. In HR it took 28.72 vs 32.02 s. Do not infer a
  stable scaling advantage.
- Long R occupied 3.525 / 3.629 cores vs H 3.995 / 3.998. Across the
  whole Long processes including load, one decode and output checks,
  R used 980 / 939 G user cycles vs H 1,298 / 1,296 G. Counter
  runs reported no throttling.
- Both engines matched all 248,320 FP32 logits bitwise at every
  length in both orders, at prefill and after consuming the first
  greedy ID (3032, 7246, 13340, 760). Both Rust runs matched all
  42 state domains before and after first decode. No cross-engine
  state comparison.
- Requested cancellation at 30 ms on R with 128 / 128 / 8,064 /
  16,256 committed IDs. Returned after 32.8 / 32.2 / 33.0 /
  33.6 ms. Root, frontier, fingerprint and domain bits held;
  restore rejected stale drafts. Retry matched uninterrupted R
  on both complete vectors and both sets of 42 domains.

**Consecutive decode.** New sessions, same inputs. Fed the
greedy ID back 64 times without reaching EOG. No snapshots
between calls. Timed each Rust `forward` or H `llama_decode` through logits;
excluded greedy selection, output collection and audit. RH requested
433 Hz cycle sampling; HR used counters only. Sum = prefill plus
64 timed calls in that run, not endpoint latency. Values are R / H.

| IDs | Order | Mean ms | Median ms | p95 ms | Sum (s) |
|---:|:---|---:|---:|---:|---:|
| 1,024 | RH | 34.1 / 24.6 | 31.2 / 24.0 | 42.3 / 29.5 | 4.75 / 5.36 |
| 1,024 | HR | 30.8 / 19.6 | 30.3 / 19.5 | 32.3 / 20.2 | 4.68 / 4.57 |
| 2,053 | RH | 37.5 / 24.0 | 36.6 / 22.3 | 41.7 / 25.7 | 7.88 / 9.23 |
| 2,053 | HR | 38.0 / 21.2 | 36.2 / 21.2 | 48.8 / 21.7 | 8.01 / 8.43 |
| 8,192 | RH | 94.5 / 27.5 | 92.2 / 27.1 | 113.5 / 29.8 | 35.54 / 38.65 |
| 8,192 | HR | 81.1 / 27.3 | 80.6 / 26.8 | 87.6 / 28.7 | 33.26 / 37.86 |
| 16,389 | RH | 195.2 / 37.2 | 182.7 / 36.7 | 273.6 / 39.2 | 91.80 / 95.43 |
| 16,389 | HR | 177.4 / 36.6 | 177.3 / 36.5 | 182.1 / 37.1 | 86.13 / 101.07 |

- Every greedy input and every FP32 logit matched in both
  orders: 65 vectors × 248,320 words × four prompts per order.
  The first Long H profile was interrupted before prefill
  completed. Retained the completed R profile and reran H;
  RH was not contiguous at Long. HR ran without interruption.
- Decode lost in both orders at every length. Combined time
  split at 1K and favored R in both orders from 2K through
  Long. At Long the slower feedback consumed 10.1 s of the
  13.7 s prefill lead in RH.

**Where decode time grows.** Filter RH user-cycle samples to
the individual feedback calls. Linux throttled sampling. Treat
the relative costs as leads, not exact cycle or wall fractions.

- From 1K to 8K, R's AVX2 K-block dots stayed near 11.5 G
  sampled cycles over 64 calls. Query/key dots rose from
  0.50 to 4.11 G and attention values from 0.51 to 7.67 G.
  The two attention kernels account for about 92% of the
  increase (10.77 of 11.66 G).
- At 8K, R averaged 1.62 / 1.69 occupied cores during feedback
  vs ~4 for H. Runnable delay across the 64-call loop was
  3.13 / 2.21 thread-seconds on R vs under 0.002 on H.
  R also took 153 / 137 ms of CPU time per call vs 110 / 109.
  Queue delay overlaps work; CPU time includes any spinning.
- At Long, R occupied 1.28 / 1.31 cores. Value attention
  accounted for 46.4% of sampled cycles, K-block dots 26.1%
  and query/key dots 18.7%. The value pass is the first target.

**Target for the [next comparison](#cpu-single-reader-attention--21-dec).**
Before grouping, the 32-lane vector tree walked V independently for
each sibling. Six layers, eight query heads and two KV heads of
width 256 imply ~768 MiB of logical FP32 value reads per Long step
vs ~192 MiB for one pass per KV head. Not DRAM measurements.

Direct CPU only. No runtime changes, serving or GPU results.
No new full workspace gate.

## CPU value channel waves — 21 Dec

[Same L5 comparison and inputs](#cpu-attention-score-rows--21-dec).
A = `2404f72d`, B = whole channels for a single wave of groups,
H = llama.cpp 1.1.1 Haswell-only. Four physical cores.

**Where time went.** Instrument A on one deterministic 128-query
layer, eight 256-wide query heads and two KV heads. One warmup and
eight observations. Look at the last group to finish in each 16K
value pass. All were quartets. Times include descheduling.

| Mean µs | Pass | Normalize four | Validate and prepare | Low start / work | High start / work | Join |
|---|---:|---:|---:|---:|---:|---:|
| 14 readers, 128 passes | 4,908 | 407 | 96 | 2 / 2,221 | 2,213 / 2,144 | 30 |
| 8 readers, 32 passes | 2,664 | 338 | 47 | 3 / 2,251 | 9 / 2,245 | 9 |

Starts are relative to dispatch of the two channel strips. Join
counts only time from the later finish to return. With three
quartets and one pair, all workers were busy. The second strip
started a full strip late, not because it needed more arithmetic.
With two quartets the split kept all four workers busy.

**[Shared CPU selection](../../../../crates/zerogravity-cpu/src/ops/attention.rs).**
GGML redistributes small grids over workers; vLLM CPU
`35e920d` assigns groups by KV head and worker. Here the unit is a
group of up to four adjacent readers over one retained KV head.
When the number of groups equals the pool size, each full quartet
uses the existing grouped kernel for all 256 channels. Otherwise
keep two stealable 128-channel strips. No change to incomplete
groups, per-reader causal tails, reduction lanes or 64-token panels.

- Traverse the panels once instead of twice. Same value elements
  and FMAs. Stack accumulators: 128 KiB on one worker instead of
  64 KiB per half. The new L5 release grouped kernel frame reserved
  about 163 KiB, not a total stack bound. No tile heap allocation.
  Same 4 MiB score plan and pass count.
- At four workers with 128 queries per layer and a 32-reader cap,
  the first eligible span ends at 9,088 IDs. Through 16,384,
  4,848 readers per fully queried layer use the new path. They
  cover about 49% of causal query/key pairs. Logical count, not
  measured traffic. No change of schedule through 8K.

**Alternatives.** Five observations per direction, one warmup per
size. All warmup outputs matched A bitwise. At 16K, mean value
time was 98.96 ms with two strips, 108.84 ms running them serially,
94.65 / 99.76 ms with four / eight strips including next-lane
prefetch, 74.35 ms always using full width. Full width lost 8K
(42.12 vs 38.41 ms), and the eight-reader passes at 16K lost
parallelism. These runs overlapped other work on separate cores.

**Paired check.** In one binary alternate split vs whole when the
group count is a multiple of the pool size. Ten pairs per size,
alternating first position after warmup. Every output matched
bitwise. Repeat on the measurement cores with no other owned
work. Mean ms, including softmax in the value phase.

| IDs | Values, first | Values, repeat | Value CPU, repeat | Full attention, repeat |
|---:|---:|---:|---:|---:|
| 4,096 | 20.20 → 20.97 | 14.36 → 15.52 | 48.22 → 47.01 | 29.83 → 31.55 |
| 6,144 | 30.12 → 32.71 | 18.32 → 18.50 | 73.20 → 73.69 | 36.37 → 36.71 |
| 12,288 | 64.43 → 53.94 | 49.22 → 43.47 | 188.99 → 161.78 | 86.23 → 81.31 |
| 14,336 | 82.59 → 64.49 | 57.57 → 49.01 | 227.53 → 189.35 | 101.63 → 93.13 |
| 16,384 | 103.65 → 79.84 | 77.54 → 61.07 | 271.20 → 231.37 | 132.21 → 115.37 |

The two-wave cases (4K / 6K) lost both wall-time means, so B
keeps them split. The single-wave cases won 28/30 full attention
pairs on repeat. At 8K and 10K both variants chose identical
schedules; repeat means still moved 3.5% and 1.3%.

**Direct Q8_0 prefill.** Cached Unsloth Qwen3.5 0.8B. Same raw
prefixes through 8K and formatted 16,389-ID Long request (both
tokenizers agreed). F32 KV, 165 s cap per process. Seconds through
terminal logits; exclude load, decode and audit. Queue = aggregate
runnable thread-seconds, not additive wall time. Unsampled perf
counters, no reported throttling. AHB overlapped some operator
checks and compilation on other cores, particularly during H.
No concurrent work of our own in BHA.

| IDs | Order | A | B | H | Queue A → B |
|---:|:---|---:|---:|---:|---:|
| 1,024 | AHB | 4.119 | 4.503 | 4.222 | 0.099 → 0.404 |
| 1,024 | BHA | 4.413 | 4.519 | 4.582 | 0.102 → 0.615 |
| 2,053 | AHB | 8.809 | 9.305 | 9.048 | 1.403 → 0.967 |
| 2,053 | BHA | 9.257 | 8.996 | 9.684 | 1.331 → 0.736 |
| 8,192 | AHB | 40.313 | 46.382 | 48.164 | 3.674 → 9.024 |
| 8,192 | BHA | 42.645 | 42.493 | 47.340 | 3.428 → 3.593 |
| 16,389 | AHB | 104.210 | 105.227 | 124.861 | 9.074 → 6.663 |
| 16,389 | BHA | 108.588 | 105.399 | 115.533 | 7.402 → 7.563 |

- Against H, B split 1K and 2K, won 8K by 3.7% / 10.2% and
  Long by 15.7% / 8.8%. Do not attribute the short or 8K
  differences to channel scheduling. A also beat H at Long.
- Long B took 1.0% more time than A in AHB, 2.9% less in BHA
  with similar runnable delay. Mean time fell 1.0%, not a repeatable
  wall-time win. Within Long, A → B elapsed after ID 8,192 was
  61.42 → 62.50 s then 65.73 → 63.03 s.
- Long prefill CPU seconds: 383.40 → 390.04 then 402.15 → 391.66.
  Whole-process user cycles (including load, decode and audit) fell
  2.6% then 1.8%. Instructions fell 0.17% in both. The execution
  rate also varied: user cycles per task-clock ns were 3.67 → 3.51
  then 3.49 → 3.51. Keep the single-wave choice for its lower cycle
  cost and repeatable layer gain.

Subtract 8K × 16,389/8,192 from Long. These are separate prompts.
Residual = wall − CPU/4, including waits and serial work.

| Above linear, seconds | Wall A / B / H | CPU/4 A / B / H | Residual A / B / H |
|---|---:|---:|---:|
| AHB | 23.56 / 12.43 / 28.50 | 20.79 / 14.02 / 28.37 | 2.77 / −1.59 / 0.14 |
| BHA | 23.27 / 20.39 / 20.82 | 20.84 / 18.67 / 21.12 | 2.43 / 1.72 / −0.30 |

B’s above-linear wall growth was lower than H’s in both orders,
but only by 0.44 s in BHA. B’s unaffected 8K control differed
by 3.89 s between orders. No stable scaling margin.

**Parity.** In both orders all 248,320 terminal FP32 logits matched
A, B and H bitwise at every length. Greedy IDs: 3032, 7246, 13340,
760. Rust also matched all first-decode logits and the bits of
all 42 state domains before and after that decode.

**Recovery.** Request cancellation at 30 ms on B with 128, 128,
8,064 and 16,256 committed IDs respectively. The calls returned at
31.9 / 32.3 / 33.1 / 33.3 ms. Position, root, fingerprint and domain
bits held; restore rejected stale proposals. Retry matched A on
both complete logit vectors and all 42 domains at both boundaries.

The dense batch regression now checks both channel schedules on
the second KV head across a panel boundary, against full-plane
and scalar output. Debug and release passed on L5.

**Other weights.** A and B matched both logit vectors and both sets
of 42 domains on 0.8B Q4_K_M (first 12,288 Long IDs, four workers)
and original mixed Q4_0 on 0.8B and 2B (4,112 raw IDs, eight workers
on four physical cores). At eight workers a 32-reader batch covers
one wave, exercising full channels at 3,968 and 4,096 IDs. One
order with concurrent tests, not a speed comparison.

Private network: strict all-target Clippy and release libraries for
core, CPU and Qwen (588 passed, 13 ignored), ten real Qwen trace,
transaction and fault tests and `scripts/check.sh --phase source`
passed. No full workspace gate, GPU or serving run.

## CPU attention score rows — 21 Dec

[Same L5 setup and inputs](#cpu-attention-worker-waves--21-dec).
A = `c8f876a5`, B = reuse across reader batches, H = llama.cpp
1.1.1 Haswell-only. No change to reduction order, KV layout, pass
count or the 4 MiB score budget.

**[Shared CPU storage](../../../../crates/zerogravity-cpu/src/ops/attention.rs).**
A reused the score plane between KV groups, then dropped it at every
reader batch boundary. [Qwen3.5](../../../../crates/zerogravity-model-qwen35/src/host_math.rs)
now passes one `AttentionScores` through the whole layer span. Reserve
at the planned maximum once, without geometric growth. Each stripe
still writes its whole visible prefix. Capacity is not a mask or a
source of previous scores. No references to KV, queries or state
survive the call. Single-batch callers use the same primitive.

- Last 128 readers at 8K / 16K: 128 fresh score vectors become
  28 / 14. Logical FP32 initialization falls from 15.88 / 31.88 MiB
  to 3.49 / 3.50 MiB, counting only length increases per slot.
  Not measured traffic. Peak planned scores plus softmax scratch
  remain 3.94 MiB at both boundaries.
- GGML assigns independent output tiles. vLLM CPU `35e920d` plans
  tiles for its cache and arithmetic. Neither owns the successive
  causal views over these slabs. Reuse storage, not online softmax.

**Instrumented operator.** One 128-query layer, same geometry and
warmup as in [worker waves](#cpu-attention-worker-waves--21-dec).
Six observations each way on four physical cores.
Mean ms summed over passes. Setup ends at dispatch; row preparation
(reserve and resize) is part of setup. Start and finish measure the
mean time to each worker’s first stripe and from its last stripe to
return. Both include scheduling delays and count the full parallel
interval for workers without a stripe. Value finishes are stamped
after reduction, before output assembly. Key copy samples the
eighth 16-key block per full stripe, scaled by 16 and summed
across workers. It overlaps parallel work; do not add it to wall.

| QK, 8K / 16K | Wall | Setup | Row preparation | Start | Finish | Key copy |
|---|---:|---:|---:|---:|---:|---:|
| A | 36.85 / 75.13 | 9.76 / 13.93 | 8.92 / 12.86 | 1.27 / 3.17 | 1.42 / 3.09 | 15.96 / 70.65 |
| B | 31.00 / 59.58 | 3.06 / 3.39 | 2.31 / 2.29 | 0.75 / 1.03 | 1.57 / 2.10 | 17.36 / 62.90 |

- B shortened setup at all four sampled sizes, 4K through 16K.
  In separate controls at 16K, growing exactly on demand took
  6.90 ms of setup, reserving up front 2.40 ms and fresh zeroed
  vectors 20.68 ms. Those controls overlapped other work.
- At 16K in the seven-pair passes, the trailing pair finished last
  only 7/192 times for A and 5/192 for B. The mean value completion
  tail was 12.66 / 10.01 ms. Splitting that pair would not target
  the usual last finisher. Keep the existing channel split.
- A separate hint to prefetch the next key block into L2 used
  GGML’s one-block lookahead and the x86 T1 hint used by vLLM.
  QK took 27.86 vs B’s 31.00 ms at 8K, but 64.32 vs 59.58 ms at
  16K. Even unchanged value work varied substantially. No hint
  selected. Warmup outputs matched bitwise for every variant.

**Uninstrumented operator.** Alternate single-batch allocation and
planned reuse in the same release binary. Both call the same QK
implementation, not two builds. Same geometry and 128 queries as
above. Include validation, scores through drop, softmax, values
and output assembly. Exclude KV construction and comparison.
One warmup pair then eight pairs per length, alternating first
position. Repeat after model checks. Every output matched bitwise.

| IDs | Wall ms, first | Wall ms, repeat | CPU ms, first | CPU ms, repeat | Reuse faster |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 14.31 → 15.27 | 10.86 → 10.79 | 45.83 → 46.72 | 41.93 → 41.96 | 7/16 |
| 4,096 | 29.34 → 31.94 | 23.03 → 23.37 | 96.35 → 96.04 | 89.27 → 90.58 | 3/16 |
| 8,192 | 55.43 → 61.49 | 58.42 → 58.78 | 193.69 → 205.03 | 207.98 → 206.40 | 7/16 |
| 12,288 | 83.63 → 82.13 | 91.06 → 91.41 | 321.00 → 321.17 | 339.33 → 338.96 | 11/16 |
| 16,384 | 125.00 → 123.24 | 150.90 → 134.34 | 457.04 → 456.09 | 482.96 → 467.79 | 16/16 |

At 16K reuse cut wall time 1.4% then 11.0%, faster in all pairs.
At 4K and 8K it lost both means. The first 8K run included two
slow pairs (71.55 → 84.81 and 60.50 → 98.62 ms); on repeat the
loss was 0.6%. Keep reuse for bounded allocation and the repeatable
16K layer gain. No uniform operator or whole-prompt gain. Recheck
shorter prefixes alongside the next value scheduling change.

**Direct Q8_0 prefill, seconds.** First chunk through terminal logits.
Setup, audit and decode excluded. Queue = aggregate runnable
thread-seconds, not additive wall time. No perf sampling or reported
counter throttling. Some controls and compilation overlapped AHB on
separate cores. No concurrent builds of our own in BHA.

| IDs | Order | A | B | H | Queue A → B |
|---:|:---|---:|---:|---:|---:|
| 1,024 | AHB | 5.289 | 4.283 | 4.805 | 2.856 → 0.110 |
| 1,024 | BHA | 4.541 | 5.704 | 4.674 | 0.468 → 3.527 |
| 2,053 | AHB | 9.896 | 8.524 | 9.406 | 3.436 → 0.095 |
| 2,053 | BHA | 9.055 | 12.036 | 9.746 | 0.418 → 9.298 |
| 8,192 | AHB | 47.854 | 40.908 | 48.303 | 22.271 → 2.401 |
| 8,192 | BHA | 42.993 | 53.351 | 49.140 | 3.187 → 28.615 |
| 16,389 | AHB | 106.144 | 117.282 | 114.765 | 12.138 → 28.266 |
| 16,389 | BHA | 119.290 | 119.895 | 117.688 | 20.439 → 32.732 |

- Through 8K B finished first in AHB and last in BHA. At 8K
  runnable delay changed by over 19 thread-seconds between orders
  for both Rust builds, in opposite directions.
- B lost Long to A by 10.5% / 0.5% and to H by 2.2% / 1.9%.
  B occupied 3.52 / 3.50 cores vs A’s 3.64 / 3.57 and H’s
  3.99 / 3.99. B used 413 / 420 CPU seconds vs A’s 387 / 426.
- One more B immediately after the final A: 122.00 vs 119.29 s
  with similar aggregate queue delay (21.55 vs 20.44 s). Within
  that same Long prompt B took 55.48 vs 43.27 s through 8,192,
  then 66.52 vs 76.02 s for the rest. The repeat matched both
  Rust outputs and states. Similar totals can hide uneven load.

Subtract 8K × 16,389/8,192 from Long. These are separate prompts,
not a continuation. Residual = wall − CPU/4, including waits and
serial work. Above-linear growth changed order with load.

| Above linear, seconds | Wall A / B / H | CPU/4 A / B / H | Residual A / B / H |
|---|---:|---:|---:|
| AHB | 10.41 / 35.44 / 18.13 | 16.93 / 26.44 / 18.15 | −6.53 / 9.00 / −0.02 |
| BHA | 33.28 / 13.16 / 19.38 | 26.36 / 17.70 / 19.45 | 6.92 / −4.54 / −0.07 |

**Parity.** All 248,320 terminal FP32 logits matched A, B and H
bitwise in both orders. Greedy IDs: 3032, 7246, 13340, 760.
A and B also matched all first-decode logits and all 42 state
domains at both boundaries.

**Cancellation and recovery.** Request cancellation at 30 ms with
128 / 128 / 8,064 / 16,256 committed IDs respectively. Calls returned
in 33.8 / 32.5 / 35.5 / 34.9 ms. Position, root, fingerprint and
domain bits held. Restore rejected stale proposals. Retry matched
both A vectors and both states through first decode at every length.

**Other weights.** Both vectors and both sets of 42 domains also
matched A on cached 0.8B Q4_K_M (8,192 IDs) and original mixed
Q4_0 on both sizes (4,112 IDs). The latter differ in hidden width
(1,024 / 2,048) but share the 8:2 attention geometry. One order
with concurrent validation; not a speed comparison.

| A → B | Wall s | CPU s | Queue s |
|---|---:|---:|---:|
| 0.8B Q4_K_M | 36.14 → 37.43 | 124.62 → 128.55 | 7.74 → 8.88 |
| 0.8B Q4_0 | 29.45 → 29.43 | 106.92 → 106.68 | 4.14 → 4.93 |
| 2B Q4_0 | 75.79 → 66.78 | 276.46 → 235.94 | 15.56 → 23.14 |

Private network: strict all-target Clippy and release library
tests for core, CPU and Qwen (588 passed, 13 ignored), ten real
Qwen transaction, trace and fault tests and
`scripts/check.sh --phase source` passed. No full workspace
gate, GPU or serving run.

## CPU attention worker waves — 21 Dec

[Same L5 comparison](#cpu-value-panels-and-scaling--20-dec).
A = `bb3af6e5`, B = worker waves and score reuse, H = llama.cpp
1.1.1 Haswell-only. Four physical cores, ordinary F32 KV attention,
cached Unsloth Qwen3.5 0.8B Q8_0. Raw prefixes through 8K, original
formatted Long prompt (both tokenizers agreed), 165 s per process.

**[Shared scheduling](../../../../crates/zerogravity-cpu/src/ops/attention.rs).**
GGML divides independent output tiles among workers. vLLM CPU
`35e920d` sizes query tiles by cache and head grouping, with a
different softmax and reduction order. Keep complete heads and
the original score budget here.

- When a pass has one KV group, budget a full wave of pairs per
  Rayon worker set before filling partial waves. Balance individual
  pairs when a wave cannot fit, KV groups already split the work or
  planning occurs outside a Rayon worker. The planner must not create
  an untracked global pool. Same pass count, 4 MiB limit and ordered
  per-reader prefixes.
- For 128 IDs ending at 8,192, distribute 64 pairs as 14/14/12/12/12
  instead of 13/13/13/13/12. At 16,384, use eight batches of seven
  pairs and two of four. Across single-group batches per KV head,
  equal-cost waves fall 568 → 552 and 1,739 → 1,654 respectively.
  Staged key counts change by less than 0.02%. Not measured traffic.
- Allocate each score row once per reader batch. Every stripe
  overwrites its full causal range before normalization, so the next
  KV head needs neither fresh storage nor a clear. Qwen3.5 consumes
  this shared API; no weight-codec branch or new sparse/decode path.

**Where workers finish.** Direct operator diagnostic, not model
latency. One 128-query layer ending at each length, eight 256-wide
query heads, two KV heads, deterministic finite retained rows.
One warmup, six observations, repeat in reverse order. All warmup
outputs matched A bitwise at 4K, 8K, 12K and 16K. Phase times include
setup; values include normalization. Tail = sum over passes of
the mean interval from each worker’s last completed stripe or value
tile to the caller’s return from that phase. It includes join work,
descheduling and output assembly; it is not pure idle time.

| Mean ms, 8K / 16K | QK | QK tail | Values | Value tail |
|---|---:|---:|---:|---:|
| Pairs, original sizing | 31.48 / 66.96 | 1.57 / 2.18 | 35.48 / 89.99 | 5.08 / 18.16 |
| A, four readers | 29.22 / 64.16 | 0.95 / 1.87 | 30.82 / 82.41 | 4.06 / 15.55 |
| Waves alone | 33.93 / 73.75 | 1.09 / 1.83 | 27.95 / 76.15 | 2.07 / 9.09 |
| B, waves and reuse | 27.69 / 62.38 | 0.91 / 2.05 | 28.20 / 77.95 | 2.50 / 9.47 |

Waves alone shortened the value tail, but QK got slower. Reusing
the score rows recovered that cost. Keep four readers over pairs.
This diagnostic does not isolate allocator time.

**[Token-axis PV](../../../../crates/zerogravity-cpu/src/ops/attention/packed.rs).**
Port the GGML llamafile FP32 4×3 register tile to the slab layout.
Transpose one 64-token × 64-channel strip with the same AVX2 word
shuffle as activation packing. Four readers share the 16 KiB strip.
The 16 head outputs keep eight ordered FMA lanes each (32 KiB of
sums); weights use another 4 KiB. Transpose sums back once and use
the existing causal suffix, masked padding and final reduction.
No second KV store.

A separate waves-only comparison included packing, strip assembly
and normalization. One finish stamp per strip in both versions.
All four sizes matched A bitwise. The packed prototype lost both
wall-time orders through 12K. At 16K the order flipped with
load. Mean process CPU time rose at every length. Keep the kernel
without a selector. A layout with contiguous tokens per channel
would avoid packing and was not tested.

| Value phase, direct → packed | Wall ms, first | Wall ms, reverse | Mean CPU ms |
|---|---:|---:|---:|
| 8K | 27.97 → 35.99 | 27.80 → 37.90 | 100.38 → 120.80 |
| 16K | 79.47 → 95.33 | 98.77 → 79.68 | 267.97 → 282.45 |

**Direct prefill in seconds.** From first chunk through terminal
logits. Setup, audit and first decode outside the timer. Queue =
aggregate runnable thread-seconds, not additive wall time. No perf
sampling or reported counter throttling. Timings precede the guard
against starting Rayon during planning. The measured full chunks
already run inside the projection pool; the final five IDs cannot
fill a wave.

| IDs | Order | A | B | H | Queue A → B |
|---:|:---|---:|---:|---:|---:|
| 1,024 | AHB | 4.543 | 4.413 | 5.910 | 0.665 → 0.155 |
| 1,024 | BHA | 4.443 | 4.275 | 4.443 | 0.147 → 0.116 |
| 2,053 | AHB | 9.040 | 8.668 | 12.626 | 0.975 → 0.386 |
| 2,053 | BHA | 9.434 | 9.354 | 9.326 | 1.238 → 1.128 |
| 8,192 | AHB | 42.299 | 40.725 | 63.034 | 4.257 → 1.193 |
| 8,192 | BHA | 43.475 | 42.728 | 45.459 | 4.032 → 3.548 |
| 16,389 | AHB | 145.529 | 104.300 | 138.387 | 54.692 → 3.308 |
| 16,389 | BHA | 123.028 | 107.363 | 124.143 | 39.984 → 6.934 |

- B finished first except for H’s 28 ms lead at 2,053 in BHA.
  Do not credit short-prompt changes to wave sizing. AHB overlapped
  other builds and some operator checks on separate cores.
- In BHA at 8K, B took 1.7% less wall time than A (158.84 vs 161.03
  CPU seconds) and 6.0% less than H. At Long B beat H by 24.6% /
  13.5%, but A suffered far more runnable delay than B in both
  orders. In BHA at 14,336 IDs, A and B were only 2.12 s apart.
  A’s final 2,053 IDs took 32.10 vs 18.56 s as host load surged.
  No clean estimate of the Long gain over A.

Subtract 8K × 16,389/8,192 from Long for each clock. Residual =
wall − CPU/4, including serial work, descheduling and joins.
These are different prompts. This is a growth comparison, not a
time breakdown for a continuation.

| Above linear, seconds | Wall A / B / H | CPU/4 A / B / H | Residual A / B / H |
|---|---:|---:|---:|
| AHB | 60.91 / 22.83 / 12.28 | 42.57 / 20.34 / 13.03 | 18.34 / 2.49 / −0.75 |
| BHA | 36.05 / 21.88 / 33.20 | 23.95 / 19.68 / 32.85 | 12.11 / 2.20 / 0.35 |

B occupied 3.74 / 3.69 cores at Long vs H’s 3.99 / 3.99.
Above-linear wall growth favored H then B. H’s 8K time alone
varied by 17.58 s. No consistent scaling lead. In the separate
16K operator diagnostic B’s QK wall − CPU/4 was 9.89 ms with
only 2.05 ms at the end. Measure setup and worker start times
before attributing this difference to the final join.

**Exactness.** In both orders all 248,320 terminal FP32 logits
matched across A, B and H at every length. Greedy IDs: 3032,
7246, 13340, 760. A and B also matched the next full logits and
all 42 state domains before and after that decode, bit for bit.

**Final guard and recovery.** Rebuilt after restricting pool queries
to Rayon workers. Q8_0 cancellation requested at 30 ms with 128 /
128 / 8,064 / 16,256 committed IDs returned after 33.2 / 35.7 /
31.9 / 35.7 ms. Position, root and all prior state bits held.
Restore rejected stale proposals. Retry matched both A vectors
and both states through first decode at every length.

The final build also matched A at both boundaries on 0.8B Q4_K_M
(8,192 IDs) and original mixed Q4_0, 0.8B and 2B (4,112 IDs).
These one-order runs overlapped other checks and establish
equivalence, not speed. Queue varied; do not infer a Q4 gain.

| Guarded checks, A → final | Wall s | CPU s | Queue s |
|---|---:|---:|---:|
| 0.8B Q4_K_M | 33.55 → 34.52 | 119.38 → 121.29 | 3.00 → 5.21 |
| 0.8B Q4_0 | 28.46 → 28.42 | 104.73 → 104.11 | 3.08 → 3.95 |
| 2B Q4_0 | 71.22 → 82.66 | 267.34 → 279.08 | 7.69 → 40.32 |

Private network: strict all-target Clippy and release libraries
for core, CPU and Qwen (588 passed, 13 ignored), ten real Qwen
transaction, trace and fault tests and `scripts/check.sh --phase source`
passed. No full workspace gate, GPU or serving run.

## CPU value panels and scaling — 20 Dec

L5, cached Unsloth Qwen3.5 0.8B Q8_0. A = `9b38d21b`, B = four
readers, H = llama.cpp 1.1.1 Haswell-only, ordinary attention.
[Same IDs, F32 KV, four physical cores and 165 s cap](#dense-cpu-reader-sizing--20-dec).
Fresh sessions through terminal logits. No setup, decode or audit
in the timed interval. All engines used the same IDs at each length.
Through 8K these are raw prefixes; Long is a formatted 16,389-ID
request, not a continuation. The 1K/2K controls skip the new kernel.

**Why the lead can shrink.** In the quieter first A/H comparison,
A led by 2.71 s at 8K but only 1.65 s at Long. For each clock,
subtract the 8K result × 16,389/8,192 from Long:

| Seconds above linear growth | A | H |
|---|---:|---:|
| Wall | 26.42 | 22.64 |
| Process CPU | 90.29 | 89.80 |
| CPU / 4 | 22.57 | 22.45 |
| Wall − CPU / 4 | 3.85 | 0.19 |

- The last row accounts for 3.66 s of the 3.78 s difference. A’s
  occupancy fell from 3.75 to 3.67 cores; H held 3.99–4.00. This
  includes serial work, joins and descheduling, not just one cause.
  At Long, A left 35.6 core-seconds unoccupied with only 4.2
  thread-seconds of recorded runnable delay. That measured delay
  alone cannot explain the gap. Process CPU also includes spinning:
  H’s OpenMP barrier accounted for about 6% / 2% of its 8K / Long
  samples.
- GGML `build_attn_mha` permutes queries. The ordinary KQ path sees
  strided queries, but V has contiguous token runs per channel and
  softmax produces a contiguous right operand. The Haswell profile
  includes llamafile's FP32 4×3 register tile. It reduces tokens in
  eight lanes. Rust's immutable V rows are contiguous **across channels**.
  Copying that kernel would require a different V layout or packing.
- vLLM CPU `35e920d` shares a channel vector across rows in
  `TileGemm161`, with different accumulation and online softmax.
  Reuse the independent channel axis, not a different summation tree.
  No vLLM timing here.

First order, approximate shares of sampled user CPU time in prefill.
Linux throttled every recording. Use these as clues, not isolated
operator timings. GGML symbols can include other operations.

| Engine | QK or `ggml_vec_dot_f32`, 8K → Long | Grouped PV or FP32 tinyBLAS, 8K → Long |
|---|---:|---:|
| A | 8.6% → 14.5% | 10.9% → 21.2% |
| B | 8.5% → 15.7% | 9.2% → 18.9% |
| H | 16.0% → 26.6% | 6.2% → 10.4% |

The two costs move in opposite directions relative to H. Multiplying
the Long shares by process CPU time gives roughly 83 vs 45 CPU seconds
for A vs H on values, but 57 vs 115 on keys. The value gap alone is
not evidence that the whole attention path is behind. Keep shared key
loads; investigate value layout separately from worker utilization.
Long PV sample shares across the four busiest threads ranged from
24.2–25.9% for A and 23.7–27.7% for B. This does not measure stalls
at individual joins.

**[Channel strips](../../../../crates/zerogravity-cpu/src/ops/attention.rs).**
In a single KV group of four 256-wide siblings, share each 64-token
panel across four adjacent readers. Two independent 128-channel
strips each keep 16 × 8 × 128 FP32 accumulators (64 KiB, unchanged).
Preserve the four-head register banks and eight-lane FMA tree. Each
reader finishes only its own causal suffix and masked padding.
No additional score plane or retained transpose.

Per fully queried layer and KV head, count complete shared panels
after 512 IDs in units of 256 channels. Two half-width visits count
as one. Through 8K: 259,200 → 159,384. Through 16,384:
1,043,584 → 568,676. This removes 38.5% / 45.5% of scheduled panel
coverage, not that fraction of FMAs, L1 loads or measured DRAM traffic.

**Direct prefill, seconds.** AHB sampled, BHA unsampled. Queue =
aggregate runnable thread-seconds; it overlaps work. Competing
builds changed load between and within runs.

| IDs | Order | A | B | H | Queue A → B |
|---:|:---|---:|---:|---:|---:|
| 1,024 | AHB | 4.187 | 5.361 | 4.311 | 0.213 → 3.591 |
| 1,024 | BHA | 5.369 | 4.670 | 5.321 | 1.253 → 1.101 |
| 2,053 | AHB | 8.285 | 10.259 | 8.861 | 0.230 → 4.637 |
| 2,053 | BHA | 10.794 | 10.219 | 11.193 | 3.339 → 2.661 |
| 8,192 | AHB | 40.184 | 50.029 | 42.898 | 1.763 → 13.399 |
| 8,192 | BHA | 53.337 | 51.649 | 54.758 | 20.017 → 20.248 |
| 16,389 | AHB | 106.814 | 120.870 | 108.462 | 4.196 → 32.138 |
| 16,389 | BHA | 158.345 | 127.872 | 125.426 | 52.933 → 33.241 |

- At 8K, BHA had similar queue delay for A and B. B used 174.52 vs
  180.40 process CPU seconds, finishing 3.2% sooner than A and 5.7%
  sooner than H. AHB reversed both results. Even 1K/2K flipped.
- Long: B lost to H by 11.4% and 2.0%. Against A, B lost 13.2%
  then won 19.2%, each time favoring the run with less queue
  delay. B occupied 3.43 / 3.45 cores vs 3.99 / 3.98 for H.
  Whole-process retired user instructions including setup, audit and
  first decode changed by less than 0.02% vs A in either order.
- An additional unsampled B immediately after the last A took
  131.535 s (449.91 CPU seconds, 38.782 queued). Exact vectors
  and states again, but still no low-contention Long pair.
- B vs H wall seconds above linear: 20.78 vs 22.64, then 24.54
  vs 15.88. In BHA, CPU / 4 accounted for 7.11 s of the 8.67 s
  difference, unlike the quieter A/H control. Neither a stable
  scaling lead nor a single cause follows from these runs.
- Both orders, all lengths: H matched all 248,320 terminal FP32
  logits bitwise. A and B matched both full vectors and all 42
  state domains before and after greedy decode (3032 / 7246 /
  13340 / 760). No cross-engine state or serving claim.

**Qualification.** Unsloth 0.8B Q4_K_M at 8,192 IDs and original
mixed Q4_0 on 0.8B and 2B at 4,112 IDs: both logit vectors and both
sets of 42 domains matched A. These runs overlapped validation and
do not establish speed.

Q8_0 cancellation requested at 30 ms after 128 / 128 / 8,064
committed IDs returned at 35.3 / 30.4 / 34.3 ms. Position, root and
domain bits held. Restore rejected stale proposals. Retry matched
both A vectors and both states. A separate Long cancellation run
hit 165 s during a competing build after reaching 12,288 IDs, before
the cancellation point. The isolated repeat under the same cap passed
at 16,256 committed IDs: 36.8 ms, exact rollback, stale rejection and
bitwise retry through first decode.

Private-network checks passed: strict all-target Clippy and release
libraries for core, CPU and Qwen (588 passed, 13 ignored), ten real
Qwen tests and `scripts/check.sh --phase source`. The dense regression
compares against full-head and scalar results across a panel edge,
mismatched padding and an odd tail. No full workspace gate or GPU run.

Keep four readers for the single-group geometry: fewer full-width
panel visits, a lower sampled PV share and a gain in the similar-delay
8K comparison. No repeatable latency win established. Recheck both
lengths against pairs without competing builds.

**Next comparison.** Measure waiting at QK, softmax and value joins.
Balancing reader counts need not balance workers. In the final 128 IDs
through 8K, a single KV head has 13/13/13/13/12 pairs. Four workers
need 19 waves if tasks cost the same. With the same five passes and
14-pair limit, 14/14/12/12/12 needs 17. Across all single-group
batches per KV head through 16,384, minimizing that count at unchanged
capacity and pass count gives 1,739 → 1,654 waves. This is a scheduling
estimate, not measured idle time. Also test packing V once per bounded
block for token-axis dots across readers, charging the copy and keeping
the exact reduction. Do not add a second retained KV layout.

## Dense CPU KV groups — 20 Dec

L5, cached Unsloth Qwen3.5 0.8B Q8_0. A = `8f92b7c7`, B =
[KV head windows](../../../../crates/zerogravity-cpu/src/ops/attention.rs),
H = llama.cpp 1.1.1 Haswell-only. [Same four cores, IDs, F32 KV,
fresh sessions and 165 s cap](#dense-cpu-reader-sizing--20-dec).
Long used the original 16,389 IDs; both tokenizers agreed.

- GGML’s ordinary matmul maps query heads to KV by broadcast stride.
  vLLM CPU (`35e920d`) groups queries primarily for decode. Neither
  flash implementation keeps our complete-head sums. Split only
  independent heads, not the causal axis of a reduction.
- Use one KV group per pass when that increases reader capacity
  and the full plane cannot fit all pairs. Keep 4 MiB for scores
  and temporary views or exponentials. Validate the full retained
  slab and prefix even for a partial plane. Output in head order.
  Qwen3.5 still owns ordered appends, gating and cancellation.
  No weight selector, KV repack or change to single-reader Qwen4.
- Eight query heads, two KV heads, 128-ID publications: first
  split at 3,968 keys. Capacity grows from 14 to 28 readers at
  8,192 keys and six to 14 at 16,384. Per fully queried layer,
  passes rise 362 → 408 and 1,302 → 1,390 respectively. Summing
  the last visible prefix of each reader batch **per KV head**
  gives 36.5% / 46.5% fewer keys to stage. These are schedule
  counts, not measured traffic. The final five Long IDs are outside
  those counts.

Seconds through terminal logits. Queue = aggregate runnable delay
in thread-seconds, not wall time to subtract.

| IDs | Order | A | B | H | Queue A → B |
|---:|:---|---:|---:|---:|---:|
| 1,024 | ABH | 4.204 | 4.118 | 4.253 | 0.331 → 0.066 |
| 1,024 | HBA | 5.645 | 4.345 | 4.355 | 2.325 → 0.176 |
| 2,053 | ABH | 8.388 | 8.583 | 8.794 | 0.324 → 0.609 |
| 2,053 | HBA | 12.044 | 8.726 | 9.134 | 5.140 → 0.261 |
| 8,192 | ABH | 41.071 | 41.579 | 43.031 | 1.846 → 3.044 |
| 8,192 | HBA | 55.451 | 42.406 | 44.422 | 18.970 → 3.656 |
| 16,389 | ABH | 110.312 | 109.486 | 111.448 | 5.267 → 6.974 |
| 16,389 | HBA | 132.194 | 156.870 | 116.377 | 33.497 → 79.085 |

- B beat H in both orders through 8K (4.0% less mean time at
  8K). Long split. Even the unchanged 1K and 2K schedules varied.
- Against A, ABH took 1.2% longer at 8K and 0.8% less time at Long.
  Process CPU seconds: 154.3 → 154.4 and 406.3 → 398.8.
  HBA reversed both results under competing builds. B occupied
  3.20 cores at Long vs 3.48 for A and 3.99 for H. No repeatable
  wall-time gain over A. Across the whole unsampled Long processes,
  retired user instructions fell only 0.09%.
- Both orders, all lengths: 248,320 terminal FP32 logits matched H
  bitwise. A and B matched both full logit vectors and all 42 state
  domains before and after first decode (3032 / 7246 / 13340 / 760).
  No cross-engine state, decode speed or serving claim.

First order, prefill only. Linux throttled all 233 Hz perf recordings.
Use approximate shares of sampled user cycles, not absolute totals:

| IDs | Key copy within QK, A → B | QK overall | Grouped PV overall |
|---:|---:|---:|---:|
| 8,192 | 14.0% → 7.5% | 9.2% → 8.8% | 10.9% → 10.1% |
| 16,389 | 25.5% → 14.4% | 16.4% → 14.7% | 20.7% → 20.9% |

- Key copy = the aligned gather loop in both release binaries.
  Staged rows still grow 6.63× from 8K to 16K vs 4× the causal
  pairs, down from 7.86×. PV is the larger attention cost.
- Each of B’s four workers accounted for 24.6–25.6% of grouped PV
  samples by weight at 8K and Long. This does not exclude idle time
  at joins: 13 independent reader pairs need four waves on four
  workers, with only one pair in the last wave.

Unsloth 0.8B Q4_K_M, 8,192 IDs, Rust only. A → B in seconds:
35.272 → 34.504 (AB), 27.975 → 28.718 (BA). Mean wall time flat
(−0.04%). Whole-process user cycles fell 1.1% and 1.2%, including
first decode and audit. Both orders matched both logit vectors and
both sets of 42 domains. Original mixed Q4_0 on 0.8B and 2B also
matched A at both boundaries on 4,112 IDs, past the first split.
These mixed checks overlapped validation; no speed comparison.

Q8_0 cancellation requested at 30 ms with 128 / 128 / 8,064 /
16,256 IDs committed returned at 31.0 / 31.7 / 33.4 / 33.0 ms.
Root, position and domain bits held. Restore rejected stale proposals;
retry matched A on both vectors and both states.

Isolated checks passed: strict all-target Clippy and release libraries
for core, CPU and Qwen (588 passed, 13 ignored), ten real Qwen tests
and `scripts/check.sh --phase source`. The dense test compares windowed,
full and scalar outputs at widths 65, 128 and 256, including an odd
reader, mismatched padding and invalid slab width. No full workspace
gate or GPU run.

Keep the shared selection for bounded key reuse, not as a general
latency win. Next, test sharing a 64-token value panel across more
than one reader pair by splitting channels, not by deepening panels.

## Dense CPU reader sizing — 20 Dec

L5, cached Unsloth Qwen3.5 0.8B Q8_0. A = `d38a0f69`, B =
[balanced reader pairs](../../../../crates/zerogravity-cpu/src/ops/attention.rs),
H = llama.cpp 1.1.1 Haswell-only. [Same four cores, raw IDs through
8K and prefill timing](#cpu-attention-locality--20-dec). Long:
`16384:256`, one measured request from `tools/serve-workloads.py`,
not a raw prefix. Local HF and GGUF tokenizers agreed on all 16,389 IDs.
H used 2,304 / 2,304 / 8,448 / 18,432 effective slots and F32 KV.
No BLAS, extra buffer types, flash attention or offload. Private
network, 165 s per process.

- GGML divides matrices into chunks. vLLM CPU (`35e920d`,
  `AttentionScheduler`) rounds cache-sized tiles to kernel groups.
  Neither flash path preserves our full-head sums. Keep ordinary
  normalization and the existing paired value kernel.
- Within the 4 MiB and projection limits, price two full score rows
  at the longest prefix plus the larger of their stripe views and
  one exponential row. Include vector headers. Spread whole pairs
  over batches in order. Only the last reader can lack a partner.
- Eight query heads: 8 → 14 readers at 8,192 keys (3.72 MiB),
  4 → 6 at 16,384. At 8K the last 128 IDs split into four groups
  of 14 and six of 12, not nine of 14 and one of two. No split
  change at 1K or 2K.
- Per fully queried layer, counting 128-ID publications: 464 → 362
  batches through 8K and 1,728 → 1,302 through 16,384. Summing the
  longest visible key prefix per batch gives 26.7% / 26.2% fewer
  rows to stage. The number of dots and value reductions is unchanged.
  These are schedule counts, not measured memory traffic.

Seconds to terminal logits, excluding model open, first decode and
audit. Queue = aggregate runnable delay from Linux `schedstat`;
it can overlap other work. Host load varied, including other builds.

| IDs | Order | A | B | H | Queue A → B |
|---:|:---|---:|---:|---:|---:|
| 1,024 | ABH | 4.160 | 4.338 | 4.161 | 0.225 → 0.741 |
| 1,024 | HBA | 6.418 | 4.353 | 4.316 | 2.928 → 0.165 |
| 2,053 | ABH | 8.370 | 8.392 | 8.708 | 0.116 → 0.218 |
| 2,053 | HBA | 12.015 | 9.739 | 9.762 | 3.479 → 3.046 |
| 8,192 | ABH | 42.016 | 40.740 | 46.644 | 1.935 → 0.954 |
| 8,192 | HBA | 61.029 | 47.235 | 44.480 | 31.387 → 15.367 |
| 16,389 | ABH | 113.704 | 110.567 | 120.244 | 8.699 → 4.955 |
| 16,389 | HBA | 123.943 | 120.364 | 116.174 | 13.564 → 14.884 |

- B beat A in both 8K and Long orders. Long wall time fell 2.8% /
  2.9%; process CPU time 422.2 → 407.2 and 455.6 → 434.8 s.
  At 8K the first order saved 3.0%. Reverse A had 31.4 thread-s
  of runnable delay. Even the unchanged 1K and 2K schedules varied;
  don't attribute the entire reverse gap to reader sizing.
- Against H, B lost both 1K orders and won both 2K. At 8K and Long
  B won ABH and lost HBA. In HBA at Long, B used 29.1 fewer CPU
  seconds than H but occupied 3.61 vs 3.99 cores. Mean wall time
  fell 3.5% at 8K and 2.3% at Long vs H, not a repeatable lead.
- Both orders, all lengths: H and Rust matched on 248,320 terminal
  FP32 logits. A and B matched both full logit vectors and all 42
  domain payloads before and after first decode (3032, 7246, 13340,
  760). No cross-engine state, serving or decode speed claim.

Why QK grows faster than the number of dots:

- In the budget-limited regime, doubling the prefix roughly halves
  the reader count. From 8K to Long, B has 4× the causal pairs but
  stages 7.86× the key rows. Each batch visits its shared prefix once.
- First order, 433 Hz user cycles sampled during prefill. In the
  release disassembly the inner loop copying a KV head into the
  aligned block is distinct from the paired dots. Estimates in
  billions of cycles; sampling can skid across loop boundaries.

| IDs | Key copy A → B | Rest of QK A → B | Grouped PV A → B |
|---:|---:|---:|---:|
| 8,192 | 11.0 → 7.4 | 46.4 → 46.2 | 69.6 → 63.4 |
| 16,389 | 91.9 → 61.7 | 187.2 → 188.1 | 325.7 → 313.6 |

- Key staging explains essentially all of the QK reduction. QK +
  grouped PV explain ~92% of B's excess cycles over linear 8K → Long
  scaling. PV remains the larger cost. No change to its 64-token
  panels, register banks or FMA order.
- Linux throttled perf events starting during H's first Long run.
  Do not compare raw sampled cycle totals across that boundary.
  In the throttled reverse order, key copying still fell from 22%
  to 14% of sampled QK at 8K and from 34% to 28% at Long. Wall
  and process CPU times use independent clocks.

Same schedule on cached Unsloth 0.8B Q4_K_M, 8,192 raw IDs, Rust
only, no sampling. AB 28.413 → 28.383 s, BA 28.317 → 28.100 s
(A → B). Mean wall −0.44%, process CPU −0.86%. Small enough that
host noise matters. Both orders matched both logit vectors and all
42 domains at both boundaries. No codec-specific selection.

Q8_0 cancellation at 30 ms with 128 / 128 / 8,064 / 16,256 IDs
committed returned at 32.4 / 30.2 / 32.8 / 33.7 ms. Roots, positions
and all domain bits held. Restore refused stale proposals; retry
matched A on both logit vectors and both states.

The original mixed 0.8B and 2B Q4_0 also matched A on both full
vectors and both sets of 42 domains. Use 4,112 IDs here to cross the
first reader-count change. These checks overlapped validation builds;
no timing comparison.

Strict all-target Clippy and release libraries for core, CPU and Qwen
passed (588 passed, 13 ignored), including score budget boundaries,
odd limits, overflow, padding and causal tails. All ten selected
real-model tests passed, including chunking, trace, snapshots and
rollback. Isolated `scripts/check.sh --phase source` passed. No full
workspace gate or GPU run.

## CPU attention locality — 20 Dec

L5, cached Unsloth Qwen3.5 0.8B Q8_0. Same [fresh sessions, raw
IDs, four cores and 165 s cap](#cpu-worker-balance--20-dec).
A = `54482c51`, B = [shared CPU attention](../../../../crates/zerogravity-cpu/src/ops/attention.rs),
H = llama.cpp 1.1.1 Haswell only, F32 KV, no repack, BLAS or flash.

- GGML tiled flash and vLLM CPU attention (`35e920d`) keep softmax
  near the value product but update running maxima and sums. Preserve
  GGML's ordinary complete-head normalization instead. After QK,
  each adjacent pair shares exponential scratch and dispatches PV
  immediately. No batch-wide softmax join or vector of PV descriptors.
  KV groups remain stealable. Odd readers and incompatible padding
  use the existing independent reductions.
- For at least eight pairs of 256-wide AVX2 dots, gather one KV
  head at a time into an aligned 16-key stack block (16 KiB).
  Copy in cache lines. Retain each reader's own causal extent and
  the original 64-token PV panels; align the existing accumulators.
  No additional score plane, persistent KV copy or model selector.
  Qwen4 still uses single-reader attention, not the dense batch.
- Exploratory 8K profiles, estimated billions of user cycles: paired
  dispatch alone 52.5 QK, borrowed head pointers 54.0. An aligned
  key block took 39.5 in QK but moved ~9 more into memmove. Explicit
  line copies with a reusable block took 45–49 in QK. Also copying
  queries took 44.9 and needed another allocation. Padding every PV
  accumulator bank took 50.8 in grouped PV vs 51.2 for alignment
  alone. Keep the simpler layout. These are not isolated wall gains.

Wall seconds to terminal logits. Queue = aggregate runnable thread-s
from Linux `schedstat`. Delay can overlap useful work.

| IDs | Order | A | B | H | Queue A → B |
|---:|:---|---:|---:|---:|---:|
| 1,024 | ABH | 4.201 | 4.182 | 4.260 | 0.052 → 0.119 |
| 1,024 | HBA | 4.451 | 4.361 | 4.331 | 0.440 → 0.597 |
| 2,053 | ABH | 8.638 | 8.581 | 9.011 | 0.402 → 0.424 |
| 2,053 | HBA | 9.629 | 8.837 | 9.045 | 2.460 → 0.892 |
| 8,192 | ABH | 42.616 | 41.899 | 43.943 | 3.203 → 3.036 |
| 8,192 | HBA | 43.149 | 45.094 | 43.637 | 2.571 → 6.991 |

- B beat A twice each at 1K/2K (mean −1.26% / −4.65%). Split 8K
  (+1.4%). Against H, 2K won both (−3.5%); 1K and 8K split.
  8K mean 43.50 vs 43.79 s. No repeatable Q8_0 8K lead.
- 433 Hz samples within prefill, ABH / HBA. At 8K QK fell from
  51.5 / 51.5G cycles to **45.9 / 48.5G**. Grouped PV was mixed:
  53.2 / 54.8 → 50.6 / 55.2G. Q8 dots were 296 / 301G for B.
  From 2K to 8K, QK + PV still explain ~91% / 86% of B's sampled
  cycles above linear growth. The number of causal pairs grows 15.9×.
- B used 3.75 / 3.65 cores vs H 3.99 / 4.00 at 8K. H spent
  16 / 13G cycles in OpenMP barrier waits. In HBA, B used 9.9
  fewer CPU seconds than H but took 1.46 s longer. Against A it
  used 2.4 more CPU seconds and had 4.4 more thread-s of runnable
  delay. Neither occupancy nor operator samples isolate waiting.
- Both orders matched every one of H's 248,320 terminal logits at
  each length. B matched A on both full vectors and all 42 state
  domains before and after the first decode (3032 / 7246 / 13340).
- Q8_0 cancellation requested at 30 ms returned at 31.9 / 30.3 /
  38.9 ms. Prior roots, positions 128 / 128 / 8,064 and domain
  bits stayed intact. Restore rejected stale drafts and retry
  reproduced both logit vectors and both states.

An 8K Q8_0 BA repeat without sampling took 42.057 s (B) vs
43.059 s (A), with 2.109 vs 2.385 thread-s of run-queue delay.
Including first decode and state audit: 1.5297T vs 1.5302T user
instructions. Both repeated the same logits and state bits.

Unsloth 0.8B Q4_K_M, separate AB / BA without sampling. Exact Rust
logits and all domains at both boundaries. No new H comparison.

- 2,053 IDs: 5.327 → 5.914 s / 5.440 → 5.288 s (mean +4.0%).
- 8,192 IDs: 28.736 → 28.970 s / 29.675 → 30.071 s (+1.1%).
  CPU time fell 0.9% / 1.7%, but runnable delay rose 2.32 → 4.07
  and 4.35 → 7.36 thread-s. Both wall comparisons lost.
- Keep the shared path for repeatably lower QK work, lower 8K Q4_K_M
  CPU time and the Q8_0 1K/2K gains. Identical attention geometry
  and variable waiting do not justify a weight-specific selector.

At 2,053 IDs the original mixed 0.8B and 2B Q4_0 matched A on both
logit vectors and both sets of 42 domains. These controls overlapped
the validation build. No cross-engine state, serving or decode speed
claim.

Strict all-target Clippy and release libraries for core, CPU and Qwen
passed under private-network isolation (588 passed, 13 ignored).
The scalar comparison covers 128- and 256-wide heads, both sides of a
padding boundary, uneven causal stripes and a short final reader.
All ten selected real-model tests passed, including chunking, trace,
snapshot and failure rollback. `scripts/check.sh --phase source`
passed. No full workspace gate or GPU run.

## CPU worker balance — 20 Dec

L5, cached Unsloth Qwen3.5 0.8B Q8_0, [same raw IDs and four
cores](#cpu-q8_0-tiles-and-activation-packing--20-dec), 165 s per run.
Fresh session through terminal logits; no model open, first decode
or state audit in the interval. A = `0735a4c0`, B = shared tile
scheduling and full-span recurrence, H = llama.cpp 1.1.1 Haswell only.
All use 512-ID logical batches. Rust publishes every 128 IDs.

- Scheduling references: GGML's generic `mul_mat` distributes blocks
  over both axes. vLLM CPU WNA16 (`35e920d`) partitions output work
  with per-thread scratch. Reuse independent output work, not either
  thread pool or vLLM's four-bit layout. No vLLM timing here.
- [Direct GGUF](../../../../crates/zerogravity-cpu/src/source/batch.rs):
  submit independent projection tiles to the existing Rayon pool.
  Keep compatible siblings on the same pack, with nested output stripes.
  Only overlap tiles when the inputs together fit one 2 MiB F32 plane.
  Collect in prompt order. Preserve each reduction and final-row crop.
  No change to the one-pack windowed path.
- [Qwen3.5](../../../../crates/zerogravity-model-qwen35/src/host_math.rs):
  on a full 128-ID span, four GDN input projections × four tiles now
  join the caller once, not 16 times. Use the [shared convolution
  and head bank](../../../../crates/zerogravity-cpu/src/ops/gdn.rs)
  once per span, not per projection tile. Each head still
  sees every token in order. Release mixed and normalized inputs
  before gating. No change to the 32 MiB scratch allowance.
- Exploratory 8K: overlapping projection tiles alone reduced voluntary
  switches from 209–211k to 94k; adding a 64-row GDN sweep gave 73k,
  the full span 66k. Coarser inner splitting at 64 rows did not help
  (44.48 vs 42.82 s); keep the original weight bands. Earlier,
  lighter-load 8K profiles took 45.76 / 44.43 s (A), 43.95 s (B)
  and 41.38 s (H). These were not interleaved comparisons.

| IDs | Order | A (s) | B (s) | H (s) | Voluntary switches A → B |
|---:|:---|---:|---:|---:|---:|
| 1,024 | ABH | 4.958 | 4.477 | 5.593 | 24,240 → 7,019 |
| 1,024 | HBA | 6.727 | 4.205 | 4.413 | 20,452 → 6,809 |
| 2,053 | ABH | 10.490 | 8.540 | 10.095 | 48,799 → 13,580 |
| 2,053 | HBA | 12.204 | 10.793 | 9.596 | 49,002 → 16,819 |
| 8,192 | ABH | 49.125 | 49.643 | 44.436 | 202,655 → 66,972 |
| 8,192 | HBA | 53.325 | 63.779 | 47.951 | 208,550 → 82,579 |

- Keep B for fewer handoffs and the 1K/2K wins vs A, not an
  8K win. At 2K process CPU seconds fell 35.24 → 32.35 and
  39.46 → 37.02. At 8K B lost both comparisons to A. Host load
  rose during the sequence. B had 8.18 / 14.64 more thread-s of
  run-queue delay than A at 8K. The second loss also included
  **29 extra CPU seconds**; it was not just waiting for a core.
- Filter 433 Hz user-cycle samples to each prefill. B, 2,053 →
  8,192 IDs, in order ABH / HBA: Q8 dots **74 / 78 → 302 / 332G**,
  QK **3.2 / 3.3 → 57 / 67G**, grouped PV **2.2 / 2.9 → 63 / 79G**.
  QK + PV account for ~84% / 74% of cycles beyond linear growth.
  At 8K the four workers each took 23.9–25.7% of sampled Q8 cycles,
  23.6–26.2% of grouped PV and 22.6–26.5% of QK. No large sustained
  imbalance in those kernels; this cannot exclude short stalls.
- B took **5.21 / 15.83 s more** than H at 8K. Split the difference
  into process CPU time ÷ 4 (−1.90 / +5.23 s) and remaining wall
  time (+7.11 / +10.60 s). B occupied 3.42 / 3.32 cores vs H
  4.00 / 3.98. H spent ~20 / 30G cycles in OpenMP barrier waits;
  occupancy includes spinning. B accumulated 20.94 / 28.51 thread-s
  of runnable delay (`schedstat` deltas across process threads).
  Delay overlaps other work. Neither it nor voluntary switches
  (`status` deltas) directly measures time at operator boundaries.

A separate 8K BA pair without cycle sampling took 50.601 s (B) vs
47.770 s (A), with 19.135 vs 6.246 thread-s of run-queue delay.
Including first decode and state audit: 1.5305T vs 1.5402T user
instructions. Both repeated the same logits and state bits.

Both orders matched H on all 248,320 terminal logits at each length.
B matched A bit for bit on terminal and first-decode logits and all
42 state domains before and after decode (greedy 3032 / 7246 / 13340).
Cancellation requested at 30 ms returned after 32.1 / 30.2 / 35.5 ms.
Roots, positions 128 / 128 / 8,064 and domain bits stayed intact;
restore rejected stale drafts and retry reproduced both vectors and
states. No cross-engine state, decode speed or serving claim.

Original mixed 0.8B and 2B Q4_0 at 2,053 IDs and Unsloth 0.8B
Q4_K_M at 8,192 IDs matched A on both full vectors and both sets
of 42 domains. Q4_K_M used 897G vs 905G user instructions including
first decode and audit. These runs overlapped validation, not timing
controls. Qwen4 kept its original windowed path.

Private-network checks passed: strict all-target Clippy and release
libraries for core, CPU and Qwen (588 passed, 13 ignored), including
ordered scaled tails and synthetic Qwen4 transactions. Ten selected
real-model tests passed, covering both sizes, chunking, trace, snapshots
and failure rollback. `scripts/check.sh --phase source` passed. No full
workspace gate or GPU run.

## CPU direct causal scores — 20 Dec

L5, cached Unsloth Qwen3.5 0.8B Q8_0. Same [four-core inputs and
settings](#cpu-q8_0-tiles-and-activation-packing--20-dec), 165 s per
run. Fresh sessions through terminal logits. Filter 409 Hz user-cycle
samples to each prefill interval, excluding model open, first decode
and state audit. Counts below are estimates, not stage timings.

- Two initial profiles of `50acb928` at 2,053 → 8,192 IDs:
  Q8 dots 78 → 317–318G cycles; GDN step 5.8 → 23–24G. QK +
  grouped PV 5.3 → 124–130G, accounting for about 80% of the
  extra cycles over linear growth. Causal pairs grow 15.9×, not
  4×. Reader counts shrink and the KV working set grows; these
  runs do not separate cache misses from other causes.
- Haswell-only llama.cpp 1.1.1 in the same two orders: Q8
  `gemm4xN<2>` 73–83 → 286–291G cycles. Its F32 dot and F32
  GEMM together rose from 10–12 to 113–117G. Neither symbol
  uniquely identifies a graph node. Rust used 3.24–3.28 cores
  at 8K vs 3.98–4.00; Haswell spent 13–22G cycles in OpenMP
  barrier waits. Occupied time is not all useful work.
- [Shared GGML QK](../../../../crates/zerogravity-cpu/src/ops/attention.rs):
  split by KV head and 256-key stripe. Reuse each 16-key block
  across readers, writing disjoint parts of the final head-major
  scores. No blocked plane or scatter. Budget the larger of the
  stripe views and one softmax head per reader. The same 4 MiB
  fits 16 instead of eight readers at 6,144 keys × eight heads;
  still eight at 8,192. Preserve causal tails and dot/scale order.
- A 128-token PV panel with lane-major sums did not lower sampled
  grouped PV cost (54.1 vs 53.6G at 8K) and needed another transpose.
  Keep 64-token panels.
- Qwen4 uses the same checked immutable slabs, QK and PV for dense
  and selected rows. Sparse selection clones handles, not payloads;
  validation follows the exact selected list. The model still owns
  selection, padding, gate and rollback. No dense batching of sparse
  rows or substitution for BF16 attention. Windowed projections
  still admit only the original activation pack.

A = `50acb928`, B = direct scores, H = Haswell. Opposed orders,
same terminal boundary. Concurrent builds and tests varied sharply.

| IDs | Order | A (s) | B (s) | H (s) |
|---:|:---|---:|---:|---:|
| 1,024 | ABH | 4.592 | 4.809 | 5.299 |
| 1,024 | HBA | 4.755 | 5.942 | 7.221 |
| 2,053 | ABH | 9.209 | 10.590 | 9.824 |
| 2,053 | HBA | 10.365 | 11.901 | 14.489 |
| 8,192 | ABH | 49.700 | 54.511 | 54.584 |
| 8,192 | HBA | 55.013 | 58.149 | 68.747 |

B lost all six wall comparisons to A. At 8K, sampled user cycles in
memmove + memset fell from 10.3 / 10.5G to 6.5 / 7.2G. Total cycles
were 527 / 526G → 527 / 537G; even the unchanged Q8 dot went from
312 / 312G to 315 / 321G. B narrowly beat H in one 8K order and won
the other, but H itself ranged from 41.1 to 68.7 s across profiles.

At 8K, B occupied 3.26 / 3.27 cores vs H 3.94 / 3.90. B spent
10.1 / 10.7 s beyond process CPU time ÷ 4. Linux schedstat samples
inside those intervals found ~25 aggregate thread-seconds of run-queue
delay per B run vs 1.9 / 5.6 for H; ~9,200–9,600 timeslices/s vs
170–360 for H. The samples cover 47–68 s per run, not identical
spans. Delay can overlap other work. Neither the wall gap nor Rayon
symbols measure idle time alone. Separate worker handoffs from host
contention before changing scheduling or numerical boundaries.

A separate 8K BA pair without sampling took 48.802 s (B) and
47.862 s (A). Including first decode and state audit, B used 1.540T
vs 1.553T user instructions (−0.82%) and 609 vs 614G user cycles.
Keep the lower workspace and copy cost, not a latency claim. The
eight-reader score budget at 8,192 keys × eight heads is 2.25 MiB
including softmax scratch, down from 4 MiB.

All 248,320 terminal logits matched H at each length in both orders.
Both full Rust logit vectors and all 42 state domains before and
after first decode matched A (greedy IDs 3032 / 7246 / 13340).
No claim of cross-engine state, serving or sustained decode parity.
Q8_0 cancellation requested at 30 ms returned at 31.1 / 30.5 /
32.3 ms. Roots, positions 128 / 128 / 8,064 and domains were intact.
Restore rejected stale drafts. Retrying matched both logits and states.
The original 0.8B and 2B mixed Q4_0 models also matched A at 2,053 IDs
on both full logit vectors and both sets of 42 domains. So did
Unsloth 0.8B Q4_K_M at 8,192 IDs. The latter BA check used 905.3G
vs 918.1G instructions including first decode and audit, about the
same 12.7G saving as Q8_0. Times were 36.736 vs 36.827 s during
other checks; not a speed comparison.

Private-network checks: strict all-target Clippy and release libraries
for core, CPU and Qwen (588 passed, 13 ignored), including Qwen4
synthetic transaction and GGML tile replay. No new Qwen4 weights run.
Fixed a test borrow before retrying Clippy and the libraries. Cargo
timed out rebuilding behind the release lock; the built release
`qwen_real_model` target passed all ten selected cases directly,
including chunking, snapshot, trace and rollback. Isolated
`scripts/check.sh --phase source` passed. Full workspace gate deferred.

## CPU Q8_0 tiles and activation packing — 20 Dec

- Ported [GGML llamafile `tinyBLAS_Q0_AVX::gemm4xN<2>`](../../../../crates/zerogravity-cpu/src/source/quantization/avx2/q8.rs).
  Four original weight rows share FP16 scale conversion; two inputs
  keep independent FP32 chains. vLLM CPU WNA16 still requires four-bit
  weights. Keep the tile without a production selector.
- [L5 four-core protocol](#cpu-small-block-stripes--20-dec), cached
  Unsloth Qwen3.5 0.8B Q8_0, same raw IDs. The input-major port took
  5.015 / 10.360 / 50.064 s vs 4.768 / 9.516 / 46.801 s for
  `a8c04f2b` at 1,024 / 2,053 / 8,192 IDs. Interleaving the two
  inputs per weight row reduced spills. Still 2.396T instructions
  vs 2.452T input-major and 2.098T striped across all three lengths,
  including first decode and state audit. Interleaved 8K: 54.982 /
  62.013 s under competing load. Both schedules matched both Rust
  vectors and snapshots exactly. Smaller weight stripes and key blocks
  together also lost (814G vs 800–804G user cycles). Parallel pack
  preparation with SIMD transpose did not show a gain either.
- Keep eight inputs. Share the AVX2 transpose for four-code groups
  and check for −128 during the same loads. Compute GGML's Q8_1
  sum with the unrounded scale, then round both metadata words together
  with F16C. Same Q8_0/Q8_1 activation storage; no weight repack.

A = `a8c04f2b`, B = vectorized activation packing and transpose,
H = llama.cpp 1.1.1 Haswell only. Fresh sessions through terminal logits;
same 128-ID Rust publication slices and 165 s cap.

| IDs | Order | A (s) | B (s) | H (s) |
|---:|:---|---:|---:|---:|
| 1,024 | ABH | 4.846 | 5.582 | 6.611 |
| 1,024 | HBA | 4.844 | 4.622 | 5.520 |
| 2,053 | ABH | 9.720 | 10.571 | 13.131 |
| 2,053 | HBA | 9.935 | 9.255 | 10.636 |
| 8,192 | ABH | 55.451 | 60.724 | 58.000 |
| 8,192 | HBA | 47.590 | 47.338 | 48.401 |

B executed 1.15% fewer user instructions in each order. It lost all
three times to A in ABH and won all three in HBA. User cycles across
the three prompts: +4.5% / −0.7%. Concurrent host builds varied; H
moved from 58.00 to 48.40 s at 8K. B beat H twice each at 1K and 2K
but split 8K (mean 54.03 vs 53.20 s). No repeatable 8K or serving win.

Keep the pack change for lower work and a repeatable Standard gain
in a separate, quieter ABBA profile. At 2,053 IDs A took 10.277 /
10.210 s vs B 9.584 / 9.452 s. At 607 Hz, sampled user cycles for
`QuantizedActivation::prepare` and its code packer fell from
1.24% / 1.21% to 0.42% / 0.48%. The B transpose took another 0.14%
each; A had no separate symbol. Estimated cycles fell from 95.6–95.8G
to 94.3–94.5G. Sampling includes first decode and state audit, not a
separate wall-clock measurement of the packer.

All 248,320 terminal logits matched H for all three prompts in both
orders. Against A, both full Rust logit vectors and all 42 state
domains before and after first decode matched, including the profiles.
Cancellation requested at 30 ms returned at 31.2 / 30.5 / 31.7 ms.
The committed roots, positions 128 / 128 / 8,064 and every domain
were unchanged. Restore rejected stale drafts. Retries matched A.
Original mixed Q4_0 0.8B and 2B at 2,053 IDs also matched A at both
vectors and both sets of 42 domains.

Private-network checks: strict all-target Clippy and release libraries
for core, CPU and Qwen (587 passed, 13 ignored). Ten selected release
`qwen_real_model` cases passed, including chunking, provider rollback,
snapshot and trace replay. `scripts/check.sh --phase source` passed.
Full workspace gate deferred.

## CPU small-block stripes — 20 Dec

- On `9eeb24b8`, four-input `small_columns` used 81% of sampled user
  cycles at 2,053 Q8_0 IDs. GGML 1.1.1's llamafile `tinyBLAS_Q0_AVX`
  supplies the signed products and lane order. The installed vLLM CPU
  WNA16 kernel uses a different weight and activation contract.
- [Eight-input AVX2 tile](../../../../crates/zerogravity-cpu/src/source/quantization/avx2/small.rs):
  stripe dynamic Q8_0/Q8_1 inputs by four-code group. Each YMM holds
  one partial per input. Broadcast the original weight group, share the
  scale product vector and keep all eight FMA chains until the same
  horizontal sum. Q4_1/Q5_1 add their separate FP32 correction last.
  No weight repack, new pack lifetime or larger scratch limit.
- Direct GGML Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 only. ReferenceV1, windows,
  small tails and signed −128 exceptions retain the existing four-
  or one-input schedules. The Q4_0 reference repack rule is unchanged.
- Across 1K+2K, two runs of the striped layout used 188–191 billion
  user cycles vs 244–245 billion keeping eight whole activation rows.
  Splitting off unused sums cost 193–197 billion. All outputs and
  states matched. Keep one transposed layout and the generic unstriped
  dot, not duplicate packing variants.

L5, cached Unsloth Qwen3.5 0.8B Q8_0, [same four physical cores](#cpu-causal-prefill-spans--19-dec)
and [raw engineering IDs](#cpu-extended-prefill--20-dec). Fresh sessions
through terminal logits. A = `9eeb24b8`, B = small-block stripes,
H = llama.cpp 1.1.1 Haswell only, F32 KV, 512-ID microbatch, no
flash, BLAS, repacking or offload. Rust publishes every 128 IDs.
Per-run cap 165 s.

| IDs | Order | A (s) | B (s) | H (s) |
|---:|:---|---:|---:|---:|
| 1,024 | ABH | 7.302 | 4.805 | 4.609 |
| 1,024 | HBA | 7.401 | 4.833 | 5.825 |
| 2,053 | ABH | 15.000 | 9.608 | 10.326 |
| 2,053 | HBA | 15.077 | 10.125 | 10.476 |
| 8,192 | ABH | 63.172 | 53.696 | 50.158 |
| 8,192 | HBA | 64.775 | 50.537 | 44.921 |

Mean time vs A: 34.4% / 34.4% / 18.5% lower. Across the three
lengths including first decode and state audit, user cycles fell
27.9% and instructions 27.3%.

Against H, B split the 1K runs and won both at 2K (5.1% less mean
time). At 8K it still lost both: 52.12 vs 47.54 s, 9.6% more time.
Shared-host timings, not a sustained decode or serving comparison.

Every terminal logit (248,320 FP32 words per prompt) matched H.
Both Rust orders matched at terminal and first decode (greedy IDs
3032 / 7246 / 13340), including all 42 domains before and after
feedback. Original 0.8B and 2B mixed Q4_0 at 2,053 IDs matched both
Rust logit vectors and both sets of 42 domains too. No cross-engine
state claim. The five small-block formats also have Haswell
`from_float` / `vec_dot` controls on the same eleven blocks, plus
portable comparisons for distinct input columns.

Requested cancellation 30 ms into slice two (1K/2K) or the final slice
(8K). Returns at 30.7 / 30.9 / 32.9 ms preserved the root, position
128 / 128 / 8,064 and every domain. Restore rejected stale commits;
retry matched A for both logit vectors and both states. Separate 8K
sampling including recovery: striped dots 56.7%, grouped attention
11.4%, QK 11.2%, GDN step 4.3% of user cycles. An 8K H sample
with exact terminal logits spent 55.9% in Q8_0 `gemm4xN<2>` and
17.1% in `ggml_vec_dot_f32`. These profiles identify candidates,
not matched stage timings: recovery and concurrent host work differ.

Private-network checks: strict all-target Clippy and release library
tests for core, CPU and Qwen (586 passed, 13 ignored). All ten
selected release `qwen_real_model` cases passed, including chunking,
snapshot/trace replay and provider rollback. Isolated
`scripts/check.sh --phase source` passed. Full workspace gate deferred.

## CPU causal value panels — 20 Dec

- `GgmlBatch::attention_batch_retained` consumes exact dense FP32
  prefixes, independent of the weight codec. The model owns KV appends,
  the padding multiple, gates and publication. Keep sparse positions,
  traced intermediates, external proposals and other arithmetic separate.
- Share each 64-token PV panel across adjacent readers and two or four
  sibling heads on AVX2/FMA. Split independent KV groups across workers;
  prefetch each next lane once. Only the later query sees its extra value.
  Fall back to individual readers across padding boundaries, for unmatched
  tails or when geometry or worker FP controls don't allow pairing.
- Reuse the dot buffer for scaled scores then probabilities. Two live
  planes instead of four fit eight readers at 8,192 keys × eight heads
  in the same 4 MiB. Dispatch the finite maximum and exponential loop
  once per row. Keep ordered eight-lane sums, FP64 reciprocal then FP32
  inverse, masked zeros and unpadded router tails.

L5, [four-core protocol](#cpu-causal-prefill-spans--19-dec) and
[same inputs and settings](#cpu-extended-prefill--20-dec). Cached Unsloth
Qwen3.5 0.8B Q4_K_M, raw engineering IDs, fresh sessions, through terminal
logits. A = `f08c113c`, B = shared causal panels, H = Haswell-only
llama.cpp 1.1.1. No change to 128-token publication or the 165 s run cap.

| IDs | Order | A (s) | B (s) | H (s) |
|---:|:---|---:|---:|---:|
| 1,024 | ABH | 3.205 | 2.958 | 3.173 |
| 1,024 | HBA | 3.185 | 2.943 | 3.190 |
| 2,053 | ABH | 6.138 | 6.143 | 6.682 |
| 2,053 | HBA | 7.117 | 6.046 | 6.730 |
| 8,192 | ABH | 38.814 | 32.995 | 34.832 |
| 8,192 | HBA | 42.165 | 32.806 | 34.592 |

Mean time vs A: −7.7% / −8.0% / −18.7%. The last A ran slower
on the shared host: the first pair was effectively tied at 2K and
B cut 8K by 15.0% there. Rust user cycles fell 15.3% and instructions
2.5% across the three lengths including first decode and state audit.

B took 7.3% / 9.1% / 5.2% less time than H at 1K / 2K / 8K,
winning in both orders. Every terminal FP32 logit (248,320 per prompt)
matched H bitwise. B matched A at the first decode too (greedy inputs
3032 / 7246 / 13340), including all 42 state domains before and after
that step. No cross-engine state, serving or sustained decode comparison.

On Q4_K_M, requested cancellation at 30 ms in slice two at 1K/2K and the final
slice at 8K. Calls returned at 30.9 / 30.7 / 31.6 ms. Roots, positions
128 / 128 / 8,064 and every domain were intact. After restore, commit
rejected stale drafts. Retry matched A at both vectors and both states.

Same protocol, cached Unsloth 0.8B Q8_0, one ABH order. A → B:
7.050 → 6.834 / 14.804 → 13.955 / 71.478 → 64.636 s at 1K / 2K /
8K. User cycles fell 7.0%. Both Rust vectors and both states matched
bitwise at each length. All terminal logits matched H, but H still
won at 4.904 / 10.049 / 48.744 s. At 8K, B improved 9.6% vs A and
remained 32.6% slower than H. No separate attention kernel for this codec.

At 2,053 IDs, B also matched A bitwise on the original 0.8B and 2B
mixed Q4_0: both logit vectors and all 42 domains before and after
first decode. All four GGUFs have 8 query heads, 2 KV heads and width
256. The CPU test also compares width 128 against scalar PV across an
odd reader tail. Qwen4's router matched its Haswell fixture; selected
KV still uses its original mask schedule.

Private-network checks passed: strict core/CPU/Qwen Clippy, release
libraries, snapshot/rewind, chunk/trace replay, symbolic plans,
matvec/RoPE/QK/softmax/PV rollback and `scripts/check.sh --phase source`.
Full workspace gate deferred.

## CPU extended prefill — 20 Dec

- On `0d29d0d0`, 8,192 IDs shifted the bottleneck: QK 33.6% and
  PV 17.7% of sampled user cycles, striped affine K 23.9%. Give each
  worker a 16-key block across the live queries. Validate each exact
  retained prefix and restore head-major dots before softmax. Release
  the block buffer before allocating probabilities. Round the reader
  count down to a power of two for balanced splits.
- AVX2 grouped PV over a single query with 256-wide heads reads each
  value head in one pass. Prefetch the next reduction lane. Keep 64
  channels for paired queries and other widths. No change to causal
  masking, FP32 reduction, signed-zero padding or state publication.
- Keep the two affine K bands explicit through their final scale and
  correction. The L5 release build unrolled both bands. In one pair
  over all three lengths including decode and audit, instructions fell
  5.8% and cycles 0.6% vs the same attention schedule with the previous
  affine loop. No isolated latency claim.

L5, [four-core protocol](#cpu-causal-prefill-spans--19-dec), cached
Unsloth Qwen3.5 0.8B Q4_K_M. Extend the same raw engineering text
to 8,192 IDs, not the earlier 8,188-ID templated request or the October
corpus. A = `0d29d0d0`, B = combined, H = Haswell-only llama.cpp 1.1.1.
H requested 2,176 slots for the short prompts, 8,448 at 8K. F32 KV,
512-ID microbatches, flash, BLAS, repack and offload disabled. Time
through terminal logits in fresh sessions, 165 s cap per run.

| IDs | Order | A (s) | B (s) | H (s) |
|---:|:---|---:|---:|---:|
| 1,024 | ABH | 2.918 | 2.926 | 3.133 |
| 1,024 | HBA | 2.987 | 2.971 | 3.160 |
| 2,053 | ABH | 6.333 | 6.266 | 6.787 |
| 2,053 | HBA | 6.254 | 6.148 | 6.688 |
| 8,192 | ABH | 48.086 | 37.062 | 34.105 |
| 8,192 | HBA | 48.589 | 37.366 | 34.048 |

Mean time vs A: −0.1% / −1.4% / **−23.0%**. Across all three prompts,
including first decode and state audit, Rust user cycles fell 16.9% and
instructions 6.0%. B beat H by 6.3% / 7.9% at 1K / 2K in these orders.
At 8K the gap narrowed from +41.85% to **+9.2%** (37.214 vs 34.077 s).
No sustained decode, serving or shared-host guarantee.

Separate 8K profiles (including first decode and audit): sampled user
cycles fell from ~550G to ~442G. QK fell from ~184G to ~81G. PV still
took ~92G (20.7%) and affine K ~125G (28.3%). The [longer PV
trial](#cpu-causal-value-panels--20-dec) revisits the mixed 2K results.

All 248,320 terminal FP32 logits per length matched H bitwise. B
matched A at every word of all 42 Rust domains before and after first
decode and at every first-decode logit (greedy inputs 3032, 7246,
13340). Requested cancellation 30 ms into slice two at 1K/2K and
the final slice at 8K. Calls returned at 30.9 / 30.6 / 31.7 ms;
roots, positions 128 / 128 / 8,064 and all domains stayed intact.
Restore rejected the stale drafts; retry reproduced both vectors
and states. No cross-engine state comparison.

Private-network checks passed: strict core/CPU/Qwen Clippy, release
libraries, original 0.8B/2B snapshot, rewind, chunk/trace replay,
symbolic plans, matvec/RoPE/QK/softmax/PV rollback and
`scripts/check.sh --phase source`. Full workspace gate deferred.

## CPU final attention crop — 20 Dec

- In untraced CPU GGML prefill without a provider, the last full
  attention layer retains K/V for every position. Project Q/gate and
  run QK, softmax, PV, output and residual only for the requested row.
  No readout means no query. Preserve the logical GGML batch reduction
  on that single row; only the FFN follows the vector crop. Keep
  ordered appends, 128-token publication and every GDN update.
- Share each FP32 RoPE phase across Q/K heads at one position. Keep
  iterative angle, FMA order, finite checks and exact V/tail validation.
  Provider and trace paths still visit every query.
- On `c58c960d`, striped affine K took 45.5% of sampled user cycles,
  GDN step 9.9%, QK 7.1% and PV 5.6%. Reusing striped activations across
  adjacent output rows in one- or four-block panels did not reduce
  cycles reliably. Retain the exact panel primitive without selection.
  Worker-side projection validation also cost more cycles; keep the
  original finish pass.

L5, [same four-core protocol](#cpu-causal-prefill-spans--19-dec),
cached Unsloth Qwen3.5 0.8B Q4_K_M. A = `c58c960d`, B = combined,
H = Haswell-only llama.cpp 1.1.1 (F32 KV, requested 2,176 slots,
padded to 2,304). All six orders: ABH, HBA, BAH, HAB, BHA, AHB.
Mean direct prefill seconds through terminal logits, 165 s cap.

| IDs | A (s) | B (s) | H (s) | B vs A | B vs H |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 3.197 | 3.601 | 3.513 | +12.6% | +2.5% |
| 2,053 | 7.287 | 7.075 | 7.335 | −2.9% | −3.5% |

B beat each control in four of six runs per length. Load rose during
the last three orders. B's 1K range was 2.906–4.680 s; the final two
1K comparisons against A were 38% and 49% slower. Across both prompts
including first decode and audit, mean Rust user instructions fell
2.9%, cycles 0.5%.

Four more orders after the checks (ABH, HBA, BAH, HAB), lower load:

| IDs | A (s) | B (s) | H (s) | B vs A | B vs H |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 3.014 | 3.029 | 3.177 | +0.5% | −4.7% |
| 2,053 | 6.525 | 6.186 | 6.737 | −5.2% | −8.2% |

B beat H in all four repeats at both lengths. Across all ten orders,
B beat H in eight per length. Median paired time deltas were −3.4% /
−7.2%; pooled means were −0.2% / −5.3% vs H and +7.9% / −3.8% vs A.
Treat 1K as parity with H, not a reliable gain over A. Keep the crop
for the repeatable 2K reduction and lower work at both lengths combined.

All 248,320 terminal logits per prompt matched H bitwise. B matched
A's first-decode logits and every word of all 42 state domains at
both frontiers. Cancellation requested 30 ms into slice two returned
at 30.8 / 31.5 ms with the prior root, position 128 and state intact.
After restore the stale draft failed; retry matched both vectors and
states exactly.

Private-network checks passed: strict core/CPU/Qwen Clippy and release
libraries, cached 0.8B/2B chunk and trace replay, snapshot/rewind,
symbolic plan, matvec/RoPE/QK failure rollback and
`scripts/check.sh --phase source`. Full workspace gate deferred.

## CPU sixteen-token affine K — 20 Dec

- Direct tiled Q4_K/Q5_K: decode once for two eight-token bands.
  Reuse the four-token XOR layout and broadcast scales and pairs of
  minima directly. The release affine loops no longer use `vpshufb`
  (12 per block before). Keep FP32 block order and paired stripes
  for eight-token tails. Sharing across 32 cut instructions but
  increased cycles; no wider selector.
- Write projection outputs in runs of up to eight rows to avoid
  cache-set conflicts. Use independent maxima and SIMD subgroup sums
  for Q8_K, preserving the first signed peak. GDN still checks every
  output (each Q dot consumes the whole updated column) and scans
  completed state once per head. No change to scratch limits, routes
  or publication.

L5, [same four-core protocol](#cpu-causal-prefill-spans--19-dec),
cached Unsloth Qwen3.5 0.8B Q4_K_M, 165 s cap. Mean prefill seconds
to terminal logits (ABH, HBA, BAH, HAB). A = `139f9aca`, B = combined,
H = Haswell-only llama.cpp 1.1.1.

| IDs | A (s) | B (s) | H (s) | B vs A | B vs H |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 3.468 | 3.210 | 3.144 | −7.4% | +2.1% |
| 2,053 | 7.235 | 6.499 | 6.645 | −10.2% | −2.2% |

B beat A in seven of eight pairs. Mean Rust user cycles fell 11.3%
and instructions 2.1% across both prompts including decode and audit.

In four more head-to-head pairs under higher, varying load (BH, HB,
HB, BH), B averaged 3.928 / 8.789 s vs H 4.374 / 8.685 s. Across all
eight pairs B won 5/8 at 1K and 6/8 at 2K. Median paired time differences
were −3.9% / −1.6%. B and H traded places between windows. The earlier
11% gap did not repeat; no consistent lead on this shared host.

All 248,320 terminal logits per prompt matched H bitwise. A and B
matched first-decode logits and all 42 state domains before and after
decode. Cancellation 30 ms into slice two returned at 30.8 / 30.3 ms
with root, position 128 and state intact. Restore rejected the stale
draft; retry reproduced both vectors and states.

Private-network checks passed: strict CPU Clippy, release CPU library
with cache, cached 0.8B/2B transaction replay, symbolic plans, provider
rollback and `scripts/check.sh --phase source`. Full workspace gate deferred.

## CPU attention panels and Q6_K stripes — 20 Dec

- Dense AVX2 value attention: visit 64-token panels one reduction lane
  at a time. Accumulate 16 channels per sibling in registers. Keep FMA
  order, causal tails and signed-zero padding. Vectorize QK, softmax and
  PV validation without skipping finite, sign or exact scaling checks.
- Direct tiled Q6_K: eight columns share the unpacked weights. Pair Q8_K
  tokens inside each 16-code scale group. Reuse the affine pair contraction,
  then correct for the −32 zero point before FP32 scaling.
  No weight cache or change to scratch limits or publication.
- Adjacent-query PV retained only as a CPU primitive. Pairing Qwen
  queries gave mixed 2K times (7.115 → 7.005 s and 7.065 → 7.221 s).
  This trial used independent queries and two-head QK.

L5, same [four-core protocol](#cpu-causal-prefill-spans--19-dec), cached
Unsloth 0.8B Q4_K_M. Mean prefill to terminal logits, four orders
(ABH, HBA, BAH, HAB), 165 s cap. A = `856eabb5`, B = combined,
H = Haswell-only llama.cpp 1.1.1.

| IDs | A (s) | B (s) | H (s) | B vs A | B vs H |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 3.587 | 3.318 | 2.990 | −7.5% | +11.0% |
| 2,053 | 7.420 | 6.972 | 6.280 | −6.0% | +11.0% |

B beat A in every pair. Across both prompts including decode and state
checks, mean Rust user cycles fell 5.5%, instructions 5.2%. In a separate
B profile, Q4_K/Q5_K stripes took 48% of sampled user cycles, Q6_K 6%,
QK/PV 11% and GDN step 10%. In the two affine dots 14–16% of samples
landed on byte shuffles and 6–13% on stack accesses; check scale/minimum
broadcasts and spills next. Sample locations need not be stall causes.

All 248,320 terminal logits per prompt matched H bitwise. A and B also
matched first-decode logits and every word in 42 state domains before
and after decode. Cancellation requested 30 ms into slice two returned
at 30.9 / 30.7 ms with root, position 128 and state unchanged. After
restore the stale draft was rejected; retry reproduced both vectors
and states.

Private-network checks passed: strict core/CPU Clippy, release libraries,
cached 0.8B/2B transaction replay, provider rollback, symbolic plan and
`scripts/check.sh --phase source`. Full workspace gate deferred.

## CPU paired stripes and parallel rows — 20 Dec

- Direct tiled Q4_K/Q5_K: pair Q8_K tokens four apart in 128-bit
  halves. Use each weight vector as-is and with halves swapped. Reduce
  four integer accumulators before the unchanged affine epilogue.
  Drop eight redundant pointers per striped block (40 vs 56 KiB
  peak metadata). The two release dots each use 9 vs 25 `vpermq`
  instructions. Retain both 64-bit stripe layouts.
- Expose the 128-wide GDN column to the optimizer. Use the existing
  projection pool for independent norm, residual and gated SiLU rows.
  Keep ordered traces, providers, recurrence and publication. Widening
  projection tiles gave mixed times; keep the 32-row cap.

L5, same [four-core protocol](#cpu-causal-prefill-spans--19-dec),
cached Unsloth 0.8B Q4_K_M, 165 s cap. Mean seconds to terminal
logits over four orders (ABH, HBA, BAH, HAB), shared host.
A = `6ce30a7b`, B = combined, H = Haswell-only llama.cpp 1.1.1.

| IDs | A (s) | B (s) | H (s) | B vs A | B vs H |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 4.116 | 3.842 | 3.349 | −6.6% | +14.7% |
| 2,053 | 9.168 | 8.814 | 7.011 | −3.9% | +25.7% |

B beat A in all four pairs at both lengths (0.4–10.8% / 1.0–7.4%).
Across each two-prompt Rust process, including decode and state checks,
mean user cycles fell 1.5% and instructions 3.1%. No isolated speedup
claim for the layout or GDN specialization.

All 248,320 terminal logits per prompt matched H bitwise. A and B
matched through first decode and every word in 42 state domains at
both frontiers. Cancellation requested 30 ms into slice two returned
at 30.5 / 30.4 ms with the prior root, position 128 and state intact.
Restore rejected the stale draft; retry reproduced both vectors and states.

Separate two-prompt profiles: Rust's striped dots took ~45% of sampled
user cycles, four-column K ~8%, QK and PV ~13% and GDN step ~10%.
Haswell's affine and six-bit microtiles took ~47% and ~5%; FP32 tinyBLAS ~3%.
Not like-for-like operator totals: GGML also uses shared FP32 dots and
the Rust process includes decode and state checks. Investigate reuse
across causal attention queries before more affine unrolling.

Isolated checks passed: minimal Qwen `cargo check`, CPU/Qwen strict Clippy
and release libraries, cached 0.8B/2B transaction replay, provider
rollback, symbolic plan and `scripts/check.sh --phase source`.
Full workspace gate deferred.

## CPU sibling KV reuse — 20 Dec

- On `8127e4dc`, QK and PV took ~15% of sampled user cycles across
  both prompts. K projections took ~54%; ~8–9% of samples inside
  the striped dots landed on stack accesses. Check spills next.
  Keep GGML's independent dot trees and separate scale, softmax and PV.
- AVX2/FMA: share each 256-wide key across two sibling query heads in
  even groups. At ≥512 tokens, dense matrix PV with 64-channel tiles
  shares loads across four siblings when the group permits, else two
  for even groups. No model schedule or publication change.
- Keep the adjacent-query PV primitive, not its Qwen wiring. Each
  reader validates its own prefix of one immutable cache. Only the
  later query consumes the extra row. In opposite orders the 2K trial
  went 11.963 → 11.828 s and 12.659 → 13.447 s on a busy host.
  XOR-permuted activation stripes and column-blocked GDN also retained
  without selection: fewer instructions in combination, mixed or
  slower wall time. All trials replayed the Rust logits and state exactly.

L5, same [four-core protocol](#cpu-causal-prefill-spans--19-dec),
cached Unsloth 0.8B Q4_K_M. A = `8127e4dc`, B = sibling reuse,
H = Haswell-only llama.cpp 1.1.1. Seconds to terminal logits,
1,024 / 2,053 raw IDs; cap 165 s.

| Order | A | B | H |
|:---|---:|---:|---:|
| A B H | 3.753 / 8.001 | 3.746 / 7.945 | 3.191 / 6.589 |
| H B A | 3.713 / 8.052 | 4.134 / 7.878 | 3.177 / 6.663 |
| B A H | 3.779 / 8.120 | 3.690 / 8.054 | 3.115 / 6.590 |
| H A B | 3.721 / 8.030 | 3.728 / 8.105 | 3.153 / 6.921 |

Keep sibling reuse: across each two-prompt Rust process (including
decode and state checks), **1.6% fewer user cycles** and **2.4% fewer
instructions** on average, lower in all four matched pairs.
2K improved in three of four pairs (mean −0.7%). No 1K win: median
unchanged at 3.737 s, mean +2.2% including the 4.134 s run. Earlier
busy-host timings also varied. B still took **21.1% / 19.5%** longer
than H by mean time.

All 248,320 terminal logits matched H bitwise. A and B also matched
first decode and every word of 42 state domains at both frontiers.
Cancellation 30 ms into slice two returned at 30.6 / 30.4 ms with
the prior root, position and state intact; restore rejected the stale
draft and retry reproduced both vectors and states.

Isolated checks passed: core/CPU release libraries and strict Clippy,
cached original 0.8B/2B replay, provider rollback, symbolic plan and
`scripts/check.sh --phase source`. Full workspace gate deferred.

## CPU striped affine K and causal convolution — 20 Dec

- On `1fbb42d3`, AVX2 K projections accounted for 58.4% of sampled
  user cycles across both prompts. Between first and last sampled K
  projections per prompt, QK and PV rose from ~8% at 1K to ~16% at 2K.
- GGML 1.1.1's tiled kernel contracts eight 32-byte columns before the
  affine epilogue. Instead, stripe Q8_K activations in eight-byte pieces
  across four tokens per vector. Sum eight products per i16 lane
  (8 × 31 × 128 fits) before widening with the group scale. Keep
  integer block sums, minimum correction, FP32 FMA order and source
  weights unchanged. Two accumulators instead of eight, one horizontal
  add. No independent gain claimed for shuffling minima or doubling the
  stripe width.
- Only full eight-token groups of tiled direct Q4_K/Q5_K use stripes.
  At most 512 KiB of temporary codes plus 56 KiB of metadata per
  projection, within existing dense scratch. Windowed siblings still
  borrow one pack, without a second code buffer. Q6_K, tails, vector
  decode and ReferenceV1 keep their reductions.
- A separate 2K stripe run spent 1.49 s in query processing, 1.06 s
  preparing GDN inputs and 0.25 s on output gates. For each tile, use
  carried history for the first three steps, then convolve immutable
  four-frame windows concurrently. Retain the last three inputs in
  private history. Prepare and gate rows on the projection pool; each
  recurrent head still updates in order. No new workers or publication
  boundary.

L5, cached Unsloth Qwen3.5 0.8B Q4_K_M, same [four-core protocol](#cpu-causal-prefill-spans--19-dec)
and raw engineering IDs (no BOS). Fresh sessions, 128-ID Rust slices,
165 s cap. Internal seconds through first logits; not endpoint TTFT.
A = `1fbb42d3`, B = stripes + convolution, H = Haswell-only llama.cpp
1.1.1 (F32 KV, 512-token microbatch, no BLAS, repack or flash).

| IDs | Order | A (s) | B (s) | H (s) |
|---:|:---|---:|---:|---:|
| 1,024 | A B H | 5.363 | 3.922 | 3.621 |
| 1,024 | H B A | 4.885 | 4.332 | 3.454 |
| 2,053 | A B H | 10.306 | 9.086 | 7.005 |
| 2,053 | H B A | 9.510 | 9.087 | 6.822 |

B saved **19.5% / 8.3%** of mean time vs A; still **16.7% / 31.4%**
longer than H. Shared-host savings varied (11–27% / 4–12%). All
248,320 terminal logits per prompt matched H bit-for-bit. A and B
also matched first-decode logits and all 42 state domains before and
after decode. Cancellation 30 ms into slice two returned at 31.1 / 31.2 ms
with the prior root, position 128 and all domains intact. After restore,
stale commit failed; retry reproduced both vectors and states.

Release CPU tests and cached original 0.8B/2B transaction, provider
rollback and symbolic-plan checks passed. Isolated `scripts/check.sh`:
source and CPU passed. After two capped CPU attempts, reused three
completed tests from the same binaries and ran the remainder within
165 s (1,602 passed total, 76 ignored). Other phases deferred to the
combined gate. No physical GPU run.

## CPU causal prefill spans — 19 Dec

- L5, cached Unsloth Qwen3.5 0.8B Q4_K_M, Ryzen 7 5800H CPUs
  0/2/4/6, four threads. Reuse the first 1,024 and 2,053 raw IDs of
  `tools/serve-workloads/engineering.md` (llama-tokenize, no BOS).
  Fresh sessions. Time prefill through terminal logits only, including
  Rust's 128-ID publications, not setup, decode, audit or serving.
  Cap each run at 165 s.
- Keep the 512-token GGML arithmetic boundary and ≤32-row source
  projections. Admit up to 128 rows per layer by width within the same
  32 MiB scratch budget. Widening alone took 6.484 / 15.546 s vs
  6.571 / 15.991 s for the control run immediately afterward. The
  combined change aligns internal Q8_K packs, runs recurrent heads
  through ordered steps and shares immutable KV across queries, each
  restricted to its own causal prefix. Cap concurrent score storage
  by the visible length. No additional pool or publication point.
- A = `645859ab`, B = combined, H = llama.cpp 1.1.1 with only the
  Haswell CPU backend, F32 KV, context and batch 2,176, microbatch 512,
  no BLAS, repack, flash or offload. Two orders on a shared host.

| IDs | Order | A (s) | B (s) | H (s) |
|---:|:---|---:|---:|---:|
| 1,024 | A B H | 6.484 | 4.482 | 3.075 |
| 1,024 | H B A | 6.728 | 4.731 | 3.266 |
| 2,053 | A B H | 16.514 | 9.483 | 6.621 |
| 2,053 | H B A | 16.766 | 10.326 | 6.728 |

Mean prefill time fell **30.3% / 40.5%**. B still took **45.3% / 48.4%**
longer than H. All 248,320 terminal FP32 logits per prompt matched H
bitwise. Against A, B also matched first-decode logits (greedy IDs 3032
and 7246) and every word in all 42 state domains before and after decode.
On both prompts, cancellation requested 30 ms into slice two returned at
30.6 / 31.9 ms with root, position 128 and every domain intact. After
restore, stale commit failed; retry reproduced both vectors and states.
No cross-engine state or sustained decode claim.

Cached original 0.8B and 2B release CPU tests passed for chunking and
trace parity, transaction replay, provider failure and symbolic plans.
All 13 isolated `scripts/check.sh` phases passed. Five phases reached
the 165 s cap initially and passed on warm retries under the same cap.
GPU feature checks were source-only; no physical GPU run.

## CPU paired value attention — 19 Dec

- Shared AVX2/FMA reads each 64-channel value tile once for two query
  heads in the same KV group. Independent eight-lane accumulators keep
  token order, FMA, padding and reduction unchanged. Select for dense
  matrix/tiled attention from 512 visible tokens, widths divisible by 64
  and even groups. Sparse, vector and other geometries use single-head
  reduction. No KV representation or heap allocation change.
- L5, cached Unsloth Qwen3.5 0.8B Q4_K_M, same four CPUs, four Rayon
  threads and 128-token publication slices. One profiled sample per
  build and workload, baseline `2b5fcd0d` first at 2K then 8K, candidate
  in reverse order. Prefill to first logits took **20.83 → 17.92 s** at
  2,053 IDs and **373.15 → 289.42 s** at 8,188. Sampled user-cycle estimates
  fell **9% / 19%** overall and **41% / 37%** in the value kernels.
  Baseline PV grew from 12% of sampled cycles at 2K to 35% at 8K; QK/PV
  validation accounted for another 25% at 8K. Shared-host observations,
  not endpoint, sustained decode, 16K speed or new llama.cpp comparisons.
- Terminal and first-decode logits matched bitwise (496,640 FP32 words
  per context), with the same greedy ID and post-decode state fingerprint.
  The focused grouped case matched scalar bits across padded lanes.
- All 13 isolated `scripts/check.sh` phases passed after moving the
  existing mixed-scheduler counter assertion after its worker join.
  Its first run sampled the counter before the worker updated it.
  No checkpoint/state-layout or routing change; GPU checks compile-only.

## Immutable CPU KV validation — 19 Dec

- `KvSlabs` checks finite, uniform FP32 rows at append/import before
  retaining immutable handles. Qwen3.5 local QK/PV checks the exact
  slab view and width in constant time; query, probability and output
  checks remain. Raw regions and external provider completions retain
  full validation. Snapshot sharing, checkpoint v1 bytes and numerical
  kernels are unchanged.
- L5, cached Unsloth 0.8B Q4_K_M, affinity to the same four CPUs,
  four Rayon threads and 128-token publication slices. One sample per
  build and prompt against `5c9b8507`, reversing workload order.
  Prefill to first logits: **21.31 → 17.86 s** at 2,053 input IDs and
  **317.95 → 187.05 s** at 8,188. Whole-process user cycles fell **10% / 36%** and instructions
  fell **9% / 22%**. Shared-host observations; no endpoint, 16K timing
  or fresh llama.cpp comparison.
- Terminal and first-decode logits matched bitwise (496,640 FP32 words
  per context), along with the greedy ID and all 42 post-decode Rust
  domains, totaling 17,670,144 / 55,363,584 state words.
- Original 0.8B/2B checkpoint replay and RoPE, QK and PV provider fault
  rollback passed. All 13 isolated `scripts/check.sh` phases passed:
  nine before the service time limit, four on unchanged-source resume.
  GPU checks were compile-only.

## 8K CPU GGUF and cancellation — 16 Dec

The direct and planned host adapters pass the worker's request flag to
`QwenDenseCpu`. Prefill polls between numerical tiles and fences the
root swap after state validation. An interrupted slice publishes neither
state nor logits; earlier slices remain committed. No change to GGML
microbatch arithmetic, session owner, context limits or device routing.

- The existing provider rollback test set cancellation at the vocabulary
  projection on real 0.8B and 2B ReferenceV1 sessions. The nonempty root,
  position and every domain stayed intact; retry matched control logits
  and state. Strict all-target facade Clippy (`serve`) and 22 host-worker
  regressions passed under private-network isolation.
- Existing `tools/serve-workloads.py` `8192:256`, request 1: 8,188 input
  IDs from the original Qwen 0.8B tokenizer/template, matched by the GGUF
  tokenizer. Same cached Unsloth Q4_K_M and Q8_0 as the earlier Haswell
  checks. llama.cpp 1.1.1 Haswell, F32 KV, no flash attention or repack,
  logical microbatches of 512; Rust used 31-token scheduler slices.

| File | Decisions | Stop | Exact FP32 logits | Consumed IDs |
|---|---:|---|---:|---:|
| Q4_K_M | 256 | limit | 63,569,920 | 8,443 |
| Q8_0 | 135 | 248046 | 33,523,200 | 8,322 |

- All **391 decisions and 97,093,120 logits** matched under free greedy
  feedback. Checked cancellation before the final slice on both files,
  unchanged root and all 42 domains, stale draft refusal after rewind,
  and exact terminal/first-feedback replay. Whole Q4_K_M prefill also
  matched the split terminal logits and all 42 Rust domains. No independent
  state oracle, 2B long-context result or endpoint benchmark in this check.
- The first reference link used an older host glibc and failed. Rerunning
  with the installed llama.cpp runtime closed both controls. All 13
  `scripts/check.sh` phases passed on the assembled batch from `5634d049`
  (17:14–17:30 Singapore); the GPU phase was compile-only.
- Parity is not quality: Q4_K_M contradicted the no-output rule in its own
  summary and hit the token cap. No matched Qwen GGUF path in L5 vLLM
  0.33.0. No speed, physical GPU or context-policy claim.

## Original 2B Q4_0 at 8K — 16 Dec

- Original Qwen3.5 2B GGUF ([recorded source digest](../../../../tests/reference/llama_cpp/README.md#p07-h9-independent-rope-capture)).
  Same 8,188 input IDs, matched by the GGUF tokenizer. Same llama.cpp
  1.1.1 Haswell settings as above; Rust CPU default from `3b11c47d`.
  Both runs used private-network isolation.
- All **118 greedy decisions and 29,301,760 FP32 logits** matched bit for
  bit through EOG `248046`. Rust consumed 8,305 IDs; final state was
  224,305,152 bytes.
- The pre-cancelled final slice left the root, position and all 42 domains
  unchanged. After restoring the prefix, the old decode draft was refused.
  Terminal retry and first decode replay reproduced every logit and state
  domain bit for bit. State comparison was internal to Rust.
- This is one modern Haswell comparison, not the pinned `d812350`
  teacher-forced GDN gate, a ReferenceV1 result, a quality claim or a speed
  comparison. No implementation changes beyond the already tested checkpoint.

## Unsloth 2B Q8_0 at Standard — 17 Dec

- X2 only: [Unsloth Qwen3.5 2B Q8_0](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q8_0.gguf)
  (187 Q8_0 and 133 F32 tensors), authenticated against the publisher digest.
  Reused the cached official 2B config and tokenizer and the existing Standard
  workload. Both tokenizers produced the same 2,053 prompt IDs.
- Independent llama.cpp 1.1.1 Haswell, F32 KV, no Flash Attention or weight
  repacking, and Rust GGML CPU with 31-ID prefill slices. Four threads each,
  private-network isolation. Each chose its own next IDs. All **157 decisions
  and 38,986,240 FP32 logits** matched bitwise through EOG 248046. Both consumed
  2,209 IDs; Rust's final state was 74,489,856 bytes.
- In Rust, a pre-cancelled final slice preserved the root, position 2,046 and
  all 42 domains. Retrying after rewind reproduced the terminal logits and
  state, as did replaying the first feedback token. State comparison was
  internal to Rust. An initial oracle launch failed before inference because
  its interpreter was absent on X2; relinking to the installed llama.cpp
  interpreter resolved it.
- Unscaled CPU diagnostic only. No GPU execution, public route, quality or
  throughput claim. No engine change.

## Unsloth 2B Q8_0 at 8K and 16K

27 Dec · X2 CPU, [same authenticated file and official sidecars](#unsloth-2b-q8_0-at-standard--17-dec).
L5 `b5e3fb10` release (`cpu,text,source-binding`), Rust GGML with
128-ID publication slices vs llama.cpp 1.1.1 Haswell only. Both used
512-ID logical batches, F32 KV and 12 threads; no flash or repack.
Serialized under `native-gpu.py --require-private-network`, 165 s per
process. The initial reference link failed against older glibc; used
the installed llama.cpp loader and libraries.

| Engineering input | Oracle slots | Decisions | Stop | Exact FP32 logits | Consumed IDs |
|---|---:|---:|---|---:|---:|
| [8,188 IDs](CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#segmented-8k-replay--22-dec) | 9,216 | 69 | EOG 248046 | 17,134,080 | 8,256 |
| 16,389 IDs, `16384-256-8` | 18,432 | 256 | cap | 63,569,920 | 16,644 |

- Reused the 8K input, not the FP8 generation protocol. Long used
  `tools/serve-workloads.py --requests 8 --profiles 16384:256` with
  the official 2B tokenizer. Both tokenizers agreed on both prompts.
  Each engine chose its own feedback. All IDs and full finite logit
  vectors matched byte for byte.
- Pre-cancelled terminal slices left positions 8,064 / 16,384 and all
  42 Rust domains unchanged. Rewind, stale-draft refusal, terminal and
  first feedback replay reproduced state and logit bits. Internal state
  controls only; no historical GDN, quality, speed or serving claim.
- The Rust tensor directory reported 187 Q8_0, 133 F32, no external
  scales. This is not the missing scaled checkpoint.

## 16K CPU Q4_K_M — 18 Dec

- L5, cached Unsloth 0.8B Q4_K_M, existing `16384:256` engineering
  request 1. Both tokenizers agreed on 16,389 input IDs. Rust CPU at
  `fdbaff36` and llama.cpp 1.1.1 Haswell used logical batches of 512 and
  F32 KV; the oracle had 18,432 slots, no flash attention or repacking.
  Both used private-network isolation. The initial oracle also loaded
  BLAS and diverged; explicitly loading only Haswell fixed the control.
- All **110 greedy decisions and 27,315,200 FP32 logits** matched through
  EOG 248046. Rust consumed 16,498 IDs; final state was 425,656,320 bytes.
  Cancelling before the last five IDs preserved the root, position and
  all 42 domains. Rewind rejected a stale decode draft; terminal prefill
  and first decode replay matched all Rust logit and state bits.
- Direct CPU execution only. CLI dry-run at 18,432 slots refused the
  256-output cap; at the supported 128-output cap, observed headroom fell
  below the 15.82 GB cold estimate. No hosted route, GPU, quality or
  matched speed claim. No source changes; reuse the `fdbaff36` gate.

### Cold CPU fit

- Direct CLI prices one owned GGUF copy, cached vectors/convolution, bounded
  projection workspace, context-shaped attention/state and the existing
  tokenizer and temporary allowances. It no longer prices four decoded copies
  of every weight. Cached source tickets, fresh headroom and the original
  `ResourceArbiter` lease remain in force.
- Same 16,389-ID request at the allowed 128-output cap and 18,432 slots:
  CPU selected with 1 GiB headroom and no reservation on dry-run. The estimate
  fell from 15,820,132,480 to 3,848,030,592 bytes. Forced headroom still refused.
  Short real generation passed, as did all 13 isolated
  `scripts/check.sh` phases on `b604cacc`.
- The `b604cacc` release CLI then completed the same **16,389-input / 128-cap**
  request through the ordinary CPU route under private-network isolation.
  Chunk 512, 18,432 slots, 1 GiB headroom: **109 emitted tokens**, matching
  the prior oracle's completion length (110 decisions including EOG). The
  process exited cleanly. This checks product execution, not CLI token/logit
  equality or matched speed.

## 16K CPU Q8_0 — 18 Dec

- Cached Unsloth 0.8B Q8_0, same 16,389-ID prompt and 512-token logical
  batches. Rust `b604cacc` and llama.cpp 1.1.1 Haswell-only matched all
  **164 greedy decisions and 40,724,480 FP32 logits** through EOG 248046.
  F32 KV, no flash attention or weight repacking. L5, private-network
  isolation, CPU only.
- Pre-cancelling the last five IDs retained frontier 16,384 and all 42
  domains. Rewind refused a stale draft; terminal prefill and first decode
  replay matched all state and logit bits. Final frontier 16,552, state
  426,983,424 bytes. Both processes exited cleanly.
- Direct CPU check, not ordinary CLI, GPU or matched timing. No code changes;
  reuse the isolated `b604cacc` gate.

### Q8_0 Long CLI — 22 Dec

L5 `2825c7ce`, CPU-only release CLI, cached Unsloth 0.8B Q8_0 and
original Qwen sidecars. Verified the model, config and tokenizer digests.
Recreated `16384:256` request 1 (16,389 IDs) and passed the rendered
prompt unchanged to `run --raw`. Four physical cores, private network,
512-token chunks, 18,432 slots, 1 GiB headroom, 128-output cap.

- Dry-run selected CPU at 4,127,357,312 planning bytes; no reservation.
- The first request was admitted but hit the 165 s process cap without
  returning text. It overlapped PyTorch and other host work.
- After PyTorch exited, the same invocation completed: 16,389 prompt
  tokens, 128 generated tokens, nonempty text and clean service shutdown.
  This checks the ordinary route through its output limit, not the direct
  comparison’s 164 decisions through EOG, logit parity or performance.

## Original 2B Q4_0 at 16K — 19 Dec

- Original mixed Q4_0 2B, verified against the [recorded digest](../../../../tests/reference/llama_cpp/README.md#p07-h9-independent-rope-capture).
  Reused the 16,389-ID Long prompt; both tokenizers agreed. L5 private
  networking, Rust `e0bb90ce` and llama.cpp 1.1.1 Haswell-only, 512-token
  logical batches, F32 KV, 18,432 oracle slots, no flash or weight repack.
- All **102 decisions and 25,328,640 FP32 logits** matched through EOG
  248046. Rust consumed 16,490 IDs; final state was 425,459,712 bytes.
  Cancelling the last five input IDs preserved frontier 16,384, root and
  all 42 domains. Rewind refused a stale draft; terminal and first-decode
  replay matched all Rust state and logit bits. Both processes exited cleanly.
- The existing CPU CLI dry-run selected 18,432 slots at its 128-output cap:
  4,629,575,904 estimated bytes plus 1 GiB headroom, no reservation.
  Direct prefill took 1,194 s including the Rust cancellation check and
  292 s in Haswell on the shared host; not matched throughput.
- The ordinary release CLI also admitted the same 16,389-ID raw prompt at
  18,432 slots with 512-token slices and a 128-output cap. It reported
  **101 generated tokens** and exited cleanly after embedded-service
  shutdown. The count agrees with the prior direct 102 decisions including
  EOG; the CLI did not compare logits. No source, route, GPU or historical
  GDN gate change.

## Fresh 8K GDN comparison

27 Dec, L5 release, both [original mixed GGUFs](CPU_PACKED_QWEN_AND_FP8_2026-12-13.md#available-originals-and-scope).
Raw [engineering text](../../../../tools/serve-workloads/engineering.md),
first 8,193 IDs, no chat, BOS or special parsing. For each model, the
GGUF tokenizer and Rust with the Qwen tokenizer sidecar agreed on the
entire prefix. Feed sixteen 512-ID batches then the next teacher ID alone.

- Independent llama.cpp 1.1.1 Haswell only, no BLAS or repack, F32 KV,
  flash off, context 8,448, batch/ubatch 2,048/512. Eight threads per
  engine. Rust direct default GGML CPU, no imported state.
- After 512, 1,024, 2,048, 4,096, 8,192 and 8,193 IDs, compare all
  248,320 logits and 42 live domains: 18 complete GDN matrices, the
  last three convolution inputs per channel in each recurrent layer
  and all accumulated keys (after RoPE) and values in six attention layers.
- **Per model:** all 1,489,920 logits and 178,157,568 state words
  bitwise identical across the six samples, including signed zeros.
  Both chose 13340 at 8,192 and 524 after the forced step.

This replaces the lost-input gate, not the [historical result](../../numerics-and-context/TODO.md#accepted-investigation-findings--6d74f76).
No reproduction or fix of that divergence. The separate pinned bulk
2B miss below remains a miss; no arithmetic or tolerance change.

## Pinned bulk control on the recovered 8K corpus — 16 Dec

Restored llama.cpp `d812350` build 11429 from the original Nix store
identity and verified its library, Haswell CPU module and headers against
archived digests. Recovered the separate October mixed/Unicode 8,192-ID
corpus from the archived JSON array and verified its raw-ID digest. This is
not the unrecovered original failing stream.

Both original Qwen3.5 GGUFs, CPU only, F32 KV, no flash attention. Native
Haswell + original BLAS, batch/ubatch 2048/512, eight threads and context
8,448 effective. Rust CPU default from `cf504ef9`, 31-ID slices. Compared all
248,320 terminal logits per model under private-network isolation.

| Model | Native/Rust top-1 | Exact logits | Shared top-20 | Max shared logprob gap | Native top-1 probability gap |
|---|---:|---:|---:|---:|---:|
| 0.8B | 18 / 18 | 0 | 19 | 0.166683 | 1.93e-7 |
| 2B | 18 / 18 | 0 | 20 | 0.631726 | 1.81e-6 |

The 2B gap exceeds the historical 0.45 shared-top20 limit on this separate
corpus. Matching top-1 does not establish bulk parity. Accepted older AR1
state/stage results have a different schedule; this comparison did not
capture state or identify the first differing stage. Preserve both input
and arithmetic distinctions; no tolerance, implementation or routing change.

### First-64 boundary comparison

Same raw prefix, last row (position 63), same bulk settings. Native callback
and plain runs had identical terminal logits. Rust tracing also preserved
its terminal logits and all 42 state domains against ordinary prefill.

- With the pinned default, layer-0 input norm matched on both models.
  The first sampled mismatch was the QKV projection, before recurrence:
  5,008/6,144 words on 0.8B and 5,176/6,144 on 2B. Removing BLAS left both
  QKV gaps intact but made 2B layer-0 Q8 output projection exact (from
  2,048/2,048 differences, max absolute error 0.003448).
- With BLAS already off, disabling extra weight buffers made both QKV
  vectors and both alpha vectors exact. The next sampled difference was
  Softplus: 11/16 and 9/16 words. Pinned source uses `logf(1 + expf(x))`;
  llama.cpp 1.1.1 and current Rust use `log1p(exp(x))`.
- With 1.1.1 Haswell, no BLAS or repack, both models matched all **496,640
  terminal logit words** and all **289,280 sampled stage words**. These
  controls separate routes at the sampled boundary; they do not apportion
  the 8K error, independently compare state or close the historical gate.

## ReferenceV1 control and speed

Release, four Rayon threads, A/B/B/A portable vs selected Rust.
Median ms per full forward, 16 aligned steps per pass, 32 samples/arm.
Fresh sessions; all 248,320 logits each step and all 42 final state
domains byte-identical. Includes companion schemes; not an isolated
kernel gain, long-context, serving, GPU or vendor speed comparison.

Independent llama.cpp Haswell CPU, F32 KV, no repack or flash attention,
one token at a time. Same raw France prompt and greedy schedule as the
Q8_0 comparison above. Top-1 and mean KL use all 16 aligned histories
and the complete vocabulary (`tools/model-correctness/accuracy.py`).
Free = matching generated IDs by position, out of 12.

| Diagnostic | Portable → selected ms | Top-1 /16 | Mean KL | Free /12 |
|---|---:|---:|---:|---:|
| Q1_0 | 257.033 → 80.758 | 16 | 0.000527 | 12 |
| Q2_0 | 243.483 → 82.192 | 16 | 0.000645 | 12 |
| Q2_K | 339.045 → 86.562 | 15 | 0.003632 | 8 |
| IQ4_NL | 328.418 → 90.043 | 16 | 0.000098 | 12 |
| IQ4_XS | 315.393 → 85.099 | 16 | 0.001991 | 12 |
| TQ1_0 | 374.791 → 82.389 | 13 | 0.048584 | 0 |
| TQ2_0 | 315.892 → 80.073 | 13 | 0.048584 | 0 |
| Mixed grid | 237.691 → 101.587 | 16 | 0.000121 | 12 |

**Default vs v1.1.1.** Q2_K diverged at generated ID 9; both
ternary copies diverged immediately. Q1_0 produced only whitespace in
both engines. IQ4 and the mixed grid began with “ Paris.” Agreement
on noisy outputs is not evidence of useful model quality.

- Against GGML on identical Rust activations: 82,976,768/82,976,768
  row outputs exact (187 quantized matrices/step, eight files, ReferenceV1).
  All 37,312 independently decoded values in the 18 added block
  formats matched bitwise, including IQ1_M's split scale.
- Prefill without logits, rollback after invalid input, restore,
  stale draft/foreign snapshot refusal, continuation and reset passed
  on every file. Existing short traces reused. No new cancellation claim.
- No matched Qwen GGUF loader/quantizer in installed vLLM 0.33.0
  on L5. Do not compare to a different BF16 checkpoint.
  GGML refuses to create NVFP4 without an external weight scale;
  neither that nor GGML F8_E4M3 is admitted by these paths.
- Release CLI, explicit original sidecars and CPU, raw France prompt:
  mixed grid, Q2_K, Q1_0 and TQ2_0 each completed 5 prompt + 12
  generated tokens. Q1_0 emitted whitespace, TQ2_0 incoherent text.
- L5 private-network `scripts/check.sh` passed all 13 phases
  (22:46–23:09 Singapore) after integrating the session option.
  No physical GPU qualification.

## BF16 quality comparison — 17 Dec

The two stock Unsloth 0.8B files used the default Rust GGML CPU path, one
cached token per call. Reused the [FP8 comparison's official BF16 control,
prose excerpt and 512 fixed next-token targets](CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#bf16-quality-comparison--17-dec).
Both GGUF digests and the original config verified. All 127,139,840 logit
pairs per file were finite and compared with the shared metrics under
private-network isolation. Both runs completed and dropped their sessions.

| File | Perplexity (BF16 44.4119) | ΔNLL, nats | BF16→GGUF KL, mean / max | Same top choice |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 46.7429 (+5.25%) | +0.051156 | 0.042169 / 0.288438 | 443/512 |
| Q8_0 | 44.4826 (+0.16%) | +0.001590 | 0.001945 / 0.014669 | 497/512 |

Q8_0 was closer to BF16 on this excerpt. This is not GGUF/BF16 arithmetic
parity, isolation of quantization loss, answer-quality acceptance, or a
performance/context result. No engine change.
