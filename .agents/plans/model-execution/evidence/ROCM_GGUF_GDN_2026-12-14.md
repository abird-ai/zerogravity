# Fused GGUF recurrence · gfx1151 · 14 Dec 2026

Original Qwen3.5 0.8B [Q4_K_M and Q8_0](ROCM_PACKED_ROWS_2026-12-14.md)
on X2 (Radeon 8060S). Control `7a2856f4` includes eight-position
prefill and [direct QK and PV](ROCM_GGUF_DIRECT_ATTENTION_2026-12-14.md).
The two arms use the same GGUF bytes, config, tokenizer and ReferenceV1
arithmetic. Compare each file to itself, not to the other quantization.

## Execution

- [HIP register columns](../../../../crates/zerogravity-gpu/src/hip/f32_gdn.hip)
  adapted from llama.cpp 1.1.1 `ggml-cuda/gated_delta_net.cu`. One
  Wave32 per value column, four waves per workgroup. Four keys and four
  state words per lane through both dots. No separate QKV staging or
  intermediate state/reduction writes. One position per call; **not**
  a block-parallel recurrence or a change to temporal order.
- Decay each FP32 state word **before** the key dot, unlike GGML's
  scalar-gate path. Subtract, then multiply by beta. Update each word
  with a single FP32 FMA. Apply the final scale **after** the query dot,
  unlike vLLM 0.33.0 FLA `fused_recurrent.py`. Both dots and QK share
  the [source reduction](../../../../crates/zerogravity-gpu/src/hip/f32_wave.hip):
  four-by-eight lanes, fold offsets 16, 8, 4, 1, 2. No BF16 rounding.
- [Checked launch](../../../../crates/zerogravity-gpu/src/hip/gdn.rs):
  Linux HIP gfx1151 Wave32, width 128, contiguous keys per column.
  Other devices and widths keep the staged implementation. Same private
  prior/proposal banks, leases, stream, cancellation and completion.
  No new device allocation or reduction in shared scratch reservation.
- The producer ORs nonfinite state/output into the initialized attempt
  status before bank reuse. Packed prefill omits those two separate
  scans per recurrence; scalar checks and final proposal scans remain.
  Convolution, coefficient arithmetic and the post-recurrence gate
  are unchanged.
- At this geometry the original 26 launches comprise three copies,
  decay, two nine-launch dots, residual, beta, update and scale.
  One fused launch replaces them. For 18 layers the predicted saving
  is `450 × model steps + 36 × tiled positions` forward launches.

## Correctness and ownership

- [Physical column test](../../../../crates/zerogravity-gpu/src/hip/gdn/tests.rs):
  exact CPU state and output including the Q8_0 Standard midpoint
  (`be6740a1`, not `be6740a2`), subnormal data and an unchanged prior.
  Incorrect query extent refused. An output-only overflow sets the
  nonfinite bit, preserves an earlier status bit and survives a later
  clean write. Initial test compilation caught an ambiguous byte-slice
  comparison; fixed before execution.
- Both files, capacities 512 and 4096: three-token prefix, 16 more
  positions together and split, state-only prefill, cancellation,
  stale commit refusal, decode, restore and replay. All 248,320 logits
  and 42 state domains exact against CPU after two tiles and at decode
  and replay. At 512, also crossed the PV padding boundary, verifying
  logits at 259 before decode. Not a 4096-token prompt.
- Same extra tile arena: 886,272 bytes at 512 and 950,272 at 4096.
  The 16-token 512-capacity submission fell from 38,226 to 30,450
  launches on Q4_K_M and 38,154 to 30,378 on Q8_0. Real model
  reservations returned to zero without fencing.
- Separate healthy and unknown-completion controls passed. Unknown
  retained 24 handles and 64 MiB pending and fenced, no Ready, commit
  or root change. L5 isolated release checks: 44 passed, 14 ignored.
  Seven selected physical cases ran separately on X2. All 13 phases
  of the private-network `scripts/check.sh` gate passed on L5.

## Serving

One fresh process per build and file. Uncached C1 streaming completions,
greedy, fixed engineering prompts, natural EOS, output cap 128.
Same [procedure](ROCM_GGUF_PREFILL_2026-12-14.md#serving). First nonempty
text; interval = (elapsed − first text) / (outputs − 1). Exclude the
21+8 cold warmup. Control Q4_K_M then Q8_0, fused Q8_0 then Q4_K_M.
One pair per row, not a latency distribution.

### Diagnostic capacity · 2304

| File | In / out | Elapsed s | First text s | Interval ms | Forward launches |
|---|---:|---:|---:|---:|---:|
| Q4_K_M | 122 / 56 EOS | 3.262 → 2.839 | 1.628 → 1.286 | 29.716 → 28.239 | 448,567 → 364,147 |
| Q4_K_M | 1,016 / 73 EOS | 16.395 → 13.564 | 14.145 → 11.356 | 31.238 → 30.665 | 2,176,632 → 1,650,006 |
| Q4_K_M | 2,042 / 128 | 33.589 → 27.227 | 29.759 → 23.501 | 30.153 → 29.337 | 4,302,185 → 3,252,695 |
| Q8_0 | 122 / 128 | 6.279 → 5.981 | 2.075 → 2.004 | 33.102 → 31.309 | 718,721 → 602,351 |
| Q8_0 | 1,016 / 117 EOS | 20.500 → 18.386 | 16.349 → 14.730 | 35.779 → 31.516 | 2,338,480 → 1,792,054 |
| Q8_0 | 2,042 / 128 | 39.277 → 32.350 | 34.857 → 28.314 | 34.797 → 31.780 | 4,288,361 → 3,238,871 |

8/8 pairs and 646/646 IDs matched, including warmups. For 2,042+128
the serving counters confirm 1,049,490 launches removed per file.
Elapsed fell 18.9% and 17.6%; 86–88% still precedes the first text.
Cold warmup elapsed fell 34.279 → 33.058 s and 34.315 → 31.991 s.

### Reverse order · Q8_0

Repeat the smaller Everyday gain with fused first, then control.
Cold warmup: 34.029 → 32.458 s. Both runs again delivered identical
IDs and text, including warmup.

| File | In / out | Elapsed s | First text s | Interval ms | Forward launches |
|---|---:|---:|---:|---:|---:|
| Q8_0 | 1,016 / 117 EOS | 20.643 → 17.111 | 16.691 → 13.459 | 34.068 → 31.481 | 2,338,480 → 1,792,054 |

### Ordinary capacity · 512

Same builds and Short prompt at the ordinary context limit. One pair
per file, 200/200 IDs exact including warmups. Warmed elapsed fell 13.6%
and 13.4%; cold warmups took 31.905 → 30.205 s and 31.621 → 28.992 s.
This isolates capacity, not release packaging.

| File | In / out | Elapsed s | First text s | Interval ms | Forward launches |
|---|---:|---:|---:|---:|---:|
| Q4_K_M | 122 / 56 EOS | 3.623 → 3.131 | 1.980 → 1.676 | 29.864 → 26.451 | 510,643 → 426,223 |
| Q8_0 | 122 / 128 | 6.928 → 6.003 | 2.712 → 2.156 | 33.199 → 30.289 | 779,945 → 663,575 |

Across both capacities and the repeat: 14/14 matched pairs and
971/971 generated IDs, output hashes, prompt hashes, usage, steps and
finish reasons exact. Includes warmups, excludes profiler and upstream
comparisons. All 21 isolated X2 runs (including physical checks,
profiling and llama.cpp) returned to 283,406,336 VRAM bytes, zero
busy and no KFD clients. No peak-memory measurement.

## Real prompt trace

One rocprofv3 kernel trace per arm of Q4_K_M serving 122 Short inputs,
one output (ID 760), capacity 2304. Includes setup. Sums of individual
device durations, **not** GPU union, warmed request time or peak memory.

| Operation | Records before → after | Summed ms before → after |
|---|---:|---:|
| Recurrence arithmetic including final scale | 50,508 → 2,196 | 125.186 → 9.488 |
| All strided copies | 21,228 → 14,640 | 24.418 → 16.600 |
| Finite / interval / causal checks, status merge and clear | 45,555 → 41,235 | 75.137 → 65.063 |
| QK | 732 → 732 | 3.564 → 3.455 |
| All kernel records | 232,439 → 173,207 | 636.640 → 504.476 |

Forward counters: 231,399 → 172,179. Exactly 59,220 fewer launches:
25 saved per recurrence × 2,196, plus 4,320 scans removed over 120
tiled positions. Runtime copies account for the other 12 records.
The recurrence row excludes the three old copies per call and both
separate scans; the fused kernel includes producer checks.

Remaining costs: packed projections 3,163 / 126.106 ms; softmax with
reductions 27,816 / 103.551 ms; SiLU and sigmoid gates 13,566 / 44.697 ms;
GDN convolution and coefficients 30,744 / 38.866 ms. Revisit ordered
softmax and gates before attributing request time to projection alone.

## Same-file upstream comparison

llama.cpp 1.1.1 HIP, same hardware, weights, prompt hashes and input
counts, one slot, 2304 context, greedy, 128 cap. Verified ROCm0,
25/25 layers offloaded, flash attention disabled, F32 KV and zero cached
prompt tokens on all calls. Streamed `/completion`, one warmup omitted.

| File | In / out | Elapsed s | First text s | Interval ms |
|---|---:|---:|---:|---:|
| Q4_K_M | 122 / 68 EOS | 0.355 | 0.027 | 4.909 |
| Q4_K_M | 1,016 / 70 EOS | 0.491 | 0.131 | 5.223 |
| Q4_K_M | 2,042 / 128 | 0.932 | 0.227 | 5.550 |
| Q8_0 | 122 / 56 EOS | 0.358 | 0.029 | 5.985 |
| Q8_0 | 1,016 / 62 EOS | 0.498 | 0.114 | 6.295 |
| Q8_0 | 2,042 / 128 EOS | 1.059 | 0.223 | 6.585 |

Much faster even at equal output count. All six measured continuations
differ. Not output or quality equivalence; vLLM has no matching GGUF
route here.
