# Resident GGUF row execution · gfx1151 · 14 Dec 2026

X2 Radeon 8060S, original Qwen3.5 0.8B Q4_K_M and Q8_0. Matched
against [ordered softmax and gates](ROCM_GGUF_ORDERED_F32_2026-12-14.md)
at `e855bdf4`. Same source, reference arithmetic, workload and
uncached greedy C1 serving settings. One pair per file and prompt.

## Normalization, RoPE and private state

- [Ordered producers](../../../../crates/zerogravity-gpu/src/hip/ordered_f32.hip)
  adapt GGML `norm.cu` workgroup rows and `rope.cu` pair ownership.
  No stock parallel sum or fast reciprocal square root. RMS up to
  width 4096 uses FP32 squares, serial FP64 accumulation, rounded
  mean and the existing HIP rounded root and inverse. Apply inverse
  and gamma separately. Residual adds and all outputs are certified.
- [RoPE](../../../../crates/zerogravity-gpu/src/rope_angles.rs) reuses
  the ordered angle chain and original sine/cosine tables. Direct Q/K
  rotation rounds the second product before the first FMA. Copy the
  unrotated tail and V unchanged. Three launches instead of 43 before
  output checks for 32 pairs. Keep staged fallbacks.
- [Prompt banks](../../../../crates/zerogravity-gpu/src/resident_inference.rs):
  initialize each private bank on its first write, zeroing the future.
  For every later append in the same flight the bank already contains
  all but the preceding and current positions. Copy only the preceding
  slab and append the current one. Check each write before reuse.
  No committed mutation or dependence on the last flight. Final state
  checks remain. Keep the original full-append ABI for scalar, batch
  comparisons and BF16; an initial build exposed that shared caller.
- Native gates do not need staged scratch. At 512 this widens more
  gates and increases admitted tile workspace from 886,272 to 950,272
  bytes. No new state, queue, readback or completion owner.

## Original-model checks

Isolated release runs on both files, capacities 512 and 4096, after a
three-token prefix. Two eight-position tiles together and split, state-only
prefill, decode, restore, replay, cancellation and stale refusal. All
248,320 logits and 42 domains bit-exact against CPU. At 512, cross
the 256-token PV padding change. Not a 4096-token prompt test.
Tiled/split forward launches, Q4_K_M then Q8_0:

| Capacity | Q4_K_M | Q8_0 |
|---|---:|---:|
| 512 | 5,858 / 13,221 | 5,786 / 12,897 |
| 4096 | 5,882 / 13,437 | 5,810 / 13,113 |

The real sessions retired to zero reservation. Synthetic healthy and
unknown-completion probes passed: the latter kept the source and 24
handles in a fenced 64 MiB envelope without Ready, commit or root change.
All seven test and five serving/profiling processes returned to 283,406,336
VRAM bytes, 0% busy and no KFD clients. Not peak memory.

## Serving

Warmup 21+8, no prefix cache, first engineering prompts, natural EOS.
Same diagnostic binaries at ordinary 512 and diagnostic 2304. Interval
is (elapsed − first text) / (output count − 1). All 12 pairs including
warmups matched prompt/text hashes, usage, stop, model steps and **846/846
IDs**. The matched binary preceded a logically equivalent RMS guard lint
fix. No latency attribution to an individual kernel.

| File · capacity | In / out | Elapsed s | First text s | Interval ms | Forward launches |
|---|---:|---:|---:|---:|---:|
| Q4_K_M · 512 | 122 / 56 EOS | 2.034 → 1.474 | 0.989 → 0.578 | 18.990 → 16.298 | 202,279 → 118,741 |
| Q8_0 · 512 | 122 / 128 | 3.991 → 3.361 | 1.141 → 0.902 | 22.438 → 19.364 | 338,243 → 205,431 |
| Q4_K_M · 2304 | 122 / 56 EOS | 2.017 → 1.779 | 0.912 → 0.778 | 20.081 → 18.204 | 200,053 → 119,485 |
| Q4_K_M · 2304 | 1,016 / 73 EOS | 8.050 → 6.569 | 6.670 → 5.226 | 19.168 → 18.644 | 857,676 → 465,634 |
| Q4_K_M · 2304 | 2,042 / 128 | 17.077 → 13.463 | 14.638 → 11.218 | 19.202 → 17.675 | 1,686,893 → 911,931 |
| Q8_0 · 2304 | 122 / 128 | 4.286 → 3.357 | 1.217 → 0.937 | 24.162 → 19.056 | 336,869 → 207,027 |
| Q8_0 · 2304 | 1,016 / 117 EOS | 12.294 → 10.537 | 9.452 → 8.039 | 24.496 → 21.532 | 936,892 → 514,314 |
| Q8_0 · 2304 | 2,042 / 128 | 23.541 → 18.984 | 20.483 → 16.438 | 24.075 → 20.052 | 1,673,069 → 898,107 |

Cold diagnostic warmups including compilation: 18.151 → 11.386 s and
17.196 → 10.402 s. Same-file llama.cpp HIP in this campaign still took
only 0.911 / 1.121 s on Standard, with different continuations.

## Real prompt trace

Q4_K_M, 2304 capacity, 122+1, same ID 760, rocprofv3. Sum of kernel
durations including setup, not time to first text or busy-time union.
Forward counter 88,053 → 46,349. RoPE excludes the separate copies.

| Group | Records | Summed ms |
|---|---:|---:|
| RMS | 6,532 → 1,633 | 36.340 → 50.759 |
| Residual | 816 → 816 | 1.160 → 0.973 |
| RoPE | 27,084 → 2,196 | 31.583 → 4.635 |
| Strided copies | 14,640 → 10,248 | 16.634 → 11.327 |
| KV append | 732 → 732 | 10.505 → 2.008 |
| Checks and status | 22,989 → 15,464 | 45.949 → 19.730 |
| Packed projections | 3,163 → 3,163 | 124.752 → 122.031 |
| All | 89,055 → 47,326 | 312.198 → 258.244 |

RMS **regressed** in isolation despite fewer launches. Keep the combined
request gain; target the serial ordered sum without changing its order.
