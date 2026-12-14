# Direct GGUF attention · gfx1151 · 14 Dec 2026

Original Qwen3.5 0.8B [Q4_K_M and Q8_0](ROCM_PACKED_ROWS_2026-12-14.md),
same config/tokenizer and X2 Radeon 8060S. Control `fc7b0169` already
[tiles eight consecutive positions](ROCM_GGUF_PREFILL_2026-12-14.md).
The intervening guidance commit `d10f424e` changed no executable code.

## Execution

- [Two HIP kernels](../../../../crates/zerogravity-gpu/src/hip/f32_attention.hip),
  [one checked launch boundary](../../../../crates/zerogravity-gpu/src/hip/ordered_attention.rs).
  Linux gfx1151 Wave32, 128 threads, ReferenceV1, width 256, token-major
  FP32 KV. Applies to both tiled and scalar positions, including decode.
  Other devices and widths retain the staged path. No new device buffers;
  the original shared scratch reservation and context limits remain.
- llama.cpp 1.1.1 `ggml-cuda/mmvf.cu` and `common.cuh` wave reduction
  adapted to the source FP32 order. Its `fattn-vec.cuh` scales Q early;
  vLLM 0.33.0 `triton_unified_attention.py` uses tiled dots and online
  rescaling. Neither is the required dot → scale → masked softmax → PV.
  Do not substitute the BF16 reduction, storage or arithmetic profile.
- QK: one wave per head/key, eight ordered FMAs per lane. Fold offsets
  16, 8, 4, **1, 2**. Store both the raw dot and masked score. Private
  append clears future keys, so their raw dots are +0 and scores −∞.
- PV: map each source lane to one of four waves and eight registers.
  Read adjacent V channels, preserve the same 32 chains, fold the first
  three levels in registers and the last two via shared memory. Execute
  through `ceil(visible / 256) × 256`, not the entire capacity:
  extra zero FMAs can change −0. Softmax, state append, causal / finite
  checks, private banks, queue, completion and publication are unchanged.
- At capacity 2304, remove 54 MiB of logical staging per position:
  two planes × six layers × 2304 tokens × 512 FP32 words. Not measured
  memory traffic. QK drops from 35 launches to one per layer; PV from
  `8 + 24 × ceil(visible / 256)` to one, excluding output checks.

## Profiling

Matched rocprofv3 kernel traces, Q4_K_M, 4096-capacity short state test
including setup and replay. 270 attention calls per operation. One trace
per build; sums of device durations, **not** GPU union or wall time.

| Scope | Control | Direct |
|---|---:|---:|
| QK accumulation only → whole QK | 6,480 / 492.128 ms | 270 / 2.050 ms |
| PV accumulation only → whole PV | 6,480 / 41.687 ms | 270 / 0.921 ms |
| All strided copies | 10,262 / 35.057 ms | 7,832 / 8.527 ms |
| All kernel records | 129,666 / 917.709 ms | 111,556 / 334.648 ms |

The control's separate reductions and scaling aren't in the first two rows.
Most key positions in this diagnostic are masked; don't extrapolate the
QK ratio to a full window.

### Real prompt

A separate Q4_K_M `serve` trace used the first Short engineering prompt
(122 inputs, one output ID 760 in both arms) at capacity 2304. Includes
process setup, not warmed endpoint timing. 732 QK and 732 PV calls.

- All records: 280,037 → 232,439; summed 1,435.180 → 635.405 ms.
  Exactly 47,580 forward launches removed, plus 18 fewer runtime copies.
- QK / PV accumulation alone: 17,568 records each, 623.709 / 93.357 ms.
  Whole direct QK / PV: 3.549 / 2.350 ms. All strided copies:
  26,352 → 21,228, 51.984 → 24.351 ms. KV append remains separate.
- At Standard length (2,169 model steps) the launch formula predicts
  2,017,494 fewer launches and avoids 114.38 GiB logical staging.
  Derived, not a Standard GPU trace.

Remaining direct-path work in the Short trace, by kernel name:

| Scope | Records | Summed ms |
|---|---:|---:|
| GDN recurrence including final scale | 50,508 | 124.850 |
| Packed projections | 3,163 | 123.423 |
| Softmax including reductions | 27,816 | 103.745 |
| Finite, interval, causal and merged status checks / clear | 45,555 | 74.529 |
| SiLU and sigmoid gates | 13,566 | 44.997 |
| GDN convolution and coefficients | 30,744 | 38.967 |

Next: GDN register-resident state columns with the same two 32-lane
reductions. Neither the 38-launch softmax nor every full-plane append
needs to remain as-is; keep numerical and private-state guarantees.

## Physical checks

- L5 isolated release, 11 focused tests passed, 3 ignored. Initial build
  caught a missing field on the CUDA batch constructor; direct HIP attention
  stays off there. The first workspace gate requested a rustfmt-only
  array wrap in the launch metadata after the physical builds. Fixed;
  all 13 private-network `scripts/check.sh` phases passed on rerun.
- X2: both originals at 512 and 4096 capacity. Each matched the CPU's
  248,320 FP32 logits and 42 domains bit-for-bit after two tiles from a
  nonempty prefix. Split replay, state-only prefill, cancellation, stale
  commit refusal, decode and restore passed. Not a 4096-token prompt.
- Extended the ordinary-capacity test to 259 tokens. The tile spanning
  tokens 252–259 crosses from 256 to 512 PV terms. All logits matched at
  259, and every logit and state domain on decode and replay.
  Initial 16-token dispatches at capacity 512: 44,274 → 38,226 Q4_K_M
  and 44,202 → 38,154 Q8_0. Same additional 886,272 tile bytes as control.
- Separate synthetic healthy and unknown-completion tests passed. Unknown:
  retained 24 handles and 64 MiB, pending/fenced without Ready, commit or
  root change. Real sessions released reservations without fencing.
- All 23 isolated X2 runs (including controls, traces and llama.cpp)
  returned to the initial 283,406,336 VRAM bytes, 0% busy and no KFD
  clients. No peak-memory measurement.

## Serving

Greedy C1 streaming raw completions, no prefix reuse, original engineering
prompts, 2304 diagnostic capacity, output cap 128, one fresh process per
file/build. Same [procedure](ROCM_GGUF_PREFILL_2026-12-14.md#serving).
First nonempty text; interval = (elapsed − first text) / (outputs − 1).
Control Q4_K_M then Q8_0, direct Q8_0 then Q4_K_M. Exclude each 21+8
warmup. One pair per row, not a distribution.

| File | In / out | Elapsed s | First text s | Interval ms |
|---|---:|---:|---:|---:|
| Q4_K_M | 122 / 56 EOS | 4.835 → 3.255 | 2.709 → 1.625 | 38.650 → 29.631 |
| Q4_K_M | 1,016 / 73 EOS | 28.441 → 16.395 | 24.192 → 14.197 | 59.016 → 30.535 |
| Q4_K_M | 2,042 / 128 | 60.639 → 37.928 | 53.565 → 32.568 | 55.699 → 42.203 |
| Q8_0 | 122 / 128 | 8.226 → 6.241 | 2.954 → 2.029 | 41.507 → 33.162 |
| Q8_0 | 1,016 / 117 EOS | 32.236 → 20.409 | 26.764 → 16.435 | 47.178 → 34.261 |
| Q8_0 | 2,042 / 128 | 68.700 → 38.694 | 62.057 → 34.303 | 52.311 → 34.582 |

8/8 pairs including warmups: 646/646 IDs, text hashes, counts and finish
matched. Warmup elapsed also fell, 37.075 → 35.265 s Q4_K_M and
37.017 → 33.967 s Q8_0. First text still accounts for 86–89% of Standard.

### Reverse order

Repeat Everyday, direct Q4_K_M then Q8_0, control Q8_0 then Q4_K_M.
The same outputs, including 206/206 IDs across the four pairs with
warmups. Across the two run orders, elapsed fell 38.7–42.4% on Q4_K_M
and 23.8–36.7% on Q8_0. The variation is material, especially Q8_0 TTFT.

| File | In / out | Elapsed s | First text s | Interval ms |
|---|---:|---:|---:|---:|
| Q4_K_M | 1,016 / 73 EOS | 27.315 → 16.756 | 24.183 → 14.507 | 43.497 → 31.235 |
| Q8_0 | 1,016 / 117 EOS | 32.780 → 24.975 | 27.329 → 20.919 | 46.994 → 34.962 |

### Ordinary context

Same builds at the ordinary 512-token limit, Short, one pair per file.
Control first for Q4_K_M, direct first for Q8_0. All 200 IDs and hashes
matched including warmups. **Cold exception:** Q8_0's 21+8 warmup took
33.750 → 37.633 s, despite a faster warmed request. Q4_K_M's took
34.378 → 32.018 s. These runs isolate capacity, not release packaging.

| File | In / out | Elapsed s | First text s | Interval ms |
|---|---:|---:|---:|---:|
| Q4_K_M | 122 / 56 EOS | 4.167 → 3.591 | 2.368 → 1.983 | 32.707 → 29.247 |
| Q8_0 | 122 / 128 | 7.377 → 6.837 | 2.723 → 2.417 | 36.646 → 34.799 |

Overall: 16/16 control/direct pairs and 1,052/1,052 generated IDs exact.
This includes warmups, excludes traces and does not compare different files.

## Same-file upstream comparison

llama.cpp HIP 1.1.1, `/completion`, same hardware, files, prompt hashes,
input counts, context, greedy policy and output cap. Verified ROCm0
25/25 layers offloaded, flash attention off, F32 K/V, one slot,
zero prompt cache hits. One warmup excluded per file.

| File | In / out | Elapsed s | First text s | Interval ms | Common leading IDs |
|---|---:|---:|---:|---:|---:|
| Q4_K_M | 122 / 68 EOS | 0.346 | 0.027 | 4.76 | 4 |
| Q4_K_M | 1,016 / 70 EOS | 0.555 | 0.204 | 5.08 | 7 |
| Q4_K_M | 2,042 / 128 | 0.914 | 0.230 | 5.39 | 34 |
| Q8_0 | 122 / 56 EOS | 0.359 | 0.029 | 5.99 | 51 |
| Q8_0 | 1,016 / 62 EOS | 0.499 | 0.114 | 6.30 | 24 |
| Q8_0 | 2,042 / 128 EOS | 1.059 | 0.222 | 6.59 | 26 |

llama.cpp remains much faster, including when both deliver 128 tokens.
All six measured continuations differ; not output or quality equivalence.
