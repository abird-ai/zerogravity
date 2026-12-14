# Native GGUF packed rows · ROCm · 14 Dec 2026

Qwen3.5 0.8B on X2, Radeon 8060S gfx1151 Wave32, ROCm 7.2.4.
Control `2a8ca284`; same original [Q8_0](ROCM_RESIDENT_GGUF_2026-12-14.md)
and [Q4_K_M](ROCM_AFFINE_K_2026-12-14.md), configuration, tokenizer and
release options (LTO off, 16 codegen units). Q4_K_M uses 98 Q4_K,
36 Q5_K, 17 Q6_K including the tied head, and 36 Q8_0 projections.

## Selection

- [HIP rows](../../../../crates/zerogravity-gpu/src/hip/packed_rows.hip):
  adapt llama.cpp 1.1.1 GGML CUDA/HIP `common.cuh` and `vecdotq.cuh`
  (MIT), not stock MMVQ. Four channels per wave, signed packed dot4.
  Keep Q8_0 / signed Q8_K activation coding, eight-lane source order,
  wide Q8_0/Q6_K accumulation and distinct Q4_K/Q5_K minimum reductions.
  No switch to Q8_1, ties-away rounding or another softplus profile.
- Bind original packed bytes, checked factors, activation scratch, outputs
  and status at load. Fold composite scale/minimum checks into each dot.
  Adjacent projections share one pack and block certificate only for
  identical input, width and activation contract. All rows still report
  status; ordinary output checks and merged completion remain mandatory.
- No new allocations on device or change to the conservative reservation.
  Existing flight, queue, original leases, publication and quarantine.
  One input row selected on Linux HIP gfx1151, other routes unchanged.
  Multiple inputs are an operator capability, not model prefill.

The [resident program](../../../../crates/zerogravity-gpu/src/resident_program.rs)
selects the new rows. It still calls the GGUF schedule once per token.
The [native text projection boundary](../../../../crates/zerogravity-gpu/src/resident_program/text_execution/execute.rs)
still takes BF16 operands. Generalize that boundary without treating
independent requests as consecutive positions of a single state root.

## Device trace

rocprofv3 kernel trace of the same short state test; one run per cell.
Sum of kernel durations in ms, **not** wall time, GPU union, warmed
serving latency or a Standard profile. Includes setup and replay.

| File | 1,120 projections | Composite pass | Activation packs | All kernels | Trace records |
|---|---:|---:|---:|---:|---:|
| Q8_0 | 59.231 → 50.349 | 21.637 → 0 | 1,120 → 580 | 227.489 → 200.738 | 28,532 → 26,233 |
| Q4_K_M | 59.463 → 24.135 | 4.779 → 0 | 1,120 → 688 | 220.459 → 173.078 | 28,558 → 26,488 |

The 1,728 `accumulate_*` dispatches still cost 87.465 / 83.606 ms
respectively. Profile attention and KV work on real prompts before
choosing tiles. A projection speedup cannot remove token-serial prefill.

## Uncached serving

C1, first engineering request from each profile. One cold warmup per
process excluded. Context 2304 **diagnostic** for all cells; 128 output
cap, greedy, no prefix cache. Control first on Q4_K_M, candidate first
on Q8_0. One pair per row. Interval = (elapsed − first text) / (output − 1),
not measured hardware ITL.

| File | In / out | Elapsed s | First text s | Interval ms | Forward dispatches |
|---|---:|---:|---:|---:|---:|
| Q4_K_M | 122 / 56 EOS | 8.212 → 7.878 | 5.527 → 5.496 | 48.82 → 43.32 | 816,686 → 757,889 |
| | 1,016 / 73 EOS | 50.348 → 42.179 | 46.539 → 38.983 | 52.91 → 44.39 | 5,250,695 → 4,891,251 |
| | 2,042 / 128 | 106.972 → 90.744 | 99.894 → 84.605 | 55.74 → 48.34 | 11,114,159 → 10,398,261 |
| Q8_0 | 122 / 128 | 12.460 → 10.480 | 6.115 → 4.986 | 49.96 → 43.26 | 1,143,215 → 1,051,953 |
| | 1,016 / 117 EOS | 54.695 → 47.845 | 48.129 → 42.176 | 56.61 → 48.87 | 5,478,395 → 5,063,599 |
| | 2,042 / 128 | 109.263 → 99.180 | 101.574 → 92.054 | 60.54 → 56.11 | 11,114,159 → 10,320,177 |

Reverse-order Everyday with a fresh process per side after binding
validation changes: Q4_K_M 51.028 → 42.934 s (first text 47.175 → 39.349,
interval 53.50 → 49.79 ms); Q8_0 55.371 → 48.438 s (48.753 → 42.868,
57.05 → 48.02 ms). Elapsed reductions across the two orders:
15.9–16.2% Q4_K_M, 12.5% Q8_0. Two pairs, not a latency distribution.

All 12 pairs including four warmups: 824/824 IDs (632 + 192), text and
prompt hashes, finish, usage and model steps identical. No cached tokens
or failed GPU quanta. Excluding the head, 186 projections now use 114
packs for Q4_K_M and 96 for Q8_0. Removing 186 composite passes and
two launches per reused pack saves 330 / 366 launches per step, plus
one per evaluated head including EOS. No peak-memory measurement.

Standard still spends over 92% of elapsed time to first text. Earlier
same-file llama.cpp HIP Standard took 0.928 / 1.082 s with different
continuations (see linked controls above). Not a new upstream run,
quality comparison or matched vLLM route. Ordinary GPU GGUF remains 512.

## Verification

- Isolated release: 21 focused tests passed. On X2,
  `hip_packed_input_rows`: 8 inputs × 19 outputs × four formats,
  three blocks per row. All 608 outputs bit-exact to the CPU source dot;
  zero status, aliased output/status refused, no residual reservations.
- `physical_hip_gguf_wide_state` on both original files: 187 bindings
  each, 748 malformed legacy constructor refusals each, 1,794 / 1,884
  cached handle comparisons (Q8_0 / Q4_K_M). All 248,320 logits exact
  on short prefill, decode and replay; 42 CPU state domains exact on
  decode and replay. Queue cancellation and stale publication refused.
  Capacity 4096, **not** a 4096-token prompt.
- Healthy and unknown-completion probes passed. Unknown retained 24
  handles and the 64 MiB envelope, pending and fenced; no Ready, commit
  or root change. All 18 isolated X2 runs returned to 283,406,336 bytes
  VRAM, 0% busy and no KFD clients before the next process.
- All 13 private-network workspace phases passed after module ordering
  and a scoped enum lint fix (one box per projection). No new physical
  CUDA or Vulkan qualification.
