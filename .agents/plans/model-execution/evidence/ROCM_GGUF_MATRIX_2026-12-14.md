# Packed GGUF matrix prefill and decode · gfx1151 · 14 Dec 2026

Original Qwen3.5 0.8B [Q4_K_M and Q8_0](ROCM_PACKED_ROWS_2026-12-14.md),
X2 Radeon 8060S, Linux HIP Wave32. Control: the matched eight-position
[private-KV row build](ROCM_GGUF_PROMPT_ROWS_2026-12-14.md) of
`8613f504` (before the equivalent RMS guard spelling change).

## Selection

- [HIP dots](../../../../crates/zerogravity-gpu/src/hip/packed_rows.hip):
  adapt the shared weight fragment approach from llama.cpp 1.1.1
  `ggml-cuda/mmq.cuh` over the existing GGML packed integer dot port.
  A 128-thread workgroup owns up to 16 output channels. Each eight-lane
  group decodes a fragment once and uses it for **four** prompt columns.
  [Cold binding](../../../../crates/zerogravity-gpu/src/hip/packed_rows.rs)
  selects one column for decode and uneven input counts. Column count,
  dot kind and source hash identify the executable. Not stock MMQ/MMVQ
  or WMMA: keep ReferenceV1 activation partners and reduction order,
  not Q8_1 or a BF16 numerical profile.
- [Activation preparation](../../../../crates/zerogravity-gpu/src/quantization/activation_fused.rs):
  code once per compatible sibling group. Q8_0: eight words of four
  signed bytes; Q8_K: 64 such words and sixteen sums over 16 codes.
  Q4_K/Q5_K preserve different minimum corrections; Q6_K uses both
  signed subscales per 32 values. Original source bytes and conservative
  scratch; no expanded weights. Portable consumers keep unpacked codes.
  Merge row diagnostics and finite checks in one pass, preserving distinct
  failure bits, per-operation status and the final attempt certificate.
- [Causal schedule](../../../../crates/zerogravity-gpu/src/resident_program/packed_prefill.rs):
  prefer 16 positions, then eight if scratch or arena admission limits
  the larger tile. Both views share one arena. At most 32 positions
  per submission; eight-position remainder then scalar tail, no padding.
  Only the final position feeds optional readout. No independent request
  batching. Keep ordered GDN, attention, private KV and the same
  physical flight. Unroll the RMS load loop without splitting its
  serial FP64 sum.

## Correctness and ownership

- Isolated release build on L5: 53 focused tests passed, 16 ignored.
  Nine explicit X2 cases below. The initial workspace gate stopped on
  three strict Clippy findings (stripe count, lane guard, RMS predicate).
  Rebuilt and reran physical qualification after the fixes. All 13
  phases of the full private-network `scripts/check.sh` rerun passed
  on the assembled changes. No hosted or other-device qualification.
- [Packed projection differential](../../../../crates/zerogravity-gpu/src/hip/packed_rows/tests.rs):
  16 independent inputs × 19 outputs × four formats, odd three-block
  stride. All 1,216 words CPU-exact, status zero, alias rejected, leases
  and reservations retired. Original activation preparation differential:
  272 portable-layout cases, 1,483,608 exact intermediate words.
- Ordered row differential includes two independent groups at widths
  129 and 4096, signed zero and subnormals, invalid width refusal,
  residual overflow and preservation of earlier status bits.
- [Both originals](../../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification.rs):
  nonzero prefix, 32 positions together and split 17+15, state-only
  prefill, decode, restore, replay, cancellation and stale refusal.
  At 512 a 16+8 submission crosses the PV padding boundary and reads
  logits at 259. All 248,320 logits and 42 domains CPU-exact. The 4096
  **capacity** check is not a full-length prompt.
- Each original: 187 quantized operations, 374 distinct statuses,
  748 malformed binding refusals. Physical reservations returned to
  zero. Healthy synthetic retirement passed. Unknown completion retained
  the source, 24 handles and 64 MiB pending and fenced without Ready,
  commit or root change. No new completion owner.
- Extra admitted arena: 950,272 → 1,900,544 bytes for both files at
  both capacities. One arena, not a second reservation for the tail.
  Additional host-side views and cold bindings were not measured.
  32-position forward launches, together / split:

| Capacity | Q4_K_M | Q8_0 |
|---|---:|---:|
| 512 | 9,293 / 16,214 | 9,221 / 15,854 |
| 4096 | 9,317 / 16,454 | 9,245 / 16,094 |

## Serving

Greedy C1, uncached, one slot, first engineering prompt per
[workload](../../../../tools/serve-workloads/README.md), 128 cap.
Control → candidate. Same qualification CLI features, capacity 512
(ordinary limit) or 2304 (diagnostic only). First nonempty text;
interval is remaining elapsed divided by remaining delivered tokens.
One primary pair per row; longer prompts follow Short in the same
process. Do not attribute the combined change to a single kernel.

| File · capacity | In / out | Elapsed s | First text s | Interval ms | Forward launches |
|---|---:|---:|---:|---:|---:|
| Q4_K_M · 512 | 122 / 56 EOS | 1.474 → 1.873 | 0.578 → 1.023 | 16.298 → 15.469 | 118,741 → 99,436 |
| Q8_0 · 512 | 122 / 128 | 3.361 → 3.490 | 0.902 → 1.319 | 19.364 → 17.096 | 205,431 → 173,101 |
| Q4_K_M · 2304 | 122 / 56 EOS | 1.779 → 1.857 | 0.778 → 1.045 | 18.204 → 14.763 | 119,485 → 100,180 |
| Q4_K_M · 2304 | 1,016 / 73 EOS | 6.569 → 5.124 | 5.226 → 4.032 | 18.644 → 15.168 | 465,634 → 377,330 |
| Q4_K_M · 2304 | 2,042 / 128 | 13.463 → 10.774 | 11.218 → 8.718 | 17.675 → 16.186 | 911,931 → 737,509 |
| Q8_0 · 2304 | 122 / 128 | 3.357 → 3.668 | 0.937 → 1.323 | 19.056 → 18.465 | 207,027 → 174,697 |
| Q8_0 · 2304 | 1,016 / 117 EOS | 10.537 → 8.890 | 8.039 → 6.760 | 21.532 → 18.359 | 514,314 → 420,050 |
| Q8_0 · 2304 | 2,042 / 128 | 18.984 → 17.017 | 16.438 → 14.684 | 20.052 → 18.369 | 898,107 → 728,257 |

Everyday elapsed fell 22.0% / 15.6%, Standard 20.0% / 10.4%.
Standard delivered 9.51 → 11.88 / 6.74 → 7.52 output tokens/s
including prefill. First Short requests regressed despite faster
decode intervals. The cold 21+8 warmup includes compilation but does
not exercise the eight-position tail of the 122-token input. At 2304
it took 11.386 → 10.914 / 10.402 → 9.390 s; at 512, 11.108 →
10.800 / 10.264 → 9.155 s.

### Reverse order and short requests

Candidate first, Q8_0 before Q4_K_M, new processes at 2304. Repeat Short
immediately in each process without prefix reuse, then Everyday and
Standard. Same inputs, IDs and dispatch counts as the primary pairs.

| File · request | Elapsed s | First text s | Interval ms |
|---|---:|---:|---:|
| Q4_K_M · Short first | 1.627 → 1.870 | 0.609 → 1.046 | 18.498 → 14.973 |
| Q4_K_M · Short again | 1.570 → 1.301 | 0.588 → 0.480 | 17.848 → 14.933 |
| Q4_K_M · Everyday | 6.170 → 5.173 | 4.990 → 4.057 | 16.386 → 15.496 |
| Q4_K_M · Standard | 12.759 → 10.654 | 10.678 → 8.715 | 16.384 → 15.272 |
| Q8_0 · Short first | 3.617 → 3.681 | 1.089 → 1.352 | 19.905 → 18.341 |
| Q8_0 · Short again | 3.423 → 3.026 | 0.922 → 0.812 | 19.700 → 17.436 |
| Q8_0 · Everyday | 10.216 → 9.331 | 7.883 → 7.039 | 20.116 → 19.758 |
| Q8_0 · Standard | 19.044 → 16.772 | 16.365 → 14.379 | 21.095 → 18.844 |

Across both orders Standard elapsed fell 16.5–20.0% / 10.4–11.9%.
The first Short loss was in first text, not the subsequent interval.
The second Short was faster on both files. This is consistent with a
first-use cost, not proof of its cause. No second Short at 512.
Keep the measured longer-workload gain; investigate first-use cost and
ordered RMS separately.

Including warmups and repeats, 22/22 pairs matched prompt/text hashes,
usage, finish reason, steps and **1,676/1,676 output IDs**. No traces
or cross-engine comparisons in that count. All nine final X2 physical
tests and nine new serving/profiling processes returned to 283,406,336
VRAM bytes, 0% busy and no KFD clients. No peak measurement.

### Endpoints and upstream

Against the same campaign's `e855bdf4` executable, **both changes
together** took Standard from 17.077 → 10.774 s and 23.541 → 17.017 s.
At 512, first Short elapsed fell 2.034 → 1.873 s and 3.991 → 3.490 s,
but first text rose 0.989 → 1.023 s and 1.141 → 1.319 s. All 846
primary IDs matched. These are direct endpoint comparisons, not
compounded percentages from earlier campaigns.

Same-file [llama.cpp HIP control](ROCM_GGUF_ORDERED_F32_2026-12-14.md#same-file-upstream)
from this campaign: same prompt hashes and input counts, one slot, F32 KV,
flash attention off, 25/25 layers on ROCm0 and no cached input.
Standard 0.911 / 1.121 s total vs 8.718 / 14.684 s to first text
alone here. All six measured continuations differed. No quality or
speed parity claim; vLLM 0.33.0 lacks a matched generic Qwen GGUF route.

## Real prompt trace

Q4_K_M, capacity 2304, 122+1, ID 760. rocprofv3, sums of individual
kernel durations including setup, not elapsed time or GPU busy-time
union. Traces finalized during intentional server shutdown. Forward
counter 46,349 → 37,516; runtime copies 977 → 984.

| Group | Records | Summed ms |
|---|---:|---:|
| Packed projections | 3,163 → 1,861 | 122.031 → 70.061 |
| Activation preparation | 1,939 → 1,141 | 12.382 → 8.676 |
| Checks and status | 15,464 → 10,201 | 19.730 → 14.536 |
| RMS | 1,633 → 961 | 50.759 → 38.503 |
| Strided copies | 10,248 → 10,248 | 11.327 → 11.502 |
| KV append | 732 → 732 | 2.008 → 1.991 |
| All | 47,326 → 38,500 | 258.244 → 182.762 |

RMS still exceeds the 36.340 ms staged sum at `e855bdf4`.
An exploratory matrix build before the loop unroll and Clippy edits
gave 38.470 ms RMS, 183.126 ms overall; no isolated unroll win.
Its Standard elapsed was 11.159 / 17.370 s. Keep those observations
separate from the final comparisons.
