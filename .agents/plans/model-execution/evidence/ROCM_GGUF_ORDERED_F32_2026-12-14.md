# Ordered FP32 GGUF producers · gfx1151 · 14 Dec 2026

Original Qwen3.5 0.8B [Q4_K_M and Q8_0](ROCM_PACKED_ROWS_2026-12-14.md)
on X2, Radeon 8060S. Fresh matched control `bcda5ffb` includes
[fused recurrence](ROCM_GGUF_GDN_2026-12-14.md). Same source files,
tokenizer, ReferenceV1, capacity and per-request delivery policy per pair.

## Selection and arithmetic

- [Kernels](../../../../crates/zerogravity-gpu/src/hip/ordered_f32.hip)
  and [bindings](../../../../crates/zerogravity-gpu/src/hip/ordered_f32.rs):
  Linux HIP gfx1151 Wave32, scalar or consecutive-prompt resident
  execution. Staged routes remain for other devices. No new device
  allocation or change to conservative scratch admission.
- Adapt llama.cpp 1.1.1 `ggml-cuda/softmax.cu` row ownership, not its
  `expf` or parallel sum. One group per head; read only causal scores.
  Port the AVX2/FMA exponential from `ggml-cpu/vec.h`. Reduce groups
  of eight with offsets 4, 2, 1 and add the partials in order in FP64.
  Integer long division rounds the binary64 reciprocal to nearest-even
  before narrowing. Write canonical +0 across the entire future.
  No online rescaling as in vLLM 0.33.0 unified attention.
- SiLU uses the same vector exponential but divides the input by the
  rounded denominator **before** an optional multiply. GGML gated
  unary and vLLM SiLU-and-multiply serve the same purpose, not the
  same rounding contract. Sigmoid instead rounds a reciprocal using
  the scalar exponential. Reuse its Arm table and FMA schedule for
  GDN beta, softplus and gain. Keep the ±20 branches and original
  `log(1 + exp(x))`, not the CPU Log1p diagnostic.
- Causal convolution uses four independently rounded products and
  left-associated additions, unlike a contracting `ssm-conv.cu`
  loop. Write only the private three-frame proposal and raw output.
- Each producer ORs interval/finite failures into the existing status.
  Skip its redundant output scans (including scalar recurrence) and
  tiled state scans before bank reuse. Retain final proposal checks,
  leases, queue ordering, cancellation and completion authority.

## Correctness and ownership

- [Physical differentials](../../../../crates/zerogravity-gpu/src/hip/ordered_f32/tests.rs):
  six shrinking prefixes from 4096 to one, poisoned future, underflow,
  partial groups, and 16,385 gate/coefficient inputs including signed
  zero, subnormals, exponential overflow and softplus boundaries.
  CPU output bytes exact including both coefficient intermediates.
  Refuse malformed extents; interval and nonfinite bits accumulate
  across later successful calls.
- Both originals at capacities 512 and 4096: nonempty prefix, two
  eight-position tiles together and split, state-only prefill, decode,
  restore, replay, cancellation and stale commit refusal. All 248,320
  logits and 42 domains CPU-exact; at 512 also checked the PV padding
  transition through position 259. Not a 4096-token prompt.
  Tile arena unchanged: 886,272 / 950,272 bytes. At 512, 16-token
  dispatch counts 30,450 → 11,634 and 30,378 → 11,562 respectively.
  Physical model reservations returned to zero.
- Synthetic healthy retirement passed. Unknown completion retained
  24 handles, source and 64 MiB, pending and fenced without Ready,
  commit or root change. Process retirement required.

## Serving

Warm, greedy, uncached, one slot. First engineering prompt per
[workload](../../../../tools/serve-workloads/README.md), 128 cap.
Short at ordinary 512 and diagnostic 2304; longer prompts diagnostic
only. Same qualification CLI features on both arms. One pair per
row, not a distribution. First nonempty text; interval is remaining
elapsed divided by remaining delivered tokens. Stop = natural EOS.
Control → candidate; no isolated per-operator latency attribution.

| File · capacity | In / out | Elapsed s | First text s | Interval ms | Forward launches |
|---|---:|---:|---:|---:|---:|
| Q4_K_M · 512 | 122 / 56 stop | 3.128 → 2.034 | 1.639 → 0.989 | 27.072 → 18.990 | 426,223 → 202,279 |
| Q8_0 · 512 | 122 / 128 | 6.385 → 3.991 | 2.030 → 1.141 | 34.293 → 22.438 | 663,575 → 338,243 |
| Q4_K_M · 2304 | 122 / 56 stop | 2.772 → 2.017 | 1.286 → 0.912 | 27.019 → 20.081 | 364,147 → 200,053 |
| Q4_K_M · 2304 | 1,016 / 73 stop | 12.941 → 8.050 | 10.964 → 6.670 | 27.459 → 19.168 | 1,650,006 → 857,676 |
| Q4_K_M · 2304 | 2,042 / 128 | 26.980 → 17.077 | 23.443 → 14.638 | 27.849 → 19.202 | 3,252,695 → 1,686,893 |
| Q8_0 · 2304 | 122 / 128 | 5.791 → 4.286 | 1.660 → 1.217 | 32.531 → 24.162 | 602,351 → 336,869 |
| Q8_0 · 2304 | 1,016 / 117 stop | 17.148 → 12.294 | 13.460 → 9.452 | 31.795 → 24.496 | 1,792,054 → 936,892 |
| Q8_0 · 2304 | 2,042 / 128 | 33.287 → 23.541 | 29.317 → 20.483 | 31.259 → 24.075 | 3,238,871 → 1,673,069 |

Everyday fell 37.8% / 28.3%; Standard 36.7% / 29.3%.
Cold 21+8 warmups at 2304 took 33.009 → 18.151 s and
32.118 → 17.196 s; at 512, 30.119 → 17.731 s and 28.739 →
16.843 s. These include compilation. At 512 the original tile
planner's staged SiLU scratch limits leave some gates row-local,
so the dispatch savings per tile differ from those at 2304.

Reverse Q8_0 Everyday (candidate first): 17.896 → 12.652 s,
first text 14.156 → 9.789 s, interval 32.243 → 24.682 ms.
Cold warmup 31.624 → 16.905 s.
Including warmups and that repeat, 14/14 pairs matched on prompt
and text hashes, usage, finish, steps and all 971 output IDs.
Exclude traces and cross-engine comparisons. All 21 X2 processes
returned to 283,406,336 VRAM bytes, 0% busy and no KFD clients.
No peak measurement. Focused isolated release checks: 44 passed,
14 ignored; seven separate X2 physical cases passed. All 13 phases
of the isolated workspace gate passed on L5.

## Real prompt trace

Q4_K_M at 2304, 122 inputs, output ID 760. rocprofv3, sum of kernel
durations including setup, **not** elapsed or a GPU busy-time union.
Both traces finalized on intentional server shutdown.

| Group | Kernel records | Summed ms |
|---|---:|---:|
| Softmax including reductions | 27,816 → 732 | 103.960 → 2.939 |
| SiLU and sigmoid | 13,566 → 1,122 | 44.698 → 1.993 |
| GDN coefficients | 21,960 → 2,196 | 29.019 → 6.542 |
| Convolution | 8,784 → 2,196 | 10.224 → 3.242 |
| Separate checks and status | 41,235 → 22,989 | 65.732 → 45.949 |
| Packed projections | 3,163 → 3,163 | 127.037 → 124.752 |
| All records | 173,207 → 89,055 | 507.465 → 312.198 |

Forward counters 172,179 → 88,053. The other 26 records saved are
runtime buffer copies. Remaining RMS 36.340 ms, RoPE 31.583 ms,
strided copies 16.634 ms, KV append 10.505 ms.

## Same-file upstream

llama.cpp 1.1.1 HIP, ROCm0, 25/25 layers on GPU, flash attention
disabled, FP32 K and V, one slot, capacity 2304. Same prompt hashes
and counts, no cached input. All six warmed continuations differ;
even the equal-length Standard rows are not quality equivalence.

| File | In / out | Elapsed s | First text s | Interval ms |
|---|---:|---:|---:|---:|
| Q4_K_M | 122 / 68 stop | 0.346 | 0.027 | 4.754 |
| Q4_K_M | 1,016 / 70 stop | 0.496 | 0.145 | 5.080 |
| Q4_K_M | 2,042 / 128 | 0.911 | 0.227 | 5.385 |
| Q8_0 | 122 / 56 stop | 0.368 | 0.031 | 6.131 |
| Q8_0 | 1,016 / 62 stop | 0.498 | 0.113 | 6.304 |
| Q8_0 | 2,042 / 128 stop | 1.121 | 0.281 | 6.618 |
