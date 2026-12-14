# Qwen3.5 0.8B packed projections — resident ROCm, 14 Dec 2026

## Original Q4_K_M

- X2 Linux, AMD Radeon 8060S, PCI `0000:c6:00.0`, gfx1151 wave32,
  ROCm 7.2.4. L5 release builds (LTO off, 16 codegen units);
  verified transfer, interpreter/RPATH adapted on X2. Each run in a
  private user/network namespace, one GPU process at a time.
- [Original Unsloth GGUF and CPU checks](CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md):
  `Qwen3.5-0.8B-Q4_K_M.gguf`, 532,517,120 bytes, SHA-256
  `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`.
  Rechecked the GGUF and adjacent original config/tokenizer on both hosts.
  No conversion, expanded weight cache or CPU inference fallback.
- 320 tensors: 133 F32, 98 Q4_K, 36 Q5_K (18 QKV, 18 SSM output),
  17 Q6_K (tied embedding/head, 12 FFN down, four V) and 36 Q8_0
  (SSM alpha/beta). Not a file-wide four-bit codec.
- [Packed single-row GEMV](../../../../crates/zerogravity-gpu/src/quantization/affine_k.rs):
  original 144/176-byte blocks, six-bit scales/minima and Q5_K high
  plane. Reuse [device preparation](ROCM_RESIDENT_GGUF_2026-12-14.md)
  of signed Q8_K. Each group sum uses 32 integer codes; the minimum
  factor is `-d_activation * dmin`, not the Q8_1 half-rounded sum.
  Eight product lanes; Q4_K accumulates four minimum lanes, Q5_K one
  combined integer correction per block before FMA. Existing Q6_K
  and Q8_0 dots and ReferenceV1 profile unchanged.
- Require typed Linux HIP gfx1151 before resident submission. No
  Q4_K/Q5_K embedding, fused batch, CUDA, Vulkan or GPU `run` grant.

## Admission and ownership

- Two static F32 factors per affine K block: 1,761,280 × 8 = 14,090,240
  bytes. Dynamic composites use admitted scratch. The 512-capacity
  metadata check with logits counted 187 projection bindings:
  source 540,423,260 bytes (tied source once), values 6,330,240,
  workspace 7,721,124, status 2,605,492 and two 32,784,384-byte states.
  Sum 622,648,888 bytes; not the whole provider or peak VRAM.
- `physical_hip_gguf_wide_state`: 4096-token buffers, not a full
  prompt. Prefill `[1,7,11]`, decode `[17]` and replay: 248,320 logits
  each bit-exact vs CPU, 42 committed domains exact on decode/replay.
  Queued/acquired cancellation, stale Ready refusal after restore,
  unchanged binding, final unfenced zero physical reservation.
- Separate `physical_hip_gfx1151_healthy` and `_unknown` tiny-source
  controls: sibling, stale, pressure and queued cancellation passed;
  deliberate unknown completion retained 24 handles and the 64 MiB
  envelope, fenced and pending, with no Ready, commit or root change.
  Not a fault injected into the trained model.
- `hip_all_codecs_b1_b2_b4_b8_exact_original_preparation` regression:
  272 cases, 1,483,608 words exact for the four prior codecs only.
  The new affine K path is exercised through the original mixed model.

## Uncached generation

[Server options](../../../../docs/OPENAI.md#start-a-local-server):
one worker, one active request, provider 4096 MiB, host/device 6144 MiB
each. Authenticated loopback, greedy raw streaming completions, no prefix
cache, 128 output cap on the [engineering prompts](ROCM_RESIDENT_GGUF_2026-12-14.md).
Initial observer setup found loopback down before inference; enabled
only inside the mapped private namespace as in `scripts/check.sh`.

| Build / capacity | Input / output | Finish | Elapsed s | TTFT s | Interval ms | Delivered/s | Steps | Forward dispatches |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary 512, Short | 122 / 56 | EOS | 7.082 | 4.605 | 41.45 | 7.91 | 178 | 812,414 |
| Qualification 2304, Everyday | 1016 / 73 | EOS | 50.871 | 47.162 | 51.52 | 1.43 | 1089 | 5,250,695 |
| Qualification 2304, Standard | 2042 / 128 | limit | 108.508 | 101.386 | 56.08 | 1.18 | 2169 | 11,114,159 |

- Short: median of three per metric. Others: one each. Interval =
  (elapsed − TTFT)/(output − 1). Delivered/s includes prefill.
  Excludes the 31.0/31.6 s first requests. Sampled total VRAM after
  requests 1,279,942,656 / 1,466,650,624 bytes at 512/2304, not peaks.
- 11/11 responses, 419/419 generated IDs and all output text SHA-256
  hashes matched L5 CPU ReferenceV1, including warmups and repeated
  France completions. Six CPU controls, reusing identical inputs.
  Prompt hashes/counts, output counts, finish and model steps checked;
  zero cached input and failed GPU quanta. CPU timings under other
  host load are not a performance baseline. Ordinary limit stays 512.

## Paired Standard trace

Final Rust sources, X2, 2304 capacity. Same approved tokenizer and
2,042-token prompt (SHA-256
`4ddaad487a8bf8754fa2d1cbedcc1e15d0981e545757731ccc4e1f8adba40735`),
then the first 127 served IDs. Compared `QwenDenseCpu` ReferenceV1
with captured `ResidentSession` readbacks and committed snapshots.
Sampled lengths 1, every 128 through 1920, 588, then decisions 1, 2
and every 16 through 128 (last history length 2169).

All 27 comparisons bit-exact: 6,704,640 logits, 12,879 layer
observations (34,056,576 words, including raw GDN QKV, attention
and FFN outputs), 1,134 domain comparisons. All ten sampled greedy
decisions agreed with the served IDs. Not every intermediate or
every position. Final physical reservation zero, unfenced.

## Verification

- L5 private-network release `zerogravity-gpu` tests with
  `qwen-source-qualification,hardware-abort-probe`: 17 cold checks
  passed, including malformed/truncated source, nonfinite minimum,
  activation layout, K-block byte-index limits and context guards.
  `real_source_preflight_counts_tied_embedding_once_and_all_private_domains`
  passed on existing 0.8B and 2B plus `ZEROGRAVITY_TEST_GGUF` set to
  this original file. Private `scripts/check.sh`: all 13 phases passed.
- Serving and the short state run preceded the final packed byte-index
  bound, equivalent device gate refactor and metadata test extension.
  No kernel, activation or reduction change after those measurements.
- All nine X2 processes (two servers, four physical tests, two independent
  reference runs and the trace) each returned to 283,406,336 bytes VRAM,
  zero GPU busy and no KFD clients before the next run.

## Independent same-file feedback

X2 llama.cpp HIP 1.1.1, streaming `/completion`, temperature 0,
25/25 layers offloaded to ROCm0, F32 K/V (54 MiB), Flash Attention
off, one slot of 2304, no prompt cache. Same input hashes, counts
and caps. Two separate runs agreed on IDs, text hashes and finish
for all six requests each. France matched ZeroGravity 12/12.

| Prompt | Predicted / finish | Elapsed s, runs 1 / 2 | TTFT s, runs 1 / 2 | Common ID prefix vs ZeroGravity |
| --- | --- | ---: | ---: | ---: |
| Short | 68 EOS | 0.423 / 0.397 | 0.093 / 0.077 | 4 |
| Everyday | 70 EOS | 0.488 / 0.476 | 0.127 / 0.124 | 7 |
| Standard | 128 limit | 0.928 / 0.909 | 0.224 / 0.223 | 34 |

ZeroGravity is substantially slower, especially prefill. Different
arithmetic, endpoints, continuations, EOS accounting and Short capacity:
not quality-matched speed ratios. No matched vLLM GGUF or Gufo result.
No model-quality, concurrency or longer-context acceptance.

## Mixed Q2_K and Q3_K

Recreated the [CPU diagnostic](CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md)
from verified Unsloth Q8_0 with llama.cpp 1.1.1
`--allow-requantize … Q2_K 4`. Original unchanged. All comparisons used
the same derived GGUF (SHA-256
`bc8b8a3084b638dc21178ab0b3fec460cb10505fa6aafdb86f445a21594027a3`),
sidecars and X2 setup as above. Not a published checkpoint or a recommended conversion.

- 132 Q2_K, 30 Q3_K (all FFN down and attention output), 24 Q4_K
  (QKV and V), tied Q6_K embedding/head and 133 F32 tensors.
  [Packed GEMV](../../../../crates/zerogravity-gpu/src/quantization/low_k.rs)
  shares signed Q8_K preparation. Q2_K applies paired minima before
  the product FMA; Q3_K uses signed subscales and a separate high plane.
  Linux HIP gfx1151 resident projections only. No new embedding, batch
  or other backend path. Capacity 512 with logits: 511,548,024 bytes
  accounted including 17,950,720 bytes of static factors; not peak VRAM.
- Same uncached C1 procedure as above, all three prompts reached the
  128-token limit. Short median of three; others once. Two independent
  same-file llama.cpp HIP runs agreed with each other on all six requests.

| Prompt / capacity | Elapsed s | TTFT s | Interval ms | llama.cpp elapsed s | llama.cpp TTFT s | Common IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short / 512 | 10.594 | 4.862 | 45.14 | 0.613 / 0.617 | 0.082 / 0.071 | 128 |
| Everyday / 2304 | 56.330 | 49.120 | 56.77 | 0.695 / 0.716 | 0.123 / 0.122 | 128 |
| Standard / 2304 | 112.616 | 105.015 | 59.85 | 0.835 / 0.857 | 0.224 / 0.223 | 0 |

- Prefill dominates: Standard took 2,169 token steps and 11,114,159
  forward dispatches overall. Ordinary context stays 512. Short and
  Everyday matched llama.cpp text but ended with 118 and 124 IDs
  repeating `332,271`. Standard diverged at token one (760 vs 31248);
  France shared only the first ID. No quality or speedup claim.
- ReferenceV1 CPU vs HIP: all 11 responses, text hashes and 690 IDs
  exact including controls. No cache hits or failed GPU quanta. Same
  result before and after simplifying the shader scale expression.
  Standard trace as above excluding length 1: all 26 sampled histories
  bit-exact (6,456,320 logits, 12,402 observations, 42 domains each).
- Independent llama.cpp Haswell CPU, four threads, F32 K/V, flash off, one token
  per decode: identical 2,042 prompt IDs. At the 16 sampled prefill
  lengths through 1920, ReferenceV1 top-1 matched 15/16 (1408: 303 vs
  11); mean KL(llama.cpp ‖ HIP) 0.006486, next-prompt-token mean NLL
  4.4710 vs 4.4074. CPU Log1p matched all 3,973,120 logit words.
  Diagnostic arithmetic only; no HIP profile or threshold change.
- Short state/replay, cancellation, stale refusal and healthy/unknown
  controls as above passed. All 11 processes retired separately to
  283,406,336 bytes VRAM, idle, no KFD clients. Focused release tests,
  tied-source preflight and all 13 private workspace phases passed
  after correcting a CubeCL literal/runtime type mismatch.

## Q1_0 and Q2_0

- Same X2 and [disposable Q8_0 requantization procedure](CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md).
  Separate GGUFs: 186 projections of the named format, tied Q6_K
  embedding/head and 133 F32 tensors each. Matched file and sidecars
  across all arms. Neither file is a published checkpoint.
- [Grouped GEMV](../../../../crates/zerogravity-gpu/src/quantization/grouped_q8.rs)
  maps the GGML Q8_0 eight-lane dot schedule to four rows per wave32.
  Q1_0 scales four 32-code partials before applying the weight scale;
  Q2_0 pairs the scales and alternates blocks between two FMA chains.
  llama.cpp 1.1.1 HIP MMVQ instead uses Q8_1, rounds ties away from zero
  and sums a whole 32-code group before scaling. Not interchangeable.
- One static scale per 18-byte block; no composite or row status pass.
  Block flags still merge into the mandatory status word. Individual
  flag readback is diagnostic only. Capacity 512 with logits: Q1_0
  380,745,624 bytes; Q2_0 466,273,176. Not peak VRAM. Both passed the
  short logits/state, replay and cancellation checks above with 4096-token
  buffers, including diagnostic prefill and ordinary decode.

Same uncached C1 prompts, one warmed request each, all 128 outputs.
Short at ordinary 512; Everyday and Standard at diagnostic 2304.
Same-file llama.cpp HIP at 2304 throughout; prefix = common initial IDs.

| Format / prompt | Elapsed s | TTFT s | Interval ms | llama.cpp elapsed s | llama.cpp TTFT s | Prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q1_0 Short | 12.477 | 5.897 | 51.81 | 0.529 | 0.050 | 15 |
| Q1_0 Everyday | 43.632 | 38.152 | 43.15 | 0.624 | 0.105 | 112 |
| Q1_0 Standard | 100.508 | 92.327 | 64.41 | 0.785 | 0.216 | 98 |
| Q2_0 Short | 8.266 | 4.194 | 32.06 | 0.568 | 0.049 | 0 |
| Q2_0 Everyday | 53.334 | 47.688 | 44.45 | 0.667 | 0.107 | 0 |
| Q2_0 Standard | 118.680 | 111.956 | 52.95 | 0.815 | 0.212 | 0 |

- ReferenceV1 CPU vs HIP including controls: 14/14 responses, text hashes
  and 820/820 IDs exact. Zero cache hits or failed GPU quanta. Standard:
  10,307,291 forward dispatches over 2,169 steps; TTFT still 92–94%.
- Q1_0 used only two distinct IDs per prompt, mostly newlines. Q2_0
  was incoherent. llama.cpp Q2_0 Standard streamed 127 IDs for 128
  predictions; a nonstreaming repeat returned all 128, matching the
  stream except for the omitted ID at index 125. Timings are streaming.
  No quality, matched-output speed or wider product context claim.
- Tiny Q8_0 healthy and unknown completion controls passed as above.
  All 11 X2 processes retired individually to 283,406,336 bytes VRAM,
  idle, no KFD clients. Focused release tests and both real-source
  preflights passed. All 13 private workspace phases passed on retry
  after rustc lost an incremental working directory.

## IQ4_NL and IQ4_XS

- Two disposable GGUFs from the same verified Q8_0, same procedure
  and sidecars as above. Each has 159 IQ4 projections, 27 Q5_K
  (18 QKV, six V, three FFN down), tied Q6_K embedding/head and 133 F32.
- [Wave32 port](../../../../crates/zerogravity-gpu/src/quantization/iq4.rs)
  of llama.cpp 1.1.1 GGML x86 dots. Stock HIP pairs both with Q8_1,
  not the selected arithmetic. Both reuse the codec's nonlinear levels
  and device activation preparation. NL reduces even/odd Q8_0 FMA chains
  before adding an unpaired tail. XS uses signed six-bit subscales with
  Q8_K and one FMA per lane per block. No expanded weights.
- 512 with logits: 641,772,672 / 590,817,912 bytes accounted, not
  peak VRAM. NL avoids composite and row status launches: 318 fewer
  dispatches per model step. Block status still merges on device.
- Both passed the short prefill, decode and replay checks above with
  4096-token buffers. All logits and 42 domains exact; cancellation
  and stale refusal passed. Not a 4096-token prompt or long state trace.

Same warmed uncached C1 setup and capacities as Q1_0/Q2_0, one request
per row. Same-file llama.cpp HIP offloaded 25/25 layers on both files.
Prefix = common initial IDs. 128 outputs = length limit, otherwise EOS.

| Format / prompt | Output | Elapsed s | TTFT s | Interval ms | llama.cpp output | llama.cpp elapsed s | llama.cpp TTFT s | Prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IQ4_NL Short | 62 | 5.982 | 3.859 | 34.81 | 58 | 0.438 | 0.132 | 25 |
| IQ4_NL Everyday | 52 | 42.243 | 39.911 | 45.74 | 64 | 0.533 | 0.154 | 5 |
| IQ4_NL Standard | 106 | 90.876 | 85.673 | 49.56 | 118 | 1.002 | 0.296 | 15 |
| IQ4_XS Short | 128 | 9.219 | 4.264 | 39.02 | 128 | 0.890 | 0.180 | 44 |
| IQ4_XS Everyday | 57 | 47.989 | 45.133 | 51.01 | 46 | 0.392 | 0.133 | 14 |
| IQ4_XS Standard | 128 | 101.161 | 94.267 | 54.28 | 128 | 1.065 | 0.318 | 35 |

- ReferenceV1 CPU vs HIP: 14/14 responses, text hashes and 585/585 IDs
  exact including controls. No cached input or failed GPU quanta.
  Standard: 10,310,324 / 11,114,159 forward dispatches in 2,148 / 2,169
  steps. TTFT still 94.3% / 93.2% of elapsed time.
- Both France controls matched llama.cpp for all 12 IDs. Engineering
  responses were topical but diverged. No quality or matched-output
  speed claim.
- Separate X2 check: one and three IQ4_NL blocks, plus Q1_0/Q2_0
  on the shared wave reduction. Two inputs × 19 rows each, exact CPU
  words including the partial wave. All nine X2 processes separately
  returned to 283,406,336 bytes VRAM, idle with no KFD clients.
- Focused release tests, both real-source preflights and all 13
  private-network workspace phases passed.
