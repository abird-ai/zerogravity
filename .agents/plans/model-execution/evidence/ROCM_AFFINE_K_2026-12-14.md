# Qwen3.5 0.8B Q4_K_M — resident ROCm, 14 Dec 2026

## Source and scope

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
