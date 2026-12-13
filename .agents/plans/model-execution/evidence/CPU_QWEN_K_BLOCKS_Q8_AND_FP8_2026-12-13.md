# Qwen3.5 0.8B packed GGUF CPU inference and FP8 weights — 13 Dec 2026

L5 Ryzen 7 5800H, x86-64 Linux, release, four Rayon threads,
`scripts/native-gpu.py --require-private-network`. CPU only. No
conversion, new default backend or device qualification. Extends
[the mixed GGUF and E4M3FN check](CPU_PACKED_QWEN_AND_FP8_2026-12-13.md).

## Inputs

Native managed cache, metadata-pinned public Apache-2.0 repositories.
Verified payload lengths and published LFS SHA256. No remote code.

- `unsloth/Qwen3.5-0.8B-GGUF@6ab461498e2023f6e3c1baea90a8f0fe38ab64d0`.
  The repo lacks model sidecars; ordinary quant selection refused,
  as did ambiguous multi-weight selection. Explicit auxiliary bundle
  (both GGUFs and README), not automatic model closure. Use local file
  paths from `by-name/qwen3.5-0.8b-gguf-unsloth-hf-bundle-6ab46149/files`.
  Both GGUF v3 directories name `Qwen/Qwen3.5-0.8B` as the base.
  Use `target/models/qwen35-0.8b/{config,tokenizer}.json`, identical
  to the existing original Qwen snapshot (revision prefix `2fc06364`).
  SHA256 respectively:
  `b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204`,
  `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`.
- `Qwen3.5-0.8B-Q4_K_M.gguf`, 532517120 bytes,
  `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`.
  F32 133, Q4_K 98, **Q5_K 36**, Q6_K 17, Q8_0 36. Q6_K tied head.
- `Qwen3.5-0.8B-Q8_0.gguf`, 811843840 bytes,
  `0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c`.
  F32 133, Q8_0 187 including the tied head.

## Source math

- Original packed bytes, no expanded cache. Portable and runtime
  AVX2+FMA+F16C. Q4_K/Q5_K: 256 values in 144/176 bytes, two
  little-endian F16 bases, 12 packed scale/minimum bytes, Q5_K only
  32 high bytes (bit per group), then 128 nibble bytes. Distinct
  diagnostic F32 dequantized dot, not the execution path.
- Dynamic Q8_K: first signed maximum magnitude, −127/max, ties-even,
  F32 reciprocal. Sixteen signed i16 group sums computed once for
  all rows (+32 bytes per 256 activation values). Four products per
  lane in each of eight groups, eight FMA lanes. Q4_K accumulates
  four F32 minimum lanes, Q5_K combines the correction in i32 before
  a single FMA per block. Q6_K keeps distinct signed subscale and
  offset lane mappings. No changes to Q8_0 activation arithmetic.
- Independent llama.cpp v1.1.1 Haswell CPU library, no runtime
  dependency. GGML `quantize_row_q8_K` / `quantize_row_q8_0` and matching
  `ggml_vec_dot_*`, one row at a time on the same original matrix
  and actual Rust activation. All 187 projections per model at
  each of 16 forwards. **Zero bit differences**: Q4_K_M 4,096,000
  Q4_K, 2,064,384 Q5_K, 4,202,496 Q6_K and 9,216 Q8_0 row outputs;
  dedicated Q8_0 10,372,096. Separate multi-block fixtures keep the
  portable and selected schedules under ordinary CPU tests.

## Short forward comparison

Raw `The capital of France is`, five input tokens, greedy generation
until EOS or 12 outputs. Both release CLI runs reached 12. For
matched timings, replay each model's own 16 input IDs from the CPU
oracle (prompt and 11 previous outputs), one forward per token.
Time only `QwenDenseCpu::forward` including the first, not loading,
checks or I/O. A/B/B/A per GGUF, fresh sessions; A uses the portable
Rust dot through a temporary MatVecKernel, B ordinary CPU dispatch.
Exact all 248320 F32 logits each step and all 42 final state domains
in every arm. Not a comparison to llama.cpp speed, a previous Q4_K
runner, individual schemes, long prefill, serving or GPU throughput.

| GGUF | Portable ms (pass medians) | Selected ms | Pooled median ms, 32/arm |
|---|---:|---:|---:|
| Q4_K_M | 264.321 / 262.194 | 85.821 / 84.247 | 263.406 → 85.250 (3.09×) |
| Q8_0 | 222.323 / 222.930 | 97.970 / 97.039 | 222.520 → 97.039 (2.29×) |

Separate sessions verified prefill without logits, invalid-token
rollback after a valid token, rewind/restore, stale commit and foreign
snapshot refusal, continuation, exact final logits/domains and reset.
Existing mixed 0.8B/2B release root-authority regression passed.

Release CLI smoke: first request of each `medium-shared-256-v1`
1024:128 and 2048:128 engineering workload from
`tmp/zg-refresh-20261211/numeric-grid/`. Checked prompt and tokenizer
hashes against its manifest. Raw pre-rendered prompts, CPU:0, no
speculation, contexts 2048/3072, natural EOS or cap. All four admitted
and emitted nonempty text. Actual inputs 1033/2063; Q4_K_M generated
90/128, Q8_0 128/128. Some capped answers end mid-sentence. Low
priority during workspace compilation; not timing, independent
quality or full-state evidence at these lengths.

### Independent whole models

Same-file llama.cpp v1.1.1, Haswell only, CPU4, context 512, batch
and microbatch 32, one token per decode, F32 KV, Flash Attention off,
extra buffer repacking off. **Not** the historical d812350 reference.
Identical aligned histories. Every top-1 matched, including all 12
generated IDs per model. Both select different text: Q4_K_M starts
“ the capital of the country.” and Q8_0 “ Paris.”. This checks each
against its own source, not factual accuracy or BF16 equivalence.

`tools/model-correctness/accuracy.py`, full vocabulary, 16 positions.
Targets: next prompt token then oracle greedy ID. Measurements only.

| GGUF | First unequal logit vector (1-based) | Mean KL ref→Rust | Max abs | Mean ΔNLL |
|---|---:|---:|---:|---:|
| Q4_K_M | 2 | 0.00257905 | 0.658668 | −0.017300 |
| Q8_0 | 13 | 0.00008430 | 0.243135 | −0.000956 |

Disabling CPU fusion left both reference outputs unchanged. Earlier
F16 KV diagnostic differs from Rust from step 1, mean KL 0.003307 /
0.000526; not a matched storage profile. No claim of independent
full-logit or cross-engine state parity.

Paired layer traces preserved every original logit. At the input to
`blk.1.ssm_out.weight` on input token 2 (one-based position, zero-based
layer), 148 / 102 channels already differ for Q4_K_M / Q8_0, max
2.79e−9 / 2.98e−8. Independent GGML quantization initially masks
the difference. First unequal projected attention outputs:

- Q4_K_M, position 2, layer 5: 222 inputs differ (max 2.98e−8).
  One Q8_K scale differs, no codes. Output max 1.12e−8.
- Q8_0, position 13, layer 18: 789 inputs differ (max 1.19e−7).
  One Q8_0 code differs, no scales. Output max 7.15e−5.

Investigate upstream gated recurrence/normalization before changing
packed arithmetic. This localizes drift, not its exact root cause.

## Trained E4M3FN weights, not W8A8 inference

- `surogate/Qwen3.5-0.8B-FP8@1423a80c469215a6045bd4cdb9f342fcc293d0ea`,
  **Qwen3.5-0.8B-Base** derivative, not the GGUF chat source.
  `model.safetensors` 1209145800 bytes,
  `4a9184fa288658548de47389cb049c2655d61647c7efe392d420bbb7e6f17a29`.
  `config.json` SHA256
  `945bd6d8180dc40f42d12de3a052e8e6db8cc4ee52a8913c06dffa162e51d5d0`.
  323 BF16 tensors, 150 E4M3FN planes and 150 matching F32
  `weight_scale_inv` grids. 128×128, dynamic activations.
- Built a diagnostic single-file index from the original header;
  no published index implied. Verified source materialization, all
  150 binds and **399360** output rows exact against independent
  PyTorch c10 E4M3FN decode × stored scale, ordered F32 std::fma.
  Input column j: `(((29*j+17)%199)-99)/64`. Host source reservation
  1218020221 bytes → 0. No weight or scale replacement.
- This checks weight-only interpretation. The model needs dynamic
  activation quantization, BF16 exceptions, model-specific binding,
  quality and state/lifetime qualification. No FP8 CLI enablement.

## Checks

CPU source tests (25), artifact codecs (9), core encoding (3) and
cache-enabled CPU all-target Clippy passed. Assembled L5
`scripts/check.sh` passed all 13 phases under required private
networking, 20:23:20–20:52:35 Singapore. GPU build boundaries are
not physical evidence. No independent long-context, cancellation
under these specific loads, FP8 model or quantized GPU claim.
