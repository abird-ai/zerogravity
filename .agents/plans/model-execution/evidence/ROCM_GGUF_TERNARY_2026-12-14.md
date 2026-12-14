# Packed ternary GGUF on gfx1151 · 14 Dec 2026

Linux HIP, Radeon 8060S (X2), ROCm 7.2.4. Extend the
[shared matrix and vector path](ROCM_GGUF_MATRIX_2026-12-14.md),
not a new engine or numerical profile. **Execution diagnostics only.**

## Files and arithmetic

- Repeated the [CPU diagnostic procedure](CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#scope)
  on L5: llama.cpp 1.1.1 `llama-quantize --allow-requantize`, four
  threads, separate outputs from verified Unsloth Qwen3.5 0.8B Q8_0.
  Original unchanged. Same original config and tokenizer in every arm.
  File SHA-256 checked on both hosts:
  - TQ1_0: `6934c8beb19efec7d512ba35c6a4a339c04fff6663600daf80e61a579663c498`
  - TQ2_0: `75b34c0bfc175fa24fa138d6d7ab34275c58b5ff5f71fd10cdb3bf8c92645ff9`
- Each file: 186 ternary projections, Q6_K tied embedding/head and
  133 F32 tensors. File sizes: TQ1_0 326,510,336 bytes, TQ2_0
  349,836,032. GGML's independent `gguf-py` reader and decoders
  confirmed **all 497,614,848 ternary values are bit-identical**
  after decoding. Same scales, identical companion tensors. Two
  encodings, not two independent sets of learned values.
- [HIP port](../../../../crates/zerogravity-gpu/src/hip/packed_rows.hip):
  GGML Vulkan `types.glsl` and `dequant_funcs.glsl` layout, x86
  `ggml_vec_dot_tq{1,2}_0_q8_K` correction order. TQ1_0: 32 and 16
  bytes of five digits, then four bytes of four digits. Mask each
  byte **before** the final ×3. TQ2_0: two 32-byte stripes, four
  two-bit planes each. F16 scale at byte 52 / 64, no bias.
- Signed Q8_K on device, original 54 / 66 bytes per 256 weights.
  Eight lanes per output. Each lane sums interleaved groups of four
  products, then subtracts its **adjacent** pair of 16-code activation
  sums. One F32 FMA per block, reduction 4, 2, 1. Centering each code
  before the dot would change the per-lane rounding.
- [Cold selection](../../../../crates/zerogravity-gpu/src/resident_program.rs)
  requires a native Linux HIP gfx1151 Wave32 dot before upload.
  No staged ternary substitute. Share packed activation records, four
  columns per weight fragment in prefill, one for decode, existing
  bindings, status and completion. No expanded weights or TQ embedding.

## Verification

- Descriptor checks cover original lengths, trailing scales, nonfinite
  and short blocks, and refusal of host preparation. 54 focused release
  tests passed on L5, 14 ignored. Separate metadata preflights at 512
  with logits: 409,528,440 / 432,854,136 bytes including private states
  and one tied tensor. Add 1,900,544 bytes for the prompt arena. Not
  total process memory or peak VRAM. Both retain 7,775,232 bytes of
  F32 ternary scales. The tied Q6_K tensor alone occupies 208,588,800
  packed bytes. TQ1_0 saves 23,325,696 bytes vs TQ2_0, exactly
  12 bytes per ternary block.
- [X2 packed differential](../../../../crates/zerogravity-gpu/src/hip/packed_rows/tests.rs):
  16 inputs × 19 outputs, three blocks, partial wave. All 304 words
  per format exact for TQ1_0, TQ2_0 and existing Q8_0, Q4_K, Q5_K,
  Q6_K (1,824 total). Status zero, alias rejected, no residual charge.
- [Both files](../../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification.rs)
  at capacities 512 and 4096: 187 quantized operations, 374 distinct
  statuses, 748 malformed binding refusals each. All 248,320 logits
  and 42 state domains matched CPU bit for bit. Nonzero prefix,
  32 positions together vs 17+15 split, state-only prefill, decode,
  replay, queued cancellation and stale refusal. At 512 a 16+8 tail
  crossed the PV boundary to position count 259. No 4096-token prompt.
- Forward launches together / split: 9,221 / 15,854 at 512;
  9,245 / 16,094 at 4096. Model reservations returned to zero.
  Separate healthy and unknown-completion controls passed. The latter
  fenced 24 handles and 64 MiB, retaining the original source without
  Ready, commit or root mutation.
- All 13 private-network workspace phases passed on L5, separately
  from the seven physical X2 tests.

## Serving

Same files, greedy uncached C1, one slot. First engineering prompt per
[workload](../../../../tools/serve-workloads/README.md), 128 outputs
(length limit). One run per row after a cold 21+8 warmup. Context
2304 is diagnostic; both capacities use the same qualification build.
TTFT is first nonempty text. Interval = (elapsed − TTFT) / 127.

| File · input | HIP elapsed s | TTFT s | Interval ms | Forward launches | llama.cpp hybrid elapsed s | Hybrid TTFT s | Common initial IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| TQ1_0 · 122 | 2.903 | 1.062 | 14.496 | 174,697 | 2.231 | 0.435 | 0 |
| TQ1_0 · 1,016 | 6.210 | 4.160 | 16.143 | 430,880 | 5.014 | 3.302 | 2 |
| TQ1_0 · 2,042 | 10.778 | 8.868 | 15.037 | 728,257 | 8.385 | 6.611 | 0 |
| TQ2_0 · 122 | 3.044 | 0.962 | 16.393 | 174,697 | 1.646 | 0.195 | 0 |
| TQ2_0 · 1,016 | 5.781 | 3.813 | 15.499 | 430,880 | 2.971 | 1.471 | 2 |
| TQ2_0 · 2,042 | 9.968 | 8.055 | 15.065 | 728,257 | 4.481 | 2.935 | 0 |

- ZeroGravity HIP and CPU ReferenceV1 at 2304: **8/8 responses,
  784/784 output IDs** matched, including warmups. Same prompts,
  usage, text hashes and finish reasons. Both encodings also gave
  identical HIP responses. CPU Short / Everyday / Standard elapsed:
  TQ1_0 14.265 / 92.589 / 239.702 s, TQ2_0 13.839 / 89.661 / 234.340 s.
  These compare the two ZeroGravity backends, not upstream.
- HIP cold warmups including compilation: 9.599 / 9.809 s.
  Standard delivered 11.88 / 12.84 output tokens/s including prefill.
  First text took 82% / 81% of elapsed time.
- At the ordinary 512 limit, separate processes: cold warmups 9.621 /
  9.479 s. Short then immediate uncached repeat: TQ1_0 2.921 → 2.277 s
  (TTFT 1.035 → 0.429); TQ2_0 2.736 → 2.396 s (0.940 → 0.434).
  Same 173,101 launches per Short. Same IDs and text as at 2304.

## Device placement and time

Separate rocprofv3 traces, one 122+1 request per file at 2304.
Both produced ID 69391, the first ID of the corresponding Short run.
Each recorded 1,860 native ternary projections: 186 per group for
seven 16-token groups, one eight-token group and two scalar positions.
Each also recorded one Q6_K readout. Forward counter 37,156; the profiler also saw 1,010 runtime
copies. Signal 15 at intentional shutdown finalized both CSVs.

| Summed GPU durations, ms | TQ1_0 | TQ2_0 |
|---|---:|---:|
| Ternary projections | 35.313 | 29.762 |
| Q6_K readout | 1.146 | 1.218 |
| Activation preparation | 7.873 | 8.035 |
| RMS | 38.577 | 39.256 |
| Checks/status | 14.020 | 14.676 |
| Strided copies | 11.317 | 11.394 |
| All 38,166 records | 147.615 | 143.874 |

The smaller encoding spent more GPU time on projections in this
sample. RMS exceeded the ternary dots on both. These sums are not
endpoint latency or a repeated comparison.

## Upstream placement

- No matching HIP/CUDA TQ dot in llama.cpp 1.1.1 or generic matched
  Qwen GGUF execution in the installed vLLM 0.33.0.
- llama.cpp HIP server, `-ngl 99`, four CPU threads, F32 KV, flash
  attention off, zero cached input. **25/25 layers offloaded did not
  mean GPU ternary multiplication.** Separate `GGML_SCHED_DEBUG=2`,
  `-lv 5` requests showed all 186 distinct layer weight matmuls
  assigned to CPU, the tied output to ROCm0. Both loaders reported
  the first ternary weight and 185 others rejected by ROCm0.
  Debug runs excluded from timing.
- The hybrid endpoint was faster on every measured prompt but all
  six continuations differed from ReferenceV1. Both Standard streams
  reported 128 predictions but returned only 126 IDs. Nonstreaming
  repeats returned all 128 with the same text hashes; the streams
  omitted indices 76 and 126 (zero-based). Timings are streaming.
  No quality, matched-output speedup or published checkpoint claim.

All 23 isolated runs (seven physical tests, six ZeroGravity serving
runs, eight upstream runs and two traces) returned to 283,406,336
VRAM bytes, 0% GPU busy and no KFD clients.
