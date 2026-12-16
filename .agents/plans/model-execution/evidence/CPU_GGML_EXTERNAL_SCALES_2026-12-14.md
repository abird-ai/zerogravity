# Dense GGUF output scales · 14 Dec 2026

CPU projection and direct Qwen3.5 composition on derived scales. No genuine
scaled checkpoint, model quality, speed or GPU claim.

## Contract

- [GGML reference and layout](../../pipeline-composition/FORMATS.md#external-ggml-scales).
  llama.cpp 1.1.1 `ggml/src/ggml-cpu/{arch/x86/quants.c,quants.c}`
  dots and `ggml-cpu.c` post-dot broadcast. MIT notice with the Rust dots.
- Both direct and verified owners bind `*.scale` by weight name in the
  reparsed immutable GGUF. Checked, nonoverlapping ranges in one allocation;
  no expanded weight or copied scale table. Finite little-endian F32:
  scalar or one per output, not one per input. Multiplication follows
  the completed F32 reduction, before the finite-output check.
- NVFP4 × Q8_0 uses four independent groups per block. The AVX2 shuffle
  interleaves the two nibble halves every eight bytes. F8_E4M3 × F32
  reuses the ordered four-accumulator dot and the scalar E4M3FN decoder.
  No SafeTensors inverse-grid or W8A8 substitution.
- `CpuWeights::matvec` consumes the pair. Standalone dequantization of
  types 40/43, bare descriptors for scaled weights, embeddings, unscaled
  matvec providers and Qwen GGUF plans do not. Model preflight and the
  owned-model constructor both refuse before inference. An ordinary Q8_0
  with a companion must not silently run as unscaled Q8_0.

## Differential

L5 Ryzen 7 5800H, isolated release, four Rayon threads. Independent
`libggml-cpu-haswell`, one thread, `ggml_mul_mat_ext`. Same packed rows,
scale bytes and 13 F32 input vectors per matrix. All **108,862/108,862**
F32 words bitwise equal to GGML; second Rust execution repeated the outputs.

| Weight | Columns × rows | Type | Scale | Exact words |
|---|---:|---|---|---:|
| blk.0.ffn_up | 1024 × 3584 | NVFP4 | per row | 46,592 |
| blk.0.ffn_down | 3584 × 1024 | F8_E4M3 | scalar | 13,312 |
| blk.0.ffn_gate | 1024 × 3584 | Q8_0 | per row | 46,592 |
| Synthetic three-block rows | 192 × 53 | NVFP4 | scalar | 689 |
| Synthetic scalar tail | 71 × 129 | F8_E4M3 | per row | 1,677 |

- First three matrices from [original Qwen3.5 0.8B Q8_0](CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md).
  GGML decoded up/down, divided each row by its test scale, then encoded
  with `from_float_ref`. Gate bytes unchanged. Test scales: 0.001 ×
  (1 + row modulo 9), scalar 0.001, gate 0.713. These are engineering
  probes, **not** calibrated conversions or a distributed checkpoint.
- Remaining matrices use varied valid codes, not trained weights.
  Disposable five-matrix GGUF SHA-256
  `7b0ae606df32c5e9647c6faabc338d9b20f488ee1bcf5beb84bc5c87835ead19`.
  Metadata-only and materialized Qwen entry points both refused the scales.
- Separate original **unscaled** Q4_K_M and Q8_0 controls: [760, 10708, 513]
  together vs two state-only then one decode. Per file, all 248,320 logits
  and 42 domains bitwise equal. Invalid ID 248320 left the root unchanged.
  These are split/replay checks, not a new cross-engine model comparison.

## Optional scale on an otherwise supported model

- Appended only `blk.0.ffn_gate.scale` = F32(0.713) to a temporary copy
  of the original Q8_0. Compared all 320 original tensors byte for byte.
  Original preflight passed; metadata and owned Qwen loading both refused
  the 321-tensor copy specifically for unsupported external scales.
- CPU source projection: 3,584/3,584 gate words equal the original dot
  times the multiplier. All 3,584 unscaled FFN up words unchanged.
- Two initial attempts to rewrite an imported GGUF via the external
  C writer segfaulted before the Rust comparison, including after
  rebinding tensor data. Neither partial file contributed results.
  The successful control copied the original data section verbatim and
  appended one aligned scale. No change to the original or cache.

## Checks

- Strict Clippy for core, artifacts, CPU and Qwen; 46 focused tests passed.
  Includes portable and selected dot controls, unequal Q8_0 block maxima,
  missing/orphan/wrong-length/nonfinite scales, invalid UE4M3 and F8 codes,
  truncation, unsupported input scales, folded Hadamard metadata and
  provider refusal before submission.
- First workspace run stopped at GPU compilation (E0004, new NVFP4
  scheme in `BlockFactors::new`). Explicit refusal added, not a fabricated
  block factor. Three GPU host layout tests passed, including refusal
  of both new planes before upload; one real-model test ignored.
  No physical GPU launch or kernel change.
- Existing SafeTensors block-scale, dynamic rounding and ordered-row
  tests passed. The release-only Surogate model diagnostic was not
  rerun; its prior qualification remains separate.
- After the GPU refusal fix, all 13 private-network `scripts/check.sh`
  phases passed, including the portable release and installer fixtures.

## Direct Qwen3.5 CPU plan and execution

- `GgufScaledProject` carries the original matrix and its same-source
  scalar or row scale. Single-row and prompt paths reuse the shared
  dot followed by F32 multiplication; bare tensor binding stays closed.
  Only consumed dense layer projections are eligible. Embedding, untied
  readout, input scaling, provider substitution and product routes are
  not part of this path.
- L5 release, approved 0.8B Q8_0 and a disposable copy with non-unit row
  scales on `blk.0.ffn_gate` and a scalar on `blk.3.attn_q`. Original
  packed tensor bytes unchanged. Nine input IDs and one feedback step:
  **496,640/496,640** logits per file bitwise equal to unmodified
  llama.cpp 1.1.1 Haswell, four threads, FP32 KV. The scales changed logits
  on both engines; the same top IDs won. No performance conclusion.
- `scaled_gguf_plan_and_cpu_replay`: whole prompt vs logical 8+1 slices,
  all 42 state domains, rejected ID before publication, and snapshot
  rewind/retry through decode passed. The existing operator test also
  checked both execution shapes on NVFP4, F8_E4M3 and Q8_0. No new weights
  downloaded, genuine scaled file or physical device run.
