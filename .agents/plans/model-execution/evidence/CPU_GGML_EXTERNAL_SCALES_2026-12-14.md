# Dense GGUF output scales · 14 Dec 2026

[Published F8 tensors](#published-gguf-f8_e4m3), [private CPU serving](#private-axera-cpu-serving),
[direct AXERA 2B NVFP4](#axera-qwen35-2b-nvfp4) and earlier derived
controls. No scaled GPU or public product route.

## Published GGUF F8_E4M3

29 Dec · A1 CPU. `terens-tare/granite-docling-v2-500m-f8_e4m3`
(Apache-2.0 per publisher), revision `4462ad2e0172410f40b345afbc0f5be17207639b`.
Only `granite-docling-v2-500m-f8_e4m3.gguf`, 578,855,936 bytes, SHA-256
`b2a4d00c7761935303d375dc152ab2094862ffd2fff97a4a3c3c9512cf997423`.
Managed snapshot `69caedf5ccffc5a6f0cd27aa66da085d10d113d00d1ae45da29dd65ccf4bf6e5`;
by-name projection separately reported a cache file length limit.

- No model metadata; 48 names exceed 64 bytes (maximum 73). Ordinary
  open still refuses. `SourceWeights::from_verified_gguf_tensors` admits
  the immutable bytes, authenticates the full file and preserves names up
  to 128 bytes only for metadata-free exports. No conversion or truncation.
- `ZG_F8_GGUF` → `published_f8_gguf_matches_haswell` (`zerogravity-cpu`,
  release, `cache`, alone). Stock llama.cpp 1.1.1 GGML Haswell, one thread,
  no BLAS. All 312 matrices (575,677,312 type-43 codes), two F32 inputs
  `((17*i + 23*j) % 101 - 50) / 37` for j=0,1: all 948,820 tiled output
  words matched `ggml_mul_mat_ext`. Vector matched tiled for j=0.
- First, middle and last embedding rows (3,072 words) and every output
  channel of the `[16,16,3,768]` patch filter (589,824 words) matched
  `dequantize_row_f8_e4m3` followed by channel scaling. Exact comparison
  over sorted LE F32 output. The filter cannot bind as a dense matrix.
  All 313 pairs refused bare access; final lease released. Both scaled
  tests, affected library suites and strict Clippy passed. Tensor-level
  qualification only, not Granite inference or a Qwen checkpoint.

## Private AXERA CPU serving

29 Dec · A1 release build, X2 CPU, isolated `private_gguf_completion`
(`zerogravity --lib --features serve`, run alone). Normal managed source
unchanged. Its single-file download is Auxiliary. The test imports the
[independently approved GGUF](#axera-qwen35-2b-nvfp4) and the original
Qwen `config.json` and `tokenizer.json` from held descriptors into a
scratch `ZG_GGUF_TEST_CACHE`. Only the exact complete manifest is passed
to the private loader. No reinterpretation of an Auxiliary cache entry,
local override or second scheduler.

- One CPU worker, one active slot, 18,432 positions, 4 GiB shared host
  limit. Cold pressure refused before publication. The complete snapshot
  also refused ordinary serving. With 128 MiB headroom the worker denied
  session admission before output. After pressure release, active decode
  cancelled with 499; SDK and loopback `/v1/completions` each returned
  `Paris` and stopped (19 + 1). Prepared capabilities exclude chat and
  realtime. Shutdown restored the original host ledger, not an RSS claim.
- `ZG_GGUF_WORKLOAD`: [engineering](../../../../tools/serve-workloads/README.md),
  original pre-rendered prompts, no prefix hits. Eight physical cores
  through 8K, twelve at Long. SDK times below: one request each on the
  final build, starting at submission after the short checks. llama.cpp 1.1.1
  Haswell-only: 512 logical/physical batches, F32 KV, no flash, repack
  or BLAS. Compare delivered bytes, counts and stops, not hidden IDs,
  logits or cross-engine state. Its internal prompt and total eval times
  exclude startup and are not SDK timings.

| Input | Emitted / cap | Finish | SDK first token / total s | Haswell prompt / total s |
|---:|---:|---|---:|---:|
| 1,029 | 71 / 128 | stop | 4.52 / 6.15 | 7.49 / 9.28 |
| 2,053 | 128 / 128 | length | 9.56 / 12.62 | 15.05 / 18.10 |
| 8,188 | 91 / 128 | stop | 40.47 / 43.07 | 64.18 / 66.74 |
| 16,389 | 89 / 256 | stop | 74.29 / 76.54 | 97.68 / 99.72 |

All four matched Haswell on output bytes, counts and termination:
379 visible tokens and 2,157 bytes. SDK IDs, text and stops also matched
an earlier pass before the startup cancellation mapping change. Long took
2.25 s after the first token vs 1.99 s in Haswell decode. The first-token
advantage did not carry over to decode.

The default CPU build (Zen 4 and BLAS loaded) produced different text
at all three Medium lengths: 69, 128 and 90 visible tokens. Do not infer
parity with other arithmetic profiles or vLLM. No general latency claim.

**Bounded quality control.** Stock CPU `llama-perplexity`, first
1,024-token engineering chunk, same KV and batch settings, saved
[Unsloth 2B Q8_0](CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#unsloth-2b-q8_0-at-standard--17-dec)
control vs AXERA: PPL 5.7078 → 5.9766 (+4.71%), mean KL 0.050018,
91.389% top-choice agreement. A single excerpt under the upstream
engine, not a Rust perplexity result or a quality acceptance gate.

**Verification.** A1 serve-enabled Clippy and release library tests
passed (165 passed, 33 ignored). X2 ran the ignored private test separately
with all four inputs. VRAM stayed at 272,351,232 bytes at the checks;
no KFD clients. The final feature guard on the noncancellable cache
accessor only affects CPU-free builds. All 13 isolated workspace phases
passed on `229bb65c` across capped runs, resuming at `cpu-product`.
No device qualification or stage acceptance.

## AXERA Qwen3.5 2B NVFP4

27 Dec, X2 CPU, release binaries built on L5. Only the text GGUF from
`AXERA-TECH/Qwen3.5-2B-AX8860-NPU1-llama.cpp` at
`091786899024639d867a73603a4499c23e10342a` was pulled into the managed
cache. No publisher code or NPU binaries. Verified `qwen3.5-2b-nvfp4.gguf`,
1,612,176,288 bytes, against the provider SHA-256
`8791c0e619969a325ac5a00e79d001ae2b5bcb6e86ce4d669add06f234c010b6`.
Config and tokenizer: `Qwen/Qwen3.5-2B` at
`15852e8c16360a2fea060d615a32b45270f8a8fc`.

- Checked the actual directories before selection. Renesas row-scale Q8_0
  lacked external companions; two other NVFP4 files lacked them too.
  The 0.8B NVFP4 MTP candidate carried unsupported input scales.
- AXERA: 508 tensors, 187 NVFP4 weight/scale pairs. 18 QKV vectors
  of 6,144 F32 factors and 169 scalars, all finite and non-unit.
  No input scale. The original loader refused `output.weight`.
  The scaled CPU path now uses the file's explicit NVFP4 head and
  `output.scale` for logits, not the Q8_0 lookup table. Same geometry;
  no conversion, substitute weights or new arithmetic.
- Same [raw text, tokenization and independent Haswell settings](CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#fresh-8k-gdn-comparison)
  as the original models. At 512, 1,024, 2,048 and the next teacher
  ID, all 42 live state domains and all 248,320 logits matched bitwise
  at each sample. A separate run extended the prompt to 8,192, with
  the same exact comparisons at powers of two from 512 through 8,192.
  **128/128 greedy decisions and 31,784,960/31,784,960 logits exact**
  to cap (no EOG). Each engine fed back its own choices. Cross-engine
  state was sampled during prefill, not throughout greedy generation.
- `scaled_gguf_plan_and_cpu_replay` passed with this file
  (`ZG_SCALED_GGUF`), Unsloth 2B Q8_0 (`ZG_UNSCALED_GGUF`) and the
  official config (`ZG_QWEN_CONFIG`). All 187 pairs bound once,
  scaled head produced the logits, bad head extent and bare binding
  were rejected. Whole vs 8+1, invalid-ID rollback and decode rewind/retry
  passed. No product route; GGUF F8_E4M3 remains operator-only.
- Rechecked both original tied-head models against the same six
  Haswell samples after the binding change. All 13 private-network
  `scripts/check.sh` phases passed across 165 s capped runs, resuming
  at the first incomplete phase. No physical GPU execution.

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
- `CpuWeights::matvec` and direct Qwen CPU plans consume the pair.
  No standalone dequantization of types 40/43, bare descriptors for
  scaled weights, scaled Qwen3.5 embeddings or unscaled providers.
  An ordinary Q8_0 with a companion must not silently run as unscaled Q8_0.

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
  The initial check covered dense layer projections, not the later
  separate readout. Embedding scales, input scaling, provider substitution
  and product routes remain outside this path.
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
