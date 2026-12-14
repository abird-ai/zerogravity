# Models

**Current focus: [Qwen3.5 0.8B on ROCm][packed].** Q8_0 and Q4_K_M serve
from packed weights. Prompt processing is still one token at a time.

**●** `run` + `serve` · **◑** `serve` only · **○** Smoke test only ·
**—** No confirmed public route for this model and file

These symbols show command availability, not [kernel maturity](KERNELS.md)
or [speed](../.agents/docs/CURRENT_BASELINE.md). GPU results below are on Linux.

## Text generation

### Original BF16 · Safetensors

| Model | ROCm | CUDA | Vulkan | CPU |
|---|:---:|:---:|:---:|:---:|
| [Qwen3.5 0.8B][q08] | ● | ● | — | — |
| [Qwen3.5 2B][q2] | ● | ● | — | — |
| [Qwen3.8 27B][q27] | ● | — | — | — |

Use an [approved cached snapshot][sources] with its original tokenizer.
[ROCm][rocm] was tested on the Radeon 8060S. [CUDA][cuda] requires
[device 0, SM86][loader] for these snapshots. The 27B [streamed CUDA test][ssd]
does not enable the public route. Only text input and output are supported.

[Acquire a snapshot](CLI.md#discover-and-manage-model-sources) ·
[Serve on GPU](OPENAI.md#original-source-gpu-serving-policy)

### Quantized · GGUF

| Model · file | ROCm | CUDA | Vulkan | CPU |
|---|:---:|:---:|:---:|:---:|
| Qwen3.5 0.8B · [Q4_K_M][affine] | ◑ | — | — | ● |
| Qwen3.5 0.8B · [Q8_0][resident] | ◑ | — | — | ● |
| Qwen3.5 0.8B · [mixed Q4_0][mixed] | ◑ | ◑ | ○ | ● |
| Qwen3.5 2B · [mixed Q4_0][mixed] | — | ◑ | — | ● |

- **CPU:** put the matching `config.json` and `tokenizer.json` beside the file.
  The [Unsloth files][files] (Q4_K_M: 533 MB, Q8_0: 812 MB) use the
  [original Qwen3.5 0.8B][q08] sidecars. File size is not runtime memory.
- **GPU:** use [`serve` with a 512-token context][serve], including output.
  ROCm results are on gfx1151; wider contexts are diagnostic only.
  The [Vulkan test][vulkan] on RADV covered one input and one output token.
- **File mix matters.** Q4_K_M also uses Q5_K, Q6_K and Q8_0. The
  [CUDA-tested files][batch] use Q4_0 and Q8_0, plus Q4_1 and Q6_K on 2B.
  A supported [weight type](KERNELS.md#quantization) is not a tested checkpoint.

```sh
zerogravity run ./Qwen3.5-0.8B-Q4_K_M.gguf "Explain Rust ownership." --backend cpu
```

[CPU options](CLI.md#start-and-run) · [ROCm example][serve] ·
[Exact files and sizes][inputs]

## Previews and diagnostics

These tests cover specific files or tasks. The low-bit GGUF trials used
local requantizations, not published checkpoints.

| Model · task | Tested on | Scope |
|---|---|---|
| Qwen3.5 0.8B · [low-bit GGUF][low] | CPU, ROCm | Q1_0, Q2_0, mixed Q2_K/Q3_K, IQ4_NL and IQ4_XS. Execution only, not a quality check. |
| Qwen3.5 0.8B · [additional GGUF trials][cpu] | CPU | TQ1_0, TQ2_0 and a mixed Q5/IQ/MXFP4 file. |
| Qwen3.5 0.8B Base · [Surogate FP8][fp8] | CPU | Dynamic W8A8 projections passed; predictions differed from PyTorch. No `run` or `serve`. |
| Gemma 4 E2B-it · [plain text][gemma] | CPU, ROCm | Bounded generation tests with the original weights. No public chat route. |
| Gemma 4 E2B-it · [speech][api] | CPU | Transcription and translation of synthesized speech via test adapters only. |
| BERT · [embeddings][api] | CPU | Synthetic fixture only. Trained MiniLM-L6-v2 remains unverified. |

**[Next model][next]:** Qwen4-35B-A3B, before Qwen3.8-Flash-Next.

Update the relevant row when a model, file, task or backend changes. Link
an end-to-end result before promoting a preview to public support.

[packed]: ../.agents/plans/model-execution/evidence/ROCM_PACKED_ROWS_2026-12-14.md
[q08]: https://huggingface.co/Qwen/Qwen3.5-0.8B
[q2]: https://huggingface.co/Qwen/Qwen3.5-2B
[q27]: https://huggingface.co/Qwen/Qwen3.8-27B
[sources]: ../crates/zerogravity/src/qwen35_source/source_inventory.rs
[rocm]: ../.agents/plans/model-execution/evidence/ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md#actual-baseline-results
[cuda]: ../.agents/plans/model-execution/evidence/PERFORMANCE_HISTORY.md#qwen35-2b-matched-c8-after-the-cohort-fixes
[loader]: ../crates/zerogravity/src/loading/qwen_source.rs
[ssd]: ../.agents/plans/model-execution/evidence/PERFORMANCE_HISTORY.md#zerogravity-27b-streamed-from-ssd
[affine]: ../.agents/plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md
[resident]: ../.agents/plans/model-execution/evidence/ROCM_RESIDENT_GGUF_2026-12-14.md
[mixed]: ../.agents/plans/model-execution/evidence/CPU_PACKED_QWEN_AND_FP8_2026-12-13.md#available-originals-and-scope
[files]: https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0
[serve]: OPENAI.md#start-a-local-server
[vulkan]: ../.agents/plans/platform-and-release/TODO.md#dynamic-musl-vulkan-distributions
[batch]: ../.agents/plans/serving-and-speculation/FUSED_GPU_BATCHING.md#p12-b3--batch-native-resident-forwardplan
[inputs]: ../.agents/plans/model-execution/evidence/CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md#inputs
[low]: ../.agents/plans/model-execution/TODO.md#quantized-execution--13-dec
[cpu]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md
[fp8]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md
[gemma]: ../.agents/plans/model-execution/TODO.md#225fc5e1a520--shared-family-sources-and-finite-learned-model-diagnostics
[api]: OPENAI.md#supported-surface
[next]: ../.agents/plans/cpu-gpu-optimization/TODO.md#quantized-rocm-and-qwen4-35b-a3b
